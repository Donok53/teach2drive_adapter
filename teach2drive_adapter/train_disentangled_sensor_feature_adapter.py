from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .cache_transfuserpp_se3_pair_features import PdmLiteDualSensorDataset
from .disentangled_sensor_feature_adapter import (
    FeatureOnlyPostAdapter,
    MultiStageDisentangledSensorAdapter,
    install_sensor_feature_adapters,
    restore_sensor_feature_adapters,
)
from .train_ensemble_spatial_calibration import PolicyCalibrationCache, planner_from_fused
from .train_spatial_calibration_adapter import _parse_pose
from .train_transfuserpp_feature_then_fusion_adapter import _split_by_episode
from .transfuserpp_bridge import load_transfuserpp, prepare_transfuserpp_inputs


class MixedSensorTeacherDataset(Dataset):
    """One selected physical sensor pair aligned with a canonical TF++ cache."""

    def __init__(
        self,
        raw: PdmLiteDualSensorDataset,
        target: PolicyCalibrationCache,
        indices: np.ndarray,
        include_lidar_teacher: bool = False,
    ) -> None:
        raw_episode = np.asarray([sample[0] for sample in raw.samples], dtype=np.int64)
        raw_frame = np.asarray([sample[1] for sample in raw.samples], dtype=np.int64)
        target_episode = target.episode[: len(raw_episode)]
        target_frame = target.frame[: len(raw_frame)]
        if len(target_episode) != len(raw_episode) or not np.array_equal(
            raw_episode, target_episode
        ) or not np.array_equal(
            raw_frame, target_frame
        ):
            raise ValueError("raw paired samples and canonical teacher cache are not aligned")
        self.raw = raw
        self.target = target
        self.indices = np.asarray(indices, dtype=np.int64)
        self.include_lidar_teacher = bool(include_lidar_teacher)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        sample = (
            self.raw[index]
            if self.include_lidar_teacher
            else self.raw.load_source(index)
        )
        sample.update(
            {
                "target_fused": torch.from_numpy(
                    np.array(self.target.arrays["fused"][index], copy=True)
                ),
                "target_checkpoint": torch.from_numpy(
                    np.array(self.target.arrays["checkpoint"][index], copy=True)
                ),
                "target_speed": torch.from_numpy(
                    np.array(self.target.arrays["speed_logits"][index], copy=True)
                ),
            }
        )
        return sample


def _split_indices(
    target: PolicyCalibrationCache, args: argparse.Namespace, sample_count: int | None = None
) -> tuple[np.ndarray, np.ndarray, str]:
    count = int(len(target.episode) if sample_count is None else sample_count)
    if count < 2 or count > len(target.episode):
        raise ValueError(
            f"invalid available sample count {count} for cache size {len(target.episode)}"
        )
    episode = target.episode[:count]
    split_mode = args.split_mode
    unique_episodes = np.unique(episode)
    if split_mode == "auto":
        split_mode = "episode" if len(unique_episodes) >= 2 else "temporal"
    if split_mode == "episode":
        if len(unique_episodes) < 2:
            raise ValueError("episode split requires at least two routes")
        train_indices, val_indices = _split_by_episode(
            episode, args.val_ratio, args.seed
        )
    else:
        val_count = min(max(1, int(round(count * args.val_ratio))), count - 1)
        train_indices = np.arange(count - val_count, dtype=np.int64)
        val_indices = np.arange(count - val_count, count, dtype=np.int64)
    if args.max_train_samples > 0:
        train_indices = train_indices[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_indices = val_indices[: args.max_val_samples]
    if not len(train_indices) or not len(val_indices):
        raise ValueError(
            f"empty split train={len(train_indices)} val={len(val_indices)} mode={split_mode}"
        )
    return train_indices, val_indices, split_mode


def _load_checkpoint(path: str, device: torch.device) -> dict:
    try:
        return torch.load(Path(path).expanduser(), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(Path(path).expanduser(), map_location=device)


def _load_sensor_states(
    adapters: MultiStageDisentangledSensorAdapter,
    camera_checkpoint: str,
    lidar_checkpoint: str,
    device: torch.device,
) -> None:
    camera = _load_checkpoint(camera_checkpoint, device)
    lidar = _load_checkpoint(lidar_checkpoint, device)
    if camera.get("stage") != "camera" or "camera_model_state" not in camera:
        raise ValueError(f"not a camera-stage checkpoint: {camera_checkpoint}")
    if lidar.get("stage") != "lidar" or "lidar_model_state" not in lidar:
        raise ValueError(f"not a LiDAR-stage checkpoint: {lidar_checkpoint}")
    adapters.camera.load_state_dict(camera["camera_model_state"], strict=True)
    adapters.lidar.load_state_dict(lidar["lidar_model_state"], strict=True)


def _configure_stage(
    stage: str,
    adapters: MultiStageDisentangledSensorAdapter,
    post_adapter: FeatureOnlyPostAdapter | None,
) -> list[nn.Parameter]:
    for parameter in adapters.parameters():
        parameter.requires_grad_(False)
    adapters.set_enabled(camera=stage in ("camera", "post"), lidar=stage in ("lidar", "post"))
    if stage == "camera":
        for parameter in adapters.camera.parameters():
            parameter.requires_grad_(True)
        return list(adapters.camera.parameters())
    if stage == "lidar":
        for parameter in adapters.lidar.parameters():
            parameter.requires_grad_(True)
        return list(adapters.lidar.parameters())
    if post_adapter is None:
        raise ValueError("post stage requires a post adapter")
    for parameter in post_adapter.parameters():
        parameter.requires_grad_(True)
    return list(post_adapter.parameters())


def _restore_best_checkpoint_for_warm_resume(
    *,
    checkpoint_path: str,
    stage: str,
    adapters: MultiStageDisentangledSensorAdapter,
    post_adapter: FeatureOnlyPostAdapter | None,
    output: Path,
    device: torch.device,
) -> tuple[int, float, list[dict]]:
    """Restore saved best weights and history; optimizer/RNG state is restarted."""
    checkpoint = _load_checkpoint(checkpoint_path, device)
    if checkpoint.get("stage") != stage:
        raise ValueError(
            f"resume checkpoint stage={checkpoint.get('stage')!r}, expected {stage!r}"
        )
    state_key = {
        "camera": "camera_model_state",
        "lidar": "lidar_model_state",
        "post": "post_model_state",
    }[stage]
    model_state = checkpoint.get(state_key)
    if model_state is None:
        raise ValueError(f"resume checkpoint lacks {state_key}: {checkpoint_path}")
    if stage == "camera":
        adapters.camera.load_state_dict(model_state, strict=True)
    elif stage == "lidar":
        adapters.lidar.load_state_dict(model_state, strict=True)
    else:
        if post_adapter is None:
            raise ValueError("post warm resume requires an initialized post adapter")
        post_adapter.load_state_dict(model_state, strict=True)

    resume_epoch = int(checkpoint.get("epoch", 0))
    if resume_epoch < 1:
        raise ValueError(f"invalid resume epoch {resume_epoch}: {checkpoint_path}")
    best = float(checkpoint["selection_value"])
    history_path = output / "history.json"
    history: list[dict] = []
    if history_path.is_file():
        loaded_history = json.loads(history_path.read_text(encoding="utf-8"))
        history = [row for row in loaded_history if int(row["epoch"]) <= resume_epoch]
    if not history or int(history[-1]["epoch"]) != resume_epoch:
        raise ValueError(
            f"history does not contain resume epoch {resume_epoch}: {history_path}"
        )
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return resume_epoch, best, history


def _run_epoch(
    *,
    stage: str,
    adapters: MultiStageDisentangledSensorAdapter,
    post_adapter: FeatureOnlyPostAdapter | None,
    trainable: list[nn.Parameter],
    net: nn.Module,
    config,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    args: argparse.Namespace,
    train: bool,
    epoch: int,
) -> dict[str, float]:
    adapters.train(train and stage != "post")
    if stage == "post":
        adapters.eval()
    if post_adapter is not None:
        post_adapter.train(train)
    names = (
        "loss",
        "feature",
        "cosine",
        "checkpoint",
        "speed",
        "residual",
        "lidar_delta_density",
        "lidar_delta_occupancy",
        "lidar_delta_missing",
        "lidar_delta_extra",
    )
    totals = {name: 0.0 for name in names}
    samples = 0
    phase = "train" if train else "val"
    for step, batch in enumerate(loader, 1):
        scalar = batch["scalar"].to(device, non_blocking=True).float()
        camera = batch["camera"].to(device, non_blocking=True).float()
        lidar = batch["lidar"].to(device, non_blocking=True).float()
        command = batch["command"].to(device, non_blocking=True).float()
        target_fused = batch["target_fused"].to(device, non_blocking=True).float()
        target_checkpoint = batch["target_checkpoint"].to(device, non_blocking=True).float()
        target_speed = batch["target_speed"].to(device, non_blocking=True).float()
        lidar_teacher = batch.get("lidar_teacher")
        if lidar_teacher is not None:
            lidar_teacher = lidar_teacher.to(device, non_blocking=True).float()
        with torch.set_grad_enabled(train):
            inputs = prepare_transfuserpp_inputs(
                scalar=scalar,
                camera=camera,
                lidar=lidar,
                cameras=["front"],
                config=config,
                command_mode="target_angle",
                tfpp_camera="front",
                command_override=command,
            )
            adapters.set_lidar_auxiliary_target(lidar_teacher)
            _features, fused, _image_grid = net.backbone(
                inputs["rgb"], inputs["lidar_bev"]
            )
            sensor_residual = adapters.residual_l1(fused)
            lidar_auxiliary = adapters.lidar_auxiliary_losses(fused)
            post_residual = fused.new_zeros(())
            if post_adapter is not None:
                fused, post_delta = post_adapter(fused)
                post_residual = post_delta.abs().mean()
            checkpoint, speed_logits = planner_from_fused(
                net,
                config,
                fused,
                inputs["target_point"],
                inputs["ego_vel"],
                inputs["command"],
            )
            feature_loss = F.smooth_l1_loss(fused, target_fused)
            cosine_loss = 1.0 - F.cosine_similarity(
                fused.mean((2, 3)), target_fused.mean((2, 3)), dim=1
            ).mean()
            checkpoint_loss = F.smooth_l1_loss(checkpoint, target_checkpoint)
            speed_loss = F.kl_div(
                F.log_softmax(speed_logits, dim=1),
                F.softmax(target_speed, dim=1),
                reduction="batchmean",
            )
            residual_loss = sensor_residual + post_residual
            loss = (
                float(args.feature_weight) * feature_loss
                + float(args.cosine_weight) * cosine_loss
                + float(args.checkpoint_weight) * checkpoint_loss
                + float(args.speed_weight) * speed_loss
                + float(args.residual_weight) * residual_loss
                + float(args.lidar_delta_density_weight)
                * lidar_auxiliary["density_delta"]
                + float(args.lidar_delta_mask_weight)
                * (
                    lidar_auxiliary["missing"]
                    + lidar_auxiliary["extra"]
                )
                + float(args.lidar_delta_occupancy_weight)
                * lidar_auxiliary["occupancy_delta"]
            )
            if train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(trainable, float(args.grad_clip))
                optimizer.step()
        batch_size = int(scalar.shape[0])
        metrics = {
            "loss": loss,
            "feature": feature_loss,
            "cosine": cosine_loss,
            "checkpoint": checkpoint_loss,
            "speed": speed_loss,
            "residual": residual_loss,
            "lidar_delta_density": lidar_auxiliary["density_delta"],
            "lidar_delta_occupancy": lidar_auxiliary["occupancy_delta"],
            "lidar_delta_missing": lidar_auxiliary["missing"],
            "lidar_delta_extra": lidar_auxiliary["extra"],
        }
        for name, value in metrics.items():
            totals[name] += float(value.detach()) * batch_size
        samples += batch_size
        if step % int(args.log_every_batches) == 0 or step == len(loader):
            print(
                f"stage={stage} epoch={epoch:03d} phase={phase} "
                f"batch={step:04d}/{len(loader):04d} "
                f"loss={totals['loss']/samples:.6f} "
                f"feature={totals['feature']/samples:.6f} "
                f"checkpoint={totals['checkpoint']/samples:.6f} "
                f"speed={totals['speed']/samples:.6f} "
                f"delta_d={totals['lidar_delta_density']/samples:.6f} "
                f"delta_o={totals['lidar_delta_occupancy']/samples:.6f} "
                f"missing={totals['lidar_delta_missing']/samples:.6f} "
                f"extra={totals['lidar_delta_extra']/samples:.6f}",
                flush=True,
            )
    return {name: value / max(samples, 1) for name, value in totals.items()}


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.out_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    target = PolicyCalibrationCache(args.target_cache)
    raw = PdmLiteDualSensorDataset(
        args.pdm_dual_root,
        args.source_image_dir,
        args.target_image_dir,
        args.source_lidar_dir,
        args.target_lidar_dir,
        tuple(args.image_size),
        args.lidar_size,
        max_samples=args.max_dataset_samples,
    )
    train_indices, val_indices, split_mode = _split_indices(target, args, len(raw))
    datasets = {
        "train": MixedSensorTeacherDataset(
            raw,
            target,
            train_indices,
            include_lidar_teacher=(
                args.stage == "lidar"
                and args.lidar_condition_mode in {"geometry_delta", "signed_delta2"}
            ),
        ),
        "val": MixedSensorTeacherDataset(
            raw,
            target,
            val_indices,
            include_lidar_teacher=(
                args.stage == "lidar"
                and args.lidar_condition_mode in {"geometry_delta", "signed_delta2"}
            ),
        ),
    }
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=name == "train",
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
        for name, dataset in datasets.items()
    }
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    net, config, load_info = load_transfuserpp(
        args.garage_root, args.team_config, device=device, checkpoint=args.checkpoint
    )
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    # Frozen decoder weights still need the differentiable cuDNN GRU path.
    net.checkpoint_decoder.train()
    if any(bool(gpt.lidar_video) for gpt in net.backbone.transformers):
        raise ValueError("this first implementation targets released all_towns 2D LiDAR features")
    stage_channels = {
        f"layer_{index}": int(gpt.n_embd)
        for index, gpt in enumerate(net.backbone.transformers)
    }
    adapters = MultiStageDisentangledSensorAdapter(
        stage_channels,
        image_anchor_size=(config.img_vert_anchors, config.img_horz_anchors),
        lidar_anchor_size=(config.lidar_vert_anchors, config.lidar_horz_anchors),
        actual_camera_pose=args.actual_pose,
        canonical_camera_pose=args.canonical_pose,
        actual_lidar_pose=args.actual_lidar_pose,
        canonical_lidar_pose=args.canonical_lidar_pose,
        actual_fov_deg=args.actual_fov,
        canonical_fov_deg=args.canonical_fov,
        hidden_channels=args.sensor_hidden_channels,
        camera_condition_mode=args.camera_condition_mode,
        camera_depth_bins=args.camera_depth_bins,
        camera_min_depth_m=args.camera_min_depth,
        camera_max_depth_m=args.camera_max_depth,
        camera_depth_spacing=args.camera_depth_spacing,
        lidar_condition_mode=args.lidar_condition_mode,
        use_lidar_pose_condition=not args.no_lidar_pose_condition,
    ).to(device)
    post_adapter = None
    if args.stage == "post":
        if not args.camera_adapter_checkpoint or not args.lidar_adapter_checkpoint:
            raise ValueError("post stage requires camera and LiDAR adapter checkpoints")
        _load_sensor_states(
            adapters,
            args.camera_adapter_checkpoint,
            args.lidar_adapter_checkpoint,
            device,
        )
        fused_channels = int(target.arrays["fused"].shape[1])
        post_adapter = FeatureOnlyPostAdapter(
            fused_channels, args.post_hidden_channels
        ).to(device)
    resume_epoch, best, history = 0, float("inf"), []
    if args.resume_adapter_checkpoint:
        resume_epoch, best, history = _restore_best_checkpoint_for_warm_resume(
            checkpoint_path=args.resume_adapter_checkpoint,
            stage=args.stage,
            adapters=adapters,
            post_adapter=post_adapter,
            output=output,
            device=device,
        )
        if resume_epoch >= args.epochs:
            raise ValueError(
                f"resume epoch {resume_epoch} is not below requested epochs {args.epochs}"
            )
        print(
            f"warm_resume stage={args.stage} checkpoint={args.resume_adapter_checkpoint} "
            f"saved_epoch={resume_epoch} next_epoch={resume_epoch + 1} "
            "optimizer_state=fresh rng_state=fresh",
            flush=True,
        )
    trainable = _configure_stage(args.stage, adapters, post_adapter)
    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, weight_decay=args.weight_decay
    )
    metadata = {
        "mode": "tfpp_disentangled_sensor_feature_adapter",
        "stage": args.stage,
        "stage_channels": stage_channels,
        "image_anchor_size": [config.img_vert_anchors, config.img_horz_anchors],
        "lidar_anchor_size": [config.lidar_vert_anchors, config.lidar_horz_anchors],
        "actual_pose": args.actual_pose,
        "canonical_pose": args.canonical_pose,
        "actual_lidar_pose": args.actual_lidar_pose,
        "canonical_lidar_pose": args.canonical_lidar_pose,
        "actual_fov": args.actual_fov,
        "canonical_fov": args.canonical_fov,
        "camera_condition_mode": args.camera_condition_mode,
        "camera_depth_bins": args.camera_depth_bins,
        "camera_min_depth": args.camera_min_depth,
        "camera_max_depth": args.camera_max_depth,
        "camera_depth_spacing": args.camera_depth_spacing,
        "lidar_condition_mode": args.lidar_condition_mode,
        "use_lidar_pose_condition": not args.no_lidar_pose_condition,
        "tfpp_load_info": load_info,
        "split_mode": split_mode,
        "train_samples": int(len(train_indices)),
        "val_samples": int(len(val_indices)),
        "camera_adapter_checkpoint": args.camera_adapter_checkpoint,
        "lidar_adapter_checkpoint": args.lidar_adapter_checkpoint,
        "warm_resume_checkpoint": args.resume_adapter_checkpoint,
        "warm_resume_epoch": resume_epoch,
        "optimizer_state_resumed": False,
        "args": vars(args),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    installed = install_sensor_feature_adapters(net, adapters)
    stale, started = 0, time.time()
    try:
        for epoch in range(resume_epoch + 1, args.epochs + 1):
            train_metrics = _run_epoch(
                stage=args.stage,
                adapters=adapters,
                post_adapter=post_adapter,
                trainable=trainable,
                net=net,
                config=config,
                loader=loaders["train"],
                optimizer=optimizer,
                device=device,
                args=args,
                train=True,
                epoch=epoch,
            )
            with torch.no_grad():
                val_metrics = _run_epoch(
                    stage=args.stage,
                    adapters=adapters,
                    post_adapter=post_adapter,
                    trainable=trainable,
                    net=net,
                    config=config,
                    loader=loaders["val"],
                    optimizer=None,
                    device=device,
                    args=args,
                    train=False,
                    epoch=epoch,
                )
            selection = (
                val_metrics["loss"]
                if args.selection_metric == "loss"
                else float(args.selection_checkpoint_weight) * val_metrics["checkpoint"]
                + float(args.selection_speed_weight) * val_metrics["speed"]
            )
            history.append(
                {
                    "epoch": epoch,
                    "train": train_metrics,
                    "val": val_metrics,
                    "selection_metric": args.selection_metric,
                    "selection_value": selection,
                }
            )
            (output / "history.json").write_text(
                json.dumps(history, indent=2), encoding="utf-8"
            )
            print(
                f"stage={args.stage} epoch={epoch:03d} "
                f"train={train_metrics['loss']:.6f} val={val_metrics['loss']:.6f} "
                f"selection={selection:.6f}",
                flush=True,
            )
            if selection < best - args.early_stop_min_delta:
                best, stale = selection, 0
                state = {
                    "mode": metadata["mode"],
                    "stage": args.stage,
                    "camera_model_state": (
                        adapters.camera.state_dict()
                        if args.stage in ("camera", "post")
                        else None
                    ),
                    "lidar_model_state": (
                        adapters.lidar.state_dict()
                        if args.stage in ("lidar", "post")
                        else None
                    ),
                    "post_model_state": (
                        post_adapter.state_dict() if post_adapter is not None else None
                    ),
                    "metadata": metadata,
                    "epoch": epoch,
                    "val": val_metrics,
                    "selection_metric": args.selection_metric,
                    "selection_value": selection,
                }
                torch.save(state, output / "best_model.pt")
            else:
                stale += 1
                if stale >= args.early_stop_patience:
                    print(f"early_stop epoch={epoch} best={best:.6f}", flush=True)
                    break
    finally:
        restore_sensor_feature_adapters(net, installed)
    print(
        json.dumps(
            {
                "stage": args.stage,
                "best_selection": best,
                "epochs": len(history),
                "elapsed_sec": time.time() - started,
            },
            indent=2,
        ),
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train separated TFv5 camera, LiDAR, then feature-only post adapters."
    )
    parser.add_argument("--stage", choices=("camera", "lidar", "post"), required=True)
    parser.add_argument("--pdm-dual-root", required=True)
    parser.add_argument("--target-cache", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--garage-root", required=True)
    parser.add_argument("--team-config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--camera-adapter-checkpoint", default="")
    parser.add_argument("--lidar-adapter-checkpoint", default="")
    parser.add_argument(
        "--resume-adapter-checkpoint",
        default="",
        help=(
            "Warm-resume from saved best adapter weights. The optimizer and RNG state "
            "restart because legacy checkpoints did not save them."
        ),
    )
    parser.add_argument("--source-image-dir", required=True)
    parser.add_argument("--target-image-dir", default="rgb_canonical")
    parser.add_argument("--source-lidar-dir", required=True)
    parser.add_argument("--target-lidar-dir", default="lidar_canonical")
    parser.add_argument("--image-size", type=int, nargs=2, default=[1024, 512])
    parser.add_argument("--lidar-size", type=int, default=256)
    parser.add_argument(
        "--actual-pose", type=_parse_pose, default=_parse_pose("1.25,0,1.95,0,0,0")
    )
    parser.add_argument(
        "--canonical-pose", type=_parse_pose, default=_parse_pose("-1.5,0,2.0,0,0,0")
    )
    parser.add_argument(
        "--actual-lidar-pose",
        type=_parse_pose,
        default=_parse_pose("0.2,0,2.35,0,0,-90"),
    )
    parser.add_argument(
        "--canonical-lidar-pose",
        type=_parse_pose,
        default=_parse_pose("0,0,2.5,0,0,-90"),
    )
    parser.add_argument("--actual-fov", type=float, default=110.0)
    parser.add_argument("--canonical-fov", type=float, default=110.0)
    parser.add_argument("--sensor-hidden-channels", type=int, default=64)
    parser.add_argument(
        "--camera-condition-mode",
        choices=("delta10", "plucker_delta6", "depth_warp"),
        default="delta10",
        help=(
            "Camera adaptation path. depth_warp learns a depth distribution over "
            "calibration-defined epipolar samples before residual refinement."
        ),
    )
    parser.add_argument("--camera-depth-bins", type=int, default=16)
    parser.add_argument("--camera-min-depth", type=float, default=2.0)
    parser.add_argument("--camera-max-depth", type=float, default=80.0)
    parser.add_argument(
        "--camera-depth-spacing", choices=("log", "linear", "inverse"), default="log"
    )
    parser.add_argument("--post-hidden-channels", type=int, default=64)
    parser.add_argument(
        "--lidar-condition-mode",
        choices=("distribution", "geometry_delta", "signed_delta2"),
        default="distribution",
        help=(
            "distribution preserves legacy D/O checkpoints; geometry_delta adds "
            "known pose conditioning and a paired-training observation-delta predictor."
        ),
    )
    parser.add_argument("--no-lidar-pose-condition", action="store_true")
    parser.add_argument("--feature-weight", type=float, default=1.0)
    parser.add_argument("--cosine-weight", type=float, default=0.1)
    parser.add_argument("--checkpoint-weight", type=float, default=0.5)
    parser.add_argument("--speed-weight", type=float, default=0.2)
    parser.add_argument("--residual-weight", type=float, default=0.001)
    parser.add_argument("--lidar-delta-density-weight", type=float, default=0.1)
    parser.add_argument("--lidar-delta-mask-weight", type=float, default=0.05)
    parser.add_argument("--lidar-delta-occupancy-weight", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--split-mode", choices=("auto", "episode", "temporal"), default="auto")
    parser.add_argument("--max-dataset-samples", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--log-every-batches", type=int, default=100)
    parser.add_argument("--selection-metric", choices=("loss", "policy"), default="policy")
    parser.add_argument("--selection-checkpoint-weight", type=float, default=1.0)
    parser.add_argument("--selection-speed-weight", type=float, default=1.0)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    train(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
