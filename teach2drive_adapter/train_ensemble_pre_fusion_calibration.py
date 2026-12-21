from __future__ import annotations

import argparse
import json
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .cache_transfuserpp_se3_pair_features import PdmLiteDualSensorDataset
from .calibration_conditioning import (
    MultiStageSensorCalibrationConditioner,
    calibration_conditioned_gpt_forward,
)
from .train_ensemble_spatial_calibration import PolicyCalibrationCache, planner_from_fused
from .train_spatial_calibration_adapter import SpatialCalibrationAdapter, _parse_pose
from .train_transfuserpp_feature_then_fusion_adapter import _split_by_episode
from .transfuserpp_bridge import load_transfuserpp, prepare_transfuserpp_inputs


class SourcePolicyDataset(Dataset):
    """Shifted raw inputs aligned with frozen source/canonical policy caches."""

    def __init__(
        self,
        raw: PdmLiteDualSensorDataset,
        source: PolicyCalibrationCache,
        target: PolicyCalibrationCache,
        indices: np.ndarray,
    ) -> None:
        if not np.array_equal(source.episode, target.episode) or not np.array_equal(
            source.frame, target.frame
        ):
            raise ValueError("source/target policy caches are not aligned")
        raw_episode = np.asarray([sample[0] for sample in raw.samples], dtype=np.int64)
        raw_frame = np.asarray([sample[1] for sample in raw.samples], dtype=np.int64)
        if not np.array_equal(raw_episode, source.episode) or not np.array_equal(
            raw_frame, source.frame
        ):
            raise ValueError("raw PDM-Lite samples and policy caches are not aligned")
        self.raw = raw
        self.source = source
        self.target = target
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        sample = self.raw.load_source(index)
        sample.update(
            {
                "source_fused": torch.from_numpy(
                    np.array(self.source.arrays["fused"][index], copy=True)
                ),
                "source_checkpoint": torch.from_numpy(
                    np.array(self.source.arrays["checkpoint"][index], copy=True)
                ),
                "source_speed": torch.from_numpy(
                    np.array(self.source.arrays["speed_logits"][index], copy=True)
                ),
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


def _install_pre_fusion_conditioner(net, conditioner):
    """Replace only GPT forward calls; all released TF++ weights stay frozen."""

    originals = []
    for index, gpt in enumerate(net.backbone.transformers):
        originals.append(gpt.forward)
        stage_name = f"layer_{index}"

        def conditioned_forward(module, image_tensor, lidar_tensor, *, _stage=stage_name):
            image_h, image_w = (int(value) for value in image_tensor.shape[2:4])
            if bool(module.lidar_video):
                lidar_h, lidar_w = (int(value) for value in lidar_tensor.shape[3:5])
                time_frames = int(module.lidar_time_frames)
            else:
                lidar_h, lidar_w = (int(value) for value in lidar_tensor.shape[2:4])
                time_frames = 1
            image_bias, lidar_bias = conditioner(
                _stage,
                image_h,
                image_w,
                lidar_h,
                lidar_w,
                lidar_time_frames=time_frames,
                device=image_tensor.device,
                dtype=image_tensor.dtype,
            )
            return calibration_conditioned_gpt_forward(
                module,
                image_tensor,
                lidar_tensor,
                image_bias,
                lidar_bias,
            )

        gpt.forward = types.MethodType(conditioned_forward, gpt)
    return originals


def _restore_pre_fusion_conditioner(net, originals) -> None:
    for gpt, original in zip(net.backbone.transformers, originals):
        gpt.forward = original


def _split_indices(cache: PolicyCalibrationCache, args) -> tuple[np.ndarray, np.ndarray, str]:
    unique_episodes = np.unique(cache.episode)
    split_mode = args.split_mode
    if split_mode == "auto":
        split_mode = "episode" if len(unique_episodes) >= 2 else "temporal"
    if split_mode == "episode":
        if len(unique_episodes) < 2:
            raise ValueError("episode split requires at least two routes")
        train_indices, val_indices = _split_by_episode(
            cache.episode, args.val_ratio, args.seed
        )
    else:
        count = int(len(cache.episode))
        val_count = min(max(1, int(round(count * args.val_ratio))), count - 1)
        train_indices = np.arange(0, count - val_count, dtype=np.int64)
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


def _calibration_bias_l1(conditioner: MultiStageSensorCalibrationConditioner) -> torch.Tensor:
    values = []
    for encoder in list(conditioner.camera.values()) + list(conditioner.lidar.values()):
        values.append(encoder.net[-1].weight.abs().mean())
    return torch.stack(values).mean()


def _run_epoch(
    conditioner,
    post_adapter,
    net,
    config,
    loader,
    optimizer,
    device,
    args,
    train: bool,
    epoch: int,
):
    conditioner.train(train)
    if post_adapter is not None:
        post_adapter.train(train)
    names = (
        "loss",
        "feature",
        "cosine",
        "checkpoint",
        "speed",
        "residual",
        "bias",
        "input_feature_l1",
        "adapted_feature_l1",
        "base_checkpoint_l1",
        "adapted_checkpoint_l1",
        "base_speed_kl",
        "adapted_speed_kl",
    )
    totals = {name: 0.0 for name in names}
    totals["samples"] = 0
    phase = "train" if train else "val"
    for step, batch in enumerate(loader, 1):
        scalar = batch["scalar"].to(device, non_blocking=True).float()
        camera = batch["camera"].to(device, non_blocking=True).float()
        lidar = batch["lidar"].to(device, non_blocking=True).float()
        command = batch["command"].to(device, non_blocking=True).float()
        cached = {
            name: batch[name].to(device, non_blocking=True).float()
            for name in (
                "source_fused",
                "source_checkpoint",
                "source_speed",
                "target_fused",
                "target_checkpoint",
                "target_speed",
            )
        }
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
            _features, fused, _image_grid = net.backbone(inputs["rgb"], inputs["lidar_bev"])
            if post_adapter is not None:
                fused = post_adapter.adapt("fused", fused)
            checkpoint, speed_logits = planner_from_fused(
                net,
                config,
                fused,
                inputs["target_point"],
                inputs["ego_vel"],
                inputs["command"],
            )
            feature_loss = F.smooth_l1_loss(fused, cached["target_fused"])
            cosine_loss = 1.0 - F.cosine_similarity(
                fused.mean((2, 3)), cached["target_fused"].mean((2, 3)), dim=1
            ).mean()
            checkpoint_loss = F.smooth_l1_loss(checkpoint, cached["target_checkpoint"])
            speed_loss = F.kl_div(
                F.log_softmax(speed_logits, dim=1),
                F.softmax(cached["target_speed"], dim=1),
                reduction="batchmean",
            )
            residual_loss = torch.mean(torch.abs(fused - cached["source_fused"]))
            bias_loss = _calibration_bias_l1(conditioner)
            loss = (
                float(args.feature_weight) * feature_loss
                + float(args.cosine_weight) * cosine_loss
                + float(args.checkpoint_weight) * checkpoint_loss
                + float(args.speed_weight) * speed_loss
                + float(args.residual_weight) * residual_loss
                + float(args.bias_weight) * bias_loss
            )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                parameters = list(conditioner.parameters())
                if post_adapter is not None:
                    parameters.extend(post_adapter.parameters())
                nn.utils.clip_grad_norm_(parameters, float(args.grad_clip))
                optimizer.step()
        with torch.no_grad():
            target_probs = F.softmax(cached["target_speed"], dim=1)
            metrics = {
                "loss": loss,
                "feature": feature_loss,
                "cosine": cosine_loss,
                "checkpoint": checkpoint_loss,
                "speed": speed_loss,
                "residual": residual_loss,
                "bias": bias_loss,
                "input_feature_l1": torch.mean(
                    torch.abs(cached["source_fused"] - cached["target_fused"])
                ),
                "adapted_feature_l1": torch.mean(torch.abs(fused - cached["target_fused"])),
                "base_checkpoint_l1": torch.mean(
                    torch.abs(cached["source_checkpoint"] - cached["target_checkpoint"])
                ),
                "adapted_checkpoint_l1": torch.mean(
                    torch.abs(checkpoint - cached["target_checkpoint"])
                ),
                "base_speed_kl": F.kl_div(
                    F.log_softmax(cached["source_speed"], dim=1),
                    target_probs,
                    reduction="batchmean",
                ),
                "adapted_speed_kl": F.kl_div(
                    F.log_softmax(speed_logits, dim=1), target_probs, reduction="batchmean"
                ),
            }
        batch_size = int(scalar.shape[0])
        for name, value in metrics.items():
            totals[name] += float(value.detach()) * batch_size
        totals["samples"] += batch_size
        if step % int(args.log_every_batches) == 0 or step == len(loader):
            seen = max(totals["samples"], 1)
            print(
                f"epoch={epoch:03d} phase={phase} batch={step:04d}/{len(loader):04d} "
                f"loss={totals['loss']/seen:.6f} feature={totals['feature']/seen:.6f} "
                f"checkpoint={totals['checkpoint']/seen:.6f} speed={totals['speed']/seen:.6f}",
                flush=True,
            )
    samples = max(totals.pop("samples"), 1)
    return {name: value / samples for name, value in totals.items()}


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.out_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    source = PolicyCalibrationCache(args.source_cache)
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
    train_indices, val_indices, split_mode = _split_indices(source, args)
    loaders = {
        "train": DataLoader(
            SourcePolicyDataset(raw, source, target, train_indices),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        ),
        "val": DataLoader(
            SourcePolicyDataset(raw, source, target, val_indices),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        ),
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
    stage_channels = {
        f"layer_{index}": int(gpt.n_embd)
        for index, gpt in enumerate(net.backbone.transformers)
    }
    stage_lidar_time_frames = {
        f"layer_{index}": int(gpt.lidar_time_frames) if bool(gpt.lidar_video) else 1
        for index, gpt in enumerate(net.backbone.transformers)
    }
    conditioner = MultiStageSensorCalibrationConditioner(
        stage_channels,
        actual_camera_pose=args.actual_pose,
        canonical_camera_pose=args.canonical_pose,
        actual_lidar_pose=args.actual_lidar_pose,
        canonical_lidar_pose=args.canonical_lidar_pose,
        actual_fov_deg=args.actual_fov,
        canonical_fov_deg=args.canonical_fov,
        hidden_dim=args.pre_hidden_dim,
    ).to(device)
    post_adapter = None
    post_feature_shapes: dict[str, list[int]] = {}
    if args.variant == "pre_post":
        fused_shape = tuple(int(value) for value in source.arrays["fused"].shape[1:])
        post_feature_shapes = {"fused": list(fused_shape)}
        post_adapter = SpatialCalibrationAdapter(
            {"fused": fused_shape},
            args.actual_pose,
            args.canonical_pose,
            actual_fov=args.actual_fov,
            canonical_fov=args.canonical_fov,
            hidden_channels=args.post_hidden_channels,
            actual_lidar_pose=args.actual_lidar_pose,
            canonical_lidar_pose=args.canonical_lidar_pose,
        ).to(device)
    parameters = list(conditioner.parameters())
    if post_adapter is not None:
        parameters.extend(post_adapter.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    metadata = {
        "mode": "tfpp_sensor_se3_placement_ablation",
        "variant": args.variant,
        "stage_channels": stage_channels,
        "stage_lidar_time_frames": stage_lidar_time_frames,
        "pre_fusion_camera_features": 10,
        "pre_fusion_lidar_features": 6,
        "post_fusion_features": 16 if post_adapter is not None else 0,
        "post_feature_shapes": post_feature_shapes,
        "actual_pose": args.actual_pose,
        "canonical_pose": args.canonical_pose,
        "actual_lidar_pose": args.actual_lidar_pose,
        "canonical_lidar_pose": args.canonical_lidar_pose,
        "actual_fov": args.actual_fov,
        "canonical_fov": args.canonical_fov,
        "tfpp_load_info": load_info,
        "split_mode": split_mode,
        "train_samples": int(len(train_indices)),
        "val_samples": int(len(val_indices)),
        "args": vars(args),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    originals = _install_pre_fusion_conditioner(net, conditioner)
    best, stale, history, started = float("inf"), 0, [], time.time()
    try:
        for epoch in range(1, args.epochs + 1):
            train_metrics = _run_epoch(
                conditioner,
                post_adapter,
                net,
                config,
                loaders["train"],
                optimizer,
                device,
                args,
                True,
                epoch,
            )
            with torch.no_grad():
                val_metrics = _run_epoch(
                    conditioner,
                    post_adapter,
                    net,
                    config,
                    loaders["val"],
                    None,
                    device,
                    args,
                    False,
                    epoch,
                )
            if args.selection_metric == "loss":
                selection = val_metrics["loss"]
            else:
                checkpoint_ratio = val_metrics["adapted_checkpoint_l1"] / max(
                    val_metrics["base_checkpoint_l1"], 1e-12
                )
                speed_ratio = val_metrics["adapted_speed_kl"] / max(
                    val_metrics["base_speed_kl"], 1e-12
                )
                selection = (
                    args.selection_checkpoint_weight * checkpoint_ratio
                    + args.selection_speed_weight * speed_ratio
                ) / max(
                    args.selection_checkpoint_weight + args.selection_speed_weight, 1e-12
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
                f"epoch={epoch:03d} train={train_metrics['loss']:.6f} "
                f"val={val_metrics['loss']:.6f} selection={selection:.6f} "
                f"feature_recovery={1-val_metrics['adapted_feature_l1']/max(val_metrics['input_feature_l1'],1e-12):.3f} "
                f"checkpoint_recovery={1-val_metrics['adapted_checkpoint_l1']/max(val_metrics['base_checkpoint_l1'],1e-12):.3f}",
                flush=True,
            )
            if selection < best - args.early_stop_min_delta:
                best, stale = selection, 0
                state = {
                    "pre_model_state": conditioner.state_dict(),
                    "post_model_state": post_adapter.state_dict() if post_adapter is not None else None,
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
        _restore_pre_fusion_conditioner(net, originals)
    print(
        json.dumps(
            {
                "variant": args.variant,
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
        description="Train exact end-to-end pre-fusion or pre+post TF++ calibration adapters."
    )
    parser.add_argument("--variant", choices=("pre_only", "pre_post"), required=True)
    parser.add_argument("--pdm-dual-root", required=True)
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--target-cache", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--garage-root", required=True)
    parser.add_argument("--team-config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-image-dir", default="rgb")
    parser.add_argument("--target-image-dir", default="rgb_canonical")
    parser.add_argument("--source-lidar-dir", default="lidar")
    parser.add_argument("--target-lidar-dir", default="lidar_canonical")
    parser.add_argument("--image-size", type=int, nargs=2, default=[1024, 512])
    parser.add_argument("--lidar-size", type=int, default=256)
    parser.add_argument("--actual-pose", type=_parse_pose, default=_parse_pose("1.25,0,1.95,0,0,0"))
    parser.add_argument("--canonical-pose", type=_parse_pose, default=_parse_pose("-1.5,0,2.0,0,0,0"))
    parser.add_argument("--actual-lidar-pose", type=_parse_pose, default=_parse_pose("0.2,0,2.35,0,0,-90"))
    parser.add_argument("--canonical-lidar-pose", type=_parse_pose, default=_parse_pose("0,0,2.5,0,0,-90"))
    parser.add_argument("--actual-fov", type=float, default=110.0)
    parser.add_argument("--canonical-fov", type=float, default=110.0)
    parser.add_argument("--pre-hidden-dim", type=int, default=64)
    parser.add_argument("--post-hidden-channels", type=int, default=64)
    parser.add_argument("--feature-weight", type=float, default=1.0)
    parser.add_argument("--cosine-weight", type=float, default=0.1)
    parser.add_argument("--checkpoint-weight", type=float, default=0.5)
    parser.add_argument("--speed-weight", type=float, default=0.2)
    parser.add_argument("--residual-weight", type=float, default=0.001)
    parser.add_argument("--bias-weight", type=float, default=0.0001)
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
    parser.add_argument("--selection-metric", choices=("loss", "policy_balanced"), default="loss")
    parser.add_argument("--selection-checkpoint-weight", type=float, default=1.0)
    parser.add_argument("--selection-speed-weight", type=float, default=1.0)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    train(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
