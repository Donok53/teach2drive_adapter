from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .calibration_conditioning import MultiStageCalibrationConditioner, calibration_conditioned_gpt_forward
from .train_transfuserpp_feature_then_fusion_adapter import FeatureFusionCache, _split_by_episode
from .transfuserpp_bridge import load_transfuserpp


def _parse_pose(raw: str) -> list[float]:
    values = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if len(values) != 6:
        raise argparse.ArgumentTypeError("pose must be x,y,z,roll,pitch,yaw")
    return values


class FusionPairDataset(Dataset):
    def __init__(self, source: FeatureFusionCache, target: FeatureFusionCache, indices: np.ndarray):
        if not np.array_equal(source.sample_episode, target.sample_episode) or not np.array_equal(source.sample_frame, target.sample_frame):
            raise ValueError("source/target feature caches are not aligned")
        self.source = source
        self.target = target
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        names = self.source.stage_names
        return {
            "source": {name: torch.from_numpy(np.array(self.source.features[name][index], copy=True)) for name in names},
            "target": {name: torch.from_numpy(np.array(self.target.features[name][index], copy=True)) for name in names},
        }


def _run_epoch(conditioner, gpts, loader, optimizer, device, args, train: bool) -> dict[str, float]:
    conditioner.train(train)
    totals = {
        "loss": 0.0,
        "image": 0.0,
        "lidar": 0.0,
        "cosine": 0.0,
        "bias": 0.0,
        "base_image": 0.0,
        "base_lidar": 0.0,
        "base_cosine": 0.0,
        "samples": 0.0,
    }
    for batch in loader:
        batch_size = int(next(iter(batch["source"].values())).shape[0])
        image_loss = torch.zeros((), device=device)
        lidar_loss = torch.zeros((), device=device)
        cosine_loss = torch.zeros((), device=device)
        bias_loss = torch.zeros((), device=device)
        base_image_loss = torch.zeros((), device=device)
        base_lidar_loss = torch.zeros((), device=device)
        base_cosine_loss = torch.zeros((), device=device)
        for index, gpt in enumerate(gpts):
            image_name = f"layer_{index}_image"
            lidar_name = f"layer_{index}_lidar"
            source_image = batch["source"][image_name].to(device, non_blocking=True).float()
            source_lidar = batch["source"][lidar_name].to(device, non_blocking=True).float()
            target_image = batch["target"][image_name].to(device, non_blocking=True).float()
            target_lidar = batch["target"][lidar_name].to(device, non_blocking=True).float()
            with torch.no_grad():
                teacher_image, teacher_lidar = gpt(target_image, target_lidar)
                if not train:
                    base_image, base_lidar = gpt(source_image, source_lidar)
                    base_image_loss = base_image_loss + F.smooth_l1_loss(base_image, teacher_image)
                    base_lidar_loss = base_lidar_loss + F.smooth_l1_loss(base_lidar, teacher_lidar)
                    base_cosine_loss = base_cosine_loss + (
                        1.0 - F.cosine_similarity(base_image, teacher_image, dim=1).mean()
                    )
            bias = conditioner(
                image_name,
                int(source_image.shape[-2]),
                int(source_image.shape[-1]),
                device=device,
                dtype=source_image.dtype,
            )
            student_image, student_lidar = calibration_conditioned_gpt_forward(
                gpt, source_image, source_lidar, bias
            )
            image_loss = image_loss + F.smooth_l1_loss(student_image, teacher_image)
            lidar_loss = lidar_loss + F.smooth_l1_loss(student_lidar, teacher_lidar)
            cosine_loss = cosine_loss + (
                1.0 - F.cosine_similarity(student_image, teacher_image, dim=1).mean()
            )
            bias_loss = bias_loss + bias.abs().mean()
        count = max(len(gpts), 1)
        image_loss, lidar_loss = image_loss / count, lidar_loss / count
        cosine_loss, bias_loss = cosine_loss / count, bias_loss / count
        base_image_loss = base_image_loss / count
        base_lidar_loss = base_lidar_loss / count
        base_cosine_loss = base_cosine_loss / count
        loss = (
            float(args.image_weight) * image_loss
            + float(args.lidar_weight) * lidar_loss
            + float(args.cosine_weight) * cosine_loss
            + float(args.bias_weight) * bias_loss
        )
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(conditioner.parameters(), float(args.grad_clip))
            optimizer.step()
        for name, value in (
            ("loss", loss), ("image", image_loss), ("lidar", lidar_loss),
            ("cosine", cosine_loss), ("bias", bias_loss),
            ("base_image", base_image_loss), ("base_lidar", base_lidar_loss),
            ("base_cosine", base_cosine_loss),
        ):
            totals[name] += float(value.detach()) * batch_size
        totals["samples"] += batch_size
    samples = max(totals.pop("samples"), 1.0)
    return {name: value / samples for name, value in totals.items()}


def train(args: argparse.Namespace) -> None:
    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    source = FeatureFusionCache(args.source_cache)
    target = FeatureFusionCache(args.target_cache)
    required = [f"layer_{idx}_{modality}" for idx in range(4) for modality in ("image", "lidar")]
    missing = [name for name in required if name not in source.features or name not in target.features]
    if missing:
        raise ValueError(f"cache lacks fusion input features: {missing}")
    unique_episodes = np.unique(source.sample_episode.astype(np.int64))
    split_mode = args.split_mode
    if split_mode == "auto":
        split_mode = "episode" if len(unique_episodes) >= 2 else "temporal"
    if split_mode == "episode":
        if len(unique_episodes) < 2:
            raise ValueError("episode split requires at least two episodes; use --split-mode temporal for a smoke test")
        train_idx, val_idx = _split_by_episode(source.sample_episode, args.val_ratio, args.seed)
    else:
        indices = np.arange(len(source.sample_episode), dtype=np.int64)
        val_count = max(1, int(round(len(indices) * float(args.val_ratio))))
        train_idx, val_idx = indices[:-val_count], indices[-val_count:]
        if len(train_idx) == 0:
            raise ValueError("temporal split produced no training samples")
        print(
            f"warning: temporal train/val split is for pipeline validation only "
            f"(train={len(train_idx)} val={len(val_idx)})",
            flush=True,
        )
    if args.max_train_samples > 0:
        train_idx = train_idx[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_idx = val_idx[: args.max_val_samples]
    loaders = {
        "train": DataLoader(FusionPairDataset(source, target, train_idx), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True),
        "val": DataLoader(FusionPairDataset(source, target, val_idx), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True),
    }
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    net, _, load_info = load_transfuserpp(args.garage_root, args.team_config, device=device, checkpoint=args.checkpoint)
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    gpts = list(net.backbone.transformers)
    stage_channels = {f"layer_{idx}_image": int(gpt.n_embd) for idx, gpt in enumerate(gpts)}
    conditioner = MultiStageCalibrationConditioner(
        stage_channels,
        actual_pose=args.actual_pose,
        canonical_pose=args.canonical_pose,
        actual_fov_deg=args.actual_fov,
        canonical_fov_deg=args.canonical_fov,
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(conditioner.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    metadata = {
        "mode": "tfpp_calibration_conditioned_fusion_gpt",
        "stage_channels": stage_channels,
        "actual_pose": args.actual_pose,
        "canonical_pose": args.canonical_pose,
        "actual_fov": args.actual_fov,
        "canonical_fov": args.canonical_fov,
        "tfpp_load_info": load_info,
        "split_mode": split_mode,
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "args": vars(args),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    best, stale, history = float("inf"), 0, []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_metrics = _run_epoch(conditioner, gpts, loaders["train"], optimizer, device, args, train=True)
        with torch.no_grad():
            val_metrics = _run_epoch(conditioner, gpts, loaders["val"], None, device, args, train=False)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            f"epoch={epoch:03d} train={train_metrics['loss']:.6f} val={val_metrics['loss']:.6f} "
            f"image={val_metrics['image']:.6f} lidar={val_metrics['lidar']:.6f} "
            f"cosine={val_metrics['cosine']:.6f} bias={val_metrics['bias']:.6f} "
            f"base_image={val_metrics['base_image']:.6f} "
            f"image_recovery={1.0 - val_metrics['image'] / max(val_metrics['base_image'], 1e-12):.3f}",
            flush=True,
        )
        if val_metrics["loss"] < best - args.early_stop_min_delta:
            best, stale = val_metrics["loss"], 0
            torch.save({"model_state": conditioner.state_dict(), "metadata": metadata, "epoch": epoch, "val": val_metrics}, out / "best_model.pt")
        else:
            stale += 1
            if stale >= args.early_stop_patience:
                break
    print(json.dumps({"out_dir": str(out), "best_val": best, "epochs": len(history), "elapsed_sec": time.time() - start}, indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train calibration-conditioned TF++ fusion positions.")
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--target-cache", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--garage-root", required=True)
    parser.add_argument("--team-config", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--actual-pose", type=_parse_pose, default=_parse_pose("1.25,0,1.95,0,0,0"))
    parser.add_argument("--canonical-pose", type=_parse_pose, default=_parse_pose("-1.5,0,2.0,0,0,0"))
    parser.add_argument("--actual-fov", type=float, default=110.0)
    parser.add_argument("--canonical-fov", type=float, default=110.0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--image-weight", type=float, default=1.0)
    parser.add_argument("--lidar-weight", type=float, default=1.0)
    parser.add_argument("--cosine-weight", type=float, default=0.1)
    parser.add_argument("--bias-weight", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--early-stop-patience", type=int, default=6)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split-mode", choices=("auto", "episode", "temporal"), default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    train(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
