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

from .calibration_conditioning import calibration_delta_ray_features, lidar_pose_delta_features
from .train_transfuserpp_feature_then_fusion_adapter import FeatureFusionCache, _split_by_episode


def _parse_pose(raw: str) -> list[float]:
    values = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if len(values) != 6:
        raise argparse.ArgumentTypeError("pose must be x,y,z,roll,pitch,yaw")
    return values


class SpatialCalibrationResidual(nn.Module):
    """Spatially varying, always-on residual conditioned by known SE(3) rays."""

    def __init__(
        self,
        channels: int,
        height: int,
        width: int,
        actual_pose: list[float],
        canonical_pose: list[float],
        actual_fov: float,
        canonical_fov: float,
        hidden_channels: int,
        actual_lidar_pose: list[float] | None = None,
        canonical_lidar_pose: list[float] | None = None,
    ) -> None:
        super().__init__()
        hidden = int(hidden_channels)
        geometry = calibration_delta_ray_features(
            int(height),
            int(width),
            actual_pose,
            canonical_pose,
            actual_fov_deg=float(actual_fov),
            canonical_fov_deg=float(canonical_fov),
        )
        if (actual_lidar_pose is None) != (canonical_lidar_pose is None):
            raise ValueError("actual and canonical LiDAR poses must be provided together")
        if actual_lidar_pose is not None:
            geometry = torch.cat(
                (
                    geometry,
                    lidar_pose_delta_features(
                        int(height),
                        int(width),
                        actual_lidar_pose,
                        canonical_lidar_pose,
                    ),
                ),
                dim=-1,
            )
        geometry = geometry.permute(2, 0, 1).contiguous()
        self.register_buffer("geometry", geometry, persistent=True)
        self.feature_projection = nn.Conv2d(int(channels), hidden, kernel_size=1)
        self.geometry_projection = nn.Conv2d(int(geometry.shape[0]), hidden, kernel_size=1, bias=False)
        self.body = nn.Sequential(
            nn.GroupNorm(min(16, hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.output = nn.Conv2d(hidden, int(channels), kernel_size=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        geometry = self.geometry.to(device=features.device, dtype=features.dtype).unsqueeze(0)
        hidden = self.feature_projection(features) + self.geometry_projection(geometry)
        return features + self.output(self.body(hidden))


class SpatialCalibrationAdapter(nn.Module):
    def __init__(
        self,
        feature_shapes: dict[str, tuple[int, int, int]],
        actual_pose: list[float],
        canonical_pose: list[float],
        actual_fov: float = 110.0,
        canonical_fov: float = 110.0,
        hidden_channels: int = 64,
        actual_lidar_pose: list[float] | None = None,
        canonical_lidar_pose: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.feature_names = tuple(feature_shapes)
        self.adapters = nn.ModuleDict(
            {
                name: SpatialCalibrationResidual(
                    channels=shape[0],
                    height=shape[1],
                    width=shape[2],
                    actual_pose=actual_pose,
                    canonical_pose=canonical_pose,
                    actual_fov=actual_fov,
                    canonical_fov=canonical_fov,
                    hidden_channels=hidden_channels,
                    actual_lidar_pose=actual_lidar_pose,
                    canonical_lidar_pose=canonical_lidar_pose,
                )
                for name, shape in feature_shapes.items()
            }
        )

    def adapt(self, name: str, features: torch.Tensor) -> torch.Tensor:
        return self.adapters[str(name)](features)

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: self.adapters[name](features[name]) for name in self.feature_names}


class CalibrationPairDataset(Dataset):
    def __init__(
        self,
        source: FeatureFusionCache,
        target: FeatureFusionCache,
        indices: np.ndarray,
        feature_names: tuple[str, ...],
    ) -> None:
        if not np.array_equal(source.sample_episode, target.sample_episode):
            raise ValueError("source/target episode indices are not aligned")
        if not np.array_equal(source.sample_frame, target.sample_frame):
            raise ValueError("source/target frame indices are not aligned")
        self.source = source
        self.target = target
        self.indices = np.asarray(indices, dtype=np.int64)
        self.feature_names = feature_names

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        return {
            "source": {
                name: torch.from_numpy(np.array(self.source.features[name][index], copy=True))
                for name in self.feature_names
            },
            "target": {
                name: torch.from_numpy(np.array(self.target.features[name][index], copy=True))
                for name in self.feature_names
            },
        }


def _cosine_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(
        prediction.mean(dim=(2, 3)), target.mean(dim=(2, 3)), dim=1
    ).mean()


def _run_epoch(model, loader, optimizer, device, args, train: bool, epoch: int):
    model.train(train)
    totals = {"loss": 0.0, "feature": 0.0, "cosine": 0.0, "residual": 0.0,
              "input_l1": 0.0, "adapted_l1": 0.0, "samples": 0}
    phase = "train" if train else "val"
    for step, batch in enumerate(loader, 1):
        source = {name: tensor.to(device, non_blocking=True).float() for name, tensor in batch["source"].items()}
        target = {name: tensor.to(device, non_blocking=True).float() for name, tensor in batch["target"].items()}
        with torch.set_grad_enabled(train):
            prediction = model(source)
            feature_losses, cosine_losses, residual_losses = [], [], []
            input_l1s, adapted_l1s = [], []
            for name in model.feature_names:
                feature_losses.append(F.smooth_l1_loss(prediction[name], target[name]))
                cosine_losses.append(_cosine_loss(prediction[name], target[name]))
                residual_losses.append(torch.mean(torch.abs(prediction[name] - source[name])))
                input_l1s.append(torch.mean(torch.abs(source[name] - target[name])))
                adapted_l1s.append(torch.mean(torch.abs(prediction[name] - target[name])))
            feature = torch.stack(feature_losses).mean()
            cosine = torch.stack(cosine_losses).mean()
            residual = torch.stack(residual_losses).mean()
            input_l1 = torch.stack(input_l1s).mean()
            adapted_l1 = torch.stack(adapted_l1s).mean()
            loss = feature + float(args.cosine_weight) * cosine + float(args.residual_weight) * residual
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                optimizer.step()
        batch_size = int(next(iter(source.values())).shape[0])
        for name, value in (("loss", loss), ("feature", feature), ("cosine", cosine),
                            ("residual", residual), ("input_l1", input_l1), ("adapted_l1", adapted_l1)):
            totals[name] += float(value.detach()) * batch_size
        totals["samples"] += batch_size
        if int(args.log_every_batches) > 0 and (
            step % int(args.log_every_batches) == 0 or step == len(loader)
        ):
            count = max(totals["samples"], 1)
            print(
                f"epoch={epoch:03d} phase={phase} batch={step:04d}/{len(loader):04d} "
                f"loss={totals['loss']/count:.6f} input_l1={totals['input_l1']/count:.6f} "
                f"adapted_l1={totals['adapted_l1']/count:.6f} "
                f"recovery={1.0-totals['adapted_l1']/max(totals['input_l1'],1e-12):.3f}",
                flush=True,
            )
    samples = max(totals.pop("samples"), 1)
    return {name: value / samples for name, value in totals.items()}


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    source = FeatureFusionCache(args.source_cache)
    target = FeatureFusionCache(args.target_cache)
    image_names = tuple(name for name in source.stage_names if name.endswith("_image"))
    feature_names = (source.fused_name,) if args.fused_only else (*image_names, source.fused_name)
    feature_shapes = {
        name: tuple(int(value) for value in source.features[name].shape[1:])
        for name in feature_names
    }
    train_indices, val_indices = _split_by_episode(source.sample_episode, args.val_ratio, args.seed)
    if args.max_train_samples > 0:
        train_indices = train_indices[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_indices = val_indices[: args.max_val_samples]
    loaders = {
        "train": DataLoader(
            CalibrationPairDataset(source, target, train_indices, feature_names),
            batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
            pin_memory=True, persistent_workers=args.num_workers > 0,
        ),
        "val": DataLoader(
            CalibrationPairDataset(source, target, val_indices, feature_names),
            batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
            pin_memory=True, persistent_workers=args.num_workers > 0,
        ),
    }
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = SpatialCalibrationAdapter(
        feature_shapes,
        args.actual_pose,
        args.canonical_pose,
        actual_fov=args.actual_fov,
        canonical_fov=args.canonical_fov,
        hidden_channels=args.hidden_channels,
        actual_lidar_pose=args.actual_lidar_pose,
        canonical_lidar_pose=args.canonical_lidar_pose,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    metadata = {
        "mode": "tfpp_spatial_se3_calibration_adapter",
        "feature_shapes": {name: list(shape) for name, shape in feature_shapes.items()},
        "feature_names": list(feature_names),
        "fused_only": bool(args.fused_only),
        "actual_pose": args.actual_pose,
        "canonical_pose": args.canonical_pose,
        "actual_fov": args.actual_fov,
        "canonical_fov": args.canonical_fov,
        "actual_lidar_pose": args.actual_lidar_pose,
        "canonical_lidar_pose": args.canonical_lidar_pose,
        "train_samples": int(len(train_indices)),
        "val_samples": int(len(val_indices)),
        "args": vars(args),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    best, stale, history = float("inf"), 0, []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_metrics = _run_epoch(model, loaders["train"], optimizer, device, args, True, epoch)
        with torch.no_grad():
            val_metrics = _run_epoch(model, loaders["val"], None, device, args, False, epoch)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        recovery = 1.0 - val_metrics["adapted_l1"] / max(val_metrics["input_l1"], 1e-12)
        print(
            f"epoch={epoch:03d} train={train_metrics['loss']:.6f} val={val_metrics['loss']:.6f} "
            f"input_l1={val_metrics['input_l1']:.6f} adapted_l1={val_metrics['adapted_l1']:.6f} "
            f"recovery={recovery:.3f}", flush=True,
        )
        if val_metrics["loss"] < best - args.early_stop_min_delta:
            best, stale = val_metrics["loss"], 0
            torch.save(
                {"model_state": model.state_dict(), "metadata": metadata, "epoch": epoch,
                 "val": val_metrics}, out / "best_model.pt"
            )
        else:
            stale += 1
            if stale >= args.early_stop_patience:
                print(f"early_stop epoch={epoch} best_val={best:.6f}", flush=True)
                break
    print(json.dumps({"best_val": best, "epochs": len(history),
                      "elapsed_sec": time.time()-start}, indent=2), flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an always-on spatial SE(3) TF++ feature adapter.")
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--target-cache", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--actual-pose", type=_parse_pose, default=_parse_pose("1.25,0,1.95,0,0,0"))
    parser.add_argument("--canonical-pose", type=_parse_pose, default=_parse_pose("-1.5,0,2.0,0,0,0"))
    parser.add_argument("--actual-fov", type=float, default=110.0)
    parser.add_argument("--canonical-fov", type=float, default=110.0)
    parser.add_argument("--actual-lidar-pose", type=_parse_pose, default=None)
    parser.add_argument("--canonical-lidar-pose", type=_parse_pose, default=None)
    parser.add_argument("--fused-only", action="store_true")
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--cosine-weight", type=float, default=0.1)
    parser.add_argument("--residual-weight", type=float, default=0.001)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--log-every-batches", type=int, default=100)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    train(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
