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

from .se3_feature_canonicalizer import MultiStageSE3Canonicalizer
from .train_transfuserpp_feature_then_fusion_adapter import FeatureFusionCache, _split_by_episode


class SE3FeaturePairDataset(Dataset):
    def __init__(self, source: FeatureFusionCache, target: FeatureFusionCache, stage_names: list[str], indices: np.ndarray):
        if not np.array_equal(source.sample_episode, target.sample_episode):
            raise ValueError("source/target caches are not episode-aligned")
        if not np.array_equal(source.sample_frame, target.sample_frame):
            raise ValueError("source/target caches are not frame-aligned")
        self.source = source
        self.target = target
        self.stage_names = tuple(stage_names)
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        return {
            "source": {name: torch.from_numpy(np.array(self.source.features[name][index], copy=True)) for name in self.stage_names},
            "target": {name: torch.from_numpy(np.array(self.target.features[name][index], copy=True)) for name in self.stage_names},
        }


def _parse_pose(raw: str) -> list[float]:
    values = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if len(values) != 6:
        raise argparse.ArgumentTypeError("pose must be x,y,z,roll,pitch,yaw")
    return values


def _cosine_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(prediction.float(), target.float(), dim=1).mean()


def _run_epoch(model, loader, device, optimizer, args, train: bool) -> dict[str, float]:
    model.train(train)
    totals = {"loss": 0.0, "feature": 0.0, "cosine": 0.0, "identity": 0.0, "residual": 0.0, "coverage": 0.0, "samples": 0.0}
    identity = torch.eye(4, device=device)
    for batch in loader:
        batch_size = int(next(iter(batch["source"].values())).shape[0])
        feature_loss = torch.zeros((), device=device)
        cosine_loss = torch.zeros((), device=device)
        identity_loss = torch.zeros((), device=device)
        residual_loss = torch.zeros((), device=device)
        coverage = torch.zeros((), device=device)
        for name in model.stages:
            source = batch["source"][name].to(device, non_blocking=True).float()
            target = batch["target"][name].to(device, non_blocking=True).float()
            prediction, diagnostics = model(name, source)
            feature_loss = feature_loss + F.smooth_l1_loss(prediction, target)
            cosine_loss = cosine_loss + _cosine_loss(prediction, target)
            identity_prediction, _ = model(name, source, source_from_target=identity)
            identity_loss = identity_loss + F.smooth_l1_loss(identity_prediction, source)
            residual_loss = residual_loss + diagnostics["residual"].abs().mean()
            coverage = coverage + diagnostics["coverage"].mean()
        stage_count = max(len(model.stages), 1)
        feature_loss = feature_loss / stage_count
        cosine_loss = cosine_loss / stage_count
        identity_loss = identity_loss / stage_count
        residual_loss = residual_loss / stage_count
        coverage = coverage / stage_count
        loss = (
            float(args.feature_weight) * feature_loss
            + float(args.cosine_weight) * cosine_loss
            + float(args.identity_weight) * identity_loss
            + float(args.residual_weight) * residual_loss
        )
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if float(args.grad_clip) > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            optimizer.step()
        totals["loss"] += float(loss.detach()) * batch_size
        totals["feature"] += float(feature_loss.detach()) * batch_size
        totals["cosine"] += float(cosine_loss.detach()) * batch_size
        totals["identity"] += float(identity_loss.detach()) * batch_size
        totals["residual"] += float(residual_loss.detach()) * batch_size
        totals["coverage"] += float(coverage.detach()) * batch_size
        totals["samples"] += batch_size
    count = max(totals.pop("samples"), 1.0)
    return {name: value / count for name, value in totals.items()}


def train(args: argparse.Namespace) -> None:
    output = Path(args.out_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    source_cache = FeatureFusionCache(args.source_cache)
    target_cache = FeatureFusionCache(args.target_cache)
    stage_names = [name for name in source_cache.stage_names if name.endswith("_image")]
    if args.stages:
        requested = {item.strip() for item in args.stages.split(",") if item.strip()}
        stage_names = [name for name in stage_names if name in requested]
    if not stage_names:
        raise ValueError("no image stages selected")
    stage_channels = {name: int(source_cache.features[name].shape[1]) for name in stage_names}
    train_indices, val_indices = _split_by_episode(source_cache.sample_episode, float(args.val_ratio), int(args.seed))
    if args.max_train_samples > 0:
        train_indices = train_indices[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_indices = val_indices[: args.max_val_samples]
    train_loader = DataLoader(
        SE3FeaturePairDataset(source_cache, target_cache, stage_names, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        SE3FeaturePairDataset(source_cache, target_cache, stage_names, val_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model = MultiStageSE3Canonicalizer(
        stage_channels,
        source_pose=args.source_pose,
        target_pose=args.target_pose,
        source_fov_deg=args.source_fov,
        target_fov_deg=args.target_fov,
        depth_bins=args.depth_bins,
        min_depth_m=args.min_depth,
        max_depth_m=args.max_depth,
        depth_spacing=args.depth_spacing,
        score_hidden_channels=args.score_hidden_channels,
        refinement_channels=args.refinement_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    metadata = {
        "mode": "tfpp_se3_epipolar_feature_canonicalizer",
        "source_cache": str(Path(args.source_cache).expanduser()),
        "target_cache": str(Path(args.target_cache).expanduser()),
        "stage_channels": stage_channels,
        "source_pose": args.source_pose,
        "target_pose": args.target_pose,
        "source_fov": args.source_fov,
        "target_fov": args.target_fov,
        "args": vars(args),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    best = float("inf")
    stale = 0
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_metrics = _run_epoch(model, train_loader, device, optimizer, args, train=True)
        with torch.no_grad():
            val_metrics = _run_epoch(model, val_loader, device, optimizer, args, train=False)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            f"epoch={epoch:03d} train={train_metrics['loss']:.6f} val={val_metrics['loss']:.6f} "
            f"feature={val_metrics['feature']:.6f} cosine={val_metrics['cosine']:.6f} "
            f"identity={val_metrics['identity']:.6f} coverage={val_metrics['coverage']:.3f}",
            flush=True,
        )
        if val_metrics["loss"] < best - args.early_stop_min_delta:
            best = val_metrics["loss"]
            stale = 0
            torch.save({"model_state": model.state_dict(), "metadata": metadata, "epoch": epoch, "val": val_metrics}, output / "best_model.pt")
        else:
            stale += 1
            if stale >= args.early_stop_patience:
                break
    print(json.dumps({"out_dir": str(output), "best_val": best, "epochs": len(history), "elapsed_sec": time.time() - start}, indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a calibration-driven TF++ feature canonicalizer.")
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--target-cache", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--source-pose", type=_parse_pose, default=_parse_pose("1.25,0,1.95,0,0,0"))
    parser.add_argument("--target-pose", type=_parse_pose, default=_parse_pose("-1.5,0,2.0,0,0,0"))
    parser.add_argument("--source-fov", type=float, default=110.0)
    parser.add_argument("--target-fov", type=float, default=110.0)
    parser.add_argument("--depth-bins", type=int, default=16)
    parser.add_argument("--min-depth", type=float, default=2.0)
    parser.add_argument("--max-depth", type=float, default=80.0)
    parser.add_argument("--depth-spacing", choices=("log", "linear", "inverse"), default="log")
    parser.add_argument("--score-hidden-channels", type=int, default=32)
    parser.add_argument("--refinement-channels", type=int, default=64)
    parser.add_argument("--stages", default="")
    parser.add_argument("--feature-weight", type=float, default=1.0)
    parser.add_argument("--cosine-weight", type=float, default=0.1)
    parser.add_argument("--identity-weight", type=float, default=0.5)
    parser.add_argument("--residual-weight", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--early-stop-patience", type=int, default=6)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    train(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
