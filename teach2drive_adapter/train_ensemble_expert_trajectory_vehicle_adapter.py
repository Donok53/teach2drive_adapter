from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from .cache_transfuserpp_se3_pair_features import PdmLiteDualSensorDataset
from .ensemble_expert_trajectory_adapter import (
    TARGET_SPEEDS,
    EnsembleExpertTrajectoryAdapter,
    compose_policy_features,
    twohot_target_speed,
)
from .route_selective_vehicle import RouteSelectiveConfig, select_route_intent_samples
from .state_intent_selective_vehicle import (
    StateIntentSelectiveConfig,
    select_state_intent_samples,
)
from .train_expert_causal_vehicle_adapter import _base_actions
from .train_transfuserpp_feature_then_fusion_adapter import _split_by_episode


def _softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    output = np.exp(shifted)
    output /= np.sum(output, axis=1, keepdims=True)
    return output.astype(np.float32)


def _load_ensemble(caches: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(caches) != 3:
        raise ValueError(f"exactly three member caches are required, got {len(caches)}")
    checkpoints, probabilities = [], []
    reference_episode = reference_frame = None
    for cache in caches:
        if not (cache / "CACHE_COMPLETE").exists():
            raise FileNotFoundError(f"incomplete member cache: {cache}")
        checkpoint = np.asarray(np.load(cache / "checkpoint.npy", mmap_mode="r"), dtype=np.float32)
        logits = np.asarray(np.load(cache / "speed_logits.npy", mmap_mode="r"), dtype=np.float32)
        episode = np.asarray(np.load(cache / "sample_episode.npy", mmap_mode="r"), dtype=np.int64)
        frame = np.asarray(np.load(cache / "sample_frame.npy", mmap_mode="r"), dtype=np.int64)
        if reference_episode is None:
            reference_episode, reference_frame = episode, frame
        elif not np.array_equal(reference_episode, episode) or not np.array_equal(reference_frame, frame):
            raise ValueError(f"unaligned member cache: {cache}")
        checkpoints.append(checkpoint)
        probabilities.append(_softmax_numpy(logits))
    return (
        np.mean(np.stack(checkpoints), axis=0).astype(np.float32),
        np.mean(np.stack(probabilities), axis=0).astype(np.float32),
        reference_episode.copy(),
        reference_frame.copy(),
    )


def _load_canonical_ensemble(
    roots: list[Path], episode: np.ndarray, frame: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if len(roots) != 3:
        raise ValueError("exactly three canonical caches are required")
    checkpoints, probabilities = [], []
    for root in roots:
        current_episode = np.load(root / "sample_episode.npy", mmap_mode="r")
        current_frame = np.load(root / "sample_frame.npy", mmap_mode="r")
        if not np.array_equal(episode, current_episode) or not np.array_equal(frame, current_frame):
            raise ValueError(f"canonical cache is not aligned: {root}")
        checkpoints.append(np.asarray(np.load(root / "checkpoint.npy", mmap_mode="r"), dtype=np.float32))
        probabilities.append(
            _softmax_numpy(np.asarray(np.load(root / "speed_logits.npy", mmap_mode="r"), dtype=np.float32))
        )
    return (
        np.mean(np.stack(checkpoints), axis=0).astype(np.float32),
        np.mean(np.stack(probabilities), axis=0).astype(np.float32),
    )


def _expert_arrays(
    dataset: PdmLiteDualSensorDataset,
) -> dict[str, np.ndarray]:
    count = len(dataset)
    route = np.zeros((count, 10, 2), dtype=np.float32)
    target_speed = np.zeros(count, dtype=np.float32)
    control = np.zeros((count, 3), dtype=np.float32)
    ego_speed = np.zeros((count, 1), dtype=np.float32)
    target_point = np.zeros((count, 2), dtype=np.float32)
    command = np.zeros((count, 6), dtype=np.float32)
    command_valid = np.zeros(count, dtype=bool)
    context_valid = np.zeros(count, dtype=bool)
    # junction, vehicle, walker, traffic light, stop sign, changed route
    context_signature = np.zeros((count, 6), dtype=np.int8)
    ego_matrix = np.zeros((count, 4, 4), dtype=np.float64)
    pose_valid = np.zeros(count, dtype=bool)
    valid = np.zeros(count, dtype=bool)
    for index, (_episode, _frame, route_dir, stem) in enumerate(dataset.samples):
        path = route_dir / "measurements" / f"{stem}.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            measurement = json.load(handle)
        points = np.asarray(measurement.get("route", []), dtype=np.float32).reshape(-1, 2)
        if not len(points):
            continue
        if len(points) < 10:
            points = np.concatenate((points, np.repeat(points[-1:], 10 - len(points), axis=0)))
        route[index] = points[:10]
        target_speed[index] = float(measurement.get("target_speed", 0.0))
        ego_speed[index, 0] = float(measurement.get("speed", 0.0))
        point = np.asarray(measurement.get("target_point", [0.0, 0.0]), dtype=np.float32).reshape(-1)
        target_point[index] = point[:2] if len(point) >= 2 else 0.0
        raw_command = measurement.get("command", None)
        command_id = max(0, min(int(raw_command or 4) - 1, 5))
        command[index, command_id] = 1.0
        command_valid[index] = raw_command is not None and 1 <= int(raw_command or 0) <= 6
        context_keys = (
            "junction",
            "vehicle_hazard",
            "walker_hazard",
            "light_hazard",
            "stop_sign_hazard",
            "changed_route",
        )
        context_valid[index] = all(key in measurement for key in context_keys)
        context_signature[index] = np.asarray(
            [bool(measurement.get(key, False)) for key in context_keys], dtype=np.int8
        )
        matrix = np.asarray(measurement.get("ego_matrix", []), dtype=np.float64)
        if matrix.shape == (4, 4) and np.isfinite(matrix).all():
            ego_matrix[index] = matrix
            pose_valid[index] = True
        if "steer" not in measurement or "throttle" not in measurement:
            continue
        control[index, 0] = float(measurement["steer"])
        control[index, 1] = float(measurement["throttle"])
        control[index, 2] = float(
            bool(measurement.get("brake", measurement.get("control_brake", False)))
        )
        valid[index] = True
        if (index + 1) % 5000 == 0:
            print(f"expert_labels samples={index + 1}/{count}", flush=True)
    return {
        "route": route,
        "target_speed": target_speed,
        "control": control,
        "ego_speed": ego_speed,
        "target_point": target_point,
        "command": command,
        "command_valid": command_valid,
        "context_valid": context_valid,
        "context_signature": context_signature,
        "ego_matrix": ego_matrix,
        "pose_valid": pose_valid,
        "valid": valid,
    }


def _agreement(
    base_checkpoint: np.ndarray,
    base_probability: np.ndarray,
    canonical_checkpoint: np.ndarray,
    canonical_probability: np.ndarray,
    expert: dict[str, np.ndarray],
    episode: np.ndarray,
    frame: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    count = len(episode)
    scalar = np.zeros((count, 20), dtype=np.float32)
    scalar[:, 0] = expert["ego_speed"][:, 0]
    policy = _base_actions(
        {
            "checkpoint_flat": canonical_checkpoint.reshape(count, -1),
            "speed_logits": np.log(canonical_probability.clip(1e-6)),
            "scalar": scalar,
            "sample_episode": episode,
            "sample_frame": frame,
        }
    )
    expert_control = expert["control"]
    steer_error = np.abs(policy[:, 0] - expert_control[:, 0])
    throttle_error = np.abs(policy[:, 1] - expert_control[:, 1])
    same_brake = (policy[:, 2] >= 0.5) == (expert_control[:, 2] >= 0.5)
    throttle_relevant = expert_control[:, 2] < 0.5
    route_error = np.linalg.norm(
        canonical_checkpoint - expert["route"], axis=2
    ).mean(axis=1)
    if args.teacher_mode == "route_selective":
        hard, weights, report = select_route_intent_samples(
            canonical_checkpoint,
            canonical_probability,
            policy,
            expert,
            episode,
            frame,
            RouteSelectiveConfig(
                maximum_heading_error_deg=args.maximum_heading_error_deg,
                maximum_curvature_error_deg=args.maximum_curvature_error_deg,
                stop_speed_threshold=args.stop_speed_threshold,
                minimum_consecutive_frames=args.minimum_consecutive_frames,
                minimum_weight=args.minimum_weight,
            ),
        )
        # Output-distance statistics remain diagnostics only.  They must not
        # influence route-selective membership or weighting.
        selected = hard > 0
        report.update(
            {
                "diagnostic_selected_steer_error": (
                    float(steer_error[selected].mean()) if selected.any() else 0.0
                ),
                "diagnostic_selected_throttle_error": (
                    float(throttle_error[selected].mean()) if selected.any() else 0.0
                ),
                "diagnostic_selected_checkpoint_l2": (
                    float(route_error[selected].mean()) if selected.any() else 0.0
                ),
            }
        )
        return hard, weights, hard.copy(), report
    if args.teacher_mode == "state_intent_selective":
        return select_state_intent_samples(
            canonical_checkpoint,
            canonical_probability,
            policy,
            base_checkpoint,
            base_probability,
            expert,
            episode,
            frame,
            StateIntentSelectiveConfig(
                maximum_heading_error_deg=args.maximum_heading_error_deg,
                maximum_curvature_error_deg=args.maximum_curvature_error_deg,
                maximum_target_speed_error=args.maximum_target_speed_error,
                maximum_route_error=args.maximum_state_route_error,
                stop_speed_threshold=args.stop_speed_threshold,
                minimum_consecutive_frames=args.minimum_consecutive_frames,
                minimum_weight=args.minimum_weight,
                gate_route_need_scale=args.gate_route_need_scale,
                gate_speed_need_scale=args.gate_speed_need_scale,
                interaction_threshold_scale=args.interaction_threshold_scale,
                interaction_gate_scale=args.interaction_gate_scale,
            ),
        )
    if args.teacher_mode == "all_expert":
        # Controlled ablation: every sample carrying valid Tesla expert controls
        # is supervised by the expert route and target speed.  Canonical TFv5
        # predictions are retained only for diagnostics, never for selection or
        # weighting.
        hard = expert["valid"]
        weights = hard.astype(np.float32)
    else:
        hard = (
            expert["valid"]
            & same_brake
            & (steer_error <= args.steer_threshold)
            & (~throttle_relevant | (throttle_error <= args.throttle_threshold))
            & (route_error <= args.maximum_route_error)
        )
        soft = np.exp(-steer_error / max(args.steer_threshold, 1e-6))
        soft *= np.where(
            throttle_relevant,
            np.exp(-throttle_error / max(args.throttle_threshold, 1e-6)),
            1.0,
        )
        soft *= np.exp(-route_error / max(args.route_weight_scale, 1e-6))
        weights = np.where(hard, np.maximum(soft, args.minimum_weight), 0.0).astype(np.float32)
    report = {
        "teacher_mode": args.teacher_mode,
        "samples": int(count),
        "matched": int(hard.sum()),
        "matched_fraction": float(hard.mean()),
        "mean_positive_weight": float(weights[hard].mean()) if hard.any() else 0.0,
        "matched_steer_error": float(steer_error[hard].mean()) if hard.any() else 0.0,
        "matched_throttle_error": float(throttle_error[hard].mean()) if hard.any() else 0.0,
        "matched_route_error": float(route_error[hard].mean()) if hard.any() else 0.0,
        "route_error_p50": float(np.quantile(route_error, 0.50)),
        "route_error_p95": float(np.quantile(route_error, 0.95)),
    }
    if hard.sum() < 100:
        raise ValueError(f"agreement filter retained too few samples: {report}")
    hard = hard.astype(np.float32)
    return hard, weights, hard.copy(), report


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1e-6)


def _epoch(
    model: EnsembleExpertTrajectoryAdapter,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    speed_bins: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)
    names = ("loss", "checkpoint", "speed", "identity", "gate", "checkpoint_mae", "speed_mae")
    totals = {name: 0.0 for name in names}
    samples = 0
    for batch in loader:
        (
            features,
            base_checkpoint,
            base_probability,
            expert_route,
            expert_speed,
            matched,
            agreement_weight,
            gate_target,
        ) = [value.to(device, non_blocking=True).float() for value in batch]
        with torch.set_grad_enabled(train):
            output = model(features, base_checkpoint, base_probability)
            checkpoint_error = F.smooth_l1_loss(
                output["checkpoint"], expert_route, reduction="none", beta=0.25
            ).flatten(1).mean(1)
            expert_speed_distribution = twohot_target_speed(expert_speed)
            speed_error = -(
                expert_speed_distribution
                * torch.log(output["speed_probabilities"].clamp_min(1e-6))
            ).sum(1)
            checkpoint_loss = _weighted_mean(checkpoint_error, agreement_weight)
            speed_loss = _weighted_mean(speed_error, agreement_weight)
            checkpoint_drift = (output["checkpoint"] - base_checkpoint).abs().flatten(1).mean(1)
            speed_drift = (
                output["speed_probabilities"] - base_probability
            ).abs().mean(1)
            if args.teacher_mode == "state_intent_selective":
                identity_weight = (
                    1.0 - gate_target
                    + args.matched_identity_weight * gate_target
                )
            else:
                nonmatched = 1.0 - matched
                identity_weight = nonmatched + args.matched_identity_weight * matched
            identity_loss = _weighted_mean(
                checkpoint_drift + args.identity_speed_scale * speed_drift,
                identity_weight,
            )
            gate_loss = F.binary_cross_entropy(output["gate"], gate_target)
            loss = (
                args.checkpoint_weight * checkpoint_loss
                + args.speed_weight * speed_loss
                + args.identity_weight * identity_loss
                + args.gate_weight * gate_loss
            )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
        expected_speed = output["speed_probabilities"] @ speed_bins
        checkpoint_mae = _weighted_mean(
            (output["checkpoint"] - expert_route).abs().flatten(1).mean(1),
            agreement_weight,
        )
        speed_mae = _weighted_mean((expected_speed - expert_speed).abs(), agreement_weight)
        values = {
            "loss": loss,
            "checkpoint": checkpoint_loss,
            "speed": speed_loss,
            "identity": identity_loss,
            "gate": gate_loss,
            "checkpoint_mae": checkpoint_mae,
            "speed_mae": speed_mae,
        }
        batch_size = len(features)
        for name, value in values.items():
            totals[name] += float(value.detach()) * batch_size
        samples += batch_size
    return {name: value / max(samples, 1) for name, value in totals.items()}


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    upstream_cache = [Path(value).expanduser() for value in args.member_cache]
    canonical_cache = [Path(value).expanduser() for value in args.canonical_cache]
    base_checkpoint, base_probability, episode, frame = _load_ensemble(upstream_cache)
    canonical_checkpoint, canonical_probability = _load_canonical_ensemble(
        canonical_cache, episode, frame
    )
    dataset_root = Path(args.pdm_dual_root).expanduser()
    raw = PdmLiteDualSensorDataset(
        str(dataset_root), "rgb", "rgb_canonical", "lidar", "lidar_canonical", (1024, 512), 256
    )
    if len(raw) != len(episode):
        raise ValueError(f"dataset/cache count mismatch: {len(raw)} != {len(episode)}")
    expert = _expert_arrays(raw)
    matched, agreement_weight, gate_target, agreement_report = _agreement(
        base_checkpoint,
        base_probability,
        canonical_checkpoint,
        canonical_probability,
        expert,
        episode,
        frame,
        args,
    )
    raw_features = np.concatenate(
        (
            base_checkpoint.reshape(len(episode), -1),
            base_probability,
            expert["ego_speed"],
            expert["target_point"],
            expert["command"],
        ),
        axis=1,
    ).astype(np.float32)
    train_indices, val_indices = _split_by_episode(episode, args.val_ratio, args.seed)
    input_mean = raw_features[train_indices].mean(axis=0).astype(np.float32)
    input_std = raw_features[train_indices].std(axis=0).clip(1e-4).astype(np.float32)
    features = ((raw_features - input_mean) / input_std).clip(-8.0, 8.0).astype(np.float32)
    tensors = TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(base_checkpoint),
        torch.from_numpy(base_probability),
        torch.from_numpy(expert["route"]),
        torch.from_numpy(expert["target_speed"]),
        torch.from_numpy(matched),
        torch.from_numpy(agreement_weight),
        torch.from_numpy(gate_target),
    )
    loaders = {
        "train": DataLoader(
            Subset(tensors, train_indices.tolist()),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        ),
        "val": DataLoader(
            Subset(tensors, val_indices.tolist()),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        ),
    }
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = EnsembleExpertTrajectoryAdapter(
        input_dim=features.shape[1],
        hidden_dim=args.hidden_dim,
        maximum_checkpoint_residual=args.maximum_checkpoint_residual,
        maximum_speed_logit_residual=args.maximum_speed_logit_residual,
    ).to(device)
    initial_checkpoint = None
    if args.initial_checkpoint:
        initial_checkpoint = torch.load(args.initial_checkpoint, map_location="cpu")
        model.load_state_dict(initial_checkpoint["adapter_state"], strict=True)
        print(
            f"resume_weights checkpoint={args.initial_checkpoint} "
            f"epoch={initial_checkpoint.get('epoch', '?')} "
            f"selection={initial_checkpoint.get('selection', float('nan')):.6f}",
            flush=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    speed_bins = torch.tensor(TARGET_SPEEDS, dtype=torch.float32, device=device)
    metadata = {
        "mode": "tfv5_single_post_ensemble_expert_trajectory_vehicle_adapter",
        "upstream": "sensor_only" if args.upstream == "sensor_only" else "sensor_post",
        "single_after_ensemble": True,
        "member_caches": [str(value) for value in upstream_cache],
        "canonical_caches": [str(value) for value in canonical_cache],
        "dataset": str(dataset_root),
        "input_dim": int(features.shape[1]),
        "input_mean": input_mean.tolist(),
        "input_std": input_std.tolist(),
        "train_samples": int(len(train_indices)),
        "val_samples": int(len(val_indices)),
        "train_matched": int(matched[train_indices].sum()),
        "val_matched": int(matched[val_indices].sum()),
        "train_gate_target_mean": float(gate_target[train_indices].mean()),
        "val_gate_target_mean": float(gate_target[val_indices].mean()),
        "agreement_report": agreement_report,
        "initialization": {
            "checkpoint": args.initial_checkpoint or None,
            "epoch_offset": int(args.epoch_offset),
            "optimizer_resumed": False,
            "note": "Weights resume from the prior validation-best checkpoint; AdamW is restarted at the requested learning rate.",
        },
        "post_selection": {
            "sensor_only_ds": 80.12,
            "sensor_only_rs": 95.61,
            "sensor_only_pass": 129,
            "sensor_post_ds": 79.57,
            "sensor_post_rs": 95.68,
            "sensor_post_pass": 128,
            "decision": "sensor_only",
            "reason": "post did not improve DS or PASS and paired gain was not significant",
        },
        "args": vars(args),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("agreement " + json.dumps(agreement_report, sort_keys=True), flush=True)
    best, best_state, best_report, stale = float("inf"), None, None, 0
    if initial_checkpoint is not None:
        best = float(initial_checkpoint["selection"])
        best_state = {
            name: value.detach().cpu().clone()
            for name, value in initial_checkpoint["adapter_state"].items()
        }
        best_report = {
            "epoch": int(initial_checkpoint.get("epoch", args.epoch_offset)),
            "selection": best,
            "val": initial_checkpoint.get("validation", {}),
            "source": "initial_checkpoint",
        }
        torch.save(
            {
                "adapter_state": best_state,
                "metadata": metadata,
                "epoch": best_report["epoch"],
                "selection": best,
                "validation": initial_checkpoint.get("validation", {}),
            },
            output / "best_model.pt",
        )
    history = []
    started = time.time()
    for epoch in range(args.epoch_offset + 1, args.epochs + 1):
        train_metrics = _epoch(model, loaders["train"], optimizer, device, speed_bins, args)
        with torch.inference_mode():
            val_metrics = _epoch(model, loaders["val"], None, device, speed_bins, args)
        selection = (
            val_metrics["checkpoint_mae"]
            + args.selection_speed_scale * val_metrics["speed_mae"]
            + args.selection_identity_scale * val_metrics["identity"]
        )
        report = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "selection": selection,
        }
        history.append(report)
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(report, sort_keys=True), flush=True)
        if epoch in set(args.save_epoch):
            epoch_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            torch.save(
                {
                    "adapter_state": epoch_state,
                    "metadata": metadata,
                    "epoch": epoch,
                    "selection": selection,
                    "validation": val_metrics,
                },
                output / f"epoch_{epoch:04d}.pt",
            )
        if selection < best - args.minimum_delta:
            best, stale, best_report = selection, 0, report
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            torch.save(
                {
                    "adapter_state": best_state,
                    "metadata": metadata,
                    "epoch": epoch,
                    "selection": selection,
                    "validation": val_metrics,
                },
                output / "best_model.pt",
            )
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early_stop epoch={epoch} best={best:.6f}", flush=True)
                break
    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    (output / "TRAIN_COMPLETE").touch()
    print(
        json.dumps(
            {
                "complete": str(output),
                "best": best,
                "best_epoch": best_report["epoch"],
                "elapsed_sec": time.time() - started,
                "single_after_ensemble": True,
            },
            indent=2,
        ),
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train one expert-trajectory Vehicle adapter after the TFv5 ensemble"
    )
    parser.add_argument("--member-cache", action="append", required=True)
    parser.add_argument("--canonical-cache", action="append", required=True)
    parser.add_argument("--pdm-dual-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--upstream", choices=("sensor_only", "sensor_post"), default="sensor_only")
    parser.add_argument(
        "--teacher-mode",
        choices=(
            "agreement_filtered",
            "all_expert",
            "route_selective",
            "state_intent_selective",
        ),
        default="agreement_filtered",
        help=(
            "Select output-agreement labels, every valid Tesla expert label, "
            "shared-intent route-selective labels, or conservative state-and-intent labels."
        ),
    )
    parser.add_argument("--steer-threshold", type=float, default=0.15)
    parser.add_argument("--throttle-threshold", type=float, default=0.25)
    parser.add_argument("--maximum-route-error", type=float, default=2.5)
    parser.add_argument("--route-weight-scale", type=float, default=1.5)
    parser.add_argument("--minimum-weight", type=float, default=0.10)
    parser.add_argument("--maximum-heading-error-deg", type=float, default=20.0)
    parser.add_argument("--maximum-curvature-error-deg", type=float, default=12.0)
    parser.add_argument("--stop-speed-threshold", type=float, default=0.5)
    parser.add_argument("--minimum-consecutive-frames", type=int, default=3)
    parser.add_argument("--maximum-target-speed-error", type=float, default=2.0)
    parser.add_argument("--maximum-state-route-error", type=float, default=1.5)
    parser.add_argument("--gate-route-need-scale", type=float, default=1.0)
    parser.add_argument("--gate-speed-need-scale", type=float, default=2.0)
    parser.add_argument("--interaction-threshold-scale", type=float, default=0.75)
    parser.add_argument("--interaction-gate-scale", type=float, default=0.50)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--maximum-checkpoint-residual", type=float, default=2.0)
    parser.add_argument("--maximum-speed-logit-residual", type=float, default=2.0)
    parser.add_argument("--checkpoint-weight", type=float, default=1.0)
    parser.add_argument("--speed-weight", type=float, default=0.5)
    parser.add_argument("--identity-weight", type=float, default=0.5)
    parser.add_argument("--identity-speed-scale", type=float, default=5.0)
    parser.add_argument("--matched-identity-weight", type=float, default=0.05)
    parser.add_argument("--gate-weight", type=float, default=0.2)
    parser.add_argument("--selection-speed-scale", type=float, default=0.2)
    parser.add_argument("--selection-identity-scale", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument(
        "--save-epoch",
        action="append",
        type=int,
        default=[],
        help="Also retain the exact model state at this epoch; may be repeated.",
    )
    parser.add_argument(
        "--initial-checkpoint",
        default="",
        help="Optional prior best_model.pt whose adapter weights initialize continuation training.",
    )
    parser.add_argument(
        "--epoch-offset",
        type=int,
        default=0,
        help="First reported continuation epoch is epoch_offset + 1.",
    )
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--minimum-delta", type=float, default=1e-5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
