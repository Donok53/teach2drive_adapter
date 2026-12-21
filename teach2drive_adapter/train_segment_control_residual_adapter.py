from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from .cache_transfuserpp_se3_pair_features import PdmLiteDualSensorDataset
from .control_residual_adapter import GatedControlResidualAdapter, TimeBasedControlHistory
from .route_selective_vehicle import _route_geometry
from .state_intent_selective_vehicle import (
    StateIntentSelectiveConfig,
    select_state_intent_samples,
)
from .strict_dynamics_selector import (
    StrictDynamicsSelectorConfig,
    select_strict_dynamics_samples,
)
from .train_ensemble_expert_trajectory_vehicle_adapter import (
    _expert_arrays,
    _load_canonical_ensemble,
    _load_ensemble,
)
from .train_expert_causal_vehicle_adapter import _base_actions
from .train_transfuserpp_feature_then_fusion_adapter import _split_by_episode


def _pid_actions(
    checkpoint: np.ndarray,
    probability: np.ndarray,
    ego_speed: np.ndarray,
    episode: np.ndarray,
    frame: np.ndarray,
) -> np.ndarray:
    scalar = np.zeros((len(episode), 20), dtype=np.float32)
    scalar[:, 0] = ego_speed.reshape(-1)
    return _base_actions(
        {
            "checkpoint_flat": checkpoint.reshape(len(episode), -1),
            "speed_logits": np.log(probability.clip(1e-6)),
            "scalar": scalar,
            "sample_episode": episode,
            "sample_frame": frame,
        }
    )


def _temporal_features(
    speed: np.ndarray,
    base_action: np.ndarray,
    episode: np.ndarray,
    frame: np.ndarray,
    time_constants: tuple[float, ...],
    acceleration_tau: float,
    dataset_hz: float,
) -> np.ndarray:
    output = np.zeros((len(speed), 1 + 3 * len(time_constants)), dtype=np.float32)
    for episode_id in np.unique(episode):
        ids = np.flatnonzero(episode == episode_id)
        ids = ids[np.argsort(frame[ids])]
        history = TimeBasedControlHistory(time_constants)
        previous_speed = None
        previous_frame = None
        filtered_acceleration = 0.0
        for index in ids:
            frame_delta = 1 if previous_frame is None else max(int(frame[index] - previous_frame), 1)
            dt = frame_delta / dataset_hz
            acceleration = (
                0.0
                if previous_speed is None
                else (float(speed[index]) - previous_speed) / max(dt, 1e-4)
            )
            alpha = 1.0 - math.exp(-dt / acceleration_tau)
            filtered_acceleration += alpha * (acceleration - filtered_acceleration)
            output[index, 0] = filtered_acceleration
            output[index, 1:] = history.features()
            history.update(base_action[index], dt)
            previous_speed = float(speed[index])
            previous_frame = int(frame[index])
    return output


def _behavior_balance(
    selected: np.ndarray,
    expert: dict[str, np.ndarray],
    minimum: float = 0.5,
    maximum: float = 4.0,
) -> tuple[np.ndarray, dict[str, object]]:
    heading, turn, _ = _route_geometry(expert["route"])
    turn_strength = np.mean(np.abs(turn), axis=1)
    interaction = expert["context_signature"][:, 1:5].astype(bool).any(axis=1)
    stopped = (expert["target_speed"] <= 0.5) | (expert["control"][:, 2] >= 0.5)
    turning = (np.abs(heading) >= np.deg2rad(12.0)) | (turn_strength >= np.deg2rad(3.0))
    names = ("straight", "turn", "stop_brake", "interaction")
    memberships = np.stack(
        (
            ~(turning | stopped | interaction),
            turning,
            stopped,
            interaction,
        ),
        axis=1,
    )
    counts = np.asarray(
        [(selected & memberships[:, index]).sum() for index in range(4)],
        dtype=np.float64,
    )
    positive = counts[counts > 0]
    target = float(np.mean(positive)) if len(positive) else 1.0
    factors = np.ones(4, dtype=np.float32)
    for index, count in enumerate(counts):
        if count > 0:
            factors[index] = np.clip(target / count, minimum, maximum)
    weights = np.ones(len(selected), dtype=np.float32)
    for index in range(4):
        weights[memberships[:, index]] = np.maximum(
            weights[memberships[:, index]], factors[index]
        )
    report = {
        names[index]: {"count": int(counts[index]), "weight": float(factors[index])}
        for index in range(4)
    }
    return weights.astype(np.float32), report


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1e-6)


def _epoch(model, loader, optimizer, device, args):
    training = optimizer is not None
    model.train(training)
    totals = {name: 0.0 for name in (
        "loss", "steer", "throttle", "brake", "identity", "gate",
        "steer_mae", "throttle_mae", "brake_accuracy", "mean_gate",
    )}
    samples = 0
    for batch in loader:
        features, base, expert, selected, supervision, gate_target = [
            value.to(device, non_blocking=True).float() for value in batch
        ]
        with torch.set_grad_enabled(training):
            output = model(features, base)
            action = output["action"]
            steer_error = F.smooth_l1_loss(
                action[:, 0], expert[:, 0], reduction="none", beta=0.02
            )
            throttle_error = F.smooth_l1_loss(
                action[:, 1], expert[:, 1], reduction="none", beta=0.04
            )
            brake_error = F.binary_cross_entropy(
                action[:, 2].clamp(1e-5, 1.0 - 1e-5), expert[:, 2], reduction="none"
            )
            steer_loss = _weighted_mean(steer_error, supervision)
            throttle_loss = _weighted_mean(throttle_error, supervision)
            brake_loss = _weighted_mean(brake_error, supervision)
            identity_weight = 1.0 - selected + args.selected_identity_weight * selected
            identity_loss = _weighted_mean(
                (action - base).abs().mean(1), identity_weight
            )
            gate_loss = F.binary_cross_entropy(output["gate"], gate_target)
            loss = (
                steer_loss
                + throttle_loss
                + args.brake_weight * brake_loss
                + args.identity_weight * identity_loss
                + args.gate_weight * gate_loss
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
        metrics = {
            "loss": loss,
            "steer": steer_loss,
            "throttle": throttle_loss,
            "brake": brake_loss,
            "identity": identity_loss,
            "gate": gate_loss,
            "steer_mae": _weighted_mean((action[:, 0] - expert[:, 0]).abs(), supervision),
            "throttle_mae": _weighted_mean((action[:, 1] - expert[:, 1]).abs(), supervision),
            "brake_accuracy": _weighted_mean(
                ((action[:, 2] >= 0.5) == (expert[:, 2] >= 0.5)).float(), supervision
            ),
            "mean_gate": output["gate"].mean(),
        }
        count = len(features)
        for name, value in metrics.items():
            totals[name] += float(value.detach()) * count
        samples += count
    return {name: value / max(samples, 1) for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--member-cache", action="append", required=True)
    parser.add_argument("--canonical-cache", action="append", required=True)
    parser.add_argument("--pdm-dual-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--selector-mode",
        choices=("state_intent", "strict_dynamics_v2"),
        default="state_intent",
    )
    parser.add_argument("--maximum-heading-error-deg", type=float, default=10.0)
    parser.add_argument("--maximum-curvature-error-deg", type=float, default=6.0)
    parser.add_argument("--maximum-target-speed-error", type=float, default=2.0)
    parser.add_argument("--maximum-route-error", type=float, default=1.5)
    parser.add_argument("--minimum-consecutive-frames", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--history-time-constants", default="0.1,0.25,0.5,1.0")
    parser.add_argument("--acceleration-time-constant", type=float, default=0.25)
    parser.add_argument("--dataset-hz", type=float, default=4.0)
    parser.add_argument("--maximum-steer-residual", type=float, default=0.18)
    parser.add_argument("--maximum-throttle-residual", type=float, default=0.30)
    parser.add_argument("--maximum-brake-residual", type=float, default=1.0)
    parser.add_argument("--steer-need-scale", type=float, default=0.12)
    parser.add_argument("--throttle-need-scale", type=float, default=0.25)
    parser.add_argument("--brake-weight", type=float, default=0.35)
    parser.add_argument("--identity-weight", type=float, default=0.20)
    parser.add_argument("--selected-identity-weight", type=float, default=0.15)
    parser.add_argument("--gate-weight", type=float, default=0.20)
    parser.add_argument("--selection-identity-scale", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=4601)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    member_roots = [Path(value).expanduser() for value in args.member_cache]
    canonical_roots = [Path(value).expanduser() for value in args.canonical_cache]
    checkpoint, probability, episode, frame = _load_ensemble(member_roots)
    canonical_checkpoint, canonical_probability = _load_canonical_ensemble(
        canonical_roots, episode, frame
    )
    dataset = PdmLiteDualSensorDataset(
        str(Path(args.pdm_dual_root).expanduser()),
        "rgb", "rgb_canonical", "lidar", "lidar_canonical", (1024, 512), 256,
    )
    if len(dataset) != len(episode):
        raise ValueError(f"dataset/cache count mismatch: {len(dataset)} != {len(episode)}")
    expert = _expert_arrays(dataset)
    base_action = _pid_actions(
        checkpoint, probability, expert["ego_speed"], episode, frame
    )
    canonical_action = _pid_actions(
        canonical_checkpoint, canonical_probability, expert["ego_speed"], episode, frame
    )
    if args.selector_mode == "strict_dynamics_v2":
        selection_config = StrictDynamicsSelectorConfig(
            minimum_consecutive_frames=args.minimum_consecutive_frames,
        )
        selected_float, agreement, _canonical_stop, selection_report = (
            select_strict_dynamics_samples(
                canonical_checkpoint,
                canonical_probability,
                canonical_action,
                checkpoint,
                probability,
                expert,
                episode,
                frame,
                selection_config,
            )
        )
        # The learned delta is Tesla expert control minus the canonical TFv5
        # PID action.  Sensor residual error is not folded into vehicle labels.
        training_base_action = canonical_action
    else:
        selection_config = StateIntentSelectiveConfig(
            maximum_heading_error_deg=args.maximum_heading_error_deg,
            maximum_curvature_error_deg=args.maximum_curvature_error_deg,
            maximum_target_speed_error=args.maximum_target_speed_error,
            maximum_route_error=args.maximum_route_error,
            minimum_consecutive_frames=args.minimum_consecutive_frames,
            interaction_threshold_scale=0.75,
            interaction_gate_scale=0.50,
        )
        selected_float, agreement, _unused_gate, selection_report = select_state_intent_samples(
            canonical_checkpoint,
            canonical_probability,
            canonical_action,
            checkpoint,
            probability,
            expert,
            episode,
            frame,
            selection_config,
        )
        training_base_action = base_action
    selected = selected_float > 0.5
    balance, balance_report = _behavior_balance(selected, expert)
    supervision = (agreement * balance).astype(np.float32)
    steer_need = np.abs(training_base_action[:, 0] - expert["control"][:, 0]) / args.steer_need_scale
    throttle_need = np.abs(training_base_action[:, 1] - expert["control"][:, 1]) / args.throttle_need_scale
    brake_need = np.abs(training_base_action[:, 2] - expert["control"][:, 2])
    correction_need = np.clip(
        np.maximum.reduce((steer_need, throttle_need, brake_need)), 0.0, 1.0
    )
    gate_target = np.where(selected, agreement * correction_need, 0.0).astype(np.float32)
    time_constants = tuple(float(value) for value in args.history_time_constants.split(","))
    temporal = _temporal_features(
        expert["ego_speed"].reshape(-1), base_action, episode, frame,
        time_constants, args.acceleration_time_constant, args.dataset_hz,
    )
    raw_features = np.concatenate(
        (
            checkpoint.reshape(len(episode), -1),
            probability,
            expert["ego_speed"],
            expert["target_point"],
            expert["command"],
            base_action,
            temporal,
        ),
        axis=1,
    ).astype(np.float32)
    train_indices, val_indices = _split_by_episode(episode, args.val_ratio, args.seed)
    input_mean = raw_features[train_indices].mean(0).astype(np.float32)
    input_std = raw_features[train_indices].std(0).clip(1e-4).astype(np.float32)
    features = ((raw_features - input_mean) / input_std).clip(-8.0, 8.0).astype(np.float32)
    tensors = TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(training_base_action),
        torch.from_numpy(expert["control"]),
        torch.from_numpy(selected_float),
        torch.from_numpy(supervision),
        torch.from_numpy(gate_target),
    )
    loaders = {
        "train": DataLoader(
            Subset(tensors, train_indices.tolist()), batch_size=args.batch_size,
            shuffle=True, num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0,
        ),
        "val": DataLoader(
            Subset(tensors, val_indices.tolist()), batch_size=args.batch_size,
            shuffle=False, num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0,
        ),
    }
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = GatedControlResidualAdapter(
        input_dim=features.shape[1], hidden_dim=args.hidden_dim,
        maximum_steer_residual=args.maximum_steer_residual,
        maximum_throttle_residual=args.maximum_throttle_residual,
        maximum_brake_residual=args.maximum_brake_residual,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    metadata = {
        "mode": (
            "tfv5_post_pid_strict_dynamics_control_residual"
            if args.selector_mode == "strict_dynamics_v2"
            else "tfv5_post_pid_segment_control_residual"
        ),
        "upstream": "previous_sensor_only",
        "single_after_ensemble_and_pid": True,
        "residual_target_base": (
            "canonical_tfv5_pid"
            if args.selector_mode == "strict_dynamics_v2"
            else "sensor_adapted_pid"
        ),
        "strict_runtime_safety": args.selector_mode == "strict_dynamics_v2",
        "dataset": str(Path(args.pdm_dual_root).expanduser()),
        "member_caches": [str(value) for value in member_roots],
        "canonical_caches": [str(value) for value in canonical_roots],
        "input_dim": int(features.shape[1]),
        "train_samples": int(len(train_indices)),
        "val_samples": int(len(val_indices)),
        "train_selected": int(selected[train_indices].sum()),
        "val_selected": int(selected[val_indices].sum()),
        "selected_fraction": float(selected.mean()),
        "mean_gate_target": float(gate_target.mean()),
        "selection_report": selection_report,
        "behavior_balance": balance_report,
        "selection_config": asdict(selection_config),
        "args": vars(args),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("selection " + json.dumps(metadata, sort_keys=True), flush=True)
    if args.audit_only:
        (output / "SELECTOR_AUDIT_COMPLETE").touch()
        print(json.dumps({"audit_only": True, "selection": selection_report}, indent=2), flush=True)
        return
    best = float("inf")
    best_state = None
    best_report = None
    history = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        train_metrics = _epoch(model, loaders["train"], optimizer, device, args)
        with torch.inference_mode():
            val_metrics = _epoch(model, loaders["val"], None, device, args)
        selection = (
            val_metrics["steer_mae"]
            + val_metrics["throttle_mae"]
            + args.brake_weight * (1.0 - val_metrics["brake_accuracy"])
            + args.selection_identity_scale * val_metrics["identity"]
        )
        report = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "selection": selection,
            "elapsed_sec": time.time() - started,
        }
        history.append(report)
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(report, sort_keys=True), flush=True)
        if selection < best:
            best = selection
            best_report = report
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            torch.save(
                {
                    "adapter_state": best_state,
                    "input_dim": int(features.shape[1]),
                    "input_mean": input_mean,
                    "input_std": input_std,
                    "spec": {
                        "hidden_dim": args.hidden_dim,
                        "maximum_steer_residual": args.maximum_steer_residual,
                        "maximum_throttle_residual": args.maximum_throttle_residual,
                        "maximum_brake_residual": args.maximum_brake_residual,
                        "history_time_constants": list(time_constants),
                        "acceleration_time_constant": args.acceleration_time_constant,
                    },
                    "metadata": metadata,
                    "epoch": epoch,
                    "selection": selection,
                    "validation": val_metrics,
                },
                output / "best_model.pt",
            )
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    (output / "TRAIN_COMPLETE").touch()
    print(json.dumps({"best": best_report, "output": str(output / "best_model.pt")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
