from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from .advantage_filtered_behavior_adapter import (
    TARGET_SPEEDS,
    AdvantageFilteredBehaviorAdapter,
    twohot_target_speed,
)
from .train_expert_causal_vehicle_adapter import _base_actions


def weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1e-6)


def episode_split(episode: np.ndarray, ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    unique = np.unique(episode)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    count = max(1, int(round(len(unique) * ratio)))
    selected = set(unique[:count].tolist())
    validation = np.asarray([value in selected for value in episode])
    return np.flatnonzero(~validation), np.flatnonzero(validation)


def continuous_teacher_targets(cache, args):
    canonical_checkpoint = cache["canonical_checkpoint"].astype(np.float32)
    canonical_probability = cache["canonical_probability"].astype(np.float32)
    base_checkpoint = cache["base_checkpoint"].astype(np.float32)
    base_probability = cache["base_probability"].astype(np.float32)
    expert_route = cache["expert_route"].astype(np.float32)
    expert_speed = cache["expert_target_speed"].astype(np.float32)
    expert_control = cache["expert_control"].astype(np.float32)
    expert_valid = cache["expert_valid"].astype(bool)
    hard_match = cache["matched"].astype(np.float32)
    agreement_weight = cache["agreement_weight"].astype(np.float32)
    count = len(base_checkpoint)

    scalar = np.zeros((count, 20), dtype=np.float32)
    scalar[:, 0] = cache["ego_speed"].reshape(-1)
    canonical_control = _base_actions(
        {
            "checkpoint_flat": canonical_checkpoint.reshape(count, -1),
            "speed_logits": np.log(canonical_probability.clip(1e-6)),
            "scalar": scalar,
            "sample_episode": cache["episode"],
            "sample_frame": cache["frame"],
        }
    )
    steer_error = np.abs(canonical_control[:, 0] - expert_control[:, 0])
    throttle_error = np.abs(canonical_control[:, 1] - expert_control[:, 1])
    same_brake = (canonical_control[:, 2] >= 0.5) == (expert_control[:, 2] >= 0.5)
    throttle_relevant = expert_control[:, 2] < 0.5
    route_distance = np.linalg.norm(canonical_checkpoint - expert_route, axis=2).mean(1)
    canonical_angle = np.arctan2(canonical_checkpoint[:, -1, 1], canonical_checkpoint[:, -1, 0])
    expert_angle = np.arctan2(expert_route[:, -1, 1], expert_route[:, -1, 0])
    heading_error = np.abs(np.arctan2(np.sin(canonical_angle - expert_angle), np.cos(canonical_angle - expert_angle)))

    route_steps = np.diff(expert_route, axis=1)
    step_length = np.linalg.norm(route_steps, axis=2)
    forward_fraction = (route_steps[:, :, 0] >= -0.35).mean(1)
    feasible = (
        expert_valid
        & np.isfinite(expert_route).all(axis=(1, 2))
        & (step_length.max(1) <= args.maximum_expert_step)
        & (step_length.mean(1) >= args.minimum_expert_step)
        & (forward_fraction >= args.minimum_forward_fraction)
    )

    soft_confidence = np.exp(-route_distance / args.intent_route_scale)
    soft_confidence *= np.exp(-steer_error / args.intent_steer_scale)
    soft_confidence *= np.exp(-heading_error / args.intent_heading_scale)
    soft_confidence *= np.where(
        throttle_relevant,
        np.exp(-throttle_error / args.intent_throttle_scale),
        1.0,
    )
    soft_confidence *= np.where(same_brake, 1.0, args.brake_mismatch_factor)
    normalized_agreement = agreement_weight / max(float(agreement_weight.max()), 1e-6)
    hard_confidence = hard_match * (args.hard_match_floor + (1.0 - args.hard_match_floor) * normalized_agreement)
    confidence = np.maximum(soft_confidence, hard_confidence)
    confidence = np.where(feasible, confidence, 0.0).clip(0.0, 1.0).astype(np.float32)

    bins = np.asarray(TARGET_SPEEDS, dtype=np.float32)
    base_route_error = np.abs(base_checkpoint - expert_route).reshape(count, -1).mean(1)
    base_speed_error = np.abs(base_probability @ bins - expert_speed)
    route_need = np.clip(
        (base_route_error - args.route_need_deadband) / args.route_need_scale, 0.0, 1.0
    )
    speed_need = np.clip(
        (base_speed_error - args.speed_need_deadband) / args.speed_need_scale, 0.0, 1.0
    )
    route_advantage = (confidence * route_need).astype(np.float32)
    speed_advantage = (confidence * speed_need).astype(np.float32)
    route_weight = (confidence * (args.minimum_teacher_need + (1.0 - args.minimum_teacher_need) * route_need)).astype(np.float32)
    speed_weight = (confidence * (args.minimum_teacher_need + (1.0 - args.minimum_teacher_need) * speed_need)).astype(np.float32)

    report = {
        "samples": count,
        "expert_valid": int(expert_valid.sum()),
        "feasible": int(feasible.sum()),
        "hard_matched": int(hard_match.sum()),
        "soft_confidence_ge_025": int((confidence >= 0.25).sum()),
        "soft_confidence_ge_050": int((confidence >= 0.50).sum()),
        "confidence_mean": float(confidence.mean()),
        "route_advantage_mean": float(route_advantage.mean()),
        "speed_advantage_mean": float(speed_advantage.mean()),
        "route_effective_samples": float(route_weight.sum()),
        "speed_effective_samples": float(speed_weight.sum()),
        "route_distance_p50": float(np.quantile(route_distance, 0.50)),
        "route_distance_p95": float(np.quantile(route_distance, 0.95)),
        "steer_error_p50": float(np.quantile(steer_error, 0.50)),
        "heading_error_p50": float(np.quantile(heading_error, 0.50)),
    }
    return {
        "confidence": confidence,
        "route_advantage": route_advantage,
        "speed_advantage": speed_advantage,
        "route_weight": route_weight,
        "speed_weight": speed_weight,
        "base_route_error": base_route_error.astype(np.float32),
        "base_speed_error": base_speed_error.astype(np.float32),
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--maximum-checkpoint-residual", type=float, default=2.0)
    parser.add_argument("--maximum-speed-logit-residual", type=float, default=2.0)
    parser.add_argument("--intent-route-scale", type=float, default=1.6)
    parser.add_argument("--intent-steer-scale", type=float, default=0.14)
    parser.add_argument("--intent-throttle-scale", type=float, default=0.25)
    parser.add_argument("--intent-heading-scale", type=float, default=0.45)
    parser.add_argument("--brake-mismatch-factor", type=float, default=0.12)
    parser.add_argument("--hard-match-floor", type=float, default=0.72)
    parser.add_argument("--maximum-expert-step", type=float, default=5.0)
    parser.add_argument("--minimum-expert-step", type=float, default=0.03)
    parser.add_argument("--minimum-forward-fraction", type=float, default=0.50)
    parser.add_argument("--route-need-deadband", type=float, default=0.12)
    parser.add_argument("--route-need-scale", type=float, default=0.55)
    parser.add_argument("--speed-need-deadband", type=float, default=0.10)
    parser.add_argument("--speed-need-scale", type=float, default=1.5)
    parser.add_argument("--minimum-teacher-need", type=float, default=0.20)
    parser.add_argument("--checkpoint-weight", type=float, default=1.0)
    parser.add_argument("--speed-weight", type=float, default=0.45)
    parser.add_argument("--identity-weight", type=float, default=0.55)
    parser.add_argument("--identity-speed-scale", type=float, default=4.0)
    parser.add_argument("--regression-weight", type=float, default=2.5)
    parser.add_argument("--gate-weight", type=float, default=0.15)
    parser.add_argument("--selection-speed-scale", type=float, default=0.15)
    parser.add_argument("--selection-identity-scale", type=float, default=0.45)
    parser.add_argument("--selection-regression-scale", type=float, default=2.5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--minimum-delta", type=float, default=1e-5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cache = np.load(Path(args.bundle).expanduser(), allow_pickle=False)
    base_checkpoint = cache["base_checkpoint"].astype(np.float32)
    base_probability = cache["base_probability"].astype(np.float32)
    expert_route = cache["expert_route"].astype(np.float32)
    expert_speed = cache["expert_target_speed"].astype(np.float32)
    episode = cache["episode"].astype(np.int64)
    targets = continuous_teacher_targets(cache, args)
    raw_features = np.concatenate(
        (
            base_checkpoint.reshape(len(episode), -1),
            base_probability,
            cache["ego_speed"].astype(np.float32).reshape(-1, 1),
            cache["target_point"].astype(np.float32).reshape(-1, 2),
            cache["command"].astype(np.float32).reshape(-1, 6),
        ),
        axis=1,
    ).astype(np.float32)
    train_ids, val_ids = episode_split(episode, args.val_ratio, args.seed)
    mean = raw_features[train_ids].mean(0).astype(np.float32)
    std = raw_features[train_ids].std(0).clip(1e-4).astype(np.float32)
    features = np.clip((raw_features - mean) / std, -8.0, 8.0).astype(np.float32)
    tensors = TensorDataset(
        torch.from_numpy(features), torch.from_numpy(base_checkpoint),
        torch.from_numpy(base_probability), torch.from_numpy(expert_route),
        torch.from_numpy(expert_speed), torch.from_numpy(targets["confidence"]),
        torch.from_numpy(targets["route_advantage"]),
        torch.from_numpy(targets["speed_advantage"]),
        torch.from_numpy(targets["route_weight"]),
        torch.from_numpy(targets["speed_weight"]),
        torch.from_numpy(targets["base_route_error"]),
        torch.from_numpy(targets["base_speed_error"]),
    )
    loaders = {
        "train": DataLoader(Subset(tensors, train_ids.tolist()), batch_size=args.batch_size,
                            shuffle=True, num_workers=args.num_workers, pin_memory=True,
                            persistent_workers=args.num_workers > 0),
        "val": DataLoader(Subset(tensors, val_ids.tolist()), batch_size=args.batch_size,
                          shuffle=False, num_workers=args.num_workers, pin_memory=True,
                          persistent_workers=args.num_workers > 0),
    }
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = AdvantageFilteredBehaviorAdapter(
        input_dim=features.shape[1], hidden_dim=args.hidden_dim,
        maximum_checkpoint_residual=args.maximum_checkpoint_residual,
        maximum_speed_logit_residual=args.maximum_speed_logit_residual,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    speed_bins = torch.tensor(TARGET_SPEEDS, dtype=torch.float32, device=device)

    def run_epoch(loader: DataLoader, training: bool) -> dict[str, float]:
        model.train(training)
        keys = ("loss", "checkpoint_mae", "speed_mae", "identity", "regression",
                "route_gate", "speed_gate")
        totals = {key: 0.0 for key in keys}; count = 0
        for batch in loader:
            (x, base_cp, base_prob, target_cp, target_speed, confidence, route_adv,
             speed_adv, route_weight, speed_weight, base_re, base_se) = [
                value.to(device, non_blocking=True).float() for value in batch
            ]
            with torch.set_grad_enabled(training):
                out = model(x, base_cp, base_prob)
                output_route_mae = (out["checkpoint"] - target_cp).abs().flatten(1).mean(1)
                checkpoint_error = F.smooth_l1_loss(
                    out["checkpoint"], target_cp, reduction="none", beta=0.25
                ).flatten(1).mean(1)
                target_distribution = twohot_target_speed(target_speed)
                speed_error = -(target_distribution * torch.log(
                    out["speed_probabilities"].clamp_min(1e-6)
                )).sum(1)
                output_expected_speed = out["speed_probabilities"] @ speed_bins
                output_speed_mae = (output_expected_speed - target_speed).abs()
                checkpoint_loss = weighted_mean(checkpoint_error, route_weight)
                speed_loss = weighted_mean(speed_error, speed_weight)
                route_drift = (out["checkpoint"] - base_cp).abs().flatten(1).mean(1)
                speed_drift = (out["speed_probabilities"] - base_prob).abs().mean(1)
                route_protection = 1.05 - route_adv
                speed_protection = 1.05 - speed_adv
                identity = weighted_mean(route_drift, route_protection) + args.identity_speed_scale * weighted_mean(speed_drift, speed_protection)
                route_regression = F.relu(output_route_mae - base_re)
                speed_regression = F.relu(output_speed_mae - base_se)
                regression = weighted_mean(route_regression, confidence + 0.1) + 0.2 * weighted_mean(speed_regression, confidence + 0.1)
                gate = 0.5 * (F.binary_cross_entropy(out["route_gate"], route_adv) + F.binary_cross_entropy(out["speed_gate"], speed_adv))
                loss = (args.checkpoint_weight * checkpoint_loss + args.speed_weight * speed_loss
                        + args.identity_weight * identity + args.regression_weight * regression
                        + args.gate_weight * gate)
                if training:
                    optimizer.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip); optimizer.step()
            values = {
                "loss": loss,
                "checkpoint_mae": weighted_mean(output_route_mae, route_weight),
                "speed_mae": weighted_mean(output_speed_mae, speed_weight),
                "identity": identity, "regression": regression,
                "route_gate": out["route_gate"].mean(), "speed_gate": out["speed_gate"].mean(),
            }
            size = len(x); count += size
            for key, value in values.items(): totals[key] += float(value.detach()) * size
        return {key: value / max(count, 1) for key, value in totals.items()}

    output = Path(args.output).expanduser(); output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "mode": "tfv5_single_advantage_filtered_expert_behavior_adapter_v1",
        "upstream": "sensor_only", "post_adapter": False, "single_after_ensemble": True,
        "teacher": "continuous same-intent confidence weighted Tesla expert route and target speed",
        "input_dim": int(features.shape[1]), "input_mean": mean.tolist(), "input_std": std.tolist(),
        "train_samples": int(len(train_ids)), "val_samples": int(len(val_ids)),
        "teacher_report": targets["report"], "bundle": str(Path(args.bundle).expanduser()),
        "args": vars(args),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("teacher " + json.dumps(targets["report"], sort_keys=True), flush=True)
    best = float("inf"); stale = 0; history = []; started = time.time()
    for number in range(1, args.epochs + 1):
        train = run_epoch(loaders["train"], True)
        with torch.inference_mode(): validation = run_epoch(loaders["val"], False)
        selection = (validation["checkpoint_mae"] + args.selection_speed_scale * validation["speed_mae"]
                     + args.selection_identity_scale * validation["identity"]
                     + args.selection_regression_scale * validation["regression"])
        report = {"epoch": number, "train": train, "val": validation, "selection": selection}
        history.append(report)
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(report, sort_keys=True), flush=True)
        if selection < best - args.minimum_delta:
            best = selection; stale = 0
            torch.save({"adapter_state": model.state_dict(), "metadata": metadata, "epoch": number,
                        "selection": selection, "validation": validation}, output / "best_model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early_stop epoch={number} best={best:.6f}", flush=True); break
    if not (output / "best_model.pt").exists(): raise RuntimeError("no checkpoint")
    (output / "TRAIN_COMPLETE").touch()
    print(json.dumps({"complete": str(output), "best": best,
                      "elapsed_sec": time.time() - started}, indent=2), flush=True)


if __name__ == "__main__":
    main()
