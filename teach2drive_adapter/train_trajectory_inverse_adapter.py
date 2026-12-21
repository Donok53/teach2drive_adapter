from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .causal_vehicle_adapter import static_prior_action
from .expert_causal_vehicle_adapter import CausalControlSummary
from .train_expert_causal_vehicle_adapter import _base_actions
from .train_tfpp_vehicle_steer_adapter import LateralPIDSpec, _split_by_episode
from .trajectory_inverse_adapter import (
    DEFAULT_HORIZONS,
    checkpoint_path_features,
    TrajectoryInverseResidual,
    temporal_path_features,
)
from .vehicle_response_adapter import VehicleResponseAdapter


def _nominal_pid_from_expert_path(
    trajectory: np.ndarray,
    speed: np.ndarray,
    episode: np.ndarray,
    frame: np.ndarray,
    spec: LateralPIDSpec,
) -> np.ndarray:
    result = np.zeros(len(speed), dtype=np.float32)
    substeps = max(1, int(round(spec.runtime_hz / spec.dataset_hz)))
    poses = trajectory.reshape(-1, len(DEFAULT_HORIZONS), 3)
    for episode_id in np.unique(episode):
        ids = np.flatnonzero(episode == episode_id)
        ids = ids[np.argsort(frame[ids])]
        history: list[float] = []
        previous_error = None
        for index in ids:
            point = poses[index, -1, :2]
            error = float(math.atan2(float(point[1]), max(float(point[0]), 1e-3)) / (0.5 * math.pi))
            start = error if previous_error is None else previous_error
            for substep in range(1, substeps + 1):
                value = start + (error - start) * (substep / substeps)
                history.append(value)
                history = history[-spec.window_size :]
            derivative = 0.0 if len(history) < 2 else history[-1] - history[-2]
            integral = float(np.mean(history)) if history else 0.0
            result[index] = np.clip(spec.kp * error + spec.kd * derivative + spec.ki * integral, -1.0, 1.0)
            previous_error = error
    return result


def _nominal_pid_from_tfpp_checkpoints(
    checkpoints: np.ndarray,
    speed: np.ndarray,
    episode: np.ndarray,
    frame: np.ndarray,
    spec: LateralPIDSpec,
) -> np.ndarray:
    """Reproduce the frozen TF++ lateral PID on its spatial checkpoints."""
    result = np.zeros(len(speed), dtype=np.float32)
    paths = checkpoints.reshape(len(speed), -1, 2)
    substeps = max(1, int(round(spec.runtime_hz / spec.dataset_hz)))
    for episode_id in np.unique(episode):
        ids = np.flatnonzero(episode == episode_id)
        ids = ids[np.argsort(frame[ids])]
        history: list[float] = []
        previous_error = None
        for index in ids:
            speed_kmh = float(speed[index]) * 3.6
            lookahead = np.clip(
                spec.speed_scale * speed_kmh + spec.speed_offset,
                spec.minimum_lookahead,
                spec.maximum_lookahead,
            ) / 10.0 - 2.0
            lookahead_index = int(np.clip(lookahead, 0, paths.shape[1] - 1))
            point = paths[index, lookahead_index]
            error = float(math.atan2(float(point[1]), float(point[0])) / (0.5 * math.pi))
            start = error if previous_error is None else previous_error
            for substep in range(1, substeps + 1):
                value = start + (error - start) * (substep / substeps)
                history.append(value)
                history = history[-spec.window_size :]
            derivative = 0.0 if len(history) < 2 else history[-1] - history[-2]
            integral = float(np.mean(history)) if history else 0.0
            steer = np.clip(spec.kp * error + spec.kd * derivative + spec.ki * integral, -1.0, 1.0)
            result[index] = round(float(steer), 3)
            previous_error = error
    return result


def _state_and_history(
    episode_root: Path,
    index_path: Path,
    episodes: np.ndarray,
    frames: np.ndarray,
    controls: np.ndarray,
    time_constants: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    index = np.load(index_path, allow_pickle=True)
    episode_dirs = [episode_root / Path(str(value)).name for value in index["episode_dirs"]]
    acceleration = np.zeros(len(episodes), dtype=np.float32)
    yaw_rate = np.zeros(len(episodes), dtype=np.float32)
    summaries = np.zeros((len(episodes), len(time_constants) * 3), dtype=np.float32)
    for episode_id in np.unique(episodes):
        rows = [json.loads(line) for line in (episode_dirs[int(episode_id)] / "frames.jsonl").read_text().splitlines() if line.strip()]
        ids = np.flatnonzero(episodes == episode_id)
        ids = ids[np.argsort(frames[ids])]
        history = CausalControlSummary(time_constants)
        filtered_acceleration = 0.0
        filtered_yaw_rate = 0.0
        previous_speed = None
        previous_yaw = None
        previous_time = None
        for index_id in ids:
            row = rows[int(frames[index_id])]
            current_speed = abs(float(row.get("odom", {}).get("v_forward", 0.0)))
            current_yaw = float(row.get("odom", {}).get("yaw", 0.0))
            current_time = float(row.get("time", 0.0))
            dt = 0.25 if previous_time is None else max(current_time - previous_time, 1e-3)
            raw_acceleration = 0.0 if previous_speed is None else (current_speed - previous_speed) / dt
            raw_yaw_rate = 0.0 if previous_yaw is None else math.atan2(
                math.sin(current_yaw - previous_yaw), math.cos(current_yaw - previous_yaw)
            ) / dt
            alpha = 1.0 - math.exp(-dt / 0.25)
            filtered_acceleration += alpha * (raw_acceleration - filtered_acceleration)
            filtered_yaw_rate += alpha * (raw_yaw_rate - filtered_yaw_rate)
            acceleration[index_id] = filtered_acceleration
            yaw_rate[index_id] = filtered_yaw_rate
            summaries[index_id] = history.features()
            history.update(controls[index_id], dt)
            previous_speed, previous_yaw, previous_time = current_speed, current_yaw, current_time
    return acceleration, yaw_rate, summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Tesla trajectory-conditioned causal inverse steering residual")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--episode-root", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--static-prior", default="",
        help="Optional validated vehicle-response map used as the residual center.",
    )
    parser.add_argument(
        "--history-source", choices=("expert", "base", "prior"), default="expert",
        help="Causal control history used in the offline examples.",
    )
    parser.add_argument(
        "--desired-source", choices=("temporal", "tfpp"), default="temporal",
        help="Use expert temporal poses or frozen TF++ runtime checkpoint features.",
    )
    parser.add_argument(
        "--nominal-source", choices=("expert", "tfpp"), default="expert",
        help="Reconstruct nominal PID steer from expert poses or exact frozen TF++ checkpoints.",
    )
    parser.add_argument("--agreement-curvature-threshold", type=float, default=0.0)
    parser.add_argument("--agreement-heading-threshold", type=float, default=0.0)
    parser.add_argument("--minimum-future-distance", type=float, default=2.0)
    parser.add_argument("--maximum-steer-residual", type=float, default=0.08)
    parser.add_argument("--history-time-constants", default="0.1,0.25,0.5,1.0")
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--residual-regularization", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=10701)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    cache = np.load(Path(args.cache).expanduser(), allow_pickle=True)
    episode = cache["sample_episode"].astype(np.int64)
    frame = cache["sample_frame"].astype(np.int64)
    speed = np.abs(cache["scalar"][:, 0].astype(np.float32))
    target = cache["target"].astype(np.float32)
    trajectory = target[:, :12]
    future_speeds = target[:, 12:16]
    checkpoints = cache["checkpoint_flat"].astype(np.float32).reshape(-1, 10, 2)
    frozen_target_speed = cache["expected_speed"].astype(np.float32).reshape(-1)
    controls = cache["control_target"].astype(np.float32)
    control_mask = cache["control_mask"].astype(np.float32).reshape(-1)
    time_constants = tuple(float(value) for value in args.history_time_constants.split(","))
    base_actions = _base_actions(cache)
    prior_actions = base_actions.copy()
    if args.static_prior:
        response_adapter = VehicleResponseAdapter.load(args.static_prior)
        prior_actions = np.asarray([
            static_prior_action(
                response_adapter,
                np.asarray([value, 0.0, 0.0, 0.0], dtype=np.float32),
                action,
            )
            for value, action in zip(speed, base_actions)
        ], dtype=np.float32)
    history_controls = {
        "expert": controls, "base": base_actions, "prior": prior_actions,
    }[args.history_source]
    acceleration, yaw_rate, history = _state_and_history(
        Path(args.episode_root).expanduser(), Path(args.index).expanduser(),
        episode, frame, history_controls, time_constants,
    )
    if args.desired_source == "tfpp":
        desired = np.stack([
            checkpoint_path_features(path, target_speed, DEFAULT_HORIZONS)
            for path, target_speed in zip(checkpoints, frozen_target_speed)
        ]).astype(np.float32)
    else:
        desired = np.stack([
            temporal_path_features(path, future, DEFAULT_HORIZONS)
            for path, future in zip(trajectory, future_speeds)
        ]).astype(np.float32)
    features = np.concatenate((speed[:, None], acceleration[:, None], yaw_rate[:, None], desired, history), axis=1).astype(np.float32)
    if args.nominal_source == "tfpp":
        nominal = _nominal_pid_from_tfpp_checkpoints(
            checkpoints, speed, episode, frame, LateralPIDSpec(),
        )
        if args.static_prior:
            # Center on the exact full v28b action used at deployment,
            # including its low-speed joint-launch map.
            nominal = prior_actions[:, 0].copy()
    else:
        nominal = _nominal_pid_from_expert_path(trajectory, speed, episode, frame, LateralPIDSpec())
    requested = np.clip(controls[:, 0] - nominal, -args.maximum_steer_residual, args.maximum_steer_residual).astype(np.float32)
    agreement = np.ones(len(speed), dtype=bool)
    if float(args.agreement_curvature_threshold) > 0.0:
        expert_far = trajectory.reshape(-1, len(DEFAULT_HORIZONS), 3)[:, -1, :2]
        frozen_far = checkpoints[:, -1]
        expert_radius2 = np.maximum(np.sum(expert_far**2, axis=1), 1e-6)
        frozen_radius2 = np.maximum(np.sum(frozen_far**2, axis=1), 1e-6)
        expert_curvature = 2.0 * expert_far[:, 1] / expert_radius2
        frozen_curvature = 2.0 * frozen_far[:, 1] / frozen_radius2
        expert_heading = np.arctan2(expert_far[:, 1], expert_far[:, 0])
        frozen_heading = np.arctan2(frozen_far[:, 1], frozen_far[:, 0])
        same_direction = (
            (np.sign(expert_curvature) == np.sign(frozen_curvature))
            | ((np.abs(expert_curvature) < 0.01) & (np.abs(frozen_curvature) < 0.01))
        )
        agreement = (
            (np.linalg.norm(expert_far, axis=1) >= float(args.minimum_future_distance))
            & same_direction
            & (np.abs(expert_curvature - frozen_curvature) <= float(args.agreement_curvature_threshold))
        )
        if float(args.agreement_heading_threshold) > 0.0:
            agreement &= np.abs(expert_heading - frozen_heading) <= float(args.agreement_heading_threshold)
    active = (control_mask > 0.5) & (speed >= 0.5) & (controls[:, 2] < 0.5) & agreement
    train_ids, val_ids = _split_by_episode(episode, args.val_ratio, args.seed)
    train_ids = train_ids[active[train_ids]]
    val_ids = val_ids[active[val_ids]]
    mean = features[train_ids].mean(0)
    std = features[train_ids].std(0).clip(1e-4)
    normalized = ((features - mean) / std).astype(np.float32)

    # Vehicle inverse dynamics should be left/right equivariant. Mirroring
    # prevents the small route corpus from turning route frequency into policy bias.
    mirror_features = normalized[train_ids].copy()
    raw_mirror = features[train_ids].copy()
    raw_mirror[:, 2] *= -1.0
    raw_mirror[:, 3:7] *= -1.0
    raw_mirror[:, 7:11] *= -1.0
    history_start = 15
    raw_mirror[:, history_start::3] *= -1.0
    mirror_features = ((raw_mirror - mean) / std).astype(np.float32)
    train_x = np.concatenate((normalized[train_ids], mirror_features), axis=0)
    train_y = np.concatenate((requested[train_ids], -requested[train_ids]), axis=0)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=args.batch_size, shuffle=True,
    )
    model = TrajectoryInverseResidual(features.shape[1], args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    best = float("inf")
    best_state = None
    best_report = None
    stale = 0
    bound = float(args.maximum_steer_residual)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            prediction = torch.tanh(model(bx)) * bound
            fit = nn.functional.smooth_l1_loss(prediction, by, beta=0.01)
            identity = (prediction / max(bound, 1e-6)).square().mean()
            loss = fit + args.residual_regularization * identity
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            vx = torch.from_numpy(normalized[val_ids]).to(device)
            pred = (torch.tanh(model(vx)) * bound).cpu().numpy()
        base_mae = float(np.mean(np.abs(requested[val_ids])))
        adapted_mae = float(np.mean(np.abs(pred - requested[val_ids])))
        intervention = float(np.mean(np.abs(pred)))
        selection = adapted_mae + args.residual_regularization * intervention
        report = {
            "epoch": epoch, "train_loss": float(np.mean(losses)),
            "selection": selection, "base_residual_mae": base_mae,
            "adapted_residual_mae": adapted_mae,
            "mean_abs_predicted_residual": intervention,
            "requested_clip_fraction": float(np.mean(np.abs(controls[val_ids, 0] - nominal[val_ids]) >= bound - 1e-6)),
        }
        print(json.dumps(report), flush=True)
        if selection < best - 1e-5:
            best, stale, best_report = selection, 0, report
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    payload = {
        "adapter_state": best_state,
        "input_dim": int(features.shape[1]),
        "input_mean": mean,
        "input_std": std,
        "spec": {
            "hidden_dim": args.hidden_dim,
            "horizons": list(DEFAULT_HORIZONS),
            "history_time_constants": list(time_constants),
            "acceleration_time_constant": 0.25,
            "yaw_rate_time_constant": 0.25,
            "maximum_steer_residual": bound,
        },
        "metadata": {
            "mode": "trajectory_conditioned_tesla_inverse_steering_residual",
            "cache": str(Path(args.cache).expanduser()),
            "episode_root": str(Path(args.episode_root).expanduser()),
            "index": str(Path(args.index).expanduser()),
            "train_samples": int(len(train_ids)), "val_samples": int(len(val_ids)),
            "best_validation": best_report, "args": vars(args),
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps({"saved": str(output), **best_report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
