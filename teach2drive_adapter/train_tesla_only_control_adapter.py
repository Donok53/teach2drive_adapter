from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .direct_vehicle_inverse_v124 import ControlEMA
from .tesla_only_control_adapter import (
    TeslaOnlyControlResidualNet,
    compose_features,
)
from .train_expert_causal_vehicle_adapter import _longitudinal_control
from .train_trajectory_inverse_adapter import _nominal_pid_from_expert_path
from .train_tfpp_vehicle_steer_adapter import LateralPIDSpec
from .trajectory_inverse_adapter import DEFAULT_HORIZONS, temporal_path_features


def _wrap(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def _future_pose_features(
    pose: np.ndarray,
    state: np.ndarray,
    ids: np.ndarray,
    offsets: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trajectories, future_speeds, keep = [], [], []
    for local in range(len(ids) - max(offsets)):
        current_id = int(ids[local])
        current = pose[current_id]
        yaw = float(current[2])
        points, speeds = [], []
        valid = True
        for offset in offsets:
            future_id = int(ids[local + offset])
            dx = float(pose[future_id, 0] - current[0])
            dy = float(pose[future_id, 1] - current[1])
            forward = math.cos(yaw) * dx + math.sin(yaw) * dy
            lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
            delta_yaw = _wrap(float(pose[future_id, 2] - yaw))
            if not np.isfinite((forward, lateral, delta_yaw, state[future_id, 0])).all():
                valid = False
                break
            points.extend((forward, lateral, delta_yaw))
            speeds.append(float(state[future_id, 0]))
        if valid:
            trajectories.append(points)
            future_speeds.append(speeds)
            keep.append(current_id)
    return (
        np.asarray(trajectories, dtype=np.float32),
        np.asarray(future_speeds, dtype=np.float32),
        np.asarray(keep, dtype=np.int64),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a Tesla-only trajectory-to-control residual from recorded future odometry",
    )
    parser.add_argument("--dynamics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history-time-constants", default="0.1,0.25,0.5,1.0")
    parser.add_argument("--maximum-steer-residual", type=float, default=0.12)
    parser.add_argument("--maximum-throttle-residual", type=float, default=0.25)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--residual-regularization", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=27101)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")

    data = np.load(Path(args.dynamics).expanduser(), allow_pickle=False)
    state = data["state"].astype(np.float32)
    control = data["control"].astype(np.float32)
    pose = data["pose"].astype(np.float32)
    episode = data["episode"].astype(np.int64)
    step = data["step"].astype(np.int64)
    offsets = tuple(int(round(value / 0.25)) for value in DEFAULT_HORIZONS)
    time_constants = tuple(float(value) for value in args.history_time_constants.split(","))

    trajectory_parts, speed_parts, id_parts = [], [], []
    for episode_id in np.unique(episode):
        ids = np.flatnonzero(episode == episode_id)
        ids = ids[np.argsort(step[ids])]
        # Split at filtered gaps so no future target crosses a reset/outlier.
        boundaries = np.flatnonzero(np.diff(step[ids]) != 1) + 1
        for segment in np.split(ids, boundaries):
            if len(segment) <= max(offsets):
                continue
            trajectory, future_speed, keep = _future_pose_features(pose, state, segment, offsets)
            trajectory_parts.append(trajectory)
            speed_parts.append(future_speed)
            id_parts.append(keep)
    trajectory = np.concatenate(trajectory_parts)
    future_speeds = np.concatenate(speed_parts)
    ids = np.concatenate(id_parts)
    sample_episode = episode[ids]
    sample_step = step[ids]

    nominal_steer = _nominal_pid_from_expert_path(
        trajectory, state[ids, 0], sample_episode, sample_step, LateralPIDSpec(),
    )
    desired_speed = future_speeds[:, -1]
    nominal_longitudinal = np.asarray([
        _longitudinal_control(float(speed), float(target))
        for speed, target in zip(state[ids, 0], desired_speed)
    ], dtype=np.float32)
    base = np.column_stack((nominal_steer, nominal_longitudinal)).astype(np.float32)
    desired = np.stack([
        temporal_path_features(path, speeds, DEFAULT_HORIZONS)
        for path, speeds in zip(trajectory, future_speeds)
    ]).astype(np.float32)

    features = np.zeros((len(ids), 4 + desired.shape[1] + 3 + 3 * len(time_constants)), dtype=np.float32)
    history = ControlEMA(time_constants)
    previous_episode = None
    for output_id, source_id in enumerate(ids):
        if previous_episode != sample_episode[output_id]:
            history = ControlEMA(time_constants)
        features[output_id] = compose_features(
            state[source_id], desired[output_id], base[output_id], history.features(),
        )
        history.update(control[source_id], 0.25)
        previous_episode = sample_episode[output_id]

    bounds = np.asarray(
        (args.maximum_steer_residual, args.maximum_throttle_residual), dtype=np.float32,
    )
    requested = np.clip(control[ids, :2] - base[:, :2], -bounds, bounds).astype(np.float32)
    active = (
        np.isfinite(features).all(axis=1)
        & np.isfinite(requested).all(axis=1)
        & (state[ids, 0] >= 0.3)
        & (control[ids, 2] < 0.5)
        & (np.linalg.norm(trajectory[:, -3:-1], axis=1) >= 2.0)
    )
    val_episodes = {int(value) for value in np.unique(sample_episode) if int(value) % 5 == 0}
    train_ids = np.flatnonzero(active & ~np.isin(sample_episode, list(val_episodes)))
    val_ids = np.flatnonzero(active & np.isin(sample_episode, list(val_episodes)))
    if not len(train_ids) or not len(val_ids):
        raise RuntimeError("episode split produced an empty train or validation set")
    mean = features[train_ids].mean(0)
    std = features[train_ids].std(0).clip(1e-4)
    normalized = ((features - mean) / std).astype(np.float32)

    mirror_raw = features[train_ids].copy()
    # state yaw-rate/lateral acceleration, desired curvature/yaw-rate, base steer,
    # and every steer history channel change sign under left/right mirroring.
    mirror_raw[:, 1] *= -1.0
    mirror_raw[:, 3] *= -1.0
    mirror_raw[:, 4:8] *= -1.0
    mirror_raw[:, 8:12] *= -1.0
    base_start = 4 + desired.shape[1]
    mirror_raw[:, base_start] *= -1.0
    history_start = base_start + 3
    mirror_raw[:, history_start::3] *= -1.0
    mirror_y = requested[train_ids].copy()
    mirror_y[:, 0] *= -1.0
    train_x = np.concatenate((normalized[train_ids], ((mirror_raw - mean) / std).astype(np.float32)))
    train_y = np.concatenate((requested[train_ids], mirror_y))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=args.batch_size, shuffle=True,
    )

    model = TeslaOnlyControlResidualNet(features.shape[1], args.hidden_dim, tuple(bounds)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    best, best_state, best_report, stale = float("inf"), None, None, 0
    bound_tensor = torch.as_tensor(bounds, dtype=torch.float32, device=device)
    for epoch_index in range(1, args.epochs + 1):
        model.train(); losses = []
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            prediction = model(batch_x)
            fit = nn.functional.smooth_l1_loss(prediction, batch_y, beta=0.02)
            identity = (prediction / bound_tensor).square().mean()
            loss = fit + args.residual_regularization * identity
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            prediction = model(torch.from_numpy(normalized[val_ids]).to(device)).cpu().numpy()
        error = np.abs(prediction - requested[val_ids])
        intervention = np.mean(np.abs(prediction / bounds[None]))
        selection = float(error.mean() + args.residual_regularization * intervention)
        report = {
            "epoch": epoch_index,
            "train_loss": float(np.mean(losses)),
            "selection": selection,
            "steer_mae": float(error[:, 0].mean()),
            "throttle_mae": float(error[:, 1].mean()),
            "identity_steer_mae": float(np.abs(requested[val_ids, 0]).mean()),
            "identity_throttle_mae": float(np.abs(requested[val_ids, 1]).mean()),
        }
        print(json.dumps(report), flush=True)
        if selection < best - 1e-6:
            best, stale, best_report = selection, 0, report
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    payload = {
        "mode": "tesla_only_trajectory_control_residual_v1",
        "model_state": best_state,
        "input_dim": int(features.shape[1]),
        "hidden_dim": args.hidden_dim,
        "input_mean": mean,
        "input_std": std,
        "bounds": bounds.tolist(),
        "horizons": list(DEFAULT_HORIZONS),
        "history_time_constants": list(time_constants),
        "maximum_abs_z": 8.0,
        "metadata": {
            "training_contract": "Tesla future odometry and Tesla TM controls only; no Lincoln data",
            "dynamics": str(Path(args.dynamics).expanduser()),
            "train_samples": int(len(train_ids)),
            "validation_samples": int(len(val_ids)),
            "best_validation": best_report,
            "args": vars(args),
        },
    }
    output = Path(args.output).expanduser(); output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    output.with_suffix(".json").write_text(json.dumps(payload["metadata"], indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(output), **best_report}, indent=2))


if __name__ == "__main__":
    main()
