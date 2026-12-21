from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .causal_vehicle_adapter import static_prior_action
from .expert_causal_vehicle_adapter import (
    CausalControlSummary,
    ExpertCausalResidual,
    compose_expert_action,
)
from .vehicle_response_adapter import VehicleResponseAdapter


TARGET_SPEEDS = np.asarray([0.0, 4.0, 8.0, 10.0, 13.88888888, 16.0, 17.77777777, 20.0])
LONGITUDINAL_PARAMS = np.asarray([
    1.1990342347353184, -0.8057602384167799, 1.710818710950062,
    0.921890257450335, 1.556497522998393, -0.7013479734904027,
    1.031266635497984,
])


@dataclass(frozen=True)
class LateralPIDSpec:
    kp: float = 3.118357247806046
    kd: float = 1.3782508892109167
    ki: float = 0.6406067986034124
    speed_scale: float = 0.9755321901954155
    speed_offset: float = 1.9152884533402488
    minimum_lookahead: float = 24.0
    maximum_lookahead: float = 105.0
    window_size: int = 6
    runtime_hz: float = 20.0
    dataset_hz: float = 4.0


def _runtime_lateral_pid(
    checkpoint_flat: np.ndarray,
    scalar: np.ndarray,
    episode: np.ndarray,
    frame: np.ndarray,
    spec: LateralPIDSpec,
) -> np.ndarray:
    """Reproduce TF++ direct-controller lookahead at the 4 Hz cache samples."""

    checkpoints = checkpoint_flat.reshape(len(checkpoint_flat), -1, 2)
    output = np.zeros(len(checkpoint_flat), dtype=np.float32)
    substeps = max(1, int(round(spec.runtime_hz / spec.dataset_hz)))
    for episode_id in np.unique(episode):
        ids = np.flatnonzero(episode == episode_id)
        ids = ids[np.argsort(frame[ids])]
        window: list[float] = []
        previous_error = None
        for index in ids:
            speed_kmh = abs(float(scalar[index, 0])) * 3.6
            lookahead = np.clip(
                spec.speed_scale * speed_kmh + spec.speed_offset,
                spec.minimum_lookahead,
                spec.maximum_lookahead,
            ) / 10.0 - 2.0
            point_index = min(int(lookahead), checkpoints.shape[1] - 1)
            point = checkpoints[index, point_index]
            error = math.atan2(float(point[1]), max(float(point[0]), 1e-3)) / (0.5 * math.pi)
            start = error if previous_error is None else previous_error
            for substep in range(1, substeps + 1):
                window.append(start + (error - start) * (substep / substeps))
                window = window[-int(spec.window_size):]
            derivative = 0.0 if len(window) < 2 else window[-1] - window[-2]
            integral = float(np.mean(window)) if window else 0.0
            output[index] = np.clip(
                spec.kp * error + spec.kd * derivative + spec.ki * integral,
                -1.0,
                1.0,
            )
            previous_error = error
    return output


def _target_speed(speed_logits: np.ndarray, stop_threshold: float = 0.9) -> np.ndarray:
    shifted = speed_logits - np.max(speed_logits, axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= np.sum(probabilities, axis=1, keepdims=True)
    expected = probabilities @ TARGET_SPEEDS.astype(np.float32)
    return np.where(probabilities[:, 0] > stop_threshold, 0.0, expected).astype(np.float32)


def _longitudinal_control(speed: float, target_speed: float) -> tuple[float, float]:
    brake = target_speed < 0.01 or speed / max(target_speed, 1e-6) > 1.1
    if target_speed < 1e-5 or brake:
        return 0.0, 1.0
    target_speed = max(target_speed, 1.0 / 3.6)
    speed_kmh, target_kmh = speed * 3.6, target_speed * 3.6
    speed_error = target_kmh - speed_kmh
    if speed_error > 1.89:
        return 1.0, 0.0
    if speed_kmh / target_kmh > LONGITUDINAL_PARAMS[-1]:
        return 0.0, 1.0
    clipped_error = max(speed_error, 0.0) / 100.0
    scaled_speed = speed_kmh / 100.0
    features = np.asarray([
        scaled_speed, scaled_speed**2, 100.0 * clipped_error, clipped_error**2,
        scaled_speed * clipped_error, scaled_speed**2 * clipped_error,
    ])
    return float(np.clip(features @ LONGITUDINAL_PARAMS[:-1], 0.0, 1.0)), 0.0


def _base_actions(arrays) -> np.ndarray:
    steer = _runtime_lateral_pid(
        arrays["checkpoint_flat"].astype(np.float32),
        arrays["scalar"].astype(np.float32),
        arrays["sample_episode"].astype(np.int64),
        arrays["sample_frame"].astype(np.int64),
        LateralPIDSpec(),
    )
    target_speed = _target_speed(arrays["speed_logits"].astype(np.float32))
    speed = np.abs(arrays["scalar"][:, 0].astype(np.float32))
    longitudinal = np.asarray([
        _longitudinal_control(float(value), float(target))
        for value, target in zip(speed, target_speed)
    ], dtype=np.float32)
    return np.column_stack((steer, longitudinal)).astype(np.float32)


def _causal_examples(
    arrays,
    base: np.ndarray,
    prior: np.ndarray,
    history_actions: np.ndarray,
    time_constants: tuple[float, ...],
    acceleration_time_constant: float,
) -> tuple[np.ndarray, np.ndarray]:
    speed = np.abs(arrays["scalar"][:, 0].astype(np.float32))
    episode = arrays["sample_episode"].astype(np.int64)
    frame = arrays["sample_frame"].astype(np.int64)
    expert = arrays["control_target"].astype(np.float32)
    features = np.zeros((len(speed), 2 + 3 * len(time_constants) + 6), dtype=np.float32)
    acceleration = np.zeros(len(speed), dtype=np.float32)
    for episode_id in np.unique(episode):
        ids = np.flatnonzero(episode == episode_id)
        ids = ids[np.argsort(frame[ids])]
        history = CausalControlSummary(time_constants)
        previous_speed = None
        filtered_acceleration = 0.0
        previous_frame = None
        for index in ids:
            frame_delta = 1 if previous_frame is None else max(int(frame[index] - previous_frame), 1)
            dt = frame_delta / 4.0
            raw_acceleration = 0.0 if previous_speed is None else (float(speed[index]) - previous_speed) / dt
            alpha = 1.0 - math.exp(-dt / acceleration_time_constant)
            filtered_acceleration += alpha * (raw_acceleration - filtered_acceleration)
            acceleration[index] = filtered_acceleration
            features[index] = np.concatenate((
                np.asarray([speed[index], filtered_acceleration], dtype=np.float32),
                history.features(),
                base[index],
                prior[index],
            ))
            history.update(history_actions[index], dt)
            previous_speed = float(speed[index])
            previous_frame = int(frame[index])
    return features, acceleration


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a causal residual on canonical Tesla expert controls")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--static-prior", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history-time-constants", default="0.1,0.25,0.5,1.0")
    parser.add_argument("--acceleration-time-constant", type=float, default=0.25)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--maximum-steer-residual", type=float, default=0.06)
    parser.add_argument("--maximum-throttle-residual", type=float, default=0.10)
    parser.add_argument("--prior-regularization", type=float, default=0.25)
    parser.add_argument(
        "--residual-center", choices=("prior", "base"), default="prior",
        help="Action around which the bounded learned residual is composed.",
    )
    parser.add_argument(
        "--history-source", choices=("expert", "base", "prior"), default="expert",
        help="Causal control history used during training.",
    )
    parser.add_argument("--steer-deadband", type=float, default=0.015)
    parser.add_argument("--throttle-deadband", type=float, default=0.03)
    parser.add_argument("--minimum-steer-speed", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=3501)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    arrays = np.load(Path(args.cache).expanduser(), allow_pickle=True)
    base = _base_actions(arrays)
    speed = np.abs(arrays["scalar"][:, 0].astype(np.float32))
    expert = arrays["control_target"].astype(np.float32)
    control_mask = arrays["control_mask"].reshape(-1).astype(np.float32) > 0.5
    response_adapter = VehicleResponseAdapter.load(args.static_prior)
    prior = np.asarray([
        static_prior_action(
            response_adapter,
            np.asarray([value, 0.0, 0.0, 0.0], dtype=np.float32),
            action,
        )
        for value, action in zip(speed, base)
    ], dtype=np.float32)
    time_constants = tuple(float(value) for value in args.history_time_constants.split(","))
    history_actions = {"expert": expert, "base": base, "prior": prior}[args.history_source]
    features, acceleration = _causal_examples(
        arrays, base, prior, history_actions, time_constants,
        float(args.acceleration_time_constant),
    )
    episode = arrays["sample_episode"].astype(np.int64)
    validation = np.asarray([int(value) % 7 == 0 for value in episode])
    train = ~validation
    input_mean = features[train].mean(0)
    input_std = features[train].std(0).clip(1e-4)
    normalized = ((features - input_mean) / input_std).astype(np.float32)
    steer_mask = control_mask & (speed >= float(args.minimum_steer_speed))
    same_brake = (base[:, 2] >= 0.5) == (expert[:, 2] >= 0.5)
    throttle_mask = control_mask & same_brake & (base[:, 2] < 0.5)
    center = base if args.residual_center == "base" else prior
    # Ignore tiny expert/center differences: at 4 Hz they are dominated by
    # sampling phase and should not cause a persistent 20 Hz intervention.
    target = expert.copy()
    target[np.abs(expert[:, 0] - center[:, 0]) < float(args.steer_deadband), 0] = center[
        np.abs(expert[:, 0] - center[:, 0]) < float(args.steer_deadband), 0
    ]
    target[np.abs(expert[:, 1] - center[:, 1]) < float(args.throttle_deadband), 1] = center[
        np.abs(expert[:, 1] - center[:, 1]) < float(args.throttle_deadband), 1
    ]

    dataset = TensorDataset(
        torch.from_numpy(normalized), torch.from_numpy(prior), torch.from_numpy(base),
        torch.from_numpy(target), torch.from_numpy(steer_mask), torch.from_numpy(throttle_mask),
    )
    train_ids = np.flatnonzero(train).tolist()
    validation_ids = np.flatnonzero(validation)
    loader = DataLoader(torch.utils.data.Subset(dataset, train_ids), batch_size=args.batch_size, shuffle=True)
    model = ExpertCausalResidual(features.shape[1], args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    bounds = torch.tensor(
        [args.maximum_steer_residual, args.maximum_throttle_residual],
        dtype=torch.float32,
        device=device,
    )
    safe_bounds = bounds.clamp_min(1e-6)

    def masked_mean(value, mask):
        return torch.sum(value * mask.float()) / mask.float().sum().clamp_min(1.0)

    best_loss, best_state, best_report, stale = float("inf"), None, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        for ninput, prior_action, base_action, target_action, smask, tmask in loader:
            ninput, prior_action, base_action = ninput.to(device), prior_action.to(device), base_action.to(device)
            target_action, smask, tmask = target_action.to(device), smask.to(device), tmask.to(device)
            center_action = base_action if args.residual_center == "base" else prior_action
            adapted = compose_expert_action(model(ninput), center_action, base_action[:, 2], bounds)
            steer_loss = masked_mean(nn.functional.smooth_l1_loss(adapted[:, 0], target_action[:, 0], reduction="none", beta=0.02), smask)
            throttle_loss = masked_mean(nn.functional.smooth_l1_loss(adapted[:, 1], target_action[:, 1], reduction="none", beta=0.04), tmask)
            residual = (adapted[:, :2] - center_action[:, :2]) / safe_bounds
            loss = steer_loss + throttle_loss + float(args.prior_regularization) * residual.square().mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            losses.append(float(loss.detach()))

        model.eval()
        with torch.inference_mode():
            ids = validation_ids
            ninput = torch.from_numpy(normalized[ids]).to(device)
            prior_action = torch.from_numpy(prior[ids]).to(device)
            base_action = torch.from_numpy(base[ids]).to(device)
            target_action = torch.from_numpy(expert[ids]).to(device)
            smask = torch.from_numpy(steer_mask[ids]).to(device)
            tmask = torch.from_numpy(throttle_mask[ids]).to(device)
            center_action = base_action if args.residual_center == "base" else prior_action
            adapted = compose_expert_action(model(ninput), center_action, base_action[:, 2], bounds)
            steer_mae_prior = float(masked_mean(torch.abs(prior_action[:, 0] - target_action[:, 0]), smask))
            steer_mae_adapted = float(masked_mean(torch.abs(adapted[:, 0] - target_action[:, 0]), smask))
            throttle_mae_prior = float(masked_mean(torch.abs(prior_action[:, 1] - target_action[:, 1]), tmask))
            throttle_mae_adapted = float(masked_mean(torch.abs(adapted[:, 1] - target_action[:, 1]), tmask))
            steer_change = float(torch.mean(torch.abs(adapted[:, 0] - center_action[:, 0])))
            throttle_change = float(torch.mean(torch.abs(adapted[:, 1] - center_action[:, 1])))
            selection = steer_mae_adapted + throttle_mae_adapted + 0.5 * (steer_change + throttle_change)
        report = {
            "epoch": epoch, "train_loss": float(np.mean(losses)), "selection": selection,
            "validation_steer_mae_prior": steer_mae_prior,
            "validation_steer_mae_adapted": steer_mae_adapted,
            "validation_throttle_mae_prior": throttle_mae_prior,
            "validation_throttle_mae_adapted": throttle_mae_adapted,
            "mean_abs_steer_change_from_prior": steer_change,
            "mean_abs_throttle_change_from_prior": throttle_change,
            "residual_center": args.residual_center,
        }
        print(json.dumps(report), flush=True)
        if selection < best_loss - 1e-5:
            best_loss, stale, best_report = selection, 0, report
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is None or best_report is None:
        raise RuntimeError("training produced no checkpoint")
    payload = {
        "adapter_state": best_state,
        "input_dim": int(features.shape[1]),
        "input_mean": input_mean,
        "input_std": input_std,
        "spec": {
            "hidden_dim": args.hidden_dim,
            "history_time_constants": list(time_constants),
            "acceleration_time_constant": args.acceleration_time_constant,
            "maximum_steer_residual": args.maximum_steer_residual,
            "maximum_throttle_residual": args.maximum_throttle_residual,
            "prior_regularization": args.prior_regularization,
            "residual_center": args.residual_center,
            "history_source": args.history_source,
        },
        "metadata": {
            "cache": str(Path(args.cache).expanduser()),
            "static_prior": str(Path(args.static_prior).expanduser()),
            "base_pid": "correct_tfpp_direct_lookahead_div10_minus2",
            "samples": int(len(features)),
            "steer_samples": int(steer_mask.sum()),
            "throttle_samples": int(throttle_mask.sum()),
            "best_validation": best_report,
            "longitudinal_acceleration_p95": float(np.quantile(np.abs(acceleration), 0.95)),
        },
    }
    output = Path(args.output).expanduser(); output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps({"saved": str(output), **best_report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
