from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .expert_causal_vehicle_adapter import (
    CausalControlSummary,
    ExpertCausalResidual,
    compose_expert_action,
)
from .causal_vehicle_adapter import static_prior_action
from .train_expert_causal_vehicle_adapter import _base_actions
from .vehicle_response_adapter import VehicleResponseAdapter


def _filtered_acceleration(
    speed: np.ndarray,
    episode_groups: list[np.ndarray],
    frame: np.ndarray,
    time_constant: float,
) -> np.ndarray:
    result = np.zeros(len(speed), dtype=np.float32)
    for ids in episode_groups:
        previous_speed = None
        previous_frame = None
        filtered = 0.0
        for index in ids:
            frame_delta = 1 if previous_frame is None else max(int(frame[index] - previous_frame), 1)
            dt = frame_delta / 4.0
            raw = 0.0 if previous_speed is None else (float(speed[index]) - previous_speed) / dt
            alpha = 1.0 - math.exp(-dt / float(time_constant))
            filtered += alpha * (raw - filtered)
            result[index] = filtered
            previous_speed = float(speed[index])
            previous_frame = int(frame[index])
    return result


@torch.inference_mode()
def _rollout_features(
    model: ExpertCausalResidual | None,
    base: np.ndarray,
    prior: np.ndarray,
    speed: np.ndarray,
    acceleration: np.ndarray,
    frame: np.ndarray,
    episode_groups: list[np.ndarray],
    time_constants: tuple[float, ...],
    input_mean: np.ndarray | None,
    input_std: np.ndarray | None,
    bounds: torch.Tensor,
    deployment_blend: float,
    device: torch.device,
) -> np.ndarray:
    input_dim = 2 + 3 * len(time_constants) + 6
    result = np.zeros((len(speed), input_dim), dtype=np.float32)
    histories = [CausalControlSummary(time_constants) for _ in episode_groups]
    previous_frames: list[int | None] = [None] * len(episode_groups)
    maximum_length = max(len(ids) for ids in episode_groups)
    for step in range(maximum_length):
        active = [group for group, ids in enumerate(episode_groups) if step < len(ids)]
        ids = np.asarray([episode_groups[group][step] for group in active], dtype=np.int64)
        rows = np.asarray([
            np.concatenate((
                np.asarray([speed[index], acceleration[index]], dtype=np.float32),
                histories[group].features(),
                base[index],
                prior[index],
            ))
            for group, index in zip(active, ids)
        ], dtype=np.float32)
        result[ids] = rows
        if model is None:
            applied = prior[ids]
        else:
            mean = torch.as_tensor(input_mean, dtype=torch.float32, device=device)
            std = torch.as_tensor(input_std, dtype=torch.float32, device=device)
            normalized = (
                (torch.from_numpy(rows).to(device) - mean) / std
            ).clamp(-6.0, 6.0)
            logits = model(normalized)
            base_tensor = torch.from_numpy(base[ids]).to(device)
            prior_tensor = torch.from_numpy(prior[ids]).to(device)
            learned = compose_expert_action(
                logits, prior_tensor, base_tensor[:, 2], bounds,
            )
            applied = (
                prior_tensor + float(deployment_blend) * (learned - prior_tensor)
            ).cpu().numpy()
            applied[:, 0] = np.clip(applied[:, 0], -1.0, 1.0)
            applied[:, 1] = np.clip(applied[:, 1], 0.0, 1.0)
            applied[:, 2] = base[ids, 2]
            applied[applied[:, 2] >= 0.5, 1] = 0.0
        for row, group, index in zip(applied, active, ids):
            previous = previous_frames[group]
            frame_delta = 1 if previous is None else max(int(frame[index] - previous), 1)
            histories[group].update(row, frame_delta / 4.0)
            previous_frames[group] = int(frame[index])
    return result


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.sum(value * mask.float()) / mask.float().sum().clamp_min(1.0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a self-history causal vehicle adapter from canonical expert data only",
    )
    parser.add_argument("--cache", required=True)
    parser.add_argument("--static-prior", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--history-time-constants", default="0.1,0.25,0.5,1.0")
    parser.add_argument("--acceleration-time-constant", type=float, default=0.25)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--maximum-steer-residual", type=float, default=0.10)
    parser.add_argument("--maximum-throttle-residual", type=float, default=0.0)
    parser.add_argument("--prior-regularization", type=float, default=0.5)
    parser.add_argument("--deployment-blend", type=float, default=1.0)
    parser.add_argument("--steer-deadband", type=float, default=0.015)
    parser.add_argument("--throttle-deadband", type=float, default=0.03)
    parser.add_argument("--minimum-steer-speed", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=4301)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 0.0 < float(args.deployment_blend) <= 1.0:
        parser.error("--deployment-blend must be in (0, 1]")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    arrays = np.load(Path(args.cache).expanduser(), allow_pickle=True)
    base = _base_actions(arrays)
    expert = arrays["control_target"].astype(np.float32)
    speed = np.abs(arrays["scalar"][:, 0].astype(np.float32))
    if args.static_prior:
        response_adapter = VehicleResponseAdapter.load(Path(args.static_prior).expanduser())
        prior = np.asarray([
            static_prior_action(
                response_adapter,
                np.asarray([value, 0.0, 0.0, 0.0], dtype=np.float32),
                action,
            )
            for value, action in zip(speed, base)
        ], dtype=np.float32)
    else:
        prior = base.copy()
    episode = arrays["sample_episode"].astype(np.int64)
    frame = arrays["sample_frame"].astype(np.int64)
    episode_groups = []
    for episode_id in np.unique(episode):
        ids = np.flatnonzero(episode == episode_id)
        episode_groups.append(ids[np.argsort(frame[ids])])
    acceleration = _filtered_acceleration(
        speed, episode_groups, frame, float(args.acceleration_time_constant),
    )
    time_constants = tuple(float(value) for value in args.history_time_constants.split(","))
    control_mask = arrays["control_mask"].reshape(-1).astype(np.float32) > 0.5
    validation = np.asarray([int(value) % 7 == 0 for value in episode])
    train = ~validation
    steer_mask = control_mask & (speed >= float(args.minimum_steer_speed))
    throttle_mask = (
        control_mask
        & ((base[:, 2] >= 0.5) == (expert[:, 2] >= 0.5))
        & (base[:, 2] < 0.5)
    )
    target = expert.copy()
    steer_identity = np.abs(expert[:, 0] - prior[:, 0]) < float(args.steer_deadband)
    throttle_identity = np.abs(expert[:, 1] - prior[:, 1]) < float(args.throttle_deadband)
    target[steer_identity, 0] = prior[steer_identity, 0]
    target[throttle_identity, 1] = prior[throttle_identity, 1]

    bounds = torch.tensor(
        [args.maximum_steer_residual, args.maximum_throttle_residual],
        dtype=torch.float32,
        device=device,
    )
    model = ExpertCausalResidual(
        2 + 3 * len(time_constants) + 6, int(args.hidden_dim),
    ).to(device)
    initial_features = _rollout_features(
        None, base, prior, speed, acceleration, frame, episode_groups, time_constants,
        None, None, bounds, float(args.deployment_blend), device,
    )
    input_mean = initial_features[train].mean(0)
    input_std = initial_features[train].std(0).clip(1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    effective_bounds = (bounds * float(args.deployment_blend)).clamp_min(1e-6)
    best_loss = float("inf")
    best_state = None
    best_report = None
    stale = 0

    for epoch_index in range(1, int(args.epochs) + 1):
        model.eval()
        rollout = _rollout_features(
            model, base, prior, speed, acceleration, frame, episode_groups, time_constants,
            input_mean, input_std, bounds, float(args.deployment_blend), device,
        )
        normalized = ((rollout - input_mean) / input_std).clip(-6.0, 6.0).astype(np.float32)
        dataset = TensorDataset(
            torch.from_numpy(normalized),
            torch.from_numpy(prior),
            torch.from_numpy(base),
            torch.from_numpy(target),
            torch.from_numpy(steer_mask),
            torch.from_numpy(throttle_mask),
        )
        train_ids = np.flatnonzero(train)
        loader = DataLoader(
            torch.utils.data.Subset(dataset, train_ids.tolist()),
            batch_size=int(args.batch_size),
            shuffle=True,
        )
        model.train()
        losses = []
        for ninput, prior_action, base_action, target_action, smask, tmask in loader:
            ninput = ninput.to(device)
            prior_action = prior_action.to(device)
            base_action = base_action.to(device)
            target_action = target_action.to(device)
            smask = smask.to(device)
            tmask = tmask.to(device)
            learned = compose_expert_action(
                model(ninput), prior_action, base_action[:, 2], bounds,
            )
            adapted = prior_action + float(args.deployment_blend) * (learned - prior_action)
            loss = torch.zeros((), dtype=torch.float32, device=device)
            if args.maximum_steer_residual > 0.0:
                loss = loss + _masked_mean(
                    nn.functional.smooth_l1_loss(
                        adapted[:, 0], target_action[:, 0], reduction="none", beta=0.02,
                    ),
                    smask,
                )
            if args.maximum_throttle_residual > 0.0:
                loss = loss + _masked_mean(
                    nn.functional.smooth_l1_loss(
                        adapted[:, 1], target_action[:, 1], reduction="none", beta=0.04,
                    ),
                    tmask,
                )
            residual = (adapted[:, :2] - prior_action[:, :2]) / effective_bounds
            loss = loss + float(args.prior_regularization) * residual.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        model.eval()
        validation_rollout = _rollout_features(
            model, base, prior, speed, acceleration, frame, episode_groups, time_constants,
            input_mean, input_std, bounds, float(args.deployment_blend), device,
        )
        validation_normalized = (
            (validation_rollout - input_mean) / input_std
        ).clip(-6.0, 6.0).astype(np.float32)
        ids = np.flatnonzero(validation)
        with torch.inference_mode():
            ninput = torch.from_numpy(validation_normalized[ids]).to(device)
            prior_action = torch.from_numpy(prior[ids]).to(device)
            base_action = torch.from_numpy(base[ids]).to(device)
            target_action = torch.from_numpy(expert[ids]).to(device)
            learned = compose_expert_action(
                model(ninput), prior_action, base_action[:, 2], bounds,
            )
            adapted = prior_action + float(args.deployment_blend) * (learned - prior_action)
            smask = torch.from_numpy(steer_mask[ids]).to(device)
            tmask = torch.from_numpy(throttle_mask[ids]).to(device)
            steer_before = float(_masked_mean(torch.abs(prior_action[:, 0] - target_action[:, 0]), smask))
            steer_after = float(_masked_mean(torch.abs(adapted[:, 0] - target_action[:, 0]), smask))
            throttle_before = float(_masked_mean(torch.abs(prior_action[:, 1] - target_action[:, 1]), tmask))
            throttle_after = float(_masked_mean(torch.abs(adapted[:, 1] - target_action[:, 1]), tmask))
            steer_change = float(torch.mean(torch.abs(adapted[:, 0] - prior_action[:, 0])))
            throttle_change = float(torch.mean(torch.abs(adapted[:, 1] - prior_action[:, 1])))
        selection = (
            (steer_after if args.maximum_steer_residual > 0.0 else 0.0)
            + (throttle_after if args.maximum_throttle_residual > 0.0 else 0.0)
            + 0.75 * (steer_change + throttle_change)
        )
        report = {
            "epoch": epoch_index,
            "train_loss": float(np.mean(losses)),
            "selection": selection,
            "validation_steer_mae_prior": steer_before,
            "validation_steer_mae_adapted": steer_after,
            "validation_throttle_mae_prior": throttle_before,
            "validation_throttle_mae_adapted": throttle_after,
            "mean_abs_steer_change_from_prior": steer_change,
            "mean_abs_throttle_change_from_prior": throttle_change,
        }
        print(json.dumps(report), flush=True)
        if selection < best_loss - 1e-5:
            best_loss = selection
            stale = 0
            best_report = report
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= int(args.patience):
                break

    if best_state is None or best_report is None:
        raise RuntimeError("training produced no checkpoint")
    payload = {
        "adapter_state": best_state,
        "input_dim": int(initial_features.shape[1]),
        "input_mean": input_mean,
        "input_std": input_std,
        "spec": {
            "hidden_dim": int(args.hidden_dim),
            "history_time_constants": list(time_constants),
            "acceleration_time_constant": float(args.acceleration_time_constant),
            "maximum_steer_residual": float(args.maximum_steer_residual),
            "maximum_throttle_residual": float(args.maximum_throttle_residual),
            "prior_regularization": float(args.prior_regularization),
            "deployment_blend": float(args.deployment_blend),
        },
        "metadata": {
            "cache": str(Path(args.cache).expanduser()),
            "data_source": "canonical_expert_cache_only",
            "control_prior": (
                str(Path(args.static_prior).expanduser())
                if args.static_prior else "unmodified_tfpp_direct_pid"
            ),
            "history_policy": "self_rollout",
            "samples": int(len(speed)),
            "best_validation": best_report,
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps({"saved": str(output), **best_report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
