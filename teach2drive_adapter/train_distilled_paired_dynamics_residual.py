from __future__ import annotations

import argparse
import json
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
from .train_paired_vehicle_dynamics import (
    PairedDynamicsSpec,
    VehicleHorizonDynamics,
    build_horizon_examples,
)
from .vehicle_response_adapter import VehicleResponseAdapter


def _load_forward_models(path: Path, device: torch.device):
    payload = torch.load(path, map_location="cpu")
    if payload.get("mode", "separate_forward_models") != "separate_forward_models":
        raise ValueError("distillation requires separate paired source/target forward models")
    spec = PairedDynamicsSpec(
        history=int(payload["spec"]["history"]),
        horizon=int(payload["spec"]["horizon"]),
        hidden_dim=int(payload["spec"]["hidden_dim"]),
        state_history=int(payload["spec"].get("state_history", 0)),
    )
    output_dim = int(payload["output_dim"])
    source = VehicleHorizonDynamics(int(payload["input_dim"]), spec.hidden_dim, output_dim).to(device)
    target = VehicleHorizonDynamics(int(payload["input_dim"]), spec.hidden_dim, output_dim).to(device)
    source.load_state_dict(payload["source_state"])
    target.load_state_dict(payload["target_state"])
    source.eval()
    target.eval()
    return payload, spec, source, target


def _direct_features(
    data,
    keys: np.ndarray,
    response_adapter: VehicleResponseAdapter,
    time_constants: tuple[float, ...],
) -> np.ndarray:
    state = data["state"].astype(np.float32)
    control = data["control"].astype(np.float32)
    episode = data["episode"].astype(np.int64)
    step = data["step"].astype(np.int64)
    lookup: dict[tuple[int, int], np.ndarray] = {}
    for episode_id in np.unique(episode):
        ids = np.flatnonzero(episode == episode_id)
        ids = ids[np.argsort(step[ids])]
        history = CausalControlSummary(time_constants)
        previous_step = None
        for index in ids:
            dt = 0.05 if previous_step is None else max(int(step[index] - previous_step), 1) * 0.05
            current_state = state[index]
            base = control[index]
            speed = abs(float(current_state[0]))
            acceleration = float(current_state[2]) if current_state.shape[0] > 2 else 0.0
            prior = static_prior_action(
                response_adapter,
                np.asarray([speed, 0.0, 0.0, 0.0], dtype=np.float32),
                base,
            )
            lookup[(int(episode_id), int(step[index]))] = np.concatenate(
                (np.asarray([speed, acceleration], dtype=np.float32), history.features(), base, prior),
            ).astype(np.float32)
            history.update(base, dt)
            previous_step = int(step[index])
    return np.stack([lookup[tuple(map(int, key))] for key in keys], axis=0)


@torch.inference_mode()
def _inverse_labels(
    raw_x: np.ndarray,
    payload: dict,
    spec: PairedDynamicsSpec,
    source_model: nn.Module,
    target_model: nn.Module,
    device: torch.device,
    steer_bound: float,
    throttle_bound: float,
    grid_size: int,
    regularization: float,
    tracking_horizon: int,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    x_mean = torch.as_tensor(payload["x_mean"], dtype=torch.float32, device=device)
    x_std = torch.as_tensor(payload["x_std"], dtype=torch.float32, device=device)
    y_mean = torch.as_tensor(payload["y_mean"], dtype=torch.float32, device=device)
    y_std = torch.as_tensor(payload["y_std"], dtype=torch.float32, device=device)
    output_names = tuple(payload["output_names"])
    desired_names = (
        f"speed_delta_h{tracking_horizon}",
        f"yaw_rate_h{tracking_horizon}",
        f"delta_yaw_h{tracking_horizon}",
    )
    tracking_indices = [output_names.index(name) for name in desired_names if name in output_names]
    if len(tracking_indices) < 2:
        raise ValueError(f"missing response outputs for h{tracking_horizon}: {output_names}")
    planned_offset = int(payload["state_dim"]) * (1 + spec.state_history) + 3 * spec.history
    steer_delta = np.linspace(-steer_bound, steer_bound, grid_size, dtype=np.float32)
    throttle_delta = np.linspace(-throttle_bound, throttle_bound, grid_size, dtype=np.float32)
    ds, dt = np.meshgrid(steer_delta, throttle_delta, indexing="ij")
    delta_grid = np.stack((ds.reshape(-1), dt.reshape(-1)), axis=1)
    labels = np.empty((len(raw_x), 3), dtype=np.float32)
    base_errors, adapted_errors = [], []
    index_tensor = torch.as_tensor(tracking_indices, dtype=torch.long, device=device)
    for start in range(0, len(raw_x), batch_size):
        stop = min(start + batch_size, len(raw_x))
        raw = raw_x[start:stop]
        count = len(raw)
        normalized = ((torch.from_numpy(raw).to(device) - x_mean) / x_std).clamp(-8.0, 8.0)
        desired = source_model(normalized) * y_std + y_mean
        base_prediction = target_model(normalized) * y_std + y_mean
        candidates = np.repeat(raw[:, None, :], len(delta_grid), axis=1)
        base_action = raw[:, planned_offset:planned_offset + 3]
        candidate_steer = np.clip(base_action[:, None, 0] + delta_grid[None, :, 0], -1.0, 1.0)
        candidate_throttle = np.clip(base_action[:, None, 1] + delta_grid[None, :, 1], 0.0, 1.0)
        braking = base_action[:, None, 2] >= 0.5
        candidate_throttle = np.where(braking, 0.0, candidate_throttle)
        candidates[:, :, planned_offset] = candidate_steer
        candidates[:, :, planned_offset + 1] = candidate_throttle
        flat = candidates.reshape(count * len(delta_grid), -1)
        flat_normalized = ((torch.from_numpy(flat).to(device) - x_mean) / x_std).clamp(-8.0, 8.0)
        prediction = (target_model(flat_normalized) * y_std + y_mean).reshape(count, len(delta_grid), -1)
        response_error = (
            (prediction.index_select(2, index_tensor) - desired.index_select(1, index_tensor)[:, None, :])
            / y_std.index_select(0, index_tensor).clamp_min(1e-4)[None, None, :]
        ).square().mean(2)
        action_delta = torch.from_numpy(delta_grid).to(device)
        action_penalty = (
            (action_delta[:, 0] / max(steer_bound, 1e-5)).square()
            + (action_delta[:, 1] / max(throttle_bound, 1e-5)).square()
        ) / 2.0
        objective = response_error + regularization * action_penalty[None]
        selected = torch.argmin(objective, dim=1).cpu().numpy()
        chosen = delta_grid[selected]
        labels[start:stop] = base_action
        labels[start:stop, 0] = np.clip(base_action[:, 0] + chosen[:, 0], -1.0, 1.0)
        labels[start:stop, 1] = np.where(
            base_action[:, 2] >= 0.5,
            0.0,
            np.clip(base_action[:, 1] + chosen[:, 1], 0.0, 1.0),
        )
        base_errors.append(
            ((base_prediction.index_select(1, index_tensor) - desired.index_select(1, index_tensor))
             / y_std.index_select(0, index_tensor).clamp_min(1e-4)[None]).square().mean(1).cpu().numpy(),
        )
        adapted_errors.append(response_error[torch.arange(count, device=device), torch.from_numpy(selected).to(device)].cpu().numpy())
    report = {
        "pseudo_base_response_mse": float(np.mean(np.concatenate(base_errors))),
        "pseudo_adapted_response_mse": float(np.mean(np.concatenate(adapted_errors))),
        "pseudo_mean_abs_steer_delta": float(np.mean(np.abs(labels[:, 0] - raw_x[:, planned_offset]))),
        "pseudo_mean_abs_throttle_delta": float(np.mean(np.abs(labels[:, 1] - raw_x[:, planned_offset + 1]))),
    }
    return labels, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill paired Lincoln/Tesla response inversion into a causal TF++ residual")
    parser.add_argument("--paired-checkpoint", required=True)
    parser.add_argument("--target-data", required=True)
    parser.add_argument("--static-prior", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tracking-horizon", type=int, default=4)
    parser.add_argument("--grid-size", type=int, default=9)
    parser.add_argument("--inverse-regularization", type=float, default=0.02)
    parser.add_argument("--maximum-steer-residual", type=float, default=0.08)
    parser.add_argument("--maximum-throttle-residual", type=float, default=0.25)
    parser.add_argument("--distill-regularization", type=float, default=0.05)
    parser.add_argument("--history-time-constants", default="0.1,0.25,0.5,1.0")
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--inverse-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=10301)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.paired_checkpoint).expanduser()
    payload, spec, source_model, target_model = _load_forward_models(checkpoint_path, device)
    output_horizons = tuple(int(value) for value in payload["spec"].get("output_horizons", (spec.horizon,)))
    raw_x, _, groups, names, keys = build_horizon_examples(
        args.target_data, spec, output_horizons, return_keys=True,
    )
    if tuple(names) != tuple(payload["output_names"]):
        raise ValueError("paired checkpoint and target data output representations differ")
    response_adapter = VehicleResponseAdapter.load(args.static_prior)
    time_constants = tuple(float(value) for value in args.history_time_constants.split(","))
    target_data = np.load(Path(args.target_data).expanduser(), allow_pickle=True)
    features = _direct_features(target_data, keys, response_adapter, time_constants)
    labels, inverse_report = _inverse_labels(
        raw_x, payload, spec, source_model, target_model, device,
        args.maximum_steer_residual, args.maximum_throttle_residual,
        args.grid_size, args.inverse_regularization, args.tracking_horizon,
        args.inverse_batch_size,
    )
    validation = np.asarray([int(value) % 5 == 0 for value in groups])
    train = ~validation
    mean = features[train].mean(0)
    std = features[train].std(0).clip(1e-4)
    normalized = ((features - mean) / std).astype(np.float32)
    base = target_data["control"].astype(np.float32)
    key_lookup = {
        (int(e), int(s)): base[i]
        for i, (e, s) in enumerate(zip(target_data["episode"], target_data["step"]))
    }
    aligned_base = np.stack([key_lookup[tuple(map(int, key))] for key in keys], axis=0).astype(np.float32)
    steer_mask = np.abs(target_data["state"][:, 0]).mean() >= 0.0
    masks = np.ones(len(features), dtype=np.float32)
    throttle_mask = (aligned_base[:, 2] < 0.5).astype(np.float32)
    dataset = TensorDataset(
        torch.from_numpy(normalized), torch.from_numpy(aligned_base), torch.from_numpy(labels),
        torch.from_numpy(masks), torch.from_numpy(throttle_mask),
    )
    loader = DataLoader(
        torch.utils.data.Subset(dataset, np.flatnonzero(train).tolist()),
        batch_size=args.batch_size, shuffle=True,
    )
    model = ExpertCausalResidual(features.shape[1], args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    bounds = torch.tensor(
        [args.maximum_steer_residual, args.maximum_throttle_residual],
        dtype=torch.float32, device=device,
    )
    safe_bounds = bounds.clamp_min(1e-6)

    def masked_mean(value, mask):
        return torch.sum(value * mask) / mask.sum().clamp_min(1.0)

    best, best_state, best_report, stale = float("inf"), None, None, 0
    validation_ids = np.flatnonzero(validation)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for bx, bb, by, sm, tm in loader:
            bx, bb, by, sm, tm = (value.to(device) for value in (bx, bb, by, sm, tm))
            adapted = compose_expert_action(model(bx), bb, bb[:, 2], bounds)
            steer_loss = masked_mean(nn.functional.smooth_l1_loss(adapted[:, 0], by[:, 0], reduction="none", beta=0.01), sm)
            throttle_loss = masked_mean(nn.functional.smooth_l1_loss(adapted[:, 1], by[:, 1], reduction="none", beta=0.02), tm)
            residual = (adapted[:, :2] - bb[:, :2]) / safe_bounds
            loss = steer_loss + throttle_loss + args.distill_regularization * residual.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            ids = validation_ids
            bx = torch.from_numpy(normalized[ids]).to(device)
            bb = torch.from_numpy(aligned_base[ids]).to(device)
            by = torch.from_numpy(labels[ids]).to(device)
            adapted = compose_expert_action(model(bx), bb, bb[:, 2], bounds)
            base_mae = torch.mean(torch.abs(bb[:, :2] - by[:, :2]), dim=0)
            adapted_mae = torch.mean(torch.abs(adapted[:, :2] - by[:, :2]), dim=0)
            change = torch.mean(torch.abs(adapted[:, :2] - bb[:, :2]), dim=0)
            selection = float(adapted_mae.sum() + 0.25 * change.sum())
        report = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "selection": selection,
            "base_steer_mae": float(base_mae[0]),
            "adapted_steer_mae": float(adapted_mae[0]),
            "base_throttle_mae": float(base_mae[1]),
            "adapted_throttle_mae": float(adapted_mae[1]),
            "mean_abs_steer_delta": float(change[0]),
            "mean_abs_throttle_delta": float(change[1]),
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
        raise RuntimeError("distillation produced no checkpoint")
    saved = {
        "adapter_state": best_state,
        "input_dim": int(features.shape[1]),
        "input_mean": mean,
        "input_std": std,
        "spec": {
            "hidden_dim": args.hidden_dim,
            "history_time_constants": list(time_constants),
            "acceleration_time_constant": 0.25,
            "maximum_steer_residual": args.maximum_steer_residual,
            "maximum_throttle_residual": args.maximum_throttle_residual,
            "prior_regularization": args.distill_regularization,
            "residual_center": "base",
            "history_source": "paired_target_base",
        },
        "metadata": {
            "paired_checkpoint": str(checkpoint_path),
            "target_data": str(Path(args.target_data).expanduser()),
            "static_prior": str(Path(args.static_prior).expanduser()),
            "tracking_horizon": args.tracking_horizon,
            "grid_size": args.grid_size,
            "inverse_regularization": args.inverse_regularization,
            "samples": int(len(features)),
            "inverse_report": inverse_report,
            "best_validation": best_report,
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, output)
    print(json.dumps({"saved": str(output), **inverse_report, **best_report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
