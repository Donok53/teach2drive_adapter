from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .causal_vehicle_adapter import CausalVehicleResidual, compose_action, static_prior_action
from .train_paired_vehicle_dynamics import (
    PairedDynamicsSpec,
    VehicleHorizonDynamics,
    build_horizon_examples,
)
from .vehicle_response_adapter import VehicleResponseAdapter


def _load_forward_models(path: Path, device: torch.device):
    payload = torch.load(path, map_location="cpu")
    spec_payload = payload["spec"]
    spec = PairedDynamicsSpec(
        history=int(spec_payload["history"]),
        horizon=int(spec_payload["horizon"]),
        hidden_dim=int(spec_payload["hidden_dim"]),
        state_history=int(spec_payload.get("state_history", 0)),
    )
    output_dim = int(payload["output_dim"])
    source = VehicleHorizonDynamics(int(payload["input_dim"]), spec.hidden_dim, output_dim).to(device)
    target = VehicleHorizonDynamics(int(payload["input_dim"]), spec.hidden_dim, output_dim).to(device)
    source.load_state_dict(payload["source_state"])
    target.load_state_dict(payload["target_state"])
    source.eval(); target.eval()
    for model in (source, target):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return payload, spec, source, target


def _model_prediction(model, raw, mean, std, y_mean, y_std):
    normalized = ((raw - mean) / std).clamp(-8.0, 8.0)
    return model(normalized) * y_std + y_mean


def _tracking(prediction, desired, y_std, output_ids=None):
    if output_ids is not None:
        prediction = prediction[:, output_ids]
        desired = desired[:, output_ids]
        y_std = y_std[output_ids]
    return torch.mean(((prediction - desired) / y_std.clamp_min(1e-4)).square(), dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a direct bounded causal vehicle residual")
    parser.add_argument("--forward-checkpoint", required=True)
    parser.add_argument("--target-data", required=True)
    parser.add_argument("--static-prior", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--maximum-steer-residual", type=float, default=0.10)
    parser.add_argument("--maximum-throttle-residual", type=float, default=0.18)
    parser.add_argument("--prior-regularization", type=float, default=0.08)
    parser.add_argument(
        "--tracking-outputs", choices=("all", "lateral", "longitudinal"), default="all",
        help="Response channels used to train/select the causal residual.",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=3401)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    forward_payload, spec, source_model, target_model = _load_forward_models(
        Path(args.forward_checkpoint).expanduser(), device,
    )
    horizons = tuple(int(x) for x in forward_payload["spec"].get("output_horizons", [spec.horizon]))
    output_names = list(forward_payload.get("output_names", []))
    if args.tracking_outputs == "all":
        tracking_output_ids = None
        selected_output_names = output_names
    else:
        lateral_tokens = ("lateral_displacement", "delta_yaw", "yaw_rate")
        longitudinal_tokens = ("forward_displacement", "speed_delta")
        tokens = lateral_tokens if args.tracking_outputs == "lateral" else longitudinal_tokens
        tracking_output_ids = [
            index for index, name in enumerate(output_names)
            if any(token in name for token in tokens)
        ]
        if not tracking_output_ids:
            raise ValueError(
                f"No {args.tracking_outputs} response outputs in checkpoint: {output_names}",
            )
        selected_output_names = [output_names[index] for index in tracking_output_ids]
    raw_dynamics, _, groups, _ = build_horizon_examples(
        args.target_data, spec, horizons,
    )
    state_dim = int(forward_payload["state_dim"])
    causal_dim = state_dim + spec.state_history * state_dim + spec.history * 3
    future = raw_dynamics[:, causal_dim:].reshape(len(raw_dynamics), spec.horizon, 3)
    # The forward models are most reliable in the constant-action regime used
    # by the old inverse.  Retain only those in-distribution examples.
    constant = np.max(np.abs(future - future[:, :1]), axis=(1, 2)) <= 1e-6
    raw_dynamics = raw_dynamics[constant]
    groups = groups[constant]
    base = future[constant, 0].astype(np.float32)
    state = raw_dynamics[:, :state_dim]
    response_adapter = VehicleResponseAdapter.load(args.static_prior)
    prior = np.asarray([
        static_prior_action(response_adapter, state_row, base_row)
        for state_row, base_row in zip(state, base)
    ], dtype=np.float32)
    causal = raw_dynamics[:, :causal_dim]
    adapter_input = np.concatenate((causal, base, prior), axis=1).astype(np.float32)

    validation = np.asarray([int(group) % 5 == 0 for group in groups])
    train = ~validation
    input_mean = adapter_input[train].mean(0)
    input_std = adapter_input[train].std(0).clip(1e-4)
    normalized = ((adapter_input - input_mean) / input_std).astype(np.float32)

    dataset = TensorDataset(
        torch.from_numpy(normalized),
        torch.from_numpy(raw_dynamics[:, :causal_dim].astype(np.float32)),
        torch.from_numpy(base),
        torch.from_numpy(prior),
        torch.from_numpy(groups.astype(np.int64)),
    )
    train_ids = torch.from_numpy(np.flatnonzero(train))
    validation_ids = torch.from_numpy(np.flatnonzero(validation))
    train_loader = DataLoader(
        torch.utils.data.Subset(dataset, train_ids.tolist()),
        batch_size=args.batch_size,
        shuffle=True,
    )

    model = CausalVehicleResidual(adapter_input.shape[1], args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    x_mean = torch.as_tensor(forward_payload["x_mean"], dtype=torch.float32, device=device)
    x_std = torch.as_tensor(forward_payload["x_std"], dtype=torch.float32, device=device)
    y_mean = torch.as_tensor(forward_payload["y_mean"], dtype=torch.float32, device=device)
    y_std = torch.as_tensor(forward_payload["y_std"], dtype=torch.float32, device=device)
    bounds = torch.tensor(
        [args.maximum_steer_residual, args.maximum_throttle_residual],
        dtype=torch.float32,
        device=device,
    )

    safe_bounds = bounds.clamp_min(1e-6)
    active_residuals = (bounds > 0.0).float()
    def predict_responses(prefix, base_action, prior_action, logits):
        adapted = compose_action(logits, prior_action, base_action[:, 2], bounds)
        def features(action):
            repeated = action[:, None, :].expand(-1, spec.horizon, -1).reshape(len(action), -1)
            return torch.cat((prefix, repeated), dim=1)
        with torch.no_grad():
            desired = _model_prediction(source_model, features(base_action), x_mean, x_std, y_mean, y_std)
            identity = _model_prediction(target_model, features(base_action), x_mean, x_std, y_mean, y_std)
            prior_response = _model_prediction(target_model, features(prior_action), x_mean, x_std, y_mean, y_std)
        adapted_response = _model_prediction(target_model, features(adapted), x_mean, x_std, y_mean, y_std)
        return adapted, desired, identity, prior_response, adapted_response

    best_loss = float("inf")
    best_state = None
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for normalized_input, prefix, base_action, prior_action, _ in train_loader:
            normalized_input = normalized_input.to(device)
            prefix = prefix.to(device)
            base_action = base_action.to(device)
            prior_action = prior_action.to(device)
            logits = model(normalized_input)
            adapted, desired, _, _, prediction = predict_responses(
                prefix, base_action, prior_action, logits,
            )
            tracking = _tracking(prediction, desired, y_std, tracking_output_ids)
            residual = (
                (adapted[:, :2] - prior_action[:, :2]) / safe_bounds
            ) * active_residuals
            loss = tracking.mean() + float(args.prior_regularization) * residual.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        model.eval()
        with torch.inference_mode():
            ids = validation_ids
            ninput = torch.from_numpy(normalized[ids]).to(device)
            prefix = torch.from_numpy(raw_dynamics[ids, :causal_dim].astype(np.float32)).to(device)
            base_action = torch.from_numpy(base[ids]).to(device)
            prior_action = torch.from_numpy(prior[ids]).to(device)
            adapted, desired, identity, prior_response, prediction = predict_responses(
                prefix, base_action, prior_action, model(ninput),
            )
            identity_loss = float(_tracking(identity, desired, y_std, tracking_output_ids).mean())
            prior_loss = float(_tracking(prior_response, desired, y_std, tracking_output_ids).mean())
            adapted_loss = float(_tracking(prediction, desired, y_std, tracking_output_ids).mean())
            mean_steer_change = float(torch.mean(torch.abs(adapted[:, 0] - prior_action[:, 0])))
            mean_throttle_change = float(torch.mean(torch.abs(adapted[:, 1] - prior_action[:, 1])))
        report = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_identity_tracking": identity_loss,
            "validation_static_prior_tracking": prior_loss,
            "validation_adapted_tracking": adapted_loss,
            "mean_abs_steer_change_from_prior": mean_steer_change,
            "mean_abs_throttle_change_from_prior": mean_throttle_change,
        }
        print(json.dumps(report), flush=True)
        if adapted_loss < best_loss - 1e-5:
            best_loss = adapted_loss
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_report = report
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    payload = {
        "adapter_state": best_state,
        "input_dim": int(adapter_input.shape[1]),
        "input_mean": input_mean,
        "input_std": input_std,
        "spec": {
            "state_dim": state_dim,
            "state_history": spec.state_history,
            "control_history": spec.history,
            "hidden_dim": args.hidden_dim,
            "maximum_steer_residual": args.maximum_steer_residual,
            "maximum_throttle_residual": args.maximum_throttle_residual,
            "prior_regularization": args.prior_regularization,
            "tracking_outputs": args.tracking_outputs,
            "selected_output_names": selected_output_names,
        },
        "metadata": {
            "forward_checkpoint": str(Path(args.forward_checkpoint).expanduser()),
            "target_data": str(Path(args.target_data).expanduser()),
            "static_prior": str(Path(args.static_prior).expanduser()),
            "constant_action_samples": int(len(adapter_input)),
            "best_validation": best_report,
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps({"saved": str(output), **best_report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
