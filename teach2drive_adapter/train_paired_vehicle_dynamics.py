from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class PairedDynamicsSpec:
    history: int = 12
    horizon: int = 10
    hidden_dim: int = 192
    state_history: int = 0


class VehicleHorizonDynamics(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 192, output_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def build_horizon_examples(
    path: str | Path,
    spec: PairedDynamicsSpec,
    output_horizons: tuple[int, ...] | None = None,
    feature_path: str | Path | None = None,
    return_keys: bool = False,
):
    horizons = tuple(sorted(set(output_horizons or (spec.horizon,))))
    if not horizons or horizons[0] <= 0 or horizons[-1] != spec.horizon:
        raise ValueError("output horizons must be positive and end at spec.horizon")
    data = np.load(Path(path).expanduser(), allow_pickle=True)
    state = data["state"].astype(np.float32)
    next_state = data["next_state"].astype(np.float32)
    control = data["control"].astype(np.float32)
    episode = data["episode"].astype(np.int64)
    step = data["step"].astype(np.int64)
    pose = data["pose"].astype(np.float32) if "pose" in data.files else None
    feature_data = (
        np.load(Path(feature_path).expanduser(), allow_pickle=True)
        if feature_path is not None else data
    )
    feature_state = feature_data["state"].astype(np.float32)
    feature_control = feature_data["control"].astype(np.float32)
    if (
        feature_state.shape != state.shape
        or feature_control.shape != control.shape
        or not np.array_equal(feature_data["episode"], episode)
        or not np.array_equal(feature_data["step"], step)
        or not np.allclose(feature_control, control, atol=1e-6)
    ):
        raise ValueError("feature and response trajectories are not exactly paired")
    features, targets, groups, keys = [], [], [], []
    for episode_id in np.unique(episode):
        ids = np.flatnonzero(episode == episode_id)
        ids = ids[np.argsort(step[ids])]
        if len(ids) <= max(spec.history, spec.state_history) + spec.horizon:
            continue
        episode_state, episode_control = state[ids], control[ids]
        episode_feature_state = feature_state[ids]
        episode_feature_control = feature_control[ids]
        episode_next_state = next_state[ids]
        episode_pose = pose[ids] if pose is not None else None
        one_step_speed_delta = episode_next_state[:, 0] - episode_state[:, 0]
        valid_step = (
            np.isfinite(episode_state).all(axis=1)
            & np.isfinite(episode_next_state).all(axis=1)
            & (episode_state[:, 0] >= -0.25)
            & (episode_next_state[:, 0] >= -0.25)
            & (np.abs(episode_state[:, 0]) <= 25.0)
            & (np.abs(episode_next_state[:, 0]) <= 25.0)
            & (np.abs(episode_state[:, 1]) <= 3.0)
            & (np.abs(episode_next_state[:, 1]) <= 3.0)
            & (np.abs(one_step_speed_delta) <= 1.5)
        )
        valid_step &= (
            np.isfinite(episode_feature_state).all(axis=1)
            & (episode_feature_state[:, 0] >= -0.25)
            & (np.abs(episode_feature_state[:, 0]) <= 25.0)
            & (np.abs(episode_feature_state[:, 1]) <= 3.0)
        )
        if episode_state.shape[1] >= 4:
            valid_step &= (
                (np.abs(episode_state[:, 2]) <= 30.0)
                & (np.abs(episode_next_state[:, 2]) <= 30.0)
                & (np.abs(episode_state[:, 3]) <= 30.0)
                & (np.abs(episode_next_state[:, 3]) <= 30.0)
            )
        for t in range(0, len(ids) - spec.horizon):
            response_current = episode_state[t]
            current = episode_feature_state[t]
            future = episode_state[t + spec.horizon]
            if (
                not valid_step[max(0, t - max(spec.history, spec.state_history)):t + spec.horizon].all()
                or not np.isfinite(current).all() or not np.isfinite(response_current).all()
                or not np.isfinite(future).all()
                or abs(float(response_current[0])) > 35.0 or abs(float(future[0])) > 35.0
                or abs(float(response_current[1])) > 4.0 or abs(float(future[1])) > 4.0
                or abs(float(future[0] - response_current[0])) > 10.0
            ):
                continue
            past_window = np.zeros((spec.history, 3), dtype=np.float32)
            available = episode_feature_control[max(0, t - spec.history):t]
            if len(available):
                past_window[-len(available):] = available
            past = past_window.reshape(-1)
            state_history_window = np.zeros(
                (spec.state_history, episode_state.shape[1]), dtype=np.float32,
            )
            available_states = episode_feature_state[max(0, t - spec.state_history):t]
            if len(available_states):
                state_history_window[-len(available_states):] = available_states
            planned = episode_feature_control[t:t + spec.horizon].reshape(-1)
            features.append(np.concatenate((current, state_history_window.reshape(-1), past, planned)))
            horizon_targets = []
            for output_horizon in horizons:
                horizon_future = episode_state[t + output_horizon]
                if episode_pose is None:
                    horizon_target = np.asarray(
                        (horizon_future[0] - current[0], horizon_future[1]), dtype=np.float32,
                    )
                else:
                    current_pose = episode_pose[t]
                    future_pose = episode_pose[t + output_horizon]
                    dx, dy = (future_pose[:2] - current_pose[:2]).astype(np.float64)
                    heading = float(current_pose[2])
                    forward = math.cos(heading) * dx + math.sin(heading) * dy
                    lateral = -math.sin(heading) * dx + math.cos(heading) * dy
                    delta_yaw = math.atan2(
                        math.sin(float(future_pose[2] - current_pose[2])),
                        math.cos(float(future_pose[2] - current_pose[2])),
                    )
                    horizon_target = np.asarray(
                        (
                            forward, lateral, delta_yaw,
                            horizon_future[0] - response_current[0], horizon_future[1],
                        ),
                        dtype=np.float32,
                    )
                horizon_targets.append(horizon_target)
            target = np.concatenate(horizon_targets)
            targets.append(target)
            groups.append(int(episode_id))
            keys.append((int(episode_id), int(step[ids[t]])))
    base_output_names = (
        ("forward_displacement", "lateral_displacement", "delta_yaw", "speed_delta", "yaw_rate")
        if pose is not None else ("speed_delta", "yaw_rate")
    )
    output_names = tuple(
        name if len(horizons) == 1 else f"{name}_h{horizon}"
        for horizon in horizons for name in base_output_names
    )
    result = (
        np.asarray(features, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(groups, dtype=np.int64),
        output_names,
    )
    if return_keys:
        return (*result, np.asarray(keys, dtype=np.int64))
    return result


def _metrics(
    prediction: np.ndarray, target: np.ndarray, output_names: tuple[str, ...],
) -> dict[str, float]:
    error = prediction - target
    denominator = np.sum((target - target.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r2 = 1.0 - np.sum(error**2, axis=0) / np.maximum(denominator, 1e-9)
    result = {}
    for index, name in enumerate(output_names):
        result[f"{name}_mae"] = float(np.mean(np.abs(error[:, index])))
        result[f"{name}_r2"] = float(r2[index])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train matched source/target horizon dynamics")
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument(
        "--source-features-from-target", action="store_true",
        help="Train the source counterfactual on paired target states, matching runtime queries.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument(
        "--state-history", type=int, default=0,
        help="Number of past physical-state frames used to infer latent actuator/gear state.",
    )
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument(
        "--horizons", default="",
        help="Optional comma-separated multi-horizon outputs; the largest must equal --horizon.",
    )
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    spec = PairedDynamicsSpec(args.history, args.horizon, args.hidden_dim, args.state_history)
    output_horizons = tuple(int(value) for value in args.horizons.split(",") if value.strip()) or None
    sx, sy, sg, source_output_names = build_horizon_examples(
        args.source, spec, output_horizons,
        feature_path=args.target if args.source_features_from_target else None,
    )
    tx, ty, tg, target_output_names = build_horizon_examples(args.target, spec, output_horizons)
    if source_output_names != target_output_names:
        raise ValueError("Source and target output representations differ")
    output_names = source_output_names
    if sx.shape[1] != tx.shape[1]:
        raise ValueError("Source and target feature dimensions differ")
    val_episodes = set(int(x) for x in np.unique(np.concatenate((sg, tg))) if int(x) % 5 == 0)
    sm = np.asarray([int(x) not in val_episodes for x in sg])
    tm = np.asarray([int(x) not in val_episodes for x in tg])
    combined_x = np.concatenate((sx[sm], tx[tm]), axis=0)
    combined_y = np.concatenate((sy[sm], ty[tm]), axis=0)
    x_mean, x_std = combined_x.mean(0), combined_x.std(0).clip(1e-4)
    y_mean, y_std = combined_y.mean(0), combined_y.std(0).clip(1e-4)

    def tensors(x, y, mask):
        return TensorDataset(
            torch.from_numpy(((x[mask] - x_mean) / x_std).astype(np.float32)),
            torch.from_numpy(((y[mask] - y_mean) / y_std).astype(np.float32)),
        )

    loaders = {
        "source_train": DataLoader(tensors(sx, sy, sm), batch_size=args.batch_size, shuffle=True),
        "target_train": DataLoader(tensors(tx, ty, tm), batch_size=args.batch_size, shuffle=True),
    }
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    source_model = VehicleHorizonDynamics(sx.shape[1], spec.hidden_dim, sy.shape[1]).to(device)
    target_model = VehicleHorizonDynamics(sx.shape[1], spec.hidden_dim, sy.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        list(source_model.parameters()) + list(target_model.parameters()), lr=args.lr, weight_decay=1e-5,
    )
    best, best_state, stale = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        source_model.train(); target_model.train()
        losses = []
        for model, key in ((source_model, "source_train"), (target_model, "target_train")):
            for x, y in loaders[key]:
                x, y = x.to(device), y.to(device)
                prediction = model(x)
                loss = nn.functional.smooth_l1_loss(prediction, y, beta=0.1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                losses.append(float(loss.detach()))
        source_model.eval(); target_model.eval()
        val_loss = 0.0
        with torch.inference_mode():
            for model, x, y, mask in ((source_model, sx, sy, ~sm), (target_model, tx, ty, ~tm)):
                xn = torch.from_numpy(((x[mask] - x_mean) / x_std).astype(np.float32)).to(device)
                yn = torch.from_numpy(((y[mask] - y_mean) / y_std).astype(np.float32)).to(device)
                val_loss += float(nn.functional.mse_loss(model(xn), yn))
        print(json.dumps({"epoch": epoch, "train_loss": np.mean(losses), "val_loss": val_loss}), flush=True)
        if val_loss < best - 1e-5:
            best, stale = val_loss, 0
            best_state = {
                "source": {k: v.detach().cpu().clone() for k, v in source_model.state_dict().items()},
                "target": {k: v.detach().cpu().clone() for k, v in target_model.state_dict().items()},
            }
        else:
            stale += 1
            if stale >= args.patience:
                break
    assert best_state is not None
    source_model.load_state_dict(best_state["source"]); target_model.load_state_dict(best_state["target"])

    reports = {}
    with torch.inference_mode():
        for name, model, x, y, mask in (
            ("source", source_model, sx, sy, ~sm), ("target", target_model, tx, ty, ~tm),
        ):
            xn = torch.from_numpy(((x[mask] - x_mean) / x_std).astype(np.float32)).to(device)
            pred = model(xn).cpu().numpy() * y_std + y_mean
            reports[name] = _metrics(pred, y[mask], output_names)
    payload = {
        "source_state": best_state["source"], "target_state": best_state["target"],
        "spec": {**asdict(spec), "output_horizons": list(output_horizons or (spec.horizon,))},
        "input_dim": int(sx.shape[1]), "output_dim": int(sy.shape[1]),
        "state_dim": int(np.load(Path(args.source).expanduser(), allow_pickle=True)["state"].shape[1]),
        "output_names": list(output_names),
        "x_mean": torch.from_numpy(x_mean), "x_std": torch.from_numpy(x_std),
        "y_mean": torch.from_numpy(y_mean), "y_std": torch.from_numpy(y_std),
        "metadata": {
            "source": str(Path(args.source).expanduser()), "target": str(Path(args.target).expanduser()),
            "source_features_from_target": bool(args.source_features_from_target),
            "source_examples": len(sx), "target_examples": len(tx), "best_val_loss": best,
            "validation": reports,
        },
    }
    output = Path(args.output).expanduser(); output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps(payload["metadata"], indent=2), flush=True)
    print(f"saved={output}", flush=True)


if __name__ == "__main__":
    main()
