from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .direct_vehicle_inverse_v124 import (
    ControlEMA,
    DirectVehicleInverseNet,
    compose_physical_features,
)


AXES = ("steer", "throttle")
AXIS_NAMES = {
    "steer": ("yaw_rate", "delta_yaw", "lateral"),
    "throttle": ("speed_delta", "forward"),
}


def _stable_fold(key: tuple[object, ...], folds: int = 5) -> int:
    raw = json.dumps(key, sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % folds


def _load(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path).expanduser(), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _episode_rows(data: dict[str, np.ndarray]) -> dict[int, np.ndarray]:
    episodes = np.asarray(data["episode"], dtype=np.int64)
    steps = np.asarray(data["step"], dtype=np.int64)
    order = np.lexsort((steps, episodes))
    boundaries = np.flatnonzero(np.diff(episodes[order])) + 1
    return {
        int(episodes[ids[0]]): ids
        for ids in np.split(order, boundaries)
        if len(ids)
    }


def _variant_episodes(data: dict[str, np.ndarray]) -> dict[tuple[int, int, str], int]:
    result = {}
    for episode, ids in _episode_rows(data).items():
        first = int(ids[0])
        result[
            int(data["trace_id"][first]),
            int(data["anchor_step"][first]),
            str(data["variant"][first]),
        ] = episode
    return result


def _wrap_angle(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def _response(
    data: dict[str, np.ndarray], ids: np.ndarray, horizons: tuple[int, ...],
) -> dict[str, float]:
    measurement = ids[np.asarray(data["measurement"][ids], dtype=bool)]
    if len(measurement) < max(horizons):
        raise ValueError("episode is shorter than the requested horizon")
    first = int(measurement[0])
    result = {}
    for horizon in horizons:
        last = int(measurement[horizon - 1])
        state0 = np.asarray(data["state"][first], dtype=np.float64)
        state1 = np.asarray(data["next_state"][last], dtype=np.float64)
        pose0 = np.asarray(data["pose"][first], dtype=np.float64)
        pose1 = np.asarray(data["next_pose"][last], dtype=np.float64)
        dx, dy = float(pose1[0] - pose0[0]), float(pose1[1] - pose0[1])
        yaw = float(pose0[2])
        suffix = f"_h{horizon}"
        result.update({
            "speed_delta" + suffix: float(state1[0] - state0[0]),
            "yaw_rate" + suffix: float(state1[1]),
            "forward" + suffix: math.cos(yaw) * dx + math.sin(yaw) * dy,
            "lateral" + suffix: -math.sin(yaw) * dx + math.cos(yaw) * dy,
            "delta_yaw" + suffix: _wrap_angle(float(pose1[2] - pose0[2])),
        })
    return result


def _response_vector(
    response: dict[str, float], axis: str, horizons: tuple[int, ...],
) -> np.ndarray:
    return np.asarray([
        response[f"{name}_h{horizon}"]
        for horizon in horizons
        for name in AXIS_NAMES[axis]
    ], dtype=np.float32)


def _feature(
    data: dict[str, np.ndarray], ids: np.ndarray, time_constants: tuple[float, ...],
    *, use_base_control: bool,
) -> tuple[np.ndarray, np.ndarray]:
    measurement = np.asarray(data["measurement"][ids], dtype=bool)
    start = int(np.flatnonzero(measurement)[0])
    first = int(ids[start])
    history = ControlEMA(time_constants)
    for index in ids[:start]:
        history.update(np.asarray(data["control"][index], dtype=np.float32), 0.05)
    state = np.asarray(data["state"][first], dtype=np.float32)
    control_name = "base_control" if use_base_control else "control"
    base = np.asarray(data[control_name][first], dtype=np.float32)
    return compose_physical_features(state, base, history.features()), base


def _collect_onpolicy(
    source: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    horizons: tuple[int, ...],
    time_constants: tuple[float, ...],
) -> list[dict]:
    source_rows, target_rows = _episode_rows(source), _episode_rows(target)
    source_map, target_map = _variant_episodes(source), _variant_episodes(target)
    records = []
    for trace_id, anchor_step, variant in sorted(source_map):
        if variant != "base":
            continue
        axes = {}
        base_ids = target_rows[target_map[(trace_id, anchor_step, "base")]]
        feature, base = _feature(target, base_ids, time_constants, use_base_control=True)
        for axis in AXES:
            variants = (
                ("steer_minus", "base", "steer_plus")
                if axis == "steer"
                else ("throttle_minus", "base", "throttle_plus")
            )
            candidate_actions, candidate_responses = [], []
            for candidate in variants:
                ids = target_rows[target_map[(trace_id, anchor_step, candidate)]]
                measurement = ids[np.asarray(target["measurement"][ids], dtype=bool)]
                action = np.asarray(target["control"][int(measurement[0])], dtype=np.float32)
                candidate_actions.append(float(action[0 if axis == "steer" else 1]))
                candidate_responses.append(_response_vector(
                    _response(target, ids, horizons), axis, horizons,
                ))
            source_ids = source_rows[source_map[(trace_id, anchor_step, "base")]]
            axes[axis] = {
                "desired": _response_vector(
                    _response(source, source_ids, horizons), axis, horizons,
                ),
                "candidate_actions": np.asarray(candidate_actions, dtype=np.float32),
                "candidate_responses": np.stack(candidate_responses),
            }
        # Trace ids 0/20/40 describe the same mission under three seeds.  Keep
        # the mission family in one fold so validation cannot memorize a route.
        records.append({
            "feature": feature,
            "base": base,
            "axes": axes,
            "fold": int(trace_id % 20) % 5,
            "domain": "onpolicy",
            "key": [int(trace_id), int(anchor_step)],
        })
    return records


def _condition_key(data: dict[str, np.ndarray], ids: np.ndarray) -> tuple:
    measurement = ids[np.asarray(data["measurement"][ids], dtype=bool)]
    action = np.asarray(data["control"][int(measurement[0])], dtype=np.float32)
    return (
        str(data["axis"][ids[0]]),
        round(float(data["initial_speed"][ids[0]]), 4),
        *(round(float(value), 4) for value in action),
    )


def _collect_step_response(
    source: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    horizons: tuple[int, ...],
    time_constants: tuple[float, ...],
) -> list[dict]:
    source_rows, target_rows = _episode_rows(source), _episode_rows(target)
    source_conditions: dict[tuple, list[np.ndarray]] = {}
    target_conditions: dict[tuple, list[np.ndarray]] = {}
    for rows, data, output in (
        (source_rows, source, source_conditions),
        (target_rows, target, target_conditions),
    ):
        for ids in rows.values():
            output.setdefault(_condition_key(data, ids), []).append(ids)
    if source_conditions.keys() != target_conditions.keys():
        raise ValueError("step-response source/target conditions are not paired")

    averages = {}
    representatives = {}
    for key in source_conditions:
        dataset_axis = key[0]
        if dataset_axis == "lateral":
            axis = "steer"
        elif dataset_axis == "throttle":
            axis = "throttle"
        else:
            continue
        averages[("source", key)] = np.mean([
            _response_vector(_response(source, ids, horizons), axis, horizons)
            for ids in source_conditions[key]
        ], axis=0)
        averages[("target", key)] = np.mean([
            _response_vector(_response(target, ids, horizons), axis, horizons)
            for ids in target_conditions[key]
        ], axis=0)
        representatives[key] = target_conditions[key][0]

    curve_groups: dict[tuple, list[tuple]] = {}
    for key in source_conditions:
        axis, speed, steer, throttle, brake = key
        if axis == "lateral":
            curve = ("steer", speed, throttle, brake)
        elif axis == "throttle":
            curve = ("throttle", speed, steer, brake)
        else:
            continue
        curve_groups.setdefault(curve, []).append(key)

    records = []
    for curve, keys in sorted(curve_groups.items()):
        model_axis = curve[0]
        action_index = 0 if model_axis == "steer" else 1
        keys = sorted(keys, key=lambda key: key[2 + action_index])
        candidate_actions = np.asarray([key[2 + action_index] for key in keys], dtype=np.float32)
        candidate_responses = np.stack([averages[("target", key)] for key in keys])
        for key in keys:
            ids = representatives[key]
            feature, base = _feature(target, ids, time_constants, use_base_control=False)
            records.append({
                "feature": feature,
                "base": base,
                "axes": {
                    model_axis: {
                        "desired": averages[("source", key)],
                        "candidate_actions": candidate_actions,
                        "candidate_responses": candidate_responses,
                    },
                },
                "fold": _stable_fold(("step_curve", *curve)),
                "domain": "step",
                "key": list(key),
            })
    return records


def _interpolated_response(
    actions: np.ndarray, responses: np.ndarray, query: np.ndarray,
) -> np.ndarray:
    order = np.argsort(actions)
    actions = actions[order]
    responses = responses[order]
    unique, unique_ids = np.unique(actions, return_index=True)
    responses = responses[unique_ids]
    return np.stack([
        np.interp(query, unique, responses[:, output])
        for output in range(responses.shape[1])
    ], axis=1)


def _inverse_labels(
    records: list[dict], bounds: tuple[float, float], regularization: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    scales = []
    for axis in AXES:
        values = []
        for record in records:
            if axis not in record["axes"]:
                continue
            entry = record["axes"][axis]
            values.append(entry["desired"])
            values.extend(entry["candidate_responses"])
        scales.append(np.stack(values).std(0).clip(1e-4))

    labels = np.zeros((len(records), 2), dtype=np.float32)
    confidence = np.zeros_like(labels)
    mask = np.zeros_like(labels, dtype=bool)
    reports = {}
    for axis_index, axis in enumerate(AXES):
        base_errors, selected_errors, raw_labels = [], [], []
        bound = float(bounds[axis_index])
        for record_index, record in enumerate(records):
            if axis not in record["axes"]:
                continue
            mask[record_index, axis_index] = True
            entry = record["axes"][axis]
            base_action = float(record["base"][axis_index])
            low = max(-1.0 if axis == "steer" else 0.0, base_action - bound)
            high = min(1.0, base_action + bound)
            action_grid = np.unique(np.append(np.linspace(low, high, 241), base_action))
            prediction = _interpolated_response(
                entry["candidate_actions"], entry["candidate_responses"], action_grid,
            )
            error = np.mean(
                ((prediction - entry["desired"][None]) / scales[axis_index][None]) ** 2,
                axis=1,
            )
            penalty = ((action_grid - base_action) / max(bound, 1e-6)) ** 2
            objective = error + float(regularization) * penalty
            selected = int(np.argmin(objective))
            base_id = int(np.argmin(np.abs(action_grid - base_action)))
            base_error = float(error[base_id])
            selected_error = float(error[selected])
            delta = float(action_grid[selected] - base_action)
            if axis == "throttle" and float(record["base"][2]) >= 0.5:
                delta, selected_error = 0.0, base_error
            labels[record_index, axis_index] = delta
            base_errors.append(base_error)
            selected_errors.append(selected_error)
            raw_labels.append(delta)
        base_errors = np.asarray(base_errors, dtype=np.float32)
        selected_errors = np.asarray(selected_errors, dtype=np.float32)
        positive = base_errors[base_errors > 1e-8]
        reference = max(float(np.median(positive)) if len(positive) else 1.0, 1e-4)
        improvement = np.maximum(base_errors - selected_errors, 0.0) / np.maximum(base_errors, 1e-6)
        gap_strength = base_errors / (base_errors + reference)
        axis_confidence = improvement * gap_strength
        confidence[mask[:, axis_index], axis_index] = axis_confidence
        reports[axis] = {
            "response_scale": scales[axis_index].tolist(),
            "samples": int(mask[:, axis_index].sum()),
            "base_response_mse": float(base_errors.mean()),
            "inverse_response_mse": float(selected_errors.mean()),
            "response_improvement_fraction": float(
                1.0 - selected_errors.mean() / max(base_errors.mean(), 1e-8)
            ),
            "mean_abs_label": float(np.mean(np.abs(raw_labels))),
            "confidence_mean": float(axis_confidence.mean()),
            "confidence_over_0p2": float(np.mean(axis_confidence >= 0.2)),
        }
    # The confidence is measured from real paired responses.  Folding it into
    # the target makes uncertain calibration decay continuously to identity.
    effective_labels = labels * confidence
    return effective_labels, confidence, mask, reports


def _feature_names(time_constants: tuple[float, ...]) -> list[str]:
    names = ["speed", "yaw_rate", "longitudinal_acceleration", "lateral_acceleration"]
    names += ["base_steer", "base_throttle", "base_brake"]
    for tau in time_constants:
        names += [
            f"control_ema_{tau:g}_steer",
            f"control_ema_{tau:g}_throttle",
            f"control_ema_{tau:g}_brake",
        ]
    return names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a physical-state-only direct Lincoln-to-Tesla action adapter",
    )
    parser.add_argument("--onpolicy-source", required=True)
    parser.add_argument("--onpolicy-target", required=True)
    parser.add_argument("--step-source", required=True)
    parser.add_argument("--step-target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--horizons", default="4,8")
    parser.add_argument("--time-constants", default="0.1,0.25,0.5")
    parser.add_argument("--maximum-steer-delta", type=float, default=0.12)
    parser.add_argument("--maximum-throttle-delta", type=float, default=0.30)
    parser.add_argument("--inverse-regularization", type=float, default=0.08)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--patience", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=12401)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    horizons = tuple(sorted(int(value) for value in args.horizons.split(",") if value))
    time_constants = tuple(float(value) for value in args.time_constants.split(",") if value)
    bounds = (args.maximum_steer_delta, args.maximum_throttle_delta)
    onpolicy_source, onpolicy_target = _load(args.onpolicy_source), _load(args.onpolicy_target)
    step_source, step_target = _load(args.step_source), _load(args.step_target)
    for source, target, label in (
        (onpolicy_source, onpolicy_target, "onpolicy"),
        (step_source, step_target, "step"),
    ):
        if not np.array_equal(source["episode"], target["episode"]):
            raise ValueError(f"{label} episodes are not paired")
        if not np.allclose(source["control"], target["control"]):
            raise ValueError(f"{label} controls are not paired")

    records = _collect_onpolicy(
        onpolicy_source, onpolicy_target, horizons, time_constants,
    ) + _collect_step_response(
        step_source, step_target, horizons, time_constants,
    )
    x = np.stack([record["feature"] for record in records]).astype(np.float32)
    y, confidence, mask, inverse_report = _inverse_labels(
        records, bounds, args.inverse_regularization,
    )
    folds = np.asarray([record["fold"] for record in records])
    validation = folds == 0
    training = ~validation
    if not training.any() or not validation.any():
        raise ValueError("empty train or validation split")
    mean = x[training].mean(0)
    std = x[training].std(0).clip(1e-4)
    xn_raw = ((x - mean) / std).astype(np.float32)
    xn = np.clip(xn_raw, -8.0, 8.0)
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu",
    )
    bounds_tensor = torch.as_tensor(bounds, dtype=torch.float32, device=device)
    ensemble_states, reports, validation_predictions = [], [], []
    train_ids = np.flatnonzero(training)
    val_ids = np.flatnonzero(validation)

    for member in range(args.ensemble_size):
        seed = args.seed + member
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        bootstrap = rng.choice(train_ids, size=len(train_ids), replace=True)
        dataset = TensorDataset(
            torch.from_numpy(xn[bootstrap]),
            torch.from_numpy(y[bootstrap]),
            torch.from_numpy(confidence[bootstrap]),
            torch.from_numpy(mask[bootstrap].astype(np.float32)),
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
        model = DirectVehicleInverseNet(x.shape[1], args.hidden_dim, bounds).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        best, stale, best_state, best_report = float("inf"), 0, None, None
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            for bx, by, bc, bm in loader:
                bx, by, bc, bm = (
                    value.to(device) for value in (bx, by, bc, bm)
                )
                prediction = model(bx)
                scale = bounds_tensor.clamp_min(1e-5)
                element = nn.functional.smooth_l1_loss(
                    prediction / scale, by / scale, reduction="none", beta=0.05,
                )
                weights = bm * (0.35 + 0.65 * bc)
                supervised = torch.sum(element * weights) / weights.sum().clamp_min(1.0)
                identity = torch.mean((prediction / scale).square() * bm)
                loss = supervised + 0.01 * identity
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            model.eval()
            with torch.inference_mode():
                vx = torch.from_numpy(xn[val_ids]).to(device)
                vy = torch.from_numpy(y[val_ids]).to(device)
                vm = torch.from_numpy(mask[val_ids].astype(np.float32)).to(device)
                prediction = model(vx)
                absolute = torch.abs(prediction - vy) * vm
                axis_mae = absolute.sum(0) / vm.sum(0).clamp_min(1.0)
                identity_change = torch.abs(prediction) * vm * (
                    torch.from_numpy((confidence[val_ids] < 0.05).astype(np.float32)).to(device)
                )
                identity_count = (
                    vm * torch.from_numpy((confidence[val_ids] < 0.05).astype(np.float32)).to(device)
                ).sum().clamp_min(1.0)
                selection = float((axis_mae / bounds_tensor).mean() + 0.2 * identity_change.sum() / identity_count)
            report = {
                "member": member,
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "selection": selection,
                "validation_steer_mae": float(axis_mae[0]),
                "validation_throttle_mae": float(axis_mae[1]),
            }
            print(json.dumps(report), flush=True)
            if selection < best - 1e-5:
                best, stale, best_report = selection, 0, report
                best_state = copy.deepcopy({
                    name: value.detach().cpu() for name, value in model.state_dict().items()
                })
            else:
                stale += 1
                if stale >= args.patience:
                    break
        if best_state is None:
            raise RuntimeError("training produced no checkpoint")
        model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            validation_predictions.append(
                model(torch.from_numpy(xn[val_ids]).to(device)).cpu().numpy(),
            )
        ensemble_states.append(best_state)
        reports.append(best_report)

    prediction_stack = np.stack(validation_predictions)
    prediction = prediction_stack.mean(0)
    prediction_std = prediction_stack.std(0)
    val_mask = mask[val_ids]
    neural_model_mae, identity_mae = [], []
    for axis in range(2):
        selected = val_mask[:, axis]
        neural_model_mae.append(float(np.mean(np.abs(prediction[selected, axis] - y[val_ids][selected, axis]))))
        identity_mae.append(float(np.mean(np.abs(y[val_ids][selected, axis]))))

    reference_features, reference_labels = [], []
    distance_thresholds, neighbor_count, model_mae = [], [], []
    train_tensor = torch.from_numpy(xn[train_ids])
    val_tensor = torch.from_numpy(xn[val_ids])
    for axis in range(2):
        relevant = mask[train_ids, axis]
        reference = train_tensor[relevant]
        reference_features.append(reference)
        labels = torch.from_numpy(y[train_ids][relevant, axis])
        reference_labels.append(labels)
        val_relevant = mask[val_ids, axis]
        if np.any(val_relevant):
            all_distance = torch.cdist(
                val_tensor[val_relevant], reference,
            ) / np.sqrt(x.shape[1])
            distance = all_distance.min(dim=1).values.numpy()
            distance_thresholds.append(float(max(np.quantile(distance, 0.98), 0.5)))
            truth = y[val_ids][val_relevant, axis]
            choices = []
            for count in (1, 3, 5, 9, 15, 25, 40):
                count = min(count, len(reference))
                nearest_distance, nearest = torch.topk(
                    all_distance, count, dim=1, largest=False,
                )
                squared = nearest_distance.square()
                bandwidth = torch.median(squared, dim=1, keepdim=True).values.clamp_min(1e-4)
                weight = torch.exp(-squared / bandwidth)
                estimate = (
                    (labels[nearest] * weight).sum(1) / weight.sum(1).clamp_min(1e-8)
                ).numpy()
                choices.append((float(np.mean(np.abs(estimate - truth))), count))
            best_mae, best_count = min(choices)
            model_mae.append(best_mae)
            neighbor_count.append(best_count)
        else:
            distance_thresholds.append(2.0)
            neighbor_count.append(1)
            model_mae.append(identity_mae[axis])
    train_rms = np.sqrt(np.mean(xn_raw[train_ids] ** 2, axis=1))
    uncertainty_thresholds = [
        float(max(np.quantile(prediction_std[:, axis], 0.98), bounds[axis] * 0.02))
        for axis in range(2)
    ]
    thresholds = {
        "max_abs_z": 4.0,
        "rms_z": float(max(np.quantile(train_rms, 0.98), 2.0)),
        "distance": distance_thresholds,
        "uncertainty": uncertainty_thresholds,
    }
    feature_names = _feature_names(time_constants)
    if len(feature_names) != x.shape[1]:
        raise RuntimeError("feature-name audit failed")
    metadata = {
        "contract": "direct measured Lincoln-response to Tesla-action; no runtime search",
        "allowed_inputs": feature_names,
        "forbidden_inputs": [
            "position", "gps", "map", "route", "mission", "waypoint",
            "target_speed", "camera", "lidar", "traffic_light",
        ],
        "onpolicy_records": int(sum(record["domain"] == "onpolicy" for record in records)),
        "step_records": int(sum(record["domain"] == "step" for record in records)),
        "train_records": int(training.sum()),
        "validation_records": int(validation.sum()),
        "split_contract": "mission-family holdout for on-policy; physical-curve holdout for step response",
        "inverse": inverse_report,
        "validation": {
            "identity_mae": identity_mae,
            "model_mae": model_mae,
            "neural_model_mae": neural_model_mae,
            "neighbor_count": neighbor_count,
            "improvement_fraction": [
                1.0 - model_mae[axis] / max(identity_mae[axis], 1e-8)
                for axis in range(2)
            ],
        },
        "members": reports,
    }
    payload = {
        "mode": "direct_vehicle_inverse_v124",
        "input_dim": int(x.shape[1]),
        "hidden_dim": int(args.hidden_dim),
        "bounds": list(bounds),
        "time_constants": list(time_constants),
        "feature_names": feature_names,
        "input_mean": mean,
        "input_std": std,
        "ensemble_states": ensemble_states,
        "reference_features": reference_features,
        "reference_labels": reference_labels,
        "neighbor_count": neighbor_count,
        "thresholds": thresholds,
        "metadata": metadata,
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps({"saved": str(output), "thresholds": thresholds, **metadata}, indent=2), flush=True)


if __name__ == "__main__":
    main()
