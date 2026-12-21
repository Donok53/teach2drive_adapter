from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .canonical_forward_adapter_v118 import ResponseModel


def _episode_index(data) -> tuple[dict[int, np.ndarray], dict[int, list[int]]]:
    order = np.lexsort((data["step"], data["episode"]))
    ordered_episodes = data["episode"][order]
    boundaries = np.flatnonzero(np.diff(ordered_episodes)) + 1
    episode_rows: dict[int, np.ndarray] = {}
    anchor_episodes: defaultdict[int, list[int]] = defaultdict(list)
    for rows in np.split(order, boundaries):
        episode_id = int(data["episode"][rows[0]])
        anchor_id = int(data["anchor_id"][rows[0]])
        episode_rows[episode_id] = rows
        anchor_episodes[anchor_id].append(episode_id)
    return episode_rows, dict(anchor_episodes)


def _response(data, rows: np.ndarray, history: int, horizon: int) -> float:
    end = history + horizon
    if end < len(rows):
        end_speed = data["state"][rows[end], 0]
    elif end == len(rows):
        end_speed = data["next_state"][rows[-1], 0]
    else:
        raise IndexError("episode is shorter than response horizon")
    return float(end_speed - data["state"][rows[history], 0])


def _read_canonical_traces(paths: list[str]) -> list[dict[int, dict]]:
    trajectories: list[dict[int, dict]] = []
    for value in paths:
        current: dict[int, dict] = {}
        previous_step: int | None = None
        with Path(value).expanduser().open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                step = int(row.get("step", len(current)))
                if previous_step is not None and step <= previous_step:
                    if current:
                        trajectories.append(current)
                    current = {}
                current[step] = row
                previous_step = step
        if current:
            trajectories.append(current)
    return trajectories


def _load(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def build_examples(
    source_path: str,
    target_path: str,
    canonical_trace_paths: list[str],
    history: int,
    horizon: int,
    state_dim: int,
) -> dict[str, object]:
    source = _load(source_path)
    target = _load(target_path)
    canonical = _read_canonical_traces(canonical_trace_paths)
    source_anchors = np.unique(source["anchor_id"])
    if not np.array_equal(source_anchors, np.unique(target["anchor_id"])):
        raise ValueError("source and target anchor ids differ")
    source_rows, source_by_anchor = _episode_index(source)
    target_rows, target_by_anchor = _episode_index(target)

    desired_x: list[np.ndarray] = []
    desired_y: list[float] = []
    forward_x: list[np.ndarray] = []
    forward_y: list[float] = []
    desired_group: list[int] = []
    forward_group: list[int] = []
    records: list[dict[str, object]] = []
    rejected = defaultdict(int)
    for anchor_id_value in source_anchors:
        anchor_id = int(anchor_id_value)
        source_base = None
        for episode_id in source_by_anchor[anchor_id]:
            rows = source_rows[episode_id]
            if str(source["variant"][rows[0]]) == "base":
                source_base = rows
                break
        target_base = None
        target_candidates: list[np.ndarray] = []
        for episode_id in target_by_anchor[anchor_id]:
            rows = target_rows[episode_id]
            target_candidates.append(rows)
            if str(target["variant"][rows[0]]) == "base":
                target_base = rows
        if source_base is None or target_base is None:
            rejected["missing_base"] += 1
            continue
        if min(len(source_base), len(target_base)) < history + horizon:
            rejected["short"] += 1
            continue
        trace_id = int(target["trace_id"][target_base[0]])
        anchor_step = int(target["anchor_step"][target_base[0]])
        if trace_id >= len(canonical) or anchor_step not in canonical[trace_id]:
            rejected["missing_canonical_target"] += 1
            continue
        row = canonical[trace_id][anchor_step]
        if "target_speed" not in row:
            rejected["missing_canonical_target"] += 1
            continue
        target_speed = float(row["target_speed"])
        if not np.isfinite(target_speed):
            rejected["nonfinite_canonical_target"] += 1
            continue

        measurement_state = target["state"][target_base[history], :state_dim]
        aligned = True
        for rows in target_candidates:
            if len(rows) < history + horizon:
                aligned = False
                break
            gap = np.abs(target["state"][rows[history], :2] - measurement_state[:2])
            if gap[0] > 0.05 or gap[1] > 0.05:
                aligned = False
                break
        source_gap = np.abs(source["state"][source_base[history], :2] - measurement_state[:2])
        if source_gap[0] > 0.05 or source_gap[1] > 0.05:
            aligned = False
        if not aligned:
            rejected["misaligned"] += 1
            continue

        history_control = target["control"][target_base[:history]].reshape(-1).astype(np.float32)
        base_control = target["base_control"][target_base[history]].astype(np.float32)
        desired_response = _response(source, source_base, history, horizon)
        speed_error = target_speed - float(measurement_state[0])
        desired_feature = np.concatenate(
            (
                measurement_state.astype(np.float32),
                history_control,
                base_control,
                np.asarray([target_speed, speed_error], dtype=np.float32),
            )
        ).astype(np.float32)
        desired_index = len(desired_x)
        desired_x.append(desired_feature)
        desired_y.append(desired_response)
        desired_group.append(trace_id)

        candidate_indices: list[int] = []
        candidate_actuations: list[float] = []
        candidate_responses: list[float] = []
        base_candidate = -1
        for rows in target_candidates:
            candidate_control = target["control"][rows[history]].astype(np.float32)
            feature = np.concatenate(
                (measurement_state.astype(np.float32), history_control, candidate_control)
            ).astype(np.float32)
            candidate_index = len(forward_x)
            candidate_indices.append(candidate_index)
            forward_x.append(feature)
            response = _response(target, rows, history, horizon)
            forward_y.append(response)
            forward_group.append(trace_id)
            candidate_actuations.append(float(candidate_control[1] - candidate_control[2]))
            candidate_responses.append(response)
            if str(target["variant"][rows[0]]) == "base":
                base_candidate = len(candidate_indices) - 1
        if base_candidate < 0:
            raise RuntimeError("target base candidate disappeared")
        records.append(
            {
                "anchor_id": anchor_id,
                "trace_id": trace_id,
                "desired_index": desired_index,
                "candidate_indices": np.asarray(candidate_indices, dtype=np.int64),
                "candidate_actuations": np.asarray(candidate_actuations, dtype=np.float32),
                "candidate_responses": np.asarray(candidate_responses, dtype=np.float32),
                "base_candidate": base_candidate,
                "desired_response": desired_response,
                "target_speed": target_speed,
                "speed_error": speed_error,
            }
        )

    if len(desired_x) < 128 or len(forward_x) < 1024:
        raise ValueError(
            f"too few aligned examples: desired={len(desired_x)} "
            f"forward={len(forward_x)} rejected={dict(rejected)}"
        )
    return {
        "desired_x": np.asarray(desired_x, dtype=np.float32),
        "desired_y": np.asarray(desired_y, dtype=np.float32),
        "desired_group": np.asarray(desired_group, dtype=np.int64),
        "forward_x": np.asarray(forward_x, dtype=np.float32),
        "forward_y": np.asarray(forward_y, dtype=np.float32),
        "forward_group": np.asarray(forward_group, dtype=np.int64),
        "records": records,
        "rejected": dict(rejected),
        "anchors_total": int(len(source_anchors)),
        "canonical_trajectories": int(len(canonical)),
    }


def _split(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    unique = np.unique(groups)
    if len(unique) >= 3:
        # Keep complete route rollouts together while sampling the full range
        # of towns/missions instead of validating on a single final route.
        validation_groups = [int(value) for value in unique if int(value) % 5 == 0]
        validation = np.isin(groups, validation_groups)
    else:
        validation_groups = []
        validation = np.zeros(len(groups), dtype=bool)
        validation[np.arange(len(groups)) % 5 == 0] = True
    training = ~validation
    return training, validation, validation_groups


def _minimum_distance(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    query_tensor = torch.from_numpy(query)
    reference_tensor = torch.from_numpy(reference)
    result: list[np.ndarray] = []
    for start in range(0, len(query), 512):
        distances = torch.cdist(query_tensor[start : start + 512], reference_tensor)
        result.append(
            (distances.min(dim=1).values / np.sqrt(query.shape[1])).numpy()
        )
    return np.concatenate(result)


def _train_ensemble(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    hidden_dim: int,
    ensemble: int,
    epochs: int,
    device: torch.device,
    seed_offset: int,
) -> dict[str, object]:
    training, validation, validation_groups = _split(groups)
    x_mean = x[training].mean(0)
    x_std = x[training].std(0).clip(1e-4)
    y_mean = float(y[training].mean())
    y_std = max(float(y[training].std()), 1e-3)
    xn = ((x - x_mean) / x_std).astype(np.float32)
    yn = ((y - y_mean) / y_std).astype(np.float32)
    xt = torch.from_numpy(xn).to(device)
    yt = torch.from_numpy(yn).to(device)
    train_ids = np.flatnonzero(training)

    model_states: list[dict[str, torch.Tensor]] = []
    validation_predictions: list[np.ndarray] = []
    member_mae: list[float] = []
    for member in range(ensemble):
        seed = 11800 + seed_offset + member
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        bootstrap = rng.choice(train_ids, len(train_ids), replace=True)
        model = ResponseModel(x.shape[1], hidden_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-4)
        best_mae = float("inf")
        best_state = None
        stale = 0
        for _ in range(epochs):
            model.train()
            order = rng.permutation(bootstrap)
            for start in range(0, len(order), 1024):
                batch = order[start : start + 1024]
                prediction = model(xt[batch])
                loss = nn.functional.smooth_l1_loss(
                    prediction, yt[batch], beta=max(0.05 / y_std, 0.05)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                prediction = y_mean + y_std * model(xt[validation])
                mae = float(
                    nn.functional.l1_loss(
                        prediction, torch.from_numpy(y[validation]).to(device)
                    )
                )
            if mae < best_mae - 1e-5:
                best_mae = mae
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= 50:
                    break
        if best_state is None:
            raise RuntimeError("no ensemble checkpoint selected")
        model.load_state_dict(best_state)
        model.eval()
        model_states.append({key: value.detach().cpu() for key, value in best_state.items()})
        member_mae.append(best_mae)
        with torch.inference_mode():
            prediction = y_mean + y_std * model(xt[validation])
            validation_predictions.append(prediction.detach().cpu().numpy())

    predictions = np.stack(validation_predictions)
    prediction_mean = predictions.mean(0)
    prediction_std = predictions.std(0)
    reference = xn[training]
    if len(reference) > 2048:
        reference = reference[
            np.linspace(0, len(reference) - 1, 2048, dtype=np.int64)
        ]
    validation_distance = _minimum_distance(xn[validation], reference)
    validation_error = np.abs(prediction_mean - y[validation])
    return {
        "states": model_states,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "reference": reference,
        "training": training,
        "validation": validation,
        "validation_groups": validation_groups,
        "validation_prediction": prediction_mean,
        "validation_std": prediction_std,
        "validation_distance": validation_distance,
        "validation_error": validation_error,
        "member_mae": member_mae,
        "maximum_std": max(float(np.quantile(prediction_std, 0.95)), 0.01),
        "maximum_distance": max(float(np.quantile(validation_distance, 0.95)), 0.25),
        "error_q95": max(float(np.quantile(validation_error, 0.95)), 0.01),
    }


def _predict_all(
    x: np.ndarray, trained: dict[str, object], hidden_dim: int, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    normalized = (
        (x - np.asarray(trained["x_mean"])) / np.asarray(trained["x_std"])
    ).astype(np.float32)
    values = torch.from_numpy(normalized).to(device)
    members: list[np.ndarray] = []
    for state in trained["states"]:
        model = ResponseModel(x.shape[1], hidden_dim).to(device)
        model.load_state_dict(state)
        model.eval()
        with torch.inference_mode():
            prediction = float(trained["y_mean"]) + float(trained["y_std"]) * model(values)
        members.append(prediction.detach().cpu().numpy())
    predictions = np.stack(members)
    return predictions.mean(0), predictions.std(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v118 canonical-motion Tesla MPC")
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--canonical-trace", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--state-dim", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--ensemble", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--regularization", type=float, default=0.02)
    parser.add_argument("--maximum-correction", type=float, default=0.35)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = build_examples(
        args.source,
        args.target,
        args.canonical_trace,
        args.history,
        args.horizon,
        args.state_dim,
    )
    desired = _train_ensemble(
        data["desired_x"],
        data["desired_y"],
        data["desired_group"],
        hidden_dim=args.hidden_dim,
        ensemble=args.ensemble,
        epochs=args.epochs,
        device=device,
        seed_offset=args.seed_offset,
    )
    forward = _train_ensemble(
        data["forward_x"],
        data["forward_y"],
        data["forward_group"],
        hidden_dim=args.hidden_dim,
        ensemble=args.ensemble,
        epochs=args.epochs,
        device=device,
        seed_offset=args.seed_offset + 100,
    )

    desired_all, desired_std_all = _predict_all(
        data["desired_x"], desired, args.hidden_dim, device
    )
    forward_all, forward_std_all = _predict_all(
        data["forward_x"], forward, args.hidden_dim, device
    )
    validation_groups = set(desired["validation_groups"])
    validation_records = [
        record for record in data["records"] if int(record["trace_id"]) in validation_groups
    ]
    baseline_errors: list[float] = []
    solved_errors: list[float] = []
    oracle_errors: list[float] = []
    corrections: list[float] = []
    brackets: list[float] = []
    monotonic_violations: list[float] = []
    for record in validation_records:
        desired_index = int(record["desired_index"])
        desired_prediction = float(desired_all[desired_index])
        desired_truth = float(record["desired_response"])
        indices = np.asarray(record["candidate_indices"])
        actuation = np.asarray(record["candidate_actuations"])
        actual = np.asarray(record["candidate_responses"])
        predicted = forward_all[indices]
        order = np.argsort(actuation)
        actuation = actuation[order]
        actual = actual[order]
        predicted = predicted[order]
        predicted_monotone = np.maximum.accumulate(predicted)
        monotonic_violations.append(float(max(0.0, -float(np.min(np.diff(predicted))))))
        base_candidate = int(record["base_candidate"])
        base_actuation = float(np.asarray(record["candidate_actuations"])[base_candidate])
        base_actual = float(np.asarray(record["candidate_responses"])[base_candidate])
        costs = np.square(predicted_monotone - desired_prediction) + args.regularization * np.square(
            actuation - base_actuation
        )
        chosen = int(np.argmin(costs))
        oracle = int(np.argmin(np.abs(actual - desired_truth)))
        baseline_errors.append(abs(base_actual - desired_truth))
        solved_errors.append(abs(float(actual[chosen]) - desired_truth))
        oracle_errors.append(abs(float(actual[oracle]) - desired_truth))
        corrections.append(float(actuation[chosen] - base_actuation))
        brackets.append(
            min(
                desired_truth - float(np.min(actual)),
                float(np.max(actual)) - desired_truth,
            )
        )

    coverage_margin = max(
        min(
            float(desired["error_q95"]) + float(forward["error_q95"]),
            float(np.quantile(np.maximum(np.asarray(brackets), 0.0), 0.5)),
        ),
        0.02,
    )
    monotonic_tolerance = max(
        float(np.quantile(monotonic_violations, 0.95)), 0.02
    )
    report = {
        "schema": "canonical_forward_adapter_v118",
        "anchors_total": data["anchors_total"],
        "anchors_aligned": int(len(data["desired_x"])),
        "forward_examples": int(len(data["forward_x"])),
        "canonical_trajectories": data["canonical_trajectories"],
        "rejected": data["rejected"],
        "history": args.history,
        "horizon": args.horizon,
        "state_dim": args.state_dim,
        "validation_trace_groups": sorted(validation_groups),
        "desired_validation_mae": float(np.mean(desired["validation_error"])),
        "desired_validation_error_q95": float(desired["error_q95"]),
        "forward_validation_mae": float(np.mean(forward["validation_error"])),
        "forward_validation_error_q95": float(forward["error_q95"]),
        "offline_baseline_response_mae": float(np.mean(baseline_errors)),
        "offline_solved_response_mae": float(np.mean(solved_errors)),
        "offline_oracle_grid_mae": float(np.mean(oracle_errors)),
        "offline_relative_improvement": float(
            (np.mean(baseline_errors) - np.mean(solved_errors))
            / max(np.mean(baseline_errors), 1e-8)
        ),
        "offline_correction_quantiles": np.quantile(
            corrections, [0.05, 0.25, 0.5, 0.75, 0.95]
        ).tolist(),
        "desired_maximum_ensemble_std": float(desired["maximum_std"]),
        "desired_maximum_distance": float(desired["maximum_distance"]),
        "forward_maximum_ensemble_std": float(forward["maximum_std"]),
        "forward_maximum_distance": float(forward["maximum_distance"]),
        "coverage_margin": coverage_margin,
        "monotonic_tolerance": monotonic_tolerance,
        "desired_member_mae": desired["member_mae"],
        "forward_member_mae": forward["member_mae"],
        "canonical_input": ["target_speed", "target_speed_minus_current_speed"],
        "target_vehicle_model": "Tesla forward response",
        "controller": "receding_horizon_absolute_actuation",
    }
    payload: dict[str, object] = {
        "schema": "canonical_forward_adapter_v118",
        "history": args.history,
        "horizon": args.horizon,
        "state_dim": args.state_dim,
        "fixed_delta": 0.05,
        "hidden_dim": args.hidden_dim,
        "maximum_correction": args.maximum_correction,
        "coverage_margin": coverage_margin,
        "monotonic_tolerance": monotonic_tolerance,
        "metadata": report,
    }
    for name, trained, x in (
        ("desired", desired, data["desired_x"]),
        ("forward", forward, data["forward_x"]),
    ):
        payload.update(
            {
                f"{name}_model_states": trained["states"],
                f"{name}_input_dim": int(x.shape[1]),
                f"{name}_x_mean": torch.from_numpy(np.asarray(trained["x_mean"])),
                f"{name}_x_std": torch.from_numpy(np.asarray(trained["x_std"])),
                f"{name}_y_mean": float(trained["y_mean"]),
                f"{name}_y_std": float(trained["y_std"]),
                f"{name}_reference_features": torch.from_numpy(
                    np.asarray(trained["reference"], dtype=np.float32)
                ),
                f"{name}_maximum_ensemble_std": float(trained["maximum_std"]),
                f"{name}_maximum_distance": float(trained["maximum_distance"]),
                f"{name}_validation_error_q95": float(trained["error_q95"]),
            }
        )
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={output}", flush=True)


if __name__ == "__main__":
    main()
