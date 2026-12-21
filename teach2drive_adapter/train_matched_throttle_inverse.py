from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .direct_throttle_inverse import DirectThrottleModel


def _episode_index(data) -> tuple[dict[int, np.ndarray], dict[int, list[int]]]:
    """Index rows once instead of scanning the complete dataset per anchor."""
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


def _speed_response(data, rows: np.ndarray, history: int, horizon: int) -> float:
    """Return speed change, including the final next_state at full horizon."""
    end = history + horizon
    if end < len(rows):
        end_speed = data["state"][rows[end], 0]
    elif end == len(rows):
        end_speed = data["next_state"][rows[-1], 0]
    else:
        raise IndexError("episode is shorter than the requested response horizon")
    return float(end_speed - data["state"][rows[history], 0])


def build_examples(
    source_path: str,
    target_path: str,
    history: int,
    horizon: int,
    maximum_delta: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    with np.load(source_path, allow_pickle=False) as archive:
        source = {key: archive[key] for key in archive.files}
    with np.load(target_path, allow_pickle=False) as archive:
        target = {key: archive[key] for key in archive.files}
    source_anchors = np.unique(source["anchor_id"])
    target_anchors = np.unique(target["anchor_id"])
    if not np.array_equal(source_anchors, target_anchors):
        raise ValueError("source and target anchor ids differ")
    source_rows_by_episode, source_episodes_by_anchor = _episode_index(source)
    target_rows_by_episode, target_episodes_by_anchor = _episode_index(target)

    features: list[np.ndarray] = []
    labels: list[float] = []
    trace_ids: list[int] = []
    bracket_widths: list[float] = []
    rejected = {
        "missing_base": 0,
        "short": 0,
        "misaligned": 0,
        "unbracketed": 0,
        "nonresponsive": 0,
    }
    for anchor_id in source_anchors:
        source_base_episode = None
        for episode_id in source_episodes_by_anchor[int(anchor_id)]:
            rows = source_rows_by_episode[episode_id]
            if str(source["variant"][rows[0]]) == "base":
                source_base_episode = rows
                break
        target_base_episode = None
        candidate_episodes: list[np.ndarray] = []
        for episode_id in target_episodes_by_anchor[int(anchor_id)]:
            rows = target_rows_by_episode[episode_id]
            candidate_episodes.append(rows)
            if str(target["variant"][rows[0]]) == "base":
                target_base_episode = rows
        if source_base_episode is None or target_base_episode is None:
            rejected["missing_base"] += 1
            continue
        if min(len(source_base_episode), len(target_base_episode)) < history + horizon:
            rejected["short"] += 1
            continue

        source_measurement_state = source["state"][source_base_episode[history], :2]
        aligned = True
        for target_rows in candidate_episodes:
            if len(target_rows) <= history:
                aligned = False
                break
            state_gap = np.abs(
                source_measurement_state - target["state"][target_rows[history], :2]
            )
            if state_gap[0] > 0.05 or state_gap[1] > 0.05:
                aligned = False
                break
        if not aligned:
            rejected["misaligned"] += 1
            continue

        desired = _speed_response(source, source_base_episode, history, horizon)
        actuations: list[float] = []
        responses: list[float] = []
        for rows in candidate_episodes:
            if len(rows) < history + horizon:
                continue
            control = target["control"][rows[history]]
            actuations.append(float(control[1] - control[2]))
            responses.append(_speed_response(target, rows, history, horizon))
        if len(actuations) < 2:
            rejected["nonresponsive"] += 1
            continue

        actuation_values = np.asarray(actuations, dtype=np.float32)
        response_values = np.asarray(responses, dtype=np.float32)
        unique_actuations = np.unique(actuation_values)
        mean_responses = np.asarray(
            [
                response_values[actuation_values == value].mean()
                for value in unique_actuations
            ],
            dtype=np.float32,
        )
        order = np.argsort(unique_actuations)
        unique_actuations = unique_actuations[order]
        mean_responses = np.maximum.accumulate(mean_responses[order])
        response_width = float(mean_responses[-1] - mean_responses[0])
        if response_width < 0.02:
            rejected["nonresponsive"] += 1
            continue
        if not float(mean_responses[0]) <= float(desired) <= float(mean_responses[-1]):
            rejected["unbracketed"] += 1
            continue

        # Collapse response plateaus to their lowest throttle. np.interp otherwise
        # selects the last duplicate and can create an unnecessarily large label.
        increasing = np.concatenate(
            (np.ones(1, dtype=bool), np.diff(mean_responses) > 1e-4)
        )
        inverse_responses = mean_responses[increasing]
        inverse_actuations = unique_actuations[increasing]
        target_actuation = float(
            np.interp(desired, inverse_responses, inverse_actuations)
        )
        base_control = target["base_control"][target_base_episode[history]].astype(np.float32)
        base_actuation = float(base_control[1] - base_control[2])
        history_control = target["control"][target_base_episode[:history]].reshape(-1)
        current_state = target["state"][target_base_episode[history], :2].astype(np.float32)
        feature = np.concatenate((current_state, history_control, base_control)).astype(np.float32)
        features.append(feature)
        labels.append(
            float(
                np.clip(
                    target_actuation - base_actuation,
                    -maximum_delta,
                    maximum_delta,
                )
            )
        )
        trace_ids.append(int(target["trace_id"][target_base_episode[0]]))
        bracket_widths.append(response_width)

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    groups = np.asarray(trace_ids, dtype=np.int64)
    if len(x) < 32:
        raise ValueError(
            f"too few identifiable anchors: {len(x)}; rejected={rejected}"
        )
    report = {
        "anchors": int(len(source_anchors)),
        "identifiable": int(len(x)),
        "nonzero": int(np.sum(np.abs(y) > 1e-3)),
        "negative": int(np.sum(y < -1e-3)),
        "positive": int(np.sum(y > 1e-3)),
        "rejected": rejected,
        "mean_abs_label": float(np.mean(np.abs(y))),
        "mean_response_bracket_width": float(np.mean(bracket_widths)),
        "actuation": "signed_throttle_minus_brake",
    }
    return x, y, groups, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a matched-state direct throttle inverse")
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--ensemble", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--maximum-delta", type=float, default=2.0)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    x, y, groups, report = build_examples(
        args.source,
        args.target,
        args.history,
        args.horizon,
        args.maximum_delta,
    )
    unique_groups = np.unique(groups)
    validation_groups = set(int(value) for value in unique_groups if int(value) % 5 == 0)
    validation = np.asarray([int(value) in validation_groups for value in groups])
    training = ~validation
    if validation.sum() < 8 or training.sum() < 24:
        order = np.argsort(groups, kind="stable")
        validation = np.zeros(len(groups), dtype=bool)
        validation[order[::5]] = True
        training = ~validation

    x_mean = x[training].mean(0)
    x_std = x[training].std(0).clip(1e-4)
    xn = ((x - x_mean) / x_std).astype(np.float32)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    xt = torch.from_numpy(xn).to(device)
    yt = torch.from_numpy(y).to(device)

    model_states: list[dict[str, torch.Tensor]] = []
    validation_predictions: list[np.ndarray] = []
    member_losses: list[float] = []
    train_ids = np.flatnonzero(training)
    for member in range(args.ensemble):
        seed = 5100 + args.seed_offset + member
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        bootstrap = rng.choice(train_ids, size=len(train_ids), replace=True)
        model = DirectThrottleModel(
            x.shape[1], args.hidden_dim, args.maximum_delta
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
        best_loss = float("inf")
        best_state = None
        stale = 0
        for _ in range(args.epochs):
            model.train()
            prediction = model(xt[bootstrap])
            weights = 1.0 + 2.0 * yt[bootstrap].abs() / max(args.maximum_delta, 1e-4)
            loss = torch.mean(
                weights
                * nn.functional.smooth_l1_loss(
                    prediction, yt[bootstrap], reduction="none", beta=0.04
                )
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            model.eval()
            with torch.inference_mode():
                val_loss = float(nn.functional.l1_loss(model(xt[validation]), yt[validation]))
            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= 60:
                    break
        if best_state is None:
            raise RuntimeError("no model checkpoint was selected")
        model.load_state_dict(best_state)
        model.eval()
        model_states.append({key: value.detach().cpu() for key, value in best_state.items()})
        member_losses.append(best_loss)
        with torch.inference_mode():
            validation_predictions.append(model(xt[validation]).cpu().numpy())

    ensemble_prediction = np.stack(validation_predictions)
    mean_prediction = ensemble_prediction.mean(0)
    ensemble_std = ensemble_prediction.std(0)
    reference = torch.from_numpy(xn[training])
    validation_tensor = torch.from_numpy(xn[validation])
    validation_distance = (
        torch.cdist(validation_tensor, reference).min(dim=1).values.numpy()
        / np.sqrt(x.shape[1])
    )
    model_mae = float(np.mean(np.abs(mean_prediction - y[validation])))
    zero_mae = float(np.mean(np.abs(y[validation])))
    global_delta = float(np.mean(y[training]))
    global_mae = float(np.mean(np.abs(global_delta - y[validation])))
    maximum_ensemble_std = max(float(np.quantile(ensemble_std, 0.99)) * 1.5, 0.02)
    maximum_distance = max(float(np.quantile(validation_distance, 0.99)) * 1.5, 0.5)
    report.update(
        {
            "train": int(training.sum()),
            "validation": int(validation.sum()),
            "validation_trace_groups": sorted(validation_groups),
            "validation_mae": model_mae,
            "validation_zero_delta_mae": zero_mae,
            "validation_global_delta_mae": global_mae,
            "global_delta": global_delta,
            "relative_improvement_over_zero": (
                float((zero_mae - model_mae) / zero_mae) if zero_mae > 1e-8 else 0.0
            ),
            "member_validation_mae": member_losses,
            "maximum_ensemble_std": maximum_ensemble_std,
            "maximum_distance": maximum_distance,
            "horizon": int(args.horizon),
        }
    )
    payload = {
        "model_states": model_states,
        "input_dim": int(x.shape[1]),
        "hidden_dim": int(args.hidden_dim),
        "history": int(args.history),
        "state_dim": 2,
        "maximum_delta": float(args.maximum_delta),
        "actuation": "signed_throttle_minus_brake",
        "maximum_ensemble_std": maximum_ensemble_std,
        "maximum_distance": maximum_distance,
        "x_mean": torch.from_numpy(x_mean),
        "x_std": torch.from_numpy(x_std),
        "reference_features": reference,
        "metadata": report,
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={output}", flush=True)


if __name__ == "__main__":
    main()
