from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load(path: str) -> dict:
    return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))


def _table(payload: dict, mode: str, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = [row for row in payload["trials"] if row["mode"] == mode]
    speeds = np.asarray(sorted({float(row["initial_speed"]) for row in rows}), dtype=np.float64)
    actions = np.asarray(sorted({float(row["action"]) for row in rows}), dtype=np.float64)
    values = np.full((len(speeds), len(actions)), np.nan, dtype=np.float64)
    for row in rows:
        i = int(np.flatnonzero(np.isclose(speeds, float(row["initial_speed"])))[0])
        j = int(np.flatnonzero(np.isclose(actions, float(row["action"])))[0])
        if metric == "mean_curvature":
            samples = row.get("samples", [])
            tail = samples[len(samples) // 2:]
            yaw_rate = np.asarray([float(sample["yaw_rate"]) for sample in tail], dtype=np.float64)
            forward_speed = np.asarray(
                [abs(float(sample["forward_speed"])) for sample in tail], dtype=np.float64,
            )
            distance = float(forward_speed.sum())
            values[i, j] = float(yaw_rate.sum() / distance) if distance > 1e-6 else 0.0
        else:
            values[i, j] = float(row[metric])
    if np.isnan(values).any():
        raise ValueError(f"Incomplete {mode} response grid in {payload.get('metadata', {}).get('vehicle')}")
    return speeds, actions, values


def _inverse_map(
    source_actions: np.ndarray,
    source_response: np.ndarray,
    target_actions: np.ndarray,
    target_response: np.ndarray,
) -> np.ndarray:
    result = np.zeros_like(source_response)
    for index in range(source_response.shape[0]):
        order = np.argsort(target_response[index])
        response = target_response[index, order]
        actions = target_actions[order]
        response, unique = np.unique(response, return_index=True)
        actions = actions[unique]
        result[index] = np.interp(source_response[index], response, actions)
    return result


def _monotonic_inverse_map(
    source_actions: np.ndarray,
    source_response: np.ndarray,
    target_actions: np.ndarray,
    target_response: np.ndarray,
) -> np.ndarray:
    """Invert actuator response with dead-zone and saturation plateaus.

    For a response between two plateaus, interpolation must start at the
    *right* edge of the lower plateau and end at the *left* edge of the upper
    plateau.  Keeping only the first duplicate response incorrectly connects
    a drivetrain's first non-zero response all the way back to throttle zero.
    """
    result = np.zeros_like(source_response)
    for index in range(source_response.shape[0]):
        source_monotonic = np.maximum.accumulate(source_response[index])
        target_monotonic = np.maximum.accumulate(target_response[index])
        levels: list[float] = []
        action_min: list[float] = []
        action_max: list[float] = []
        for response_value, action in zip(target_monotonic, target_actions):
            if levels and abs(float(response_value) - levels[-1]) <= 1e-6:
                action_max[-1] = float(action)
            else:
                levels.append(float(response_value))
                action_min.append(float(action))
                action_max.append(float(action))
        levels_array = np.asarray(levels, dtype=np.float64)
        for action_index, (source_action, desired) in enumerate(zip(source_actions, source_monotonic)):
            exact = np.flatnonzero(np.isclose(levels_array, desired, rtol=0.0, atol=1e-6))
            if exact.size:
                level_index = int(exact[0])
                mapped = np.clip(source_action, action_min[level_index], action_max[level_index])
            elif desired < levels_array[0]:
                mapped = action_min[0]
            elif desired > levels_array[-1]:
                mapped = action_max[-1]
            else:
                upper = int(np.searchsorted(levels_array, desired, side="right"))
                lower = upper - 1
                fraction = float(
                    (desired - levels_array[lower])
                    / max(levels_array[upper] - levels_array[lower], 1e-12)
                )
                mapped = action_max[lower] + fraction * (action_min[upper] - action_max[lower])
            result[index, action_index] = float(mapped)
    return result


def _odd_monotonic_inverse_map(
    source_actions: np.ndarray,
    source_response: np.ndarray,
    target_actions: np.ndarray,
    target_response: np.ndarray,
) -> np.ndarray:
    """Invert a steering response after enforcing physical odd monotonicity.

    Open-loop measurements near full lock can be noisy because a vehicle moves
    away from the spawn lane.  Steering magnitude must nevertheless be
    non-decreasing with normalized command magnitude.  Symmetrizing left/right
    trials and applying a cumulative monotonic envelope prevents one noisy
    saturated sample from creating a sign reversal in the learned map.
    """
    source_positive = source_actions[source_actions >= 0.0]
    target_positive = target_actions[target_actions >= 0.0]
    result = np.zeros_like(source_response)
    for index in range(source_response.shape[0]):
        source_pos_response = np.interp(source_positive, source_actions, source_response[index])
        source_neg_response = np.interp(-source_positive, source_actions, source_response[index])
        target_pos_response = np.interp(target_positive, target_actions, target_response[index])
        target_neg_response = np.interp(-target_positive, target_actions, target_response[index])
        source_magnitude = np.maximum.accumulate(np.abs(0.5 * (source_pos_response - source_neg_response)))
        target_magnitude = np.maximum.accumulate(np.abs(0.5 * (target_pos_response - target_neg_response)))
        target_magnitude, unique = np.unique(target_magnitude, return_index=True)
        target_command = target_positive[unique]
        mapped_positive = np.interp(source_magnitude, target_magnitude, target_command)
        result[index] = np.sign(source_actions) * np.interp(np.abs(source_actions), source_positive, mapped_positive)
    return result


def _response_at_map(actions: np.ndarray, response: np.ndarray, mapped: np.ndarray) -> np.ndarray:
    return np.asarray([np.interp(row_map, actions, row_response) for row_map, row_response in zip(mapped, response)])


def _preserve_longitudinal_actuator_class(actions: np.ndarray, mapped: np.ndarray) -> np.ndarray:
    result = mapped.copy()
    non_braking = actions >= 0.0
    result[:, non_braking] = np.maximum(result[:, non_braking], 0.0)
    result[:, ~non_braking] = actions[None, ~non_braking]
    return result


def _fill_unobservable_low_speed_steer_map(
    speeds: np.ndarray,
    steer_map: np.ndarray,
    minimum_speed: float,
) -> np.ndarray:
    """Use the first observable curvature row below the measurement speed.

    A stationary vehicle has no measurable path curvature.  Inverting its
    near-zero yaw response creates an arbitrary steering map, so low-speed
    rows inherit the first row whose travelled distance is large enough for a
    meaningful curvature measurement.
    """
    result = steer_map.copy()
    observable = np.flatnonzero(speeds >= float(minimum_speed))
    if observable.size == 0:
        raise ValueError("No speed row is high enough to measure steering curvature")
    first = int(observable[0])
    result[:first] = result[first]
    return result


def _metrics(source: np.ndarray, target_same: np.ndarray, target_mapped: np.ndarray) -> dict[str, float]:
    before = float(np.mean(np.abs(source - target_same)))
    after = float(np.mean(np.abs(source - target_mapped)))
    return {
        "source_target_identity_mae": before,
        "source_target_adapted_mae": after,
        "mae_reduction_fraction": float(1.0 - after / max(before, 1e-12)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a source-to-target CARLA vehicle response adapter")
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--lateral-metric",
        choices=("tail_yaw_rate", "mean_yaw_rate", "delta_yaw", "mean_curvature"),
        default="tail_yaw_rate",
    )
    parser.add_argument("--curvature-min-speed", type=float, default=2.0)
    parser.add_argument(
        "--steer-min-speed",
        type=float,
        default=None,
        help="Replace lower, unobservable steering rows with this first measured speed.",
    )
    parser.add_argument("--longitudinal-metric", choices=("mean_acceleration", "final_speed"), default="mean_acceleration")
    args = parser.parse_args()

    source, target = _load(args.source), _load(args.target)
    speeds, steer_actions, source_lateral = _table(source, "lateral", args.lateral_metric)
    target_speeds, target_steers, target_lateral = _table(target, "lateral", args.lateral_metric)
    if not np.allclose(speeds, target_speeds):
        raise ValueError("Source and target speed grids differ")
    steer_map = _odd_monotonic_inverse_map(steer_actions, source_lateral, target_steers, target_lateral)
    steer_min_speed = args.steer_min_speed
    if steer_min_speed is None and args.lateral_metric == "mean_curvature":
        steer_min_speed = args.curvature_min_speed
    if steer_min_speed is not None:
        steer_map = _fill_unobservable_low_speed_steer_map(
            speeds, steer_map, steer_min_speed,
        )
    adapted_lateral = _response_at_map(target_steers, target_lateral, steer_map)

    long_speeds, long_actions, source_long = _table(source, "longitudinal", args.longitudinal_metric)
    target_long_speeds, target_long_actions, target_long = _table(target, "longitudinal", args.longitudinal_metric)
    if not np.allclose(speeds, long_speeds) or not np.allclose(speeds, target_long_speeds):
        raise ValueError("Lateral and longitudinal speed grids differ")
    longitudinal_map = _monotonic_inverse_map(
        long_actions, source_long, target_long_actions, target_long,
    )
    # TF++ exposes brake as effectively binary.  Preserve the high-level
    # actuator class: learn throttle magnitude only for non-braking commands,
    # and leave explicit braking as the source controller's decision.
    longitudinal_map = _preserve_longitudinal_actuator_class(long_actions, longitudinal_map)
    adapted_long = _response_at_map(target_long_actions, target_long, longitudinal_map)

    payload = {
        "speeds": speeds.tolist(),
        "steer_actions": steer_actions.tolist(),
        "steer_map": steer_map.tolist(),
        "longitudinal_actions": long_actions.tolist(),
        "longitudinal_map": longitudinal_map.tolist(),
        "metadata": {
            "source_vehicle": source.get("metadata", {}).get("vehicle"),
            "target_vehicle": target.get("metadata", {}).get("vehicle"),
            "source_response": str(Path(args.source).expanduser()),
            "target_response": str(Path(args.target).expanduser()),
            "lateral_metric": args.lateral_metric,
            "longitudinal_metric": args.longitudinal_metric,
            "lateral_metrics": _metrics(source_lateral, target_lateral, adapted_lateral),
            "longitudinal_metrics": _metrics(source_long, target_long, adapted_long),
            "source_metadata": source.get("metadata", {}),
            "target_metadata": target.get("metadata", {}),
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["metadata"], indent=2), flush=True)
    print(f"saved={output}", flush=True)


if __name__ == "__main__":
    main()
