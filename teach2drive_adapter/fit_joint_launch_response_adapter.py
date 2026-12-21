from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_joint(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    rows = [row for row in payload["trials"] if row["mode"] == "joint"]
    steers = np.asarray(sorted({float(row["steer_action"]) for row in rows}), dtype=np.float64)
    throttles = np.asarray(sorted({float(row["action"]) for row in rows}), dtype=np.float64)
    final_speed = np.full((len(throttles), len(steers)), np.nan, dtype=np.float64)
    delta_yaw = np.full_like(final_speed, np.nan)
    for row in rows:
        i = int(np.flatnonzero(np.isclose(throttles, float(row["action"])))[0])
        j = int(np.flatnonzero(np.isclose(steers, float(row["steer_action"])))[0])
        final_speed[i, j] = float(row["final_speed"])
        delta_yaw[i, j] = float(row["delta_yaw"])
    if np.isnan(final_speed).any() or np.isnan(delta_yaw).any():
        raise ValueError(f"Incomplete joint response grid: {path}")
    return steers, throttles, final_speed, delta_yaw


def _fit_map(
    source_steers: np.ndarray,
    source_throttles: np.ndarray,
    source_speed: np.ndarray,
    source_yaw: np.ndarray,
    target_steers: np.ndarray,
    target_throttles: np.ndarray,
    target_speed: np.ndarray,
    target_yaw: np.ndarray,
    action_regularization: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    speed_scale = max(float(np.ptp(np.concatenate([source_speed.ravel(), target_speed.ravel()]))), 0.1)
    yaw_scale = max(float(np.ptp(np.concatenate([source_yaw.ravel(), target_yaw.ravel()]))), np.deg2rad(0.1))
    steer_map = np.zeros_like(source_speed)
    throttle_map = np.zeros_like(source_speed)
    before_errors, after_errors = [], []
    target_pairs = [
        (i, j, float(throttle), float(steer))
        for i, throttle in enumerate(target_throttles)
        for j, steer in enumerate(target_steers)
    ]
    for i, throttle in enumerate(source_throttles):
        for j, steer in enumerate(source_steers):
            desired_speed = float(source_speed[i, j])
            desired_yaw = float(source_yaw[i, j])
            same_i = int(np.argmin(np.abs(target_throttles - throttle)))
            same_j = int(np.argmin(np.abs(target_steers - steer)))
            before_errors.append(
                abs(float(target_speed[same_i, same_j]) - desired_speed) / speed_scale
                + abs(float(target_yaw[same_i, same_j]) - desired_yaw) / yaw_scale
            )
            best = None
            for ti, tj, target_throttle, target_steer in target_pairs:
                if steer != 0.0 and target_steer * steer < 0.0:
                    continue
                response_error = (
                    ((float(target_speed[ti, tj]) - desired_speed) / speed_scale) ** 2
                    + ((float(target_yaw[ti, tj]) - desired_yaw) / yaw_scale) ** 2
                )
                action_error = (target_throttle - throttle) ** 2 + (target_steer - steer) ** 2
                objective = response_error + float(action_regularization) * action_error
                if best is None or objective < best[0]:
                    best = (objective, ti, tj, response_error)
            assert best is not None
            _, ti, tj, response_error = best
            steer_map[i, j] = target_steers[tj]
            throttle_map[i, j] = target_throttles[ti]
            after_errors.append(float(np.sqrt(response_error)))
    return steer_map, throttle_map, {
        "identity_normalized_l1": float(np.mean(before_errors)),
        "adapted_normalized_l2": float(np.mean(after_errors)),
        "speed_scale": speed_scale,
        "yaw_scale": yaw_scale,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a coupled low-speed source-to-target actuator map")
    parser.add_argument("--base-adapter", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--action-regularization", type=float, default=0.02)
    parser.add_argument("--launch-speed-mps", type=float, default=1.0)
    parser.add_argument(
        "--launch-throttle-margin", type=float, default=0.0,
        help="Margin above the learned target clutch/dead-zone action for moving source launches.",
    )
    args = parser.parse_args()

    source_steers, source_throttles, source_speed, source_yaw = _load_joint(args.source)
    target_steers, target_throttles, target_speed, target_yaw = _load_joint(args.target)
    steer_map, throttle_map, metrics = _fit_map(
        source_steers, source_throttles, source_speed, source_yaw,
        target_steers, target_throttles, target_speed, target_yaw,
        args.action_regularization,
    )
    launch_margin = max(float(args.launch_throttle_margin), 0.0)
    moving_source = source_speed > 1e-3
    throttle_map[moving_source] = np.clip(
        throttle_map[moving_source] + launch_margin, 0.0, 1.0,
    )
    payload = json.loads(Path(args.base_adapter).expanduser().read_text(encoding="utf-8"))
    payload.update({
        "launch_steer_actions": source_steers.tolist(),
        "launch_longitudinal_actions": source_throttles.tolist(),
        "launch_steer_map": steer_map.tolist(),
        "launch_longitudinal_map": throttle_map.tolist(),
    })
    payload.setdefault("metadata", {}).update({
        "joint_launch_source": str(Path(args.source).expanduser()),
        "joint_launch_target": str(Path(args.target).expanduser()),
        "joint_launch_speed_mps": float(args.launch_speed_mps),
        "joint_launch_action_regularization": float(args.action_regularization),
        "joint_launch_throttle_margin": launch_margin,
        "joint_launch_metrics": metrics,
    })
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
