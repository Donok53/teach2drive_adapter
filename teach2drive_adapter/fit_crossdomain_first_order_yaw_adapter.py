from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .fit_first_order_yaw_adapter import _features, _fit


def _aligned_examples(
    source_path: Path,
    target_path: Path,
    minimum_speed: float,
    maximum_speed: float,
    maximum_abs_steer: float,
    max_aligned_step: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    source = np.load(source_path.expanduser(), allow_pickle=True)
    target = np.load(target_path.expanduser(), allow_pickle=True)
    source_episode = source["episode"].astype(np.int64)
    target_episode = target["episode"].astype(np.int64)
    source_step = source["step"].astype(np.int64)
    target_step = target["step"].astype(np.int64)
    source_control = source["control"].astype(np.float64)
    target_control = target["control"].astype(np.float64)
    if (
        not np.array_equal(source_episode, target_episode)
        or not np.array_equal(source_step, target_step)
        or not np.allclose(source_control, target_control, atol=1e-6)
    ):
        raise ValueError("Source and target trajectories are not exactly paired")

    target_state = target["state"].astype(np.float64)
    source_next = source["next_state"].astype(np.float64)
    target_next = target["next_state"].astype(np.float64)
    keep = (
        np.isfinite(target_state).all(axis=1)
        & np.isfinite(source_next).all(axis=1)
        & np.isfinite(target_next).all(axis=1)
        & np.isfinite(target_control).all(axis=1)
        & (target_state[:, 0] >= minimum_speed)
        & (target_state[:, 0] <= maximum_speed)
        & (np.abs(target_state[:, 1]) < 1.5)
        & (np.abs(source_next[:, 1]) < 1.5)
        & (np.abs(target_next[:, 1]) < 1.5)
        & (np.abs(target_state[:, 2]) < 20.0)
        & (np.abs(target_state[:, 3]) < 20.0)
        & (np.abs(target_control[:, 0]) <= maximum_abs_steer)
        & (target_control[:, 2] < 0.5)
        & (target_step >= 2)
        & (target_step <= max_aligned_step)
    )
    return (
        _features(target_state[keep], target_control[keep]),
        source_next[keep, 1],
        target_next[keep, 1],
        target_episode[keep],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit a shared-prefix cross-domain one-step yaw inverse",
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-speed", type=float, default=0.5)
    parser.add_argument("--maximum-speed", type=float, default=20.0)
    parser.add_argument("--maximum-abs-steer", type=float, default=0.8)
    parser.add_argument("--max-aligned-step", type=int, default=12)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--huber-delta", type=float, default=1.5)
    parser.add_argument("--irls-iterations", type=int, default=5)
    args = parser.parse_args()

    source_path = Path(args.source).expanduser()
    target_path = Path(args.target).expanduser()
    x, source_y, target_y, groups = _aligned_examples(
        source_path,
        target_path,
        args.minimum_speed,
        args.maximum_speed,
        args.maximum_abs_steer,
        args.max_aligned_step,
    )
    source_coefficients, source_report = _fit(
        x, source_y, groups, args.ridge, args.huber_delta, args.irls_iterations,
    )
    target_coefficients, target_report = _fit(
        x, target_y, groups, args.ridge, args.huber_delta, args.irls_iterations,
    )
    payload = {
        "source_model": {"coefficients": source_coefficients.tolist()},
        "target_model": {"coefficients": target_coefficients.tolist()},
        "metadata": {
            "source": str(source_path),
            "target": str(target_path),
            "source_uses_target_state": True,
            "max_aligned_step": args.max_aligned_step,
            "feature_order": [
                "bias", "yaw_rate", "steer", "speed_x_steer",
                "speed_squared_x_steer", "longitudinal_acceleration_x_steer",
                "lateral_acceleration",
            ],
            "validation": {
                "source_response_from_target_state": source_report,
                "target_response_from_target_state": target_report,
            },
            "runtime_inputs": [
                "speed", "yaw_rate", "base_steer",
                "longitudinal_acceleration", "lateral_acceleration",
            ],
            "runtime_oracle": False,
            "scenario_rules": False,
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["metadata"], indent=2))
    print(f"saved={output}")


if __name__ == "__main__":
    main()
