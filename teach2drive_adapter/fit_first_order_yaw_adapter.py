from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _features(state: np.ndarray, control: np.ndarray) -> np.ndarray:
    speed, yaw_rate, longitudinal_acceleration, lateral_acceleration = state.T
    steer = control[:, 0]
    return np.column_stack(
        (
            np.ones(len(state), dtype=np.float64),
            yaw_rate,
            steer,
            speed * steer,
            speed**2 * steer,
            longitudinal_acceleration * steer,
            lateral_acceleration,
        )
    )


def _load_examples(
    path: Path,
    minimum_speed: float,
    maximum_speed: float,
    maximum_abs_steer: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path.expanduser(), allow_pickle=True)
    state = data["state"].astype(np.float64)
    next_state = data["next_state"].astype(np.float64)
    control = data["control"].astype(np.float64)
    episode = data["episode"].astype(np.int64)
    step = data["step"].astype(np.int64)
    keep = (
        np.isfinite(state).all(axis=1)
        & np.isfinite(next_state).all(axis=1)
        & np.isfinite(control).all(axis=1)
        & (state[:, 0] >= minimum_speed)
        & (state[:, 0] <= maximum_speed)
        & (np.abs(state[:, 1]) < 1.5)
        & (np.abs(next_state[:, 1]) < 1.5)
        & (np.abs(state[:, 2]) < 20.0)
        & (np.abs(state[:, 3]) < 20.0)
        & (np.abs(control[:, 0]) <= maximum_abs_steer)
        & (control[:, 2] < 0.5)
        & (step >= 2)
    )
    return _features(state[keep], control[keep]), next_state[keep, 1], episode[keep]


def _fit(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    ridge: float,
    huber_delta: float,
    irls_iterations: int,
) -> tuple[np.ndarray, dict[str, float]]:
    train = groups % 5 != 0
    validation = ~train
    if not train.any() or not validation.any():
        raise ValueError("Episode split produced an empty train or validation set")
    weights = np.ones(int(train.sum()), dtype=np.float64)
    xt = x[train]
    yt = y[train]
    regularizer = ridge * np.eye(x.shape[1], dtype=np.float64)
    regularizer[0, 0] = 0.0
    coefficients = np.zeros(x.shape[1], dtype=np.float64)
    for _ in range(max(int(irls_iterations), 1)):
        root = np.sqrt(weights)
        xw = xt * root[:, None]
        yw = yt * root
        coefficients = np.linalg.solve(xw.T @ xw + regularizer, xw.T @ yw)
        residual = yt - xt @ coefficients
        scale = max(float(np.median(np.abs(residual))) / 0.6745, 1e-5)
        normalized = np.abs(residual) / (max(float(huber_delta), 1e-3) * scale)
        weights = np.where(normalized <= 1.0, 1.0, 1.0 / normalized)
    prediction = x[validation] @ coefficients
    target = y[validation]
    error = prediction - target
    denominator = float(np.sum((target - target.mean()) ** 2))
    report = {
        "examples": int(len(y)),
        "validation_examples": int(validation.sum()),
        "validation_mae_rad_s": float(np.mean(np.abs(error))),
        "validation_rmse_rad_s": float(np.sqrt(np.mean(error**2))),
        "validation_r2": float(1.0 - np.sum(error**2) / max(denominator, 1e-12)),
    }
    return coefficients, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit paired causal one-step Lincoln-to-target yaw inverse models",
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-speed", type=float, default=0.5)
    parser.add_argument("--maximum-speed", type=float, default=20.0)
    parser.add_argument("--maximum-abs-steer", type=float, default=0.8)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--huber-delta", type=float, default=1.5)
    parser.add_argument("--irls-iterations", type=int, default=5)
    args = parser.parse_args()

    models = {}
    reports = {}
    for name, value in (("source", args.source), ("target", args.target)):
        path = Path(value).expanduser()
        x, y, groups = _load_examples(
            path, args.minimum_speed, args.maximum_speed, args.maximum_abs_steer,
        )
        coefficients, report = _fit(
            x, y, groups, args.ridge, args.huber_delta, args.irls_iterations,
        )
        models[f"{name}_model"] = {"coefficients": coefficients.tolist()}
        reports[name] = report
    payload = {
        **models,
        "metadata": {
            "source": str(Path(args.source).expanduser()),
            "target": str(Path(args.target).expanduser()),
            "feature_order": [
                "bias", "yaw_rate", "steer", "speed_x_steer",
                "speed_squared_x_steer", "longitudinal_acceleration_x_steer",
                "lateral_acceleration",
            ],
            "minimum_speed": args.minimum_speed,
            "maximum_speed": args.maximum_speed,
            "maximum_abs_steer": args.maximum_abs_steer,
            "ridge": args.ridge,
            "huber_delta": args.huber_delta,
            "irls_iterations": args.irls_iterations,
            "validation": reports,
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
