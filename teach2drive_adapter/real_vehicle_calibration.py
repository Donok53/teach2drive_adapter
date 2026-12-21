from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class CalibrationSchedule:
    """A causal calibration trial built only from deployable vehicle signals."""

    initial_speed: float
    initial_yaw_rate: float
    history_control: np.ndarray
    applied_control: np.ndarray
    base_control: np.ndarray
    variant: str
    trace_id: int
    anchor_step: int


def _read_trajectories(paths: Iterable[str | Path]) -> list[list[dict]]:
    trajectories: list[list[dict]] = []
    for value in paths:
        current: list[dict] = []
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
                    current = []
                current.append(row)
                previous_step = step
        if current:
            trajectories.append(current)
    return trajectories


def _control(row: dict) -> np.ndarray:
    return np.asarray(
        [float(row["base_steer"]), float(row["base_throttle"]), float(row["base_brake"])],
        dtype=np.float32,
    )


def _valid_control(values: np.ndarray) -> bool:
    return bool(
        values.shape[-1] == 3
        and np.isfinite(values).all()
        and np.max(np.abs(values[..., 0])) <= 1.001
        and np.min(values[..., 1:]) >= -0.001
        and np.max(values[..., 1:]) <= 1.001
    )


def _perturb(base: np.ndarray, variant: str, steer_delta: float, throttle_delta: float) -> np.ndarray:
    result = base.astype(np.float32, copy=True)
    if variant == "steer_plus":
        result[:, 0] = np.clip(result[:, 0] + steer_delta, -1.0, 1.0)
    elif variant == "steer_minus":
        result[:, 0] = np.clip(result[:, 0] - steer_delta, -1.0, 1.0)
    elif variant == "throttle_plus":
        moving = result[:, 2] < 0.5
        result[moving, 1] = np.clip(result[moving, 1] + throttle_delta, 0.0, 1.0)
    elif variant == "throttle_minus":
        moving = result[:, 2] < 0.5
        result[moving, 1] = np.clip(result[moving, 1] - throttle_delta, 0.0, 1.0)
    elif variant != "base":
        raise ValueError(f"unknown calibration variant: {variant}")
    result[result[:, 2] >= 0.5, 1] = 0.0
    return result


def build_calibration_schedules(
    paths: Iterable[str | Path],
    *,
    history_ticks: int,
    horizon_ticks: int,
    stride: int,
    anchor_limit: int,
    steer_delta: float = 0.04,
    throttle_delta: float = 0.08,
    variants: tuple[str, ...] = (
        "base", "steer_plus", "steer_minus", "throttle_plus", "throttle_minus",
    ),
) -> list[CalibrationSchedule]:
    """Build warm-started constant-action trials from native TF++ traces.

    The history is replayed before recording.  During the recorded horizon the
    anchor action is held constant, matching the inverse model's runtime query.
    Small symmetric perturbations provide local actuator-effectiveness data
    without route labels, expert future poses, or simulator-only oracle inputs.
    """
    if history_ticks < 1 or horizon_ticks < 1 or stride < 1 or anchor_limit < 1:
        raise ValueError("history, horizon, stride, and anchor_limit must be positive")
    trajectories = _read_trajectories(paths)
    anchors: list[tuple[int, int, list[dict]]] = []
    for trace_id, trajectory in enumerate(trajectories):
        last = len(trajectory) - 1
        for anchor in range(history_ticks, last + 1, stride):
            rows = trajectory[anchor - history_ticks:anchor + 1]
            try:
                controls = np.stack([_control(row) for row in rows])
                speed = float(rows[0]["speed"])
                yaw_rate = float(rows[0].get("yaw_rate", 0.0))
            except (KeyError, TypeError, ValueError):
                continue
            if (
                np.isfinite(speed) and np.isfinite(yaw_rate)
                and -0.25 <= speed <= 25.0 and abs(yaw_rate) <= 3.0
                and _valid_control(controls)
            ):
                anchors.append((trace_id, anchor, rows))
    if not anchors:
        raise ValueError("no valid native TF++ anchors found")
    if len(anchors) > anchor_limit:
        selected = np.linspace(0, len(anchors) - 1, anchor_limit, dtype=np.int64)
        anchors = [anchors[int(index)] for index in selected]

    schedules: list[CalibrationSchedule] = []
    for trace_id, anchor, rows in anchors:
        history = np.stack([_control(row) for row in rows[:-1]])
        anchor_control = _control(rows[-1])
        base = np.repeat(anchor_control[None], horizon_ticks, axis=0)
        for variant in variants:
            applied = _perturb(base, variant, steer_delta, throttle_delta)
            schedules.append(CalibrationSchedule(
                initial_speed=float(rows[0]["speed"]),
                initial_yaw_rate=float(rows[0].get("yaw_rate", 0.0)),
                history_control=history,
                applied_control=applied,
                base_control=base,
                variant=variant,
                trace_id=int(trace_id),
                anchor_step=int(rows[-1].get("step", anchor)),
            ))
    return schedules


def audit_pair(source_path: str | Path, target_path: str | Path) -> dict[str, object]:
    source = np.load(Path(source_path).expanduser(), allow_pickle=False)
    target = np.load(Path(target_path).expanduser(), allow_pickle=False)
    required = ("state", "control", "next_state", "episode", "step")
    missing = [name for name in required if name not in source.files or name not in target.files]
    if missing:
        raise ValueError(f"missing required arrays: {missing}")
    aligned = all(
        source[name].shape == target[name].shape
        for name in ("state", "control", "next_state", "episode", "step")
    )
    exact_control = bool(
        aligned
        and np.array_equal(source["episode"], target["episode"])
        and np.array_equal(source["step"], target["step"])
        and np.allclose(source["control"], target["control"], atol=1e-7)
    )
    source_state = source["state"].astype(np.float64)
    target_state = target["state"].astype(np.float64)
    initial = source["step"] == 0
    initial_gap = np.abs(source_state[initial] - target_state[initial]) if np.any(initial) else np.empty((0, 4))
    control = source["control"].astype(np.float64)
    variants = source["variant"] if "variant" in source.files else np.asarray([], dtype="U1")
    return {
        "samples": int(len(control)),
        "episodes": int(len(np.unique(source["episode"]))),
        "aligned_shapes": bool(aligned),
        "exact_control_pairing": exact_control,
        "state_fields": ["speed", "yaw_rate", "longitudinal_acceleration", "lateral_acceleration"],
        "uses_only_deployable_inputs": True,
        "initial_state_gap_mae": (
            initial_gap.mean(axis=0).tolist() if len(initial_gap) else []
        ),
        "control_min": control.min(axis=0).tolist(),
        "control_max": control.max(axis=0).tolist(),
        "variant_counts": {
            str(name): int(np.sum(variants == name)) for name in np.unique(variants)
        },
    }
