from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _interp_rows(speed: float, action: float, speeds: np.ndarray, actions: np.ndarray, values: np.ndarray) -> float:
    per_speed = np.asarray([np.interp(action, actions, row) for row in values], dtype=np.float64)
    return float(np.interp(speed, speeds, per_speed))


@dataclass(frozen=True)
class VehicleResponseAdapter:
    """Empirical source-control to target-control map learned at 20 Hz."""

    speeds: np.ndarray
    steer_actions: np.ndarray
    steer_map: np.ndarray
    longitudinal_actions: np.ndarray
    longitudinal_map: np.ndarray
    metadata: dict[str, Any]
    launch_steer_actions: np.ndarray | None = None
    launch_longitudinal_actions: np.ndarray | None = None
    launch_steer_map: np.ndarray | None = None
    launch_longitudinal_map: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.steer_map.shape != (len(self.speeds), len(self.steer_actions)):
            raise ValueError("steer_map shape does not match speeds and steer_actions")
        if self.longitudinal_map.shape != (
            len(self.speeds), len(self.longitudinal_actions),
        ):
            raise ValueError(
                "longitudinal_map shape does not match speeds and longitudinal_actions",
            )
        launch_values = (
            self.launch_steer_actions,
            self.launch_longitudinal_actions,
            self.launch_steer_map,
            self.launch_longitudinal_map,
        )
        if any(value is not None for value in launch_values) and not all(
            value is not None for value in launch_values
        ):
            raise ValueError("joint launch map must provide all four launch arrays")
        if all(value is not None for value in launch_values):
            expected = (
                len(self.launch_longitudinal_actions),
                len(self.launch_steer_actions),
            )
            if self.launch_steer_map.shape != expected:
                raise ValueError("launch_steer_map shape does not match launch action axes")
            if self.launch_longitudinal_map.shape != expected:
                raise ValueError(
                    "launch_longitudinal_map shape does not match launch action axes",
                )

    @classmethod
    def load(cls, path: str | Path) -> "VehicleResponseAdapter":
        payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        return cls(
            speeds=np.asarray(payload["speeds"], dtype=np.float64),
            steer_actions=np.asarray(payload["steer_actions"], dtype=np.float64),
            steer_map=np.asarray(payload["steer_map"], dtype=np.float64),
            longitudinal_actions=np.asarray(payload["longitudinal_actions"], dtype=np.float64),
            longitudinal_map=np.asarray(payload["longitudinal_map"], dtype=np.float64),
            metadata=dict(payload.get("metadata", {})),
            launch_steer_actions=(
                np.asarray(payload["launch_steer_actions"], dtype=np.float64)
                if "launch_steer_actions" in payload else None
            ),
            launch_longitudinal_actions=(
                np.asarray(payload["launch_longitudinal_actions"], dtype=np.float64)
                if "launch_longitudinal_actions" in payload else None
            ),
            launch_steer_map=(
                np.asarray(payload["launch_steer_map"], dtype=np.float64)
                if "launch_steer_map" in payload else None
            ),
            launch_longitudinal_map=(
                np.asarray(payload["launch_longitudinal_map"], dtype=np.float64)
                if "launch_longitudinal_map" in payload else None
            ),
        )

    @property
    def has_joint_launch_map(self) -> bool:
        return all(value is not None for value in (
            self.launch_steer_actions,
            self.launch_longitudinal_actions,
            self.launch_steer_map,
            self.launch_longitudinal_map,
        ))

    def joint_launch(self, source_steer: float, source_throttle: float) -> tuple[float, float]:
        if not self.has_joint_launch_map:
            return float(source_steer), float(source_throttle)
        steer = _interp_rows(
            float(source_throttle), float(source_steer),
            self.launch_longitudinal_actions, self.launch_steer_actions,
            self.launch_steer_map,
        )
        throttle = _interp_rows(
            float(source_throttle), float(source_steer),
            self.launch_longitudinal_actions, self.launch_steer_actions,
            self.launch_longitudinal_map,
        )
        return float(np.clip(steer, -1.0, 1.0)), float(np.clip(throttle, 0.0, 1.0))

    def steer(self, speed: float, source_steer: float) -> float:
        return float(
            np.clip(
                _interp_rows(
                    abs(float(speed)), float(source_steer), self.speeds,
                    self.steer_actions, self.steer_map,
                ),
                -1.0,
                1.0,
            )
        )

    def longitudinal(self, speed: float, throttle: float, brake: float) -> tuple[float, float]:
        source_action = float(throttle) if float(brake) <= 1e-6 else -float(brake)
        adapted = float(
            np.clip(
                _interp_rows(
                    abs(float(speed)), source_action, self.speeds,
                    self.longitudinal_actions, self.longitudinal_map,
                ),
                -1.0,
                1.0,
            )
        )
        if adapted >= 0.0:
            return adapted, 0.0
        return 0.0, -adapted
