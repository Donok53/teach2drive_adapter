from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FirstOrderYawModel:
    coefficients: np.ndarray

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "FirstOrderYawModel":
        coefficients = np.asarray(payload["coefficients"], dtype=np.float64)
        if coefficients.shape != (7,):
            raise ValueError("First-order yaw model requires seven coefficients")
        return cls(coefficients=coefficients)

    def steer_gain(
        self,
        speed: float,
        longitudinal_acceleration: float,
    ) -> float:
        c = self.coefficients
        return float(
            c[2]
            + c[3] * float(speed)
            + c[4] * float(speed) ** 2
            + c[5] * float(longitudinal_acceleration)
        )

    def predict(
        self,
        speed: float,
        yaw_rate: float,
        steer: float,
        longitudinal_acceleration: float,
        lateral_acceleration: float,
    ) -> float:
        c = self.coefficients
        return float(
            c[0]
            + c[1] * float(yaw_rate)
            + self.steer_gain(speed, longitudinal_acceleration) * float(steer)
            + c[6] * float(lateral_acceleration)
        )


class FirstOrderYawAdapter:
    """Causal inverse that makes target yaw response track a virtual source vehicle."""

    def __init__(
        self,
        checkpoint: str | Path,
        blend: float = 1.0,
        maximum_steer_delta: float = 0.06,
        virtual_source_anchor: float = 0.02,
        minimum_speed: float = 0.5,
        minimum_target_gain: float = 0.02,
    ) -> None:
        payload = json.loads(Path(checkpoint).expanduser().read_text(encoding="utf-8"))
        self.source = FirstOrderYawModel.from_payload(payload["source_model"])
        self.target = FirstOrderYawModel.from_payload(payload["target_model"])
        self.metadata = dict(payload.get("metadata", {}))
        self.source_uses_target_state = bool(
            self.metadata.get("source_uses_target_state", False),
        )
        self.minimum_abs_base_steer = max(
            float(self.metadata.get("minimum_abs_base_steer", 0.0)),
            0.0,
        )
        self.blend = float(np.clip(blend, 0.0, 1.0))
        self.maximum_steer_delta = max(float(maximum_steer_delta), 0.0)
        self.virtual_source_anchor = float(np.clip(virtual_source_anchor, 0.0, 1.0))
        self.minimum_speed = max(float(minimum_speed), 0.0)
        self.minimum_target_gain = max(float(minimum_target_gain), 1e-6)
        self.virtual_source_yaw_rate: float | None = None

    def reset(self) -> None:
        self.virtual_source_yaw_rate = None

    def adapt(
        self,
        speed: float,
        yaw_rate: float,
        base_steer: float,
        longitudinal_acceleration: float = 0.0,
        lateral_acceleration: float = 0.0,
    ) -> dict[str, float]:
        speed = abs(float(speed))
        yaw_rate = float(yaw_rate)
        base_steer = float(np.clip(base_steer, -1.0, 1.0))
        longitudinal_acceleration = float(longitudinal_acceleration)
        lateral_acceleration = float(lateral_acceleration)
        if self.virtual_source_yaw_rate is None:
            self.virtual_source_yaw_rate = yaw_rate
        source_yaw_rate = (
            yaw_rate if self.source_uses_target_state
            else self.virtual_source_yaw_rate
        )

        desired_next_yaw = self.source.predict(
            speed,
            source_yaw_rate,
            base_steer,
            longitudinal_acceleration,
            lateral_acceleration,
        )
        target_zero = self.target.predict(
            speed,
            yaw_rate,
            0.0,
            longitudinal_acceleration,
            lateral_acceleration,
        )
        target_gain = self.target.steer_gain(speed, longitudinal_acceleration)
        observable = (
            speed >= self.minimum_speed
            and abs(target_gain) >= self.minimum_target_gain
            and abs(base_steer) >= self.minimum_abs_base_steer
        )
        raw_target = (
            (desired_next_yaw - target_zero) / target_gain
            if observable else base_steer
        )
        raw_target = float(np.clip(raw_target, -1.0, 1.0))
        bounded_target = float(
            base_steer
            + np.clip(
                raw_target - base_steer,
                -self.maximum_steer_delta,
                self.maximum_steer_delta,
            )
        )
        applied = float(np.clip(
            base_steer + self.blend * (bounded_target - base_steer),
            -1.0,
            1.0,
        ))
        if observable:
            if self.source_uses_target_state:
                self.virtual_source_yaw_rate = yaw_rate
            else:
                self.virtual_source_yaw_rate = float(
                    (1.0 - self.virtual_source_anchor) * desired_next_yaw
                    + self.virtual_source_anchor * yaw_rate
                )
        else:
            self.virtual_source_yaw_rate = yaw_rate
        return {
            "base_steer": base_steer,
            "raw_target_steer": raw_target,
            "bounded_target_steer": bounded_target,
            "applied_steer": applied,
            "desired_next_yaw_rate": desired_next_yaw,
            "target_zero_yaw_rate": target_zero,
            "target_steer_gain": target_gain,
            "virtual_source_yaw_rate": float(self.virtual_source_yaw_rate),
            "source_uses_target_state": float(self.source_uses_target_state),
            "observable": float(observable),
            "minimum_abs_base_steer": self.minimum_abs_base_steer,
        }
