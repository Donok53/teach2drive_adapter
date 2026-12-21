#!/usr/bin/env python3
"""TF++ with canonical desired motion and Tesla forward-model MPC."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from tfpp_sensor_rig_agent import SensorRigAgent  # noqa: E402


def get_entry_point() -> str:
    return "V118CanonicalForwardSensorRigAgent"


def _scalar(value) -> float:
    if torch.is_tensor(value):
        return float(value.detach().reshape(-1)[0].item())
    return float(np.asarray(value).reshape(-1)[0])


class V118CanonicalForwardSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        adapter_root = Path(os.environ.get("ADAPTER_ROOT", Path(__file__).resolve().parents[1]))
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.canonical_forward_adapter_v118 import CanonicalForwardAdapter

        checkpoint = Path(os.environ["TFPP_PAIRED_DYNAMICS_CHECKPOINT"]).expanduser()
        self._adapter = CanonicalForwardAdapter(checkpoint, self.device)
        self._blend = float(os.environ.get("TFPP_PAIRED_DYNAMICS_BLEND", "0.4"))
        self._grid_size = int(os.environ.get("TFPP_PAIRED_DYNAMICS_GRID_SIZE", "81"))
        self._regularization = float(
            os.environ.get("TFPP_PAIRED_DYNAMICS_REGULARIZATION", "0.02")
        )
        self._control_steps = 0
        self._trace_step = 0
        self._yaw_rate = 0.0
        self._acceleration = [0.0, 0.0, 0.0]
        self._previous_actuation = 0.0
        self._mode = "coast"
        self._brake_request_ticks = 0
        self._brake_release_ticks = 0
        trace_path = Path(os.environ["TFPP_PAIRED_DYNAMICS_TRACE"]).expanduser()
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._trace = trace_path.open("a", encoding="utf-8", buffering=1)
        self._patch_controller()
        print(
            f"[V118CanonicalForward] checkpoint={checkpoint} horizon={self._adapter.horizon} "
            f"ensemble=({len(self._adapter.source.models)},{len(self._adapter.target.models)}) "
            f"blend={self._blend} grid={self._grid_size} regularization={self._regularization}",
            flush=True,
        )

    def _protected_actuation(
        self,
        proposed: float,
        base_actuation: float,
        speed: float,
        target_speed: float,
        desired_response: float,
        base_throttle: float,
    ) -> tuple[float, str]:
        protection = "none"
        if speed < 0.75 and target_speed > speed + 0.25:
            self._mode = "throttle"
            self._brake_request_ticks = 0
            self._brake_release_ticks = 0
            proposed = max(proposed, min(max(base_actuation, 0.0), 0.25))
            return max(proposed, 0.0), "low_speed_launch"

        brake_request = (
            proposed < -0.01
            and speed > 1.0
            and target_speed < speed - 0.35
            and desired_response < -0.03
            and base_throttle < 0.05
        )
        if self._mode != "brake":
            self._brake_request_ticks = self._brake_request_ticks + 1 if brake_request else 0
            if proposed < 0.0 and self._brake_request_ticks < 4:
                proposed = 0.0
                protection = "brake_hysteresis"
            elif self._brake_request_ticks >= 4:
                self._mode = "brake"
                self._brake_release_ticks = 0
        else:
            release = speed < 0.75 or target_speed > speed + 0.15 or proposed > 0.03
            self._brake_release_ticks = self._brake_release_ticks + 1 if release else 0
            if self._brake_release_ticks >= 2:
                self._mode = "coast"
                self._brake_request_ticks = 0
                proposed = max(proposed, 0.0)
                protection = "brake_release"
            elif not brake_request:
                proposed = min(proposed, 0.0)

        if proposed > 0.03 and self._mode != "brake":
            self._mode = "throttle"
        elif abs(proposed) <= 0.03 and self._mode != "brake":
            self._mode = "coast"
        return proposed, protection

    def _patch_controller(self):
        original = self.nets[0].control_pid_direct

        def adapted_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            steer, throttle, brake = original(
                pred_checkpoints, pred_target_speed, speed, *args, **kwargs
            )
            speed_value = _scalar(speed)
            target_speed_value = _scalar(pred_target_speed)
            state = np.asarray(
                [speed_value, self._yaw_rate, float(self._acceleration[0])],
                dtype=np.float32,
            )
            base = np.asarray([float(steer), float(throttle), float(brake)], dtype=np.float32)
            base_actuation = float(base[1] - base[2])
            warmup = self._control_steps < self._adapter.history
            emergency_brake = float(brake) >= 0.5
            result: dict[str, float | bool | str]
            protection = "none"
            if warmup or emergency_brake:
                result = {
                    "confident": False,
                    "gate_reason": "warmup" if warmup else "base_brake",
                    "desired_response": 0.0,
                    "canonical_target_speed": target_speed_value,
                    "speed_error": target_speed_value - speed_value,
                    "optimum_actuation": base_actuation,
                }
                applied = base.copy()
                if emergency_brake:
                    self._mode = "brake"
                    self._brake_request_ticks = 0
                    self._brake_release_ticks = 0
            else:
                result = self._adapter.solve(
                    state,
                    base,
                    target_speed_value,
                    self._previous_actuation,
                    grid_size=self._grid_size,
                    regularization=self._regularization,
                )
                applied = base.copy()
                if bool(result["confident"]) and self._blend > 0.0:
                    optimum = float(result["optimum_actuation"])
                    target_actuation = base_actuation + self._blend * (
                        optimum - base_actuation
                    )
                    target_actuation, protection = self._protected_actuation(
                        target_actuation,
                        base_actuation,
                        speed_value,
                        target_speed_value,
                        float(result["desired_response"]),
                        float(base[1]),
                    )
                    maximum_applied_correction = (
                        self._blend * self._adapter.maximum_correction
                    )
                    target_actuation = float(
                        np.clip(
                            target_actuation,
                            base_actuation - maximum_applied_correction,
                            base_actuation + maximum_applied_correction,
                        )
                    )
                    # Absolute receding-horizon command with a per-tick slew
                    # limit. It does not accumulate the horizon correction.
                    lower = self._previous_actuation - 0.10
                    upper = self._previous_actuation + 0.12
                    applied_actuation = float(np.clip(target_actuation, lower, upper))
                    # A limiter anchored only to the previous tick can retain
                    # braking after native brake release or retain throttle
                    # after the native command falls.  The current native and
                    # MPC actions form a hard envelope; slew limiting is only
                    # meaningful inside it.
                    applied_actuation = float(
                        np.clip(
                            applied_actuation,
                            min(base_actuation, target_actuation),
                            max(base_actuation, target_actuation),
                        )
                    )
                    if protection == "low_speed_launch":
                        applied_actuation = max(
                            applied_actuation,
                            min(max(base_actuation, 0.0), 0.25),
                        )
                    applied[1] = max(applied_actuation, 0.0)
                    applied[2] = max(-applied_actuation, 0.0)
                else:
                    applied = base.copy()
            self._previous_actuation = float(applied[1] - applied[2])
            self._adapter.update(applied)
            self._trace.write(
                json.dumps(
                    {
                        "step": self._trace_step,
                        "adapter_version": "v118_canonical_forward",
                        "warmup": warmup,
                        "blend": self._blend,
                        "control_mode": self._mode,
                        "protection": protection,
                        **result,
                        "speed": speed_value,
                        "target_speed": target_speed_value,
                        "yaw_rate": self._yaw_rate,
                        "longitudinal_acceleration": float(self._acceleration[0]),
                        "base_steer": float(base[0]),
                        "base_throttle": float(base[1]),
                        "base_brake": float(base[2]),
                        "base_actuation": base_actuation,
                        "adapted_steer": float(applied[0]),
                        "adapted_throttle": float(applied[1]),
                        "adapted_brake": float(applied[2]),
                        "adapted_actuation": self._previous_actuation,
                        "applied_correction": self._previous_actuation - base_actuation,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            self._trace_step += 1
            self._control_steps += 1
            return float(applied[0]), float(applied[1]), float(applied[2])

        self.nets[0].control_pid_direct = adapted_control

    def run_step(self, input_data, timestamp, sensors=None):
        imu = input_data.get("imu") if input_data is not None else None
        if imu is not None:
            values = np.asarray(imu[1], dtype=np.float64).reshape(-1)
            if values.size >= 6:
                self._acceleration = values[:3].tolist()
                self._yaw_rate = float(values[5])
        return super().run_step(input_data, timestamp, sensors=sensors)

    def destroy(self, results=None):
        try:
            if self._trace is not None:
                self._trace.close()
                self._trace = None
        finally:
            return super().destroy(results=results)
