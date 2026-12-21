#!/usr/bin/env python3
"""V114 causal ablation agent with runtime-history and component isolation."""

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

from tfpp_paired_vehicle_dynamics_sensor_rig_agent import (  # noqa: E402
    PairedVehicleDynamicsSensorRigAgent,
)


def get_entry_point() -> str:
    return "V114CausalAblationSensorRigAgent"


class V114CausalAblationSensorRigAgent(PairedVehicleDynamicsSensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        self._v114_mode = os.environ.get("TFPP_V114_ABLATION_MODE", "both")
        if self._v114_mode not in {"none", "both", "steer_only", "throttle_only"}:
            raise ValueError(f"unknown TFPP_V114_ABLATION_MODE={self._v114_mode}")
        self._v114_warmup_ticks = max(int(os.environ.get("TFPP_V114_HISTORY_WARMUP_TICKS", "12")), 0)
        self._v114_control_steps = 0
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        print(
            f"[V114Ablation] mode={self._v114_mode} warmup_ticks={self._v114_warmup_ticks}",
            flush=True,
        )

    def _append_actual_history(self, state: np.ndarray, base: np.ndarray) -> None:
        adapter = self._paired_adapter
        adapter.source_history.append(base.copy())
        adapter.target_history.append(base.copy())
        if adapter.state_history_length:
            adapter.state_history.append(state.copy())

    def _replace_target_history(self, applied: np.ndarray) -> None:
        history = self._paired_adapter.target_history
        if history:
            history.pop()
        history.append(applied.copy())

    def _patch_controller(self):
        original = self.nets[0].control_pid_direct

        def adapted_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            steer, throttle, brake = original(
                pred_checkpoints, pred_target_speed, speed, *args, **kwargs,
            )
            speed_value = (
                float(speed.detach().reshape(-1)[0].item())
                if torch.is_tensor(speed)
                else float(np.asarray(speed).reshape(-1)[0])
            )
            state_values = np.asarray([
                speed_value,
                float(self._paired_yaw_rate),
                float(self._paired_acceleration[0]),
                float(self._paired_acceleration[1]),
            ], dtype=np.float32)
            state = state_values[:self._paired_adapter.state_dim]
            base = np.asarray([float(steer), float(throttle), float(brake)], dtype=np.float32)
            warmup = self._v114_control_steps < self._v114_warmup_ticks

            if self._v114_mode == "none" or warmup:
                self._append_actual_history(state, base)
                applied = base.copy()
                result = {
                    "candidate_count": 0,
                    "objective": None,
                    "warmup": bool(warmup),
                }
            else:
                result = self._paired_adapter.adapt(
                    speed_value,
                    self._paired_yaw_rate,
                    float(steer),
                    float(throttle),
                    float(brake),
                    self._paired_blend,
                    longitudinal_acceleration=float(self._paired_acceleration[0]),
                    lateral_acceleration=float(self._paired_acceleration[1]),
                )
                proposed = np.asarray([
                    result["applied_steer"],
                    result["applied_throttle"],
                    result["applied_brake"],
                ], dtype=np.float32)
                if self._v114_mode == "steer_only":
                    applied = np.asarray([proposed[0], base[1], base[2]], dtype=np.float32)
                elif self._v114_mode == "throttle_only":
                    applied = np.asarray([base[0], proposed[1], base[2]], dtype=np.float32)
                else:
                    applied = proposed
                if applied[2] >= 0.5:
                    applied[1] = 0.0
                # PairedVehicleDynamicsAdapter records its proposed target
                # action. Replace it with the action actually sent to the car.
                self._replace_target_history(applied)
                result["warmup"] = False

            result.update({
                "step": self._paired_trace_step,
                "ablation_mode": self._v114_mode,
                "history_ready": not warmup,
                "speed": speed_value,
                "yaw_rate": self._paired_yaw_rate,
                "acceleration": self._paired_acceleration,
                "gps": self._paired_gps,
                "compass": self._paired_compass,
                "base_steer": float(base[0]),
                "base_throttle": float(base[1]),
                "base_brake": float(base[2]),
                "adapted_steer": float(applied[0]),
                "adapted_throttle": float(applied[1]),
                "adapted_brake": float(applied[2]),
                "blend": self._paired_blend,
            })
            if self._paired_trace is not None:
                self._paired_trace.write(json.dumps(result, sort_keys=True) + "\n")
                self._paired_trace_step += 1
            self._v114_control_steps += 1
            return float(applied[0]), float(applied[1]), bool(applied[2] >= 0.5)

        self.nets[0].control_pid_direct = adapted_control
