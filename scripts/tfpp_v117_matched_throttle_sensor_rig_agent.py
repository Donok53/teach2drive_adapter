#!/usr/bin/env python3
"""TF++ with a matched-state, confidence-gated signed longitudinal adapter."""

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
    return "V117MatchedThrottleSensorRigAgent"


class V117MatchedThrottleSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        adapter_root = Path(os.environ.get("ADAPTER_ROOT", Path(__file__).resolve().parents[1]))
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.direct_throttle_inverse import DirectThrottleInverse

        checkpoint = Path(os.environ["TFPP_PAIRED_DYNAMICS_CHECKPOINT"]).expanduser()
        self._direct = DirectThrottleInverse(checkpoint, self.device)
        self._blend = float(os.environ.get("TFPP_PAIRED_DYNAMICS_BLEND", "1.0"))
        self._control_steps = 0
        self._yaw_rate = 0.0
        self._acceleration = [0.0, 0.0, 0.0]
        self._trace_step = 0
        trace_path = Path(os.environ["TFPP_PAIRED_DYNAMICS_TRACE"]).expanduser()
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._trace = trace_path.open("a", encoding="utf-8", buffering=1)
        self._patch_controller()
        print(
            f"[V117MatchedThrottle] checkpoint={checkpoint} ensemble={len(self._direct.models)} "
            f"std_max={self._direct.maximum_ensemble_std:.6f} "
            f"distance_max={self._direct.maximum_distance:.6f} blend={self._blend}",
            flush=True,
        )

    def _patch_controller(self):
        original = self.nets[0].control_pid_direct

        def adapted_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            steer, throttle, brake = original(
                pred_checkpoints, pred_target_speed, speed, *args, **kwargs
            )
            speed_value = (
                float(speed.detach().reshape(-1)[0].item())
                if torch.is_tensor(speed)
                else float(np.asarray(speed).reshape(-1)[0])
            )
            full_state = np.asarray(
                [
                    speed_value,
                    self._yaw_rate,
                    float(self._acceleration[0]),
                    float(self._acceleration[1]),
                ],
                dtype=np.float32,
            )
            state = full_state[: self._direct.state_dim]
            base = np.asarray([float(steer), float(throttle), float(brake)], dtype=np.float32)
            warmup = self._control_steps < self._direct.history
            if warmup or float(brake) >= 0.5:
                result = {
                    "delta": 0.0,
                    "ensemble_std": 0.0,
                    "distance": 0.0,
                    "confident": False,
                }
                gate_reason = "warmup" if warmup else "brake"
                applied = base.copy()
            else:
                result = self._direct.predict(state, base)
                applied = base.copy()
                if result["confident"]:
                    base_actuation = float(throttle) - float(brake)
                    proposed_actuation = float(
                        np.clip(
                            base_actuation + self._blend * float(result["delta"]),
                            -1.0,
                            1.0,
                        )
                    )
                    applied[1] = max(proposed_actuation, 0.0)
                    applied[2] = max(-proposed_actuation, 0.0)
                    gate_reason = "confident"
                else:
                    gate_reason = (
                        "ensemble_disagreement"
                        if float(result["ensemble_std"]) > self._direct.maximum_ensemble_std
                        else "out_of_distribution"
                    )
            self._direct.update(state, applied)
            self._trace.write(
                json.dumps(
                    {
                        "step": self._trace_step,
                        "adapter_version": "v117_matched_throttle",
                        "warmup": warmup,
                        "gate_reason": gate_reason,
                        "blend": self._blend,
                        **result,
                        "speed": speed_value,
                        "yaw_rate": self._yaw_rate,
                        "acceleration": self._acceleration,
                        "base_steer": float(base[0]),
                        "base_throttle": float(base[1]),
                        "base_brake": float(base[2]),
                        "base_actuation": float(base[1] - base[2]),
                        "adapted_steer": float(applied[0]),
                        "adapted_throttle": float(applied[1]),
                        "adapted_brake": float(applied[2]),
                        "adapted_actuation": float(applied[1] - applied[2]),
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
