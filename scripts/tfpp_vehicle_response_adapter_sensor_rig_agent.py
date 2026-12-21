#!/usr/bin/env python3
"""TF++ with a learned Lincoln-response to Tesla-control interface."""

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
    return "VehicleResponseAdapterSensorRigAgent"


class VehicleResponseAdapterSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        adapter_root = Path(os.environ.get("ADAPTER_ROOT", Path(__file__).resolve().parents[1])).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.vehicle_response_adapter import VehicleResponseAdapter

        checkpoint = Path(os.environ["TFPP_VEHICLE_RESPONSE_ADAPTER"]).expanduser()
        self._response_adapter = VehicleResponseAdapter.load(checkpoint)
        self._response_blend = float(os.environ.get("TFPP_VEHICLE_RESPONSE_BLEND", "1.0"))
        self._longitudinal_blend = float(os.environ.get(
            "TFPP_VEHICLE_RESPONSE_LONGITUDINAL_BLEND", str(self._response_blend),
        ))
        maximum_delta = os.environ.get("TFPP_VEHICLE_RESPONSE_MAX_LONGITUDINAL_DELTA", "")
        self._maximum_longitudinal_delta = (
            float(maximum_delta) if maximum_delta.strip() else None
        )
        maximum_steer_delta = os.environ.get("TFPP_VEHICLE_RESPONSE_MAX_STEER_DELTA", "")
        self._maximum_steer_delta = (
            float(maximum_steer_delta) if maximum_steer_delta.strip() else None
        )
        self._adapt_longitudinal = os.environ.get("TFPP_VEHICLE_RESPONSE_LONGITUDINAL", "0") == "1"
        self._trace_file = None
        trace_path = os.environ.get("TFPP_VEHICLE_RESPONSE_TRACE", "")
        if trace_path:
            trace = Path(trace_path).expanduser()
            trace.parent.mkdir(parents=True, exist_ok=True)
            self._trace_file = trace.open("a", encoding="utf-8", buffering=1)
        self._trace_step = 0
        self._response_yaw_rate = 0.0
        self._response_acceleration = [0.0, 0.0, 0.0]
        self._response_gps = [0.0, 0.0, 0.0]
        self._response_compass = 0.0
        self._patch_controller()
        print(
            f"[VehicleResponseAdapter] checkpoint={checkpoint} blend={self._response_blend:.3f} "
            f"longitudinal={int(self._adapt_longitudinal)} "
            f"max_longitudinal_delta={self._maximum_longitudinal_delta} "
            f"max_steer_delta={self._maximum_steer_delta}",
            flush=True,
        )

    def _patch_controller(self) -> None:
        original = self.nets[0].control_pid_direct

        def adapted_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            steer, throttle, brake = original(pred_checkpoints, pred_target_speed, speed, *args, **kwargs)
            speed_value = float(speed.detach().reshape(-1)[0].item()) if torch.is_tensor(speed) else float(np.asarray(speed).reshape(-1)[0])
            target_speed_value = float(
                pred_target_speed.detach().reshape(-1)[0].item()
                if torch.is_tensor(pred_target_speed)
                else np.asarray(pred_target_speed).reshape(-1)[0]
            )
            target_steer = self._response_adapter.steer(speed_value, float(steer))
            adapted_throttle, adapted_brake = float(throttle), float(brake)
            target_throttle, target_brake = float(throttle), float(brake)
            if self._adapt_longitudinal:
                if float(brake) < 0.5:
                    target_throttle, _ = self._response_adapter.longitudinal(speed_value, float(throttle), 0.0)
                    target_throttle = max(float(target_throttle), 0.0)
                    if self._response_adapter.has_joint_launch_map:
                        launch_speed = float(
                            self._response_adapter.metadata.get("joint_launch_speed_mps", 1.0)
                        )
                        launch_weight = float(np.clip(1.0 - speed_value / max(launch_speed, 1e-6), 0.0, 1.0))
                        launch_steer, launch_throttle = self._response_adapter.joint_launch(
                            float(steer), float(throttle),
                        )
                        target_steer = float(
                            target_steer + launch_weight * (launch_steer - target_steer)
                        )
                        target_throttle = float(
                            target_throttle + launch_weight * (launch_throttle - target_throttle)
                        )
                    target_brake = 0.0
                    adapted_throttle = float(np.clip(
                        float(throttle) + self._longitudinal_blend * (target_throttle - float(throttle)),
                        0.0, 1.0,
                    ))
                    if self._maximum_longitudinal_delta is not None:
                        delta = float(np.clip(
                            adapted_throttle - float(throttle),
                            -self._maximum_longitudinal_delta,
                            self._maximum_longitudinal_delta,
                        ))
                        adapted_throttle = float(np.clip(
                            float(throttle) + delta, 0.0, 1.0,
                        ))
                    adapted_brake = 0.0
                else:
                    target_throttle, target_brake = 0.0, float(brake)
                    adapted_throttle, adapted_brake = 0.0, float(brake)
            adapted_steer = float(np.clip(
                float(steer) + self._response_blend * (target_steer - float(steer)), -1.0, 1.0,
            ))
            if self._maximum_steer_delta is not None:
                steer_delta = float(np.clip(
                    adapted_steer - float(steer),
                    -self._maximum_steer_delta,
                    self._maximum_steer_delta,
                ))
                adapted_steer = float(np.clip(float(steer) + steer_delta, -1.0, 1.0))
            if self._trace_file is not None:
                self._trace_file.write(json.dumps({
                    "step": self._trace_step,
                    "speed": speed_value,
                    "target_speed": target_speed_value,
                    "yaw_rate": self._response_yaw_rate,
                    "acceleration": self._response_acceleration,
                    "gps": self._response_gps,
                    "compass": self._response_compass,
                    "base_steer": float(steer),
                    "target_steer": target_steer,
                    "adapted_steer": adapted_steer,
                    "base_throttle": float(throttle),
                    "base_brake": float(brake),
                    "target_throttle": target_throttle,
                    "target_brake": target_brake,
                    "adapted_throttle": adapted_throttle,
                    "adapted_brake": adapted_brake,
                    "blend": self._response_blend,
                    "longitudinal_blend": self._longitudinal_blend,
                    "maximum_longitudinal_delta": self._maximum_longitudinal_delta,
                    "maximum_steer_delta": self._maximum_steer_delta,
                }, sort_keys=True) + "\n")
                self._trace_step += 1
            return adapted_steer, adapted_throttle, bool(adapted_brake >= 0.5)

        self.nets[0].control_pid_direct = adapted_control

    def run_step(self, input_data, timestamp, sensors=None):
        imu = input_data.get("imu") if input_data is not None else None
        if imu is not None:
            values = np.asarray(imu[1], dtype=np.float64).reshape(-1)
            if values.size >= 6:
                self._response_acceleration = values[:3].tolist()
                self._response_yaw_rate = float(values[5])
                if values.size >= 7 and np.isfinite(values[-1]):
                    self._response_compass = float(values[-1])
        gps = input_data.get("gps") if input_data is not None else None
        if gps is not None:
            values = np.asarray(gps[1], dtype=np.float64).reshape(-1)
            if values.size >= 2:
                self._response_gps = values[:3].tolist() if values.size >= 3 else [float(values[0]), float(values[1]), 0.0]
        return super().run_step(input_data, timestamp, sensors=sensors)

    def destroy(self, results=None):
        try:
            if self._trace_file is not None:
                self._trace_file.close()
                self._trace_file = None
        finally:
            return super().destroy(results=results)
