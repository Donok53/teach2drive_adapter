#!/usr/bin/env python3
"""TF++ with a directly trained causal Lincoln-to-Tesla vehicle adapter."""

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
    return "CausalVehicleAdapterSensorRigAgent"


class CausalVehicleAdapterSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        adapter_root = Path(
            os.environ.get("ADAPTER_ROOT", Path(__file__).resolve().parents[1]),
        ).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.causal_vehicle_adapter import CausalVehicleAdapter
        from teach2drive_adapter.vehicle_response_adapter import VehicleResponseAdapter

        static_checkpoint = Path(os.environ["TFPP_VEHICLE_RESPONSE_ADAPTER"]).expanduser()
        causal_value = os.environ.get(
            "TFPP_CAUSAL_VEHICLE_ADAPTER",
            os.environ.get("TFPP_PAIRED_DYNAMICS_CHECKPOINT", ""),
        )
        if not causal_value:
            raise ValueError("Set TFPP_CAUSAL_VEHICLE_ADAPTER or TFPP_PAIRED_DYNAMICS_CHECKPOINT")
        causal_checkpoint = Path(causal_value).expanduser()
        static_adapter = VehicleResponseAdapter.load(static_checkpoint)
        self._causal_adapter = CausalVehicleAdapter(
            causal_checkpoint, static_adapter, self.device,
        )
        self._causal_blend = float(os.environ.get(
            "TFPP_CAUSAL_VEHICLE_BLEND",
            os.environ.get("TFPP_PAIRED_DYNAMICS_BLEND", "1.0"),
        ))
        self._causal_yaw_rate = 0.0
        self._causal_acceleration = [0.0, 0.0, 0.0]
        self._causal_trace_step = 0
        self._causal_trace = None
        trace_path = os.environ.get(
            "TFPP_CAUSAL_VEHICLE_TRACE",
            os.environ.get("TFPP_PAIRED_DYNAMICS_TRACE", ""),
        )
        if trace_path:
            path = Path(trace_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._causal_trace = path.open("a", encoding="utf-8", buffering=1)
        self._patch_controller()
        print(
            f"[CausalVehicleAdapter] checkpoint={causal_checkpoint} "
            f"static_prior={static_checkpoint} blend={self._causal_blend:.3f}",
            flush=True,
        )

    def _patch_controller(self) -> None:
        original = self.nets[0].control_pid_direct

        def adapted_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            steer, throttle, brake = original(
                pred_checkpoints, pred_target_speed, speed, *args, **kwargs,
            )
            speed_value = float(
                speed.detach().reshape(-1)[0].item()
                if torch.is_tensor(speed) else np.asarray(speed).reshape(-1)[0]
            )
            result = self._causal_adapter.adapt(
                speed=speed_value,
                yaw_rate=self._causal_yaw_rate,
                longitudinal_acceleration=float(self._causal_acceleration[0]),
                lateral_acceleration=float(self._causal_acceleration[1]),
                steer=float(steer),
                throttle=float(throttle),
                brake=float(brake),
                blend=self._causal_blend,
            )
            adapted_steer, adapted_throttle, adapted_brake = result["applied_action"]
            if self._causal_trace is not None:
                result.update({
                    "step": self._causal_trace_step,
                    "speed": speed_value,
                    "yaw_rate": self._causal_yaw_rate,
                    "acceleration": self._causal_acceleration,
                    "blend": self._causal_blend,
                })
                self._causal_trace.write(json.dumps(result, sort_keys=True) + "\n")
                self._causal_trace_step += 1
            return float(adapted_steer), float(adapted_throttle), bool(adapted_brake >= 0.5)

        self.nets[0].control_pid_direct = adapted_control

    def run_step(self, input_data, timestamp, sensors=None):
        imu = input_data.get("imu") if input_data is not None else None
        if imu is not None:
            values = np.asarray(imu[1], dtype=np.float64).reshape(-1)
            if values.size >= 6:
                self._causal_acceleration = values[:3].tolist()
                self._causal_yaw_rate = float(values[5])
        return super().run_step(input_data, timestamp, sensors=sensors)

    def destroy(self, results=None):
        try:
            if self._causal_trace is not None:
                self._causal_trace.close()
                self._causal_trace = None
        finally:
            return super().destroy(results=results)
