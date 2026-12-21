#!/usr/bin/env python3
"""TF++ with a physical-state-only direct Lincoln-to-Tesla action adapter."""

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
    return "V124DirectVehicleSensorRigAgent"


class V124DirectVehicleSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(
            path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager,
        )
        adapter_root = Path(
            os.environ.get("ADAPTER_ROOT", Path(__file__).resolve().parents[1]),
        ).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.direct_vehicle_inverse_v124 import DirectVehicleInverseV124

        checkpoint = Path(os.environ["TFPP_DIRECT_VEHICLE_CHECKPOINT"]).expanduser()
        self._direct = DirectVehicleInverseV124(checkpoint, self.device)
        self._blend = float(os.environ.get("TFPP_DIRECT_VEHICLE_BLEND", "1.0"))
        self._steer_blend = float(os.environ.get(
            "TFPP_DIRECT_VEHICLE_STEER_BLEND", str(self._blend),
        ))
        self._throttle_blend = float(os.environ.get(
            "TFPP_DIRECT_VEHICLE_THROTTLE_BLEND", str(self._blend),
        ))
        self._warmup = int(os.environ.get("TFPP_DIRECT_VEHICLE_WARMUP", "12"))
        self._enable_steer = os.environ.get("TFPP_DIRECT_VEHICLE_ENABLE_STEER", "1") == "1"
        self._enable_throttle = os.environ.get("TFPP_DIRECT_VEHICLE_ENABLE_THROTTLE", "1") == "1"
        self._yaw_rate = 0.0
        self._acceleration = [0.0, 0.0, 0.0]
        self._trace_step = 0
        trace_path = Path(os.environ["TFPP_DIRECT_VEHICLE_TRACE"]).expanduser()
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._trace = trace_path.open("a", encoding="utf-8", buffering=1)
        self._patch_controller()
        print(
            f"[V124DirectVehicle] checkpoint={checkpoint} "
            f"steer_blend={self._steer_blend} throttle_blend={self._throttle_blend} "
            f"features={len(self._direct.feature_names)} physical_only=1 "
            f"runtime_search=0 steer={int(self._enable_steer)} "
            f"throttle={int(self._enable_throttle)}",
            flush=True,
        )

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
            state = np.asarray([
                speed_value,
                self._yaw_rate,
                float(self._acceleration[0]),
                float(self._acceleration[1]),
            ], dtype=np.float32)
            base = np.asarray(
                [float(steer), float(throttle), float(brake)], dtype=np.float32,
            )
            result = self._direct.adapt(
                state, base, blend=self._blend, warmup_steps=self._warmup,
                steer_blend=self._steer_blend,
                throttle_blend=self._throttle_blend,
                enable_steer=self._enable_steer,
                enable_throttle=self._enable_throttle,
            )
            applied = result["applied_action"]
            result.update({
                "step": self._trace_step,
                "adapter_version": "v124_direct_vehicle",
                "physical_state": state.tolist(),
                "blend": self._blend,
                "steer_blend": self._steer_blend,
                "throttle_blend": self._throttle_blend,
            })
            self._trace.write(json.dumps(result, sort_keys=True) + "\n")
            self._trace_step += 1
            return float(applied[0]), float(applied[1]), bool(float(applied[2]) >= 0.5)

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
