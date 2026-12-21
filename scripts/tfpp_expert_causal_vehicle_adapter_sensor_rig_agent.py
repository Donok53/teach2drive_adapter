#!/usr/bin/env python3
"""TF++ with a causal residual trained on canonical Tesla expert controls."""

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
    return "ExpertCausalVehicleAdapterSensorRigAgent"


class ExpertCausalVehicleAdapterSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        adapter_root = Path(os.environ.get("ADAPTER_ROOT", Path(__file__).resolve().parents[1])).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.expert_causal_vehicle_adapter import ExpertCausalVehicleAdapter
        from teach2drive_adapter.vehicle_response_adapter import VehicleResponseAdapter

        static_adapter_path = os.environ.get("TFPP_VEHICLE_RESPONSE_ADAPTER", "")
        static_adapter = (
            VehicleResponseAdapter.load(Path(static_adapter_path).expanduser())
            if static_adapter_path
            else None
        )
        checkpoint_value = os.environ.get(
            "TFPP_EXPERT_CAUSAL_ADAPTER",
            os.environ.get("TFPP_PAIRED_DYNAMICS_CHECKPOINT", ""),
        )
        if not checkpoint_value:
            raise ValueError("Set TFPP_EXPERT_CAUSAL_ADAPTER or TFPP_PAIRED_DYNAMICS_CHECKPOINT")
        checkpoint = Path(checkpoint_value).expanduser()
        self._expert_causal_adapter = ExpertCausalVehicleAdapter(checkpoint, static_adapter, self.device)
        self._expert_causal_blend = float(os.environ.get(
            "TFPP_EXPERT_CAUSAL_BLEND",
            os.environ.get("TFPP_PAIRED_DYNAMICS_BLEND", "1.0"),
        ))
        self._expert_causal_blend_anchor = os.environ.get(
            "TFPP_EXPERT_CAUSAL_BLEND_ANCHOR", "prior",
        ).strip().lower()
        if self._expert_causal_blend_anchor not in {"prior", "base"}:
            raise ValueError(
                "TFPP_EXPERT_CAUSAL_BLEND_ANCHOR must be prior or base",
            )
        throttle_checkpoint_value = os.environ.get(
            "TFPP_EXPERT_CAUSAL_THROTTLE_ADAPTER", "",
        )
        self._expert_causal_throttle_adapter = None
        self._expert_causal_throttle_blend = 0.0
        if throttle_checkpoint_value:
            throttle_checkpoint = Path(throttle_checkpoint_value).expanduser()
            self._expert_causal_throttle_adapter = ExpertCausalVehicleAdapter(
                throttle_checkpoint, static_adapter, self.device,
            )
            self._expert_causal_throttle_blend = float(os.environ.get(
                "TFPP_EXPERT_CAUSAL_THROTTLE_BLEND", "1.0",
            ))
        self._expert_causal_acceleration = 0.0
        self._expert_causal_acceleration_source = os.environ.get(
            "TFPP_EXPERT_CAUSAL_ACCELERATION_SOURCE", "imu",
        ).strip().lower()
        if self._expert_causal_acceleration_source not in {"imu", "speed_derivative"}:
            raise ValueError(
                "TFPP_EXPERT_CAUSAL_ACCELERATION_SOURCE must be imu or speed_derivative",
            )
        self._expert_causal_previous_speed = None
        self._expert_causal_yaw_rate = 0.0
        self._expert_causal_gps = [0.0, 0.0, 0.0]
        self._expert_causal_compass = 0.0
        self._expert_causal_dt = 0.05
        self._expert_causal_step = 0
        self._expert_causal_trace = None
        trace_path = os.environ.get(
            "TFPP_EXPERT_CAUSAL_TRACE",
            os.environ.get("TFPP_PAIRED_DYNAMICS_TRACE", ""),
        )
        if trace_path:
            path = Path(trace_path).expanduser(); path.parent.mkdir(parents=True, exist_ok=True)
            self._expert_causal_trace = path.open("a", encoding="utf-8", buffering=1)
        self._patch_controller()
        print(
            "[ExpertCausalVehicleAdapter] "
            f"checkpoint={checkpoint} blend={self._expert_causal_blend:.3f} "
            f"blend_anchor={self._expert_causal_blend_anchor} "
            f"acceleration_source={self._expert_causal_acceleration_source}",
            flush=True,
        )
        if self._expert_causal_throttle_adapter is not None:
            print(
                "[ExpertCausalVehicleAdapter] "
                f"throttle_checkpoint={throttle_checkpoint} "
                f"throttle_blend={self._expert_causal_throttle_blend:.3f}",
                flush=True,
            )

    def _patch_controller(self) -> None:
        original = self.nets[0].control_pid_direct

        def adapted_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            steer, throttle, brake = original(pred_checkpoints, pred_target_speed, speed, *args, **kwargs)
            speed_value = float(
                speed.detach().reshape(-1)[0].item()
                if torch.is_tensor(speed) else np.asarray(speed).reshape(-1)[0]
            )
            if self._expert_causal_acceleration_source == "speed_derivative":
                absolute_speed = abs(speed_value)
                acceleration_value = (
                    0.0
                    if self._expert_causal_previous_speed is None
                    else (absolute_speed - self._expert_causal_previous_speed) / self._expert_causal_dt
                )
                self._expert_causal_previous_speed = absolute_speed
            else:
                acceleration_value = self._expert_causal_acceleration
            result = self._expert_causal_adapter.adapt(
                speed=speed_value,
                longitudinal_acceleration=acceleration_value,
                steer=float(steer), throttle=float(throttle), brake=float(brake),
                dt=self._expert_causal_dt, blend=self._expert_causal_blend,
                commit_history=self._expert_causal_throttle_adapter is None,
                blend_anchor=self._expert_causal_blend_anchor,
            )
            if self._expert_causal_throttle_adapter is not None:
                throttle_result = self._expert_causal_throttle_adapter.adapt(
                    speed=speed_value,
                    longitudinal_acceleration=acceleration_value,
                    steer=float(steer), throttle=float(throttle), brake=float(brake),
                    dt=self._expert_causal_dt,
                    blend=self._expert_causal_throttle_blend,
                    commit_history=False,
                    blend_anchor=self._expert_causal_blend_anchor,
                )
                applied = np.asarray(result["applied_action"], dtype=np.float32)
                applied[1] = float(throttle_result["applied_action"][1])
                applied[2] = float(brake)
                if applied[2] >= 0.5:
                    applied[1] = 0.0
                self._expert_causal_adapter.update_history(applied, self._expert_causal_dt)
                self._expert_causal_throttle_adapter.update_history(applied, self._expert_causal_dt)
                result["primary_applied_action"] = result["applied_action"]
                result["throttle_adapter"] = throttle_result
                result["throttle_blend"] = self._expert_causal_throttle_blend
                result["applied_action"] = applied.tolist()
            if self._expert_causal_trace is not None:
                result.update({
                    "step": self._expert_causal_step, "speed": speed_value,
                    "longitudinal_acceleration": acceleration_value,
                    "acceleration_source": self._expert_causal_acceleration_source,
                    "yaw_rate": self._expert_causal_yaw_rate,
                    "gps": self._expert_causal_gps,
                    "compass": self._expert_causal_compass,
                    "blend": self._expert_causal_blend,
                })
                self._expert_causal_trace.write(json.dumps(result, sort_keys=True) + "\n")
                self._expert_causal_step += 1
            steer_out, throttle_out, brake_out = result["applied_action"]
            return float(steer_out), float(throttle_out), bool(brake_out >= 0.5)

        self.nets[0].control_pid_direct = adapted_control

    def run_step(self, input_data, timestamp, sensors=None):
        imu = input_data.get("imu") if input_data is not None else None
        if imu is not None:
            values = np.asarray(imu[1], dtype=np.float64).reshape(-1)
            if values.size >= 1:
                self._expert_causal_acceleration = float(values[0])
            if values.size >= 6:
                self._expert_causal_yaw_rate = float(values[5])
            if values.size >= 7 and np.isfinite(values[-1]):
                self._expert_causal_compass = float(values[-1])
        gps = input_data.get("gps") if input_data is not None else None
        if gps is not None:
            values = np.asarray(gps[1], dtype=np.float64).reshape(-1)
            if values.size >= 2:
                self._expert_causal_gps = (
                    values[:3].tolist()
                    if values.size >= 3
                    else [float(values[0]), float(values[1]), 0.0]
                )
        return super().run_step(input_data, timestamp, sensors=sensors)

    def destroy(self, results=None):
        try:
            if self._expert_causal_trace is not None:
                self._expert_causal_trace.close(); self._expert_causal_trace = None
        finally:
            return super().destroy(results=results)
