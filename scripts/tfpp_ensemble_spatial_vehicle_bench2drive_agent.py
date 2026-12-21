#!/usr/bin/env python3
"""Checkpoint-specific SE(3) ensemble plus an isolated vehicle-control adapter."""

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

from tfpp_ensemble_spatial_calibration_sensor_rig_agent import (  # noqa: E402
    EnsembleSpatialCalibrationSensorRigAgent,
)


def get_entry_point() -> str:
    return "EnsembleSpatialVehicleBench2DriveAgent"


class EnsembleSpatialVehicleBench2DriveAgent(EnsembleSpatialCalibrationSensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        config_parts = path_to_conf_file.split("+")
        config_path = config_parts[0]
        if len(config_parts) > 1 and route_index is None:
            route_index = config_parts[-1]
        super().setup(config_path, route_index=route_index, traffic_manager=traffic_manager)
        adapter_root = Path(os.environ.get("ADAPTER_ROOT", Path(__file__).resolve().parents[1])).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        self._vehicle_mode = os.environ["TFPP_VEHICLE_ADAPTER_MODE"]
        self._vehicle_blend = float(os.environ.get("TFPP_VEHICLE_ADAPTER_BLEND", "1.0"))
        self._vehicle_yaw_rate = 0.0
        self._vehicle_acceleration = [0.0, 0.0, 0.0]
        self._vehicle_step = 0
        self._vehicle_cadence = max(
            int(os.environ.get("TFPP_VEHICLE_ADAPTER_CADENCE", "5")), 1,
        )
        self._vehicle_held_residual = np.zeros(2, dtype=np.float32)
        self._vehicle_trace = None
        trace_root = os.environ.get("TFPP_VEHICLE_ADAPTER_TRACE_ROOT", "")
        if trace_root:
            name = str(route_index or "route").replace("/", "_")
            trace_path = Path(trace_root).expanduser() / f"{name}.jsonl"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            self._vehicle_trace = trace_path.open("a", encoding="utf-8", buffering=1)
        if self._vehicle_mode == "tesla_only":
            from teach2drive_adapter.tesla_only_control_adapter import TeslaOnlyControlAdapter
            self._vehicle_adapter = TeslaOnlyControlAdapter(
                os.environ["TFPP_TESLA_ONLY_CONTROL_CHECKPOINT"], self.device,
            )
        elif self._vehicle_mode == "lincoln_tesla":
            from teach2drive_adapter.paired_vehicle_dynamics import PairedVehicleDynamicsAdapter
            self._vehicle_adapter = PairedVehicleDynamicsAdapter(
                os.environ["TFPP_LINCOLN_TESLA_DYNAMICS_CHECKPOINT"], self.device,
                grid_size=int(os.environ.get("TFPP_VEHICLE_GRID_SIZE", "13")),
                regularization=float(os.environ.get("TFPP_VEHICLE_REGULARIZATION", "0.08")),
                minimum_steer_speed=0.5,
                allow_brake_inverse=False,
                response_tracking_only=True,
                maximum_throttle_delta=float(os.environ.get("TFPP_VEHICLE_MAX_THROTTLE_DELTA", "0.20")),
                maximum_steer_delta=float(os.environ.get("TFPP_VEHICLE_MAX_STEER_DELTA", "0.15")),
                tracking_horizon=int(os.environ.get("TFPP_VEHICLE_TRACKING_HORIZON", "8")),
                candidate_hold_steps=int(os.environ.get("TFPP_VEHICLE_CANDIDATE_HOLD_STEPS", "4")),
            )
        else:
            raise ValueError(f"unknown TFPP_VEHICLE_ADAPTER_MODE={self._vehicle_mode}")
        self._patch_vehicle_controller()
        print(
            f"[EnsembleSpatialVehicle] mode={self._vehicle_mode} blend={self._vehicle_blend}",
            flush=True,
        )

    def _patch_vehicle_controller(self) -> None:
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
            base = np.asarray((float(steer), float(throttle), float(brake)), dtype=np.float32)
            state = np.asarray((
                speed_value,
                self._vehicle_yaw_rate,
                float(self._vehicle_acceleration[0]),
                float(self._vehicle_acceleration[1]),
            ), dtype=np.float32)
            if self._vehicle_mode == "tesla_only":
                checkpoints = (
                    pred_checkpoints.detach().cpu().numpy().reshape(-1, 2)
                    if torch.is_tensor(pred_checkpoints)
                    else np.asarray(pred_checkpoints).reshape(-1, 2)
                )
                target_speed = (
                    float(pred_target_speed.detach().reshape(-1)[0].item())
                    if torch.is_tensor(pred_target_speed)
                    else float(np.asarray(pred_target_speed).reshape(-1)[0])
                )
                result = self._vehicle_adapter.adapt(
                    checkpoints, target_speed, state, base,
                    dt=0.05, blend=self._vehicle_blend,
                    warmup_steps=int(os.environ.get("TFPP_VEHICLE_WARMUP", "8")),
                )
                applied = result["applied_action"]
            else:
                # The saved dynamics trajectories are sampled at 4 Hz, while
                # TF++ control runs at 20 Hz.  Update the inverse once every
                # five controller calls and retain only its residual between
                # updates, so the frozen controller remains live at 20 Hz.
                update = self._vehicle_step % self._vehicle_cadence == 0
                if float(brake) >= 0.5:
                    self._vehicle_held_residual[:] = 0.0
                    applied = base.copy()
                    result = {"cadence_update": False, "emergency_brake_fallback": True}
                elif update:
                    result = self._vehicle_adapter.adapt(
                        speed_value,
                        self._vehicle_yaw_rate,
                        float(steer), float(throttle), float(brake),
                        blend=self._vehicle_blend,
                        longitudinal_acceleration=float(self._vehicle_acceleration[0]),
                        lateral_acceleration=float(self._vehicle_acceleration[1]),
                    )
                    selected = np.asarray(
                        (result["applied_steer"], result["applied_throttle"]),
                        dtype=np.float32,
                    )
                    self._vehicle_held_residual[:] = selected - base[:2]
                    applied = base.copy()
                    applied[:2] = selected
                    result["cadence_update"] = True
                else:
                    applied = base.copy()
                    applied[:2] += self._vehicle_held_residual
                    applied[0] = np.clip(applied[0], -1.0, 1.0)
                    applied[1] = np.clip(applied[1], 0.0, 1.0)
                    result = {
                        "cadence_update": False,
                        "held_residual": self._vehicle_held_residual.tolist(),
                    }
            if self._vehicle_trace is not None:
                result.update({
                    "step": self._vehicle_step,
                    "mode": self._vehicle_mode,
                    "physical_state": state.tolist(),
                    "base_action_runtime": base.tolist(),
                    "blend": self._vehicle_blend,
                })
                self._vehicle_trace.write(json.dumps(result, sort_keys=True) + "\n")
            self._vehicle_step += 1
            return float(applied[0]), float(applied[1]), bool(float(applied[2]) >= 0.5)

        self.nets[0].control_pid_direct = adapted_control

    def run_step(self, input_data, timestamp, sensors=None):
        imu = input_data.get("imu") if input_data is not None else None
        if imu is not None:
            values = np.asarray(imu[1], dtype=np.float64).reshape(-1)
            if values.size >= 6:
                self._vehicle_acceleration = values[:3].tolist()
                self._vehicle_yaw_rate = float(values[5])
        return super().run_step(input_data, timestamp, sensors=sensors)

    def destroy(self, results=None):
        try:
            if self._vehicle_trace is not None:
                self._vehicle_trace.close()
                self._vehicle_trace = None
        finally:
            return super().destroy(results=results)
