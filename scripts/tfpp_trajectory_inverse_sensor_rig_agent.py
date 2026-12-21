#!/usr/bin/env python3
"""TF++ with a trajectory-conditioned Tesla inverse steering residual."""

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
    return "TrajectoryInverseSensorRigAgent"


class TrajectoryInverseSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        adapter_root = Path(os.environ.get("ADAPTER_ROOT", Path(__file__).resolve().parents[1])).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.causal_vehicle_adapter import static_prior_action
        from teach2drive_adapter.trajectory_inverse_adapter import TrajectoryInverseAdapter
        from teach2drive_adapter.vehicle_response_adapter import VehicleResponseAdapter

        checkpoint = os.environ.get("TFPP_TRAJECTORY_INVERSE_ADAPTER", "")
        if not checkpoint:
            raise ValueError("Set TFPP_TRAJECTORY_INVERSE_ADAPTER")
        self._trajectory_inverse = TrajectoryInverseAdapter(checkpoint, self.device)
        self._trajectory_inverse_blend = float(os.environ.get("TFPP_TRAJECTORY_INVERSE_BLEND", "1.0"))
        static_path = os.environ.get("TFPP_VEHICLE_RESPONSE_ADAPTER", "")
        self._longitudinal_prior = VehicleResponseAdapter.load(static_path) if static_path else None
        self._use_static_lateral = os.environ.get(
            "TFPP_TRAJECTORY_USE_STATIC_LATERAL", "0",
        ) == "1"
        self._static_prior_action = static_prior_action
        self._acceleration = 0.0
        self._yaw_rate = 0.0
        self._gps = [0.0, 0.0, 0.0]
        self._compass = 0.0
        self._previous_speed = None
        self._dt = 0.05
        self._step = 0
        self._trace = None
        trace_path = os.environ.get("TFPP_TRAJECTORY_INVERSE_TRACE", "")
        if trace_path:
            path = Path(trace_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._trace = path.open("a", encoding="utf-8", buffering=1)
        self._patch_controller()
        print(
            f"[TrajectoryInverseAdapter] checkpoint={checkpoint} blend={self._trajectory_inverse_blend:.3f} "
            f"v28_longitudinal={int(self._longitudinal_prior is not None)} "
            f"v28_lateral={int(self._use_static_lateral)}",
            flush=True,
        )

    def _patch_controller(self):
        original = self.nets[0].control_pid_direct

        def adapted_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            steer, throttle, brake = original(pred_checkpoints, pred_target_speed, speed, *args, **kwargs)
            speed_value = float(speed.detach().reshape(-1)[0].item() if torch.is_tensor(speed) else np.asarray(speed).reshape(-1)[0])
            # Derive acceleration from the exact speed value consumed by TF++.
            # This avoids depending on the leaderboard sensor dictionary key
            # (which differs between agent versions) and keeps train/runtime
            # causal features aligned.
            self._acceleration = (
                0.0 if self._previous_speed is None
                else (speed_value - self._previous_speed) / self._dt
            )
            self._previous_speed = speed_value
            target_speed_value = float(
                pred_target_speed.detach().reshape(-1)[0].item()
                if torch.is_tensor(pred_target_speed) else np.asarray(pred_target_speed).reshape(-1)[0]
            )
            checkpoints = (
                pred_checkpoints.detach().cpu().numpy().reshape(-1, 2)
                if torch.is_tensor(pred_checkpoints) else np.asarray(pred_checkpoints).reshape(-1, 2)
            )
            base = np.asarray([steer, throttle, float(brake)], dtype=np.float32)
            tfpp_action = base.copy()
            prior = base.copy()
            if self._longitudinal_prior is not None:
                prior = self._static_prior_action(
                    self._longitudinal_prior,
                    np.asarray([speed_value, self._yaw_rate, self._acceleration, 0.0], dtype=np.float32),
                    tfpp_action,
                )
                base[1] = prior[1]
                if self._use_static_lateral:
                    base[0] = prior[0]
            result = self._trajectory_inverse.adapt(
                checkpoints=checkpoints, target_speed=target_speed_value,
                speed=speed_value, yaw_rate=self._yaw_rate,
                longitudinal_acceleration=self._acceleration,
                base_action=base, dt=self._dt, blend=self._trajectory_inverse_blend,
            )
            if self._trace is not None:
                result.update({
                    "step": self._step, "speed": speed_value,
                    "target_speed": target_speed_value, "yaw_rate": self._yaw_rate,
                    "longitudinal_acceleration": self._acceleration,
                    "gps": self._gps, "compass": self._compass,
                    "blend": self._trajectory_inverse_blend,
                    "tfpp_action": tfpp_action.tolist(),
                    "static_prior_action": prior.tolist(),
                    "use_static_lateral": self._use_static_lateral,
                })
                self._trace.write(json.dumps(result, sort_keys=True) + "\n")
                self._step += 1
            out = result["applied_action"]
            return float(out[0]), float(out[1]), bool(out[2] >= 0.5)

        self.nets[0].control_pid_direct = adapted_control

    def run_step(self, input_data, timestamp, sensors=None):
        imu = input_data.get("imu") if input_data is not None else None
        if imu is not None:
            values = np.asarray(imu[1], dtype=np.float64).reshape(-1)
            if values.size >= 6:
                self._yaw_rate = float(values[5])
            if values.size >= 7 and np.isfinite(values[-1]):
                self._compass = float(values[-1])
        gps = input_data.get("gps") if input_data is not None else None
        if gps is not None:
            values = np.asarray(gps[1], dtype=np.float64).reshape(-1)
            if values.size >= 2:
                self._gps = values[:3].tolist() if values.size >= 3 else [float(values[0]), float(values[1]), 0.0]
        return super().run_step(input_data, timestamp, sensors=sensors)

    def destroy(self, results=None):
        try:
            if self._trace is not None:
                self._trace.close()
                self._trace = None
        finally:
            return super().destroy(results=results)
