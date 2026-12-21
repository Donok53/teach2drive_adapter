#!/usr/bin/env python3
"""TF++ with learned Lincoln-response/Tesla-actuator inverse dynamics."""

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
    return "PairedVehicleDynamicsSensorRigAgent"


class PairedVehicleDynamicsSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        adapter_root = Path(os.environ.get("ADAPTER_ROOT", Path(__file__).resolve().parents[1])).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.paired_vehicle_dynamics import PairedVehicleDynamicsAdapter
        checkpoint = Path(os.environ["TFPP_PAIRED_DYNAMICS_CHECKPOINT"]).expanduser()
        self._paired_longitudinal_tracking_only = os.environ.get(
            "TFPP_PAIRED_DYNAMICS_LONGITUDINAL_TRACKING_ONLY", "0",
        ) == "1"
        self._paired_adapter = PairedVehicleDynamicsAdapter(
            checkpoint, self.device,
            grid_size=int(os.environ.get("TFPP_PAIRED_DYNAMICS_GRID_SIZE", "25")),
            regularization=float(os.environ.get("TFPP_PAIRED_DYNAMICS_REGULARIZATION", "0.02")),
            minimum_steer_speed=float(os.environ.get("TFPP_PAIRED_DYNAMICS_MINIMUM_STEER_SPEED", "0.5")),
            allow_brake_inverse=os.environ.get("TFPP_PAIRED_DYNAMICS_ALLOW_BRAKE_INVERSE", "0") == "1",
            longitudinal_tracking_only=self._paired_longitudinal_tracking_only,
            response_tracking_only=os.environ.get(
                "TFPP_PAIRED_DYNAMICS_RESPONSE_TRACKING_ONLY", "0",
            ) == "1",
            maximum_throttle_delta=(
                float(os.environ["TFPP_PAIRED_DYNAMICS_MAX_THROTTLE_DELTA"])
                if os.environ.get("TFPP_PAIRED_DYNAMICS_MAX_THROTTLE_DELTA") else None
            ),
            tracking_horizon=(
                int(os.environ["TFPP_PAIRED_DYNAMICS_TRACKING_HORIZON"])
                if os.environ.get("TFPP_PAIRED_DYNAMICS_TRACKING_HORIZON") else None
            ),
            candidate_hold_steps=(
                int(os.environ["TFPP_PAIRED_DYNAMICS_CANDIDATE_HOLD_STEPS"])
                if os.environ.get("TFPP_PAIRED_DYNAMICS_CANDIDATE_HOLD_STEPS") else None
            ),
            virtual_source=os.environ.get("TFPP_PAIRED_DYNAMICS_VIRTUAL_SOURCE", "0") == "1",
            hint_as_center=os.environ.get("TFPP_PAIRED_DYNAMICS_HINT_AS_CENTER", "0") == "1",
            maximum_steer_delta=(
                float(os.environ["TFPP_PAIRED_DYNAMICS_MAX_STEER_DELTA"])
                if os.environ.get("TFPP_PAIRED_DYNAMICS_MAX_STEER_DELTA") else None
            ),
            virtual_source_anchor=float(os.environ.get(
                "TFPP_PAIRED_DYNAMICS_VIRTUAL_SOURCE_ANCHOR", "0.0",
            )),
            fixed_delta_seconds=float(os.environ.get(
                "TFPP_PAIRED_DYNAMICS_FIXED_DELTA_SECONDS", "0.05",
            )),
        )
        self._paired_blend = float(os.environ.get("TFPP_PAIRED_DYNAMICS_BLEND", "1.0"))
        self._paired_static_steer = None
        self._paired_static_longitudinal = False
        response_checkpoint = os.environ.get("TFPP_VEHICLE_RESPONSE_ADAPTER", "")
        if response_checkpoint:
            from teach2drive_adapter.vehicle_response_adapter import VehicleResponseAdapter
            self._paired_static_steer = VehicleResponseAdapter.load(response_checkpoint)
            self._paired_static_longitudinal = os.environ.get(
                "TFPP_PAIRED_DYNAMICS_STATIC_LONGITUDINAL_PRIOR", "0",
            ) == "1"
        self._paired_yaw_rate = 0.0
        self._paired_acceleration = [0.0, 0.0, 0.0]
        self._paired_gps = [0.0, 0.0, 0.0]
        self._paired_compass = 0.0
        self._paired_trace_step = 0
        self._paired_trace = None
        trace_path = os.environ.get("TFPP_PAIRED_DYNAMICS_TRACE", "")
        if trace_path:
            path = Path(trace_path).expanduser(); path.parent.mkdir(parents=True, exist_ok=True)
            self._paired_trace = path.open("a", encoding="utf-8", buffering=1)
        self._patch_controller()
        print(
            f"[PairedVehicleDynamics] checkpoint={checkpoint} blend={self._paired_blend} "
            f"virtual_source={self._paired_adapter.virtual_source} "
            f"response_tracking_only={self._paired_adapter.response_tracking_only} "
            f"candidate_hold_steps={self._paired_adapter.candidate_hold_steps} "
            f"hint_as_center={self._paired_adapter.hint_as_center} "
            f"max_steer_delta={self._paired_adapter.maximum_steer_delta} "
            f"max_throttle_delta={self._paired_adapter.maximum_throttle_delta} "
            f"anchor={self._paired_adapter.virtual_source_anchor}", flush=True,
        )

    def _patch_controller(self):
        original = self.nets[0].control_pid_direct

        def adapted_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            steer, throttle, brake = original(pred_checkpoints, pred_target_speed, speed, *args, **kwargs)
            speed_value = float(speed.detach().reshape(-1)[0].item()) if torch.is_tensor(speed) else float(np.asarray(speed).reshape(-1)[0])
            target_steer_hint = None
            target_throttle_hint = None
            target_brake_hint = None
            if self._paired_static_steer is not None:
                target_steer_hint = self._paired_static_steer.steer(speed_value, float(steer))
                if self._paired_static_longitudinal:
                    if float(brake) < 0.5:
                        target_throttle_hint, _ = self._paired_static_steer.longitudinal(
                            speed_value, float(throttle), 0.0,
                        )
                        target_throttle_hint = max(float(target_throttle_hint), 0.0)
                        target_brake_hint = 0.0
                        if self._paired_static_steer.has_joint_launch_map:
                            launch_speed = float(
                                self._paired_static_steer.metadata.get(
                                    "joint_launch_speed_mps", 1.0,
                                )
                            )
                            launch_weight = float(np.clip(
                                1.0 - speed_value / max(launch_speed, 1e-6), 0.0, 1.0,
                            ))
                            launch_steer, launch_throttle = self._paired_static_steer.joint_launch(
                                float(steer), float(throttle),
                            )
                            target_steer_hint = float(
                                target_steer_hint + launch_weight * (launch_steer - target_steer_hint)
                            )
                            target_throttle_hint = float(
                                target_throttle_hint
                                + launch_weight * (launch_throttle - target_throttle_hint)
                            )
                    else:
                        target_throttle_hint, target_brake_hint = 0.0, float(brake)
            result = self._paired_adapter.adapt(
                speed_value, self._paired_yaw_rate, float(steer), float(throttle), float(brake),
                self._paired_blend, target_steer_hint=target_steer_hint,
                target_throttle_hint=target_throttle_hint,
                target_brake_hint=target_brake_hint,
                longitudinal_acceleration=float(self._paired_acceleration[0]),
                lateral_acceleration=float(self._paired_acceleration[1]),
            )
            # Longitudinal-only inversion must not attenuate the independently
            # calibrated lateral response with the dynamics blend.
            if self._paired_longitudinal_tracking_only and target_steer_hint is not None:
                result["applied_steer"] = float(target_steer_hint)
            adapted_steer = result["applied_steer"]
            adapted_throttle = result["applied_throttle"]
            adapted_brake = result["applied_brake"]
            if self._paired_trace is not None:
                result.update({
                    "step": self._paired_trace_step,
                    "speed": speed_value, "yaw_rate": self._paired_yaw_rate,
                    "acceleration": self._paired_acceleration,
                    "gps": self._paired_gps, "compass": self._paired_compass,
                    "base_steer": float(steer), "base_throttle": float(throttle), "base_brake": float(brake),
                    "adapted_steer": adapted_steer, "adapted_throttle": adapted_throttle,
                    "adapted_brake": adapted_brake, "blend": self._paired_blend,
                    "target_steer_hint": target_steer_hint,
                    "target_throttle_hint": target_throttle_hint,
                    "target_brake_hint": target_brake_hint,
                })
                self._paired_trace.write(json.dumps(result, sort_keys=True) + "\n")
                self._paired_trace_step += 1
            return adapted_steer, adapted_throttle, bool(adapted_brake >= 0.5)

        self.nets[0].control_pid_direct = adapted_control

    def run_step(self, input_data, timestamp, sensors=None):
        imu = input_data.get("imu") if input_data is not None else None
        if imu is not None:
            values = np.asarray(imu[1], dtype=np.float64).reshape(-1)
            if values.size >= 6:
                self._paired_acceleration = values[:3].tolist()
                self._paired_yaw_rate = float(values[5])
                if values.size >= 7 and np.isfinite(values[-1]):
                    self._paired_compass = float(values[-1])
        gps = input_data.get("gps") if input_data is not None else None
        if gps is not None:
            values = np.asarray(gps[1], dtype=np.float64).reshape(-1)
            if values.size >= 2:
                self._paired_gps = values[:3].tolist() if values.size >= 3 else [float(values[0]), float(values[1]), 0.0]
        return super().run_step(input_data, timestamp, sensors=sensors)

    def destroy(self, results=None):
        try:
            if self._paired_trace is not None:
                self._paired_trace.close(); self._paired_trace = None
        finally:
            return super().destroy(results=results)
