#!/usr/bin/env python3
"""Three TF++ sensor-adapted members with three matched vehicle inverse members."""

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
    return "V131TFPP3JointSensorVehicleAgent"


class V131TFPP3JointSensorVehicleAgent(EnsembleSpatialCalibrationSensorRigAgent):
    """Apply matched sensor members, then average matched vehicle residual members."""

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(
            path_to_conf_file,
            route_index=route_index,
            traffic_manager=traffic_manager,
        )
        adapter_root = Path(
            os.environ.get("ADAPTER_ROOT", Path(__file__).resolve().parents[1]),
        ).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.direct_vehicle_inverse_v124 import DirectVehicleInverseV124

        raw = os.environ.get("TFPP_TFPP3_VEHICLE_CHECKPOINTS", "")
        paths = [Path(value).expanduser() for value in raw.split(os.pathsep) if value]
        if len(paths) != len(self.nets):
            raise ValueError(
                "TFPP_TFPP3_VEHICLE_CHECKPOINTS must contain one vehicle model "
                f"for each of the {len(self.nets)} TF++ members; got {len(paths)}"
            )
        self._vehicle_members = [
            DirectVehicleInverseV124(path, self.device) for path in paths
        ]
        self._blend = float(os.environ.get("TFPP_DIRECT_VEHICLE_BLEND", "1.0"))
        self._steer_blend = float(
            os.environ.get("TFPP_DIRECT_VEHICLE_STEER_BLEND", "0.10")
        )
        self._throttle_blend = float(
            os.environ.get("TFPP_DIRECT_VEHICLE_THROTTLE_BLEND", "1.0")
        )
        self._warmup = int(os.environ.get("TFPP_DIRECT_VEHICLE_WARMUP", "12"))
        self._yaw_rate = 0.0
        self._acceleration = [0.0, 0.0, 0.0]
        self._trace_step = 0
        trace_path = Path(os.environ["TFPP_DIRECT_VEHICLE_TRACE"]).expanduser()
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._trace = trace_path.open("a", encoding="utf-8", buffering=1)
        self._patch_joint_controller()
        print(
            "[V131Joint] order=three_sensor_members_then_tfpp_ensemble_then_"
            f"three_vehicle_members members={len(paths)}",
            flush=True,
        )

    def _patch_joint_controller(self) -> None:
        original = self.nets[0].control_pid_direct

        def adapted_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            steer, throttle, brake = original(
                pred_checkpoints, pred_target_speed, speed, *args, **kwargs
            )
            if torch.is_tensor(speed):
                speed_value = float(speed.detach().reshape(-1)[0].item())
            else:
                speed_value = float(np.asarray(speed).reshape(-1)[0])
            state = np.asarray(
                [
                    speed_value,
                    self._yaw_rate,
                    float(self._acceleration[0]),
                    float(self._acceleration[1]),
                ],
                dtype=np.float32,
            )
            base = np.asarray(
                [float(steer), float(throttle), float(brake)], dtype=np.float32
            )
            reports = [
                member.adapt(
                    state,
                    base,
                    blend=self._blend,
                    warmup_steps=self._warmup,
                    steer_blend=self._steer_blend,
                    throttle_blend=self._throttle_blend,
                    enable_steer=True,
                    enable_throttle=True,
                )
                for member in self._vehicle_members
            ]
            actions = np.asarray([report["applied_action"] for report in reports], dtype=np.float32)
            applied = actions.mean(axis=0)
            applied[0] = np.clip(applied[0], -1.0, 1.0)
            applied[1:] = np.clip(applied[1:], 0.0, 1.0)
            if applied[2] >= 0.5:
                applied[1] = 0.0
            self._trace.write(
                json.dumps(
                    {
                        "step": self._trace_step,
                        "adapter_version": "v131_tfpp3_joint_sensor_vehicle",
                        "physical_state": state.tolist(),
                        "base_action_after_sensor_ensemble": base.tolist(),
                        "member_reports": reports,
                        "applied_action": applied.tolist(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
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
            trace = getattr(self, "_trace", None)
            if trace is not None:
                trace.close()
                self._trace = None
        finally:
            return super().destroy(results=results)
