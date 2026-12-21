#!/usr/bin/env python3
"""Collect Tesla on-policy high-level labels without changing TF++ control.

The released sensor-only TF++ policy remains the acting policy.  A privileged
PDM-Lite expert runs in shadow mode and provides training-only target-speed,
route, and hazard labels.  We also retain TF++'s own BEV detections so a later
adapter can be deployed without simulator state or the shadow expert.
"""

from __future__ import annotations

import atexit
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
import transfuser_utils as t_u  # noqa: E402


def get_entry_point() -> str:
    return "V119OnPolicyOracleShadowSensorRigAgent"


def _scalar(value) -> float:
    if torch.is_tensor(value):
        return float(value.detach().reshape(-1)[0].item())
    return float(np.asarray(value).reshape(-1)[0])


def _points(value) -> list[list[float]]:
    if torch.is_tensor(value):
        array = value.detach().float().cpu().numpy()
    else:
        array = np.asarray(value, dtype=np.float32)
    return array.reshape(-1, 2).astype(float).tolist()


class V119OnPolicyOracleShadowSensorRigAgent(SensorRigAgent):
    """Act with TF++ and log a synchronized privileged high-level teacher."""

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        self.org_dense_route_gps = global_plan_gps
        self.org_dense_route_world_coord = global_plan_world_coord
        return super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(
            path_to_conf_file,
            route_index=route_index,
            traffic_manager=traffic_manager,
        )
        runtime_route_index = os.environ.get("TFPP_DYNAMICS_ROUTE_INDEX", "").strip()
        self._route_index = (
            int(route_index)
            if route_index is not None
            else (int(runtime_route_index) if runtime_route_index else None)
        )
        self._route_xml = os.environ.get("ROUTE_XML", "")
        self._shadow_step = 0
        self._oracle_driving_data = None
        self._oracle_control = None
        self._oracle_checkpoints = None
        self._oracle_target_speed = None
        self._pred_boxes_by_net: dict[int, list] = {}

        from autopilot import AutoPilot
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

        if not hasattr(CarlaDataProvider, "active_scenarios"):
            CarlaDataProvider.active_scenarios = []
        self._pdm_oracle = AutoPilot("", route_index=None)
        self._pdm_oracle.org_dense_route_gps = self.org_dense_route_gps
        self._pdm_oracle.org_dense_route_world_coord = self.org_dense_route_world_coord
        self._pdm_oracle._global_plan = self._global_plan
        self._pdm_oracle._global_plan_world_coord = self._global_plan_world_coord
        self._pdm_oracle.setup(
            path_to_conf_file,
            route_index=route_index,
            traffic_manager=traffic_manager,
        )

        trace_path = os.environ.get("TFPP_V119_SHADOW_TRACE_PATH", "").strip()
        if not trace_path:
            raise ValueError("TFPP_V119_SHADOW_TRACE_PATH is required")
        path = Path(trace_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._trace_handle = path.open("a", encoding="utf-8", buffering=1)
        atexit.register(self._trace_handle.close)

        self._patch_box_capture()
        self._patch_controller()
        print(
            f"[V119Shadow] trace={path} route_index={self._route_index} "
            "acting_policy=tfpp oracle=training_label_only",
            flush=True,
        )

    def _format_oracle_checkpoints(self, route) -> np.ndarray:
        route = np.asarray(route, dtype=np.float32).reshape(-1, 2)
        route_count = int(getattr(self.config, "num_route_points", 20))
        count = int(getattr(self.config, "predict_checkpoint_len", 10))
        if route.shape[0] == 0:
            return np.zeros((count, 2), dtype=np.float32)
        if route.shape[0] < route_count:
            route = np.vstack(
                (route, np.tile(route[-1], (route_count - route.shape[0], 1)))
            )
        else:
            route = route[:route_count]
        if bool(getattr(self.config, "smooth_route", 1)):
            route = self.data.smooth_path(route)
        return np.asarray(route[:count], dtype=np.float32)

    def _patch_box_capture(self) -> None:
        for index, net in enumerate(self.nets):
            original_forward = net.forward

            def traced_forward(
                *args,
                _original=original_forward,
                _net=net,
                _index=index,
                **kwargs,
            ):
                output = _original(*args, **kwargs)
                boxes = []
                if (
                    isinstance(output, (tuple, list))
                    and len(output) > 6
                    and output[6] is not None
                ):
                    with torch.no_grad():
                        boxes = _net.convert_features_to_bb_metric(output[6])
                self._pred_boxes_by_net[int(_index)] = boxes
                return output

            net.forward = traced_forward

    def _patch_controller(self) -> None:
        original = self.nets[0].control_pid_direct

        def shadow_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            # The action is deliberately computed from untouched TF++ outputs.
            steer, throttle, brake = original(
                pred_checkpoints,
                pred_target_speed,
                speed,
                *args,
                **kwargs,
            )
            member_boxes = [
                self._pred_boxes_by_net[index]
                for index in sorted(self._pred_boxes_by_net)
                if self._pred_boxes_by_net[index] is not None
            ]
            boxes = (
                t_u.non_maximum_suppression(
                    member_boxes,
                    self.config.iou_treshold_nms,
                )
                if member_boxes
                else []
            )
            record = {
                "schema": "v119_onpolicy_oracle_shadow_v1",
                "route_index": self._route_index,
                "route_xml": self._route_xml,
                "step": int(self._shadow_step),
                "ego_speed_mps": _scalar(speed),
                "tfpp_target_speed_mps": _scalar(pred_target_speed),
                "tfpp_checkpoints": _points(pred_checkpoints),
                "tfpp_control": {
                    "steer": float(steer),
                    "throttle": float(throttle),
                    "brake": float(brake),
                },
                # [x, y, extent_x, extent_y, yaw, speed, brake, class, score]
                "tfpp_boxes": [[float(value) for value in box] for box in boxes],
            }
            if self._oracle_target_speed is not None:
                record["oracle_target_speed_mps"] = float(self._oracle_target_speed)
                record["oracle_checkpoints"] = self._oracle_checkpoints.astype(float).tolist()
            if self._oracle_control is not None:
                record["oracle_control"] = {
                    "steer": float(self._oracle_control.steer),
                    "throttle": float(self._oracle_control.throttle),
                    "brake": float(self._oracle_control.brake),
                }
            if self._oracle_driving_data is not None:
                data = self._oracle_driving_data
                record["oracle_context"] = {
                    "junction": bool(data.get("junction", False)),
                    "vehicle_hazard": bool(data.get("vehicle_hazard", False)),
                    "light_hazard": bool(data.get("light_hazard", False)),
                    "walker_hazard": bool(data.get("walker_hazard", False)),
                    "stop_sign_hazard": bool(data.get("stop_sign_hazard", False)),
                }
            self._trace_handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            self._shadow_step += 1
            return steer, throttle, brake

        self.nets[0].control_pid_direct = shadow_control

    def run_step(self, input_data, timestamp, sensors=None):
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

        self._pdm_oracle.step += 1
        if not self._pdm_oracle.initialized:
            self._pdm_oracle._init(CarlaDataProvider.get_map())
        control, data = self._pdm_oracle._get_control(input_data, plant=False)
        self._oracle_control = control
        self._oracle_driving_data = data
        self._oracle_checkpoints = self._format_oracle_checkpoints(data["route"])
        self._oracle_target_speed = max(float(data["target_speed"]), 0.0)
        return super().run_step(input_data, timestamp, sensors=sensors)

    def destroy(self, results=None):
        try:
            if getattr(self, "_trace_handle", None) is not None:
                self._trace_handle.close()
                self._trace_handle = None
            if getattr(self, "_pdm_oracle", None) is not None:
                self._pdm_oracle.destroy(results=results)
                self._pdm_oracle = None
        finally:
            return super().destroy(results=results)
