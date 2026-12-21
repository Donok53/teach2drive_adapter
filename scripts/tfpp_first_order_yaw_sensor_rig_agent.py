#!/usr/bin/env python3
"""TF++ with v28 longitudinal mapping and a causal paired one-step yaw inverse."""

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

from tfpp_vehicle_response_adapter_sensor_rig_agent import (  # noqa: E402
    VehicleResponseAdapterSensorRigAgent,
)


def get_entry_point() -> str:
    return "FirstOrderYawSensorRigAgent"


class FirstOrderYawSensorRigAgent(VehicleResponseAdapterSensorRigAgent):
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
        from teach2drive_adapter.first_order_yaw_adapter import FirstOrderYawAdapter

        checkpoint = Path(os.environ["TFPP_FIRST_ORDER_YAW_ADAPTER"]).expanduser()
        self._first_order_yaw_adapter = FirstOrderYawAdapter(
            checkpoint,
            blend=float(os.environ.get("TFPP_FIRST_ORDER_YAW_BLEND", "1.0")),
            maximum_steer_delta=float(
                os.environ.get("TFPP_FIRST_ORDER_YAW_MAX_STEER_DELTA", "0.02"),
            ),
            virtual_source_anchor=float(
                os.environ.get("TFPP_FIRST_ORDER_YAW_VIRTUAL_SOURCE_ANCHOR", "0.02"),
            ),
            minimum_speed=float(
                os.environ.get("TFPP_FIRST_ORDER_YAW_MINIMUM_SPEED", "0.5"),
            ),
        )
        self._first_order_yaw_trace = None
        trace_path = os.environ.get("TFPP_FIRST_ORDER_YAW_TRACE", "")
        if trace_path:
            trace = Path(trace_path).expanduser()
            trace.parent.mkdir(parents=True, exist_ok=True)
            self._first_order_yaw_trace = trace.open(
                "a", encoding="utf-8", buffering=1,
            )
        self._first_order_yaw_step = 0
        self._patch_first_order_yaw_controller()
        print(
            f"[FirstOrderYawAdapter] checkpoint={checkpoint} "
            f"blend={self._first_order_yaw_adapter.blend:.3f} "
            f"max_delta={self._first_order_yaw_adapter.maximum_steer_delta:.3f} "
            f"anchor={self._first_order_yaw_adapter.virtual_source_anchor:.3f}",
            flush=True,
        )

    def _patch_first_order_yaw_controller(self) -> None:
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
            result = self._first_order_yaw_adapter.adapt(
                speed=speed_value,
                yaw_rate=self._response_yaw_rate,
                base_steer=float(steer),
                longitudinal_acceleration=float(self._response_acceleration[0]),
                lateral_acceleration=float(self._response_acceleration[1]),
            )
            if self._first_order_yaw_trace is not None:
                row = {
                    "step": self._first_order_yaw_step,
                    "speed": speed_value,
                    "yaw_rate": self._response_yaw_rate,
                    "longitudinal_acceleration": self._response_acceleration[0],
                    "lateral_acceleration": self._response_acceleration[1],
                    "throttle": float(throttle),
                    "brake": float(brake),
                    **result,
                }
                self._first_order_yaw_trace.write(
                    json.dumps(row, sort_keys=True) + "\n",
                )
                self._first_order_yaw_step += 1
            return result["applied_steer"], throttle, brake

        self.nets[0].control_pid_direct = adapted_control

    def destroy(self, results=None):
        try:
            if self._first_order_yaw_trace is not None:
                self._first_order_yaw_trace.close()
                self._first_order_yaw_trace = None
        finally:
            return super().destroy(results=results)
