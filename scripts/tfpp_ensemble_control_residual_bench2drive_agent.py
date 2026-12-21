#!/usr/bin/env python3
"""TFv5 sensor-adapted ensemble with one bounded adapter after native PID."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from tfpp_ensemble_disentangled_sensor_feature_bench2drive_agent import (
    EnsembleDisentangledSensorFeatureBench2DriveAgent,
)


def get_entry_point() -> str:
    return "EnsembleControlResidualBench2DriveAgent"


class EnsembleControlResidualBench2DriveAgent(
    EnsembleDisentangledSensorFeatureBench2DriveAgent
):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(
            path_to_conf_file,
            route_index=route_index,
            traffic_manager=traffic_manager,
        )
        adapter_root = Path(
            os.environ.get(
                "ADAPTER_ROOT",
                "/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826",
            )
        ).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.control_residual_adapter import ControlResidualRuntime

        checkpoint = Path(os.environ["TFPP_CONTROL_RESIDUAL_CHECKPOINT"]).expanduser()
        self._control_residual = ControlResidualRuntime(checkpoint, self.device)
        self._control_context = None
        self._control_trace_interval = max(
            1, int(os.environ.get("TFPP_CONTROL_RESIDUAL_TRACE_INTERVAL", "100"))
        )
        trace_value = os.environ.get("TFPP_CONTROL_RESIDUAL_TRACE", "")
        self._control_trace = None
        if trace_value:
            trace_path = Path(trace_value).expanduser()
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            self._control_trace = trace_path.open("a", encoding="utf-8", buffering=1)
        self._patch_direct_controller()
        payload = torch.load(checkpoint, map_location="cpu")
        print(
            "[ControlResidual] "
            f"checkpoint={checkpoint} epoch={payload.get('epoch')} "
            f"selection={payload.get('selection')} position=after_native_pid",
            flush=True,
        )

    def _adapt_ensemble_controller_inputs(
        self,
        checkpoint: torch.Tensor,
        speed_probabilities: torch.Tensor,
        ego_speed: torch.Tensor,
        target_point: torch.Tensor,
        command: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Preserve TFv5 planner outputs exactly; only cache deployment-available
        # context for the post-PID residual.
        self._control_context = (
            checkpoint.detach().float().cpu().numpy().reshape(10, 2),
            speed_probabilities.detach().float().cpu().numpy().reshape(8),
            float(ego_speed.detach().reshape(-1)[0].cpu()),
            target_point.detach().float().cpu().numpy().reshape(2),
            command.detach().float().cpu().numpy().reshape(6),
        )
        return checkpoint, speed_probabilities

    def _patch_direct_controller(self) -> None:
        original = self.nets[0].control_pid_direct

        def adapted_control(pred_checkpoints, pred_target_speed, speed, *args, **kwargs):
            steer, throttle, brake = original(
                pred_checkpoints, pred_target_speed, speed, *args, **kwargs
            )
            if self._control_context is None:
                return steer, throttle, brake
            checkpoint, probability, ego_speed, target_point, command = self._control_context
            result = self._control_residual.adapt(
                checkpoint=checkpoint,
                speed_probabilities=probability,
                ego_speed=ego_speed,
                target_point=target_point,
                command=command,
                base_action=np.asarray([steer, throttle, float(brake)], dtype=np.float32),
                dt=0.05,
            )
            if self.step % self._control_trace_interval == 0:
                print(
                    "[ControlResidual] "
                    f"step={self.step} gate={result['gate']:.4f} "
                    f"base={result['base_action']} applied={result['applied_action']}",
                    flush=True,
                )
            if self._control_trace is not None:
                result["step"] = int(self.step)
                self._control_trace.write(json.dumps(result, sort_keys=True) + "\n")
            applied = result["applied_action"]
            return float(applied[0]), float(applied[1]), bool(applied[2] >= 0.5)

        self.nets[0].control_pid_direct = adapted_control

    def destroy(self, results=None):
        try:
            if self._control_trace is not None:
                self._control_trace.close()
                self._control_trace = None
        finally:
            return super().destroy(results=results)
