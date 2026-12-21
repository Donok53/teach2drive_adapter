#!/usr/bin/env python3
"""TF++ throttle-only inverse dynamics with ensemble confidence gating."""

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

from tfpp_paired_vehicle_dynamics_sensor_rig_agent import (  # noqa: E402
    PairedVehicleDynamicsSensorRigAgent,
)


def get_entry_point() -> str:
    return "V115ThrottleEnsembleSensorRigAgent"


class V115ThrottleEnsembleSensorRigAgent(PairedVehicleDynamicsSensorRigAgent):
    """Preserve TF++ steer/brake and gate a throttle-only dynamics inverse."""

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        checkpoint = Path(os.environ["TFPP_PAIRED_DYNAMICS_CHECKPOINT"]).expanduser()
        config_path = Path(__file__).resolve().parents[1] / "configs" / "v115_throttle_ensemble_gate.json"
        self._v115_config = json.loads(config_path.read_text(encoding="utf-8"))
        self._v115_control_steps = 0
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)

        from teach2drive_adapter.paired_vehicle_dynamics import PairedVehicleDynamicsAdapter

        members = sorted(checkpoint.parent.glob("paired_throttle_seed*.pt"))
        if checkpoint not in members:
            members.insert(0, checkpoint)
        members = list(dict.fromkeys(members))
        if len(members) < 3:
            raise RuntimeError(f"V115 requires at least three ensemble checkpoints, found {members}")

        prototype = self._paired_adapter
        adapters = [prototype]
        for member in members:
            if member == checkpoint:
                continue
            adapters.append(PairedVehicleDynamicsAdapter(
                member,
                self.device,
                grid_size=prototype.grid_size,
                regularization=prototype.regularization,
                minimum_steer_speed=prototype.minimum_steer_speed,
                allow_brake_inverse=False,
                longitudinal_tracking_only=True,
                response_tracking_only=False,
                maximum_throttle_delta=prototype.maximum_throttle_delta,
                tracking_horizon=prototype.tracking_horizon,
                candidate_hold_steps=prototype.candidate_hold_steps,
                virtual_source=False,
                hint_as_center=False,
                maximum_steer_delta=0.0,
                virtual_source_anchor=0.0,
                fixed_delta_seconds=prototype.fixed_delta_seconds,
            ))
        self._v115_adapters = adapters
        print(
            f"[V115ThrottleEnsemble] members={len(adapters)} "
            f"checkpoints={[path.name for path in members]} config={self._v115_config}",
            flush=True,
        )

    @staticmethod
    def _append_base_history(adapter, state: np.ndarray, base: np.ndarray) -> None:
        adapter.source_history.append(base.copy())
        adapter.target_history.append(base.copy())
        if adapter.state_history_length:
            adapter.state_history.append(state.copy())

    @staticmethod
    def _replace_target_history(adapter, applied: np.ndarray) -> None:
        if adapter.target_history:
            adapter.target_history.pop()
        adapter.target_history.append(applied.copy())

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
            state_values = np.asarray([
                speed_value,
                float(self._paired_yaw_rate),
                float(self._paired_acceleration[0]),
                float(self._paired_acceleration[1]),
            ], dtype=np.float32)
            base = np.asarray([float(steer), float(throttle), float(brake)], dtype=np.float32)
            warmup = self._v115_control_steps < int(self._v115_config["warmup_ticks"])

            if warmup:
                for adapter in self._v115_adapters:
                    self._append_base_history(adapter, state_values[:adapter.state_dim], base)
                applied = base.copy()
                gate_reason = "warmup"
                results = []
                ensemble_std = 0.0
            else:
                results = [
                    adapter.adapt(
                        speed_value,
                        self._paired_yaw_rate,
                        float(steer),
                        float(throttle),
                        float(brake),
                        1.0,
                        # Fix the candidate grid itself to the unmodified TF++
                        # steering action.  Replacing steer only after a joint
                        # inverse search is not a valid throttle-only inverse.
                        target_steer_hint=float(steer),
                        longitudinal_acceleration=float(self._paired_acceleration[0]),
                        lateral_acceleration=float(self._paired_acceleration[1]),
                    )
                    for adapter in self._v115_adapters
                ]
                proposals = np.asarray(
                    [result["applied_throttle"] for result in results], dtype=np.float32,
                )
                deltas = proposals - float(throttle)
                ensemble_std = float(np.std(proposals))
                nonzero_signs = np.sign(deltas[np.abs(deltas) > 1e-4])
                direction_agreement = len(np.unique(nonzero_signs)) <= 1
                minimum_improvement = min(
                    float(result.get("objective_improvement", 0.0)) for result in results
                )
                maximum_ood_fraction = max(
                    float(result.get("base_feature_ood_fraction", 1.0)) for result in results
                )
                confident = (
                    float(brake) < 0.5
                    and direction_agreement
                    and ensemble_std <= float(self._v115_config["maximum_ensemble_std"])
                    and minimum_improvement >= float(
                        self._v115_config["minimum_objective_improvement"]
                    )
                    and maximum_ood_fraction <= float(
                        self._v115_config["maximum_ood_fraction"]
                    )
                )
                if confident:
                    proposed = float(np.median(proposals))
                    maximum_delta = float(
                        self._v115_config["maximum_applied_throttle_delta"]
                    )
                    adapted_throttle = float(np.clip(
                        proposed,
                        max(0.0, float(throttle) - maximum_delta),
                        min(1.0, float(throttle) + maximum_delta),
                    ))
                    applied = np.asarray([float(steer), adapted_throttle, float(brake)], dtype=np.float32)
                    gate_reason = "confident"
                else:
                    applied = base.copy()
                    if float(brake) >= 0.5:
                        gate_reason = "brake"
                    elif not direction_agreement:
                        gate_reason = "direction_disagreement"
                    elif ensemble_std > float(self._v115_config["maximum_ensemble_std"]):
                        gate_reason = "ensemble_disagreement"
                    elif minimum_improvement < float(
                        self._v115_config["minimum_objective_improvement"]
                    ):
                        gate_reason = "insufficient_improvement"
                    else:
                        gate_reason = "out_of_distribution"
                if applied[2] >= 0.5:
                    applied[1] = 0.0
                for adapter in self._v115_adapters:
                    self._replace_target_history(adapter, applied)

            trace = {
                "step": self._paired_trace_step,
                "adapter_version": "v115_throttle_ensemble",
                "warmup": bool(warmup),
                "gate_reason": gate_reason,
                "ensemble_std": ensemble_std,
                "ensemble_size": len(self._v115_adapters),
                "speed": speed_value,
                "yaw_rate": self._paired_yaw_rate,
                "acceleration": self._paired_acceleration,
                "gps": self._paired_gps,
                "compass": self._paired_compass,
                "base_steer": float(base[0]),
                "base_throttle": float(base[1]),
                "base_brake": float(base[2]),
                "adapted_steer": float(applied[0]),
                "adapted_throttle": float(applied[1]),
                "adapted_brake": float(applied[2]),
                "member_results": results,
            }
            if self._paired_trace is not None:
                self._paired_trace.write(json.dumps(trace, sort_keys=True) + "\n")
                self._paired_trace_step += 1
            self._v115_control_steps += 1
            return float(applied[0]), float(applied[1]), bool(applied[2] >= 0.5)

        self.nets[0].control_pid_direct = adapted_control
