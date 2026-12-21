#!/usr/bin/env python3
"""Bench2Drive agent for one expert-trajectory adapter after TFv5 averaging."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from tfpp_ensemble_disentangled_sensor_feature_bench2drive_agent import (
    EnsembleDisentangledSensorFeatureBench2DriveAgent,
)


def get_entry_point() -> str:
    return "EnsembleSingleExpertVehicleBench2DriveAgent"


def _torch_load(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class EnsembleSingleExpertVehicleBench2DriveAgent(
    EnsembleDisentangledSensorFeatureBench2DriveAgent
):
    """Apply one gated route/speed adapter after the frozen 3-member mean."""

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(
            path_to_conf_file,
            route_index=route_index,
            traffic_manager=traffic_manager,
        )
        checkpoint_path = Path(
            os.environ["TFPP_SINGLE_EXPERT_VEHICLE_CHECKPOINT"]
        ).expanduser()
        checkpoint = _torch_load(checkpoint_path, self.device)
        metadata = checkpoint.get("metadata", {})
        expected_mode = "tfv5_single_post_ensemble_expert_trajectory_vehicle_adapter"
        if metadata.get("mode") != expected_mode:
            raise ValueError(
                f"unexpected single Vehicle checkpoint mode: {metadata.get('mode')!r}"
            )
        expected_upstream = os.environ.get(
            "TFPP_SINGLE_EXPERT_EXPECTED_UPSTREAM", "sensor_only"
        )
        if metadata.get("upstream") != expected_upstream:
            raise ValueError(
                "single Vehicle upstream mismatch: "
                f"checkpoint={metadata.get('upstream')!r} "
                f"expected={expected_upstream!r}"
            )

        adapter_root = Path(
            os.environ.get("ADAPTER_ROOT", "/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826")
        ).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.ensemble_expert_trajectory_adapter import (
            EnsembleExpertTrajectoryAdapter,
        )

        args = metadata.get("args", {})
        model = EnsembleExpertTrajectoryAdapter(
            input_dim=int(metadata["input_dim"]),
            hidden_dim=int(args.get("hidden_dim", 128)),
            maximum_checkpoint_residual=float(
                args.get("maximum_checkpoint_residual", 2.0)
            ),
            maximum_speed_logit_residual=float(
                args.get("maximum_speed_logit_residual", 2.0)
            ),
        ).to(self.device)
        model.load_state_dict(checkpoint["adapter_state"], strict=True)
        model.eval()
        self._single_expert_vehicle_adapter = model
        self._single_expert_input_mean = torch.tensor(
            metadata["input_mean"], dtype=torch.float32, device=self.device
        )
        self._single_expert_input_std = torch.tensor(
            metadata["input_std"], dtype=torch.float32, device=self.device
        ).clamp_min(1e-4)
        self._single_expert_trace_interval = max(
            1, int(os.environ.get("TFPP_SINGLE_EXPERT_TRACE_INTERVAL", "100"))
        )
        print(
            "[SingleExpertVehicle] "
            f"checkpoint={checkpoint_path} epoch={checkpoint.get('epoch')} "
            f"selection={checkpoint.get('selection')} upstream={expected_upstream}",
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
        checkpoint_batch = checkpoint.float().reshape(1, 10, 2)
        speed_batch = speed_probabilities.float().reshape(1, 8)
        features = torch.cat(
            (
                checkpoint_batch.flatten(1),
                speed_batch,
                ego_speed.float().reshape(1, 1),
                target_point.float().reshape(1, 2),
                command.float().reshape(1, 6),
            ),
            dim=1,
        )
        normalized = ((features - self._single_expert_input_mean) /
                      self._single_expert_input_std).clamp(-8.0, 8.0)
        output = self._single_expert_vehicle_adapter(
            normalized, checkpoint_batch, speed_batch
        )
        if self.step % self._single_expert_trace_interval == 0:
            checkpoint_delta = (
                output["checkpoint"] - checkpoint_batch
            ).abs().mean().item()
            speed_delta = (
                output["speed_probabilities"] - speed_batch
            ).abs().mean().item()
            print(
                "[SingleExpertVehicle] "
                f"step={self.step} gate={output['gate'].item():.4f} "
                f"route_delta_mae={checkpoint_delta:.4f} "
                f"speed_prob_delta_mae={speed_delta:.4f}",
                flush=True,
            )
        return output["checkpoint"][0], output["speed_probabilities"][0]
