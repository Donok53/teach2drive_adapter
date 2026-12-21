#!/usr/bin/env python3
"""Bench2Drive agent for Sensor-only TFv5 plus one advantage-filtered adapter."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from tfpp_ensemble_disentangled_sensor_feature_bench2drive_agent import (
    EnsembleDisentangledSensorFeatureBench2DriveAgent,
)


def get_entry_point() -> str:
    return "EnsembleSensorAdvantageBehaviorBench2DriveAgent"


def _torch_load(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class EnsembleSensorAdvantageBehaviorBench2DriveAgent(
    EnsembleDisentangledSensorFeatureBench2DriveAgent
):
    """Adapt ensemble-mean route and speed before the unchanged native PID."""

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        sensor_run = Path(os.environ["TFPP_ADVANTAGE_SENSOR_TRAIN_RUN"]).expanduser()
        model_names = ("model_0030_1", "model_0030_0", "model_0030_2")
        sensor_paths = [
            sensor_run / "train" / "sensor_only" / model / "best_model.pt"
            for model in model_names
        ]
        missing = [str(path) for path in sensor_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing Sensor-only checkpoints: {missing}")

        os.environ["TFPP_ENSEMBLE_DISENTANGLED_CHECKPOINTS"] = ":".join(
            str(path) for path in sensor_paths
        )
        os.environ["TFPP_DISENTANGLED_DISABLE_POST"] = "1"
        super().setup(
            path_to_conf_file,
            route_index=route_index,
            traffic_manager=traffic_manager,
        )

        checkpoint_path = Path(
            os.environ["TFPP_ADVANTAGE_BEHAVIOR_CHECKPOINT"]
        ).expanduser()
        checkpoint = _torch_load(checkpoint_path, self.device)
        metadata = checkpoint.get("metadata", {})
        expected_mode = "tfv5_single_advantage_filtered_expert_behavior_adapter_v1"
        if metadata.get("mode") != expected_mode:
            raise ValueError(
                f"unexpected Behavior Adapter mode: {metadata.get('mode')!r}"
            )
        if metadata.get("upstream") != "sensor_only":
            raise ValueError(
                f"expected sensor_only upstream, got {metadata.get('upstream')!r}"
            )
        if metadata.get("post_adapter") is not False:
            raise ValueError("this evaluation requires Post Adapter OFF")
        if metadata.get("single_after_ensemble") is not True:
            raise ValueError("checkpoint is not a single after-ensemble adapter")

        adapter_root = Path(
            os.environ.get(
                "ADAPTER_ROOT",
                "/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826",
            )
        ).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.advantage_filtered_behavior_adapter import (
            AdvantageFilteredBehaviorAdapter,
        )

        args = metadata.get("args", {})
        model = AdvantageFilteredBehaviorAdapter(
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
        self._behavior_adapter = model
        self._behavior_input_mean = torch.tensor(
            metadata["input_mean"], dtype=torch.float32, device=self.device
        )
        self._behavior_input_std = torch.tensor(
            metadata["input_std"], dtype=torch.float32, device=self.device
        ).clamp_min(1e-4)
        self._behavior_trace_interval = max(
            1, int(os.environ.get("TFPP_ADVANTAGE_TRACE_INTERVAL", "100"))
        )
        print(
            "[AdvantageBehavior] "
            f"checkpoint={checkpoint_path} epoch={checkpoint.get('epoch')} "
            f"selection={checkpoint.get('selection')} upstream=sensor_only post=off",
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
        normalized = (
            (features - self._behavior_input_mean) / self._behavior_input_std
        ).clamp(-8.0, 8.0)
        output = self._behavior_adapter(
            normalized, checkpoint_batch, speed_batch
        )
        if self.step % self._behavior_trace_interval == 0:
            route_delta = (output["checkpoint"] - checkpoint_batch).abs().mean().item()
            speed_delta = (
                output["speed_probabilities"] - speed_batch
            ).abs().mean().item()
            print(
                "[AdvantageBehavior] "
                f"step={self.step} route_gate={output['route_gate'].item():.4f} "
                f"speed_gate={output['speed_gate'].item():.4f} "
                f"route_delta_mae={route_delta:.4f} "
                f"speed_prob_delta_mae={speed_delta:.4f}",
                flush=True,
            )
        return output["checkpoint"][0], output["speed_probabilities"][0]
