#!/usr/bin/env python3
"""Sensor-only TFv5 plus a disagreement-aware Filtered Vehicle selector."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from tfpp_ensemble_single_expert_vehicle_bench2drive_agent import (
    EnsembleSingleExpertVehicleBench2DriveAgent,
)


def get_entry_point() -> str:
    return "EnsembleDisagreementFilteredVehicleSelectorBench2DriveAgent"


def _torch_load(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class EnsembleDisagreementFilteredVehicleSelectorBench2DriveAgent(
    EnsembleSingleExpertVehicleBench2DriveAgent
):
    """Selectively blend a frozen Filtered Vehicle proposal into Sensor-only."""

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        sensor_run = Path(os.environ["TFPP_SELECTOR_SENSOR_TRAIN_RUN"]).expanduser()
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
        os.environ["TFPP_SINGLE_EXPERT_VEHICLE_CHECKPOINT"] = os.environ[
            "TFPP_SELECTOR_FILTERED_VEHICLE_CHECKPOINT"
        ]
        super().setup(
            path_to_conf_file,
            route_index=route_index,
            traffic_manager=traffic_manager,
        )

        checkpoint_path = Path(
            os.environ["TFPP_DISAGREEMENT_SELECTOR_CHECKPOINT"]
        ).expanduser()
        checkpoint = _torch_load(checkpoint_path, self.device)
        metadata = checkpoint.get("metadata", {})
        if metadata.get("mode") != "tfv5_disagreement_filtered_vehicle_selector_v1":
            raise ValueError(f"unexpected selector mode: {metadata.get('mode')!r}")
        if metadata.get("upstream") != "sensor_only":
            raise ValueError("selector requires sensor_only upstream")
        if metadata.get("post_adapter") is not False:
            raise ValueError("selector evaluation requires Post Adapter OFF")
        if metadata.get("single_after_ensemble") is not True:
            raise ValueError("selector is not a single after-ensemble model")

        adapter_root = Path(
            os.environ.get(
                "ADAPTER_ROOT",
                "/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826",
            )
        ).expanduser()
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from teach2drive_adapter.disagreement_filtered_vehicle_selector import (
            DisagreementFilteredVehicleSelector,
        )

        args = metadata.get("args", {})
        model = DisagreementFilteredVehicleSelector(
            input_dim=int(metadata["input_dim"]),
            hidden_dim=int(args.get("hidden_dim", 128)),
        ).to(self.device)
        model.load_state_dict(checkpoint["selector_state"], strict=True)
        model.eval()
        self._selector = model
        self._selector_input_mean = torch.tensor(
            metadata["input_mean"], dtype=torch.float32, device=self.device
        )
        self._selector_input_std = torch.tensor(
            metadata["input_std"], dtype=torch.float32, device=self.device
        ).clamp_min(1e-4)
        self._selector_maximum_route_residual = float(
            args.get("maximum_route_residual", 0.5)
        )
        self._selector_trace_interval = max(
            1, int(os.environ.get("TFPP_SELECTOR_TRACE_INTERVAL", "100"))
        )
        print(
            "[DisagreementSelector] "
            f"checkpoint={checkpoint_path} epoch={checkpoint.get('epoch')} "
            f"selection={checkpoint.get('selection')} post=off",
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
        base_checkpoint = checkpoint.float().reshape(1, 10, 2)
        base_probability = speed_probabilities.float().reshape(1, 8)
        filtered_checkpoint, filtered_probability = (
            super()._adapt_ensemble_controller_inputs(
                checkpoint,
                speed_probabilities,
                ego_speed,
                target_point,
                command,
            )
        )
        filtered_checkpoint = filtered_checkpoint.float().reshape(1, 10, 2)
        filtered_probability = filtered_probability.float().reshape(1, 8)

        member_checkpoint = getattr(self, "_ensemble_member_checkpoints", None)
        member_probability = getattr(
            self, "_ensemble_member_speed_probabilities", None
        )
        if member_checkpoint is None or member_probability is None:
            raise RuntimeError("individual TFv5 member predictions are unavailable")
        member_checkpoint = member_checkpoint.float()
        member_probability = member_probability.float()
        if member_checkpoint.shape != (3, 10, 2):
            raise RuntimeError(
                f"unexpected member checkpoint shape: {member_checkpoint.shape}"
            )
        if member_probability.shape != (3, 8):
            raise RuntimeError(
                f"unexpected member probability shape: {member_probability.shape}"
            )

        route_std = member_checkpoint.std(dim=0, correction=0).reshape(1, 10, 2)
        speed_std = member_probability.std(dim=0, correction=0).reshape(1, 8)
        route_delta = (filtered_checkpoint - base_checkpoint).clamp(
            min=-self._selector_maximum_route_residual,
            max=self._selector_maximum_route_residual,
        )
        clipped_filtered_checkpoint = base_checkpoint + route_delta
        speed_delta = filtered_probability - base_probability
        flat_route_std = route_std.flatten(1)
        aggregates = torch.stack(
            (
                flat_route_std.mean(1),
                flat_route_std.max(1).values,
                speed_std.mean(1),
                speed_std.max(1).values,
            ),
            dim=1,
        )
        features = torch.cat(
            (
                base_checkpoint.flatten(1),
                base_probability,
                ego_speed.float().reshape(1, 1),
                target_point.float().reshape(1, 2),
                command.float().reshape(1, 6),
                flat_route_std,
                speed_std,
                route_delta.flatten(1),
                speed_delta,
                aggregates,
            ),
            dim=1,
        )
        normalized = (
            (features - self._selector_input_mean) / self._selector_input_std
        ).clamp(-8.0, 8.0)
        output = self._selector(
            normalized,
            base_checkpoint,
            base_probability,
            clipped_filtered_checkpoint,
            filtered_probability,
            self._selector_maximum_route_residual,
        )
        if self.step % self._selector_trace_interval == 0:
            applied_delta = (
                output["checkpoint"] - base_checkpoint
            ).abs().mean().item()
            print(
                "[DisagreementSelector] "
                f"step={self.step} route_gate={output['route_gate'].item():.4f} "
                f"speed_gate={output['speed_gate'].item():.4f} "
                f"route_disagreement={flat_route_std.mean().item():.4f} "
                f"applied_route_delta={applied_delta:.4f}",
                flush=True,
            )
        return output["checkpoint"][0], output["speed_probability"][0]
