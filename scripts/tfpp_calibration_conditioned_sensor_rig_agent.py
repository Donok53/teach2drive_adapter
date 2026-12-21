#!/usr/bin/env python3
"""TF++ agent whose fusion Transformer positions consume camera calibration."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from tfpp_sensor_rig_agent import SensorRigAgent


def get_entry_point() -> str:
    return "CalibrationConditionedSensorRigAgent"


def _pose_env(name: str):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    values = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if len(values) != 6:
        raise ValueError(f"{name} must contain x,y,z,roll,pitch,yaw")
    return values


class CalibrationConditionedSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        self._load_calibration_conditioner()
        self._patch_fusion_transformers()

    def _load_calibration_conditioner(self) -> None:
        checkpoint_path = os.environ.get("TFPP_CALIBRATION_CONDITIONER_CHECKPOINT", "")
        if not checkpoint_path:
            raise ValueError("TFPP_CALIBRATION_CONDITIONER_CHECKPOINT is required")
        root = Path(os.environ.get("ADAPTER_ROOT", "/home/byeongjae/code/teach2drive_adapter")).expanduser()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from teach2drive_adapter.calibration_conditioning import MultiStageCalibrationConditioner

        checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location=self.device)
        metadata = checkpoint.get("metadata", {})
        args = metadata.get("args", {})
        self._calibration = MultiStageCalibrationConditioner(
            {str(name): int(channels) for name, channels in metadata["stage_channels"].items()},
            actual_pose=metadata["actual_pose"],
            canonical_pose=metadata["canonical_pose"],
            actual_fov_deg=float(metadata.get("actual_fov", 110.0)),
            canonical_fov_deg=float(metadata.get("canonical_fov", 110.0)),
            hidden_dim=int(args.get("hidden_dim", 64)),
        ).to(self.device)
        self._calibration.load_state_dict(checkpoint["model_state"], strict=True)
        self._calibration.eval()
        self._runtime_pose = _pose_env("TFPP_CAMERA_CALIBRATION_POSE")
        self._runtime_fov = float(os.environ.get("TFPP_CAMERA_CALIBRATION_FOV", metadata.get("actual_fov", 110.0)))
        self._calibration_calls = 0
        self._calibration_debug_every = max(0, int(os.environ.get("TFPP_CALIBRATION_DEBUG_EVERY", "200")))
        print(
            "[CalibrationConditionedSensorRigAgent] loaded "
            f"checkpoint={checkpoint_path} runtime_pose={self._runtime_pose or metadata['actual_pose']} "
            f"runtime_fov={self._runtime_fov}",
            flush=True,
        )

    def _patch_fusion_transformers(self) -> None:
        from teach2drive_adapter.calibration_conditioning import calibration_conditioned_gpt_forward

        for net in self.nets:
            for index, gpt in enumerate(net.backbone.transformers):
                name = f"layer_{index}_image"

                def conditioned_forward(image_tensor, lidar_tensor, _gpt=gpt, _name=name):
                    bias = self._calibration(
                        _name,
                        int(image_tensor.shape[-2]),
                        int(image_tensor.shape[-1]),
                        actual_pose=self._runtime_pose,
                        actual_fov_deg=self._runtime_fov,
                        device=image_tensor.device,
                        dtype=image_tensor.dtype,
                    )
                    self._calibration_calls += 1
                    if self._calibration_debug_every and self._calibration_calls % self._calibration_debug_every == 0:
                        print(
                            f"[tfpp_calibration] stage={_name} bias_abs={float(bias.float().abs().mean()):.6f}",
                            flush=True,
                        )
                    return calibration_conditioned_gpt_forward(_gpt, image_tensor, lidar_tensor, bias)

                gpt.forward = conditioned_forward
        print(
            f"[CalibrationConditionedSensorRigAgent] patched {len(self.nets) * 4} fusion GPT block(s)",
            flush=True,
        )
