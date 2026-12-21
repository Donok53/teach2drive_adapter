#!/usr/bin/env python3
"""TF++ ensemble with one always-on SE(3) fused adapter per released checkpoint."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from tfpp_sensor_rig_agent import SensorRigAgent


def get_entry_point() -> str:
    return "EnsembleSpatialCalibrationSensorRigAgent"


class EnsembleSpatialCalibrationSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        self._load_ensemble_adapters()
        self._patch_backbones()

    def _load_ensemble_adapters(self) -> None:
        raw = os.environ.get("TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS", "")
        paths = [Path(value).expanduser() for value in raw.split(os.pathsep) if value.strip()]
        if len(paths) != len(self.nets):
            raise ValueError(
                "TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS must contain "
                f"{len(self.nets)} colon-separated paths in TFPP_MODEL_ORDER; got {len(paths)}"
            )
        root = Path(os.environ.get("ADAPTER_ROOT", "/home/byeongjae/code/teach2drive_adapter")).expanduser()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from teach2drive_adapter.train_spatial_calibration_adapter import SpatialCalibrationAdapter

        self._ensemble_calibration = []
        for index, path in enumerate(paths):
            checkpoint = torch.load(path, map_location=self.device)
            metadata = checkpoint["metadata"]
            args = metadata.get("args", {})
            feature_shapes = {
                str(name): tuple(int(value) for value in shape)
                for name, shape in metadata["feature_shapes"].items()
            }
            adapter = SpatialCalibrationAdapter(
                feature_shapes, metadata["actual_pose"], metadata["canonical_pose"],
                actual_fov=float(metadata.get("actual_fov", 110.0)),
                canonical_fov=float(metadata.get("canonical_fov", 110.0)),
                hidden_channels=int(args.get("hidden_channels", 64)),
                actual_lidar_pose=metadata.get("actual_lidar_pose"),
                canonical_lidar_pose=metadata.get("canonical_lidar_pose"),
            ).to(self.device)
            adapter.load_state_dict(checkpoint["model_state"], strict=True)
            adapter.eval()
            self._ensemble_calibration.append(adapter)
            print(
                f"[EnsembleSpatialCalibrationSensorRigAgent] net={index} "
                f"tfpp={Path(metadata.get('tfpp_checkpoint','unknown')).name} "
                f"adapter={path} epoch={checkpoint.get('epoch')}", flush=True,
            )

    def _patch_backbones(self) -> None:
        for index, (net, adapter) in enumerate(zip(self.nets, self._ensemble_calibration)):
            backbone = net.backbone
            original_forward = backbone.forward

            def adapted_forward(*args, _original=original_forward, _adapter=adapter, **kwargs):
                output = _original(*args, **kwargs)
                if not isinstance(output, (tuple, list)) or len(output) < 2:
                    return output
                fused = _adapter.adapt("fused", output[1].float()).to(dtype=output[1].dtype)
                if isinstance(output, tuple):
                    return (output[0], fused, *output[2:])
                result = list(output)
                result[1] = fused
                return result

            backbone.forward = adapted_forward
        print(
            f"[EnsembleSpatialCalibrationSensorRigAgent] patched {len(self.nets)} backbone(s); "
            "checkpoint-specific adapters are always applied with no gate/blend",
            flush=True,
        )
