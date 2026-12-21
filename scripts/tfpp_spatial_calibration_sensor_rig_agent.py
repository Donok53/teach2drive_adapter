#!/usr/bin/env python3
"""TF++ agent with an always-on spatial SE(3) feature canonicalizer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from tfpp_sensor_rig_agent import SensorRigAgent


def get_entry_point() -> str:
    return "SpatialCalibrationSensorRigAgent"


class SpatialCalibrationSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        self._load_spatial_calibration_adapter()
        self._patch_backbones()

    def _load_spatial_calibration_adapter(self) -> None:
        checkpoint_path = os.environ.get("TFPP_SPATIAL_CALIBRATION_CHECKPOINT", "")
        if not checkpoint_path:
            raise ValueError("TFPP_SPATIAL_CALIBRATION_CHECKPOINT is required")
        root = Path(os.environ.get("ADAPTER_ROOT", "/home/byeongjae/code/teach2drive_adapter")).expanduser()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from teach2drive_adapter.train_spatial_calibration_adapter import SpatialCalibrationAdapter

        checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location=self.device)
        metadata = checkpoint["metadata"]
        args = metadata.get("args", {})
        feature_shapes = {
            str(name): tuple(int(value) for value in shape)
            for name, shape in metadata["feature_shapes"].items()
        }
        self._spatial_calibration = SpatialCalibrationAdapter(
            feature_shapes,
            metadata["actual_pose"],
            metadata["canonical_pose"],
            actual_fov=float(metadata.get("actual_fov", 110.0)),
            canonical_fov=float(metadata.get("canonical_fov", 110.0)),
            hidden_channels=int(args.get("hidden_channels", 64)),
            actual_lidar_pose=metadata.get("actual_lidar_pose"),
            canonical_lidar_pose=metadata.get("canonical_lidar_pose"),
        ).to(self.device)
        self._spatial_calibration.load_state_dict(checkpoint["model_state"], strict=True)
        self._spatial_calibration.eval()
        self._spatial_feature_names = set(feature_shapes)
        print(
            "[SpatialCalibrationSensorRigAgent] loaded always-on adapter "
            f"checkpoint={checkpoint_path} features={sorted(self._spatial_feature_names)}",
            flush=True,
        )

    def _adapt(self, name: str, features: torch.Tensor) -> torch.Tensor:
        if name not in self._spatial_feature_names:
            return features
        with torch.no_grad():
            return self._spatial_calibration.adapt(name, features.float()).to(dtype=features.dtype)

    def _patch_backbones(self) -> None:
        for net in self.nets:
            backbone = net.backbone
            original_forward = backbone.forward

            def adapted_fuse_features(image_features, lidar_features, layer_idx, _backbone=backbone):
                idx = int(layer_idx)
                image_tokens = _backbone.avgpool_img(image_features)
                lidar_tokens = _backbone.avgpool_lidar(lidar_features)
                lidar_tokens = _backbone.lidar_channel_to_img[idx](lidar_tokens)
                image_tokens = self._adapt(f"layer_{idx}_image", image_tokens)
                image_layer, lidar_layer = _backbone.transformers[idx](image_tokens, lidar_tokens)
                lidar_layer = _backbone.img_channel_to_lidar[idx](lidar_layer)
                image_layer = F.interpolate(
                    image_layer, size=image_features.shape[2:], mode="bilinear", align_corners=False
                )
                if _backbone.lidar_video:
                    lidar_layer = F.interpolate(
                        lidar_layer, size=lidar_features.shape[2:], mode="trilinear", align_corners=False
                    )
                else:
                    lidar_layer = F.interpolate(
                        lidar_layer, size=lidar_features.shape[2:], mode="bilinear", align_corners=False
                    )
                return image_features + image_layer, lidar_features + lidar_layer

            if any(name.startswith("layer_") for name in self._spatial_feature_names):
                backbone.fuse_features = adapted_fuse_features

            def adapted_forward(*args, _original=original_forward, **kwargs):
                output = _original(*args, **kwargs)
                if "fused" not in self._spatial_feature_names or not isinstance(output, (tuple, list)) or len(output) < 2:
                    return output
                fused = self._adapt("fused", output[1])
                if isinstance(output, tuple):
                    return (output[0], fused, *output[2:])
                result = list(output)
                result[1] = fused
                return result

            backbone.forward = adapted_forward
        print(
            f"[SpatialCalibrationSensorRigAgent] patched {len(self.nets)} backbone(s); "
            "adapter is applied on every frame with no gate or blend",
            flush=True,
        )
