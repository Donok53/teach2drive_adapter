#!/usr/bin/env python3
"""TF++ agent with an in-model, calibration-driven SE(3) feature canonicalizer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from tfpp_sensor_rig_agent import SensorRigAgent


def get_entry_point() -> str:
    return "SE3FeatureCanonicalizerSensorRigAgent"


def _adapter_root() -> Path:
    return Path(os.environ.get("ADAPTER_ROOT", "/home/byeongjae/code/teach2drive_adapter")).expanduser()


class SE3FeatureCanonicalizerSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        self._load_se3_canonicalizer()
        self._patch_se3_backbones()

    def _load_se3_canonicalizer(self) -> None:
        checkpoint_path = os.environ.get("TFPP_SE3_CANONICALIZER_CHECKPOINT", "")
        if not checkpoint_path:
            raise ValueError("TFPP_SE3_CANONICALIZER_CHECKPOINT is required")
        root = _adapter_root()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from teach2drive_adapter.se3_feature_canonicalizer import MultiStageSE3Canonicalizer

        checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location=self.device)
        metadata = checkpoint.get("metadata", {})
        args = metadata.get("args", {})
        stage_channels = {str(name): int(value) for name, value in metadata.get("stage_channels", {}).items()}
        if not stage_channels:
            raise ValueError("SE(3) checkpoint has no stage_channels")
        self._se3 = MultiStageSE3Canonicalizer(
            stage_channels,
            source_pose=metadata["source_pose"],
            target_pose=metadata["target_pose"],
            source_fov_deg=float(metadata.get("source_fov", 110.0)),
            target_fov_deg=float(metadata.get("target_fov", 110.0)),
            depth_bins=int(args.get("depth_bins", 16)),
            min_depth_m=float(args.get("min_depth", 2.0)),
            max_depth_m=float(args.get("max_depth", 80.0)),
            depth_spacing=str(args.get("depth_spacing", "log")),
            score_hidden_channels=int(args.get("score_hidden_channels", 32)),
            refinement_channels=int(args.get("refinement_channels", 64)),
        ).to(self.device)
        missing, unexpected = self._se3.load_state_dict(checkpoint["model_state"], strict=False)
        if missing or unexpected:
            raise ValueError(f"SE(3) checkpoint mismatch missing={missing} unexpected={unexpected}")
        self._se3.eval()
        self._se3_blend = float(os.environ.get("TFPP_SE3_CANONICALIZER_BLEND", "1.0"))
        self._se3_debug_every = max(0, int(os.environ.get("TFPP_SE3_DEBUG_EVERY", "200")))
        self._se3_calls = 0
        print(
            "[SE3FeatureCanonicalizerSensorRigAgent] loaded "
            f"checkpoint={checkpoint_path} stages={sorted(stage_channels)} blend={self._se3_blend:.3f} "
            f"source_pose={metadata['source_pose']} target_pose={metadata['target_pose']}",
            flush=True,
        )

    def _canonicalize(self, layer_idx: int, image_tokens: torch.Tensor) -> torch.Tensor:
        name = f"layer_{int(layer_idx)}_image"
        if name not in self._se3.stages or self._se3_blend <= 0.0:
            return image_tokens
        canonical, diagnostics = self._se3(name, image_tokens.float())
        canonical = canonical.to(dtype=image_tokens.dtype)
        if self._se3_blend < 1.0:
            canonical = image_tokens + self._se3_blend * (canonical - image_tokens)
        self._se3_calls += 1
        if self._se3_debug_every and self._se3_calls % self._se3_debug_every == 0:
            print(
                f"[tfpp_se3] layer={layer_idx} coverage={float(diagnostics['coverage'].mean()):.3f} "
                f"depth={float(diagnostics['expected_depth_m'].mean()):.2f} "
                f"delta={float((canonical.float() - image_tokens.float()).abs().mean()):.6f}",
                flush=True,
            )
        return canonical

    def _patch_se3_backbones(self) -> None:
        for net in self.nets:
            backbone = net.backbone

            def canonical_fuse_features(image_features, lidar_features, layer_idx, _backbone=backbone):
                idx = int(layer_idx)
                image_tokens = _backbone.avgpool_img(image_features)
                lidar_tokens = _backbone.avgpool_lidar(lidar_features)
                lidar_tokens = _backbone.lidar_channel_to_img[idx](lidar_tokens)
                image_tokens = self._canonicalize(idx, image_tokens)
                image_delta, lidar_delta = _backbone.transformers[idx](image_tokens, lidar_tokens)
                lidar_delta = _backbone.img_channel_to_lidar[idx](lidar_delta)
                image_delta = F.interpolate(
                    image_delta,
                    size=(image_features.shape[2], image_features.shape[3]),
                    mode="bilinear",
                    align_corners=False,
                )
                if _backbone.lidar_video:
                    lidar_delta = F.interpolate(
                        lidar_delta,
                        size=(lidar_features.shape[2], lidar_features.shape[3], lidar_features.shape[4]),
                        mode="trilinear",
                        align_corners=False,
                    )
                else:
                    lidar_delta = F.interpolate(
                        lidar_delta,
                        size=(lidar_features.shape[2], lidar_features.shape[3]),
                        mode="bilinear",
                        align_corners=False,
                    )
                return image_features + image_delta, lidar_features + lidar_delta

            backbone.fuse_features = canonical_fuse_features
        print(f"[SE3FeatureCanonicalizerSensorRigAgent] patched {len(self.nets)} TF++ backbone(s)", flush=True)
