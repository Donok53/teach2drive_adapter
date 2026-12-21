from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from .calibration_conditioning import (
    calibration_delta_ray_features,
    lidar_pose_delta_features,
)


class _ConditionedFeatureResidual(nn.Module):
    """A zero-initialized residual block for fusion-entry feature maps."""

    def __init__(self, channels: int, condition_channels: int, hidden_channels: int) -> None:
        super().__init__()
        channels = int(channels)
        hidden_channels = int(hidden_channels)
        condition_channels = int(condition_channels)
        if channels < 1 or hidden_channels < 1 or condition_channels < 1:
            raise ValueError("feature, condition, and hidden channels must be positive")
        groups = min(16, hidden_channels)
        while hidden_channels % groups:
            groups -= 1
        self.feature_projection = nn.Conv2d(channels, hidden_channels, kernel_size=1)
        self.condition_projection = nn.Conv2d(
            condition_channels, hidden_channels, kernel_size=1, bias=False
        )
        self.body = nn.Sequential(
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.output = nn.Conv2d(hidden_channels, channels, kernel_size=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self, features: torch.Tensor, condition: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 4 or condition.ndim != 4:
            raise ValueError(
                "sensor feature adapters require BCHW feature and condition tensors"
            )
        if condition.shape[0] == 1 and features.shape[0] != 1:
            condition = condition.expand(features.shape[0], -1, -1, -1)
        if condition.shape[0] != features.shape[0] or condition.shape[2:] != features.shape[2:]:
            raise ValueError(
                f"condition shape {tuple(condition.shape)} does not match "
                f"features {tuple(features.shape)}"
            )
        condition = condition.to(device=features.device, dtype=features.dtype)
        hidden = self.feature_projection(features) + self.condition_projection(condition)
        residual = self.output(self.body(hidden))
        return features + residual, residual


class CameraFeatureAdapter(nn.Module):
    """Correct camera fusion-entry features using a spatial SE(3) ray map."""

    condition_channels = 10

    def __init__(
        self,
        channels: int,
        height: int,
        width: int,
        actual_pose: Iterable[float],
        canonical_pose: Iterable[float],
        *,
        actual_fov_deg: float = 110.0,
        canonical_fov_deg: float = 110.0,
        hidden_channels: int = 64,
    ) -> None:
        super().__init__()
        geometry = calibration_delta_ray_features(
            int(height),
            int(width),
            actual_pose,
            canonical_pose,
            actual_fov_deg=float(actual_fov_deg),
            canonical_fov_deg=float(canonical_fov_deg),
        ).permute(2, 0, 1).contiguous()
        self.register_buffer("ray_delta", geometry, persistent=True)
        self.residual = _ConditionedFeatureResidual(
            channels, self.condition_channels, hidden_channels
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        condition = self.ray_delta.unsqueeze(0)
        return self.residual(features, condition)


class LidarDistributionAdapter(nn.Module):
    """Correct ego-frame LiDAR features using observation statistics and mount pose."""

    distribution_channels = 2

    def __init__(
        self,
        channels: int,
        height: int,
        width: int,
        actual_pose: Iterable[float],
        canonical_pose: Iterable[float],
        *,
        hidden_channels: int = 64,
        use_pose_condition: bool = True,
    ) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.use_pose_condition = bool(use_pose_condition)
        if self.use_pose_condition:
            pose = lidar_pose_delta_features(
                self.height, self.width, actual_pose, canonical_pose
            ).permute(2, 0, 1).contiguous()
        else:
            pose = torch.empty(0, self.height, self.width)
        self.register_buffer("pose_delta", pose, persistent=True)
        condition_channels = self.distribution_channels + int(pose.shape[0])
        self.residual = _ConditionedFeatureResidual(
            channels, condition_channels, hidden_channels
        )

    @staticmethod
    def distribution_map(
        lidar_bev: torch.Tensor, output_size: tuple[int, int]
    ) -> torch.Tensor:
        if lidar_bev.ndim != 4:
            raise ValueError(
                f"expected BCHW ego-frame LiDAR BEV, got {tuple(lidar_bev.shape)}"
            )
        density = lidar_bev.float().abs().sum(dim=1, keepdim=True)
        density = torch.log1p(density)
        occupancy = (density > 0).to(dtype=density.dtype)
        density = F.adaptive_avg_pool2d(density, output_size)
        occupancy = F.adaptive_max_pool2d(occupancy, output_size)
        return torch.cat((density, occupancy), dim=1)

    def forward(
        self, features: torch.Tensor, lidar_bev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        condition = self.distribution_map(lidar_bev, (self.height, self.width))
        if self.use_pose_condition:
            pose = self.pose_delta.to(device=condition.device, dtype=condition.dtype)
            pose = pose.unsqueeze(0).expand(condition.shape[0], -1, -1, -1)
            condition = torch.cat((condition, pose), dim=1)
        return self.residual(features, condition)


class MultiStageDisentangledSensorAdapter(nn.Module):
    """Independent camera-geometry and LiDAR-distribution feature adapters."""

    def __init__(
        self,
        stage_channels: dict[str, int],
        *,
        image_anchor_size: tuple[int, int],
        lidar_anchor_size: tuple[int, int],
        actual_camera_pose: Iterable[float],
        canonical_camera_pose: Iterable[float],
        actual_lidar_pose: Iterable[float],
        canonical_lidar_pose: Iterable[float],
        actual_fov_deg: float = 110.0,
        canonical_fov_deg: float = 110.0,
        hidden_channels: int = 64,
        use_lidar_pose_condition: bool = True,
    ) -> None:
        super().__init__()
        image_h, image_w = (int(value) for value in image_anchor_size)
        lidar_h, lidar_w = (int(value) for value in lidar_anchor_size)
        self.stage_channels = {
            str(name): int(channels) for name, channels in stage_channels.items()
        }
        self.camera = nn.ModuleDict(
            {
                name: CameraFeatureAdapter(
                    channels,
                    image_h,
                    image_w,
                    actual_camera_pose,
                    canonical_camera_pose,
                    actual_fov_deg=actual_fov_deg,
                    canonical_fov_deg=canonical_fov_deg,
                    hidden_channels=hidden_channels,
                )
                for name, channels in self.stage_channels.items()
            }
        )
        self.lidar = nn.ModuleDict(
            {
                name: LidarDistributionAdapter(
                    channels,
                    lidar_h,
                    lidar_w,
                    actual_lidar_pose,
                    canonical_lidar_pose,
                    hidden_channels=hidden_channels,
                    use_pose_condition=use_lidar_pose_condition,
                )
                for name, channels in self.stage_channels.items()
            }
        )
        self.camera_enabled = True
        self.lidar_enabled = True
        self._lidar_bev: torch.Tensor | None = None
        self._residual_terms: list[torch.Tensor] = []

    def set_enabled(self, *, camera: bool, lidar: bool) -> None:
        self.camera_enabled = bool(camera)
        self.lidar_enabled = bool(lidar)

    def begin_forward(self, lidar_bev: torch.Tensor) -> None:
        self._lidar_bev = lidar_bev
        self._residual_terms = []

    def end_forward(self) -> None:
        self._lidar_bev = None

    def adapt(
        self,
        stage_name: str,
        image_features: torch.Tensor,
        lidar_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stage_name = str(stage_name)
        if stage_name not in self.stage_channels:
            raise KeyError(f"unknown TF++ fusion stage {stage_name}")
        if image_features.ndim != 4 or lidar_features.ndim != 4:
            raise ValueError(
                "the released all_towns TFv5 adapters require 2D BCHW fusion features"
            )
        if self.camera_enabled:
            image_features, residual = self.camera[stage_name](image_features)
            self._residual_terms.append(residual.abs().mean())
        if self.lidar_enabled:
            if self._lidar_bev is None:
                raise RuntimeError("begin_forward(lidar_bev) was not called")
            lidar_features, residual = self.lidar[stage_name](
                lidar_features, self._lidar_bev
            )
            self._residual_terms.append(residual.abs().mean())
        return image_features, lidar_features

    def residual_l1(self, reference: torch.Tensor) -> torch.Tensor:
        if not self._residual_terms:
            return reference.new_zeros(())
        return torch.stack(self._residual_terms).mean()


class FeatureOnlyPostAdapter(nn.Module):
    """A narrow final residual with no repeated SE(3) conditioning."""

    def __init__(self, channels: int = 1512, hidden_channels: int = 64) -> None:
        super().__init__()
        hidden_channels = int(hidden_channels)
        groups = min(16, hidden_channels)
        while hidden_channels % groups:
            groups -= 1
        self.projection = nn.Conv2d(int(channels), hidden_channels, kernel_size=1)
        self.body = nn.Sequential(
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.output = nn.Conv2d(hidden_channels, int(channels), kernel_size=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = self.output(self.body(self.projection(features)))
        return features + residual, residual


@dataclass
class InstalledSensorFeatureAdapters:
    backbone_forward: object
    gpt_forwards: list[object]


def install_sensor_feature_adapters(
    net: nn.Module, adapters: MultiStageDisentangledSensorAdapter
) -> InstalledSensorFeatureAdapters:
    """Patch only fusion inputs; all released TF++ operations remain intact."""

    backbone = net.backbone
    original_backbone_forward = backbone.forward

    def adapted_backbone_forward(module, image, lidar):
        adapters.begin_forward(lidar)
        try:
            return original_backbone_forward(image, lidar)
        finally:
            adapters.end_forward()

    backbone.forward = types.MethodType(adapted_backbone_forward, backbone)
    originals: list[object] = []
    for index, gpt in enumerate(backbone.transformers):
        original = gpt.forward
        originals.append(original)
        stage_name = f"layer_{index}"

        def adapted_gpt_forward(
            module,
            image_tensor,
            lidar_tensor,
            *,
            _stage=stage_name,
            _original=original,
        ):
            image_tensor, lidar_tensor = adapters.adapt(
                _stage, image_tensor, lidar_tensor
            )
            return _original(image_tensor, lidar_tensor)

        gpt.forward = types.MethodType(adapted_gpt_forward, gpt)
    return InstalledSensorFeatureAdapters(original_backbone_forward, originals)


def restore_sensor_feature_adapters(
    net: nn.Module, installed: InstalledSensorFeatureAdapters
) -> None:
    net.backbone.forward = installed.backbone_forward
    for gpt, original in zip(net.backbone.transformers, installed.gpt_forwards):
        gpt.forward = original
