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
    plucker_delta_ray_features,
)
from .se3_feature_canonicalizer import SE3EpipolarFeatureCanonicalizer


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
    """Correct camera fusion-entry features using calibration-aware geometry.

    ``delta10`` and ``plucker_delta6`` preserve the original conditioned
    residual paths. ``depth_warp`` first samples the shifted feature along the
    calibration-defined epipolar curve, learns a per-pixel depth distribution,
    and then applies a zero-initialized residual refinement.  It therefore
    uses depth to move features rather than merely concatenating depth as a
    condition channel.
    """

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
        condition_mode: str = "delta10",
        depth_bins: int = 16,
        min_depth_m: float = 2.0,
        max_depth_m: float = 80.0,
        depth_spacing: str = "log",
    ) -> None:
        super().__init__()
        condition_mode = str(condition_mode)
        self.condition_mode = condition_mode
        if condition_mode == "depth_warp":
            self.condition_channels = 0
            self.depth_warp = SE3EpipolarFeatureCanonicalizer(
                channels,
                source_pose=actual_pose,
                target_pose=canonical_pose,
                source_fov_deg=float(actual_fov_deg),
                target_fov_deg=float(canonical_fov_deg),
                depth_bins=int(depth_bins),
                min_depth_m=float(min_depth_m),
                max_depth_m=float(max_depth_m),
                depth_spacing=str(depth_spacing),
                score_hidden_channels=max(16, int(hidden_channels) // 2),
                refinement_channels=int(hidden_channels),
            )
            return
        builders = {
            "delta10": calibration_delta_ray_features,
            "plucker_delta6": plucker_delta_ray_features,
        }
        if condition_mode not in builders:
            raise ValueError(
                f"unknown camera condition mode {condition_mode!r}; "
                f"expected one of {tuple(builders)}"
            )
        geometry = builders[condition_mode](
            int(height),
            int(width),
            actual_pose,
            canonical_pose,
            actual_fov_deg=float(actual_fov_deg),
            canonical_fov_deg=float(canonical_fov_deg),
        ).permute(2, 0, 1).contiguous()
        self.condition_channels = int(geometry.shape[0])
        self.register_buffer("ray_delta", geometry, persistent=True)
        self.residual = _ConditionedFeatureResidual(
            channels, self.condition_channels, hidden_channels
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.condition_mode == "depth_warp":
            adapted, _diagnostics = self.depth_warp(features)
            return adapted, adapted - features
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


class _LidarObservationDeltaPredictor(nn.Module):
    """Predict canonical-vs-shifted observation deltas from deployable inputs."""

    output_channels = 3

    def __init__(
        self,
        feature_channels: int,
        condition_channels: int,
        hidden_channels: int,
        output_channels: int = 3,
    ) -> None:
        super().__init__()
        feature_channels = int(feature_channels)
        condition_channels = int(condition_channels)
        hidden_channels = int(hidden_channels)
        output_channels = int(output_channels)
        if output_channels < 1:
            raise ValueError("delta predictor output channels must be positive")
        groups = min(16, hidden_channels)
        while hidden_channels % groups:
            groups -= 1
        self.feature_projection = nn.Conv2d(
            feature_channels, hidden_channels, kernel_size=1
        )
        self.condition_projection = (
            nn.Conv2d(condition_channels, hidden_channels, kernel_size=1, bias=False)
            if condition_channels > 0
            else None
        )
        self.body = nn.Sequential(
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.output = nn.Conv2d(
            hidden_channels, output_channels, kernel_size=1
        )
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self, features: torch.Tensor, condition: torch.Tensor | None = None
    ) -> torch.Tensor:
        hidden = self.feature_projection(features)
        if self.condition_projection is not None:
            if condition is None:
                raise ValueError("delta predictor requires its configured condition")
            hidden = hidden + self.condition_projection(condition)
        return self.output(self.body(hidden))


class LidarGeometryObservationDeltaAdapter(nn.Module):
    """Canonicalize LiDAR features using geometry and predicted observation deltas.

    Runtime inputs are limited to the shifted ego-frame BEV and the known mount
    transform.  During paired training only, the canonical BEV supervises three
    predicted maps: density delta, canonical-only occupancy, and shifted-only
    occupancy.  The canonical BEV is never required by the forward path used at
    deployment.
    """

    distribution_channels = 2
    pose_channels = 6
    predicted_delta_channels = 3

    def __init__(
        self,
        channels: int,
        height: int,
        width: int,
        actual_pose: Iterable[float],
        canonical_pose: Iterable[float],
        *,
        hidden_channels: int = 64,
    ) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        pose = lidar_pose_delta_features(
            self.height, self.width, actual_pose, canonical_pose
        ).permute(2, 0, 1).contiguous()
        self.register_buffer("pose_delta", pose, persistent=True)
        base_condition_channels = self.distribution_channels + self.pose_channels
        self.delta_predictor = _LidarObservationDeltaPredictor(
            channels, base_condition_channels, hidden_channels
        )
        self.residual = _ConditionedFeatureResidual(
            channels,
            base_condition_channels + self.predicted_delta_channels,
            hidden_channels,
        )

    @staticmethod
    def distribution_map(
        lidar_bev: torch.Tensor, output_size: tuple[int, int]
    ) -> torch.Tensor:
        return LidarDistributionAdapter.distribution_map(lidar_bev, output_size)

    @staticmethod
    def _balanced_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        positives = target.detach().sum()
        if float(positives) <= 0.0:
            return F.binary_cross_entropy_with_logits(logits, target)
        negatives = target.numel() - positives
        positive_weight = (negatives / positives.clamp_min(1.0)).clamp(1.0, 20.0)
        return F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=positive_weight
        )

    def forward(
        self,
        features: torch.Tensor,
        lidar_bev: torch.Tensor,
        canonical_lidar_bev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        shifted_distribution = self.distribution_map(
            lidar_bev, (self.height, self.width)
        ).to(device=features.device, dtype=features.dtype)
        pose = self.pose_delta.to(device=features.device, dtype=features.dtype)
        pose = pose.unsqueeze(0).expand(features.shape[0], -1, -1, -1)
        base_condition = torch.cat((shifted_distribution, pose), dim=1)

        prediction = self.delta_predictor(features, base_condition)
        predicted_condition = torch.cat(
            (
                prediction[:, 0:1],
                torch.sigmoid(prediction[:, 1:2]),
                torch.sigmoid(prediction[:, 2:3]),
            ),
            dim=1,
        )
        adapted, residual = self.residual(
            features, torch.cat((base_condition, predicted_condition), dim=1)
        )

        auxiliary: dict[str, torch.Tensor] = {}
        if canonical_lidar_bev is not None:
            canonical_distribution = self.distribution_map(
                canonical_lidar_bev, (self.height, self.width)
            ).to(device=features.device, dtype=features.dtype)
            shifted_density, shifted_occupancy = shifted_distribution.split(1, dim=1)
            canonical_density, canonical_occupancy = canonical_distribution.split(1, dim=1)
            density_delta = canonical_density - shifted_density
            missing = (canonical_occupancy - shifted_occupancy).clamp(0.0, 1.0)
            extra = (shifted_occupancy - canonical_occupancy).clamp(0.0, 1.0)
            auxiliary = {
                "density_delta": F.smooth_l1_loss(
                    prediction[:, 0:1], density_delta
                ),
                "missing": self._balanced_bce(prediction[:, 1:2], missing),
                "extra": self._balanced_bce(prediction[:, 2:3], extra),
            }
        return adapted, residual, auxiliary


class LidarSignedObservationDelta2Adapter(nn.Module):
    """Two-channel LiDAR correction hint with paired D/O used only as targets.

    The shifted density and occupancy maps are not concatenated to the adapter
    condition.  They are computed only during paired training to construct the
    signed canonical-minus-shifted targets ``[delta density, delta occupancy]``.
    At runtime the predictor consumes the already-encoded shifted LiDAR feature,
    and the residual adapter consumes only its two
    predicted difference maps. No SE(3), shifted D/O, or canonical observation
    is supplied as an inference-time condition.
    """

    predicted_delta_channels = 2

    def __init__(
        self,
        channels: int,
        height: int,
        width: int,
        actual_pose: Iterable[float],
        canonical_pose: Iterable[float],
        *,
        hidden_channels: int = 64,
    ) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.delta_predictor = _LidarObservationDeltaPredictor(
            channels,
            0,
            hidden_channels,
            output_channels=self.predicted_delta_channels,
        )
        self.residual = _ConditionedFeatureResidual(
            channels, self.predicted_delta_channels, hidden_channels
        )

    @staticmethod
    def distribution_map(
        lidar_bev: torch.Tensor, output_size: tuple[int, int]
    ) -> torch.Tensor:
        return LidarDistributionAdapter.distribution_map(lidar_bev, output_size)

    @staticmethod
    def _weighted_signed_occupancy_loss(
        prediction: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        # Unchanged cells dominate the grid. Give changed cells additional
        # weight while retaining the signed {-1, 0, +1} two-channel contract.
        element = F.smooth_l1_loss(prediction, target, reduction="none")
        weight = 1.0 + 4.0 * (target != 0).to(dtype=element.dtype)
        return (element * weight).sum() / weight.sum().clamp_min(1.0)

    def forward(
        self,
        features: torch.Tensor,
        lidar_bev: torch.Tensor,
        canonical_lidar_bev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        raw_prediction = self.delta_predictor(features)
        predicted_delta = torch.cat(
            (raw_prediction[:, 0:1], torch.tanh(raw_prediction[:, 1:2])),
            dim=1,
        )
        adapted, residual = self.residual(features, predicted_delta)

        auxiliary: dict[str, torch.Tensor] = {}
        if canonical_lidar_bev is not None:
            shifted_distribution = self.distribution_map(
                lidar_bev, (self.height, self.width)
            ).to(device=features.device, dtype=features.dtype)
            canonical_distribution = self.distribution_map(
                canonical_lidar_bev, (self.height, self.width)
            ).to(device=features.device, dtype=features.dtype)
            signed_delta = canonical_distribution - shifted_distribution
            auxiliary = {
                "density_delta": F.smooth_l1_loss(
                    raw_prediction[:, 0:1], signed_delta[:, 0:1]
                ),
                "occupancy_delta": self._weighted_signed_occupancy_loss(
                    predicted_delta[:, 1:2], signed_delta[:, 1:2]
                ),
            }
        return adapted, residual, auxiliary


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
        camera_condition_mode: str = "delta10",
        camera_depth_bins: int = 16,
        camera_min_depth_m: float = 2.0,
        camera_max_depth_m: float = 80.0,
        camera_depth_spacing: str = "log",
        lidar_condition_mode: str = "distribution",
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
                    condition_mode=camera_condition_mode,
                    depth_bins=camera_depth_bins,
                    min_depth_m=camera_min_depth_m,
                    max_depth_m=camera_max_depth_m,
                    depth_spacing=camera_depth_spacing,
                )
                for name, channels in self.stage_channels.items()
            }
        )
        self.lidar_condition_mode = str(lidar_condition_mode)
        if self.lidar_condition_mode not in {
            "distribution",
            "geometry_delta",
            "signed_delta2",
        }:
            raise ValueError(
                f"unknown LiDAR condition mode {self.lidar_condition_mode!r}"
            )
        if self.lidar_condition_mode == "signed_delta2":
            if use_lidar_pose_condition:
                raise ValueError("signed_delta2 intentionally excludes LiDAR SE(3)")
            self.lidar = nn.ModuleDict(
                {
                    name: LidarSignedObservationDelta2Adapter(
                        channels,
                        lidar_h,
                        lidar_w,
                        actual_lidar_pose,
                        canonical_lidar_pose,
                        hidden_channels=hidden_channels,
                    )
                    for name, channels in self.stage_channels.items()
                }
            )
        elif self.lidar_condition_mode == "geometry_delta":
            if not use_lidar_pose_condition:
                raise ValueError("geometry_delta requires the known LiDAR pose condition")
            self.lidar = nn.ModuleDict(
                {
                    name: LidarGeometryObservationDeltaAdapter(
                        channels,
                        lidar_h,
                        lidar_w,
                        actual_lidar_pose,
                        canonical_lidar_pose,
                        hidden_channels=hidden_channels,
                    )
                    for name, channels in self.stage_channels.items()
                }
            )
        else:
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
        self._canonical_lidar_bev: torch.Tensor | None = None
        self._residual_terms: list[torch.Tensor] = []
        self._lidar_auxiliary_terms: list[dict[str, torch.Tensor]] = []

    def set_enabled(self, *, camera: bool, lidar: bool) -> None:
        self.camera_enabled = bool(camera)
        self.lidar_enabled = bool(lidar)

    def set_lidar_auxiliary_target(
        self, canonical_lidar_bev: torch.Tensor | None
    ) -> None:
        self._canonical_lidar_bev = canonical_lidar_bev

    def begin_forward(self, lidar_bev: torch.Tensor) -> None:
        self._lidar_bev = lidar_bev
        self._residual_terms = []
        self._lidar_auxiliary_terms = []

    def end_forward(self) -> None:
        self._lidar_bev = None
        self._canonical_lidar_bev = None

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
            if self.lidar_condition_mode in {"geometry_delta", "signed_delta2"}:
                lidar_features, residual, auxiliary = self.lidar[stage_name](
                    lidar_features, self._lidar_bev, self._canonical_lidar_bev
                )
                if auxiliary:
                    self._lidar_auxiliary_terms.append(auxiliary)
            else:
                lidar_features, residual = self.lidar[stage_name](
                    lidar_features, self._lidar_bev
                )
            self._residual_terms.append(residual.abs().mean())
        return image_features, lidar_features

    def residual_l1(self, reference: torch.Tensor) -> torch.Tensor:
        if not self._residual_terms:
            return reference.new_zeros(())
        return torch.stack(self._residual_terms).mean()

    def lidar_auxiliary_losses(
        self, reference: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        names = ("density_delta", "occupancy_delta", "missing", "extra")
        if not self._lidar_auxiliary_terms:
            return {name: reference.new_zeros(()) for name in names}
        result = {}
        for name in names:
            values = [term[name] for term in self._lidar_auxiliary_terms if name in term]
            result[name] = torch.stack(values).mean() if values else reference.new_zeros(())
        return result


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
