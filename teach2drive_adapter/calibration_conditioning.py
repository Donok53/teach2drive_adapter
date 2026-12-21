from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn

from .se3_feature_canonicalizer import carla_pose_matrix


def lidar_pose_delta_features(
    height: int,
    width: int,
    actual_pose: Iterable[float] | torch.Tensor,
    canonical_pose: Iterable[float] | torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a per-token six-channel relative LiDAR SE(3) condition.

    CARLA Garage stores both physical clouds in the ego frame, so the known
    extrinsic is a condition for learning the visibility/density residual, not
    a request to translate an already ego-frame point cloud.  Translation is
    normalized by 10 metres and relative rotation is represented as the three
    skew-symmetric components of the relative rotation matrix.
    """

    height, width = int(height), int(width)
    if height < 2 or width < 2:
        raise ValueError(f"invalid token grid {(height, width)}")
    actual = carla_pose_matrix(actual_pose, device=device, dtype=dtype)
    canonical = carla_pose_matrix(canonical_pose, device=device, dtype=dtype)
    translation = (actual[:3, 3] - canonical[:3, 3]) / 10.0
    relative_rotation = canonical[:3, :3].transpose(0, 1) @ actual[:3, :3]
    rotation = 0.5 * torch.stack(
        (
            relative_rotation[2, 1] - relative_rotation[1, 2],
            relative_rotation[0, 2] - relative_rotation[2, 0],
            relative_rotation[1, 0] - relative_rotation[0, 1],
        )
    )
    condition = torch.cat((translation, rotation), dim=0)
    return condition.view(1, 1, 6).expand(height, width, 6).contiguous()


def calibration_delta_ray_features(
    height: int,
    width: int,
    actual_pose: Iterable[float] | torch.Tensor,
    canonical_pose: Iterable[float] | torch.Tensor,
    *,
    actual_fov_deg: float = 110.0,
    canonical_fov_deg: float = 110.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return per-token calibration deltas in the ego frame.

    The returned tensor is ``[H,W,10]`` and contains camera-origin delta,
    ray-direction delta, Pluecker-moment delta, and log focal-ratio.  It is
    exactly zero for the canonical calibration, preserving released TF++.
    """

    height, width = int(height), int(width)
    if height < 2 or width < 2:
        raise ValueError(f"invalid token grid {(height, width)}")
    actual = carla_pose_matrix(actual_pose, device=device, dtype=dtype)
    canonical = carla_pose_matrix(canonical_pose, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )

    def rays(fov_deg: float, rotation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        focal = float(width) / (2.0 * math.tan(math.radians(float(fov_deg)) / 2.0))
        cx, cy = (width - 1.0) * 0.5, (height - 1.0) * 0.5
        camera = torch.stack(
            (
                torch.ones_like(xx),
                (xx - cx) / focal,
                (cy - yy) / focal,
            ),
            dim=-1,
        )
        camera = camera / torch.linalg.vector_norm(camera, dim=-1, keepdim=True).clamp_min(1e-6)
        ego = torch.einsum("ij,hwj->hwi", rotation, camera)
        ego = ego / torch.linalg.vector_norm(ego, dim=-1, keepdim=True).clamp_min(1e-6)
        return ego, torch.tensor(focal, device=device, dtype=dtype)

    actual_ray, actual_focal = rays(actual_fov_deg, actual[:3, :3])
    canonical_ray, canonical_focal = rays(canonical_fov_deg, canonical[:3, :3])
    actual_origin = actual[:3, 3].view(1, 1, 3).expand(height, width, -1)
    canonical_origin = canonical[:3, 3].view(1, 1, 3).expand(height, width, -1)
    origin_delta = (actual_origin - canonical_origin) / 10.0
    direction_delta = actual_ray - canonical_ray
    actual_moment = torch.linalg.cross(actual_origin, actual_ray, dim=-1)
    canonical_moment = torch.linalg.cross(canonical_origin, canonical_ray, dim=-1)
    moment_delta = (actual_moment - canonical_moment) / 10.0
    focal_delta = torch.log(actual_focal / canonical_focal).view(1, 1, 1).expand(height, width, 1)
    return torch.cat((origin_delta, direction_delta, moment_delta, focal_delta), dim=-1)


def plucker_delta_ray_features(
    height: int,
    width: int,
    actual_pose: Iterable[float] | torch.Tensor,
    canonical_pose: Iterable[float] | torch.Tensor,
    *,
    actual_fov_deg: float = 110.0,
    canonical_fov_deg: float = 110.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the six-channel relative Pluecker ray condition ``[delta d, delta m]``.

    This is the compact camera representation commonly used by ray-conditioned
    models.  Intrinsics and extrinsic rotation are encoded by the per-token ray
    direction ``d``; extrinsic translation is encoded by the line moment
    ``m = o x d``.  Keeping this as a separate function preserves the legacy
    ten-channel checkpoints produced by :func:`calibration_delta_ray_features`.
    """

    delta10 = calibration_delta_ray_features(
        height,
        width,
        actual_pose,
        canonical_pose,
        actual_fov_deg=actual_fov_deg,
        canonical_fov_deg=canonical_fov_deg,
        device=device,
        dtype=dtype,
    )
    # delta10 = [delta origin(3), delta direction(3),
    #            delta Pluecker moment(3), delta log focal(1)].
    return torch.cat((delta10[..., 3:6], delta10[..., 6:9]), dim=-1)


class CalibrationRayEncoder(nn.Module):
    """Encode known camera calibration as an additive TF++ image-token bias."""

    feature_dim = 10

    def __init__(
        self,
        channels: int,
        actual_pose: Iterable[float],
        canonical_pose: Iterable[float],
        *,
        actual_fov_deg: float = 110.0,
        canonical_fov_deg: float = 110.0,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.actual_pose = tuple(float(value) for value in actual_pose)
        self.canonical_pose = tuple(float(value) for value in canonical_pose)
        self.actual_fov_deg = float(actual_fov_deg)
        self.canonical_fov_deg = float(canonical_fov_deg)
        self.net = nn.Sequential(
            nn.Linear(self.feature_dim, int(hidden_dim), bias=False),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.channels, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        height: int,
        width: int,
        *,
        actual_pose: Iterable[float] | torch.Tensor | None = None,
        actual_fov_deg: float | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        geometry = calibration_delta_ray_features(
            height,
            width,
            self.actual_pose if actual_pose is None else actual_pose,
            self.canonical_pose,
            actual_fov_deg=self.actual_fov_deg if actual_fov_deg is None else actual_fov_deg,
            canonical_fov_deg=self.canonical_fov_deg,
            device=device,
            dtype=torch.float32,
        )
        encoded = self.net(geometry.reshape(-1, self.feature_dim))
        # The last projection starts at zero, while this bounded gate starts at
        # one so gradients can reach that projection on the first update.
        return (2.0 * torch.sigmoid(self.gate) * encoded).unsqueeze(0).to(dtype=dtype)


class LidarPoseEncoder(nn.Module):
    """Encode the known LiDAR mount delta as an additive TF++ token bias.

    The point cloud itself has already been converted to the ego frame by the
    collector.  This encoder therefore conditions the network on the mount
    change (and the associated visibility/density change) without applying a
    second geometric transform to the points.
    """

    feature_dim = 6

    def __init__(
        self,
        channels: int,
        actual_pose: Iterable[float],
        canonical_pose: Iterable[float],
        *,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.actual_pose = tuple(float(value) for value in actual_pose)
        self.canonical_pose = tuple(float(value) for value in canonical_pose)
        self.net = nn.Sequential(
            nn.Linear(self.feature_dim, int(hidden_dim), bias=False),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.channels, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        height: int,
        width: int,
        *,
        time_frames: int = 1,
        actual_pose: Iterable[float] | torch.Tensor | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        time_frames = int(time_frames)
        if time_frames < 1:
            raise ValueError(f"invalid LiDAR time-frame count {time_frames}")
        geometry = lidar_pose_delta_features(
            height,
            width,
            self.actual_pose if actual_pose is None else actual_pose,
            self.canonical_pose,
            device=device,
            dtype=torch.float32,
        )
        encoded = self.net(geometry.reshape(-1, self.feature_dim))
        encoded = encoded.unsqueeze(0).repeat(1, time_frames, 1)
        return (2.0 * torch.sigmoid(self.gate) * encoded).to(dtype=dtype)


class MultiStageCalibrationConditioner(nn.Module):
    def __init__(self, stage_channels: dict[str, int], **kwargs) -> None:
        super().__init__()
        self.stages = nn.ModuleDict(
            {name: CalibrationRayEncoder(int(channels), **kwargs) for name, channels in stage_channels.items()}
        )

    def forward(self, name: str, height: int, width: int, **kwargs) -> torch.Tensor:
        return self.stages[str(name)](height, width, **kwargs)


class MultiStageSensorCalibrationConditioner(nn.Module):
    """Camera-ray and LiDAR-pose conditioning for every TF++ fusion stage."""

    def __init__(
        self,
        stage_channels: dict[str, int],
        *,
        actual_camera_pose: Iterable[float],
        canonical_camera_pose: Iterable[float],
        actual_lidar_pose: Iterable[float],
        canonical_lidar_pose: Iterable[float],
        actual_fov_deg: float = 110.0,
        canonical_fov_deg: float = 110.0,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.stage_channels = {str(name): int(channels) for name, channels in stage_channels.items()}
        self.camera = nn.ModuleDict(
            {
                name: CalibrationRayEncoder(
                    channels,
                    actual_camera_pose,
                    canonical_camera_pose,
                    actual_fov_deg=actual_fov_deg,
                    canonical_fov_deg=canonical_fov_deg,
                    hidden_dim=hidden_dim,
                )
                for name, channels in self.stage_channels.items()
            }
        )
        self.lidar = nn.ModuleDict(
            {
                name: LidarPoseEncoder(
                    channels,
                    actual_lidar_pose,
                    canonical_lidar_pose,
                    hidden_dim=hidden_dim,
                )
                for name, channels in self.stage_channels.items()
            }
        )

    def forward(
        self,
        name: str,
        image_height: int,
        image_width: int,
        lidar_height: int,
        lidar_width: int,
        *,
        lidar_time_frames: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        name = str(name)
        image_bias = self.camera[name](
            image_height,
            image_width,
            device=device,
            dtype=dtype,
        )
        lidar_bias = self.lidar[name](
            lidar_height,
            lidar_width,
            time_frames=lidar_time_frames,
            device=device,
            dtype=dtype,
        )
        return image_bias, lidar_bias


def calibration_conditioned_gpt_forward(
    gpt: nn.Module,
    image_tensor: torch.Tensor,
    lidar_tensor: torch.Tensor,
    image_position_delta: torch.Tensor,
    lidar_position_delta: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run released TF++ fusion with calibration-aware image/LiDAR positions."""

    batch = int(lidar_tensor.shape[0])
    image_h, image_w = image_tensor.shape[2:4]
    if bool(gpt.lidar_video):
        lidar_h, lidar_w = lidar_tensor.shape[3:5]
    else:
        lidar_h, lidar_w = lidar_tensor.shape[2:4]
    image_tokens = image_tensor.permute(0, 2, 3, 1).contiguous().view(batch, -1, gpt.n_embd)
    if bool(gpt.lidar_video):
        lidar_tokens = lidar_tensor.permute(0, 2, 3, 4, 1).contiguous().view(batch, -1, gpt.n_embd)
    else:
        lidar_tokens = lidar_tensor.permute(0, 2, 3, 1).contiguous().view(batch, -1, gpt.n_embd)
    image_count = int(image_tokens.shape[1])
    if tuple(image_position_delta.shape) != (1, image_count, int(gpt.n_embd)):
        raise ValueError(
            f"calibration bias shape {tuple(image_position_delta.shape)} != {(1, image_count, int(gpt.n_embd))}"
        )
    lidar_count = int(lidar_tokens.shape[1])
    if lidar_position_delta is not None and tuple(lidar_position_delta.shape) != (
        1,
        lidar_count,
        int(gpt.n_embd),
    ):
        raise ValueError(
            f"LiDAR calibration bias shape {tuple(lidar_position_delta.shape)} != "
            f"{(1, lidar_count, int(gpt.n_embd))}"
        )
    position = gpt.pos_emb.to(dtype=image_tokens.dtype)
    image_position = position[:, :image_count] + image_position_delta.to(dtype=image_tokens.dtype)
    lidar_position = position[:, image_count:]
    if lidar_position_delta is not None:
        lidar_position = lidar_position + lidar_position_delta.to(dtype=lidar_tokens.dtype)
    position = torch.cat((image_position, lidar_position), dim=1)
    tokens = torch.cat((image_tokens, lidar_tokens), dim=1)
    fused = gpt.drop(position + tokens)
    fused = gpt.blocks(fused)
    fused = gpt.ln_f(fused)
    image_out = fused[:, :image_count].view(batch, image_h, image_w, -1).permute(0, 3, 1, 2).contiguous()
    if bool(gpt.lidar_video):
        lidar_out = fused[:, image_count:].view(batch, gpt.lidar_time_frames, lidar_h, lidar_w, -1)
        lidar_out = lidar_out.permute(0, 4, 1, 2, 3).contiguous()
    else:
        lidar_out = fused[:, image_count:].view(batch, lidar_h, lidar_w, -1).permute(0, 3, 1, 2).contiguous()
    return image_out, lidar_out
