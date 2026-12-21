from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn


def pinhole_intrinsics(
    width: int,
    height: int,
    fov_deg: float,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return feature-grid intrinsics for CARLA's x-forward camera convention."""

    width = int(width)
    height = int(height)
    if width < 2 or height < 2:
        raise ValueError(f"invalid image size {(width, height)}")
    focal = float(width) / (2.0 * math.tan(math.radians(float(fov_deg)) / 2.0))
    return torch.tensor(
        [[focal, 0.0, (width - 1.0) * 0.5], [0.0, focal, (height - 1.0) * 0.5], [0.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    )


def carla_pose_matrix(
    pose: Sequence[float] | torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Map a CARLA pose ``[x,y,z,roll,pitch,yaw]`` to ``T_ego_from_sensor``.

    Translation is in metres and rotation is in degrees.  CARLA axes are
    x-forward, y-right, z-up.  Rotation follows CARLA/Unreal's yaw-pitch-roll
    composition ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
    """

    raw = torch.as_tensor(pose, device=device, dtype=dtype).flatten()
    if raw.numel() < 3:
        raise ValueError("pose must contain at least x,y,z")
    if raw.numel() < 6:
        raw = F.pad(raw, (0, 6 - raw.numel()))
    x, y, z, roll, pitch, yaw = raw[:6]
    roll, pitch, yaw = torch.deg2rad(torch.stack((roll, pitch, yaw)))
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)

    one = torch.ones((), device=raw.device, dtype=raw.dtype)
    zero = torch.zeros((), device=raw.device, dtype=raw.dtype)
    rx = torch.stack(
        (torch.stack((one, zero, zero)), torch.stack((zero, cr, -sr)), torch.stack((zero, sr, cr)))
    )
    ry = torch.stack(
        (torch.stack((cp, zero, sp)), torch.stack((zero, one, zero)), torch.stack((-sp, zero, cp)))
    )
    rz = torch.stack(
        (torch.stack((cy, -sy, zero)), torch.stack((sy, cy, zero)), torch.stack((zero, zero, one)))
    )
    transform = torch.eye(4, device=raw.device, dtype=raw.dtype)
    transform[:3, :3] = rz @ ry @ rx
    transform[:3, 3] = torch.stack((x, y, z))
    return transform


def relative_camera_transform(
    source_pose: Sequence[float] | torch.Tensor,
    target_pose: Sequence[float] | torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``T_source_from_target`` for two poses expressed in ego frame."""

    ego_from_source = carla_pose_matrix(source_pose, device=device, dtype=dtype)
    ego_from_target = carla_pose_matrix(target_pose, device=device, dtype=dtype)
    return torch.linalg.inv(ego_from_source) @ ego_from_target


def _depth_values(
    count: int,
    minimum: float,
    maximum: float,
    spacing: str,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if count < 1 or minimum <= 0.0 or maximum <= minimum:
        raise ValueError(f"invalid depth range count={count} min={minimum} max={maximum}")
    if spacing == "linear":
        return torch.linspace(minimum, maximum, count, device=device, dtype=dtype)
    if spacing == "inverse":
        inv = torch.linspace(1.0 / maximum, 1.0 / minimum, count, device=device, dtype=dtype)
        return torch.flip(1.0 / inv, dims=(0,))
    if spacing != "log":
        raise ValueError(f"unknown depth spacing {spacing!r}")
    return torch.exp(
        torch.linspace(math.log(minimum), math.log(maximum), count, device=device, dtype=dtype)
    )


def build_epipolar_grid(
    height: int,
    width: int,
    source_fov_deg: float,
    target_fov_deg: float,
    source_from_target: torch.Tensor,
    depths: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build source sampling locations for canonical target rays.

    Returns a grid shaped ``[D,H,W,2]`` in ``grid_sample`` coordinates and a
    visibility mask ``[D,H,W]``.  No learned quantity participates in this
    projection: the grid is determined entirely by K and SE(3).
    """

    height, width = int(height), int(width)
    source_k = pinhole_intrinsics(width, height, source_fov_deg, device=device, dtype=dtype)
    target_k = pinhole_intrinsics(width, height, target_fov_deg, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    target_x = torch.ones_like(xx)
    target_y = (xx - target_k[0, 2]) / target_k[0, 0]
    target_z = (target_k[1, 2] - yy) / target_k[1, 1]
    rays = torch.stack((target_x, target_y, target_z), dim=-1)
    points_target = depths[:, None, None, None] * rays[None]

    rotation = source_from_target[:3, :3].to(device=device, dtype=dtype)
    translation = source_from_target[:3, 3].to(device=device, dtype=dtype)
    points_source = torch.einsum("ij,dhwj->dhwi", rotation, points_target) + translation
    forward = points_source[..., 0]
    safe_forward = torch.clamp(forward, min=1e-5)
    source_u = source_k[0, 2] + source_k[0, 0] * points_source[..., 1] / safe_forward
    source_v = source_k[1, 2] - source_k[1, 1] * points_source[..., 2] / safe_forward
    grid_x = 2.0 * source_u / float(width - 1) - 1.0
    grid_y = 2.0 * source_v / float(height - 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1)
    valid = (forward > 1e-4) & (grid_x >= -1.0) & (grid_x <= 1.0) & (grid_y >= -1.0) & (grid_y <= 1.0)
    return grid, valid


class SE3EpipolarFeatureCanonicalizer(nn.Module):
    """Canonicalize a source-view feature map with calibration-defined rays.

    Each canonical pixel samples the source feature along the epipolar curve
    induced by a fixed set of depth hypotheses.  A small scorer selects depth;
    a zero-initialized residual only repairs ambiguity and non-overlap.  With an
    identity calibration all depth hypotheses address the same pixel, so the
    untrained module is exactly identity.
    """

    def __init__(
        self,
        channels: int,
        source_pose: Iterable[float],
        target_pose: Iterable[float],
        *,
        source_fov_deg: float = 110.0,
        target_fov_deg: float = 110.0,
        depth_bins: int = 16,
        min_depth_m: float = 2.0,
        max_depth_m: float = 80.0,
        depth_spacing: str = "log",
        score_hidden_channels: int = 32,
        refinement_channels: int = 64,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.source_fov_deg = float(source_fov_deg)
        self.target_fov_deg = float(target_fov_deg)
        self.depth_spacing = str(depth_spacing)
        transform = relative_camera_transform(source_pose, target_pose)
        depths = _depth_values(depth_bins, min_depth_m, max_depth_m, depth_spacing)
        self.register_buffer("source_from_target", transform)
        self.register_buffer("depths_m", depths)
        scorer_in = self.channels + 2
        self.depth_scorer = nn.Sequential(
            nn.Conv2d(scorer_in, int(score_hidden_channels), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(int(score_hidden_channels), 1, kernel_size=1),
        )
        nn.init.zeros_(self.depth_scorer[-1].weight)
        nn.init.zeros_(self.depth_scorer[-1].bias)
        self.depth_prior = nn.Parameter(torch.zeros(len(depths)))
        hidden = int(refinement_channels)
        self.refinement = nn.Sequential(
            nn.Conv2d(self.channels * 2 + 1, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv2d(hidden, self.channels, kernel_size=1),
        )
        nn.init.zeros_(self.refinement[-1].weight)
        nn.init.zeros_(self.refinement[-1].bias)

    def forward(
        self,
        source: torch.Tensor,
        *,
        source_from_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if source.ndim != 4 or int(source.shape[1]) != self.channels:
            raise ValueError(f"expected [B,{self.channels},H,W], got {tuple(source.shape)}")
        batch, _, height, width = source.shape
        projection_dtype = torch.float32
        transform = self.source_from_target if source_from_target is None else source_from_target
        grid, valid = build_epipolar_grid(
            height,
            width,
            self.source_fov_deg,
            self.target_fov_deg,
            transform,
            self.depths_m,
            device=source.device,
            dtype=projection_dtype,
        )
        depth_count = int(grid.shape[0])
        grid_batch = grid.unsqueeze(0).expand(batch, -1, -1, -1, -1)
        sampled = F.grid_sample(
            source.float(),
            grid_batch.reshape(batch, depth_count * height, width, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(batch, self.channels, depth_count, height, width).permute(0, 2, 1, 3, 4)

        log_depth = torch.log(self.depths_m).view(1, depth_count, 1, 1, 1).expand(batch, -1, 1, height, width)
        normalized_depth = (
            (log_depth - log_depth.mean(dim=1, keepdim=True))
            / log_depth.std(dim=1, keepdim=True).clamp_min(1e-6)
        )
        ray_valid = valid.view(1, depth_count, 1, height, width).expand(batch, -1, 1, -1, -1)
        score_input = torch.cat((sampled, normalized_depth, ray_valid.to(sampled.dtype)), dim=2)
        logits = self.depth_scorer(score_input.reshape(batch * depth_count, self.channels + 2, height, width))
        logits = logits.reshape(batch, depth_count, height, width)
        logits = logits + self.depth_prior.view(1, depth_count, 1, 1)
        valid_batch = valid.unsqueeze(0).expand(batch, -1, -1, -1)
        weights = torch.softmax(logits.masked_fill(~valid_batch, -1.0e4), dim=1)
        weights = weights * valid_batch.to(weights.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        canonical = torch.sum(sampled * weights.unsqueeze(2), dim=1)
        coverage = valid_batch.any(dim=1, keepdim=True).to(canonical.dtype)
        base = canonical * coverage + source.float() * (1.0 - coverage)
        residual = self.refinement(torch.cat((base, source.float(), coverage), dim=1))
        output = (base + residual).to(dtype=source.dtype)
        diagnostics = {
            "coverage": coverage,
            "depth_weights": weights,
            "expected_depth_m": torch.sum(weights * self.depths_m.view(1, -1, 1, 1), dim=1, keepdim=True),
            "residual": residual,
        }
        return output, diagnostics


class MultiStageSE3Canonicalizer(nn.Module):
    def __init__(self, stage_channels: dict[str, int], **kwargs) -> None:
        super().__init__()
        self.stages = nn.ModuleDict(
            {name: SE3EpipolarFeatureCanonicalizer(int(channels), **kwargs) for name, channels in stage_channels.items()}
        )

    def forward(self, name: str, source: torch.Tensor, **kwargs):
        return self.stages[str(name)](source, **kwargs)
