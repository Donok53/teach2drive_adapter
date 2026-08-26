from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def carla_pose_matrix(
    pose: Sequence[float] | torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``T_ego_from_sensor`` for a CARLA sensor pose.

    The pose is ``[x, y, z, roll, pitch, yaw]`` with translation in metres,
    rotation in degrees, and CARLA's x-forward, y-right, z-up axes. Rotation
    follows Unreal's ``Rz(yaw) @ Ry(pitch) @ Rx(roll)`` convention.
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
        (
            torch.stack((one, zero, zero)),
            torch.stack((zero, cr, -sr)),
            torch.stack((zero, sr, cr)),
        )
    )
    ry = torch.stack(
        (
            torch.stack((cp, zero, sp)),
            torch.stack((zero, one, zero)),
            torch.stack((-sp, zero, cp)),
        )
    )
    rz = torch.stack(
        (
            torch.stack((cy, -sy, zero)),
            torch.stack((sy, cy, zero)),
            torch.stack((zero, zero, one)),
        )
    )
    transform = torch.eye(4, device=raw.device, dtype=raw.dtype)
    transform[:3, :3] = rz @ ry @ rx
    transform[:3, 3] = torch.stack((x, y, z))
    return transform
