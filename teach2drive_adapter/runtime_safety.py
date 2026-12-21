"""Small deployable runtime guards for learned TF++ output residuals."""

from __future__ import annotations

import math

import numpy as np


def update_hazard_stop_latch(
    remaining_frames: int,
    *,
    speed_gate: float,
    base_target_speed_mps: float,
    adapted_target_speed_mps: float,
    ego_speed_mps: float,
    gate_threshold: float,
    min_speed_drop_mps: float,
    min_ego_speed_mps: float,
    hold_frames: int,
) -> tuple[bool, bool, int]:
    """Update a finite hazard-stop latch and return trigger, active, next state.

    The learned gate is supervised only on vehicle-hazard frames whose PDM target
    speed is zero.  Requiring a matching downward residual prevents a high gate
    alone from stopping the car.  The finite hold makes intermittent 20 Hz gate
    predictions usable without relying on simulator-only state.
    """

    remaining_frames = max(0, int(remaining_frames))
    hold_frames = max(0, int(hold_frames))
    speed_drop = float(base_target_speed_mps) - float(adapted_target_speed_mps)
    triggered = bool(
        hold_frames > 0
        and float(speed_gate) >= float(gate_threshold)
        and speed_drop >= float(min_speed_drop_mps)
        and float(ego_speed_mps) >= float(min_ego_speed_mps)
    )
    if triggered:
        remaining_frames = max(remaining_frames, hold_frames)
    active = remaining_frames > 0
    next_remaining = max(0, remaining_frames - 1) if active else 0
    return triggered, active, next_remaining


def lidar_forward_safe_target_speed(
    points,
    *,
    base_target_speed_mps: float,
    ego_speed_mps: float,
    x_min_m: float,
    x_max_m: float,
    y_half_width_m: float,
    z_min_m: float,
    z_max_m: float,
    min_cluster_points: int,
    cluster_depth_m: float,
    standstill_buffer_m: float,
    reaction_time_s: float,
    comfortable_decel_mps2: float,
    min_speed_drop_mps: float,
) -> tuple[float, float | None, int, bool]:
    """Bound target speed from a clustered obstacle in the LiDAR ego corridor.

    This is a deployable sensor-only guard.  It generalizes TF++'s released
    creep safety box to normal driving, but keeps an exact identity path unless
    enough height-filtered points form a compact cluster directly ahead.
    """

    cloud = np.asarray(points)
    if cloud.ndim != 2 or cloud.shape[1] < 3 or cloud.shape[0] == 0:
        return float(base_target_speed_mps), None, 0, False

    xyz = cloud[:, :3].astype(np.float32, copy=False)
    finite = np.isfinite(xyz).all(axis=1)
    mask = (
        finite
        & (xyz[:, 0] >= float(x_min_m))
        & (xyz[:, 0] <= float(x_max_m))
        & (np.abs(xyz[:, 1]) <= float(y_half_width_m))
        & (xyz[:, 2] >= float(z_min_m))
        & (xyz[:, 2] <= float(z_max_m))
    )
    forward_x = np.sort(xyz[mask, 0])
    required = max(1, int(min_cluster_points))
    if forward_x.size < required:
        return float(base_target_speed_mps), None, int(forward_x.size), False

    nearest = None
    for start in range(0, int(forward_x.size) - required + 1):
        window = forward_x[start : start + required]
        if float(window[-1] - window[0]) <= float(cluster_depth_m):
            nearest = float(np.median(window))
            break
    if nearest is None:
        return float(base_target_speed_mps), None, int(forward_x.size), False

    usable_distance = (
        nearest
        - float(x_min_m)
        - max(0.0, float(standstill_buffer_m))
        - max(0.0, float(reaction_time_s)) * max(0.0, float(ego_speed_mps))
    )
    safe_speed = math.sqrt(
        2.0
        * max(1e-3, float(comfortable_decel_mps2))
        * max(0.0, usable_distance)
    )
    bounded = min(float(base_target_speed_mps), safe_speed)
    active = bounded <= float(base_target_speed_mps) - max(0.0, float(min_speed_drop_mps))
    return (
        bounded if active else float(base_target_speed_mps),
        nearest,
        int(forward_x.size),
        bool(active),
    )
