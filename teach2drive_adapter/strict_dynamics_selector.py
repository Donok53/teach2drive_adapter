from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .route_selective_vehicle import TARGET_SPEEDS, _route_geometry, _wrap_angle


@dataclass(frozen=True)
class StrictDynamicsSelectorConfig:
    """High-precision selector for identifying Tesla-specific control labels."""

    maximum_sensor_route_error: float = 0.40
    maximum_sensor_heading_error_deg: float = 3.0
    maximum_sensor_speed_error: float = 0.50
    maximum_canonical_route_error: float = 0.65
    maximum_canonical_heading_error_deg: float = 4.0
    maximum_canonical_curvature_error_deg: float = 3.0
    maximum_expert_speed_error: float = 0.75
    maximum_future_ade: float = 0.55
    maximum_future_fde: float = 0.90
    maximum_future_heading_error_deg: float = 5.0
    turn_maximum_canonical_route_error: float = 0.90
    turn_maximum_canonical_heading_error_deg: float = 8.0
    turn_maximum_canonical_curvature_error_deg: float = 6.0
    turn_maximum_future_ade: float = 0.80
    turn_maximum_future_fde: float = 1.20
    turn_maximum_future_heading_error_deg: float = 8.0
    future_frames: int = 32
    minimum_future_distance: float = 5.0
    stop_speed_threshold: float = 0.5
    minimum_consecutive_frames: int = 12
    turn_minimum_consecutive_frames: int = 6
    transition_margin_frames: int = 2
    minimum_selected_samples: int = 500


def _actual_future_path(
    ego_matrix: np.ndarray,
    pose_valid: np.ndarray,
    canonical_checkpoint: np.ndarray,
    episode: np.ndarray,
    frame: np.ndarray,
    maximum_future_frames: int,
    minimum_future_distance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample the executed Tesla trajectory at canonical path arc lengths."""

    count, points = canonical_checkpoint.shape[:2]
    output = np.zeros((count, points, 2), dtype=np.float32)
    valid = np.zeros(count, dtype=bool)
    for episode_id in np.unique(episode):
        ids = np.flatnonzero(episode == episode_id)
        ids = ids[np.argsort(frame[ids])]
        for offset, index in enumerate(ids):
            if not pose_valid[index]:
                continue
            future_ids = [index]
            previous_frame = int(frame[index])
            for candidate in ids[offset + 1 : offset + 1 + maximum_future_frames]:
                if int(frame[candidate]) != previous_frame + 1 or not pose_valid[candidate]:
                    break
                future_ids.append(int(candidate))
                previous_frame = int(frame[candidate])
            if len(future_ids) < 3:
                continue

            current = ego_matrix[index]
            rotation = current[:2, :2]
            origin = current[:2, 3]
            world = ego_matrix[future_ids, :2, 3]
            relative = (world - origin) @ rotation
            segment = np.linalg.norm(np.diff(relative, axis=0), axis=1)
            arc = np.concatenate(([0.0], np.cumsum(segment)))
            keep = np.concatenate(([True], np.diff(arc) > 1e-3))
            arc = arc[keep]
            relative = relative[keep]
            requested = np.linalg.norm(canonical_checkpoint[index], axis=1)
            if (
                len(arc) < 3
                or arc[-1] < minimum_future_distance
                or arc[-1] + 0.25 < float(requested[-1])
            ):
                continue
            output[index, :, 0] = np.interp(requested, arc, relative[:, 0])
            output[index, :, 1] = np.interp(requested, arc, relative[:, 1])
            valid[index] = True
    return output, valid


def _retain_strict_runs(
    mask: np.ndarray,
    episode: np.ndarray,
    frame: np.ndarray,
    command: np.ndarray,
    context: np.ndarray,
    minimum_frames: int,
    margin: int,
) -> np.ndarray:
    output = np.zeros_like(mask, dtype=bool)
    command_id = np.argmax(command, axis=1)
    start = 0
    while start < len(mask):
        if not mask[start]:
            start += 1
            continue
        end = start + 1
        while (
            end < len(mask)
            and mask[end]
            and episode[end] == episode[end - 1]
            and frame[end] == frame[end - 1] + 1
            and command_id[end] == command_id[end - 1]
            and np.array_equal(context[end], context[end - 1])
        ):
            end += 1
        inner_start = start + margin
        inner_end = end - margin
        if inner_end - inner_start >= minimum_frames:
            output[inner_start:inner_end] = True
        start = end
    return output


def select_strict_dynamics_samples(
    canonical_checkpoint: np.ndarray,
    canonical_probability: np.ndarray,
    canonical_control: np.ndarray,
    sensor_checkpoint: np.ndarray,
    sensor_probability: np.ndarray,
    expert: dict[str, np.ndarray],
    episode: np.ndarray,
    frame: np.ndarray,
    config: StrictDynamicsSelectorConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    canonical_checkpoint = np.asarray(canonical_checkpoint, dtype=np.float32)
    sensor_checkpoint = np.asarray(sensor_checkpoint, dtype=np.float32)
    canonical_probability = np.asarray(canonical_probability, dtype=np.float32)
    sensor_probability = np.asarray(sensor_probability, dtype=np.float32)
    expert_route = np.asarray(expert["route"], dtype=np.float32)
    expert_speed = np.asarray(expert["target_speed"], dtype=np.float32).reshape(-1)

    canonical_heading, canonical_turn, canonical_valid = _route_geometry(canonical_checkpoint)
    sensor_heading, _, sensor_valid = _route_geometry(sensor_checkpoint)
    expert_heading, expert_turn, expert_valid = _route_geometry(expert_route)
    sensor_route_error = np.linalg.norm(sensor_checkpoint - canonical_checkpoint, axis=2).mean(1)
    sensor_heading_error = np.abs(_wrap_angle(sensor_heading - canonical_heading))
    canonical_route_error = np.linalg.norm(canonical_checkpoint - expert_route, axis=2).mean(1)
    canonical_heading_error = np.abs(_wrap_angle(canonical_heading - expert_heading))
    canonical_curvature_error = np.mean(np.abs(_wrap_angle(canonical_turn - expert_turn)), axis=1)
    canonical_speed = canonical_probability @ TARGET_SPEEDS
    sensor_speed = sensor_probability @ TARGET_SPEEDS
    sensor_speed_error = np.abs(sensor_speed - canonical_speed)
    expert_speed_error = np.abs(canonical_speed - expert_speed)

    expert_control = np.asarray(expert["control"], dtype=np.float32)
    canonical_stop = (canonical_control[:, 2] >= 0.5) | (canonical_speed <= config.stop_speed_threshold)
    expert_stop = (expert_control[:, 2] >= 0.5) | (expert_speed <= config.stop_speed_threshold)
    same_stop = canonical_stop == expert_stop

    future_path, future_valid = _actual_future_path(
        np.asarray(expert["ego_matrix"], dtype=np.float64),
        np.asarray(expert["pose_valid"], dtype=bool),
        canonical_checkpoint,
        np.asarray(episode),
        np.asarray(frame),
        config.future_frames,
        config.minimum_future_distance,
    )
    future_distance = np.linalg.norm(canonical_checkpoint - future_path, axis=2)
    future_ade = future_distance.mean(1)
    future_fde = future_distance[:, -1]
    future_heading, _, _ = _route_geometry(future_path)
    future_heading_error = np.abs(_wrap_angle(canonical_heading - future_heading))
    turning = (
        (np.abs(expert_heading) >= np.deg2rad(12.0))
        | (np.mean(np.abs(expert_turn), axis=1) >= np.deg2rad(3.0))
    )
    canonical_route_limit = np.where(
        turning, config.turn_maximum_canonical_route_error, config.maximum_canonical_route_error
    )
    canonical_heading_limit = np.deg2rad(
        np.where(
            turning,
            config.turn_maximum_canonical_heading_error_deg,
            config.maximum_canonical_heading_error_deg,
        )
    )
    canonical_curvature_limit = np.deg2rad(
        np.where(
            turning,
            config.turn_maximum_canonical_curvature_error_deg,
            config.maximum_canonical_curvature_error_deg,
        )
    )
    future_ade_limit = np.where(
        turning, config.turn_maximum_future_ade, config.maximum_future_ade
    )
    future_fde_limit = np.where(
        turning, config.turn_maximum_future_fde, config.maximum_future_fde
    )
    future_heading_limit = np.deg2rad(
        np.where(
            turning,
            config.turn_maximum_future_heading_error_deg,
            config.maximum_future_heading_error_deg,
        )
    )
    # A stopped expert cannot cover a spatial checkpoint horizon.  For stable
    # stop segments, exact stop agreement and the strict planned-route tests
    # replace executed-future geometry.
    future_match = (
        future_valid
        & (future_ade <= future_ade_limit)
        & (future_fde <= future_fde_limit)
        & (future_heading_error <= future_heading_limit)
    ) | (canonical_stop & expert_stop)

    pre_temporal = (
        np.asarray(expert["valid"], dtype=bool)
        & np.asarray(expert["command_valid"], dtype=bool)
        & np.asarray(expert["context_valid"], dtype=bool)
        & canonical_valid
        & sensor_valid
        & expert_valid
        & same_stop
        & (sensor_route_error <= config.maximum_sensor_route_error)
        & (sensor_heading_error <= np.deg2rad(config.maximum_sensor_heading_error_deg))
        & (sensor_speed_error <= config.maximum_sensor_speed_error)
        & (canonical_route_error <= canonical_route_limit)
        & (canonical_heading_error <= canonical_heading_limit)
        & (canonical_curvature_error <= canonical_curvature_limit)
        & (expert_speed_error <= config.maximum_expert_speed_error)
        & future_match
    )
    selected_non_turn = _retain_strict_runs(
        pre_temporal & ~turning,
        np.asarray(episode),
        np.asarray(frame),
        np.asarray(expert["command"], dtype=np.float32),
        np.asarray(expert["context_signature"], dtype=np.int8),
        config.minimum_consecutive_frames,
        config.transition_margin_frames,
    )
    selected_turn = _retain_strict_runs(
        pre_temporal & turning,
        np.asarray(episode),
        np.asarray(frame),
        np.asarray(expert["command"], dtype=np.float32),
        np.asarray(expert["context_signature"], dtype=np.int8),
        config.turn_minimum_consecutive_frames,
        1,
    )
    selected = selected_non_turn | selected_turn

    def confidence(error: np.ndarray, limit: float) -> np.ndarray:
        return np.exp(-error / max(limit, 1e-6))

    quality = (
        confidence(sensor_route_error, config.maximum_sensor_route_error)
        * confidence(sensor_speed_error, config.maximum_sensor_speed_error)
        * confidence(canonical_route_error, config.maximum_canonical_route_error)
        * confidence(expert_speed_error, config.maximum_expert_speed_error)
    ) ** 0.25
    moving = selected & ~canonical_stop
    quality[moving] *= (
        confidence(future_ade[moving], config.maximum_future_ade)
        * confidence(future_fde[moving], config.maximum_future_fde)
    ) ** 0.5
    weight = np.where(selected, np.maximum(quality, 0.10), 0.0).astype(np.float32)

    report = {
        "teacher_mode": "strict_dynamics_v2",
        "samples": int(len(selected)),
        "pre_temporal_matched": int(pre_temporal.sum()),
        "matched": int(selected.sum()),
        "matched_fraction": float(selected.mean()),
        "moving_future_valid": int((future_valid & ~canonical_stop).sum()),
        "total_turn": int(turning.sum()),
        "pre_temporal_turn": int((pre_temporal & turning).sum()),
        "selected_stop": int((selected & canonical_stop).sum()),
        "selected_turn": int((selected & turning).sum()),
        "selected_interaction": int((selected & np.asarray(expert["context_signature"])[:, 1:5].astype(bool).any(1)).sum()),
        "selected_sensor_route_error": float(sensor_route_error[selected].mean()) if selected.any() else None,
        "selected_sensor_speed_error": float(sensor_speed_error[selected].mean()) if selected.any() else None,
        "selected_canonical_route_error": float(canonical_route_error[selected].mean()) if selected.any() else None,
        "selected_future_ade": float(future_ade[moving].mean()) if moving.any() else None,
        "selected_future_fde": float(future_fde[moving].mean()) if moving.any() else None,
        "mean_positive_weight": float(weight[selected].mean()) if selected.any() else None,
        "configuration": asdict(config),
    }
    if selected.sum() < config.minimum_selected_samples:
        raise ValueError(f"strict dynamics filter retained too few samples: {report}")
    return selected.astype(np.float32), weight, canonical_stop.astype(np.float32), report
