from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


TARGET_SPEEDS = np.asarray(
    (0.0, 4.0, 8.0, 10.0, 13.88888888, 16.0, 17.77777777, 20.0),
    dtype=np.float32,
)


@dataclass(frozen=True)
class RouteSelectiveConfig:
    """Intent-only selector for Tesla expert trajectory supervision.

    The selector deliberately does not threshold steering, throttle, absolute
    checkpoint distance, or student/expert disagreement.  Those differences
    are the correction signal that the Vehicle Adapter is supposed to learn.
    """

    maximum_heading_error_deg: float = 20.0
    maximum_curvature_error_deg: float = 12.0
    stop_speed_threshold: float = 0.5
    minimum_consecutive_frames: int = 3
    minimum_weight: float = 0.10
    minimum_selected_samples: int = 100


def _wrap_angle(value: np.ndarray) -> np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def _route_geometry(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return endpoint heading, local turn profile, and geometry validity."""

    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 3 or points.shape[-1] != 2 or points.shape[1] < 2:
        raise ValueError(f"route must have shape [N,P,2] with P>=2, got {points.shape}")
    origin = np.zeros((len(points), 1, 2), dtype=np.float32)
    segments = np.diff(np.concatenate((origin, points), axis=1), axis=1)
    lengths = np.linalg.norm(segments, axis=2)
    valid_segments = lengths > 1e-3
    angles = np.arctan2(segments[..., 1], segments[..., 0])

    # Padded routes repeat their final point.  Carry the last valid direction
    # through those zero-length segments so padding cannot create fake bends.
    for column in range(1, angles.shape[1]):
        invalid = ~valid_segments[:, column]
        angles[invalid, column] = angles[invalid, column - 1]
    first_invalid = ~valid_segments[:, 0]
    if first_invalid.any():
        endpoint = points[:, -1]
        angles[first_invalid, 0] = np.arctan2(endpoint[first_invalid, 1], endpoint[first_invalid, 0])

    turn = _wrap_angle(np.diff(angles, axis=1))
    valid_turn = valid_segments[:, 1:] & valid_segments[:, :-1]
    turn = np.where(valid_turn, turn, 0.0)
    endpoint = points[:, -1]
    heading = np.arctan2(endpoint[:, 1], endpoint[:, 0])
    valid = (
        np.isfinite(points).all(axis=(1, 2))
        & (np.linalg.norm(endpoint, axis=1) > 0.5)
        & (valid_segments.sum(axis=1) >= 2)
    )
    return heading.astype(np.float32), turn.astype(np.float32), valid


def _retain_temporal_runs(
    mask: np.ndarray,
    episode: np.ndarray,
    frame: np.ndarray,
    context_signature: np.ndarray,
    minimum_frames: int,
) -> np.ndarray:
    """Keep complete consecutive runs with a stable logged driving context."""

    mask = np.asarray(mask, dtype=bool)
    episode = np.asarray(episode)
    frame = np.asarray(frame)
    context_signature = np.asarray(context_signature)
    if minimum_frames <= 1:
        return mask.copy()
    output = np.zeros_like(mask)
    start = 0
    count = len(mask)
    while start < count:
        if not mask[start]:
            start += 1
            continue
        end = start + 1
        while (
            end < count
            and mask[end]
            and episode[end] == episode[end - 1]
            and frame[end] == frame[end - 1] + 1
            and np.array_equal(context_signature[end], context_signature[end - 1])
        ):
            end += 1
        if end - start >= minimum_frames:
            output[start:end] = True
        start = end
    return output


def select_route_intent_samples(
    canonical_checkpoint: np.ndarray,
    canonical_probability: np.ndarray,
    canonical_control: np.ndarray,
    expert: dict[str, np.ndarray],
    episode: np.ndarray,
    frame: np.ndarray,
    config: RouteSelectiveConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Select shared-intent frames while preserving behavior differences.

    `context_signature` contains logged junction/hazard/route-change flags.
    Canonical TFv5 and the Tesla expert observe the same synchronized frame, so
    this signature is not a model-output agreement test; it only prevents a
    temporal window from crossing into a different physical context.
    """

    canonical_checkpoint = np.asarray(canonical_checkpoint, dtype=np.float32)
    canonical_probability = np.asarray(canonical_probability, dtype=np.float32)
    canonical_control = np.asarray(canonical_control, dtype=np.float32)
    expert_route = np.asarray(expert["route"], dtype=np.float32)
    count = len(canonical_checkpoint)
    for name, value in (
        ("canonical_probability", canonical_probability),
        ("canonical_control", canonical_control),
        ("expert_route", expert_route),
        ("episode", episode),
        ("frame", frame),
    ):
        if len(value) != count:
            raise ValueError(f"unaligned {name}: {len(value)} != {count}")

    canonical_heading, canonical_turn, canonical_valid = _route_geometry(canonical_checkpoint)
    expert_heading, expert_turn, expert_geometry_valid = _route_geometry(expert_route)
    heading_error = np.abs(_wrap_angle(canonical_heading - expert_heading))
    curvature_error = np.mean(np.abs(_wrap_angle(canonical_turn - expert_turn)), axis=1)

    expected_speed = canonical_probability @ TARGET_SPEEDS
    expert_speed = np.asarray(expert["target_speed"], dtype=np.float32).reshape(-1)
    canonical_stop = (
        canonical_control[:, 2] >= 0.5
    ) | (expected_speed <= config.stop_speed_threshold)
    expert_stop = (
        np.asarray(expert["control"], dtype=np.float32)[:, 2] >= 0.5
    ) | (expert_speed <= config.stop_speed_threshold)
    same_stop_intent = canonical_stop == expert_stop

    command_valid = np.asarray(expert["command_valid"], dtype=bool)
    context_valid = np.asarray(expert["context_valid"], dtype=bool)
    context_signature = np.asarray(expert["context_signature"], dtype=np.int8)
    heading_threshold = np.deg2rad(config.maximum_heading_error_deg)
    curvature_threshold = np.deg2rad(config.maximum_curvature_error_deg)
    pre_temporal = (
        np.asarray(expert["valid"], dtype=bool)
        & command_valid
        & context_valid
        & canonical_valid
        & expert_geometry_valid
        & same_stop_intent
        & (heading_error <= heading_threshold)
        & (curvature_error <= curvature_threshold)
    )
    selected = _retain_temporal_runs(
        pre_temporal,
        np.asarray(episode),
        np.asarray(frame),
        context_signature,
        config.minimum_consecutive_frames,
    )

    confidence = np.exp(-heading_error / max(heading_threshold, 1e-6))
    confidence *= np.exp(-curvature_error / max(curvature_threshold, 1e-6))
    weights = np.where(
        selected,
        np.maximum(confidence, config.minimum_weight),
        0.0,
    ).astype(np.float32)
    report: dict[str, object] = {
        "teacher_mode": "route_selective",
        "selection_semantics": "shared route/stop/context intent; action differences preserved",
        "samples": int(count),
        "pre_temporal_matched": int(pre_temporal.sum()),
        "matched": int(selected.sum()),
        "matched_fraction": float(selected.mean()),
        "same_stop_intent_fraction": float(same_stop_intent.mean()),
        "mean_positive_weight": float(weights[selected].mean()) if selected.any() else 0.0,
        "matched_heading_error_deg": (
            float(np.rad2deg(heading_error[selected]).mean()) if selected.any() else 0.0
        ),
        "matched_curvature_error_deg": (
            float(np.rad2deg(curvature_error[selected]).mean()) if selected.any() else 0.0
        ),
        "configuration": asdict(config),
        "excluded_output_agreement_fields": [
            "steer distance",
            "throttle distance",
            "absolute checkpoint L2 distance",
            "student/expert output distance",
        ],
        "context_note": (
            "The paired sample supplies one shared command and physical scene. "
            "No independent canonical route-command prediction or lane-id label exists."
        ),
    }
    if selected.sum() < config.minimum_selected_samples:
        raise ValueError(f"route-intent filter retained too few samples: {report}")
    return selected.astype(np.float32), weights, report
