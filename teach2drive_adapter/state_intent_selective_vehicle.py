from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .route_selective_vehicle import (
    TARGET_SPEEDS,
    _retain_temporal_runs,
    _route_geometry,
    _wrap_angle,
)


@dataclass(frozen=True)
class StateIntentSelectiveConfig:
    """Conservative selector for expert supervision after sensor adaptation.

    Selection means that an expert label is trustworthy.  It deliberately does
    not mean that the Vehicle Adapter must be active; `gate_target` separately
    measures how much correction the deployed sensor-only policy needs.
    """

    maximum_heading_error_deg: float = 10.0
    maximum_curvature_error_deg: float = 6.0
    maximum_target_speed_error: float = 2.0
    maximum_route_error: float = 1.5
    stop_speed_threshold: float = 0.5
    minimum_consecutive_frames: int = 5
    minimum_weight: float = 0.10
    gate_route_need_scale: float = 1.0
    gate_speed_need_scale: float = 2.0
    interaction_threshold_scale: float = 0.75
    interaction_gate_scale: float = 0.50
    minimum_selected_samples: int = 100


def select_state_intent_samples(
    canonical_checkpoint: np.ndarray,
    canonical_probability: np.ndarray,
    canonical_control: np.ndarray,
    base_checkpoint: np.ndarray,
    base_probability: np.ndarray,
    expert: dict[str, np.ndarray],
    episode: np.ndarray,
    frame: np.ndarray,
    config: StateIntentSelectiveConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Return supervision membership, weight, and a distinct soft gate target."""

    canonical_checkpoint = np.asarray(canonical_checkpoint, dtype=np.float32)
    canonical_probability = np.asarray(canonical_probability, dtype=np.float32)
    canonical_control = np.asarray(canonical_control, dtype=np.float32)
    base_checkpoint = np.asarray(base_checkpoint, dtype=np.float32)
    base_probability = np.asarray(base_probability, dtype=np.float32)
    expert_route = np.asarray(expert["route"], dtype=np.float32)
    expert_speed = np.asarray(expert["target_speed"], dtype=np.float32).reshape(-1)
    count = len(canonical_checkpoint)
    for name, value in (
        ("canonical_probability", canonical_probability),
        ("canonical_control", canonical_control),
        ("base_checkpoint", base_checkpoint),
        ("base_probability", base_probability),
        ("expert_route", expert_route),
        ("episode", episode),
        ("frame", frame),
    ):
        if len(value) != count:
            raise ValueError(f"unaligned {name}: {len(value)} != {count}")

    canonical_heading, canonical_turn, canonical_valid = _route_geometry(
        canonical_checkpoint
    )
    expert_heading, expert_turn, expert_valid = _route_geometry(expert_route)
    heading_error = np.abs(_wrap_angle(canonical_heading - expert_heading))
    curvature_error = np.mean(
        np.abs(_wrap_angle(canonical_turn - expert_turn)), axis=1
    )
    canonical_route_error = np.linalg.norm(
        canonical_checkpoint - expert_route, axis=2
    ).mean(axis=1)

    canonical_speed = canonical_probability @ np.asarray(TARGET_SPEEDS, np.float32)
    base_speed = base_probability @ np.asarray(TARGET_SPEEDS, np.float32)
    canonical_speed_error = np.abs(canonical_speed - expert_speed)
    canonical_stop = (
        canonical_control[:, 2] >= 0.5
    ) | (canonical_speed <= config.stop_speed_threshold)
    expert_stop = (
        np.asarray(expert["control"], dtype=np.float32)[:, 2] >= 0.5
    ) | (expert_speed <= config.stop_speed_threshold)
    same_stop_intent = canonical_stop == expert_stop

    command_valid = np.asarray(expert["command_valid"], dtype=bool)
    context_valid = np.asarray(expert["context_valid"], dtype=bool)
    context_signature = np.asarray(expert["context_signature"], dtype=np.int8)
    # Columns 1:5 are vehicle, walker, traffic-light and stop-sign hazards.
    interaction_risk = context_signature[:, 1:5].astype(bool).any(axis=1)
    threshold_scale = np.where(
        interaction_risk, config.interaction_threshold_scale, 1.0
    ).astype(np.float32)

    heading_limit = np.deg2rad(config.maximum_heading_error_deg) * threshold_scale
    curvature_limit = (
        np.deg2rad(config.maximum_curvature_error_deg) * threshold_scale
    )
    speed_limit = config.maximum_target_speed_error * threshold_scale
    route_limit = config.maximum_route_error * threshold_scale
    pre_temporal = (
        np.asarray(expert["valid"], dtype=bool)
        & command_valid
        & context_valid
        & canonical_valid
        & expert_valid
        & same_stop_intent
        & (heading_error <= heading_limit)
        & (curvature_error <= curvature_limit)
        & (canonical_speed_error <= speed_limit)
        & (canonical_route_error <= route_limit)
    )
    selected = _retain_temporal_runs(
        pre_temporal,
        np.asarray(episode),
        np.asarray(frame),
        context_signature,
        config.minimum_consecutive_frames,
    )

    heading_confidence = np.exp(
        -heading_error / np.maximum(heading_limit, 1e-6)
    )
    curvature_confidence = np.exp(
        -curvature_error / np.maximum(curvature_limit, 1e-6)
    )
    speed_confidence = np.exp(
        -canonical_speed_error / np.maximum(speed_limit, 1e-6)
    )
    route_confidence = np.exp(
        -canonical_route_error / np.maximum(route_limit, 1e-6)
    )
    confidence = (
        heading_confidence
        * curvature_confidence
        * speed_confidence
        * route_confidence
    ) ** 0.25
    agreement_weight = np.where(
        selected, np.maximum(confidence, config.minimum_weight), 0.0
    ).astype(np.float32)

    # Selection says that the label is safe to use.  Gate need is instead
    # derived from the deployed sensor-only ensemble's distance to that label.
    base_route_error = np.linalg.norm(base_checkpoint - expert_route, axis=2).mean(axis=1)
    base_speed_error = np.abs(base_speed - expert_speed)
    route_need = np.clip(
        base_route_error / max(config.gate_route_need_scale, 1e-6), 0.0, 1.0
    )
    speed_need = np.clip(
        base_speed_error / max(config.gate_speed_need_scale, 1e-6), 0.0, 1.0
    )
    correction_need = np.maximum(route_need, speed_need)
    risk_scale = np.where(interaction_risk, config.interaction_gate_scale, 1.0)
    gate_target = np.where(
        selected, confidence * correction_need * risk_scale, 0.0
    ).astype(np.float32)

    report: dict[str, object] = {
        "teacher_mode": "state_intent_selective",
        "selection_semantics": (
            "shared route geometry, spatial path, target-speed, stop and context intent"
        ),
        "gate_semantics": (
            "soft correction need of the deployed sensor-only ensemble; independent of membership"
        ),
        "samples": int(count),
        "pre_temporal_matched": int(pre_temporal.sum()),
        "matched": int(selected.sum()),
        "matched_fraction": float(selected.mean()),
        "interaction_fraction": float(interaction_risk.mean()),
        "selected_interaction_fraction": (
            float(interaction_risk[selected].mean()) if selected.any() else 0.0
        ),
        "same_stop_intent_fraction": float(same_stop_intent.mean()),
        "mean_positive_weight": (
            float(agreement_weight[selected].mean()) if selected.any() else 0.0
        ),
        "mean_selected_gate_target": (
            float(gate_target[selected].mean()) if selected.any() else 0.0
        ),
        "selected_gate_target_p95": (
            float(np.quantile(gate_target[selected], 0.95)) if selected.any() else 0.0
        ),
        "selected_heading_error_deg": (
            float(np.rad2deg(heading_error[selected]).mean()) if selected.any() else 0.0
        ),
        "selected_curvature_error_deg": (
            float(np.rad2deg(curvature_error[selected]).mean()) if selected.any() else 0.0
        ),
        "selected_target_speed_error": (
            float(canonical_speed_error[selected].mean()) if selected.any() else 0.0
        ),
        "selected_canonical_route_error": (
            float(canonical_route_error[selected].mean()) if selected.any() else 0.0
        ),
        "selected_base_route_error": (
            float(base_route_error[selected].mean()) if selected.any() else 0.0
        ),
        "configuration": asdict(config),
    }
    if selected.sum() < config.minimum_selected_samples:
        raise ValueError(f"state-and-intent filter retained too few samples: {report}")
    return (
        selected.astype(np.float32),
        agreement_weight,
        gate_target,
        report,
    )
