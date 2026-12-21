from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .train_expert_causal_vehicle_adapter import _base_actions
from .vehicle_response_adapter import VehicleResponseAdapter


DEFAULT_SPEEDS = np.asarray([0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0])
DEFAULT_MAGNITUDES = np.asarray([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.55, 0.7, 0.85, 1.0])


def _apply_map(
    speed: np.ndarray,
    steer: np.ndarray,
    speeds: np.ndarray,
    magnitudes: np.ndarray,
    magnitude_map: np.ndarray,
) -> np.ndarray:
    output = np.empty(len(speed), dtype=np.float64)
    for index, (speed_value, steer_value) in enumerate(zip(speed, steer)):
        per_speed = np.asarray([
            np.interp(abs(float(steer_value)), magnitudes, row)
            for row in magnitude_map
        ])
        output[index] = (
            np.sign(float(steer_value))
            * np.interp(float(speed_value), speeds, per_speed)
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit a monotonic TF++ steer map from canonical paired expert controls",
    )
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--speed-bandwidth", type=float, default=2.5)
    parser.add_argument("--steer-bandwidth", type=float, default=0.08)
    parser.add_argument("--identity-blend", type=float, default=0.25)
    parser.add_argument(
        "--prior-adapter", default="",
        help="Optional response-calibrated steer map used instead of identity as the fit prior.",
    )
    parser.add_argument("--validation-max-delta", type=float, default=0.10)
    parser.add_argument(
        "--agreement-curvature-threshold",
        type=float,
        default=0.0,
        help="If positive, fit only where frozen TF++ and expert future-path curvature agree.",
    )
    parser.add_argument(
        "--agreement-heading-threshold",
        type=float,
        default=0.0,
        help="Optional absolute far-point heading agreement threshold in radians.",
    )
    parser.add_argument("--minimum-future-distance", type=float, default=2.0)
    parser.add_argument("--minimum-kernel-weight", type=float, default=0.0)
    parser.add_argument("--full-kernel-weight", type=float, default=0.0)
    args = parser.parse_args()
    prior_adapter = (
        VehicleResponseAdapter.load(args.prior_adapter) if args.prior_adapter else None
    )
    fit_speeds = (
        prior_adapter.speeds.copy() if prior_adapter is not None else DEFAULT_SPEEDS.copy()
    )

    arrays = np.load(Path(args.cache).expanduser(), allow_pickle=True)
    base = _base_actions(arrays)
    expert = arrays["control_target"].astype(np.float64)
    speed = np.abs(arrays["scalar"][:, 0].astype(np.float64))
    episode = arrays["sample_episode"].astype(np.int64)
    control_mask = arrays["control_mask"].reshape(-1).astype(np.float32) > 0.5
    train = (episode % 7) != 0
    validation = ~train
    agreement = np.ones(len(speed), dtype=bool)
    if float(args.agreement_curvature_threshold) > 0.0:
        checkpoints = arrays["checkpoint_flat"].astype(np.float64).reshape(-1, 10, 2)
        # The exact TF++ cache stores four expert poses (x, y, yaw), followed by
        # four speed targets and the stop bit. Future poses are supervision only.
        expert_poses = arrays["target"][:, :12].astype(np.float64).reshape(-1, 4, 3)
        frozen_far = checkpoints[:, -1]
        expert_far = expert_poses[:, -1, :2]
        frozen_radius2 = np.maximum(np.sum(frozen_far**2, axis=1), 1e-6)
        expert_radius2 = np.maximum(np.sum(expert_far**2, axis=1), 1e-6)
        frozen_curvature = 2.0 * frozen_far[:, 1] / frozen_radius2
        expert_curvature = 2.0 * expert_far[:, 1] / expert_radius2
        frozen_heading = np.arctan2(frozen_far[:, 1], frozen_far[:, 0])
        expert_heading = np.arctan2(expert_far[:, 1], expert_far[:, 0])
        future_valid = np.linalg.norm(expert_far, axis=1) >= float(args.minimum_future_distance)
        same_direction = (
            (np.sign(frozen_curvature) == np.sign(expert_curvature))
            | ((np.abs(frozen_curvature) < 0.01) & (np.abs(expert_curvature) < 0.01))
        )
        agreement = (
            future_valid
            & same_direction
            & (
                np.abs(frozen_curvature - expert_curvature)
                <= float(args.agreement_curvature_threshold)
            )
        )
        if float(args.agreement_heading_threshold) > 0.0:
            agreement &= (
                np.abs(frozen_heading - expert_heading)
                <= float(args.agreement_heading_threshold)
            )
    fit_mask = (
        train & agreement & control_mask & (speed >= 0.2) & (np.abs(base[:, 0]) > 0.005)
    )
    if int(fit_mask.sum()) < 500:
        raise RuntimeError(f"Only {int(fit_mask.sum())} trajectory-agreeing fit samples")

    source_magnitude = np.abs(base[fit_mask, 0].astype(np.float64))
    mirrored_expert = (
        np.sign(base[fit_mask, 0].astype(np.float64))
        * expert[fit_mask, 0]
    )
    fit_speed = speed[fit_mask]
    magnitude_rows = []
    for speed_query in fit_speeds:
        row = []
        for magnitude_query in DEFAULT_MAGNITUDES:
            weights = np.exp(
                -0.5 * ((fit_speed - speed_query) / float(args.speed_bandwidth)) ** 2
                -0.5 * ((source_magnitude - magnitude_query) / float(args.steer_bandwidth)) ** 2
            )
            weight_sum = float(np.sum(weights))
            measured = float(
                np.sum(weights * mirrored_expert) / max(weight_sum, 1e-12)
            )
            confidence = 1.0
            if float(args.full_kernel_weight) > float(args.minimum_kernel_weight):
                confidence = float(np.clip(
                    (weight_sum - float(args.minimum_kernel_weight))
                    / (float(args.full_kernel_weight) - float(args.minimum_kernel_weight)),
                    0.0,
                    1.0,
                ))
            prior_value = (
                float(magnitude_query) if prior_adapter is None
                else abs(float(prior_adapter.steer(float(speed_query), float(magnitude_query))))
            )
            mapped = (
                prior_value
                + confidence
                * (1.0 - float(args.identity_blend))
                * (measured - prior_value)
            )
            row.append(float(np.clip(mapped, 0.0, 1.0)))
        magnitude_rows.append(np.maximum.accumulate(row))
    magnitude_map = np.asarray(magnitude_rows, dtype=np.float64)

    positive = DEFAULT_MAGNITUDES
    steer_actions = np.concatenate((-positive[:0:-1], positive))
    steer_map = np.asarray([
        np.concatenate((-row[:0:-1], row))
        for row in magnitude_map
    ])
    predicted = _apply_map(
        speed, base[:, 0], fit_speeds, DEFAULT_MAGNITUDES, magnitude_map,
    )
    maximum_delta = float(args.validation_max_delta)
    prior_predicted = (
        base[:, 0].copy() if prior_adapter is None else np.asarray([
            prior_adapter.steer(float(speed_value), float(steer_value))
            for speed_value, steer_value in zip(speed, base[:, 0])
        ], dtype=np.float64)
    )
    prior_capped = base[:, 0] + np.clip(
        prior_predicted - base[:, 0], -maximum_delta, maximum_delta,
    )
    capped = base[:, 0] + np.clip(predicted - base[:, 0], -maximum_delta, maximum_delta)
    validation_mask = validation & control_mask & (speed >= 0.2)
    agreement_validation_mask = validation_mask & agreement
    before = float(np.mean(np.abs(base[validation_mask, 0] - expert[validation_mask, 0])))
    prior_mae = float(np.mean(np.abs(
        prior_capped[validation_mask] - expert[validation_mask, 0]
    )))
    after = float(np.mean(np.abs(capped[validation_mask] - expert[validation_mask, 0])))
    change = float(np.mean(np.abs(capped[validation_mask] - base[validation_mask, 0])))
    agreement_before = float(np.mean(
        np.abs(base[agreement_validation_mask, 0] - expert[agreement_validation_mask, 0])
    ))
    agreement_after = float(np.mean(
        np.abs(capped[agreement_validation_mask] - expert[agreement_validation_mask, 0])
    ))

    if prior_adapter is None:
        longitudinal_actions = np.asarray([-1.0, 0.0, 1.0])
        longitudinal_map = np.tile(longitudinal_actions, (len(fit_speeds), 1))
    else:
        longitudinal_actions = prior_adapter.longitudinal_actions.copy()
        longitudinal_map = prior_adapter.longitudinal_map.copy()
    payload = {
        "speeds": fit_speeds.tolist(),
        "steer_actions": steer_actions.tolist(),
        "steer_map": steer_map.tolist(),
        "longitudinal_actions": longitudinal_actions.tolist(),
        "longitudinal_map": longitudinal_map.tolist(),
        "metadata": {
            "source": "canonical_paired_expert_cache_only",
            "cache": str(Path(args.cache).expanduser()),
            "fit": "odd_monotonic_kernel_regression",
            "speed_bandwidth": float(args.speed_bandwidth),
            "steer_bandwidth": float(args.steer_bandwidth),
            "identity_blend": float(args.identity_blend),
            "prior_adapter": str(Path(args.prior_adapter).expanduser()) if args.prior_adapter else "",
            "validation_steer_mae_prior": prior_mae,
            "validation_max_delta": maximum_delta,
            "validation_steer_mae_base": before,
            "validation_steer_mae_adapted": after,
            "validation_mean_abs_change": change,
            "validation_reduction_fraction": float(1.0 - after / max(before, 1e-12)),
            "agreement_curvature_threshold": float(args.agreement_curvature_threshold),
            "agreement_heading_threshold": float(args.agreement_heading_threshold),
            "minimum_future_distance": float(args.minimum_future_distance),
            "minimum_kernel_weight": float(args.minimum_kernel_weight),
            "full_kernel_weight": float(args.full_kernel_weight),
            "fit_samples": int(fit_mask.sum()),
            "agreement_validation_samples": int(agreement_validation_mask.sum()),
            "agreement_validation_steer_mae_base": agreement_before,
            "agreement_validation_steer_mae_adapted": agreement_after,
            "agreement_validation_reduction_fraction": float(
                1.0 - agreement_after / max(agreement_before, 1e-12)
            ),
        },
    }
    if prior_adapter is not None and prior_adapter.has_joint_launch_map:
        payload.update({
            "launch_steer_actions": prior_adapter.launch_steer_actions.tolist(),
            "launch_longitudinal_actions": prior_adapter.launch_longitudinal_actions.tolist(),
            "launch_steer_map": prior_adapter.launch_steer_map.tolist(),
            "launch_longitudinal_map": prior_adapter.launch_longitudinal_map.tolist(),
        })
        payload["metadata"]["joint_launch_speed_mps"] = float(
            prior_adapter.metadata.get("joint_launch_speed_mps", 1.0)
        )
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(output), **payload["metadata"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
