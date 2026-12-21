#!/usr/bin/env python3
"""Recalibrate v118 confidence thresholds from an unmodified shadow rollout."""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _raw_traces(paths: list[str]) -> list[list[dict]]:
    traces: list[list[dict]] = []
    for value in paths:
        current: list[dict] = []
        previous_step: int | None = None
        with Path(value).expanduser().open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                step = int(row.get("step", len(current)))
                if previous_step is not None and step <= previous_step:
                    if current:
                        traces.append(current)
                    current = []
                current.append(row)
                previous_step = step
        if current:
            traces.append(current)
    return traces


def _recompute_rows(
    checkpoint: str, paths: list[str], device_name: str, grid_size: int
) -> list[dict]:
    from teach2drive_adapter.canonical_forward_adapter_v118 import CanonicalForwardAdapter

    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    result_rows: list[dict] = []
    for trace in _raw_traces(paths):
        adapter = CanonicalForwardAdapter(checkpoint, device)
        previous_actuation = 0.0
        for index, row in enumerate(trace):
            base = np.asarray(
                [row["base_steer"], row["base_throttle"], row["base_brake"]],
                dtype=np.float32,
            )
            if index >= adapter.history and float(base[2]) < 0.5:
                state = np.asarray(
                    [row["speed"], row["yaw_rate"], row["longitudinal_acceleration"]],
                    dtype=np.float32,
                )
                solved = adapter.solve(
                    state,
                    base,
                    float(row["target_speed"]),
                    previous_actuation,
                    grid_size=grid_size,
                )
                result_rows.append({**row, **solved})
            # Shadow rollouts have blend=0 and therefore apply the base action.
            adapter.update(base)
            previous_actuation = float(base[1] - base[2])
    return result_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--trace", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-coverage", type=float, default=0.90)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--grid-size", type=int, default=81)
    args = parser.parse_args()
    if not 0.5 <= args.target_coverage < 1.0:
        raise ValueError("target coverage must be in [0.5, 1.0)")
    if args.recompute:
        rows = _recompute_rows(
            args.checkpoint, args.trace, args.device, args.grid_size
        )
    else:
        rows: list[dict] = []
        for value in args.trace:
            with Path(value).expanduser().open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("warmup") or "desired_distance" not in row:
                        continue
                    if float(row.get("base_brake", 0.0)) >= 0.5:
                        continue
                    rows.append(row)
    if len(rows) < 100:
        raise ValueError(f"too few rollout rows for calibration: {len(rows)}")

    payload = torch.load(Path(args.checkpoint).expanduser(), map_location="cpu")
    metric_to_key = {
        "desired_ensemble_std": "desired_maximum_ensemble_std",
        "desired_distance": "desired_maximum_distance",
        "forward_ensemble_std": "forward_maximum_ensemble_std",
        "forward_distance": "forward_maximum_distance",
    }
    ratios = []
    arrays: dict[str, np.ndarray] = {}
    for metric, key in metric_to_key.items():
        values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
        arrays[metric] = values
        ratios.append(values / max(float(payload[key]), 1e-8))
    joint_risk = np.max(np.stack(ratios), axis=0)
    scale = float(np.quantile(joint_risk, args.target_coverage))
    # Held-out data remains the outer safety boundary. Shadow calibration can
    # make the gate more selective, but cannot expand it beyond that boundary.
    scale = float(np.clip(scale, 0.35, 1.0))
    for key in metric_to_key.values():
        payload[key] = float(payload[key]) * scale

    slack = np.asarray(
        [
            min(
                float(row["desired_response"]) - float(row["response_min"]),
                float(row["response_max"]) - float(row["desired_response"]),
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    validation_error_floor = 0.5 * (
        float(payload["desired_validation_error_q95"])
        + float(payload["forward_validation_error_q95"])
    )
    rollout_margin = max(
        float(np.quantile(slack, 1.0 - args.target_coverage)),
        validation_error_floor,
    )
    payload["coverage_margin"] = min(float(payload["coverage_margin"]), rollout_margin)
    violation = np.asarray(
        [float(row["monotonic_violation"]) for row in rows], dtype=np.float64
    )
    payload["monotonic_tolerance"] = min(
        float(payload["monotonic_tolerance"]),
        max(float(np.quantile(violation, args.target_coverage)), 0.01),
    )

    passed = np.ones(len(rows), dtype=bool)
    criterion_coverage: dict[str, float] = {}
    for metric, key in metric_to_key.items():
        criterion = arrays[metric] <= float(payload[key])
        criterion_coverage[metric] = float(np.mean(criterion))
        passed &= criterion
    bracketed = slack >= float(payload["coverage_margin"])
    monotonic = violation <= float(payload["monotonic_tolerance"])
    criterion_coverage["bracketed"] = float(np.mean(bracketed))
    criterion_coverage["monotonic"] = float(np.mean(monotonic))
    passed &= bracketed
    passed &= monotonic
    failure_reasons = collections.Counter()
    for index in range(len(rows)):
        if arrays["desired_ensemble_std"][index] > float(
            payload["desired_maximum_ensemble_std"]
        ) or arrays["desired_distance"][index] > float(
            payload["desired_maximum_distance"]
        ):
            failure_reasons["desired_out_of_distribution"] += 1
        elif arrays["forward_ensemble_std"][index] > float(
            payload["forward_maximum_ensemble_std"]
        ) or arrays["forward_distance"][index] > float(
            payload["forward_maximum_distance"]
        ):
            failure_reasons["forward_out_of_distribution"] += 1
        elif not monotonic[index]:
            failure_reasons["nonmonotonic_response"] += 1
        elif not bracketed[index]:
            failure_reasons["desired_not_bracketed"] += 1
        else:
            failure_reasons["confident"] += 1
    report = {
        "schema": "v118_rollout_gate_calibration",
        "rollout_rows": len(rows),
        "target_coverage": args.target_coverage,
        "joint_threshold_scale": scale,
        "calibrated_expected_coverage": float(np.mean(passed)),
        "criterion_coverage": criterion_coverage,
        "gate_reason_counts": dict(failure_reasons),
        "coverage_margin": float(payload["coverage_margin"]),
        "monotonic_tolerance": float(payload["monotonic_tolerance"]),
        "thresholds": {key: float(payload[key]) for key in metric_to_key.values()},
        "source_traces": args.trace,
    }
    metadata = dict(payload.get("metadata", {}))
    metadata["rollout_gate_calibration"] = report
    payload["metadata"] = metadata
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={output}", flush=True)


if __name__ == "__main__":
    main()
