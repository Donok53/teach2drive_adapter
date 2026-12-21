#!/usr/bin/env python3
"""Compare mission outcomes and control traces for vehicle-response A/B runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _summary(run: Path) -> dict[str, dict[str, str]]:
    with (run / "summary.tsv").open(encoding="utf-8") as handle:
        return {row["mission"]: row for row in csv.DictReader(handle, delimiter="\t")}


def _trace(run: Path) -> dict[str, float]:
    path = run / "traces" / "vehicle_response.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return {"frames": 0}
    base_steer = np.asarray([row["base_steer"] for row in rows], dtype=np.float64)
    adapted_steer = np.asarray([row["adapted_steer"] for row in rows], dtype=np.float64)
    base_throttle = np.asarray([row["base_throttle"] for row in rows], dtype=np.float64)
    adapted_throttle = np.asarray([row["adapted_throttle"] for row in rows], dtype=np.float64)
    return {
        "frames": len(rows),
        "mean_abs_steer_change": float(np.mean(np.abs(adapted_steer - base_steer))),
        "p95_abs_steer_change": float(np.quantile(np.abs(adapted_steer - base_steer), 0.95)),
        "mean_abs_throttle_change": float(np.mean(np.abs(adapted_throttle - base_throttle))),
        "brake_fraction": float(np.mean([float(row["adapted_brake"]) >= 0.5 for row in rows])),
        "mean_speed": float(np.mean([row["speed"] for row in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    control, candidate = _summary(args.control), _summary(args.candidate)
    missions = sorted(set(control) | set(candidate))
    pairs = []
    for mission in missions:
        a, b = control.get(mission, {}), candidate.get(mission, {})
        pairs.append({
            "mission": mission,
            "control_outcome": a.get("outcome", "MISSING"),
            "candidate_outcome": b.get("outcome", "MISSING"),
            "control_composed": float(a["score_composed"]) if a else None,
            "candidate_composed": float(b["score_composed"]) if b else None,
        })
    payload = {
        "control_pass": sum(row.get("outcome") == "PASS" for row in control.values()),
        "candidate_pass": sum(row.get("outcome") == "PASS" for row in candidate.values()),
        "paired_missions": pairs,
        "control_trace": _trace(args.control),
        "candidate_trace": _trace(args.candidate),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

