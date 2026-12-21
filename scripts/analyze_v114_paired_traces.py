#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_segments(path: Path) -> list[list[dict]]:
    segments: list[list[dict]] = []
    current: list[dict] = []
    previous: int | None = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            step = int(row["step"])
            if previous is not None and step <= previous:
                if current:
                    segments.append(current)
                current = []
            current.append(row)
            previous = step
    if current:
        segments.append(current)
    return segments


def outcomes(root: Path) -> list[dict[str, str]]:
    with (root / "summary.tsv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def values(rows: list[dict], key: str) -> np.ndarray:
    return np.asarray([float(row[key]) for row in rows], dtype=np.float64)


def compare(base_rows: list[dict], candidate_rows: list[dict]) -> dict[str, object]:
    count = min(len(base_rows), len(candidate_rows))
    base_rows = base_rows[:count]
    candidate_rows = candidate_rows[:count]
    result: dict[str, object] = {
        "aligned_steps": count,
        "baseline_steps": len(base_rows),
        "candidate_steps": len(candidate_rows),
    }
    for control in ("steer", "throttle", "brake"):
        raw = values(candidate_rows, f"base_{control}")
        adapted = values(candidate_rows, f"adapted_{control}")
        delta = adapted - raw
        result[f"candidate_{control}_residual_mean_abs"] = float(np.mean(np.abs(delta)))
        result[f"candidate_{control}_residual_max_abs"] = float(np.max(np.abs(delta)))
        baseline_applied = values(base_rows, f"adapted_{control}")
        result[f"applied_{control}_between_runs_mean_abs"] = float(
            np.mean(np.abs(adapted - baseline_applied))
        )
    for state in ("speed", "yaw_rate"):
        gap = values(candidate_rows, state) - values(base_rows, state)
        result[f"{state}_between_runs_mean_abs"] = float(np.mean(np.abs(gap)))
        result[f"{state}_between_runs_max_abs"] = float(np.max(np.abs(gap)))
    significant = np.flatnonzero(
        (np.abs(values(candidate_rows, "adapted_steer") - values(candidate_rows, "base_steer")) > 1e-5)
        | (np.abs(values(candidate_rows, "adapted_throttle") - values(candidate_rows, "base_throttle")) > 1e-5)
    )
    result["first_residual_step"] = int(significant[0]) if len(significant) else None
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    baseline = Path(args.baseline)
    candidate = Path(args.candidate)
    baseline_segments = read_segments(baseline / "traces" / "paired_dynamics.jsonl")
    candidate_segments = read_segments(candidate / "traces" / "paired_dynamics.jsonl")
    baseline_outcomes = outcomes(baseline)
    candidate_outcomes = outcomes(candidate)
    count = min(
        len(baseline_segments), len(candidate_segments),
        len(baseline_outcomes), len(candidate_outcomes),
    )
    missions = []
    for index in range(count):
        comparison = compare(baseline_segments[index], candidate_segments[index])
        comparison.update({
            "mission": baseline_outcomes[index]["mission"],
            "baseline_outcome": baseline_outcomes[index]["outcome"],
            "baseline_score": float(baseline_outcomes[index]["score_composed"]),
            "candidate_outcome": candidate_outcomes[index]["outcome"],
            "candidate_score": float(candidate_outcomes[index]["score_composed"]),
        })
        missions.append(comparison)
    report = {
        "baseline": str(baseline),
        "candidate": str(candidate),
        "baseline_segments": len(baseline_segments),
        "candidate_segments": len(candidate_segments),
        "missions": missions,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
