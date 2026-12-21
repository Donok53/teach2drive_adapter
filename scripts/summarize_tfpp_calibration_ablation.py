#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path


CONDITIONS = ("a_base", "a_conditioned", "b_base", "b_conditioned")


def load_condition(path: Path) -> tuple[dict, list[dict]]:
    summary = path / "summary.tsv"
    rows = list(csv.DictReader(summary.open("r", encoding="utf-8"), delimiter="\t")) if summary.exists() else []
    counts = Counter(row.get("outcome", "") for row in rows)
    numeric = lambda name: [float(row.get(name, 0.0) or 0.0) for row in rows]
    infractions = [int(row.get("num_infractions", 0) or 0) for row in rows]
    count = len(rows)
    metrics = {
        "missions": count,
        "pass": counts["PASS"],
        "fail": counts["FAIL"],
        "invalid": counts["INVALID"],
        "mean_route": sum(numeric("score_route")) / count if count else 0.0,
        "mean_penalty": sum(numeric("score_penalty")) / count if count else 0.0,
        "mean_composed": sum(numeric("score_composed")) / count if count else 0.0,
        "total_infractions": sum(infractions),
        "complete": (path / "CONDITION_COMPLETE").exists() and count == 20,
    }
    return metrics, rows


def paired_delta(left: list[dict], right: list[dict]) -> dict:
    left_by_index = {row["index"]: row for row in left}
    right_by_index = {row["index"]: row for row in right}
    common = sorted(set(left_by_index) & set(right_by_index), key=int)
    deltas = [
        float(right_by_index[index]["score_composed"]) - float(left_by_index[index]["score_composed"])
        for index in common
    ]
    return {
        "paired_missions": len(common),
        "mean_composed_delta": sum(deltas) / len(deltas) if deltas else 0.0,
        "improved": sum(delta > 1e-9 for delta in deltas),
        "equal": sum(abs(delta) <= 1e-9 for delta in deltas),
        "worse": sum(delta < -1e-9 for delta in deltas),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    runs_root = Path(args.runs_root).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    copied = output / "runs"
    copied.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, dict] = {}
    rows: dict[str, list[dict]] = {}
    for condition in CONDITIONS:
        source = runs_root / f"tfpp_calib20_{condition}"
        metrics[condition], rows[condition] = load_condition(source)
        target = copied / source.name
        if target.exists():
            shutil.rmtree(target)
        if source.exists():
            shutil.copytree(source, target)

    comparisons = {
        "a_conditioning_effect": paired_delta(rows["a_base"], rows["a_conditioned"]),
        "b_conditioning_effect": paired_delta(rows["b_base"], rows["b_conditioned"]),
        "camera_gap_base": paired_delta(rows["a_base"], rows["b_base"]),
        "camera_gap_conditioned": paired_delta(rows["a_conditioned"], rows["b_conditioned"]),
    }
    payload = {"conditions": metrics, "paired_comparisons": comparisons}
    (output / "comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    columns = ("condition", "missions", "pass", "fail", "invalid", "mean_route", "mean_penalty", "mean_composed", "total_infractions", "complete")
    with (output / "comparison.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for condition in CONDITIONS:
            writer.writerow({"condition": condition, **metrics[condition]})

    lines = [
        "# TF++ calibration-conditioned 20-mission ablation",
        "",
        "All conditions use Lincoln MKZ 2020, the same 20 missions, seed, TF++ ensemble order, and canonical LiDAR.",
        "",
        "| condition | missions | pass | fail | invalid | route | composed | infractions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        item = metrics[condition]
        lines.append(
            f"| {condition} | {item['missions']} | {item['pass']} | {item['fail']} | {item['invalid']} | "
            f"{item['mean_route']:.3f} | {item['mean_composed']:.3f} | {item['total_infractions']} |"
        )
    lines.extend(("", "## Paired deltas", ""))
    for name, item in comparisons.items():
        lines.append(
            f"- {name}: mean composed delta={item['mean_composed_delta']:.3f} "
            f"(improved/equal/worse={item['improved']}/{item['equal']}/{item['worse']}, n={item['paired_missions']})"
        )
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
