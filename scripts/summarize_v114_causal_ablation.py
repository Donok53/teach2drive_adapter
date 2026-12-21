#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.runs_root)
    rows = []
    for mode in ("none", "both", "steer_only", "throttle_only"):
        for seed in range(3):
            run = root / f"eval_v114_ablation_{mode}_m17_seed{seed}_20260822"
            summary = run / "summary.tsv"
            if not summary.exists():
                rows.append({"mode": mode, "seed": seed, "outcome": "MISSING"})
                continue
            with summary.open(encoding="utf-8") as handle:
                item = next(csv.DictReader(handle, delimiter="\t"))
            rows.append({
                "mode": mode,
                "seed": seed,
                "outcome": item["outcome"],
                "score_composed": float(item["score_composed"]),
                "score_route": float(item["score_route"]),
            })
    aggregate = {}
    for mode in ("none", "both", "steer_only", "throttle_only"):
        selected = [row for row in rows if row["mode"] == mode and row["outcome"] != "MISSING"]
        aggregate[mode] = {
            "pass": sum(row["outcome"] == "PASS" for row in selected),
            "runs": len(selected),
            "mean_composed": (
                sum(float(row["score_composed"]) for row in selected) / len(selected)
                if selected else None
            ),
        }
    report = {"mission": 17, "rows": rows, "aggregate": aggregate}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
