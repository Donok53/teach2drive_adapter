#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_records(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["_checkpoint"]["records"]
    except (OSError, KeyError, TypeError, ValueError):
        return []


def route_id(record: dict) -> str:
    return str(record.get("route_id", "")).replace("RouteScenario_", "").replace("_rep0", "")


def passed(record: dict | None) -> bool:
    if not record or record.get("status") not in {"Completed", "Perfect"}:
        return False
    return not any(
        values
        for name, values in record.get("infractions", {}).items()
        if name != "min_speed_infractions"
    )


def ds(record: dict | None) -> float:
    try:
        return float((record or {}).get("scores", {}).get("score_composed", 0.0))
    except (TypeError, ValueError):
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()
    root = Path(args.run_root).expanduser()
    selection = json.loads((root / "selection" / "selection.json").read_text(encoding="utf-8"))
    modes: dict[str, dict[str, dict]] = {}
    for mode in ("tesla_only", "lincoln_tesla"):
        records = []
        for part in range(2):
            records.extend(load_records(root / f"eval_{mode}" / "results" / f"part{part}.json"))
        modes[mode] = {route_id(record): record for record in records}

    rows = []
    for baseline in selection["selected"]:
        key = baseline["route"]
        row = {
            **baseline,
            "tesla_only_present": key in modes["tesla_only"],
            "tesla_only_pass": passed(modes["tesla_only"].get(key)),
            "tesla_only_ds": ds(modes["tesla_only"].get(key)),
            "lincoln_tesla_present": key in modes["lincoln_tesla"],
            "lincoln_tesla_pass": passed(modes["lincoln_tesla"].get(key)),
            "lincoln_tesla_ds": ds(modes["lincoln_tesla"].get(key)),
        }
        rows.append(row)

    total = len(rows)
    summary = {
        "contract": selection["contract"],
        "selected_routes": total,
        "baseline_tesla_pass": 0,
        "tesla_only": {
            "records": sum(row["tesla_only_present"] for row in rows),
            "recovered": sum(row["tesla_only_pass"] for row in rows),
        },
        "lincoln_tesla": {
            "records": sum(row["lincoln_tesla_present"] for row in rows),
            "recovered": sum(row["lincoln_tesla_pass"] for row in rows),
        },
        "routes": rows,
    }
    for mode in ("tesla_only", "lincoln_tesla"):
        summary[mode]["recovery_rate"] = (
            100.0 * summary[mode]["recovered"] / total if total else 0.0
        )
    (root / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (root / "comparison_summary.tsv").open("w", encoding="utf-8") as handle:
        handle.write(
            "route\tnative_ds\ttesla_baseline_ds\ttesla_only_pass\ttesla_only_ds\t"
            "lincoln_tesla_pass\tlincoln_tesla_ds\n"
        )
        for row in rows:
            handle.write(
                f"{row['route']}\t{row['native_ds']:.6f}\t{row['tesla_ds']:.6f}\t"
                f"{int(row['tesla_only_pass'])}\t{row['tesla_only_ds']:.6f}\t"
                f"{int(row['lincoln_tesla_pass'])}\t{row['lincoln_tesla_ds']:.6f}\n"
            )
    print(json.dumps({key: value for key, value in summary.items() if key != "routes"}, indent=2))


if __name__ == "__main__":
    main()
