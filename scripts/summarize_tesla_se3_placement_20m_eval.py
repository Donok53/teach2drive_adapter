#!/usr/bin/env python3
"""Validate and rank the three matched B2D diagnostic-20 evaluations."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


VARIANTS = ("post_only", "pre_only", "pre_post")


def load_rows(run_dir: Path, variant: str) -> list[dict[str, str]]:
    path = run_dir / variant / "summary.tsv"
    if not path.is_file():
        raise ValueError(f"missing summary: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 20:
        raise ValueError(f"{variant}: expected 20 rows, found {len(rows)}")
    missions = [row["mission"] for row in rows]
    if len(set(missions)) != 20:
        raise ValueError(f"{variant}: duplicate mission rows in {path}")
    invalid = [row["mission"] for row in rows if row["outcome"] == "INVALID"]
    if invalid:
        raise ValueError(f"{variant}: infrastructure-invalid missions remain: {invalid}")
    if any(row["outcome"] not in {"PASS", "FAIL"} for row in rows):
        raise ValueError(f"{variant}: unexpected outcome in {path}")
    return rows


def load_panel(run_dir: Path) -> tuple[dict[str, dict[str, str]], str]:
    panel_dir = run_dir / "panel"
    manifest = panel_dir / "manifest.tsv"
    panel_hash = panel_dir / "PANEL_SHA256.txt"
    if not manifest.is_file() or not panel_hash.is_file():
        raise ValueError("frozen diagnostic panel metadata missing")
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 20 or len({row["key"] for row in rows}) != 20:
        raise ValueError("diagnostic panel is not exactly 20 unique routes")
    groups = {group: sum(row["group"] == group for row in rows) for group in ("sensitive", "stable", "hard")}
    if groups != {"sensitive": 10, "stable": 5, "hard": 5}:
        raise ValueError(f"bad diagnostic composition: {groups}")
    return {row["key"]: row for row in rows}, panel_hash.read_text(encoding="utf-8").strip()


def metrics(rows: list[dict[str, str]]) -> dict[str, float | int]:
    count = len(rows)
    return {
        "missions": count,
        "pass": sum(row["outcome"] == "PASS" for row in rows),
        "fail": sum(row["outcome"] == "FAIL" for row in rows),
        "mean_route": sum(float(row["score_route"]) for row in rows) / count,
        "mean_penalty": sum(float(row["score_penalty"]) for row in rows) / count,
        "mean_composed": sum(float(row["score_composed"]) for row in rows) / count,
        "infractions": sum(max(0, int(row["num_infractions"])) for row in rows),
    }


def group_metrics(rows: list[dict[str, str]]) -> dict[str, dict[str, float | int]]:
    return {
        group: metrics([row for row in rows if row["group"] == group])
        for group in ("sensitive", "stable", "hard")
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()

    panel, panel_hash = load_panel(run_dir)
    rows_by_variant = {variant: load_rows(run_dir, variant) for variant in VARIANTS}
    mission_sets = {variant: set(row["mission"] for row in rows) for variant, rows in rows_by_variant.items()}
    if len({frozenset(value) for value in mission_sets.values()}) != 1:
        raise ValueError(f"mission sets are not identical: {mission_sets}")
    expected_missions = set(panel)
    for variant, missions in mission_sets.items():
        if missions != expected_missions:
            raise ValueError(f"{variant}: evaluated routes differ from frozen diagnostic panel")

    summary = {variant: metrics(rows) for variant, rows in rows_by_variant.items()}
    subgroup_summary = {variant: group_metrics(rows) for variant, rows in rows_by_variant.items()}
    ranking = sorted(
        VARIANTS,
        key=lambda variant: (
            float(summary[variant]["mean_composed"]),
            int(summary[variant]["pass"]),
            float(summary[variant]["mean_route"]),
        ),
        reverse=True,
    )
    best = ranking[0]

    with (run_dir / "comparison.tsv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "rank", "variant", "missions", "pass", "fail", "mean_route",
            "mean_penalty", "mean_composed", "infractions",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for rank, variant in enumerate(ranking, start=1):
            row = dict(summary[variant])
            row.update(rank=rank, variant=variant)
            for name in ("mean_route", "mean_penalty", "mean_composed"):
                row[name] = f"{float(row[name]):.3f}"
            writer.writerow(row)

    mission_rows = {
        variant: {row["mission"]: row for row in rows}
        for variant, rows in rows_by_variant.items()
    }
    baseline = mission_rows["post_only"]
    paired = {}
    for variant in ("pre_only", "pre_post"):
        wins = ties = losses = 0
        for mission, base_row in baseline.items():
            delta = float(mission_rows[variant][mission]["score_composed"]) - float(
                base_row["score_composed"]
            )
            if delta > 1e-6:
                wins += 1
            elif delta < -1e-6:
                losses += 1
            else:
                ties += 1
        paired[variant] = {"wins": wins, "ties": ties, "losses": losses}

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "missions": 20,
            "panel": "tesla_lidar_diagnostic20_v1",
            "panel_sha256": panel_hash,
            "composition": {"sensitive": 10, "stable": 5, "hard": 5},
            "seed": 0,
            "ego_vehicle": "vehicle.tesla.model3",
            "camera": "shifted",
            "lidar": "shifted",
            "paired_mission_set": True,
            "training_max_epochs": {"post_only": 15, "pre_only": 15, "pre_post": 20},
            "early_stop_patience": 3,
            "valid_policy_failures_counted": True,
            "infrastructure_invalid_allowed": False,
        },
        "ranking": ranking,
        "best_variant": best,
        "summary": summary,
        "subgroup_summary": subgroup_summary,
        "paired_vs_post_only": paired,
    }
    (run_dir / "comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "BEST_VARIANT.txt").write_text(best + "\n", encoding="utf-8")

    lines = [
        "# Tesla SE(3) placement adapter — B2D diagnostic-20 result",
        "",
        "Same frozen 20 routes (10 LiDAR-sensitive + 5 stable + 5 hard), seed 0,",
        "Tesla Model 3, shifted camera, shifted LiDAR.",
        "Training caps: post_only=15, pre_only=15, pre_post=20; early-stop patience=3.",
        f"Panel SHA-256: `{panel_hash}`",
        "Valid policy failures are scored; infrastructure-invalid runs block ranking.",
        "",
        f"Best variant: **{best}** (primary key: mean composed/driving score)",
        "",
        "| Rank | Variant | Pass | Route | Penalty | Composed | Infractions |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for rank, variant in enumerate(ranking, start=1):
        item = summary[variant]
        lines.append(
            f"| {rank} | {variant} | {item['pass']}/20 | {item['mean_route']:.2f} | "
            f"{item['mean_penalty']:.3f} | {item['mean_composed']:.2f} | {item['infractions']} |"
        )
    lines.extend([
        "",
        "Subgroup mean composed/driving score:",
        "",
        "| Variant | Sensitive 10 | Stable 5 | Hard 5 |",
        "|---|---:|---:|---:|",
    ])
    for variant in ranking:
        groups = subgroup_summary[variant]
        lines.append(
            f"| {variant} | {groups['sensitive']['mean_composed']:.2f} | "
            f"{groups['stable']['mean_composed']:.2f} | {groups['hard']['mean_composed']:.2f} |"
        )
    lines.extend(["", "Paired composed-score comparison against `post_only`:", ""])
    for variant in ("pre_only", "pre_post"):
        item = paired[variant]
        lines.append(
            f"- `{variant}`: {item['wins']} wins / {item['ties']} ties / {item['losses']} losses"
        )
    lines.extend([
        "",
        "Detailed raw summaries:",
        "",
        "- `post_only/summary.tsv`",
        "- `pre_only/summary.tsv`",
        "- `pre_post/summary.tsv`",
    ])
    (run_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "ALL_EVAL_COMPLETE").touch()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
