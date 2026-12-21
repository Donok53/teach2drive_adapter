#!/usr/bin/env python3
"""Compact live dashboard for training -> B2D diagnostic-20 evaluation."""

from __future__ import annotations

import csv
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path


TRAIN_RUN = Path(
    os.environ.get(
        "TRAIN_RUN",
        "/home/jovyan/dataset/byeongjae/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830",
    )
)
EVAL_RUN = Path(
    os.environ.get(
        "EVAL_RUN",
        "/home/jovyan/dataset/byeongjae/runs/eval_tesla_se3_placement_ablation_b2d_diagnostic20_seed0_20260830",
    )
)
VARIANTS = ("post_only", "pre_only", "pre_post")


def read_summary(path: Path):
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle, delimiter="\t"))
    except Exception:
        return []


def read_variant_rows(variant_dir: Path):
    merged = read_summary(variant_dir / "summary.tsv")
    if merged:
        return merged
    rows = []
    for path in sorted(variant_dir.glob("summary_gpu*.tsv")):
        rows.extend(read_summary(path))
    return list({row.get("mission", ""): row for row in rows if row.get("mission")}.values())


def bar(done: int, total: int, width: int = 24) -> str:
    filled = min(width, int(done * width / max(total, 1)))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


while True:
    os.system("clear")
    print("Tesla SE(3) placement ablation — training + B2D diagnostic-20")
    print("Updated:", datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"))
    print()

    train_done = len(list((TRAIN_RUN / "train").glob("*/*/TRAIN_COMPLETE")))
    train_failed = len(list((TRAIN_RUN / "tasks/failed").glob("*")))
    train_state = "DONE" if (TRAIN_RUN / "ALL_TRAIN_COMPLETE").exists() else "RUN"
    if train_failed:
        train_state = "ERROR"
    print(f"TRAIN  {bar(train_done, 9)} {train_done}/9  state={train_state}")
    for variant in VARIANTS:
        count = len(list((TRAIN_RUN / "train" / variant).glob("*/TRAIN_COMPLETE")))
        print(f"       {variant:<10} {count}/3")

    print()
    if (EVAL_RUN / "ALL_EVAL_COMPLETE").exists():
        eval_state = "DONE"
    elif (EVAL_RUN / "EVAL_VALIDATION_FAILED").exists() or (EVAL_RUN / "EVAL_PROCESS_FAILED").exists():
        eval_state = "ERROR"
    elif (TRAIN_RUN / "ALL_TRAIN_COMPLETE").exists():
        eval_state = "RUN"
    else:
        eval_state = "WAITING"
    panel_hash = EVAL_RUN / "panel/PANEL_SHA256.txt"
    panel = panel_hash.read_text(encoding="utf-8").strip()[:12] if panel_hash.is_file() else "pending"
    print(f"EVAL   state={eval_state}  B2D 10 sensitive + 5 stable + 5 hard  panel={panel}")
    print("       VARIANT       DONE   PERFECT  SENS  STABLE  HARD   ROUTE   DS     LOG_AGE")
    for variant in VARIANTS:
        rows = read_variant_rows(EVAL_RUN / variant)
        counts = Counter(row.get("outcome", "") for row in rows)
        mean_route = sum(float(row["score_route"]) for row in rows) / len(rows) if rows else 0.0
        mean_score = sum(float(row["score_composed"]) for row in rows) / len(rows) if rows else 0.0
        logs = list((EVAL_RUN / variant).glob("worker_gpu*.log"))
        age = int(time.time() - max((path.stat().st_mtime for path in logs), default=time.time()))
        groups = Counter(row.get("group", "") for row in rows)
        print(
            f"       {variant:<12} {len(rows):>2}/20  {counts['PASS']:>7}  "
            f"{groups['sensitive']:>2}/10  {groups['stable']:>2}/5   {groups['hard']:>2}/5  "
            f"{mean_route:>5.1f}  {mean_score:>5.1f}  {age:>5}s"
        )

    if (EVAL_RUN / "BEST_VARIANT.txt").is_file():
        print()
        print("BEST  ", (EVAL_RUN / "BEST_VARIANT.txt").read_text(encoding="utf-8").strip())
        comparison = EVAL_RUN / "comparison.tsv"
        if comparison.is_file():
            print(comparison.read_text(encoding="utf-8").strip())
    print()
    print("Ctrl-C: dashboard only")
    time.sleep(10)
