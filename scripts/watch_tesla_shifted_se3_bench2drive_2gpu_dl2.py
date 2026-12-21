#!/usr/bin/env python3
"""Live aggregate dashboard for the two-GPU Tesla SE(3) Bench2Drive run."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional


DEFAULT_RUN_DIR = Path(
    "/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/data/runs/"
    "eval_bench2drive_tesla_shifted_se3_220_2gpu_seed0_v5_20260826"
)
OFFICIAL_TOTAL = 220
SHARD_TOTAL = 55
GPU_SHARDS = {0: (0, 2), 1: (1, 3)}
ACTIVE_RE = re.compile(r"Preparing RouteScenario_([^ ]+)")


def load_records(path: Path) -> List[dict]:
    for _ in range(3):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            records = data.get("_checkpoint", {}).get("records", [])
            return records if isinstance(records, list) else []
        except (OSError, ValueError, TypeError):
            time.sleep(0.05)
    return []


def b2d_success(record: dict) -> bool:
    if record.get("status") not in {"Completed", "Perfect"}:
        return False
    for name, values in record.get("infractions", {}).items():
        if name != "min_speed_infractions" and values:
            return False
    return True


def perfect(record: dict) -> bool:
    if record.get("status") not in {"Completed", "Perfect"}:
        return False
    return not any(record.get("infractions", {}).values())


def score(record: dict, key: str) -> float:
    try:
        return float(record.get("scores", {}).get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def active_route(log_path: Path) -> str:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "waiting"
    matches = ACTIVE_RE.findall(text)
    return matches[-1] if matches else "starting"


def bar(done: int, total: int, width: int = 28) -> str:
    filled = min(width, int(done * width / max(total, 1)))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def short_route_id(record: Optional[dict]) -> str:
    if not record:
        return "-"
    return str(record.get("route_id", "-")).replace("RouteScenario_", "")


def infraction_counts(records: List[dict]) -> Counter:
    counts = Counter()
    for record in records:
        for name, values in record.get("infractions", {}).items():
            if values:
                counts[name] += 1
    return counts


def shard_state(run_dir: Path, shard: int) -> Dict[str, object]:
    records = load_records(run_dir / "results" / f"bench2drive_{shard}.json")
    last = records[-1] if records else None
    return {
        "shard": shard,
        "records": records,
        "done": len(records),
        "passed": sum(b2d_success(record) for record in records),
        "perfect": sum(perfect(record) for record in records),
        "route_sum": sum(score(record, "score_route") for record in records),
        "driving_sum": sum(score(record, "score_composed") for record in records),
        "active": active_route(run_dir / "logs" / f"shard{shard}.log"),
        "last": last,
    }


def render(run_dir: Path) -> str:
    shards = {shard: shard_state(run_dir, shard) for shard in range(4)}
    all_records = [
        record
        for shard in range(4)
        for record in shards[shard]["records"]  # type: ignore[index]
    ]
    done = len(all_records)
    passed = sum(b2d_success(record) for record in all_records)
    perfect_count = sum(perfect(record) for record in all_records)
    route_sum = sum(score(record, "score_route") for record in all_records)
    driving_sum = sum(score(record, "score_composed") for record in all_records)
    route_mean = route_sum / max(done, 1)
    driving_mean = driving_sum / max(done, 1)
    success_rate = passed * 100.0 / max(done, 1)
    infractions = infraction_counts(all_records)

    lines = [
        "Bench2Drive Adapted TF++ — Tesla / shifted RGB+LiDAR / SE(3) ensemble / 2 GPU",
        f"Updated: {(datetime.now(timezone.utc) + timedelta(hours=9)).strftime('%Y-%m-%d %H:%M:%S KST')}",
        "",
        f"PROGRESS             {bar(done, OFFICIAL_TOTAL)} {done:3d}/{OFFICIAL_TOTAL}  ({done * 100.0 / OFFICIAL_TOTAL:5.1f}%)",
        f"B2D SUCCESS          {passed:3d}/{done:<3d} ({success_rate:5.1f}% of evaluated)   official denominator: {passed * 100.0 / OFFICIAL_TOTAL:5.1f}%",
        f"PERFECT / NO PENALTY {perfect_count:3d}/{done:<3d} ({perfect_count * 100.0 / max(done, 1):5.1f}% of evaluated)",
        f"MEAN ROUTE SCORE      {route_mean:7.3f}",
        f"MEAN DRIVING SCORE    {driving_mean:7.3f}",
        f"OFFICIAL DS SO FAR    {driving_sum / OFFICIAL_TOTAL:7.3f}  (score sum / 220; final only when 220/220)",
        "",
        "GPU  SHARDS   PROGRESS   SUCCESS    PERFECT   ROUTE AVG   DS AVG    ACTIVE",
        "---  -------  ---------  ---------  --------  ----------  --------  ----------------",
    ]

    for gpu, shard_ids in GPU_SHARDS.items():
        worker_records = [
            record
            for shard in shard_ids
            for record in shards[shard]["records"]  # type: ignore[index]
        ]
        worker_done = len(worker_records)
        worker_pass = sum(b2d_success(record) for record in worker_records)
        worker_perfect = sum(perfect(record) for record in worker_records)
        worker_route = sum(score(record, "score_route") for record in worker_records) / max(worker_done, 1)
        worker_ds = sum(score(record, "score_composed") for record in worker_records) / max(worker_done, 1)
        active_shard = shard_ids[1] if int(shards[shard_ids[1]]["done"]) > 0 else shard_ids[0]
        active = str(shards[active_shard]["active"])
        lines.append(
            f" {gpu}    {shard_ids[0]},{shard_ids[1]}      {worker_done:3d}/110    "
            f"{worker_pass:3d}/{worker_done:<3d}   {worker_perfect:3d}/{worker_done:<3d}   "
            f"{worker_route:8.2f}  {worker_ds:8.2f}  s{active_shard}:{active[:11]}"
        )

    lines.extend(
        [
            "",
            "SHARD  GPU  PROGRESS  PASS/PERFECT  LAST RESULT",
            "-----  ---  --------  ------------  ------------------------------",
        ]
    )
    shard_gpu = {0: 0, 1: 1, 2: 0, 3: 1}
    for shard in range(4):
        row = shards[shard]
        last = row["last"]
        last_result = "-"
        if isinstance(last, dict):
            label = "PASS" if b2d_success(last) else "FAIL"
            last_result = f"{short_route_id(last)} {label} DS={score(last, 'score_composed'):.2f}"
        lines.append(
            f"  {shard}     {shard_gpu[shard]}    {int(row['done']):2d}/{SHARD_TOTAL:<2d}     "
            f"{int(row['passed']):2d}/{int(row['perfect']):<2d}         {last_result[:30]}"
        )

    lines.extend(["", "INFRACTION ROUTES"])
    if infractions:
        displayed = [
            f"{name.replace('_infractions', '').replace('collisions_', 'collision_')}={count}"
            for name, count in infractions.most_common()
        ]
        lines.append("  " + "  ".join(displayed))
    else:
        lines.append("  none recorded yet")

    lines.extend(
        [
            "",
            "STATUS: COMPLETE — official merged metrics are ready"
            if (run_dir / "ALL_COMPLETE").exists()
            else "STATUS: RUNNING — Ctrl-C stops only this dashboard",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--refresh", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    while True:
        output = render(args.run_dir)
        if args.once:
            print(output)
            return 0
        print("\033[2J\033[H" + output, end="", flush=True)
        time.sleep(max(args.refresh, 0.2))


if __name__ == "__main__":
    raise SystemExit(main())
