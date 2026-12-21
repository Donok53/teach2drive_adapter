#!/usr/bin/env python3
"""Live dashboard for the clean TFv5 Tesla shifted-sensor Bench2Drive run."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, List, Optional


RUN = (
    Path("/home/jovyan/dataset/byeongjae/runs")
    / "eval_bench2drive_tfv5_tesla_shifted_se3_clean_220_gist_4gpu_20260828"
)
OFFICIAL_TOTAL = 220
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


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def newest(paths: List[Path]) -> Optional[Path]:
    existing = [path for path in paths if path.exists()]
    if not existing:
        return None
    return max(existing, key=lambda path: path.stat().st_mtime)


def active_route(path: Path) -> str:
    matches = ACTIVE_RE.findall(read_text(path))
    return matches[-1] if matches else "waiting"


def shard_location(shard: int) -> str:
    text = read_text(RUN / f"MANIFEST_SHARD{shard}.txt")
    match = re.search(r"^execution=GIST GPU([0-3])$", text, re.MULTILINE)
    return f"GIST GPU{match.group(1)}" if match else f"GIST GPU{shard}"


def skip_count(paths: Iterable[Path]) -> int:
    return sum(read_text(path).count("Skipping scenario") for path in paths)


def b2d_success(record: dict) -> bool:
    if record.get("status") not in {"Completed", "Perfect"}:
        return False
    for name, values in record.get("infractions", {}).items():
        if name != "min_speed_infractions" and values:
            return False
    return True


def perfect(record: dict) -> bool:
    return record.get("status") in {"Completed", "Perfect"} and not any(
        record.get("infractions", {}).values()
    )


def score(record: dict, key: str) -> float:
    try:
        return float(record.get("scores", {}).get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def mean(records: List[dict], key: str) -> float:
    return sum(score(record, key) for record in records) / max(len(records), 1)


def bar(done: int, total: int, width: int = 28) -> str:
    filled = min(width, int(done * width / max(total, 1)))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def short_route(record: Optional[dict]) -> str:
    if not record:
        return "-"
    return str(record.get("route_id", "-")).replace("RouteScenario_", "")


def infraction_counts(records: List[dict]) -> Counter:
    result = Counter()
    for record in records:
        for name, values in record.get("infractions", {}).items():
            if values:
                result[name] += 1
    return result


def render() -> str:
    paths = {shard: [RUN / f"results/bench2drive_{shard}.json"] for shard in range(4)}
    logs = {
        shard: sorted((RUN / "logs").glob(f"shard{shard}_gpu*.log"))
        for shard in range(4)
    }
    records = {
        shard: [record for path in shard_paths for record in load_records(path)]
        for shard, shard_paths in paths.items()
    }
    skips = {shard: skip_count(logs[shard]) for shard in range(4)}
    all_records = [record for shard in range(4) for record in records[shard]]
    route_ids = [str(record.get("route_id", "")) for record in all_records]
    unique_count = len(set(route_ids))

    done = len(all_records)
    passed = sum(b2d_success(record) for record in all_records)
    perfect_count = sum(perfect(record) for record in all_records)
    route_sum = sum(score(record, "score_route") for record in all_records)
    driving_sum = sum(score(record, "score_composed") for record in all_records)
    infractions = infraction_counts(all_records)
    tesla_confirmed = all(
        not log_paths or not any(path.exists() for path in log_paths)
        or "RouteScenario ego_vehicle_model=vehicle.tesla.model3" in "".join(read_text(path) for path in log_paths)
        for log_paths in logs.values()
    )

    lines = [
        "Bench2Drive TFv5 Adapted — GIST / Tesla / shifted RGB+LiDAR / SE(3) ensemble",
        f"Updated: {(datetime.now(timezone.utc) + timedelta(hours=9)).strftime('%Y-%m-%d %H:%M:%S KST')}",
        "",
        f"OFFICIAL PROGRESS    {bar(done, OFFICIAL_TOTAL)} {done:3d}/{OFFICIAL_TOTAL}  ({done * 100.0 / OFFICIAL_TOTAL:5.1f}%)",
        f"UNIQUE ROUTES        {unique_count:3d}/{OFFICIAL_TOTAL}   duplicate records={done - unique_count}",
        f"TESLA BLUEPRINT      {'CONFIRMED' if tesla_confirmed else 'NOT CONFIRMED'}",
        f"B2D SUCCESS          {passed:3d}/{done:<3d} ({passed * 100.0 / max(done, 1):5.1f}% of evaluated)",
        f"PERFECT / NO PENALTY {perfect_count:3d}/{done:<3d} ({perfect_count * 100.0 / max(done, 1):5.1f}% of evaluated)",
        f"MEAN ROUTE SCORE      {route_sum / max(done, 1):7.3f}",
        f"MEAN DRIVING SCORE    {driving_sum / max(done, 1):7.3f}",
        f"OFFICIAL DS SO FAR    {driving_sum / OFFICIAL_TOTAL:7.3f}  (final only at 220/220)",
        "",
        "EXECUTOR     WORK       PROGRESS  SUCCESS  ROUTE AVG  DS AVG   ACTIVE",
        "-----------  ---------  --------  -------  ---------  -------  ------------------------",
    ]

    workers = []
    for shard in range(4):
        latest_log = newest(logs[shard])
        active = active_route(latest_log) if latest_log else "waiting"
        location = shard_location(shard)
        workers.append(
            (location.replace(" ", "-"), f"shard{shard}", records[shard], 55,
             active, skips[shard])
        )

    for executor, work, worker_records, total, active, worker_skips in workers:
        state = f"{sum(b2d_success(r) for r in worker_records):2d}/{len(worker_records):<2d}"
        lines.append(
            f"{executor:<11}  {work:<9}  {len(worker_records):2d}/{total:<2d}     {state:<7}  "
            f"{mean(worker_records, 'score_route'):9.2f}  {mean(worker_records, 'score_composed'):7.2f}  {active[:24]}"
        )

    lines.extend([
        "",
        "SHARD  LOCATION       PROGRESS  PASS/PERFECT  VALIDATION  LAST RESULT",
        "-----  -------------  --------  ------------  ----------  ------------------------------",
    ])
    locations = {shard: shard_location(shard) for shard in range(4)}
    for shard in range(4):
        shard_records = records[shard]
        last = shard_records[-1] if shard_records else None
        last_result = "-"
        if last:
            label = "PASS" if b2d_success(last) else "FAIL"
            last_result = f"{short_route(last)} {label} DS={score(last, 'score_composed'):.2f}"
        validation = "OK" if skips[shard] == 0 else f"setup-skip={skips[shard]}"
        lines.append(
            f"  {shard}    {locations[shard]:<13}  {len(shard_records):2d}/55     "
            f"{sum(b2d_success(r) for r in shard_records):2d}/{sum(perfect(r) for r in shard_records):<2d}         "
            f"{validation:<10}  {last_result[:30]}"
        )

    lines.extend(["", "INFRACTION ROUTES"])
    if infractions:
        lines.append("  " + "  ".join(
            f"{name.replace('_infractions', '').replace('collisions_', 'collision_')}={count}"
            for name, count in infractions.most_common()
        ))
    else:
        lines.append("  none recorded yet")

    lines.extend(["", f"BENCHMARK NOTE: scenario setup skips={sum(skips.values())} (reported, not silently excluded)"])
    if done == OFFICIAL_TOTAL and unique_count == OFFICIAL_TOTAL and tesla_confirmed:
        lines.append("STATUS: COMPLETE — exactly 220 unique TFv5/Tesla results")
    elif done > OFFICIAL_TOTAL or unique_count != done:
        lines.append("STATUS: RESULT INTEGRITY ERROR — duplicates or unexpected route IDs")
    else:
        lines.append("STATUS: RUNNING ON GIST — Ctrl-C stops only this dashboard")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        output = render()
        if args.once:
            print(output)
            return 0
        print("\033[2J\033[H" + output, end="", flush=True)
        time.sleep(max(args.refresh, 0.2))


if __name__ == "__main__":
    raise SystemExit(main())
