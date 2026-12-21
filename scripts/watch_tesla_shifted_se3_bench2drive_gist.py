#!/usr/bin/env python3
"""Live dashboard for the GIST-only Tesla shifted-sensor Bench2Drive run."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, List, Optional


DATA_ROOT = Path("/home/jovyan/dataset/byeongjae/runs")
MAIN_RUN = DATA_ROOT / "eval_bench2drive_tesla_shifted_se3_220_gist_valid_v1_20260826"
SHARD2_RUN = DATA_ROOT / "eval_bench2drive_tesla_shifted_se3_shard2_gist_helper_20260826"
SHARD3_RUN = DATA_ROOT / "eval_bench2drive_tesla_shifted_se3_shard3_gist_helpers_20260826"
ROUTE28330_RETRY = (
    DATA_ROOT
    / "eval_bench2drive_tesla_shifted_se3_route28330_retry_gist_gpu1_20260826"
    / "validated_result.json"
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


def active_route(path: Path) -> str:
    matches = ACTIVE_RE.findall(read_text(path))
    return matches[-1] if matches else "waiting"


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
    paths = {
        0: [MAIN_RUN / "results/bench2drive_0.json"],
        1: [MAIN_RUN / "results/bench2drive_1.json"],
        2: [SHARD2_RUN / "results/bench2drive_2.json"],
        3: [
            SHARD3_RUN / "results/bench2drive_3_head.json",
            SHARD3_RUN / "results/bench2drive_3_tail.json",
        ],
    }
    logs = {
        0: [MAIN_RUN / "logs/shard0_gpu3.log"],
        1: [MAIN_RUN / "logs/shard1_gpu1.log"],
        2: [SHARD2_RUN / "shard2.log"],
        3: [SHARD3_RUN / "logs/head.log", SHARD3_RUN / "logs/tail.log"],
    }
    records = {
        shard: [record for path in shard_paths for record in load_records(path)]
        for shard, shard_paths in paths.items()
    }
    route28330_retry = load_records(ROUTE28330_RETRY)
    if len(route28330_retry) == 1:
        replacement = route28330_retry[0]
        records[3] = [
            replacement if record.get("route_id") == replacement.get("route_id") else record
            for record in records[3]
        ]
    skips = {shard: skip_count(logs[shard]) for shard in range(4)}
    valid_shards = [shard for shard in range(4) if skips[shard] == 0]
    valid_records = [record for shard in valid_shards for record in records[shard]]
    invalid_done = sum(len(records[shard]) for shard in range(4) if skips[shard] > 0)

    done = len(valid_records)
    passed = sum(b2d_success(record) for record in valid_records)
    perfect_count = sum(perfect(record) for record in valid_records)
    route_sum = sum(score(record, "score_route") for record in valid_records)
    driving_sum = sum(score(record, "score_composed") for record in valid_records)
    infractions = infraction_counts(valid_records)

    lines = [
        "Bench2Drive Adapted TF++ — GIST only / Tesla / shifted RGB+LiDAR / SE(3) ensemble",
        f"Updated: {(datetime.now(timezone.utc) + timedelta(hours=9)).strftime('%Y-%m-%d %H:%M:%S KST')}",
        "",
        f"VALID PROGRESS       {bar(done, OFFICIAL_TOTAL)} {done:3d}/{OFFICIAL_TOTAL}  ({done * 100.0 / OFFICIAL_TOTAL:5.1f}%)",
        f"B2D SUCCESS          {passed:3d}/{done:<3d} ({passed * 100.0 / max(done, 1):5.1f}% of evaluated)",
        f"PERFECT / NO PENALTY {perfect_count:3d}/{done:<3d} ({perfect_count * 100.0 / max(done, 1):5.1f}% of evaluated)",
        f"MEAN ROUTE SCORE      {route_sum / max(done, 1):7.3f}",
        f"MEAN DRIVING SCORE    {driving_sum / max(done, 1):7.3f}",
        f"OFFICIAL DS SO FAR    {driving_sum / OFFICIAL_TOTAL:7.3f}  (final only at 220/220)",
        "",
        "EXECUTOR     WORK       PROGRESS  SUCCESS  ROUTE AVG  DS AVG   ACTIVE",
        "-----------  ---------  --------  -------  ---------  -------  ------------------------",
    ]

    shard3_head_count = len(load_records(paths[3][0]))
    workers = [
        ("GIST-GPU3", "shard0", records[0], 55, active_route(logs[0][0]), skips[0]),
        ("GIST-GPU2", "shard2", records[2], 55, active_route(logs[2][0]), skips[2]),
        ("GIST-GPU0", "s3 head", records[3][:shard3_head_count], 28, active_route(logs[3][0]), skip_count([logs[3][0]])),
        ("GIST-GPU1", "s3 tail", records[3][shard3_head_count:], 27, active_route(logs[3][1]), skip_count([logs[3][1]])),
    ]
    if (MAIN_RUN / "results/bench2drive_1.json").exists():
        workers.append(("GIST-GPU1", "shard1", records[1], 55, active_route(logs[1][0]), skips[1]))
    else:
        workers.append(("GIST-GPU1", "shard1", [], 55, "waiting", 0))

    for executor, work, worker_records, total, active, worker_skips in workers:
        state = "INVALID" if worker_skips else f"{sum(b2d_success(r) for r in worker_records):2d}/{len(worker_records):<2d}"
        lines.append(
            f"{executor:<11}  {work:<9}  {len(worker_records):2d}/{total:<2d}     {state:<7}  "
            f"{mean(worker_records, 'score_route'):9.2f}  {mean(worker_records, 'score_composed'):7.2f}  {active[:24]}"
        )

    lines.extend([
        "",
        "SHARD  LOCATION       PROGRESS  PASS/PERFECT  VALIDATION  LAST RESULT",
        "-----  -------------  --------  ------------  ----------  ------------------------------",
    ])
    locations = {0: "GIST GPU3", 1: "GIST GPU1", 2: "GIST GPU2", 3: "GIST GPU0+1"}
    for shard in range(4):
        shard_records = records[shard]
        last = shard_records[-1] if shard_records else None
        last_result = "-"
        if last:
            label = "PASS" if b2d_success(last) else "FAIL"
            last_result = f"{short_route(last)} {label} DS={score(last, 'score_composed'):.2f}"
        validation = "OK" if skips[shard] == 0 else f"INVALID skip={skips[shard]}"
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

    lines.extend(["", f"VALIDATION: scenario skips={sum(skips.values())}; excluded records={invalid_done}"])
    if sum(skips.values()):
        lines.append("STATUS: INVALID SHARD DETECTED — its scores are excluded")
    elif done == OFFICIAL_TOTAL:
        lines.append("STATUS: COMPLETE — all 220 valid GIST routes are ready")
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
