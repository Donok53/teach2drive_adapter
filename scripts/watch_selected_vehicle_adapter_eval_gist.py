#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


RUN_ROOT = Path(
    "/home/jovyan/dataset/byeongjae/runs/vehicle_adapter_after_b2d_tesla_20260827"
)
MODES = (
    ("tesla_only", "TESLA-ONLY", (0, 1)),
    ("lincoln_tesla", "LINCOLN+TESLA", (2, 3)),
)
KST = timezone(timedelta(hours=9))


def load_records(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["_checkpoint"]["records"]
    except (OSError, KeyError, TypeError, ValueError):
        return []


def passed(record: dict) -> bool:
    if record.get("status") not in {"Completed", "Perfect"}:
        return False
    return not any(
        values
        for name, values in record.get("infractions", {}).items()
        if name != "min_speed_infractions"
    )


def route_id(record: dict) -> str:
    return str(record.get("route_id", "-")).replace("RouteScenario_", "").replace("_rep0", "")


def active_route(log_path: Path) -> str:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace").replace("\0", "")
    except OSError:
        return "loading"
    lines = [line for line in text.splitlines() if "Preparing RouteScenario_" in line]
    if not lines:
        return "loading"
    return lines[-1].split("RouteScenario_", 1)[1].split(" ", 1)[0]


def bar(done: int, total: int, width: int = 24) -> str:
    filled = int(width * done / max(total, 1))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def process_state(port: int) -> str:
    result = subprocess.run(
        ["bash", "-lc", f"ps -eo args | grep -F -- 'carla-rpc-port={port}' | grep -v grep >/dev/null"],
        check=False,
    )
    return "RUN" if result.returncode == 0 else "STOP"


def render() -> None:
    summaries = {}
    parts = []
    for mode, label, gpus in MODES:
        combined = []
        index = {}
        for part, gpu in enumerate(gpus):
            records = load_records(RUN_ROOT / f"eval_{mode}" / "results" / f"part{part}.json")
            combined.extend(records)
            index.update({route_id(record): record for record in records})
            last = records[-1] if records else {}
            log = RUN_ROOT / f"eval_{mode}" / "logs" / f"part{part}_gpu{gpu}.log"
            port = (32000, 32150, 32300, 32450)[gpu]
            parts.append({
                "label": label,
                "gpu": gpu,
                "done": len(records),
                "pass": sum(passed(record) for record in records),
                "active": active_route(log),
                "last": route_id(last) if last else "-",
                "last_ds": float(last.get("scores", {}).get("score_composed", 0.0)) if last else 0.0,
                "state": process_state(port),
            })
        count = len(combined)
        summaries[mode] = {
            "label": label,
            "done": count,
            "pass": sum(passed(record) for record in combined),
            "route": sum(float(record.get("scores", {}).get("score_route", 0.0)) for record in combined) / max(count, 1),
            "ds": sum(float(record.get("scores", {}).get("score_composed", 0.0)) for record in combined) / max(count, 1),
            "index": index,
        }

    common = sorted(set(summaries["tesla_only"]["index"]) & set(summaries["lincoln_tesla"]["index"]), key=int)
    tesla_wins = lincoln_wins = ties = 0
    for key in common:
        left = float(summaries["tesla_only"]["index"][key].get("scores", {}).get("score_composed", 0.0))
        right = float(summaries["lincoln_tesla"]["index"][key].get("scores", {}).get("score_composed", 0.0))
        if abs(left - right) < 1e-6:
            ties += 1
        elif left > right:
            tesla_wins += 1
        else:
            lincoln_wins += 1

    print("\033[2J\033[H", end="")
    print("Vehicle dynamics adapter selected-route evaluation — GIST 4 GPU")
    print(f"Updated: {datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S KST')}\n")
    print("METHOD          PROGRESS                         STRICT PASS   ROUTE AVG   DS AVG")
    print("--------------  -------------------------------  ------------  ----------  --------")
    for mode, _, _ in MODES:
        item = summaries[mode]
        rate = 100.0 * item["pass"] / max(item["done"], 1)
        print(
            f"{item['label']:<14}  {bar(item['done'], 50)} {item['done']:>2}/50   "
            f"{item['pass']:>2}/{item['done']:<2} {rate:5.1f}%   {item['route']:>10.3f}  {item['ds']:>8.3f}"
        )
    print()
    print("GPU  METHOD          PROGRESS  PASS   PROCESS  ACTIVE ROUTE  LAST RESULT")
    print("---  --------------  --------  -----  -------  ------------  -----------------------")
    for item in parts:
        print(
            f" {item['gpu']}   {item['label']:<14}  {item['done']:>2}/25     {item['pass']:>2}   "
            f"{item['state']:<7}  {item['active']:<12}  {item['last']:<8} DS={item['last_ds']:.2f}"
        )
    print()
    print(
        f"MATCHED ROUTES: {len(common)}   TESLA-ONLY wins={tesla_wins}   "
        f"LINCOLN+TESLA wins={lincoln_wins}   ties={ties}"
    )
    if (RUN_ROOT / "ALL_COMPLETE").is_file():
        print("STATUS: COMPLETE")
    elif any(item["state"] == "STOP" and item["done"] < 25 for item in parts):
        print("STATUS: WARNING — one or more workers stopped before 25/25")
    else:
        print("STATUS: RUNNING — Ctrl-C stops only this dashboard")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", type=float, default=3.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        render()
        if args.once:
            return 0
        time.sleep(max(args.refresh, 0.5))


if __name__ == "__main__":
    raise SystemExit(main())
