#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
from datetime import datetime
from zoneinfo import ZoneInfo


RUN_DIR = os.environ.get(
    "LONGEST6_RUN_DIR",
    "/home/jovyan/dataset/byeongjae/runs/eval_longest6_tesla_shifted_se3_gist_v1_20260827",
)
TITLE = os.environ.get(
    "LONGEST6_TITLE",
    "Longest6 — Tesla / shifted RGB+LiDAR / SE(3) ensemble — GIST 4 GPU",
)


def read_records() -> list[tuple[int, float, float, float, str]]:
    records = []
    pattern = os.path.join(RUN_DIR, "results", "longest6_*.json")
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            row = payload.get("_checkpoint", {}).get("records", [])[-1]
            route_id = int(os.path.basename(path)[9:11])
        except (OSError, ValueError, IndexError, KeyError, json.JSONDecodeError):
            continue
        scores = row.get("scores", {})
        records.append(
            (
                route_id,
                float(scores.get("score_route", 0.0)),
                float(scores.get("score_penalty", 0.0)),
                float(scores.get("score_composed", 0.0)),
                str(row.get("status", "-")),
            )
        )
    return records


def process_running(pattern: str) -> bool:
    result = subprocess.run(
        ["pgrep", "-f", pattern],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def gpu_utilization() -> dict[int, str]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    values = {}
    for line in result.stdout.splitlines():
        try:
            index, util, memory = (part.strip() for part in line.split(","))
            values[int(index)] = f"{int(util):3d}%/{int(memory):5d}M"
        except (ValueError, TypeError):
            continue
    return values


def bar(done: int, total: int, width: int = 28) -> str:
    filled = min(width, done * width // total)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def render() -> None:
    records = read_records()
    done = len(records)
    route_avg = sum(row[1] for row in records) / done if done else 0.0
    penalty_avg = sum(row[2] for row in records) / done if done else 0.0
    ds_avg = sum(row[3] for row in records) / done if done else 0.0
    gpu_stats = gpu_utilization()
    now = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S KST")

    print("\033[2J\033[H", end="")
    print(TITLE)
    print(f"Updated: {now}\n")
    print(f"PROGRESS      {bar(done, 36)} {done:2d}/36  {done * 100 / 36:5.1f}%")
    print(f"ROUTE AVG     {route_avg:.3f}")
    print(f"PENALTY AVG   {penalty_avg:.3f}")
    print(f"DRIVING AVG   {ds_avg:.3f}\n")
    print(
        f"{'GPU':<6} {'DONE':<8} {'STATE':<10} {'ACTIVE':<8} "
        f"{'GPU%/MEM':<12} {'LAST_RESULT':<12}"
    )
    print(
        f"{'---':<6} {'----':<8} {'-----':<10} {'------':<8} "
        f"{'--------':<12} {'-----------':<12}"
    )
    for worker in range(4):
        done_files = []
        for path in glob.glob(os.path.join(RUN_DIR, "state", "route*.done")):
            try:
                owner = int(open(path, encoding="utf-8").read().strip())
            except (OSError, ValueError):
                continue
            if owner == worker:
                done_files.append(path)
        done_files.sort(key=os.path.getmtime)
        last_id = int(os.path.basename(done_files[-1])[5:7]) if done_files else None
        last = next((row for row in records if row[0] == last_id), None)
        active_path = os.path.join(RUN_DIR, "state", f"worker{worker}.active")
        active = "-"
        try:
            fields = dict(
                item.split("=", 1)
                for item in open(active_path, encoding="utf-8").read().split()
                if "=" in item
            )
            active = fields.get("route", "-")
        except OSError:
            pass
        complete = os.path.exists(os.path.join(RUN_DIR, f"WORKER{worker}_COMPLETE"))
        worker_running = process_running(
            rf"[r]un_tesla_shifted_se3_longest6_gist_worker.sh {worker} {worker}"
        )
        if complete:
            state = "DONE"
        elif worker_running and active != "-":
            state = "RUN"
        elif worker_running:
            state = "WAIT"
        else:
            state = "STOPPED"
        last_result = f"DS={last[3]:.2f}" if last else "-"
        print(
            f"{worker:<6} {len(done_files):<8} {state:<10} {active:<8} "
            f"{gpu_stats.get(worker, '-'):<12} {last_result:<12}"
        )

    if os.path.exists(os.path.join(RUN_DIR, "ALL_COMPLETE")):
        status = "COMPLETE"
    elif os.path.exists(os.path.join(RUN_DIR, "SUPERVISOR_FAILED")):
        status = "COMPLETE WITH FAILED ROUTES"
    elif process_running("[q]ueue_tesla_shifted_se3_longest6_gist.sh"):
        status = "QUEUED/RUNNING — Ctrl-C stops only this dashboard"
    elif process_running("[s]chedule_gist_e80_longest6_v2_after_b2d.sh"):
        status = "SCHEDULED — waiting for e80 Bench2Drive to release GIST GPUs"
    else:
        status = "NOT RUNNING"
    print(f"\nSTATUS: {status}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", type=float, default=5.0)
    args = parser.parse_args()
    while True:
        render()
        time.sleep(max(args.refresh, 0.2))


if __name__ == "__main__":
    raise SystemExit(main())
