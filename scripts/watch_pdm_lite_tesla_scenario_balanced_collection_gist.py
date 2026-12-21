#!/usr/bin/env python3
from __future__ import annotations

import csv
import datetime as dt
import os
import time
from pathlib import Path


ROOT = Path("/home/jovyan/dataset/byeongjae")
NAME = "pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1"
DATASET = ROOT / "datasets" / NAME
RUN = ROOT / "runs" / f"{NAME}_collect"
MANIFEST = DATASET / "selection_manifest.tsv"
KST = dt.timezone(dt.timedelta(hours=9), "KST")
TARGET_FRAMES = 43200
GPU_COUNT = 4
STALL_SECONDS = 180
WORKER_SCRIPT = "run_pdm_lite_tesla_scenario_balanced_queue_worker_gist.sh"


def fields(path: Path) -> dict[str, str]:
    try:
        return dict(
            line.split("=", 1)
            for line in path.read_text(encoding="utf-8").splitlines()
            if "=" in line
        )
    except OSError:
        return {}


def progress_bar(done: int, total: int, width: int = 28) -> str:
    ratio = min(1.0, done / total) if total else 0.0
    filled = int(ratio * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def age_text(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def pid_alive(pid_text: str | None) -> bool:
    try:
        os.kill(int(pid_text or ""), 0)
        return True
    except (OSError, ValueError):
        return False


def worker_process_alive(gpu: int) -> bool:
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = [part.decode(errors="replace") for part in cmdline.read_bytes().split(b"\0") if part]
        except OSError:
            continue
        for index, arg in enumerate(args[:-1]):
            if arg.endswith(WORKER_SCRIPT) and args[index + 1] == str(gpu):
                return True
    return False


def live_frames(gpu: int, route_id: int) -> tuple[int, float | None]:
    route_root = RUN / "staging" / f"gpu{gpu}" / f"route_{route_id:05d}"
    best_count = 0
    latest_mtime = None
    for measurements in route_root.glob("attempt_*/data/*/measurements"):
        files = list(measurements.glob("*.json*"))
        if len(files) > best_count:
            best_count = len(files)
        for path in files:
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            latest_mtime = mtime if latest_mtime is None else max(latest_mtime, mtime)
    return best_count, latest_mtime


def render() -> None:
    with MANIFEST.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    done_rows = []
    active = []
    new_times = []
    for row in rows:
        route_id = int(row["route_id"])
        key = f"route_{route_id:05d}"
        done_path = RUN / "queue" / "done" / f"{key}.done"
        claim_path = RUN / "queue" / "claims" / f"{key}.claim"
        if done_path.exists():
            value = fields(done_path)
            value.update(row)
            done_rows.append(value)
            if value.get("source") == "new" and value.get("completed"):
                try:
                    new_times.append(dt.datetime.fromisoformat(value["completed"]))
                except ValueError:
                    pass
        elif claim_path.exists():
            value = fields(claim_path)
            value.update(row)
            active.append(value)

    now = time.time()
    frames = sum(int(row.get("frames", 0)) for row in done_rows)
    reused = sum(row.get("source") == "reused" for row in done_rows)
    newly_done = sum(row.get("source") == "new" for row in done_rows)
    remaining = len(rows) - len(done_rows)
    eta = "측정 중"
    if len(new_times) >= 4:
        elapsed = (max(new_times) - min(new_times)).total_seconds() / 3600
        if elapsed > 0:
            rate = (len(new_times) - 1) / elapsed
            eta = f"약 {remaining / rate:.1f}시간 (최근 전체 처리율 {rate:.1f} route/h)"

    active_by_gpu = {int(row["gpu"]): row for row in active}
    gpu_rows = []
    inflight_frames = 0
    for gpu in range(GPU_COUNT):
        row = active_by_gpu.get(gpu)
        if row is None:
            if not remaining:
                state = "DONE"
            else:
                state = "IDLE" if worker_process_alive(gpu) else "STOPPED"
            gpu_rows.append((gpu, state, "-", "-", 0, None))
            continue

        route_id = int(row["route_id"])
        count, latest_mtime = live_frames(gpu, route_id)
        inflight_frames += count
        worker_log = RUN / f"worker_gpu{gpu}.log"
        try:
            heartbeat_age = now - worker_log.stat().st_mtime
        except OSError:
            heartbeat_age = None
        try:
            claim_age = now - (RUN / "queue" / "claims" / f"route_{route_id:05d}.claim").stat().st_mtime
        except OSError:
            claim_age = None

        update_age = now - latest_mtime if latest_mtime is not None else heartbeat_age
        if not pid_alive(row.get("pid")):
            state = "STOPPED"
        elif heartbeat_age is not None and heartbeat_age <= 30:
            state = "RUN"
        elif count == 0 and claim_age is not None and claim_age <= STALL_SECONDS:
            state = "LOADING"
        elif update_age is not None and update_age <= STALL_SECONDS:
            state = "RUN"
        else:
            state = "STALLED"
        gpu_rows.append((gpu, state, str(route_id), row["scenario_type"], count, update_age))

    print("\033[2J\033[H", end="")
    print("Tesla PDM-Lite scenario-balanced paired RGB+LiDAR — 3h v1")
    print(f"Updated: {dt.datetime.now(KST):%Y-%m-%d %H:%M:%S %Z}\n")
    print(
        f"ROUTES  {progress_bar(len(done_rows), len(rows))} "
        f"{len(done_rows):3d}/{len(rows)} ({len(done_rows) * 100 / len(rows):5.1f}%)"
    )
    print(
        f"FRAMES  {progress_bar(frames, TARGET_FRAMES)} "
        f"{frames:5d}/{TARGET_FRAMES} ({frames * 100 / TARGET_FRAMES:5.1f}%)"
        f"  +{inflight_frames} collecting"
    )
    print(f"DETAIL   reused {reused} | newly collected {newly_done} | remaining {remaining}")
    print(f"ETA      {eta}\n")
    print("GPU  STATE     ROUTE  LIVE FRAMES  LAST UPDATE  SCENARIO")
    print("---  --------  -----  -----------  -----------  --------------------------------")
    for gpu, state, route_id, scenario, count, update_age in gpu_rows:
        print(
            f"{gpu:>3}  {state:<8}  {route_id:>5}  {count:>11}  "
            f"{age_text(update_age):>11}  {scenario}"
        )

    unhealthy = [str(gpu) for gpu, state, *_ in gpu_rows if state in {"STALLED", "STOPPED"}]
    if unhealthy:
        print(f"\nWARNING  GPU {', '.join(unhealthy)} needs attention")
    else:
        print("\nSTATUS   all 4 GPU workers healthy")
    print("\nCtrl-C: dashboard only")


while True:
    render()
    time.sleep(5)
