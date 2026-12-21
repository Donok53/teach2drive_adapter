#!/usr/bin/env python3
"""Live aggregate dashboard for the original 118 B2D results plus rescue workers."""

import argparse
import datetime
import json
import os
import re
import time
import xml.etree.ElementTree as ET


BASE_RUN = "/home/jovyan/dataset/byeongjae/runs/eval_bench2drive_tfv5_tesla_shifted_se3_clean_220_gist_4gpu_20260828"
RESCUE_RUN = "/home/jovyan/dataset/byeongjae/runs/eval_bench2drive_tfv5_tesla_shifted_se3_rescue102_gist_4gpu_20260828"
TOTAL = 220
KST = datetime.timezone(datetime.timedelta(hours=9))


def load_records(path):
    try:
        with open(path, "r", encoding="utf-8") as stream:
            data = json.load(stream)
        return data.get("_checkpoint", {}).get("records", [])
    except (OSError, ValueError, TypeError):
        return []


def route_key(record):
    value = str(record.get("route_id", ""))
    match = re.search(r"RouteScenario_(\d+)_rep\d+", value)
    return match.group(1) if match else value


def merged_records():
    records = {}
    for root in (BASE_RUN, RESCUE_RUN):
        for shard in range(4):
            path = os.path.join(root, "results", "bench2drive_{}.json".format(shard))
            for record in load_records(path):
                key = route_key(record)
                if key:
                    records[key] = record
    return list(records.values())


def score(record, name):
    try:
        return float(record.get("scores", {}).get(name, 0.0))
    except (TypeError, ValueError):
        return 0.0


def expected_routes(shard):
    path = os.path.join(RESCUE_RUN, "routes", "bench2drive_{}_tfpp_traj.xml".format(shard))
    try:
        return len(ET.parse(path).getroot().findall("route"))
    except (OSError, ET.ParseError):
        return 0


def file_age(path):
    try:
        return max(0, int(time.time() - os.path.getmtime(path)))
    except OSError:
        return None


def age_text(age):
    if age is None:
        return "-"
    if age < 60:
        return "{}s".format(age)
    if age < 3600:
        return "{}m{}s".format(age // 60, age % 60)
    return "{}h{}m".format(age // 3600, (age % 3600) // 60)


def bar(done, total, width=28):
    fraction = min(1.0, float(done) / total) if total else 0.0
    filled = int(round(fraction * width))
    return "[{}{}]".format("#" * filled, "-" * (width - filled))


def worker_state(shard, done, total, age):
    if total and done >= total:
        return "DONE"
    if os.path.exists(os.path.join(RESCUE_RUN, "HANDOFF_SHARD{}".format(shard))):
        return "HANDOFF"
    if age is None:
        return "STARTING"
    if age > 360:
        return "STALE"
    return "RUNNING"


def render():
    records = merged_records()
    evaluated = len(records)
    completed = sum(record.get("status") == "Completed" for record in records)
    route100 = sum(score(record, "score_route") >= 99.999 for record in records)
    ds100 = sum(score(record, "score_composed") >= 99.999 for record in records)
    route_sum = sum(score(record, "score_route") for record in records)
    ds_sum = sum(score(record, "score_composed") for record in records)
    route_avg = route_sum / evaluated if evaluated else 0.0
    ds_avg = ds_sum / evaluated if evaluated else 0.0
    official_so_far = ds_sum / TOTAL

    infractions = {}
    for record in records:
        for name, values in record.get("infractions", {}).items():
            if values:
                infractions[name] = infractions.get(name, 0) + 1

    now = datetime.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
    lines = [
        "Bench2Drive TFv5 Adapter — Tesla / shifted RGB+LiDAR / SE(3) / GIST 4 GPU",
        "Updated: {}".format(now),
        "",
        "PROGRESS             {} {:3d}/{}  ({:5.1f}%)".format(
            bar(evaluated, TOTAL), evaluated, TOTAL, 100.0 * evaluated / TOTAL
        ),
        "COMPLETED             {:3d}/{:<3d} ({:5.1f}% of evaluated)".format(
            completed, evaluated, 100.0 * completed / evaluated if evaluated else 0.0
        ),
        "ROUTE 100             {:3d}/{:<3d} ({:5.1f}% of evaluated)".format(
            route100, evaluated, 100.0 * route100 / evaluated if evaluated else 0.0
        ),
        "DRIVING SCORE 100     {:3d}/{:<3d} ({:5.1f}% of evaluated)".format(
            ds100, evaluated, 100.0 * ds100 / evaluated if evaluated else 0.0
        ),
        "MEAN ROUTE SCORE      {:8.3f}".format(route_avg),
        "MEAN DRIVING SCORE    {:8.3f}".format(ds_avg),
        "OFFICIAL DS SO FAR    {:8.3f}  (score sum / 220; final at 220/220)".format(official_so_far),
        "",
        "GPU  RESCUE PROGRESS  COMPLETED  ROUTE AVG   DS AVG    LOG AGE  STATE",
        "---  ---------------  ---------  ----------  --------  -------  --------",
    ]

    rescue_done = 0
    rescue_total = 0
    for shard in range(4):
        result = os.path.join(RESCUE_RUN, "results", "bench2drive_{}.json".format(shard))
        log = os.path.join(RESCUE_RUN, "logs", "shard{}_gpu{}.log".format(shard, shard))
        shard_records = load_records(result)
        done = len(shard_records)
        total = expected_routes(shard)
        age = file_age(log)
        rescue_done += done
        rescue_total += total
        c = sum(record.get("status") == "Completed" for record in shard_records)
        ravg = sum(score(record, "score_route") for record in shard_records) / done if done else 0.0
        davg = sum(score(record, "score_composed") for record in shard_records) / done if done else 0.0
        lines.append(
            " {:1d}   {:3d}/{:<3d}          {:3d}/{:<3d}       {:8.2f}  {:8.2f}  {:>7s}  {:8s}".format(
                shard, done, total, c, done, ravg, davg, age_text(age), worker_state(shard, done, total, age)
            )
        )

    lines.extend(["", "RESCUE TOTAL          {}/{}".format(rescue_done, rescue_total)])
    if infractions:
        ordered = sorted(infractions.items(), key=lambda item: (-item[1], item[0]))
        lines.extend([
            "",
            "INFRACTION ROUTES",
            "  " + "  ".join("{}={}".format(name, count) for name, count in ordered),
        ])
    lines.extend(["", "Ctrl-C stops only this dashboard; evaluation continues in tmux."])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        print("\033[2J\033[H" + render(), flush=True)
        if args.once:
            return 0
        time.sleep(max(args.refresh, 0.2))


if __name__ == "__main__":
    raise SystemExit(main())
