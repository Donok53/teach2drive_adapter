#!/usr/bin/env python3
"""Watch four GIST rescue workers until each has recorded four routes."""

import datetime
import json
import os
import subprocess
import time


RUN_DIR = "/home/jovyan/dataset/byeongjae/runs/eval_bench2drive_tfv5_tesla_shifted_se3_rescue102_gist_4gpu_20260828"
WORKER = "/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826/scripts/run_tesla_shifted_se3_bench2drive_tf5_rescue_gist.sh"
PORTS = [(34100, 54100), (34300, 54300), (34500, 54500), (34700, 54700)]
TARGET = 4
POLL_SEC = 30


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def record_count(gpu):
    path = os.path.join(RUN_DIR, "results", "bench2drive_{}.json".format(gpu))
    try:
        with open(path, "r", encoding="utf-8") as stream:
            return len(json.load(stream)["_checkpoint"]["records"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def log_age(gpu):
    path = os.path.join(RUN_DIR, "logs", "shard{}_gpu{}.log".format(gpu, gpu))
    try:
        return max(0, int(time.time() - os.path.getmtime(path)))
    except OSError:
        return -1


def tmux_alive(gpu):
    result = subprocess.run(
        ["tmux", "has-session", "-t", "b2d_tesla_rescue_gpu{}".format(gpu)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def process_alive(port):
    needle = "--port={}".format(port)
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            raw = open("/proc/{}/cmdline".format(name), "rb").read()
        except OSError:
            continue
        args = [item.decode("utf-8", "replace") for item in raw.split(b"\0") if item]
        if needle in args and any("leaderboard_evaluator.py" in item for item in args):
            return True
    return False


def restart_worker(gpu):
    rpc, tm = PORTS[gpu]
    session = "b2d_tesla_rescue_gpu{}".format(gpu)
    command = (
        "env RUN_DIR={run} MAX_LOG_IDLE_SEC=300 DEFER_AFTER_ATTEMPTS=2 "
        "bash {worker} {gpu} {gpu} {rpc} {tm}"
    ).format(run=RUN_DIR, worker=WORKER, gpu=gpu, rpc=rpc, tm=tm)
    subprocess.check_call(["tmux", "new-session", "-d", "-s", session, command])


def main():
    monitor_log = os.path.join(RUN_DIR, "monitor_until4.log")
    while True:
        counts = [record_count(gpu) for gpu in range(4)]
        states = []
        for gpu in range(4):
            session = tmux_alive(gpu)
            evaluator = process_alive(PORTS[gpu][0])
            age = log_age(gpu)
            action = ""
            if counts[gpu] < TARGET and not session and not evaluator:
                try:
                    restart_worker(gpu)
                    session = True
                    action = " auto-restarted"
                except Exception as error:
                    action = " restart-failed={!r}".format(error)
            states.append(
                "gpu{}={}/{} tmux={} eval={} log_age={}s{}".format(
                    gpu, counts[gpu], TARGET, int(session), int(evaluator), age, action
                )
            )
        line = "{} {}".format(stamp(), " | ".join(states))
        print(line, flush=True)
        with open(monitor_log, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        if all(count >= TARGET for count in counts):
            print("{} target reached: {}".format(stamp(), counts), flush=True)
            return 0
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    raise SystemExit(main())
