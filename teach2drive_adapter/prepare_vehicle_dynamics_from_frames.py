from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _wrap(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def _episode_dirs(root: Path, limit: int) -> list[Path]:
    result = sorted(path for path in root.glob("episode_*") if (path / "frames.jsonl").is_file())
    return result if limit <= 0 else result[:limit]


def _load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert saved CARLA frames into clean, causal vehicle-dynamics transitions",
    )
    parser.add_argument("--episode-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-dt", type=float, default=0.25)
    parser.add_argument("--dt-tolerance", type=float, default=0.03)
    parser.add_argument("--maximum-speed", type=float, default=40.0)
    parser.add_argument("--maximum-acceleration", type=float, default=20.0)
    parser.add_argument("--maximum-yaw-rate", type=float, default=4.0)
    parser.add_argument("--limit-episodes", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.episode_root).expanduser()
    episodes = _episode_dirs(root, args.limit_episodes)
    if not episodes:
        raise FileNotFoundError(f"no frames.jsonl episodes under {root}")

    states: list[np.ndarray] = []
    next_states: list[np.ndarray] = []
    controls: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    next_poses: list[np.ndarray] = []
    episode_ids: list[int] = []
    steps: list[int] = []
    rejected = {"dt": 0, "nonfinite": 0, "state": 0, "control": 0}
    episode_report = []

    for episode_index, episode_dir in enumerate(episodes):
        rows = _load_rows(episode_dir / "frames.jsonl")
        if len(rows) < 3:
            continue
        speed = np.asarray([abs(float(row.get("odom", {}).get("v_forward", 0.0))) for row in rows])
        yaw = np.asarray([float(row.get("odom", {}).get("yaw", 0.0)) for row in rows])
        times = np.asarray([float(row.get("time", index * args.expected_dt)) for index, row in enumerate(rows)])
        dt = np.diff(times)
        yaw_rate = np.zeros(len(rows), dtype=np.float64)
        acceleration = np.zeros(len(rows), dtype=np.float64)
        valid_dt = (dt > 1e-4) & (np.abs(dt - args.expected_dt) <= args.dt_tolerance)
        yaw_rate[1:] = np.asarray([_wrap(value) for value in np.diff(yaw)]) / np.maximum(dt, 1e-4)
        acceleration[1:] = np.diff(speed) / np.maximum(dt, 1e-4)
        yaw_rate[0] = yaw_rate[1]
        acceleration[0] = acceleration[1]
        lateral_acceleration = speed * yaw_rate
        accepted = 0
        for index in range(len(rows) - 1):
            if not valid_dt[index]:
                rejected["dt"] += 1
                continue
            current = np.asarray(
                (speed[index], yaw_rate[index], acceleration[index], lateral_acceleration[index]),
                dtype=np.float32,
            )
            following = np.asarray(
                (speed[index + 1], yaw_rate[index + 1], acceleration[index + 1], lateral_acceleration[index + 1]),
                dtype=np.float32,
            )
            control_dict = rows[index].get("control", {})
            action = np.asarray(
                (
                    float(control_dict.get("steer", 0.0)),
                    float(control_dict.get("throttle", 0.0)),
                    float(control_dict.get("brake", 0.0)),
                ),
                dtype=np.float32,
            )
            if not np.isfinite(np.concatenate((current, following, action))).all():
                rejected["nonfinite"] += 1
                continue
            if (
                max(current[0], following[0]) > args.maximum_speed
                or max(abs(current[1]), abs(following[1])) > args.maximum_yaw_rate
                or max(abs(current[2]), abs(following[2])) > args.maximum_acceleration
            ):
                rejected["state"] += 1
                continue
            if not (-1.001 <= action[0] <= 1.001 and 0.0 <= action[1] <= 1.001 and 0.0 <= action[2] <= 1.001):
                rejected["control"] += 1
                continue
            odom = rows[index].get("odom", {})
            next_odom = rows[index + 1].get("odom", {})
            states.append(current)
            next_states.append(following)
            controls.append(action)
            poses.append(np.asarray((odom.get("x", 0.0), odom.get("y", 0.0), odom.get("yaw", 0.0)), dtype=np.float32))
            next_poses.append(np.asarray((next_odom.get("x", 0.0), next_odom.get("y", 0.0), next_odom.get("yaw", 0.0)), dtype=np.float32))
            episode_ids.append(episode_index)
            steps.append(index)
            accepted += 1
        episode_report.append({"episode": episode_dir.name, "frames": len(rows), "transitions": accepted})

    if not states:
        raise RuntimeError("all dynamics transitions were filtered")
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        state=np.stack(states),
        next_state=np.stack(next_states),
        control=np.stack(controls),
        pose=np.stack(poses),
        next_pose=np.stack(next_poses),
        episode=np.asarray(episode_ids, dtype=np.int64),
        step=np.asarray(steps, dtype=np.int64),
    )
    report = {
        "schema": "vehicle_dynamics_frames_v1",
        "episode_root": str(root),
        "episodes": len(episode_report),
        "transitions": len(states),
        "rejected": rejected,
        "expected_dt": args.expected_dt,
        "state": ["speed", "yaw_rate", "longitudinal_acceleration", "lateral_acceleration"],
        "control": ["steer", "throttle", "brake"],
        "episode_report": episode_report,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "episode_report"}, indent=2))


if __name__ == "__main__":
    main()
