#!/usr/bin/env python3
"""Collect matched, short-horizon 20 Hz vehicle-dynamics trajectories.

Every excitation starts from a freshly reset pose and prescribed forward
speed.  Keeping the trials short is important: long PRBS runs eventually hit
curbs or other map geometry and silently turn collision artefacts into
"vehicle dynamics" training labels.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import carla
import numpy as np


def _state(vehicle: carla.Vehicle) -> np.ndarray:
    velocity = vehicle.get_velocity()
    acceleration = vehicle.get_acceleration()
    transform = vehicle.get_transform()
    forward = transform.get_forward_vector()
    right = transform.get_right_vector()
    speed = velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z
    longitudinal_acceleration = (
        acceleration.x * forward.x + acceleration.y * forward.y + acceleration.z * forward.z
    )
    lateral_acceleration = acceleration.x * right.x + acceleration.y * right.y + acceleration.z * right.z
    yaw_rate = math.radians(float(vehicle.get_angular_velocity().z))
    return np.asarray(
        [speed, yaw_rate, longitudinal_acceleration, lateral_acceleration], dtype=np.float32,
    )


def _pose(vehicle: carla.Vehicle) -> np.ndarray:
    transform = vehicle.get_transform()
    return np.asarray(
        [transform.location.x, transform.location.y, math.radians(float(transform.rotation.yaw))],
        dtype=np.float32,
    )


def _csv_floats(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def _gear_for_speed(speed: float, breakpoints: list[float], gears: list[int]) -> int:
    if len(breakpoints) != len(gears):
        raise ValueError("gear speeds and gears must have the same length")
    index = int(np.argmin(np.abs(np.asarray(breakpoints) - float(speed))))
    return max(int(gears[index]), 1)


def _reset(
    world: carla.World,
    vehicle: carla.Vehicle,
    transform: carla.Transform,
    speed: float,
    gear: int | None,
    settle_ticks: int,
) -> None:
    vehicle.set_simulate_physics(False)
    vehicle.set_transform(transform)
    vehicle.set_target_velocity(carla.Vector3D())
    vehicle.set_target_angular_velocity(carla.Vector3D())
    world.tick()
    vehicle.set_simulate_physics(True)
    forward = transform.get_forward_vector()
    for _ in range(max(int(settle_ticks), 1)):
        vehicle.set_target_velocity(carla.Vector3D(
            x=forward.x * float(speed), y=forward.y * float(speed), z=forward.z * float(speed),
        ))
        vehicle.set_target_angular_velocity(carla.Vector3D())
        vehicle.apply_control(carla.VehicleControl(
            manual_gear_shift=gear is not None,
            gear=max(int(gear or 1), 1),
        ))
        world.tick()


def _schedule(
    seed: int,
    episode: int,
    ticks: int,
    hold_ticks: tuple[int, ...] = (2, 3, 4, 6, 8, 12),
) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(episode)]))
    result = np.zeros((ticks, 3), dtype=np.float32)
    step = 0
    # Match the part of TF++'s action distribution that determines normal
    # driving, while retaining a few full-lock pulses for tight turns.
    steers = np.asarray([-1.0, -0.55, -0.32, -0.16, -0.06, 0.0, 0.06, 0.16, 0.32, 0.55, 1.0])
    steer_p = np.asarray([0.01, 0.025, 0.06, 0.11, 0.16, 0.27, 0.16, 0.11, 0.06, 0.025, 0.01])
    holds = np.asarray(hold_ticks, dtype=np.int64)
    # Uniform sampling is intentional here: callers can request only holds at
    # least as long as the inverse model horizon, making its constant-action
    # rollout an in-distribution query at evaluation time.
    hold_p = np.full(len(holds), 1.0 / len(holds), dtype=np.float64)
    while step < int(ticks):
        hold = int(rng.choice(holds, p=hold_p))
        steer = float(rng.choice(steers, p=steer_p))
        draw = float(rng.random())
        # TF++ brake output is binary.  Model this actuator class exactly.
        if draw < 0.18:
            throttle, brake = 0.0, 1.0
        elif draw < 0.34:
            throttle, brake = 0.0, 0.0
        else:
            throttle, brake = float(rng.choice([0.15, 0.3, 0.5, 0.7, 0.9, 1.0])), 0.0
        end = min(step + hold, ticks)
        result[step:end] = (steer, throttle, brake)
        step = end
    return result


def _trace_schedules(
    paths: list[str], ticks: int, stride: int, limit: int,
) -> list[tuple[float, np.ndarray]]:
    """Build route-agnostic excitation windows from real TF++ control traces."""
    trajectories: list[list[dict]] = []
    for value in paths:
        current: list[dict] = []
        previous_step: int | None = None
        with Path(value).expanduser().open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                step = int(row.get("step", len(current)))
                if previous_step is not None and step <= previous_step:
                    if current:
                        trajectories.append(current)
                    current = []
                current.append(row)
                previous_step = step
        if current:
            trajectories.append(current)
    schedules: list[tuple[float, np.ndarray]] = []
    for trajectory in trajectories:
        for start in range(0, len(trajectory) - ticks + 1, max(int(stride), 1)):
            window = trajectory[start:start + ticks]
            try:
                initial_speed = float(window[0]["speed"])
                controls = np.asarray([
                    (
                        float(row["base_steer"]),
                        float(row["base_throttle"]),
                        float(row["base_brake"]),
                    )
                    for row in window
                ], dtype=np.float32)
            except (KeyError, TypeError, ValueError):
                continue
            if (
                np.isfinite(initial_speed) and 0.0 <= initial_speed <= 25.0
                and np.isfinite(controls).all()
                and np.max(np.abs(controls[:, 0])) <= 1.001
                and np.min(controls[:, 1:]) >= -0.001
                and np.max(controls[:, 1:]) <= 1.001
            ):
                schedules.append((initial_speed, controls))
    if not schedules:
        raise ValueError("No valid control windows found in TF++ traces")
    # Evenly cover all routes when the requested cap is below the available
    # overlapping windows.  Source and target calls therefore use the exact
    # same deterministic subset.
    if len(schedules) > int(limit):
        ids = np.linspace(0, len(schedules) - 1, int(limit), dtype=np.int64)
        schedules = [schedules[int(index)] for index in ids]
    return schedules


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vehicle", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2080)
    parser.add_argument("--town", default="Town10HD_Opt")
    parser.add_argument("--fixed-delta", type=float, default=0.05)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--episode-ticks", type=int, default=36)
    parser.add_argument("--settle-ticks", type=int, default=4)
    parser.add_argument("--initial-speeds", default="0,1,2,4,6,8,10,12,15")
    parser.add_argument("--gear-speeds", default="0,1,2,4,6,8,10,12,15")
    parser.add_argument("--gears", default="1,1,1,1,1,2,2,3,4")
    parser.add_argument(
        "--automatic-gearbox", action=argparse.BooleanOptionalAction, default=True,
        help="Use CARLA's automatic gearbox during excitation, matching TF++ evaluation.",
    )
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--hold-ticks", default="2,3,4,6,8,12",
        help="Comma-separated random-control hold lengths in simulator ticks.",
    )
    parser.add_argument(
        "--control-trace", action="append", default=[],
        help="Optional TF++ JSONL trace; repeat to replay real policy action windows.",
    )
    parser.add_argument("--trace-stride", type=int, default=4)
    args = parser.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.load_world(args.town)
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = float(args.fixed_delta)
    settings.no_rendering_mode = True
    world.apply_settings(settings)
    vehicle = None
    try:
        blueprint = world.get_blueprint_library().find(args.vehicle)
        spawns = world.get_map().get_spawn_points()
        if not spawns:
            raise RuntimeError("CARLA map has no spawn points")
        vehicle = world.try_spawn_actor(blueprint, spawns[0])
        if vehicle is None:
            raise RuntimeError(f"Could not spawn {args.vehicle}")
        speeds = _csv_floats(args.initial_speeds)
        gear_speeds = _csv_floats(args.gear_speeds)
        gears = [int(item) for item in args.gears.split(",") if item.strip()]
        state_rows, pose_rows, control_rows, next_rows, next_pose_rows = [], [], [], [], []
        episode_rows, step_rows = [], []
        gear_rows = []
        traced = _trace_schedules(
            args.control_trace, args.episode_ticks, args.trace_stride, args.episodes,
        ) if args.control_trace else None
        episode_count = len(traced) if traced is not None else int(args.episodes)
        hold_ticks = tuple(int(value) for value in args.hold_ticks.split(",") if value.strip())
        if not hold_ticks or min(hold_ticks) <= 0:
            raise ValueError("--hold-ticks must contain positive integers")
        for episode in range(episode_count):
            transform = spawns[episode % len(spawns)]
            initial_speed = traced[episode][0] if traced is not None else speeds[episode % len(speeds)]
            gear = None if args.automatic_gearbox else _gear_for_speed(initial_speed, gear_speeds, gears)
            _reset(world, vehicle, transform, initial_speed, gear, args.settle_ticks)
            controls = traced[episode][1] if traced is not None else _schedule(
                args.seed, episode, args.episode_ticks, hold_ticks,
            )
            for step, (steer, throttle, brake) in enumerate(controls):
                before = _state(vehicle)
                before_pose = _pose(vehicle)
                vehicle.apply_control(carla.VehicleControl(
                    steer=float(steer), throttle=float(throttle), brake=float(brake),
                    manual_gear_shift=gear is not None,
                    gear=max(int(gear or 1), 1),
                ))
                world.tick()
                after = _state(vehicle)
                after_pose = _pose(vehicle)
                state_rows.append(before)
                pose_rows.append(before_pose)
                control_rows.append((steer, throttle, brake))
                next_rows.append(after)
                next_pose_rows.append(after_pose)
                episode_rows.append(episode)
                step_rows.append(step)
                gear_rows.append(int(vehicle.get_control().gear))
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "vehicle": args.vehicle,
            "town": args.town,
            "fixed_delta": float(args.fixed_delta),
            "episodes": int(episode_count),
            "episode_ticks": int(args.episode_ticks),
            "settle_ticks": int(args.settle_ticks),
            "hold_ticks": list(hold_ticks),
            "initial_speeds": speeds,
            "gear_speeds": gear_speeds,
            "gears": gears,
            "automatic_gearbox": bool(args.automatic_gearbox),
            "control_traces": list(args.control_trace),
            "trace_stride": int(args.trace_stride),
            "seed": int(args.seed),
        }
        np.savez_compressed(
            output,
            state=np.asarray(state_rows, dtype=np.float32),
            pose=np.asarray(pose_rows, dtype=np.float32),
            control=np.asarray(control_rows, dtype=np.float32),
            next_state=np.asarray(next_rows, dtype=np.float32),
            next_pose=np.asarray(next_pose_rows, dtype=np.float32),
            episode=np.asarray(episode_rows, dtype=np.int32),
            step=np.asarray(step_rows, dtype=np.int32),
            gear=np.asarray(gear_rows, dtype=np.int8),
            metadata=np.asarray(json.dumps(metadata)),
        )
        print(json.dumps({"output": str(output), "samples": len(state_rows), "metadata": metadata}, indent=2))
    finally:
        if vehicle is not None:
            vehicle.destroy()
        world.apply_settings(original_settings)


if __name__ == "__main__":
    main()
