#!/usr/bin/env python3
"""Compare Lincoln and adapted Tesla dynamics under matched open-loop controls."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import carla
import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.collect_carla_prbs_vehicle_dynamics import (  # noqa: E402
    _csv_floats,
    _pose,
    _reset,
    _schedule,
    _state,
    _trace_schedules,
)
from teach2drive_adapter.paired_vehicle_dynamics import PairedVehicleDynamicsAdapter  # noqa: E402
from teach2drive_adapter.vehicle_response_adapter import VehicleResponseAdapter  # noqa: E402


def _static_hint(
    adapter: VehicleResponseAdapter,
    speed: float,
    steer: float,
    throttle: float,
    brake: float,
) -> tuple[float, float, float]:
    target_steer = float(adapter.steer(speed, steer))
    if brake >= 0.5:
        return target_steer, 0.0, float(brake)
    target_throttle, _ = adapter.longitudinal(speed, throttle, 0.0)
    target_throttle = max(float(target_throttle), 0.0)
    if adapter.has_joint_launch_map:
        launch_speed = float(adapter.metadata.get("joint_launch_speed_mps", 1.0))
        launch_weight = float(np.clip(1.0 - speed / max(launch_speed, 1e-6), 0.0, 1.0))
        launch_steer, launch_throttle = adapter.joint_launch(steer, throttle)
        target_steer += launch_weight * (float(launch_steer) - target_steer)
        target_throttle += launch_weight * (float(launch_throttle) - target_throttle)
    return target_steer, target_throttle, 0.0


def _spawn(world: carla.World, blueprint_id: str, transform: carla.Transform) -> carla.Vehicle:
    blueprint = world.get_blueprint_library().find(blueprint_id)
    vehicle = world.try_spawn_actor(blueprint, transform)
    if vehicle is None:
        raise RuntimeError(f"Could not spawn {blueprint_id}")
    return vehicle


def _run_episode(
    world: carla.World,
    blueprint_id: str,
    transform: carla.Transform,
    initial_speed: float,
    controls: np.ndarray,
    settle_ticks: int,
    static_adapter: VehicleResponseAdapter | None = None,
    dynamics_checkpoint: Path | None = None,
    blend: float = 0.25,
    grid_size: int = 9,
    regularization: float = 0.1,
    maximum_steer_delta: float = 0.03,
    maximum_throttle_delta: float = 0.08,
    response_tracking_only: bool = True,
    longitudinal_tracking_only: bool = False,
    static_longitudinal_prior: bool = True,
    tracking_horizon: int | None = 4,
    candidate_hold_steps: int | None = 1,
) -> dict[str, np.ndarray]:
    vehicle = _spawn(world, blueprint_id, transform)
    dynamics = None
    if dynamics_checkpoint is not None:
        dynamics = PairedVehicleDynamicsAdapter(
            dynamics_checkpoint,
            torch.device("cpu"),
            grid_size=grid_size,
            regularization=regularization,
            response_tracking_only=response_tracking_only,
            longitudinal_tracking_only=longitudinal_tracking_only,
            tracking_horizon=tracking_horizon,
            candidate_hold_steps=candidate_hold_steps,
            hint_as_center=True,
            maximum_steer_delta=maximum_steer_delta,
            maximum_throttle_delta=maximum_throttle_delta,
        )
    states: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    applied: list[tuple[float, float, float]] = []
    try:
        _reset(world, vehicle, transform, initial_speed, None, settle_ticks)
        for base_steer, base_throttle, base_brake in controls:
            before = _state(vehicle)
            steer = float(base_steer)
            throttle = float(base_throttle)
            brake = float(base_brake)
            if static_adapter is not None:
                hint = _static_hint(static_adapter, float(before[0]), steer, throttle, brake)
                if dynamics is None:
                    steer, throttle, brake = hint
                else:
                    if not static_longitudinal_prior:
                        # Keep the calibrated lateral response while asking the
                        # learned inverse to correct longitudinal response around
                        # the frozen TF++ PID command itself.
                        hint = (hint[0], throttle, brake)
                    result = dynamics.adapt(
                        float(before[0]),
                        float(before[1]),
                        steer,
                        throttle,
                        brake,
                        blend=blend,
                        target_steer_hint=hint[0],
                        target_throttle_hint=hint[1],
                        target_brake_hint=hint[2],
                        longitudinal_acceleration=float(before[2]),
                        lateral_acceleration=float(before[3]),
                    )
                    steer = float(result["applied_steer"])
                    if longitudinal_tracking_only:
                        steer = float(hint[0])
                    throttle = float(result["applied_throttle"])
                    brake = float(result["applied_brake"])
            vehicle.apply_control(carla.VehicleControl(
                steer=steer,
                throttle=throttle,
                brake=brake,
                manual_gear_shift=False,
            ))
            world.tick()
            states.append(_state(vehicle))
            poses.append(_pose(vehicle))
            applied.append((steer, throttle, brake))
    finally:
        vehicle.destroy()
        world.tick()
    return {
        "state": np.asarray(states, dtype=np.float32),
        "pose": np.asarray(poses, dtype=np.float32),
        "control": np.asarray(applied, dtype=np.float32),
    }


def _wrap_angle(value: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(value), np.cos(value))


def _errors(source: dict[str, np.ndarray], target: dict[str, np.ndarray]) -> dict[str, float]:
    source_state = source["state"]
    target_state = target["state"]
    source_pose = source["pose"]
    target_pose = target["pose"]
    delta = target_pose[:, :2] - source_pose[:, :2]
    heading = source_pose[:, 2]
    forward = np.cos(heading) * delta[:, 0] + np.sin(heading) * delta[:, 1]
    lateral = -np.sin(heading) * delta[:, 0] + np.cos(heading) * delta[:, 1]
    yaw = _wrap_angle(target_pose[:, 2] - source_pose[:, 2])
    return {
        "speed_mae": float(np.mean(np.abs(target_state[:, 0] - source_state[:, 0]))),
        "yaw_rate_mae": float(np.mean(np.abs(target_state[:, 1] - source_state[:, 1]))),
        "longitudinal_pose_mae": float(np.mean(np.abs(forward))),
        "lateral_pose_mae": float(np.mean(np.abs(lateral))),
        "yaw_pose_mae": float(np.mean(np.abs(yaw))),
        "endpoint_position_error": float(np.linalg.norm(delta[-1])),
        "endpoint_yaw_error": float(abs(yaw[-1])),
    }


def _mean_reports(reports: list[dict[str, float]]) -> dict[str, float]:
    return {
        key: float(np.mean([report[key] for report in reports]))
        for key in reports[0]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vehicle-response-adapter", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2090)
    parser.add_argument("--town", default="Town10HD_Opt")
    parser.add_argument("--fixed-delta", type=float, default=0.05)
    parser.add_argument("--source-vehicle", default="vehicle.lincoln.mkz_2020")
    parser.add_argument("--target-vehicle", default="vehicle.tesla.model3")
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--episode-ticks", type=int, default=36)
    parser.add_argument("--settle-ticks", type=int, default=12)
    parser.add_argument("--initial-speeds", default="0,1,2,4,6,8,10,12,15")
    parser.add_argument("--seed", type=int, default=3107)
    parser.add_argument("--hold-ticks", default="2,3,4,6,8,12")
    parser.add_argument("--control-trace", action="append", default=[])
    parser.add_argument("--trace-stride", type=int, default=8)
    parser.add_argument("--blend", type=float, default=0.25)
    parser.add_argument("--grid-size", type=int, default=9)
    parser.add_argument("--regularization", type=float, default=0.1)
    parser.add_argument("--maximum-steer-delta", type=float, default=0.03)
    parser.add_argument("--maximum-throttle-delta", type=float, default=0.08)
    parser.add_argument("--longitudinal-only", action="store_true")
    parser.add_argument(
        "--raw-longitudinal-center", action="store_true",
        help="Keep static steer but center longitudinal inversion on raw TF++ control.",
    )
    parser.add_argument("--all-output-tracking", action="store_true")
    parser.add_argument("--tracking-horizon", type=int, default=4)
    parser.add_argument("--candidate-hold-steps", type=int, default=1)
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

    tracking_horizon = int(args.tracking_horizon) or None
    checkpoint = Path(args.checkpoint).expanduser()
    static_adapter = VehicleResponseAdapter.load(args.vehicle_response_adapter)
    speeds = _csv_floats(args.initial_speeds)
    holds = tuple(int(value) for value in args.hold_ticks.split(",") if value.strip())
    traced = _trace_schedules(
        args.control_trace,
        args.episode_ticks,
        args.trace_stride,
        args.episodes,
    ) if args.control_trace else None
    episode_count = len(traced) if traced is not None else int(args.episodes)
    spawns = world.get_map().get_spawn_points()
    if not spawns:
        raise RuntimeError("CARLA map has no spawn points")

    static_reports: list[dict[str, float]] = []
    adapted_reports: list[dict[str, float]] = []
    action_delta_rows: list[np.ndarray] = []
    try:
        for episode in range(episode_count):
            transform = spawns[episode % len(spawns)]
            initial_speed = traced[episode][0] if traced is not None else speeds[episode % len(speeds)]
            controls = traced[episode][1] if traced is not None else _schedule(
                args.seed,
                episode,
                args.episode_ticks,
                holds,
            )
            source = _run_episode(
                world,
                args.source_vehicle,
                transform,
                initial_speed,
                controls,
                args.settle_ticks,
            )
            static = _run_episode(
                world,
                args.target_vehicle,
                transform,
                initial_speed,
                controls,
                args.settle_ticks,
                static_adapter=static_adapter,
            )
            adapted = _run_episode(
                world,
                args.target_vehicle,
                transform,
                initial_speed,
                controls,
                args.settle_ticks,
                static_adapter=static_adapter,
                dynamics_checkpoint=checkpoint,
                blend=args.blend,
                grid_size=args.grid_size,
                regularization=args.regularization,
                maximum_steer_delta=args.maximum_steer_delta,
                maximum_throttle_delta=args.maximum_throttle_delta,
                longitudinal_tracking_only=args.longitudinal_only,
                static_longitudinal_prior=not args.raw_longitudinal_center,
                response_tracking_only=not args.all_output_tracking,
                tracking_horizon=tracking_horizon,
                candidate_hold_steps=args.candidate_hold_steps,
            )
            static_reports.append(_errors(source, static))
            adapted_reports.append(_errors(source, adapted))
            action_delta_rows.append(adapted["control"] - static["control"])
            if (episode + 1) % 16 == 0:
                print(f"episodes={episode + 1}/{episode_count}", flush=True)
    finally:
        world.apply_settings(original_settings)

    static_mean = _mean_reports(static_reports)
    adapted_mean = _mean_reports(adapted_reports)
    improvement = {
        key: float((static_mean[key] - adapted_mean[key]) / max(static_mean[key], 1e-9))
        for key in static_mean
    }
    action_delta = np.concatenate(action_delta_rows, axis=0)
    payload: dict[str, Any] = {
        "episodes": episode_count,
        "episode_ticks": int(args.episode_ticks),
        "source_vehicle": args.source_vehicle,
        "target_vehicle": args.target_vehicle,
        "checkpoint": str(checkpoint),
        "vehicle_response_adapter": str(Path(args.vehicle_response_adapter).expanduser()),
        "blend": float(args.blend),
        "longitudinal_only": bool(args.longitudinal_only),
        "static_longitudinal_prior": not bool(args.raw_longitudinal_center),
        "all_output_tracking": bool(args.all_output_tracking),
        "tracking_horizon": tracking_horizon,
        "candidate_hold_steps": int(args.candidate_hold_steps),
        "static_error": static_mean,
        "adapted_error": adapted_mean,
        "relative_improvement": improvement,
        "action_delta_mean_abs": {
            "steer": float(np.mean(np.abs(action_delta[:, 0]))),
            "throttle": float(np.mean(np.abs(action_delta[:, 1]))),
            "brake": float(np.mean(np.abs(action_delta[:, 2]))),
        },
        "per_episode": {
            "static": static_reports,
            "adapted": adapted_reports,
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "per_episode"}, indent=2))


if __name__ == "__main__":
    main()
