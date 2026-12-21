#!/usr/bin/env python3
"""Collect warm-started vehicle calibration trials using real-vehicle signals.

CARLA supplies repeatable trials here, but neither the saved inputs nor the
training contract rely on perfect simulator state, route identity, expert
future poses, or canonical cameras.  The same fields can be logged from CAN,
IMU, and GNSS/INS on a closed proving ground.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import carla
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from teach2drive_adapter.real_vehicle_calibration import build_calibration_schedules


def _state(vehicle: carla.Vehicle) -> np.ndarray:
    velocity = vehicle.get_velocity()
    acceleration = vehicle.get_acceleration()
    transform = vehicle.get_transform()
    forward = transform.get_forward_vector()
    right = transform.get_right_vector()
    return np.asarray([
        velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z,
        math.radians(float(vehicle.get_angular_velocity().z)),
        acceleration.x * forward.x + acceleration.y * forward.y + acceleration.z * forward.z,
        acceleration.x * right.x + acceleration.y * right.y + acceleration.z * right.z,
    ], dtype=np.float32)


def _pose(vehicle: carla.Vehicle) -> np.ndarray:
    transform = vehicle.get_transform()
    return np.asarray([
        transform.location.x,
        transform.location.y,
        math.radians(float(transform.rotation.yaw)),
    ], dtype=np.float32)


def _apply(vehicle: carla.Vehicle, values: np.ndarray) -> None:
    steer, throttle, brake = (float(value) for value in values)
    vehicle.apply_control(carla.VehicleControl(
        steer=steer,
        throttle=0.0 if brake >= 0.5 else throttle,
        brake=brake,
        manual_gear_shift=False,
    ))


def _reset(
    world: carla.World,
    vehicle: carla.Vehicle,
    transform: carla.Transform,
    speed: float,
    yaw_rate: float,
) -> None:
    vehicle.set_simulate_physics(False)
    vehicle.set_transform(transform)
    vehicle.set_target_velocity(carla.Vector3D())
    vehicle.set_target_angular_velocity(carla.Vector3D())
    world.tick()
    vehicle.set_simulate_physics(True)
    forward = transform.get_forward_vector()
    vehicle.set_target_velocity(carla.Vector3D(
        x=forward.x * speed, y=forward.y * speed, z=forward.z * speed,
    ))
    vehicle.set_target_angular_velocity(carla.Vector3D(z=math.degrees(yaw_rate)))
    _apply(vehicle, np.zeros(3, dtype=np.float32))
    world.tick()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vehicle", required=True)
    parser.add_argument("--control-trace", action="append", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2090)
    parser.add_argument("--town", default="Town10HD_Opt")
    parser.add_argument("--fixed-delta", type=float, default=0.05)
    parser.add_argument("--history-ticks", type=int, default=12)
    parser.add_argument("--horizon-ticks", type=int, default=12)
    parser.add_argument("--trace-stride", type=int, default=20)
    parser.add_argument("--anchor-limit", type=int, default=512)
    parser.add_argument("--steer-delta", type=float, default=0.04)
    parser.add_argument("--throttle-delta", type=float, default=0.08)
    args = parser.parse_args()

    schedules = build_calibration_schedules(
        args.control_trace,
        history_ticks=args.history_ticks,
        horizon_ticks=args.horizon_ticks,
        stride=args.trace_stride,
        anchor_limit=args.anchor_limit,
        steer_delta=args.steer_delta,
        throttle_delta=args.throttle_delta,
    )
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
            raise RuntimeError(f"could not spawn {args.vehicle}")

        state_rows: list[np.ndarray] = []
        pose_rows: list[np.ndarray] = []
        control_rows: list[np.ndarray] = []
        base_control_rows: list[np.ndarray] = []
        next_state_rows: list[np.ndarray] = []
        next_pose_rows: list[np.ndarray] = []
        episode_rows: list[int] = []
        step_rows: list[int] = []
        variant_rows: list[str] = []
        trace_rows: list[int] = []
        anchor_rows: list[int] = []
        gear_rows: list[int] = []
        measurement_rows: list[bool] = []

        for episode, schedule in enumerate(schedules):
            transform = spawns[episode % len(spawns)]
            _reset(
                world, vehicle, transform,
                schedule.initial_speed, schedule.initial_yaw_rate,
            )
            # Save the warm-up too.  It is a causal history feature, while the
            # measurement mask prevents it from becoming an inverse target.
            trial_controls = np.concatenate((schedule.history_control, schedule.applied_control), axis=0)
            trial_base = np.concatenate((schedule.history_control, schedule.base_control), axis=0)
            measurement = np.concatenate((
                np.zeros(len(schedule.history_control), dtype=bool),
                np.ones(len(schedule.applied_control), dtype=bool),
            ))
            for step, (control, base_control, is_measurement) in enumerate(zip(
                trial_controls, trial_base, measurement,
            )):
                before = _state(vehicle)
                before_pose = _pose(vehicle)
                _apply(vehicle, control)
                world.tick()
                state_rows.append(before)
                pose_rows.append(before_pose)
                control_rows.append(control)
                base_control_rows.append(base_control)
                next_state_rows.append(_state(vehicle))
                next_pose_rows.append(_pose(vehicle))
                episode_rows.append(episode)
                step_rows.append(step)
                variant_rows.append(schedule.variant)
                trace_rows.append(schedule.trace_id)
                anchor_rows.append(schedule.anchor_step)
                gear_rows.append(int(vehicle.get_control().gear))
                measurement_rows.append(bool(is_measurement))

        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema": "real_vehicle_compatible_dynamics_v1",
            "vehicle": args.vehicle,
            "town": args.town,
            "fixed_delta": float(args.fixed_delta),
            "episodes": len(schedules),
            "history_ticks": int(args.history_ticks),
            "horizon_ticks": int(args.horizon_ticks),
            "trace_stride": int(args.trace_stride),
            "anchor_limit": int(args.anchor_limit),
            "steer_delta": float(args.steer_delta),
            "throttle_delta": float(args.throttle_delta),
            "control_traces": list(args.control_trace),
            "model_inputs": [
                "speed", "yaw_rate", "longitudinal_acceleration",
                "lateral_acceleration", "control_history",
            ],
            "simulator_only_model_inputs": [],
            "expert_labels_used": False,
            "canonical_sensor_required": False,
        }
        np.savez_compressed(
            output,
            state=np.asarray(state_rows, dtype=np.float32),
            pose=np.asarray(pose_rows, dtype=np.float32),
            control=np.asarray(control_rows, dtype=np.float32),
            base_control=np.asarray(base_control_rows, dtype=np.float32),
            next_state=np.asarray(next_state_rows, dtype=np.float32),
            next_pose=np.asarray(next_pose_rows, dtype=np.float32),
            episode=np.asarray(episode_rows, dtype=np.int32),
            step=np.asarray(step_rows, dtype=np.int16),
            variant=np.asarray(variant_rows, dtype="U16"),
            trace_id=np.asarray(trace_rows, dtype=np.int16),
            anchor_step=np.asarray(anchor_rows, dtype=np.int32),
            gear=np.asarray(gear_rows, dtype=np.int8),
            measurement=np.asarray(measurement_rows, dtype=bool),
            metadata=np.asarray(json.dumps(metadata)),
        )
        print(json.dumps({
            "output": str(output), "samples": len(state_rows), "metadata": metadata,
        }, indent=2), flush=True)
    finally:
        if vehicle is not None:
            vehicle.destroy()
        world.apply_settings(original_settings)


if __name__ == "__main__":
    main()
