#!/usr/bin/env python3
"""Collect deterministic 20 Hz open-loop response sweeps for one CARLA vehicle.

The sweep is deliberately independent of TF++, routes, and traffic.  It records
the motion caused by a small grid of normalized steering/throttle/brake inputs
from matched initial speeds.  Source and target sweeps can therefore be paired
to learn a vehicle-only control map without imitating an expert policy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import carla
import numpy as np


def _csv_floats(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def _speed(vehicle: carla.Vehicle) -> float:
    velocity = vehicle.get_velocity()
    return float(math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2))


def _forward_velocity(transform: carla.Transform, speed: float) -> carla.Vector3D:
    forward = transform.get_forward_vector()
    return carla.Vector3D(x=forward.x * speed, y=forward.y * speed, z=forward.z * speed)


def _physics_metadata(vehicle: carla.Vehicle, physics: carla.VehiclePhysicsControl) -> dict:
    torque_curve = [
        [float(point.x), float(point.y)] for point in getattr(physics, "torque_curve", [])
    ]
    gears = [
        {
            "ratio": float(gear.ratio),
            "down_ratio": float(gear.down_ratio),
            "up_ratio": float(gear.up_ratio),
        }
        for gear in getattr(physics, "forward_gears", [])
    ]
    wheels = []
    for wheel in physics.wheels:
        position = getattr(wheel, "position", None)
        wheels.append({
            "position": [float(position.x), float(position.y), float(position.z)] if position else None,
            "max_steer_angle": float(wheel.max_steer_angle),
            "radius": float(wheel.radius),
            "tire_friction": float(wheel.tire_friction),
            "damping_rate": float(wheel.damping_rate),
        })
    extent = vehicle.bounding_box.extent
    return {
        "mass": float(physics.mass),
        "drag_coefficient": float(physics.drag_coefficient),
        "center_of_mass": [float(physics.center_of_mass.x), float(physics.center_of_mass.y), float(physics.center_of_mass.z)],
        "bounding_box_extent": [float(extent.x), float(extent.y), float(extent.z)],
        "torque_curve": torque_curve,
        "max_rpm": float(getattr(physics, "max_rpm", 0.0)),
        "final_ratio": float(getattr(physics, "final_ratio", 0.0)),
        "use_gear_autobox": bool(getattr(physics, "use_gear_autobox", True)),
        "gear_switch_time": float(getattr(physics, "gear_switch_time", 0.0)),
        "clutch_strength": float(getattr(physics, "clutch_strength", 0.0)),
        "forward_gears": gears,
        "wheels": wheels,
    }


def _manual_control(*, steer: float = 0.0, throttle: float = 0.0, brake: float = 0.0, gear: int | None = None) -> carla.VehicleControl:
    return carla.VehicleControl(
        steer=float(steer), throttle=float(throttle), brake=float(brake),
        manual_gear_shift=gear is not None, gear=max(int(gear or 1), 1),
    )


def _learn_forward_gear(
    world: carla.World,
    vehicle: carla.Vehicle,
    transform: carla.Transform,
    target_speed: float,
    max_ticks: int,
) -> int:
    """Reach the requested speed naturally so CARLA chooses a valid gear."""
    vehicle.set_simulate_physics(False)
    vehicle.set_transform(transform)
    vehicle.set_target_velocity(carla.Vector3D())
    vehicle.set_target_angular_velocity(carla.Vector3D())
    world.tick()
    vehicle.set_simulate_physics(True)
    for _ in range(max_ticks):
        vehicle.apply_control(carla.VehicleControl(throttle=1.0, manual_gear_shift=False))
        world.tick()
        if _speed(vehicle) >= max(float(target_speed), 0.5):
            return max(int(vehicle.get_control().gear), 1)
    return max(int(vehicle.get_control().gear), 1)


def _reset_vehicle(
    world: carla.World,
    vehicle: carla.Vehicle,
    transform: carla.Transform,
    speed: float,
    settle: int,
    gear: int | None,
) -> None:
    vehicle.set_simulate_physics(False)
    vehicle.set_transform(transform)
    vehicle.set_target_velocity(carla.Vector3D())
    vehicle.set_target_angular_velocity(carla.Vector3D())
    world.tick()
    vehicle.set_simulate_physics(True)
    vehicle.apply_control(_manual_control(gear=gear))
    for _ in range(max(settle, 1)):
        current = vehicle.get_transform()
        vehicle.set_target_velocity(_forward_velocity(current, speed))
        vehicle.set_target_angular_velocity(carla.Vector3D())
        vehicle.apply_control(_manual_control(gear=gear))
        world.tick()


def _reset_vehicle_natural_automatic(
    world: carla.World,
    vehicle: carla.Vehicle,
    transform: carla.Transform,
    speed: float,
    max_ticks: int,
) -> None:
    """Reach the initial speed through the real automatic drivetrain state."""
    vehicle.set_simulate_physics(False)
    vehicle.set_transform(transform)
    vehicle.set_target_velocity(carla.Vector3D())
    vehicle.set_target_angular_velocity(carla.Vector3D())
    world.tick()
    vehicle.set_simulate_physics(True)
    if float(speed) <= 1e-6:
        vehicle.apply_control(carla.VehicleControl(manual_gear_shift=False))
        world.tick()
        return
    for _ in range(int(max_ticks)):
        vehicle.apply_control(carla.VehicleControl(throttle=1.0, manual_gear_shift=False))
        world.tick()
        if _speed(vehicle) >= float(speed):
            return
    raise RuntimeError(f"Vehicle did not naturally reach {speed:.2f} m/s")


def _run_trial(
    world: carla.World,
    vehicle: carla.Vehicle,
    transform: carla.Transform,
    mode: str,
    initial_speed: float,
    action: float,
    settle_ticks: int,
    response_ticks: int,
    fixed_delta: float,
    gear: int | None,
    joint_steer: float | None = None,
    natural_automatic_warmup: bool = False,
    warmup_max_ticks: int = 800,
    precondition_brake_ticks: int = 0,
) -> dict:
    if natural_automatic_warmup:
        _reset_vehicle_natural_automatic(
            world, vehicle, transform, initial_speed, warmup_max_ticks,
        )
    else:
        _reset_vehicle(world, vehicle, transform, initial_speed, settle_ticks, gear)
    for _ in range(max(int(precondition_brake_ticks), 0)):
        vehicle.apply_control(carla.VehicleControl(brake=1.0, manual_gear_shift=False))
        world.tick()
    initial = vehicle.get_transform()
    initial_yaw = math.radians(float(initial.rotation.yaw))
    samples: list[dict[str, float]] = []
    for step in range(response_ticks):
        if mode == "lateral":
            control = _manual_control(steer=action, gear=gear)
        elif mode == "joint":
            if action >= 0.0:
                control = _manual_control(steer=float(joint_steer or 0.0), throttle=action, gear=gear)
            else:
                control = _manual_control(steer=float(joint_steer or 0.0), brake=-action, gear=gear)
        elif action >= 0.0:
            control = _manual_control(throttle=action, gear=gear)
        else:
            control = _manual_control(brake=-action, gear=gear)
        vehicle.apply_control(control)
        world.tick()
        transform_now = vehicle.get_transform()
        velocity = vehicle.get_velocity()
        angular = vehicle.get_angular_velocity()
        forward = transform_now.get_forward_vector()
        forward_speed = velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z
        samples.append(
            {
                "step": step + 1,
                "time": (step + 1) * fixed_delta,
                "speed": _speed(vehicle),
                "forward_speed": float(forward_speed),
                "yaw": math.radians(float(transform_now.rotation.yaw)),
                "yaw_rate": math.radians(float(angular.z)),
                "gear": int(vehicle.get_control().gear),
            }
        )
    speeds = np.asarray([row["forward_speed"] for row in samples], dtype=np.float64)
    yaw_rates = np.asarray([row["yaw_rate"] for row in samples], dtype=np.float64)
    tail = slice(max(0, len(samples) // 2), len(samples))
    final_yaw = float(samples[-1]["yaw"])
    delta_yaw = math.atan2(math.sin(final_yaw - initial_yaw), math.cos(final_yaw - initial_yaw))
    return {
        "mode": mode,
        "initial_speed": float(initial_speed),
        "action": float(action),
        "steer_action": float(joint_steer) if joint_steer is not None else None,
        "gear": int(gear) if gear is not None else None,
        "precondition_brake_ticks": int(precondition_brake_ticks),
        "duration": response_ticks * fixed_delta,
        "delta_yaw": float(delta_yaw),
        "mean_yaw_rate": float(yaw_rates.mean()),
        "tail_yaw_rate": float(yaw_rates[tail].mean()),
        "mean_acceleration": float((speeds[-1] - speeds[0]) / max((response_ticks - 1) * fixed_delta, fixed_delta)),
        "final_speed": float(speeds[-1]),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vehicle", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2080)
    parser.add_argument("--town", default="Town10HD_Opt")
    parser.add_argument("--fixed-delta", type=float, default=0.05)
    parser.add_argument("--settle-ticks", type=int, default=8)
    parser.add_argument("--response-ticks", type=int, default=16)
    parser.add_argument("--speeds", default="2,5,8,12,16")
    parser.add_argument("--steers", default="-1,-0.8,-0.6,-0.4,-0.25,-0.1,0,0.1,0.25,0.4,0.6,0.8,1")
    parser.add_argument("--longitudinal-actions", default="-1,-0.6,-0.3,0,0.15,0.3,0.5,0.7,1")
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument("--warm-automatic-gears", action="store_true")
    parser.add_argument(
        "--automatic-gearbox", action=argparse.BooleanOptionalAction, default=False,
        help="Leave the gearbox automatic during each response trial.",
    )
    parser.add_argument("--gear-warmup-max-ticks", type=int, default=800)
    parser.add_argument("--joint-launch", action="store_true")
    parser.add_argument("--joint-only", action="store_true")
    parser.add_argument("--joint-steers", default="-0.8,-0.6,-0.4,-0.25,-0.1,0,0.1,0.25,0.4,0.6,0.8")
    parser.add_argument("--joint-longitudinal-actions", default="0.4,0.5,0.6,0.7,0.8,0.9,1")
    parser.add_argument("--natural-automatic-warmup", action="store_true")
    parser.add_argument("--precondition-brake-ticks", type=int, default=0)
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
        transform = spawns[int(args.spawn_index) % len(spawns)]
        vehicle = world.try_spawn_actor(blueprint, transform)
        if vehicle is None:
            raise RuntimeError(f"Could not spawn {args.vehicle} at index {args.spawn_index}")
        physics = vehicle.get_physics_control()
        speeds = _csv_floats(args.speeds)
        gear_by_speed = {}
        if args.warm_automatic_gears and not args.automatic_gearbox:
            for speed in speeds:
                gear_by_speed[str(float(speed))] = _learn_forward_gear(
                    world, vehicle, transform, speed, args.gear_warmup_max_ticks,
                )
        metadata = {
            "vehicle": args.vehicle,
            "town": args.town,
            "fixed_delta": float(args.fixed_delta),
            "settle_ticks": int(args.settle_ticks),
            "response_ticks": int(args.response_ticks),
            "mass": float(physics.mass),
            "drag_coefficient": float(physics.drag_coefficient),
            "wheel_count": len(physics.wheels),
            "wheel_max_steer_angles": [float(wheel.max_steer_angle) for wheel in physics.wheels],
            "warm_automatic_gears": bool(args.warm_automatic_gears),
            "automatic_gearbox": bool(args.automatic_gearbox),
            "natural_automatic_warmup": bool(args.natural_automatic_warmup),
            "precondition_brake_ticks": int(args.precondition_brake_ticks),
            "gear_by_speed": gear_by_speed,
            "physics": _physics_metadata(vehicle, physics),
        }
        trials = []
        for speed in speeds:
            gear = None if args.automatic_gearbox else gear_by_speed.get(str(float(speed)))
            if not args.joint_only:
                for steer in _csv_floats(args.steers):
                    trials.append(
                        _run_trial(
                            world, vehicle, transform, "lateral", speed, steer,
                            args.settle_ticks, args.response_ticks, args.fixed_delta, gear,
                        )
                    )
                for action in _csv_floats(args.longitudinal_actions):
                    trials.append(
                        _run_trial(
                            world, vehicle, transform, "longitudinal", speed, action,
                            args.settle_ticks, args.response_ticks, args.fixed_delta, gear,
                        )
                    )
            if args.joint_launch:
                for steer in _csv_floats(args.joint_steers):
                    for action in _csv_floats(args.joint_longitudinal_actions):
                        trials.append(
                            _run_trial(
                                world, vehicle, transform, "joint", speed, action,
                                args.settle_ticks, args.response_ticks, args.fixed_delta,
                                gear, joint_steer=steer,
                                natural_automatic_warmup=args.natural_automatic_warmup,
                                warmup_max_ticks=args.gear_warmup_max_ticks,
                                precondition_brake_ticks=args.precondition_brake_ticks,
                            )
                        )
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"metadata": metadata, "trials": trials}, indent=2), encoding="utf-8")
        print(json.dumps({"output": str(output), "metadata": metadata, "trial_count": len(trials)}, indent=2), flush=True)
    finally:
        if vehicle is not None:
            vehicle.destroy()
        world.apply_settings(original_settings)


if __name__ == "__main__":
    main()
