#!/usr/bin/env python3
"""Collect matched-state longitudinal response curves for vehicle adaptation.

The original real-compatible collector replays a control history and then
compares source and target responses. Different vehicle plants have already
diverged by that point. This collector preserves the deployable control history
but re-aligns pose, speed, and yaw rate immediately before the measured
response. Each non-braking anchor is measured at the native TF++ action and at
a fixed throttle grid.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import carla
import numpy as np


@dataclass(frozen=True)
class Schedule:
    initial_speed: float
    initial_yaw_rate: float
    measurement_speed: float
    measurement_yaw_rate: float
    history_control: np.ndarray
    base_control: np.ndarray
    applied_control: np.ndarray
    variant: str
    trace_id: int
    anchor_step: int
    anchor_id: int


def _read_trajectories(paths: list[str]) -> list[list[dict]]:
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
    return trajectories


def _control(row: dict) -> np.ndarray:
    return np.asarray(
        [float(row["base_steer"]), float(row["base_throttle"]), float(row["base_brake"])],
        dtype=np.float32,
    )


def _valid_control(values: np.ndarray) -> bool:
    return bool(
        values.shape[-1] == 3
        and np.isfinite(values).all()
        and np.max(np.abs(values[..., 0])) <= 1.001
        and np.min(values[..., 1:]) >= -0.001
        and np.max(values[..., 1:]) <= 1.001
    )


def build_schedules(
    paths: list[str],
    *,
    history_ticks: int,
    horizon_ticks: int,
    stride: int,
    anchor_limit: int,
    anchor_offset: int,
    anchor_count: int,
    throttle_grid: tuple[float, ...],
    brake_grid: tuple[float, ...],
    include_base: bool,
) -> list[Schedule]:
    trajectories = _read_trajectories(paths)
    anchors: list[tuple[int, int, list[dict]]] = []
    for trace_id, trajectory in enumerate(trajectories):
        for anchor in range(history_ticks, len(trajectory), stride):
            rows = trajectory[anchor - history_ticks : anchor + 1]
            try:
                controls = np.stack([_control(row) for row in rows])
                initial_speed = float(rows[0]["speed"])
                initial_yaw_rate = float(rows[0].get("yaw_rate", 0.0))
                measurement_speed = float(rows[-1]["speed"])
                measurement_yaw_rate = float(rows[-1].get("yaw_rate", 0.0))
            except (KeyError, TypeError, ValueError):
                continue
            if controls[-1, 2] >= 0.5:
                continue
            if not (
                np.isfinite(
                    [initial_speed, initial_yaw_rate, measurement_speed, measurement_yaw_rate]
                ).all()
                and -0.25 <= initial_speed <= 25.0
                and -0.25 <= measurement_speed <= 25.0
                and abs(initial_yaw_rate) <= 3.0
                and abs(measurement_yaw_rate) <= 3.0
                and _valid_control(controls)
            ):
                continue
            anchors.append((trace_id, anchor, rows))
    if not anchors:
        raise ValueError("no valid non-braking TF++ anchors found")
    if len(anchors) > anchor_limit:
        selected = np.linspace(0, len(anchors) - 1, anchor_limit, dtype=np.int64)
        anchors = [anchors[int(index)] for index in selected]
    indexed_anchors = list(enumerate(anchors))
    if anchor_offset < 0 or anchor_offset >= len(indexed_anchors):
        raise ValueError(
            f"anchor_offset={anchor_offset} is outside 0..{len(indexed_anchors) - 1}"
        )
    if anchor_count > 0:
        indexed_anchors = indexed_anchors[anchor_offset : anchor_offset + anchor_count]
    else:
        indexed_anchors = indexed_anchors[anchor_offset:]
    if not indexed_anchors:
        raise ValueError("anchor selection is empty")

    schedules: list[Schedule] = []
    for anchor_id, (trace_id, anchor, rows) in indexed_anchors:
        history = np.stack([_control(row) for row in rows[:-1]])
        anchor_control = _control(rows[-1])
        base = np.repeat(anchor_control[None], horizon_ticks, axis=0)
        variants: list[tuple[str, np.ndarray]] = []
        if include_base:
            variants.append(("base", base.copy()))
        for throttle in throttle_grid:
            applied = base.copy()
            applied[:, 1] = float(throttle)
            applied[:, 2] = 0.0
            variants.append((f"throttle_{throttle:.2f}", applied))
        for brake in brake_grid:
            applied = base.copy()
            applied[:, 1] = 0.0
            applied[:, 2] = float(brake)
            variants.append((f"brake_{brake:.2f}", applied))
        if not variants:
            raise ValueError("at least one base, throttle, or brake variant is required")
        for variant, applied in variants:
            schedules.append(
                Schedule(
                    initial_speed=float(rows[0]["speed"]),
                    initial_yaw_rate=float(rows[0].get("yaw_rate", 0.0)),
                    measurement_speed=float(rows[-1]["speed"]),
                    measurement_yaw_rate=float(rows[-1].get("yaw_rate", 0.0)),
                    history_control=history,
                    base_control=base,
                    applied_control=applied,
                    variant=variant,
                    trace_id=trace_id,
                    anchor_step=int(rows[-1].get("step", anchor)),
                    anchor_id=anchor_id,
                )
            )
    return schedules


def _state(vehicle: carla.Vehicle) -> np.ndarray:
    velocity = vehicle.get_velocity()
    acceleration = vehicle.get_acceleration()
    transform = vehicle.get_transform()
    forward = transform.get_forward_vector()
    right = transform.get_right_vector()
    return np.asarray(
        [
            velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z,
            math.radians(float(vehicle.get_angular_velocity().z)),
            acceleration.x * forward.x
            + acceleration.y * forward.y
            + acceleration.z * forward.z,
            acceleration.x * right.x
            + acceleration.y * right.y
            + acceleration.z * right.z,
        ],
        dtype=np.float32,
    )


def _pose(vehicle: carla.Vehicle) -> np.ndarray:
    transform = vehicle.get_transform()
    return np.asarray(
        [
            transform.location.x,
            transform.location.y,
            math.radians(float(transform.rotation.yaw)),
        ],
        dtype=np.float32,
    )


def _apply(vehicle: carla.Vehicle, values: np.ndarray) -> None:
    steer, throttle, brake = (float(value) for value in values)
    vehicle.apply_control(
        carla.VehicleControl(
            steer=steer,
            throttle=0.0 if brake >= 0.5 else throttle,
            brake=brake,
            manual_gear_shift=False,
        )
    )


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
    vehicle.set_target_velocity(
        carla.Vector3D(x=forward.x * speed, y=forward.y * speed, z=forward.z * speed)
    )
    vehicle.set_target_angular_velocity(carla.Vector3D(z=math.degrees(yaw_rate)))
    _apply(vehicle, np.zeros(3, dtype=np.float32))
    world.tick()


def _align_measurement_state(
    world: carla.World,
    vehicle: carla.Vehicle,
    transform: carla.Transform,
    speed: float,
    yaw_rate: float,
    last_history_control: np.ndarray,
) -> None:
    """Align deployable motion state before the measured response."""
    vehicle.set_simulate_physics(False)
    vehicle.set_transform(transform)
    vehicle.set_target_velocity(carla.Vector3D())
    vehicle.set_target_angular_velocity(carla.Vector3D())
    world.tick()
    vehicle.set_simulate_physics(True)
    forward = transform.get_forward_vector()
    vehicle.set_target_velocity(
        carla.Vector3D(x=forward.x * speed, y=forward.y * speed, z=forward.z * speed)
    )
    vehicle.set_target_angular_velocity(carla.Vector3D(z=math.degrees(yaw_rate)))
    _apply(vehicle, last_history_control)
    # CARLA applies target velocity on the next synchronous tick.  Advancing
    # here makes the state recorded at measurement step zero genuinely matched
    # instead of retaining the vehicle-specific warm-up velocity.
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
    parser.add_argument("--trace-stride", type=int, default=10)
    parser.add_argument("--anchor-limit", type=int, default=1024)
    parser.add_argument("--anchor-offset", type=int, default=0)
    parser.add_argument("--anchor-count", type=int, default=0)
    parser.add_argument("--throttle-grid", default="0,0.25,0.5,0.75,1")
    parser.add_argument("--brake-grid", default="")
    parser.add_argument("--skip-base", action="store_true")
    args = parser.parse_args()
    throttle_grid = tuple(
        float(value) for value in args.throttle_grid.split(",") if value.strip()
    )
    brake_grid = tuple(
        float(value) for value in args.brake_grid.split(",") if value.strip()
    )
    schedules = build_schedules(
        args.control_trace,
        history_ticks=args.history_ticks,
        horizon_ticks=args.horizon_ticks,
        stride=args.trace_stride,
        anchor_limit=args.anchor_limit,
        anchor_offset=args.anchor_offset,
        anchor_count=args.anchor_count,
        throttle_grid=throttle_grid,
        brake_grid=brake_grid,
        include_base=not args.skip_base,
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

        fields: dict[str, list] = {
            name: []
            for name in (
                "state",
                "pose",
                "control",
                "base_control",
                "next_state",
                "next_pose",
                "episode",
                "step",
                "variant",
                "trace_id",
                "anchor_step",
                "anchor_id",
                "gear",
                "measurement",
            )
        }
        history_ticks = int(args.history_ticks)
        for episode, schedule in enumerate(schedules):
            transform = spawns[episode % len(spawns)]
            _reset(
                world,
                vehicle,
                transform,
                schedule.initial_speed,
                schedule.initial_yaw_rate,
            )
            trial_controls = np.concatenate(
                (schedule.history_control, schedule.applied_control), axis=0
            )
            trial_base = np.concatenate(
                (schedule.history_control, schedule.base_control), axis=0
            )
            for step, (control, base_control) in enumerate(zip(trial_controls, trial_base)):
                if step == history_ticks:
                    _align_measurement_state(
                        world,
                        vehicle,
                        transform,
                        schedule.measurement_speed,
                        schedule.measurement_yaw_rate,
                        schedule.history_control[-1],
                    )
                before = _state(vehicle)
                before_pose = _pose(vehicle)
                _apply(vehicle, control)
                world.tick()
                fields["state"].append(before)
                fields["pose"].append(before_pose)
                fields["control"].append(control)
                fields["base_control"].append(base_control)
                fields["next_state"].append(_state(vehicle))
                fields["next_pose"].append(_pose(vehicle))
                fields["episode"].append(episode)
                fields["step"].append(step)
                fields["variant"].append(schedule.variant)
                fields["trace_id"].append(schedule.trace_id)
                fields["anchor_step"].append(schedule.anchor_step)
                fields["anchor_id"].append(schedule.anchor_id)
                fields["gear"].append(int(vehicle.get_control().gear))
                fields["measurement"].append(step >= history_ticks)

        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema": "matched_vehicle_longitudinal_v117",
            "vehicle": args.vehicle,
            "town": args.town,
            "fixed_delta": float(args.fixed_delta),
            "episodes": len(schedules),
            "anchors": len({schedule.anchor_id for schedule in schedules}),
            "history_ticks": history_ticks,
            "horizon_ticks": int(args.horizon_ticks),
            "trace_stride": int(args.trace_stride),
            "anchor_limit": int(args.anchor_limit),
            "anchor_offset": int(args.anchor_offset),
            "anchor_count": int(args.anchor_count),
            "throttle_grid": list(throttle_grid),
            "brake_grid": list(brake_grid),
            "include_base": not args.skip_base,
            "control_traces": list(args.control_trace),
            "measurement_state_reanchored": True,
            "model_inputs": ["speed", "yaw_rate", "control_history"],
            "simulator_only_model_inputs": [],
            "expert_labels_used": False,
        }
        np.savez_compressed(
            output,
            state=np.asarray(fields["state"], dtype=np.float32),
            pose=np.asarray(fields["pose"], dtype=np.float32),
            control=np.asarray(fields["control"], dtype=np.float32),
            base_control=np.asarray(fields["base_control"], dtype=np.float32),
            next_state=np.asarray(fields["next_state"], dtype=np.float32),
            next_pose=np.asarray(fields["next_pose"], dtype=np.float32),
            episode=np.asarray(fields["episode"], dtype=np.int32),
            step=np.asarray(fields["step"], dtype=np.int16),
            variant=np.asarray(fields["variant"], dtype="U24"),
            trace_id=np.asarray(fields["trace_id"], dtype=np.int16),
            anchor_step=np.asarray(fields["anchor_step"], dtype=np.int32),
            anchor_id=np.asarray(fields["anchor_id"], dtype=np.int32),
            gear=np.asarray(fields["gear"], dtype=np.int8),
            measurement=np.asarray(fields["measurement"], dtype=bool),
            metadata=np.asarray(json.dumps(metadata)),
        )
        print(
            json.dumps(
                {"output": str(output), "samples": len(fields["state"]), "metadata": metadata},
                indent=2,
            ),
            flush=True,
        )
    finally:
        if vehicle is not None:
            vehicle.destroy()
        world.apply_settings(original_settings)


if __name__ == "__main__":
    main()
