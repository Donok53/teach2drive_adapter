"""Collect CARLA data with TransFuser++-style sensors.

This collector is intentionally independent from the CARLA leaderboard runner.
It creates Teach2Drive-friendly episode folders while also writing the main
TransFuser++ inference inputs: RGB, raw ego-frame LiDAR, LiDAR BEV, speed,
target point, route, command, controls, IMU, and sensor-layout metadata.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import queue
import random
import shutil
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - keeps --help usable before deps are installed.
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:  # pragma: no cover - keeps --help usable before deps are installed.
    cv2 = None  # type: ignore[assignment]


LANE_FOLLOW_COMMAND = 4


@dataclass(frozen=True)
class Pose6D:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


@dataclass(frozen=True)
class CameraRigSpec:
    pose: Pose6D
    width: int = 1024
    height: int = 512
    fov: float = 110.0


@dataclass(frozen=True)
class LidarRigSpec:
    pose: Pose6D
    channels: int = 64
    range: float = 85.0
    points_per_second: int = 600000
    rotation_frequency: float = 10.0
    upper_fov: float = 10.0
    lower_fov: float = -30.0


@dataclass(frozen=True)
class SensorProfile:
    name: str
    description: str
    cameras: Mapping[str, CameraRigSpec]
    lidar: LidarRigSpec


def _profile_tfpp_ego() -> SensorProfile:
    return SensorProfile(
        name="tfpp_ego",
        description="Official CARLA Garage TransFuser++ front RGB + roof LiDAR rig.",
        cameras={
            "front": CameraRigSpec(
                pose=Pose6D(x=-1.5, y=0.0, z=2.0, roll=0.0, pitch=0.0, yaw=0.0),
            ),
        },
        lidar=LidarRigSpec(
            pose=Pose6D(x=0.0, y=0.0, z=2.5, roll=0.0, pitch=0.0, yaw=-90.0),
        ),
    )


def _profile_front_triplet_shifted() -> SensorProfile:
    return SensorProfile(
        name="front_triplet_shifted",
        description=(
            "Plausible alternate-ego front rig: three windshield/roofline RGB cameras "
            "named left/front/right plus a centered roof LiDAR. The camera names stay "
            "left/front/right for adapter compatibility."
        ),
        cameras={
            "left": CameraRigSpec(
                pose=Pose6D(x=1.20, y=-0.38, z=1.95, roll=0.0, pitch=0.0, yaw=-12.0),
            ),
            "front": CameraRigSpec(
                pose=Pose6D(x=1.25, y=0.0, z=1.95, roll=0.0, pitch=0.0, yaw=0.0),
            ),
            "right": CameraRigSpec(
                pose=Pose6D(x=1.20, y=0.38, z=1.95, roll=0.0, pitch=0.0, yaw=12.0),
            ),
        },
        lidar=LidarRigSpec(
            pose=Pose6D(x=0.20, y=0.0, z=2.35, roll=0.0, pitch=0.0, yaw=-90.0),
        ),
    )


def _profile_front_camera_shifted() -> SensorProfile:
    """Camera-B pose with the canonical TF++ LiDAR kept unchanged.

    This profile isolates camera calibration from LiDAR and vehicle changes.
    """
    return SensorProfile(
        name="front_camera_shifted",
        description="Single Camera-B view paired with the canonical TF++ roof LiDAR.",
        cameras={
            "front": CameraRigSpec(
                pose=Pose6D(x=1.25, y=0.0, z=1.95, roll=0.0, pitch=0.0, yaw=0.0),
            ),
        },
        lidar=LidarRigSpec(
            pose=Pose6D(x=0.0, y=0.0, z=2.5, roll=0.0, pitch=0.0, yaw=-90.0),
        ),
    )


def _profile_tfpp_calibration_multiview_v1() -> SensorProfile:
    """Canonical TF++ LiDAR with simultaneous cameras spanning useful SE(3) offsets.

    ``front`` is the released TF++ camera and is the canonical teacher view.  All
    other cameras observe the exact same CARLA tick and ego motion, so they can
    be trained against ``front`` without vehicle, route, or timing confounds.
    """
    return SensorProfile(
        name="tfpp_calibration_multiview_v1",
        description=(
            "Canonical TF++ front camera plus seven synchronized translated/rotated "
            "front views, all sharing the canonical TF++ roof LiDAR."
        ),
        cameras={
            "front": CameraRigSpec(
                pose=Pose6D(x=-1.5, y=0.0, z=2.0, roll=0.0, pitch=0.0, yaw=0.0),
            ),
            "shift_mid": CameraRigSpec(
                pose=Pose6D(x=0.0, y=0.0, z=1.95, roll=0.0, pitch=0.0, yaw=0.0),
            ),
            "shift_target": CameraRigSpec(
                pose=Pose6D(x=1.25, y=0.0, z=1.95, roll=0.0, pitch=0.0, yaw=0.0),
            ),
            "shift_low": CameraRigSpec(
                pose=Pose6D(x=0.0, y=0.0, z=1.55, roll=0.0, pitch=0.0, yaw=0.0),
            ),
            "shift_high": CameraRigSpec(
                pose=Pose6D(x=0.0, y=0.0, z=2.35, roll=0.0, pitch=0.0, yaw=0.0),
            ),
            "shift_pitch_down": CameraRigSpec(
                pose=Pose6D(x=0.0, y=0.0, z=1.95, roll=0.0, pitch=-8.0, yaw=0.0),
            ),
            "shift_yaw_left": CameraRigSpec(
                pose=Pose6D(x=0.0, y=0.0, z=1.95, roll=0.0, pitch=0.0, yaw=-10.0),
            ),
            "shift_yaw_right": CameraRigSpec(
                pose=Pose6D(x=0.0, y=0.0, z=1.95, roll=0.0, pitch=0.0, yaw=10.0),
            ),
        },
        lidar=LidarRigSpec(
            pose=Pose6D(x=0.0, y=0.0, z=2.5, roll=0.0, pitch=0.0, yaw=-90.0),
        ),
    )


def _profile_tfpp_calibration_pair(name: str, shifted_pose: Pose6D) -> SensorProfile:
    """One canonical/shifted camera pair sharing a single canonical LiDAR."""
    return SensorProfile(
        name=name,
        description=(
            "Synchronized canonical TF++ front camera and one held-out SE(3) view, "
            "sharing the canonical TF++ roof LiDAR."
        ),
        cameras={
            "front": CameraRigSpec(
                pose=Pose6D(x=-1.5, y=0.0, z=2.0, roll=0.0, pitch=0.0, yaw=0.0),
            ),
            "shifted": CameraRigSpec(pose=shifted_pose),
        },
        lidar=LidarRigSpec(
            pose=Pose6D(x=0.0, y=0.0, z=2.5, roll=0.0, pitch=0.0, yaw=-90.0),
        ),
    )


SENSOR_PROFILES = {
    "tfpp_ego": _profile_tfpp_ego,
    "front_triplet_shifted": _profile_front_triplet_shifted,
    "front_camera_shifted": _profile_front_camera_shifted,
    "tfpp_calibration_multiview_v1": _profile_tfpp_calibration_multiview_v1,
    "tfpp_calib_pair_mid": lambda: _profile_tfpp_calibration_pair(
        "tfpp_calib_pair_mid", Pose6D(x=0.0, y=0.0, z=1.95)
    ),
    "tfpp_calib_pair_target": lambda: _profile_tfpp_calibration_pair(
        "tfpp_calib_pair_target", Pose6D(x=1.25, y=0.0, z=1.95)
    ),
    "tfpp_calib_pair_low": lambda: _profile_tfpp_calibration_pair(
        "tfpp_calib_pair_low", Pose6D(x=0.0, y=0.0, z=1.55)
    ),
    "tfpp_calib_pair_high": lambda: _profile_tfpp_calibration_pair(
        "tfpp_calib_pair_high", Pose6D(x=0.0, y=0.0, z=2.35)
    ),
    "tfpp_calib_pair_pitch_down": lambda: _profile_tfpp_calibration_pair(
        "tfpp_calib_pair_pitch_down", Pose6D(x=0.0, y=0.0, z=1.95, pitch=-8.0)
    ),
    "tfpp_calib_pair_yaw_left": lambda: _profile_tfpp_calibration_pair(
        "tfpp_calib_pair_yaw_left", Pose6D(x=0.0, y=0.0, z=1.95, yaw=-10.0)
    ),
    "tfpp_calib_pair_yaw_right": lambda: _profile_tfpp_calibration_pair(
        "tfpp_calib_pair_yaw_right", Pose6D(x=0.0, y=0.0, z=1.95, yaw=10.0)
    ),
}


def _install_carla_python_path(carla_root: str) -> None:
    try:
        import carla  # noqa: F401

        return
    except Exception:
        pass

    root = Path(carla_root).expanduser()
    dist = root / "PythonAPI" / "carla" / "dist"
    py_major = sys.version_info.major
    py_minor = sys.version_info.minor
    wheels = [
        path
        for path in sorted(dist.glob("carla-*.whl"))
        if f"cp{py_major}{py_minor}" in path.name or "py3" in path.name
    ]
    eggs = [
        path
        for path in sorted(dist.glob("carla-*.egg"))
        if f"py{py_major}.{py_minor}" in path.name or f"py{py_major}" in path.name
    ]
    candidates = [
        root / "PythonAPI" / "carla",
        *wheels,
        *eggs,
    ]
    seen = set()
    for path in reversed(candidates):
        if path in seen:
            continue
        seen.add(path)
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _write_json(path: Path, value: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_json_gz(path: Path, value: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def _require_runtime_deps() -> None:
    if np is None:
        raise ModuleNotFoundError(
            "numpy is required for TransFuser++ data collection. "
            "Install this package or install teach2drive_adapter with its project dependencies."
        )
    if cv2 is None:
        raise ModuleNotFoundError(
            "opencv-python-headless is required for image writing. "
            "Install this package or install teach2drive_adapter with its project dependencies."
        )


def _camera_bgr(image) -> np.ndarray:
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))
    return array[:, :, :3].copy()


def _lidar_points(lidar) -> np.ndarray:
    points = np.frombuffer(lidar.raw_data, dtype=np.float32).reshape((-1, 4))
    return points.copy()


def _projected_speed(vehicle) -> float:
    transform = vehicle.get_transform()
    velocity = vehicle.get_velocity()
    yaw = math.radians(float(transform.rotation.yaw))
    return float(velocity.x * math.cos(yaw) + velocity.y * math.sin(yaw))


def _get_matching(sensor_queue: queue.Queue, frame: int, timeout: float):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            item = sensor_queue.get(timeout=max(0.01, deadline - time.monotonic()))
        except queue.Empty:
            break
        last = item
        if getattr(item, "frame", None) == frame:
            return item
    if last is not None:
        return last
    raise TimeoutError(f"Timed out waiting for sensor frame {frame}")


def _pose_to_transform(carla, pose: Pose6D):
    return carla.Transform(
        carla.Location(x=float(pose.x), y=float(pose.y), z=float(pose.z)),
        carla.Rotation(pitch=float(pose.pitch), yaw=float(pose.yaw), roll=float(pose.roll)),
    )


def _make_camera_bp(blueprints, name: str, spec: CameraRigSpec, hz: int, role_prefix: str = "tfpp"):
    bp = blueprints.find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(spec.width))
    bp.set_attribute("image_size_y", str(spec.height))
    bp.set_attribute("fov", str(spec.fov))
    bp.set_attribute("sensor_tick", str(1.0 / float(hz)))
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", f"{role_prefix}_{name}")
    return bp


def _make_lidar_bp(blueprints, spec: LidarRigSpec, hz: int):
    bp = blueprints.find("sensor.lidar.ray_cast")
    bp.set_attribute("channels", str(spec.channels))
    bp.set_attribute("range", str(spec.range))
    bp.set_attribute("points_per_second", str(spec.points_per_second))
    bp.set_attribute("rotation_frequency", str(spec.rotation_frequency))
    bp.set_attribute("upper_fov", str(spec.upper_fov))
    bp.set_attribute("lower_fov", str(spec.lower_fov))
    bp.set_attribute("sensor_tick", str(1.0 / float(hz)))
    return bp


def _spawn_sensors(carla, world, vehicle, profile: SensorProfile, args, actors: List):
    blueprints = world.get_blueprint_library()
    camera_queues = {}
    for name, spec in profile.cameras.items():
        camera = world.spawn_actor(_make_camera_bp(blueprints, name, spec, args.hz, profile.name), _pose_to_transform(carla, spec.pose), attach_to=vehicle)
        actors.append(camera)
        sensor_queue = queue.Queue()
        camera.listen(sensor_queue.put)
        camera_queues[name] = sensor_queue

    lidar = world.spawn_actor(_make_lidar_bp(blueprints, profile.lidar, args.hz), _pose_to_transform(carla, profile.lidar.pose), attach_to=vehicle)
    actors.append(lidar)
    lidar_q = queue.Queue()
    lidar.listen(lidar_q.put)

    imu_bp = blueprints.find("sensor.other.imu")
    imu_bp.set_attribute("sensor_tick", str(1.0 / float(args.hz)))
    imu = world.spawn_actor(imu_bp, carla.Transform(), attach_to=vehicle)
    actors.append(imu)
    imu_q = queue.Queue()
    imu.listen(imu_q.put)

    return camera_queues, lidar_q, imu_q


def _spawn_shared_state_sensors(carla, world, vehicle, args, actors: List):
    blueprints = world.get_blueprint_library()
    imu_bp = blueprints.find("sensor.other.imu")
    imu_bp.set_attribute("sensor_tick", str(1.0 / float(args.hz)))
    imu = world.spawn_actor(imu_bp, carla.Transform(), attach_to=vehicle)
    actors.append(imu)
    imu_q = queue.Queue()
    imu.listen(imu_q.put)

    gnss_bp = blueprints.find("sensor.other.gnss")
    gnss_bp.set_attribute("sensor_tick", str(1.0 / float(args.hz)))
    gnss = world.spawn_actor(gnss_bp, carla.Transform(), attach_to=vehicle)
    actors.append(gnss)
    gnss_q = queue.Queue()
    gnss.listen(gnss_q.put)
    return imu_q, gnss_q


def _spawn_profile_sensors(carla, world, vehicle, profile: SensorProfile, args, actors: List):
    blueprints = world.get_blueprint_library()
    camera_queues = {}
    for camera_name, camera_spec in profile.cameras.items():
        camera = world.spawn_actor(
            _make_camera_bp(blueprints, camera_name, camera_spec, args.hz, profile.name),
            _pose_to_transform(carla, camera_spec.pose),
            attach_to=vehicle,
        )
        actors.append(camera)
        camera_q = queue.Queue()
        camera.listen(camera_q.put)
        camera_queues[camera_name] = camera_q

    lidar = world.spawn_actor(_make_lidar_bp(blueprints, profile.lidar, args.hz), _pose_to_transform(carla, profile.lidar.pose), attach_to=vehicle)
    actors.append(lidar)
    lidar_q = queue.Queue()
    lidar.listen(lidar_q.put)
    return {"cameras": camera_queues, "lidar": lidar_q}


def _sensor_layout_payload(profile: SensorProfile) -> Mapping:
    return {
        "estimated": False,
        "profile": profile.name,
        "cameras": {
            name: {
                **asdict(spec.pose),
                "fov": spec.fov,
                "width": spec.width,
                "height": spec.height,
                "present": True,
            }
            for name, spec in profile.cameras.items()
        },
        "lidars": {
            "top": {
                **asdict(profile.lidar.pose),
                "channels": profile.lidar.channels,
                "range": profile.lidar.range,
                "present": True,
            }
        },
    }


def _transform_lidar_to_ego(points: np.ndarray, lidar_spec: LidarRigSpec) -> np.ndarray:
    yaw = math.radians(float(lidar_spec.pose.yaw))
    rotation = np.asarray(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    translation = np.asarray([lidar_spec.pose.x, lidar_spec.pose.y, lidar_spec.pose.z], dtype=np.float32)
    xyz = points[:, :3]
    return (rotation @ xyz.T).T + translation


def _align_lidar_to_current(previous_lidar: np.ndarray, translation: np.ndarray, yaw: float) -> np.ndarray:
    rotation = np.asarray(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return (rotation.T @ (previous_lidar - translation).T).T


def _relative_motion_to_current(previous_transform, current_transform) -> Tuple[np.ndarray, float]:
    current_location = current_transform.location
    previous_location = previous_transform.location
    translation_world = np.asarray(
        [
            current_location.x - previous_location.x,
            current_location.y - previous_location.y,
            current_location.z - previous_location.z,
        ],
        dtype=np.float32,
    )
    current_yaw = math.radians(float(current_transform.rotation.yaw))
    rotation_world_to_current = np.asarray(
        [
            [math.cos(current_yaw), -math.sin(current_yaw), 0.0],
            [math.sin(current_yaw), math.cos(current_yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    translation_current = rotation_world_to_current.T @ translation_world
    yaw = math.radians(float(current_transform.rotation.yaw - previous_transform.rotation.yaw))
    return translation_current, yaw


def _lidar_bev(points: np.ndarray, args) -> np.ndarray:
    points = points[points[:, 2] < float(args.max_height_lidar)]
    points = points[points[:, 2] > float(args.min_height_lidar)]
    above = points[points[:, 2] > float(args.lidar_split_height)]
    xbins = np.linspace(args.min_x, args.max_x, int(round((args.max_x - args.min_x) * args.pixels_per_meter)) + 1)
    ybins = np.linspace(args.min_y, args.max_y, int(round((args.max_y - args.min_y) * args.pixels_per_meter)) + 1)
    hist = np.histogramdd(above[:, :2], bins=(xbins, ybins))[0] if len(above) else np.zeros((len(xbins) - 1, len(ybins) - 1))
    hist = np.minimum(hist, float(args.hist_max_per_pixel)) / float(args.hist_max_per_pixel)
    return hist.T[np.newaxis].astype(np.float32)


def _local_point(vehicle_transform, point_xy: Sequence[float]) -> List[float]:
    location = vehicle_transform.location
    yaw = math.radians(float(vehicle_transform.rotation.yaw))
    dx = float(point_xy[0]) - float(location.x)
    dy = float(point_xy[1]) - float(location.y)
    x = math.cos(yaw) * dx + math.sin(yaw) * dy
    y = -math.sin(yaw) * dx + math.cos(yaw) * dy
    return [float(x), float(y)]


def _route_points(carla_map, vehicle_transform, args) -> Tuple[List[List[float]], List[float], List[float]]:
    location = vehicle_transform.location
    waypoint = carla_map.get_waypoint(location, project_to_road=True)
    if waypoint is None:
        return [[float(args.target_point_distance_m), 0.0]], [float(args.target_point_distance_m), 0.0], [float(args.next_target_point_distance_m), 0.0]

    route = []
    current = waypoint
    travelled = 0.0
    target_world = None
    next_world = None
    step_m = max(float(args.route_step_m), 0.5)
    while len(route) < int(args.num_route_points):
        loc = current.transform.location
        local = _local_point(vehicle_transform, [loc.x, loc.y])
        route.append(local)
        if target_world is None and travelled >= float(args.target_point_distance_m):
            target_world = [loc.x, loc.y]
        if next_world is None and travelled >= float(args.next_target_point_distance_m):
            next_world = [loc.x, loc.y]
        next_points = current.next(step_m)
        if not next_points:
            break
        current = next_points[0]
        travelled += step_m

    if not route:
        route = [[float(args.target_point_distance_m), 0.0]]
    if target_world is None:
        target = route[min(len(route) - 1, 3)]
    else:
        target = _local_point(vehicle_transform, target_world)
    if next_world is None:
        target_next = route[-1]
    else:
        target_next = _local_point(vehicle_transform, next_world)
    return route, target, target_next


def _angle_from_target_point(target_point: Sequence[float]) -> float:
    return float(-math.degrees(math.atan2(-float(target_point[1]), max(float(target_point[0]), 1e-3))) / 90.0)


def _command_from_target_point(target_point: Sequence[float], threshold: float = 0.18) -> int:
    angle = _angle_from_target_point(target_point)
    if angle > threshold:
        return 2
    if angle < -threshold:
        return 1
    return LANE_FOLLOW_COMMAND


def _command_one_hot(command: int) -> List[float]:
    index = int(command) - 1
    if index not in range(6):
        index = LANE_FOLLOW_COMMAND - 1
    result = [0.0] * 6
    result[index] = 1.0
    return result


def _vehicle_light_state(vehicle) -> str:
    try:
        traffic_light = vehicle.get_traffic_light()
        if traffic_light is None:
            return "None"
        return str(vehicle.get_traffic_light_state()).rsplit(".", 1)[-1]
    except RuntimeError:
        return "Unknown"


def _nearby_stop_sign(carla_map, location, distance_m: float = 15.0) -> bool:
    try:
        waypoint = carla_map.get_waypoint(location, project_to_road=True)
        landmarks = waypoint.get_landmarks(float(distance_m), False)
    except (AttributeError, RuntimeError):
        return False
    for landmark in landmarks:
        landmark_type = str(getattr(landmark, "type", "")).lower()
        landmark_name = str(getattr(landmark, "name", "")).lower()
        if "stop" in landmark_type or "stop" in landmark_name or landmark_type == "206":
            return True
    return False


def _front_vehicle_context(world, carla_map, vehicle, vehicle_transform, max_distance_m: float = 28.0) -> Mapping:
    try:
        ego_location = vehicle_transform.location
        yaw = math.radians(float(vehicle_transform.rotation.yaw))
        forward = (math.cos(yaw), math.sin(yaw))
        right = (-math.sin(yaw), math.cos(yaw))
        ego_waypoint = carla_map.get_waypoint(ego_location, project_to_road=True) if carla_map is not None else None
        vehicles = world.get_actors().filter("vehicle.*")
    except (AttributeError, RuntimeError):
        return {"vehicle_hazard": False, "vehicle_close": False, "vehicle_affecting_id": None, "vehicle_distance": None}

    nearest = None
    nearest_id = None
    for other in vehicles:
        if int(other.id) == int(vehicle.id):
            continue
        try:
            other_location = other.get_location()
            dx = float(other_location.x - ego_location.x)
            dy = float(other_location.y - ego_location.y)
            longitudinal = dx * forward[0] + dy * forward[1]
            lateral = dx * right[0] + dy * right[1]
            if longitudinal <= 0.0 or longitudinal > float(max_distance_m):
                continue
            other_waypoint = carla_map.get_waypoint(other_location, project_to_road=True) if carla_map is not None else None
        except RuntimeError:
            continue

        same_lane = False
        if ego_waypoint is not None and other_waypoint is not None:
            same_lane = ego_waypoint.road_id == other_waypoint.road_id and ego_waypoint.lane_id == other_waypoint.lane_id
        if not same_lane and abs(lateral) > 2.8:
            continue
        if nearest is None or longitudinal < nearest:
            nearest = float(longitudinal)
            nearest_id = int(other.id)

    vehicle_close = nearest is not None
    return {
        "vehicle_hazard": bool(vehicle_close and nearest <= 18.0),
        "vehicle_close": bool(vehicle_close),
        "vehicle_affecting_id": nearest_id,
        "vehicle_distance": nearest,
    }


def _traffic_context(world, carla_map, vehicle, vehicle_transform) -> Mapping:
    light_state = _vehicle_light_state(vehicle)
    front_vehicle = _front_vehicle_context(world, carla_map, vehicle, vehicle_transform)
    try:
        waypoint = carla_map.get_waypoint(vehicle_transform.location, project_to_road=True)
        junction = bool(getattr(waypoint, "is_junction", False))
    except (AttributeError, RuntimeError):
        junction = False
    stop_sign_close = _nearby_stop_sign(carla_map, vehicle_transform.location)
    context = dict(front_vehicle)
    context.update(
        {
            "junction": junction,
            "traffic_light_state": light_state,
            "light_hazard": light_state in {"Red", "Yellow"},
            "stop_sign_hazard": bool(stop_sign_close),
            "stop_sign_close": bool(stop_sign_close),
        }
    )
    return context


def _hardlink_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if target.exists():
            target.unlink()
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _save_lidar_npz(path: Path, lidar_ego: np.ndarray, raw_points: np.ndarray, frame: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, points=lidar_ego.astype(np.float32), raw=raw_points.astype(np.float32), frame=np.asarray([frame], dtype=np.int64))


def _maybe_save_lidar_laz(path: Path, lidar_ego: np.ndarray) -> bool:
    try:
        import laspy
    except Exception:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    header = laspy.LasHeader(point_format=3)
    header.offsets = np.min(lidar_ego, axis=0) if len(lidar_ego) else np.zeros(3, dtype=np.float32)
    header.scales = np.asarray([0.01, 0.01, 0.01], dtype=np.float64)
    with laspy.open(path, mode="w", header=header) as writer:
        record = laspy.ScaleAwarePointRecord.zeros(lidar_ego.shape[0], header=header)
        record.x = lidar_ego[:, 0]
        record.y = lidar_ego[:, 1]
        record.z = lidar_ego[:, 2]
        writer.write_points(record)
    return True


def _destroy_actors(client, actors: Iterable) -> None:
    actors = [actor for actor in actors if actor is not None]
    if not actors:
        return
    actor_ids = []
    for actor in reversed(actors):
        try:
            actor_ids.append(int(actor.id))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            continue
    if not actor_ids:
        return
    try:
        import carla

        client.apply_batch([carla.command.DestroyActor(actor_id) for actor_id in actor_ids])
    except (AttributeError, RuntimeError):
        # A removed actor must not turn a successfully written episode into a failure.
        pass


def _spawn_background_traffic(carla, client, world, traffic_manager, count: int, seed: int) -> List:
    if count <= 0:
        return []
    rng = random.Random(seed)
    blueprints = [bp for bp in world.get_blueprint_library().filter("vehicle.*") if bp.has_attribute("number_of_wheels")]
    spawn_points = list(world.get_map().get_spawn_points())
    rng.shuffle(spawn_points)
    actors = []
    for spawn in spawn_points[:count]:
        bp = rng.choice(blueprints)
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "tfpp_background")
        if bp.has_attribute("color"):
            colors = bp.get_attribute("color").recommended_values
            if colors:
                bp.set_attribute("color", rng.choice(colors))
        vehicle = world.try_spawn_actor(bp, spawn)
        if vehicle is None:
            continue
        vehicle.set_autopilot(True, traffic_manager.get_port())
        actors.append(vehicle)
    return actors


def _fixed_traffic_profile(args) -> Dict:
    return {
        "name": "fixed",
        "traffic_vehicles": int(args.traffic_vehicles),
        "global_distance_to_leading_vehicle": float(args.global_distance_to_leading_vehicle),
        "global_speed_difference": float(args.global_speed_difference),
        "ignore_lights_percent": float(args.ignore_lights_percent),
        "weight": 1.0,
    }


def _builtin_vehicle_b_mixed_traffic_profiles(args) -> List[Dict]:
    normal_count = int(args.traffic_vehicles)
    if normal_count <= 0:
        normal_count = 60
    dense_count = max(normal_count + 20, int(round(normal_count * 1.6)))
    default_distance = float(args.global_distance_to_leading_vehicle)
    return [
        {
            "name": "free_drive",
            "traffic_vehicles": 0,
            "global_distance_to_leading_vehicle": default_distance,
            "global_speed_difference": float(args.global_speed_difference),
            "ignore_lights_percent": float(args.ignore_lights_percent),
            "weight": 0.35,
        },
        {
            "name": "normal_flow",
            "traffic_vehicles": normal_count,
            "global_distance_to_leading_vehicle": default_distance,
            "global_speed_difference": float(args.global_speed_difference),
            "ignore_lights_percent": float(args.ignore_lights_percent),
            "weight": 0.45,
        },
        {
            "name": "dense_interaction",
            "traffic_vehicles": dense_count,
            "global_distance_to_leading_vehicle": min(default_distance, 1.5),
            "global_speed_difference": float(args.global_speed_difference),
            "ignore_lights_percent": float(args.ignore_lights_percent),
            "weight": 0.20,
        },
    ]


def _parse_traffic_schedule_spec(spec: str) -> List[Dict]:
    """Parse name:vehicles:distance:speed_diff:ignore_lights:weight entries."""
    profiles = []
    for raw_entry in (part.strip() for part in spec.split(",")):
        if not raw_entry:
            continue
        fields = [field.strip() for field in raw_entry.split(":")]
        if len(fields) != 6:
            raise ValueError(
                "--traffic-schedule-spec entries must be "
                "name:vehicles:distance:speed_diff:ignore_lights:weight"
            )
        name, vehicles, distance, speed_diff, ignore_lights, weight = fields
        profiles.append(
            {
                "name": name,
                "traffic_vehicles": int(vehicles),
                "global_distance_to_leading_vehicle": float(distance),
                "global_speed_difference": float(speed_diff),
                "ignore_lights_percent": float(ignore_lights),
                "weight": float(weight),
            }
        )
    if not profiles:
        raise ValueError("--traffic-schedule-spec must contain at least one profile when --traffic-schedule=custom")
    return profiles


def _traffic_schedule_profiles(args) -> List[Dict]:
    if args.traffic_schedule == "fixed":
        return [_fixed_traffic_profile(args)]
    if args.traffic_schedule == "vehicle_b_mixed":
        return _builtin_vehicle_b_mixed_traffic_profiles(args)
    if args.traffic_schedule == "custom":
        return _parse_traffic_schedule_spec(args.traffic_schedule_spec)
    raise ValueError(f"Unknown --traffic-schedule: {args.traffic_schedule}")


def _traffic_schedule_cycle(args) -> List[Dict]:
    profiles = _traffic_schedule_profiles(args)
    slots = []
    for profile in profiles:
        weight = max(0.0, float(profile.get("weight", 0.0)))
        repeats = int(round(weight * 20.0))
        if weight > 0.0:
            repeats = max(1, repeats)
        slots.extend([profile] * repeats)
    if not slots:
        raise ValueError("Traffic schedule must have at least one positive-weight profile")
    rng = random.Random(int(args.seed) + int(args.traffic_schedule_seed))
    rng.shuffle(slots)
    return slots


def _traffic_profile_for_episode(schedule_cycle: Sequence[Mapping], episode_index: int) -> Dict:
    profile = dict(schedule_cycle[int(episode_index) % len(schedule_cycle)])
    profile["schedule_slot"] = int(episode_index) % len(schedule_cycle)
    return profile


def _apply_traffic_profile(traffic_manager, profile: Mapping) -> None:
    traffic_manager.set_global_distance_to_leading_vehicle(float(profile["global_distance_to_leading_vehicle"]))
    traffic_manager.global_percentage_speed_difference(float(profile["global_speed_difference"]))


def _new_motion_stats() -> Dict:
    return {
        "frames": 0,
        "moving_frames": 0,
        "path_length_m": 0.0,
        "last_xy": None,
        "speeds": [],
        "brakes": [],
        "throttles": [],
    }


def _update_motion_stats(stats: Dict, location, speed_mps: float, control, min_moving_speed_mps: float) -> None:
    xy = (float(location.x), float(location.y))
    previous_xy = stats.get("last_xy")
    if previous_xy is not None:
        stats["path_length_m"] += math.hypot(xy[0] - previous_xy[0], xy[1] - previous_xy[1])
    stats["last_xy"] = xy
    stats["frames"] += 1
    if abs(float(speed_mps)) > float(min_moving_speed_mps):
        stats["moving_frames"] += 1
    stats["speeds"].append(abs(float(speed_mps)))
    stats["brakes"].append(float(getattr(control, "brake", 0.0)))
    stats["throttles"].append(float(getattr(control, "throttle", 0.0)))


def _motion_summary(stats: Mapping, args) -> Dict:
    speeds = np.asarray(stats.get("speeds", []), dtype=np.float32)
    brakes = np.asarray(stats.get("brakes", []), dtype=np.float32)
    throttles = np.asarray(stats.get("throttles", []), dtype=np.float32)
    frames = int(stats.get("frames", 0))
    moving_frames = int(stats.get("moving_frames", 0))
    moving_ratio = float(moving_frames / max(frames, 1))
    path_length_m = float(stats.get("path_length_m", 0.0))
    summary = {
        "frames": frames,
        "moving_frames": moving_frames,
        "moving_ratio": moving_ratio,
        "path_length_m": path_length_m,
        "min_moving_speed_mps": float(args.min_moving_speed_mps),
        "min_required_moving_ratio": float(args.min_moving_ratio),
        "min_required_path_length_m": float(args.min_path_length_m),
        "motion_valid": bool(moving_ratio >= float(args.min_moving_ratio) and path_length_m >= float(args.min_path_length_m)),
        "speed_mean_mps": float(speeds.mean()) if speeds.size else 0.0,
        "speed_p50_mps": float(np.percentile(speeds, 50)) if speeds.size else 0.0,
        "speed_p90_mps": float(np.percentile(speeds, 90)) if speeds.size else 0.0,
        "speed_p99_mps": float(np.percentile(speeds, 99)) if speeds.size else 0.0,
        "brake_mean": float(brakes.mean()) if brakes.size else 0.0,
        "throttle_mean": float(throttles.mean()) if throttles.size else 0.0,
    }
    return summary


def _prepare_episode_dir(root: Path, profile: SensorProfile, episode_index: int, overwrite: bool) -> Path:
    profile_root = root / profile.name
    episode_dir = profile_root / f"episode_{episode_index:06d}"
    if episode_dir.exists() and not overwrite:
        raise FileExistsError(f"Episode directory already exists: {episode_dir}")
    if episode_dir.exists():
        shutil.rmtree(episode_dir)
    for name in profile.cameras:
        (episode_dir / "camera" / name).mkdir(parents=True, exist_ok=True)
    (episode_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (episode_dir / "lidar").mkdir(parents=True, exist_ok=True)
    (episode_dir / "lidar_bev").mkdir(parents=True, exist_ok=True)
    (episode_dir / "measurements").mkdir(parents=True, exist_ok=True)
    return episode_dir


def _prepare_paired_episode_dir(root: Path, profiles: Sequence[SensorProfile], episode_index: int, overwrite: bool) -> Path:
    episode_dir = root / f"episode_{episode_index:06d}"
    if episode_dir.exists() and not overwrite:
        raise FileExistsError(f"Episode directory already exists: {episode_dir}")
    if episode_dir.exists():
        shutil.rmtree(episode_dir)
    (episode_dir / "measurements").mkdir(parents=True, exist_ok=True)
    (episode_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (episode_dir / "lidar").mkdir(parents=True, exist_ok=True)
    (episode_dir / "lidar_bev").mkdir(parents=True, exist_ok=True)
    for name in ("front",):
        (episode_dir / "camera" / name).mkdir(parents=True, exist_ok=True)
    for profile in profiles:
        rig_root = episode_dir / "rigs" / profile.name
        for camera_name in profile.cameras:
            (rig_root / "camera" / camera_name).mkdir(parents=True, exist_ok=True)
        (rig_root / "rgb").mkdir(parents=True, exist_ok=True)
        (rig_root / "lidar").mkdir(parents=True, exist_ok=True)
        (rig_root / "lidar_bev").mkdir(parents=True, exist_ok=True)
    return episode_dir


def _spawn_candidates(world, episode_index: int, seed: int, spawn_indices: Sequence[int]):
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("Current CARLA map has no spawn points")
    indices = list(range(len(spawn_points)))
    if spawn_indices:
        first = spawn_indices[episode_index % len(spawn_indices)] % len(spawn_points)
        indices.remove(first)
        indices.insert(0, first)
        return [spawn_points[index] for index in indices]
    rng = random.Random(seed + episode_index)
    rng.shuffle(indices)
    return [spawn_points[index] for index in indices]


def _spawn_ego_vehicle(world, vehicle_bp, episode_index: int, seed: int, spawn_indices: Sequence[int]):
    for spawn in _spawn_candidates(world, episode_index, seed, spawn_indices):
        vehicle = world.try_spawn_actor(vehicle_bp, spawn)
        if vehicle is not None:
            return vehicle, spawn
    raise RuntimeError("Could not spawn ego vehicle after trying every map spawn point. Try lowering --traffic-vehicles.")


def _episode_seconds_for(profile_index: int, episode_index: int, plan: Mapping[Tuple[int, int], float]) -> float:
    return float(plan[(profile_index, episode_index)])


def _build_episode_plan(profile_count: int, args) -> Dict[Tuple[int, int], float]:
    start_episode_index = int(getattr(args, "start_episode_index", 0) or 0)
    if start_episode_index < 0:
        raise ValueError("--start-episode-index must be non-negative")
    requested_episodes = int(getattr(args, "episodes", 0) or args.episodes_per_profile)
    if requested_episodes > 0:
        return {
            (profile_index, episode_index): float(args.episode_sec)
            for profile_index in range(profile_count)
            for episode_index in range(start_episode_index, start_episode_index + requested_episodes)
        }

    total_seconds = float(args.duration_hours) * 3600.0
    if total_seconds <= 0:
        raise ValueError("--duration-hours must be positive when --episodes-per-profile is not set")
    per_profile = total_seconds / max(profile_count, 1)
    episodes = max(1, int(math.ceil(per_profile / float(args.episode_sec))))
    plan: Dict[Tuple[int, int], float] = {}
    for profile_index in range(profile_count):
        remaining = per_profile
        for local_episode_index in range(episodes):
            episode_index = start_episode_index + local_episode_index
            seconds = min(float(args.episode_sec), remaining)
            if seconds <= 0:
                break
            plan[(profile_index, episode_index)] = seconds
            remaining -= seconds
    return plan


def _summary_key(summary: Mapping) -> Tuple[str, str, int]:
    return (
        str(summary.get("collection_mode", "")),
        str(summary.get("profile", "")),
        int(summary.get("episode_index", -1)),
    )


def _load_existing_summaries(output_root: Path) -> List[Mapping]:
    summary_path = output_root / "dataset_summary.json"
    if not summary_path.exists():
        return []
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    episodes = payload.get("episodes", [])
    return [episode for episode in episodes if isinstance(episode, Mapping)]


def _write_dataset_summary(output_root: Path, summaries: Sequence[Mapping]) -> None:
    merged = {_summary_key(summary): summary for summary in summaries}
    ordered = sorted(merged.values(), key=_summary_key)
    _write_json(output_root / "dataset_summary.json", {"episodes": ordered})


def collect_episode(carla, client, world, traffic_manager, profile: SensorProfile, profile_index: int, episode_index: int, episode_sec: float, args, traffic_profile: Mapping | None = None) -> Mapping:
    episode_dir = _prepare_episode_dir(Path(args.output_root).expanduser(), profile, episode_index, args.overwrite)
    traffic_profile = dict(traffic_profile or _fixed_traffic_profile(args))
    actors = []
    frame_records_path = episode_dir / "frames.jsonl"
    frame_records = frame_records_path.open("w", encoding="utf-8", buffering=1)
    started_wall = time.monotonic()
    bytes_written = 0
    saved_frames = 0
    motion_stats = _new_motion_stats()
    last_lidar_ego = None
    last_vehicle_transform = None
    try:
        blueprints = world.get_blueprint_library()
        vehicle_bp = blueprints.filter(args.vehicle_filter)[0]
        if vehicle_bp.has_attribute("role_name"):
            vehicle_bp.set_attribute("role_name", "hero")
        vehicle, spawn = _spawn_ego_vehicle(world, vehicle_bp, episode_index + profile_index * 100000, args.seed, args.spawn_indices)
        actors.append(vehicle)
        vehicle.set_autopilot(False, traffic_manager.get_port())
        vehicle.apply_control(carla.VehicleControl(brake=1.0))
        traffic_manager.ignore_lights_percentage(vehicle, float(traffic_profile["ignore_lights_percent"]))

        camera_queues, lidar_q, imu_q = _spawn_sensors(carla, world, vehicle, profile, args, actors)

        _write_json(episode_dir / "sensor_layout.json", _sensor_layout_payload(profile))
        episode_meta = {
            "dataset": "teach2drive_transfuserpp_carla",
            "profile": profile.name,
            "description": profile.description,
            "episode_index": episode_index,
            "episode_token": uuid.uuid4().hex,
            "vehicle_filter": args.vehicle_filter,
            "vehicle_type_id": vehicle.type_id,
            "map": world.get_map().name,
            "hz": args.hz,
            "save_every_n": args.save_every_n,
            "saved_fps": float(args.hz) / float(args.save_every_n),
            "episode_sec": episode_sec,
            "traffic_profile": traffic_profile,
            "spawn_transform": {
                "location": [spawn.location.x, spawn.location.y, spawn.location.z],
                "rotation": [spawn.rotation.pitch, spawn.rotation.yaw, spawn.rotation.roll],
            },
            "sensor_profile": {
                "name": profile.name,
                "cameras": {name: asdict(spec) for name, spec in profile.cameras.items()},
                "lidar": asdict(profile.lidar),
            },
        }
        _write_json(episode_dir / "episode_meta.json", episode_meta)

        warmup_ticks = max(0, int(round(float(args.warmup_sec) * float(args.hz))))
        for _ in range(warmup_ticks):
            vehicle.apply_control(carla.VehicleControl(brake=1.0))
            world.tick()
        vehicle.apply_control(carla.VehicleControl())
        vehicle.set_autopilot(True, traffic_manager.get_port())

        ticks = max(1, int(round(float(episode_sec) * float(args.hz))))
        carla_map = world.get_map()
        start_elapsed = None
        for tick_index in range(ticks):
            frame = world.tick()
            snapshot = world.get_snapshot()
            if start_elapsed is None:
                start_elapsed = float(snapshot.timestamp.elapsed_seconds)

            camera_images = {name: _get_matching(sensor_queue, frame, args.sensor_timeout) for name, sensor_queue in camera_queues.items()}
            lidar_raw = _get_matching(lidar_q, frame, args.sensor_timeout)
            imu_data = _get_matching(imu_q, frame, args.sensor_timeout)
            raw_points = _lidar_points(lidar_raw)
            vehicle_transform = vehicle.get_transform()
            lidar_ego = _transform_lidar_to_ego(raw_points, profile.lidar)
            if last_lidar_ego is not None and last_vehicle_transform is not None:
                translation, yaw = _relative_motion_to_current(last_vehicle_transform, vehicle_transform)
                lidar_combined = np.concatenate([lidar_ego, _align_lidar_to_current(last_lidar_ego, translation, yaw)], axis=0)
            else:
                lidar_combined = lidar_ego
            last_lidar_ego = lidar_ego
            last_vehicle_transform = vehicle_transform

            if tick_index % int(args.save_every_n) != 0:
                continue

            control = vehicle.get_control()
            speed_mps = _projected_speed(vehicle)
            route, target_point, target_point_next = _route_points(carla_map, vehicle_transform, args)
            speed_limit_mps = float(vehicle.get_speed_limit()) / 3.6
            target_speed = float(args.target_speed_mps) if args.target_speed_mps > 0 else speed_limit_mps
            frame_id = saved_frames
            frame_token = uuid.uuid4().hex

            camera_tokens = {}
            for name, image in camera_images.items():
                image_path = episode_dir / "camera" / name / f"{frame_id:04d}.jpg"
                ok = cv2.imwrite(str(image_path), _camera_bgr(image), [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)])
                if not ok:
                    raise RuntimeError(f"Failed to write camera image: {image_path}")
                bytes_written += image_path.stat().st_size
                camera_tokens[name] = str(image_path.relative_to(episode_dir))
            if "front" in camera_tokens:
                _hardlink_or_copy(episode_dir / camera_tokens["front"], episode_dir / "rgb" / f"{frame_id:04d}.jpg")

            lidar_npz_path = episode_dir / "lidar" / f"{frame_id:04d}.npz"
            _save_lidar_npz(lidar_npz_path, lidar_combined, raw_points, frame)
            lidar_laz_path = None
            if args.lidar_format in {"laz", "both"}:
                candidate = episode_dir / "lidar" / f"{frame_id:04d}.laz"
                if _maybe_save_lidar_laz(candidate, lidar_combined):
                    lidar_laz_path = candidate
            bytes_written += lidar_npz_path.stat().st_size
            if lidar_laz_path is not None:
                bytes_written += lidar_laz_path.stat().st_size

            bev = _lidar_bev(lidar_combined, args)
            lidar_bev_path = episode_dir / "lidar_bev" / f"{frame_id:04d}.npy"
            np.save(lidar_bev_path, bev.astype(np.float16))
            bytes_written += lidar_bev_path.stat().st_size

            location = vehicle_transform.location
            rotation = vehicle_transform.rotation
            velocity = vehicle.get_velocity()
            angular = vehicle.get_angular_velocity()
            traffic_context = _traffic_context(world, carla_map, vehicle, vehicle_transform)
            _update_motion_stats(motion_stats, location, speed_mps, control, args.min_moving_speed_mps)
            measurement = {
                "pos_global": [float(location.x), float(location.y)],
                "z": float(location.z),
                "theta": math.radians(float(rotation.yaw)),
                "speed": speed_mps,
                "target_speed": target_speed,
                "speed_limit": speed_limit_mps,
                "target_point": target_point,
                "target_point_next": target_point_next,
                "command": LANE_FOLLOW_COMMAND,
                "next_command": LANE_FOLLOW_COMMAND,
                "aim_wp": target_point,
                "route": route,
                "route_original": route,
                "changed_route": False,
                "steer": float(control.steer),
                "throttle": float(control.throttle),
                "brake": bool(control.brake > 0.05),
                "brake_float": float(control.brake),
                "control_brake": bool(control.brake > 0.05),
                "junction": traffic_context["junction"],
                "vehicle_hazard": traffic_context["vehicle_hazard"],
                "vehicle_close": traffic_context["vehicle_close"],
                "vehicle_affecting_id": traffic_context["vehicle_affecting_id"],
                "vehicle_distance": traffic_context["vehicle_distance"],
                "traffic_light_state": traffic_context["traffic_light_state"],
                "light_hazard": traffic_context["light_hazard"],
                "walker_hazard": False,
                "walker_affecting_id": None,
                "stop_sign_hazard": traffic_context["stop_sign_hazard"],
                "stop_sign_close": traffic_context["stop_sign_close"],
                "walker_close": False,
                "walker_close_id": None,
                "angle": _angle_from_target_point(target_point),
                "augmentation_translation": 0.0,
                "augmentation_rotation": 0.0,
                "ego_matrix": vehicle_transform.get_matrix(),
                "velocity": [float(velocity.x), float(velocity.y), float(velocity.z)],
                "angular_velocity": [float(angular.x), float(angular.y), float(angular.z)],
                "imu": {
                    "accelerometer": [float(imu_data.accelerometer.x), float(imu_data.accelerometer.y), float(imu_data.accelerometer.z)],
                    "gyroscope": [float(imu_data.gyroscope.x), float(imu_data.gyroscope.y), float(imu_data.gyroscope.z)],
                    "compass": float(getattr(imu_data, "compass", float("nan"))),
                },
            }
            measurement_path = episode_dir / "measurements" / f"{frame_id:04d}.json.gz"
            _write_json_gz(measurement_path, measurement)
            bytes_written += measurement_path.stat().st_size

            record = {
                "episode_token": episode_meta["episode_token"],
                "frame_token": frame_token,
                "step": frame_id,
                "carla_tick": tick_index,
                "carla_frame": int(frame),
                "time": float(snapshot.timestamp.elapsed_seconds - start_elapsed),
                "profile": profile.name,
                "camera_tokens": camera_tokens,
                "rgb_token": f"rgb/{frame_id:04d}.jpg" if "front" in camera_tokens else None,
                "lidar_token": str(lidar_npz_path.relative_to(episode_dir)),
                "lidar_laz_token": str(lidar_laz_path.relative_to(episode_dir)) if lidar_laz_path is not None else None,
                "lidar_bev_token": str(lidar_bev_path.relative_to(episode_dir)),
                "measurement_token": str(measurement_path.relative_to(episode_dir)),
                "odom": {
                    "x": float(location.x),
                    "y": float(location.y),
                    "z": float(location.z),
                    "roll": math.radians(float(rotation.roll)),
                    "pitch": math.radians(float(rotation.pitch)),
                    "yaw": math.radians(float(rotation.yaw)),
                    "v_forward": speed_mps,
                },
                "control": {
                    "throttle": float(control.throttle),
                    "steer": float(control.steer),
                    "brake": float(control.brake),
                },
            }
            frame_records.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved_frames += 1

            if saved_frames % max(1, int(args.report_every_frames)) == 0:
                wall = time.monotonic() - started_wall
                mib = bytes_written / (1024 * 1024)
                print(
                    f"profile={profile.name} episode={episode_index} saved={saved_frames} "
                    f"sim={tick_index / float(args.hz):.1f}/{episode_sec:.1f}s "
                    f"written={mib:.1f}MiB wall_rate={mib / max(wall, 1e-6):.2f}MiB/s",
                    flush=True,
                )

        motion = _motion_summary(motion_stats, args)
        summary = {
            "profile": profile.name,
            "episode_index": episode_index,
            "episode_sec": episode_sec,
            "vehicle_filter": args.vehicle_filter,
            "vehicle_type_id": vehicle.type_id,
            "saved_frames": saved_frames,
            "bytes_written": int(bytes_written),
            "elapsed_wall_sec": time.monotonic() - started_wall,
            "episode_dir": str(episode_dir),
            "traffic_profile": traffic_profile,
            "motion": motion,
        }
        _write_json(episode_dir / "episode_summary.json", summary)
        if not motion["motion_valid"]:
            print(
                "WARNING: episode motion check failed: "
                f"profile={profile.name} episode={episode_index} "
                f"moving_ratio={motion['moving_ratio']:.3f} path={motion['path_length_m']:.1f}m",
                flush=True,
            )
            if args.fail_on_invalid_motion:
                raise RuntimeError(f"Episode {profile.name}/{episode_index} failed motion quality check")
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return summary
    finally:
        frame_records.close()
        _destroy_actors(client, actors)


def _measurement_payload(carla_frame: int, sim_time: float, world, carla_map, vehicle, vehicle_transform, imu_data, gnss_data, route, target_point, target_point_next, args) -> Mapping:
    control = vehicle.get_control()
    location = vehicle_transform.location
    rotation = vehicle_transform.rotation
    velocity = vehicle.get_velocity()
    angular = vehicle.get_angular_velocity()
    speed_mps = _projected_speed(vehicle)
    speed_limit_mps = float(vehicle.get_speed_limit()) / 3.6
    target_speed = float(args.target_speed_mps) if args.target_speed_mps > 0 else speed_limit_mps
    command = _command_from_target_point(target_point) if args.command_policy == "heuristic" else LANE_FOLLOW_COMMAND
    next_command = _command_from_target_point(target_point_next) if args.command_policy == "heuristic" else command
    traffic_context = _traffic_context(world, carla_map, vehicle, vehicle_transform)
    return {
        "carla_frame": int(carla_frame),
        "time": float(sim_time),
        "pos_global": [float(location.x), float(location.y)],
        "gps": [float(location.x), float(location.y)],
        "gnss": {
            "latitude": float(getattr(gnss_data, "latitude", float("nan"))),
            "longitude": float(getattr(gnss_data, "longitude", float("nan"))),
            "altitude": float(getattr(gnss_data, "altitude", float("nan"))),
        },
        "z": float(location.z),
        "theta": math.radians(float(rotation.yaw)),
        "speed": speed_mps,
        "target_speed": target_speed,
        "speed_limit": speed_limit_mps,
        "target_point": target_point,
        "target_point_next": target_point_next,
        "command": command,
        "next_command": next_command,
        "command_one_hot": _command_one_hot(command),
        "next_command_one_hot": _command_one_hot(next_command),
        "command_source": args.command_policy,
        "aim_wp": target_point,
        "route": route,
        "route_original": route,
        "changed_route": False,
        "steer": float(control.steer),
        "throttle": float(control.throttle),
        "brake": bool(control.brake > 0.05),
        "brake_float": float(control.brake),
        "control_brake": bool(control.brake > 0.05),
        "junction": traffic_context["junction"],
        "vehicle_hazard": traffic_context["vehicle_hazard"],
        "vehicle_close": traffic_context["vehicle_close"],
        "vehicle_affecting_id": traffic_context["vehicle_affecting_id"],
        "vehicle_distance": traffic_context["vehicle_distance"],
        "traffic_light_state": traffic_context["traffic_light_state"],
        "light_hazard": traffic_context["light_hazard"],
        "walker_hazard": False,
        "walker_affecting_id": None,
        "stop_sign_hazard": traffic_context["stop_sign_hazard"],
        "stop_sign_close": traffic_context["stop_sign_close"],
        "walker_close": False,
        "walker_close_id": None,
        "angle": _angle_from_target_point(target_point),
        "augmentation_translation": 0.0,
        "augmentation_rotation": 0.0,
        "ego_matrix": vehicle_transform.get_matrix(),
        "world_transform": {
            "location": [float(location.x), float(location.y), float(location.z)],
            "rotation": [float(rotation.pitch), float(rotation.yaw), float(rotation.roll)],
        },
        "velocity": [float(velocity.x), float(velocity.y), float(velocity.z)],
        "angular_velocity": [float(angular.x), float(angular.y), float(angular.z)],
        "imu": {
            "accelerometer": [float(imu_data.accelerometer.x), float(imu_data.accelerometer.y), float(imu_data.accelerometer.z)],
            "gyroscope": [float(imu_data.gyroscope.x), float(imu_data.gyroscope.y), float(imu_data.gyroscope.z)],
            "compass": float(getattr(imu_data, "compass", float("nan"))),
        },
    }


def _save_profile_frame(episode_dir: Path, profile: SensorProfile, frame_id: int, carla_frame: int, camera_images: Mapping[str, object], lidar_combined: np.ndarray, raw_points: np.ndarray, args, primary: bool) -> Tuple[Mapping, int]:
    rig_root = episode_dir / "rigs" / profile.name
    bytes_written = 0
    camera_tokens = {}
    for camera_name, image in camera_images.items():
        image_path = rig_root / "camera" / camera_name / f"{frame_id:04d}.jpg"
        ok = cv2.imwrite(str(image_path), _camera_bgr(image), [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)])
        if not ok:
            raise RuntimeError(f"Failed to write camera image: {image_path}")
        bytes_written += image_path.stat().st_size
        camera_tokens[camera_name] = str(image_path.relative_to(episode_dir))
    if "front" in camera_tokens:
        front_source = episode_dir / camera_tokens["front"]
        rig_rgb = rig_root / "rgb" / f"{frame_id:04d}.jpg"
        _hardlink_or_copy(front_source, rig_rgb)
        if primary:
            _hardlink_or_copy(front_source, episode_dir / "rgb" / f"{frame_id:04d}.jpg")
            _hardlink_or_copy(front_source, episode_dir / "camera" / "front" / f"{frame_id:04d}.jpg")

    lidar_npz_path = rig_root / "lidar" / f"{frame_id:04d}.npz"
    _save_lidar_npz(lidar_npz_path, lidar_combined, raw_points, carla_frame)
    bytes_written += lidar_npz_path.stat().st_size
    lidar_laz_path = None
    if args.lidar_format in {"laz", "both"}:
        candidate = rig_root / "lidar" / f"{frame_id:04d}.laz"
        if _maybe_save_lidar_laz(candidate, lidar_combined):
            lidar_laz_path = candidate
            bytes_written += lidar_laz_path.stat().st_size

    bev = _lidar_bev(lidar_combined, args)
    lidar_bev_path = rig_root / "lidar_bev" / f"{frame_id:04d}.npy"
    np.save(lidar_bev_path, bev.astype(np.float16))
    bytes_written += lidar_bev_path.stat().st_size

    if primary:
        _hardlink_or_copy(lidar_npz_path, episode_dir / "lidar" / lidar_npz_path.name)
        if lidar_laz_path is not None:
            _hardlink_or_copy(lidar_laz_path, episode_dir / "lidar" / lidar_laz_path.name)
        _hardlink_or_copy(lidar_bev_path, episode_dir / "lidar_bev" / lidar_bev_path.name)

    tokens = {
        "camera_tokens": camera_tokens,
        "rgb_token": str((rig_root / "rgb" / f"{frame_id:04d}.jpg").relative_to(episode_dir)) if "front" in camera_tokens else None,
        "lidar_token": str(lidar_npz_path.relative_to(episode_dir)),
        "lidar_laz_token": str(lidar_laz_path.relative_to(episode_dir)) if lidar_laz_path is not None else None,
        "lidar_bev_token": str(lidar_bev_path.relative_to(episode_dir)),
    }
    return tokens, bytes_written


def collect_paired_episode(carla, client, world, traffic_manager, profiles: Sequence[SensorProfile], episode_index: int, episode_sec: float, args, traffic_profile: Mapping | None = None) -> Mapping:
    episode_dir = _prepare_paired_episode_dir(Path(args.output_root).expanduser(), profiles, episode_index, args.overwrite)
    traffic_profile = dict(traffic_profile or _fixed_traffic_profile(args))
    profile_by_name = {profile.name: profile for profile in profiles}
    primary_profile = args.primary_profile if args.primary_profile in profile_by_name else profiles[0].name
    actors = []
    frame_records_path = episode_dir / "frames.jsonl"
    frame_records = frame_records_path.open("w", encoding="utf-8", buffering=1)
    started_wall = time.monotonic()
    bytes_written = 0
    saved_frames = 0
    motion_stats = _new_motion_stats()
    last_lidar_by_profile = {profile.name: None for profile in profiles}
    last_transform_by_profile = {profile.name: None for profile in profiles}
    try:
        blueprints = world.get_blueprint_library()
        vehicle_bp = blueprints.filter(args.vehicle_filter)[0]
        if vehicle_bp.has_attribute("role_name"):
            vehicle_bp.set_attribute("role_name", "hero")
        vehicle, spawn = _spawn_ego_vehicle(world, vehicle_bp, episode_index, args.seed, args.spawn_indices)
        actors.append(vehicle)
        vehicle.set_autopilot(False, traffic_manager.get_port())
        vehicle.apply_control(carla.VehicleControl(brake=1.0))
        traffic_manager.ignore_lights_percentage(vehicle, float(traffic_profile["ignore_lights_percent"]))

        rig_queues = {profile.name: _spawn_profile_sensors(carla, world, vehicle, profile, args, actors) for profile in profiles}
        imu_q, gnss_q = _spawn_shared_state_sensors(carla, world, vehicle, args, actors)

        layout_payloads = {profile.name: _sensor_layout_payload(profile) for profile in profiles}
        _write_json(episode_dir / "sensor_layouts.json", layout_payloads)
        _write_json(episode_dir / "sensor_layout.json", layout_payloads[primary_profile])
        for profile in profiles:
            _write_json(episode_dir / "rigs" / profile.name / "sensor_layout.json", layout_payloads[profile.name])

        episode_meta = {
            "dataset": "teach2drive_transfuserpp_carla",
            "collection_mode": "paired",
            "episode_index": episode_index,
            "episode_token": uuid.uuid4().hex,
            "vehicle_filter": args.vehicle_filter,
            "vehicle_type_id": vehicle.type_id,
            "primary_profile": primary_profile,
            "profiles": [profile.name for profile in profiles],
            "map": world.get_map().name,
            "hz": args.hz,
            "save_every_n": args.save_every_n,
            "saved_fps": float(args.hz) / float(args.save_every_n),
            "episode_sec": episode_sec,
            "driver": "CARLA Traffic Manager autopilot",
            "traffic_profile": traffic_profile,
            "spawn_transform": {
                "location": [spawn.location.x, spawn.location.y, spawn.location.z],
                "rotation": [spawn.rotation.pitch, spawn.rotation.yaw, spawn.rotation.roll],
            },
        }
        _write_json(episode_dir / "episode_meta.json", episode_meta)

        for _ in range(max(0, int(round(float(args.warmup_sec) * float(args.hz))))):
            vehicle.apply_control(carla.VehicleControl(brake=1.0))
            world.tick()
        vehicle.apply_control(carla.VehicleControl())
        vehicle.set_autopilot(True, traffic_manager.get_port())

        ticks = max(1, int(round(float(episode_sec) * float(args.hz))))
        carla_map = world.get_map()
        start_elapsed = None
        for tick_index in range(ticks):
            frame = world.tick()
            snapshot = world.get_snapshot()
            if start_elapsed is None:
                start_elapsed = float(snapshot.timestamp.elapsed_seconds)

            vehicle_transform = vehicle.get_transform()
            profile_observations = {}
            for profile in profiles:
                queues = rig_queues[profile.name]
                camera_images = {
                    camera_name: _get_matching(sensor_queue, frame, args.sensor_timeout)
                    for camera_name, sensor_queue in queues["cameras"].items()
                }
                lidar_raw = _get_matching(queues["lidar"], frame, args.sensor_timeout)
                raw_points = _lidar_points(lidar_raw)
                lidar_ego = _transform_lidar_to_ego(raw_points, profile.lidar)
                if last_lidar_by_profile[profile.name] is not None and last_transform_by_profile[profile.name] is not None:
                    translation, yaw = _relative_motion_to_current(last_transform_by_profile[profile.name], vehicle_transform)
                    lidar_combined = np.concatenate([lidar_ego, _align_lidar_to_current(last_lidar_by_profile[profile.name], translation, yaw)], axis=0)
                else:
                    lidar_combined = lidar_ego
                last_lidar_by_profile[profile.name] = lidar_ego
                last_transform_by_profile[profile.name] = vehicle_transform
                profile_observations[profile.name] = {
                    "camera_images": camera_images,
                    "raw_points": raw_points,
                    "lidar_combined": lidar_combined,
                }

            imu_data = _get_matching(imu_q, frame, args.sensor_timeout)
            gnss_data = _get_matching(gnss_q, frame, args.sensor_timeout)
            if tick_index % int(args.save_every_n) != 0:
                continue

            route, target_point, target_point_next = _route_points(carla_map, vehicle_transform, args)
            measurement = _measurement_payload(
                frame,
                float(snapshot.timestamp.elapsed_seconds - start_elapsed),
                world,
                carla_map,
                vehicle,
                vehicle_transform,
                imu_data,
                gnss_data,
                route,
                target_point,
                target_point_next,
                args,
            )
            frame_id = saved_frames
            measurement_path = episode_dir / "measurements" / f"{frame_id:04d}.json.gz"
            _write_json_gz(measurement_path, measurement)
            bytes_written += measurement_path.stat().st_size

            profile_tokens = {}
            for profile in profiles:
                tokens, profile_bytes = _save_profile_frame(
                    episode_dir,
                    profile,
                    frame_id,
                    frame,
                    profile_observations[profile.name]["camera_images"],
                    profile_observations[profile.name]["lidar_combined"],
                    profile_observations[profile.name]["raw_points"],
                    args,
                    primary=(profile.name == primary_profile),
                )
                profile_tokens[profile.name] = tokens
                bytes_written += profile_bytes

            location = vehicle_transform.location
            rotation = vehicle_transform.rotation
            _update_motion_stats(motion_stats, location, measurement["speed"], vehicle.get_control(), args.min_moving_speed_mps)
            frame_record = {
                "episode_token": episode_meta["episode_token"],
                "frame_token": uuid.uuid4().hex,
                "step": frame_id,
                "carla_tick": tick_index,
                "carla_frame": int(frame),
                "time": measurement["time"],
                "collection_mode": "paired",
                "primary_profile": primary_profile,
                "profile_tokens": profile_tokens,
                "measurement_token": str(measurement_path.relative_to(episode_dir)),
                "rgb_token": f"rgb/{frame_id:04d}.jpg",
                "lidar_token": f"lidar/{frame_id:04d}.npz",
                "lidar_bev_token": f"lidar_bev/{frame_id:04d}.npy",
                "odom": {
                    "x": float(location.x),
                    "y": float(location.y),
                    "z": float(location.z),
                    "roll": math.radians(float(rotation.roll)),
                    "pitch": math.radians(float(rotation.pitch)),
                    "yaw": math.radians(float(rotation.yaw)),
                    "v_forward": measurement["speed"],
                },
                "control": {
                    "throttle": measurement["throttle"],
                    "steer": measurement["steer"],
                    "brake": measurement["brake_float"],
                },
            }
            frame_records.write(json.dumps(frame_record, ensure_ascii=False) + "\n")
            saved_frames += 1

            if saved_frames % max(1, int(args.report_every_frames)) == 0:
                wall = time.monotonic() - started_wall
                mib = bytes_written / (1024 * 1024)
                print(
                    f"paired episode={episode_index} saved={saved_frames} "
                    f"sim={tick_index / float(args.hz):.1f}/{episode_sec:.1f}s "
                    f"profiles={','.join(profile.name for profile in profiles)} "
                    f"written={mib:.1f}MiB wall_rate={mib / max(wall, 1e-6):.2f}MiB/s",
                    flush=True,
                )

        motion = _motion_summary(motion_stats, args)
        summary = {
            "collection_mode": "paired",
            "episode_index": episode_index,
            "episode_sec": episode_sec,
            "vehicle_filter": args.vehicle_filter,
            "vehicle_type_id": vehicle.type_id,
            "saved_frames": saved_frames,
            "profiles": [profile.name for profile in profiles],
            "primary_profile": primary_profile,
            "bytes_written": int(bytes_written),
            "elapsed_wall_sec": time.monotonic() - started_wall,
            "episode_dir": str(episode_dir),
            "traffic_profile": traffic_profile,
            "motion": motion,
        }
        _write_json(episode_dir / "episode_summary.json", summary)
        if not motion["motion_valid"]:
            print(
                "WARNING: episode motion check failed: "
                f"paired episode={episode_index} moving_ratio={motion['moving_ratio']:.3f} "
                f"path={motion['path_length_m']:.1f}m",
                flush=True,
            )
            if args.fail_on_invalid_motion:
                raise RuntimeError(f"Paired episode {episode_index} failed motion quality check")
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return summary
    finally:
        frame_records.close()
        _destroy_actors(client, actors)


def collect(args) -> None:
    _require_runtime_deps()
    _install_carla_python_path(args.carla_root)
    import carla

    profile_names = [name.strip() for name in args.profiles.split(",") if name.strip()]
    if not profile_names:
        raise ValueError("At least one --profiles entry is required")
    unknown = [name for name in profile_names if name not in SENSOR_PROFILES]
    if unknown:
        raise ValueError(f"Unknown profiles {unknown}; choose from {sorted(SENSOR_PROFILES)}")
    if args.collection_mode == "paired" and args.primary_profile not in profile_names:
        raise ValueError(f"--primary-profile must be one of the paired profiles: {profile_names}")
    profiles = [SENSOR_PROFILES[name]() for name in profile_names]

    output_root = Path(args.output_root).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(float(args.timeout))
    world = client.get_world()
    if args.map and not args.skip_load_world:
        short = str(args.map).split("/")[-1]
        if short not in world.get_map().name:
            world = client.load_world(short)
            time.sleep(1.0)
    elif args.map:
        short = str(args.map).split("/")[-1]
        current_map = world.get_map().name
        if short not in current_map:
            raise RuntimeError(
                f"--skip-load-world was set, but CARLA is on {current_map!r}; expected map containing {short!r}"
            )

    original_settings = world.get_settings()
    traffic_manager = client.get_trafficmanager(int(args.traffic_manager_port))
    background_actors = []
    summaries = _load_existing_summaries(output_root)
    existing_summary_keys = {_summary_key(summary) for summary in summaries}
    plan_profile_count = 1 if args.collection_mode == "paired" else len(profiles)
    episode_plan = _build_episode_plan(plan_profile_count, args)
    traffic_cycle = _traffic_schedule_cycle(args)
    schedule_per_episode = args.traffic_schedule != "fixed"
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / float(args.hz)
        settings.no_rendering_mode = bool(args.no_rendering)
        world.apply_settings(settings)
        traffic_manager.set_synchronous_mode(True)
        traffic_manager.set_random_device_seed(int(args.seed))
        fixed_traffic_profile = _traffic_profile_for_episode(traffic_cycle, 0)
        if not schedule_per_episode:
            _apply_traffic_profile(traffic_manager, fixed_traffic_profile)
            background_actors = _spawn_background_traffic(
                carla,
                client,
                world,
                traffic_manager,
                int(fixed_traffic_profile["traffic_vehicles"]),
                int(args.seed) + 1701,
            )

        dataset_meta = {
            "dataset": "teach2drive_transfuserpp_carla",
            "collection_mode": args.collection_mode,
            "vehicle_filter": args.vehicle_filter,
            "primary_profile": args.primary_profile,
            "profiles": [profile.name for profile in profiles],
            "sensor_profiles": {
                profile.name: {
                    "description": profile.description,
                    "cameras": {name: asdict(spec) for name, spec in profile.cameras.items()},
                    "lidar": asdict(profile.lidar),
                }
                for profile in profiles
            },
            "map": world.get_map().name,
            "hz": args.hz,
            "save_every_n": args.save_every_n,
            "saved_fps": float(args.hz) / float(args.save_every_n),
            "motion_quality": {
                "min_moving_speed_mps": float(args.min_moving_speed_mps),
                "min_moving_ratio": float(args.min_moving_ratio),
                "min_path_length_m": float(args.min_path_length_m),
                "fail_on_invalid_motion": bool(args.fail_on_invalid_motion),
            },
            "traffic_schedule": {
                "mode": args.traffic_schedule,
                "seed": int(args.traffic_schedule_seed),
                "spec": args.traffic_schedule_spec,
                "profiles": _traffic_schedule_profiles(args),
                "per_episode": bool(schedule_per_episode),
            },
            "camera_width": 1024,
            "camera_height": 512,
            "camera_fov": 110.0,
            "lidar_points_per_second": 600000,
            "lidar_rotation_frequency": 10.0,
            "lidar_bev": {
                "shape": [1, int((args.max_x - args.min_x) * args.pixels_per_meter), int((args.max_y - args.min_y) * args.pixels_per_meter)],
                "min_x": args.min_x,
                "max_x": args.max_x,
                "min_y": args.min_y,
                "max_y": args.max_y,
                "pixels_per_meter": args.pixels_per_meter,
                "use_ground_plane": False,
            },
            "transfuserpp_measurements": [
                "speed",
                "target_speed",
                "target_point",
                "target_point_next",
                "route",
                "command",
                "next_command",
                "theta",
                "controls",
                "gps",
                "gnss",
                "imu",
                "ego_matrix",
            ],
        }
        _write_json(output_root / "dataset_meta.json", dataset_meta)

        if args.collection_mode == "paired":
            episode_indices = sorted(index for pidx, index in episode_plan if pidx == 0)
            for episode_index in episode_indices:
                episode_key = _summary_key(
                    {"collection_mode": "paired", "profile": "", "episode_index": episode_index}
                )
                if episode_key in existing_summary_keys and not args.overwrite:
                    print(f"paired episode={episode_index} already collected; skipping", flush=True)
                    continue
                episode_dir = output_root / f"episode_{episode_index:06d}"
                if episode_dir.exists() and not args.overwrite:
                    print(f"paired episode={episode_index} has no summary; removing stale partial directory", flush=True)
                    shutil.rmtree(episode_dir)
                episode_sec = _episode_seconds_for(0, episode_index, episode_plan)
                traffic_profile = _traffic_profile_for_episode(traffic_cycle, episode_index)
                episode_background_actors = []
                if schedule_per_episode:
                    _apply_traffic_profile(traffic_manager, traffic_profile)
                    episode_background_actors = _spawn_background_traffic(
                        carla,
                        client,
                        world,
                        traffic_manager,
                        int(traffic_profile["traffic_vehicles"]),
                        int(args.seed) + 1701 + int(episode_index),
                    )
                try:
                    summaries.append(collect_paired_episode(carla, client, world, traffic_manager, profiles, episode_index, episode_sec, args, traffic_profile))
                finally:
                    if episode_background_actors:
                        _destroy_actors(client, episode_background_actors)
                _write_dataset_summary(output_root, summaries)
                existing_summary_keys.add(episode_key)
        else:
            for profile_index, profile in enumerate(profiles):
                episode_indices = sorted(index for pidx, index in episode_plan if pidx == profile_index)
                for episode_index in episode_indices:
                    episode_key = _summary_key(
                        {"collection_mode": "separate", "profile": profile.name, "episode_index": episode_index}
                    )
                    if episode_key in existing_summary_keys and not args.overwrite:
                        print(f"profile={profile.name} episode={episode_index} already collected; skipping", flush=True)
                        continue
                    episode_dir = output_root / profile.name / f"episode_{episode_index:06d}"
                    if episode_dir.exists() and not args.overwrite:
                        print(
                            f"profile={profile.name} episode={episode_index} has no summary; removing stale partial directory",
                            flush=True,
                        )
                        shutil.rmtree(episode_dir)
                    episode_sec = _episode_seconds_for(profile_index, episode_index, episode_plan)
                    traffic_profile = _traffic_profile_for_episode(traffic_cycle, episode_index)
                    episode_background_actors = []
                    if schedule_per_episode:
                        _apply_traffic_profile(traffic_manager, traffic_profile)
                        episode_background_actors = _spawn_background_traffic(
                            carla,
                            client,
                            world,
                            traffic_manager,
                            int(traffic_profile["traffic_vehicles"]),
                            int(args.seed) + 1701 + int(profile_index) * 100000 + int(episode_index),
                        )
                    try:
                        summaries.append(collect_episode(carla, client, world, traffic_manager, profile, profile_index, episode_index, episode_sec, args, traffic_profile))
                    finally:
                        if episode_background_actors:
                            _destroy_actors(client, episode_background_actors)
                    _write_dataset_summary(output_root, summaries)
                    existing_summary_keys.add(episode_key)
    finally:
        _destroy_actors(client, background_actors)
        try:
            traffic_manager.set_synchronous_mode(False)
        except RuntimeError:
            pass
        try:
            world.apply_settings(original_settings)
        except RuntimeError:
            pass


def _parse_spawn_indices(value: str) -> List[int]:
    if not value:
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect TransFuser++-style CARLA data for Teach2Drive layout adaptation.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--traffic-manager-port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--carla-root", default="/home/jovyan/dataset/byeongjae/carla-simulator")
    parser.add_argument("--map", default="Town10HD_Opt")
    parser.add_argument(
        "--skip-load-world",
        action="store_true",
        help="Do not call client.load_world(); require the running CARLA server to already be on --map.",
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--profiles", default="tfpp_ego,front_triplet_shifted")
    parser.add_argument("--collection-mode", choices=["paired", "separate"], default="paired", help="paired stores every profile on the same ego/timestamp; separate keeps the legacy per-profile episodes.")
    parser.add_argument("--primary-profile", default="tfpp_ego", help="Profile mirrored into root rgb/lidar paths for TransFuser++ compatibility in paired mode.")
    parser.add_argument("--duration-hours", type=float, default=2.0, help="Total simulated saved duration. In paired mode this is total same-ego driving time.")
    parser.add_argument("--episode-sec", type=float, default=300.0)
    parser.add_argument("--episodes", type=int, default=0, help="If set, ignore --duration-hours. In paired mode this is the total episode count.")
    parser.add_argument("--start-episode-index", type=int, default=0, help="Start numbering new episodes from this index; useful for resuming interrupted paired collection.")
    parser.add_argument("--episodes-per-profile", type=int, default=0, help="Legacy alias for --episodes; in separate mode this many episodes are collected per profile.")
    parser.add_argument("--hz", type=int, default=20)
    parser.add_argument("--save-every-n", type=int, default=5, help="Official TransFuser++ data_save_freq is 5 at 20 Hz, i.e. 4 saved FPS.")
    parser.add_argument("--warmup-sec", type=float, default=2.0)
    parser.add_argument("--sensor-timeout", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--spawn-indices", type=_parse_spawn_indices, default=[])
    parser.add_argument("--vehicle-filter", default="vehicle.tesla.model3")
    parser.add_argument("--traffic-vehicles", type=int, default=60)
    parser.add_argument("--global-distance-to-leading-vehicle", type=float, default=2.5)
    parser.add_argument("--global-speed-difference", type=float, default=0.0)
    parser.add_argument("--ignore-lights-percent", type=float, default=0.0)
    parser.add_argument(
        "--traffic-schedule",
        choices=["fixed", "vehicle_b_mixed", "custom"],
        default="fixed",
        help="fixed keeps one Traffic Manager setting for the whole run; vehicle_b_mixed changes traffic density per episode inside one dataset.",
    )
    parser.add_argument("--traffic-schedule-seed", type=int, default=0)
    parser.add_argument(
        "--traffic-schedule-spec",
        default="",
        help="Custom schedule as comma-separated name:vehicles:distance:speed_diff:ignore_lights:weight entries.",
    )
    parser.add_argument("--target-speed-mps", type=float, default=0.0)
    parser.add_argument("--min-moving-speed-mps", type=float, default=1.0, help="Speed threshold used for episode motion-quality summaries.")
    parser.add_argument("--min-moving-ratio", type=float, default=0.20, help="Minimum saved-frame ratio above --min-moving-speed-mps for a valid episode.")
    parser.add_argument("--min-path-length-m", type=float, default=100.0, help="Minimum ego path length required for a valid episode.")
    parser.add_argument("--fail-on-invalid-motion", action="store_true", help="Raise an error when an episode is mostly static.")
    parser.add_argument("--command-policy", choices=["heuristic", "lane_follow"], default="heuristic")
    parser.add_argument("--target-point-distance-m", type=float, default=12.0)
    parser.add_argument("--next-target-point-distance-m", type=float, default=24.0)
    parser.add_argument("--num-route-points", type=int, default=20)
    parser.add_argument("--route-step-m", type=float, default=2.0)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--lidar-format", choices=["npz", "laz", "both"], default="npz")
    parser.add_argument("--min-x", type=float, default=-32.0)
    parser.add_argument("--max-x", type=float, default=32.0)
    parser.add_argument("--min-y", type=float, default=-32.0)
    parser.add_argument("--max-y", type=float, default=32.0)
    parser.add_argument("--min-height-lidar", type=float, default=-100.0)
    parser.add_argument("--max-height-lidar", type=float, default=100.0)
    parser.add_argument("--lidar-split-height", type=float, default=0.2)
    parser.add_argument("--pixels-per-meter", type=float, default=4.0)
    parser.add_argument("--hist-max-per-pixel", type=float, default=5.0)
    parser.add_argument("--report-every-frames", type=int, default=120)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-rendering", action="store_true")
    return parser


def main() -> None:
    collect(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
