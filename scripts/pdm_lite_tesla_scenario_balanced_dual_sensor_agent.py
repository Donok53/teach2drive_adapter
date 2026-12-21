#!/usr/bin/env python3
"""PDM-Lite Tesla collector with same-tick shifted/canonical RGB and LiDAR."""

from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import laspy
import numpy as np

from data_agent import DataAgent
import transfuser_utils as t_u


SHIFTED_CAMERA = [1.25, 0.0, 1.95]
SHIFTED_CAMERA_ROT = [0.0, 0.0, 0.0]
CANONICAL_CAMERA = [-1.5, 0.0, 2.0]
CANONICAL_CAMERA_ROT = [0.0, 0.0, 0.0]
SHIFTED_LIDAR = [0.2, 0.0, 2.35]
SHIFTED_LIDAR_ROT = [0.0, 0.0, -90.0]
CANONICAL_LIDAR = [0.0, 0.0, 2.5]
CANONICAL_LIDAR_ROT = [0.0, 0.0, -90.0]


def get_entry_point():
    return "PdmLiteTeslaScenarioBalancedDualSensorAgent"


def _rgb_sensor(sensor_id, pos, rot, config):
    return {
        "type": "sensor.camera.rgb",
        "x": pos[0], "y": pos[1], "z": pos[2],
        "roll": rot[0], "pitch": rot[1], "yaw": rot[2],
        "width": config.camera_width,
        "height": config.camera_height,
        "fov": config.camera_fov,
        "id": sensor_id,
    }


def _lidar_sensor(sensor_id, pos, rot, config):
    return {
        "type": "sensor.lidar.ray_cast",
        "x": pos[0], "y": pos[1], "z": pos[2],
        "roll": rot[0], "pitch": rot[1], "yaw": rot[2],
        "rotation_frequency": config.lidar_rotation_frequency,
        "points_per_second": config.lidar_points_per_second,
        "id": sensor_id,
    }


def _align_previous(points, previous_transform, current_transform):
    current_location = current_transform.location
    previous_location = previous_transform.location
    translation = np.array([
        current_location.x - previous_location.x,
        current_location.y - previous_location.y,
        current_location.z - previous_location.z,
    ])
    rotation = np.deg2rad(t_u.normalize_angle_degree(
        current_transform.rotation.yaw - previous_transform.rotation.yaw
    ))
    orientation = np.deg2rad(current_transform.rotation.yaw)
    matrix = np.array([
        [np.cos(orientation), -np.sin(orientation), 0.0],
        [np.sin(orientation), np.cos(orientation), 0.0],
        [0.0, 0.0, 1.0],
    ])
    return t_u.algin_lidar(points, matrix.T @ translation, rotation)


def _write_laz(path, points, config):
    header = laspy.LasHeader(point_format=config.point_format)
    header.offsets = np.min(points, axis=0)
    header.scales = np.array([config.point_precision] * 3)
    with laspy.open(path, mode="w", header=header) as writer:
        record = laspy.ScaleAwarePointRecord.zeros(points.shape[0], header=header)
        record.x = points[:, 0]
        record.y = points[:, 1]
        record.z = points[:, 2]
        writer.write_points(record)


class PdmLiteTeslaScenarioBalancedDualSensorAgent(DataAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index, traffic_manager=traffic_manager)

        # Preserve the original paired 3-hour deployment inputs as primaries.
        self.config.camera_pos = list(SHIFTED_CAMERA)
        self.config.camera_rot_0 = list(SHIFTED_CAMERA_ROT)
        self.config.lidar_pos = list(SHIFTED_LIDAR)
        self.config.lidar_rot = list(SHIFTED_LIDAR_ROT)

        self._last_lidar_canonical = None
        self._last_lidar_canonical_transform = None
        if self.save_path is not None and self.datagen:
            (self.save_path / "rgb_canonical").mkdir(parents=True, exist_ok=True)
            (self.save_path / "lidar_canonical").mkdir(parents=True, exist_ok=True)
            manifest = {
                "schema": "tesla_scenario_balanced_paired_rgb_lidar_v1",
                "ego_vehicle_model": "vehicle.tesla.model3",
                "streams": {
                    "rgb": {"role": "shifted", "position": SHIFTED_CAMERA,
                            "rotation": SHIFTED_CAMERA_ROT},
                    "rgb_canonical": {"role": "canonical", "position": CANONICAL_CAMERA,
                                      "rotation": CANONICAL_CAMERA_ROT},
                    "lidar": {"role": "shifted", "position": SHIFTED_LIDAR,
                              "rotation": SHIFTED_LIDAR_ROT},
                    "lidar_canonical": {"role": "canonical", "position": CANONICAL_LIDAR,
                                        "rotation": CANONICAL_LIDAR_ROT},
                },
            }
            (self.save_path / "paired_sensor_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

    def sensors(self):
        sensors = super().sensors()
        if self.save_path is not None and (self.datagen or self.tmp_visu):
            sensors.append(_rgb_sensor(
                "rgb_canonical", CANONICAL_CAMERA, CANONICAL_CAMERA_ROT, self.config
            ))
        sensors.append(_lidar_sensor(
            "lidar_canonical", CANONICAL_LIDAR, CANONICAL_LIDAR_ROT, self.config
        ))
        return sensors

    def run_step(self, input_data, timestamp, sensors=None, plant=False):
        canonical_config = SimpleNamespace(
            lidar_pos=CANONICAL_LIDAR, lidar_rot=CANONICAL_LIDAR_ROT
        )
        input_data["lidar_canonical"] = t_u.lidar_to_ego_coordinate(
            canonical_config, input_data["lidar_canonical"]
        )
        result = super().run_step(input_data, timestamp, sensors=sensors, plant=plant)
        self._last_lidar_canonical = input_data["lidar_canonical"]
        self._last_lidar_canonical_transform = self._vehicle.get_transform()
        return result

    def tick(self, input_data):
        result = super().tick(input_data)
        current = input_data["lidar_canonical"]
        if self._last_lidar_canonical is not None:
            previous = _align_previous(
                self._last_lidar_canonical,
                self._last_lidar_canonical_transform,
                self._vehicle.get_transform(),
            )
            canonical_360 = np.concatenate((current, previous), axis=0)
        else:
            canonical_360 = current
        result["lidar_canonical"] = canonical_360
        if self.save_path is not None and (self.datagen or self.tmp_visu):
            result["rgb_canonical"] = input_data["rgb_canonical"][1][:, :, :3]
        return result

    def save_sensors(self, tick_data):
        super().save_sensors(tick_data)
        frame = self.step // self.config.data_save_freq
        cv2.imwrite(
            str(self.save_path / "rgb_canonical" / f"{frame:04}.jpg"),
            tick_data["rgb_canonical"],
        )
        _write_laz(
            self.save_path / "lidar_canonical" / f"{frame:04}.laz",
            tick_data["lidar_canonical"],
            self.config,
        )
