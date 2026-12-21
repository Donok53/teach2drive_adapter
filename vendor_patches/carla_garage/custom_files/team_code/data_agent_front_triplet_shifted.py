"""
CARLA Garage data agent for PDM-Lite route collection with the target rig.

This keeps the CARLA Garage expert, labels, route evaluator, and save cadence,
but changes only the ego sensor rig to the Teach2Drive front_triplet_shifted
profile.  The primary front camera is also mirrored to the usual rgb/ folder so
existing CARLA Garage tooling can still read the dataset.
"""

import json
import os

import cv2

from data_agent import DataAgent


PROFILE_NAME = "front_triplet_shifted"
EXPECTED_EGO = "vehicle.tesla.model3"

SHIFTED_FRONT = {
    "x": 1.25,
    "y": 0.0,
    "z": 1.95,
    "roll": 0.0,
    "pitch": 0.0,
    "yaw": 0.0,
}
SHIFTED_LEFT = {
    "x": 1.20,
    "y": -0.38,
    "z": 1.95,
    "roll": 0.0,
    "pitch": 0.0,
    "yaw": -12.0,
}
SHIFTED_RIGHT = {
    "x": 1.20,
    "y": 0.38,
    "z": 1.95,
    "roll": 0.0,
    "pitch": 0.0,
    "yaw": 12.0,
}
SHIFTED_LIDAR = {
    "x": 0.20,
    "y": 0.0,
    "z": 2.35,
    "roll": 0.0,
    "pitch": 0.0,
    "yaw": -90.0,
}


def get_entry_point():
    return "DataAgentFrontTripletShifted"


def _camera_sensor(spec, sensor_id, width, height, fov):
    return {
        "type": "sensor.camera.rgb",
        "x": spec["x"],
        "y": spec["y"],
        "z": spec["z"],
        "roll": spec["roll"],
        "pitch": spec["pitch"],
        "yaw": spec["yaw"],
        "width": width,
        "height": height,
        "fov": fov,
        "id": sensor_id,
    }


class DataAgentFrontTripletShifted(DataAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index, traffic_manager=traffic_manager)

        ego_model = os.environ.get("EGO_VEHICLE_MODEL", "")
        if ego_model and ego_model != EXPECTED_EGO:
            raise RuntimeError(
                f"{PROFILE_NAME} collection requires EGO_VEHICLE_MODEL={EXPECTED_EGO}, "
                f"got {ego_model!r}"
            )

        self.sensor_profile_name = PROFILE_NAME
        self._apply_shifted_rig()
        self._prepare_shifted_dirs()
        self._write_shifted_manifest()

    def _apply_shifted_rig(self):
        self.config.camera_pos = [
            SHIFTED_FRONT["x"],
            SHIFTED_FRONT["y"],
            SHIFTED_FRONT["z"],
        ]
        self.config.camera_rot_0 = [
            SHIFTED_FRONT["roll"],
            SHIFTED_FRONT["pitch"],
            SHIFTED_FRONT["yaw"],
        ]
        self.config.lidar_pos = [
            SHIFTED_LIDAR["x"],
            SHIFTED_LIDAR["y"],
            SHIFTED_LIDAR["z"],
        ]
        self.config.lidar_rot = [
            SHIFTED_LIDAR["roll"],
            SHIFTED_LIDAR["pitch"],
            SHIFTED_LIDAR["yaw"],
        ]

    def _prepare_shifted_dirs(self):
        if self.save_path is None or not self.datagen:
            return
        for name in ("rgb_left", "rgb_front", "rgb_right"):
            (self.save_path / name).mkdir(parents=True, exist_ok=True)

    def _write_shifted_manifest(self):
        if self.save_path is None or not self.datagen:
            return
        payload = {
            "sensor_profile": PROFILE_NAME,
            "ego_vehicle_model": EXPECTED_EGO,
            "primary_profile": PROFILE_NAME,
            "primary_camera": "front",
            "save_layout": {
                "front_mirror_for_carla_garage": "rgb/",
                "profile_cameras": {
                    "left": "rgb_left/",
                    "front": "rgb_front/",
                    "right": "rgb_right/",
                },
                "lidar": "lidar/",
            },
            "cameras": {
                "left": SHIFTED_LEFT,
                "front": SHIFTED_FRONT,
                "right": SHIFTED_RIGHT,
            },
            "lidar": SHIFTED_LIDAR,
        }
        path = self.save_path / f"{PROFILE_NAME}_sensor_profile.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def sensors(self):
        result = super().sensors()
        if self.save_path is not None and (self.datagen or self.tmp_visu):
            result.extend(
                [
                    _camera_sensor(
                        SHIFTED_LEFT,
                        "rgb_left",
                        self.config.camera_width,
                        self.config.camera_height,
                        self.config.camera_fov,
                    ),
                    _camera_sensor(
                        SHIFTED_RIGHT,
                        "rgb_right",
                        self.config.camera_width,
                        self.config.camera_height,
                        self.config.camera_fov,
                    ),
                ]
            )
        return result

    def tick(self, input_data):
        result = super().tick(input_data)
        if self.save_path is not None and (self.datagen or self.tmp_visu):
            if "rgb" in result and result["rgb"] is not None:
                result["rgb_front"] = result["rgb"]
            for side in ("left", "right"):
                sensor_id = f"rgb_{side}"
                if sensor_id in input_data:
                    result[sensor_id] = input_data[sensor_id][1][:, :, :3]
        return result

    def save_sensors(self, tick_data):
        super().save_sensors(tick_data)
        frame = self.step // self.config.data_save_freq

        front = tick_data.get("rgb_front")
        left = tick_data.get("rgb_left")
        right = tick_data.get("rgb_right")
        if front is not None:
            cv2.imwrite(str(self.save_path / "rgb_front" / f"{frame:04}.jpg"), front)
        if left is not None:
            cv2.imwrite(str(self.save_path / "rgb_left" / f"{frame:04}.jpg"), left)
        if right is not None:
            cv2.imwrite(str(self.save_path / "rgb_right" / f"{frame:04}.jpg"), right)
