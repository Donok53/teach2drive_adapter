#!/usr/bin/env python3
"""Bench2Drive wrapper for the checkpoint-specific TF++ SE(3) ensemble."""

from __future__ import annotations

from tfpp_ensemble_spatial_calibration_sensor_rig_agent import (
    EnsembleSpatialCalibrationSensorRigAgent,
)


def get_entry_point() -> str:
    return "EnsembleSpatialCalibrationBench2DriveAgent"


class EnsembleSpatialCalibrationBench2DriveAgent(
    EnsembleSpatialCalibrationSensorRigAgent
):
    """Preserve the adapted policy while forwarding Bench2Drive's save name."""

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        config_path = path_to_conf_file
        if "+" in path_to_conf_file:
            config_path, bench2drive_save_name = path_to_conf_file.split("+", 1)
            route_index = route_index or bench2drive_save_name
        return super().setup(
            config_path,
            route_index=route_index,
            traffic_manager=traffic_manager,
        )
