#!/usr/bin/env python3
"""Bench2Drive wrapper for the disentangled Sensor+Post+Vehicle ensemble."""

from __future__ import annotations

from tfpp_ensemble_disentangled_sensor_feature_vehicle_agent import (
    EnsembleDisentangledSensorFeatureAgent,
)


def get_entry_point() -> str:
    return "EnsembleDisentangledSensorFeatureVehicleBench2DriveAgent"


class EnsembleDisentangledSensorFeatureVehicleBench2DriveAgent(
    EnsembleDisentangledSensorFeatureAgent
):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        config_parts = path_to_conf_file.split("+")
        config_path = config_parts[0]
        if len(config_parts) > 1 and route_index is None:
            route_index = config_parts[-1]
        return super().setup(
            config_path,
            route_index=route_index,
            traffic_manager=traffic_manager,
        )
