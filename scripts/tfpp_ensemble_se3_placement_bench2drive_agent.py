#!/usr/bin/env python3
"""Bench2Drive wrapper for the pre/pre+post SE(3) placement ensemble."""

from __future__ import annotations

from tfpp_ensemble_se3_placement_sensor_rig_agent import (
    EnsembleSE3PlacementSensorRigAgent,
)


def get_entry_point() -> str:
    return "EnsembleSE3PlacementBench2DriveAgent"


class EnsembleSE3PlacementBench2DriveAgent(EnsembleSE3PlacementSensorRigAgent):
    """Forward B2D's save name without corrupting the TF++ config path."""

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
