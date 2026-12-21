#!/usr/bin/env python3
"""Bench2Drive wrapper for an unmodified TFv5 policy with a selected sensor rig."""

from __future__ import annotations

from tfpp_sensor_rig_agent import SensorRigAgent


def get_entry_point() -> str:
    return "SensorRigBench2DriveAgent"


class SensorRigBench2DriveAgent(SensorRigAgent):
    """Preserve native TFv5 inference while forwarding B2D route metadata."""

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
