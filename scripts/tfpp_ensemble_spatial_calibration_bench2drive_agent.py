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
        # Bench2Drive mutates args.agent_config in place for every route, so a
        # resumed/multi-route process produces ``config+old+...+current``.
        # The first element is always the TF++ config and the last element is
        # always the current route's save name.  Keeping the middle elements
        # would make the metric directory grow until it exceeds NAME_MAX.
        config_parts = path_to_conf_file.split("+")
        config_path = config_parts[0]
        if len(config_parts) > 1 and route_index is None:
            route_index = config_parts[-1]
        return super().setup(
            config_path,
            route_index=route_index,
            traffic_manager=traffic_manager,
        )
