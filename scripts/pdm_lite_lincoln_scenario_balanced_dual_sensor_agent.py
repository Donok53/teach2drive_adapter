#!/usr/bin/env python3
"""PDM-Lite Lincoln collector with same-tick shifted/canonical RGB and LiDAR."""

from __future__ import annotations

import json

from pdm_lite_tesla_scenario_balanced_dual_sensor_agent import (
    PdmLiteTeslaScenarioBalancedDualSensorAgent,
)


def get_entry_point():
    return "PdmLiteLincolnScenarioBalancedDualSensorAgent"


class PdmLiteLincolnScenarioBalancedDualSensorAgent(
    PdmLiteTeslaScenarioBalancedDualSensorAgent
):
    """Reuse the proven dual-rig collector while recording the Lincoln contract."""

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index, traffic_manager=traffic_manager)
        if self.save_path is not None and self.datagen:
            manifest_path = self.save_path / "paired_sensor_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["schema"] = "lincoln_scenario_balanced_paired_rgb_lidar_v1"
            manifest["ego_vehicle_model"] = "vehicle.lincoln.mkz_2020"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
