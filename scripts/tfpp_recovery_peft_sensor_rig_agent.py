#!/usr/bin/env python3
"""Sensor-only recovery candidate: left shields, right creep, parking speed."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from tfpp_predicted_box_preturn_peft_sensor_rig_agent import (  # noqa: E402
    PredictedBoxPreturnPeftSensorRigAgent,
)


def get_entry_point() -> str:
    return "RecoveryPeftSensorRigAgent"


class RecoveryPeftSensorRigAgent(PredictedBoxPreturnPeftSensorRigAgent):
    """Enable the narrowly latched ParkingExit speed recovery."""

    enable_parking_exit_speed_recovery = True
    parking_exit_speed_scale = 1.60
    parking_exit_speed_cap_mps = 14.0
