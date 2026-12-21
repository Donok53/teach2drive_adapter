#!/usr/bin/env python3
"""Policy-preserving adapter with left shields and one-shot pre-turn wait."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from tfpp_predicted_box_safety_peft_sensor_rig_agent import (  # noqa: E402
    PredictedBoxSafetyPeftSensorRigAgent,
)


def get_entry_point() -> str:
    return "PredictedBoxPreturnPeftSensorRigAgent"


class PredictedBoxPreturnPeftSensorRigAgent(PredictedBoxSafetyPeftSensorRigAgent):
    """Enable one-shot creep after TF++ stops before a commanded right turn."""

    enable_right_preturn_safety = True
    right_preturn_creep_speed_mps = 2.0
