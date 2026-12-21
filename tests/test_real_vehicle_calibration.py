import json

import numpy as np

from teach2drive_adapter.real_vehicle_calibration import build_calibration_schedules


def test_build_calibration_schedules_replays_history_and_local_variants(tmp_path):
    trace = tmp_path / "trace.jsonl"
    rows = []
    for step in range(8):
        rows.append({
            "step": step,
            "speed": 2.0 + 0.1 * step,
            "yaw_rate": 0.01 * step,
            "base_steer": 0.1,
            "base_throttle": 0.5,
            "base_brake": 0.0,
        })
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    schedules = build_calibration_schedules(
        [trace], history_ticks=3, horizon_ticks=4, stride=10, anchor_limit=1,
    )

    assert len(schedules) == 5
    assert schedules[0].history_control.shape == (3, 3)
    assert schedules[0].applied_control.shape == (4, 3)
    assert np.allclose(schedules[0].applied_control[:, 0], 0.1)
    assert np.allclose(schedules[1].applied_control[:, 0], 0.14)
    assert np.allclose(schedules[2].applied_control[:, 0], 0.06)
    assert np.allclose(schedules[3].applied_control[:, 1], 0.58)
    assert np.allclose(schedules[4].applied_control[:, 1], 0.42)


def test_throttle_perturbation_never_overrides_brake(tmp_path):
    trace = tmp_path / "trace.jsonl"
    rows = [
        {
            "step": step, "speed": 1.0, "yaw_rate": 0.0,
            "base_steer": 0.0, "base_throttle": 0.0, "base_brake": 1.0,
        }
        for step in range(5)
    ]
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    schedules = build_calibration_schedules(
        [trace], history_ticks=2, horizon_ticks=2, stride=10, anchor_limit=1,
        variants=("throttle_plus",),
    )
    assert np.all(schedules[0].applied_control[:, 1] == 0.0)
    assert np.all(schedules[0].applied_control[:, 2] == 1.0)
