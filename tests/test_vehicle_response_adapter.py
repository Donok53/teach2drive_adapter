import json

import numpy as np
import pytest

from teach2drive_adapter.vehicle_response_adapter import VehicleResponseAdapter
from teach2drive_adapter.fit_natural_auto_response_adapter import _straight_joint_table
from teach2drive_adapter.fit_vehicle_response_adapter import (
    _fill_unobservable_low_speed_steer_map,
    _inverse_map,
    _monotonic_inverse_map,
    _preserve_longitudinal_actuator_class,
)


def test_vehicle_response_adapter_interpolates_and_preserves_action_sign(tmp_path):
    path = tmp_path / "adapter.json"
    path.write_text(json.dumps({
        "speeds": [0.0, 10.0],
        "steer_actions": [-1.0, 0.0, 1.0],
        "steer_map": [[-0.5, 0.0, 0.5], [-0.8, 0.0, 0.8]],
        "longitudinal_actions": [-1.0, 0.0, 1.0],
        "longitudinal_map": [[-0.7, 0.0, 0.4], [-0.9, 0.0, 0.6]],
        "metadata": {},
    }))
    adapter = VehicleResponseAdapter.load(path)
    assert np.isclose(adapter.steer(5.0, 1.0), 0.65)
    assert np.isclose(adapter.steer(5.0, -1.0), -0.65)
    throttle, brake = adapter.longitudinal(5.0, 1.0, 0.0)
    assert np.isclose(throttle, 0.5)
    assert brake == 0.0
    throttle, brake = adapter.longitudinal(5.0, 0.0, 1.0)
    assert throttle == 0.0
    assert np.isclose(brake, 0.8)


def test_fit_can_preserve_longitudinal_actuator_class():
    actions = np.asarray([-1.0, 0.0, 0.5, 1.0])
    source = np.asarray([[-4.0, -1.0, 0.0, 1.0]])
    target = np.asarray([[-5.0, 0.0, 1.0, 2.0]])
    mapped = _inverse_map(actions, source, actions, target)
    mapped = _preserve_longitudinal_actuator_class(actions, mapped)
    non_braking = actions >= 0.0
    assert np.all(mapped[:, non_braking] >= 0.0)
    assert mapped[0, 0] == -1.0


def test_fit_uses_first_observable_curvature_map_at_low_speed():
    speeds = np.asarray([0.0, 1.0, 2.0, 3.0])
    mapped = np.asarray([
        [-1.0, 0.0, 1.0],
        [-0.9, 0.0, 0.9],
        [-0.7, 0.0, 0.7],
        [-0.8, 0.0, 0.8],
    ])
    result = _fill_unobservable_low_speed_steer_map(speeds, mapped, 2.0)
    assert np.allclose(result[0], mapped[2])
    assert np.allclose(result[1], mapped[2])
    assert np.allclose(result[2:], mapped[2:])


def test_vehicle_response_adapter_interpolates_joint_launch_map(tmp_path):
    path = tmp_path / "joint.json"
    path.write_text(json.dumps({
        "speeds": [0.0, 10.0],
        "steer_actions": [-1.0, 0.0, 1.0],
        "steer_map": [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]],
        "longitudinal_actions": [0.0, 1.0],
        "longitudinal_map": [[0.0, 1.0], [0.0, 1.0]],
        "launch_steer_actions": [-1.0, 0.0, 1.0],
        "launch_longitudinal_actions": [0.0, 1.0],
        "launch_steer_map": [[-0.5, 0.0, 0.5], [-0.8, 0.0, 0.8]],
        "launch_longitudinal_map": [[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]],
        "metadata": {},
    }))
    adapter = VehicleResponseAdapter.load(path)
    assert adapter.has_joint_launch_map
    steer, throttle = adapter.joint_launch(0.5, 0.5)
    assert np.isclose(steer, 0.325)
    assert np.isclose(throttle, 0.5)


def test_monotonic_inverse_uses_right_edge_of_dead_zone():
    source_actions = np.asarray([0.0, 0.5, 1.0])
    source_response = np.asarray([[0.0, 0.0, 0.5]])
    target_actions = np.asarray([0.0, 0.5, 0.6, 0.7, 1.0])
    target_response = np.asarray([[0.0, 0.0, 0.0, 1.0, 2.0]])
    mapped = _monotonic_inverse_map(
        source_actions, source_response, target_actions, target_response,
    )
    assert np.isclose(mapped[0, 0], 0.0)
    assert np.isclose(mapped[0, 1], 0.5)
    assert np.isclose(mapped[0, 2], 0.65)


def test_natural_auto_longitudinal_table_uses_zero_steer_only():
    payload = {
        "metadata": {"vehicle": "test"},
        "trials": [
            {
                "mode": "joint", "initial_speed": speed, "action": action,
                "steer_action": steer, "final_speed": value,
            }
            for speed in (0.0, 1.0)
            for steer, offset in ((-0.8, -10.0), (0.0, 0.0), (0.8, 10.0))
            for action, value in ((0.0, speed), (1.0, speed + 1.0 + offset))
        ],
    }
    speeds, actions, values = _straight_joint_table(payload, "final_speed")
    assert np.allclose(speeds, [0.0, 1.0])
    assert np.allclose(actions, [0.0, 1.0])
    assert np.allclose(values, [[0.0, 1.0], [1.0, 2.0]])



def test_vehicle_response_adapter_rejects_mismatched_joint_launch_axes(tmp_path):
    path = tmp_path / "invalid_joint.json"
    path.write_text(json.dumps({
        "speeds": [0.0],
        "steer_actions": [-1.0, 0.0, 1.0],
        "steer_map": [[-1.0, 0.0, 1.0]],
        "longitudinal_actions": [0.0, 1.0],
        "longitudinal_map": [[0.0, 1.0]],
        "launch_steer_actions": [-1.0, 0.0, 1.0],
        "launch_longitudinal_actions": [0.0, 1.0],
        "launch_steer_map": [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]],
        "launch_longitudinal_map": [[0.1, 0.1], [0.9, 0.9]],
        "metadata": {},
    }))
    with pytest.raises(ValueError, match="launch_longitudinal_map shape"):
        VehicleResponseAdapter.load(path)
