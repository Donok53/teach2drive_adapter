import json

import numpy as np
import pytest

pytest.importorskip("torch")

from teach2drive_adapter.train_paired_vehicle_dynamics import (
    PairedDynamicsSpec,
    VehicleHorizonDynamics,
    build_horizon_examples,
)


def test_build_horizon_examples_uses_past_and_future_controls(tmp_path):
    ticks = 12
    state = np.stack((np.arange(ticks), np.arange(ticks) * 0.1), axis=1).astype(np.float32)
    control = np.stack((np.arange(ticks) * 0.01, np.ones(ticks), np.zeros(ticks)), axis=1).astype(np.float32)
    path = tmp_path / "dynamics.npz"
    np.savez_compressed(
        path,
        state=state,
        control=control,
        next_state=np.roll(state, -1, axis=0),
        episode=np.zeros(ticks, dtype=np.int32),
        step=np.arange(ticks, dtype=np.int32),
        gear=np.ones(ticks, dtype=np.int8),
        metadata=np.asarray(json.dumps({"vehicle": "test"})),
    )
    spec = PairedDynamicsSpec(history=2, horizon=3, hidden_dim=16)
    features, targets, groups, output_names = build_horizon_examples(path, spec)
    assert features.shape == (9, 2 + 2 * 3 + 3 * 3)
    assert targets.shape == (9, 2)
    assert np.all(groups == 0)
    assert output_names == ("speed_delta", "yaw_rate")
    assert np.isclose(targets[0, 0], 3.0)
    assert np.allclose(features[0, 2:2 + 2 * 3], 0.0)
    assert VehicleHorizonDynamics(features.shape[1], 16).net[-1].out_features == 2


def test_build_horizon_examples_adds_body_frame_pose_targets(tmp_path):
    ticks = 12
    state = np.stack((np.full(ticks, 4.0), np.zeros(ticks)), axis=1).astype(np.float32)
    pose = np.stack((np.zeros(ticks), np.arange(ticks), np.full(ticks, np.pi / 2)), axis=1).astype(np.float32)
    control = np.zeros((ticks, 3), dtype=np.float32)
    path = tmp_path / "pose_dynamics.npz"
    np.savez_compressed(
        path,
        state=state,
        pose=pose,
        control=control,
        next_state=np.roll(state, -1, axis=0),
        next_pose=np.roll(pose, -1, axis=0),
        episode=np.zeros(ticks, dtype=np.int32),
        step=np.arange(ticks, dtype=np.int32),
        gear=np.ones(ticks, dtype=np.int8),
    )
    features, targets, _, output_names = build_horizon_examples(
        path, PairedDynamicsSpec(history=2, horizon=3, hidden_dim=16),
    )
    assert features.shape[0] == 9
    assert targets.shape == (9, 5)
    assert output_names == (
        "forward_displacement", "lateral_displacement", "delta_yaw", "speed_delta", "yaw_rate",
    )
    assert np.isclose(targets[0, 0], 3.0, atol=1e-5)
    assert np.isclose(targets[0, 1], 0.0, atol=1e-5)
