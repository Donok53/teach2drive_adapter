from collections import deque

import numpy as np
import torch

from teach2drive_adapter.causal_vehicle_adapter import CausalVehicleAdapter, CausalVehicleResidual, compose_action


def test_zero_initialized_model_exactly_preserves_prior():
    model = CausalVehicleResidual(12, hidden_dim=8)
    raw = model(torch.randn(4, 12))
    prior = torch.tensor([
        [0.2, 0.4, 0.0],
        [-0.3, 0.7, 0.0],
        [0.1, 0.0, 1.0],
        [0.0, 0.0, 0.0],
    ])
    action = compose_action(raw, prior, prior[:, 2], torch.tensor([0.1, 0.2]))
    assert torch.equal(action, prior)


def test_composed_action_is_bounded_and_preserves_brake_class():
    raw = torch.tensor([[100.0, 100.0], [-100.0, -100.0], [0.0, 100.0]])
    prior = torch.tensor([[0.95, 0.95, 0.0], [-0.95, 0.05, 0.0], [0.2, 0.0, 1.0]])
    action = compose_action(raw, prior, prior[:, 2], torch.tensor([0.1, 0.2]))
    assert np.all(action[:, 0].numpy() <= 1.0)
    assert np.all(action[:, 0].numpy() >= -1.0)
    assert np.all(action[:, 1].numpy() <= 1.0)
    assert np.all(action[:, 1].numpy() >= 0.0)
    assert action[2, 1] == 0.0
    assert action[2, 2] == 1.0


def test_zero_length_state_history_has_a_valid_runtime_feature_vector():
    adapter = CausalVehicleAdapter.__new__(CausalVehicleAdapter)
    adapter.state_history = deque(maxlen=0)
    adapter.control_history = deque(
        (np.zeros(3, dtype=np.float32) for _ in range(12)),
        maxlen=12,
    )
    raw = adapter._raw_features(
        np.zeros(4, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
    )
    assert raw.shape == (46,)
