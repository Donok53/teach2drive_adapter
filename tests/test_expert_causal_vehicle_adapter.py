import numpy as np
import torch

from teach2drive_adapter.expert_causal_vehicle_adapter import CausalControlSummary, compose_expert_action
from teach2drive_adapter.train_expert_causal_vehicle_adapter import LateralPIDSpec, _runtime_lateral_pid


def test_control_summary_is_sample_rate_invariant_for_constant_input():
    a = CausalControlSummary((0.1, 0.5, 1.0))
    b = CausalControlSummary((0.1, 0.5, 1.0))
    control = np.asarray([0.2, 0.7, 0.0], dtype=np.float32)
    for _ in range(4):
        a.update(control, 0.25)
    for _ in range(20):
        b.update(control, 0.05)
    np.testing.assert_allclose(a.features(), b.features(), atol=1e-6)


def test_runtime_pid_uses_tfpp_checkpoint_lookahead_not_last_point():
    checkpoints = np.zeros((1, 10, 2), dtype=np.float32)
    checkpoints[0, :, 0] = np.arange(1, 11)
    checkpoints[0, -1, 1] = 10.0
    steer = _runtime_lateral_pid(
        checkpoints.reshape(1, -1),
        np.zeros((1, 20), dtype=np.float32),
        np.zeros(1, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        LateralPIDSpec(),
    )
    assert abs(float(steer[0])) < 1e-6


def test_zero_throttle_bound_preserves_prior_throttle():
    action = compose_expert_action(
        torch.tensor([[4.0, 4.0]]),
        torch.tensor([[0.1, 0.4, 0.0]]),
        torch.tensor([0.0]),
        torch.tensor([0.06, 0.0]),
    )
    assert float(action[0, 1]) == float(torch.tensor(0.4))


def test_history_can_be_committed_after_composite_action_is_known():
    summary = CausalControlSummary((0.1, 0.5))
    actual = np.asarray([0.2, 0.6, 0.0], dtype=np.float32)
    summary.update(actual, 0.05)
    expected = np.concatenate([
        actual * (1.0 - np.exp(-0.05 / 0.1)),
        actual * (1.0 - np.exp(-0.05 / 0.5)),
    ])
    np.testing.assert_allclose(summary.features(), expected, atol=1e-6)
