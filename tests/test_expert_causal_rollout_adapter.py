import math

import numpy as np
import torch

from teach2drive_adapter.expert_causal_vehicle_adapter import ExpertCausalResidual
from teach2drive_adapter.train_expert_causal_rollout_adapter import _rollout_features


def test_rollout_history_uses_static_prior_and_deployment_blend():
    base = np.asarray([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    prior = np.asarray([[0.2, 0.5, 0.0], [0.2, 0.5, 0.0]], dtype=np.float32)
    model = ExpertCausalResidual(input_dim=11, hidden_dim=4)
    with torch.no_grad():
        model.net[-1].bias[0] = math.atanh(0.5)
    features = _rollout_features(
        model=model,
        base=base,
        prior=prior,
        speed=np.zeros(2, dtype=np.float32),
        acceleration=np.zeros(2, dtype=np.float32),
        frame=np.asarray([0, 1], dtype=np.int64),
        episode_groups=[np.asarray([0, 1], dtype=np.int64)],
        time_constants=(0.1,),
        input_mean=np.zeros(11, dtype=np.float32),
        input_std=np.ones(11, dtype=np.float32),
        bounds=torch.tensor([0.1, 0.0], dtype=torch.float32),
        deployment_blend=0.25,
        device=torch.device("cpu"),
    )
    expected_applied_steer = 0.2 + 0.25 * 0.05
    expected_history = (1.0 - math.exp(-0.25 / 0.1)) * expected_applied_steer
    np.testing.assert_allclose(features[0, 5:8], base[0], atol=1e-7)
    np.testing.assert_allclose(features[0, 8:11], prior[0], atol=1e-7)
    np.testing.assert_allclose(features[1, 2], expected_history, atol=1e-6)
