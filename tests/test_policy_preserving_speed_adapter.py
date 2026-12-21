import torch

from teach2drive_adapter.train_transfuserpp_task_feature_adapter import (
    GatedOutputResidualHead,
    _capture_target_speed_input,
    _target_speed_input_dim,
    aggregate_target_speed_logits,
    tfpp_runtime_target_speed,
    tfpp_speed_correction_mask,
    tfpp_vehicle_hazard_lead_target,
)
from teach2drive_adapter.runtime_safety import (
    lidar_forward_safe_target_speed,
    update_hazard_stop_latch,
)


class _TinySpeedNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.target_speed_network = torch.nn.Sequential(
            torch.nn.Linear(7, 5), torch.nn.ReLU(), torch.nn.Linear(5, 3)
        )

    def forward(self, context):
        return self.target_speed_network(context)


def test_target_speed_context_capture_uses_exact_speed_head_input():
    net = _TinySpeedNet()
    captured, restore = _capture_target_speed_input(net)
    context = torch.randn(4, 7)
    try:
        _ = net(context)
        assert _target_speed_input_dim(net) == 7
        torch.testing.assert_close(captured["target_speed_input"], context)
    finally:
        restore()


def test_speed_residual_starts_as_exact_identity_and_never_changes_checkpoints():
    head = GatedOutputResidualHead(
        fused_channels=4,
        checkpoint_dim=6,
        speed_classes=3,
        hidden_dim=8,
        checkpoint_scale=0.0,
        speed_logit_scale=0.5,
        gate_bias=-3.0,
    )
    fused = torch.randn(2, 4, 3, 3)
    checkpoints = torch.randn(2, 3, 2)
    speed_logits = torch.randn(2, 3)

    adapted_checkpoints, adapted_logits, _ = head(fused, checkpoints, speed_logits)
    torch.testing.assert_close(adapted_checkpoints, checkpoints, rtol=0.0, atol=0.0)
    torch.testing.assert_close(adapted_logits, speed_logits, rtol=0.0, atol=0.0)

    with torch.no_grad():
        head.checkpoint_delta.bias.fill_(100.0)
        head.speed_delta.bias.fill_(100.0)
        head.gate.bias.fill_(100.0)
    adapted_checkpoints, adapted_logits, _ = head(fused, checkpoints, speed_logits)

    torch.testing.assert_close(adapted_checkpoints, checkpoints, rtol=0.0, atol=0.0)
    assert torch.max(torch.abs(adapted_logits - speed_logits)).item() <= 0.500001


def test_speed_residual_exposes_per_sample_gate_and_norm_for_sparse_training():
    head = GatedOutputResidualHead(
        fused_channels=4,
        checkpoint_dim=6,
        speed_classes=3,
        hidden_dim=8,
        checkpoint_scale=0.0,
        speed_logit_scale=0.5,
        gate_bias=-4.0,
    )
    _, _, stats = head(
        torch.randn(5, 4, 2, 2),
        torch.randn(5, 3, 2),
        torch.randn(5, 3),
    )

    assert stats["_output_residual_speed_gate_per_sample"].shape == (5,)
    assert stats["_output_residual_speed_norm_per_sample"].shape == (5,)
    assert torch.all(stats["_output_residual_speed_gate_per_sample"] < 0.02)


def test_post_ensemble_logits_match_tfpp_mean_probability_contract():
    member_logits = [
        torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]]),
        torch.tensor([[0.0, 2.0, -1.0], [2.0, 1.0, 0.0]]),
        torch.tensor([[1.0, 1.0, -2.0], [0.0, 2.0, 1.0]]),
    ]
    ensemble_log_probs = aggregate_target_speed_logits(member_logits)
    expected = torch.stack([torch.softmax(logits, dim=1) for logits in member_logits]).mean(dim=0)

    torch.testing.assert_close(torch.softmax(ensemble_log_probs, dim=1), expected)


def test_post_ensemble_residual_starts_as_exact_ensemble_identity():
    member_logits = [torch.randn(4, 3) for _ in range(3)]
    ensemble_log_probs = aggregate_target_speed_logits(member_logits)
    head = GatedOutputResidualHead(
        fused_channels=5,
        checkpoint_dim=6,
        speed_classes=3,
        hidden_dim=8,
        checkpoint_scale=0.0,
        speed_logit_scale=0.75,
        gate_bias=-3.0,
    )
    checkpoints = torch.randn(4, 3, 2)
    adapted_checkpoints, adapted_logits, _ = head(
        torch.randn(4, 5, 2, 2), checkpoints, ensemble_log_probs
    )

    torch.testing.assert_close(adapted_checkpoints, checkpoints, rtol=0.0, atol=0.0)
    torch.testing.assert_close(adapted_logits, ensemble_log_probs, rtol=0.0, atol=0.0)


def test_runtime_target_speed_matches_weighted_and_brake_threshold_contract():
    values = torch.tensor([0.0, 4.0, 8.0])
    probabilities = torch.tensor(
        [
            [0.91, 0.04, 0.05],
            [0.89, 0.05, 0.06],
        ]
    )
    logits = torch.log(probabilities)

    runtime = tfpp_runtime_target_speed(logits, values, brake_probability_threshold=0.9)

    torch.testing.assert_close(runtime[0], torch.tensor(0.0))
    torch.testing.assert_close(runtime[1], torch.tensor(0.68), atol=1e-6, rtol=0.0)


def test_runtime_scalar_correction_finds_errors_hidden_by_argmax_support():
    values = torch.tensor([0.0, 4.0, 8.0])
    # Argmax class zero is in the target support, but SensorAgent does not brake
    # because its probability is below the released 0.9 threshold.
    prior_logits = torch.log(torch.tensor([[0.80, 0.10, 0.10]]))
    target = torch.tensor([[1.0, 0.0, 0.0]])

    support_mask, _, _ = tfpp_speed_correction_mask(
        prior_logits,
        target,
        values,
        mode="support",
    )
    runtime_mask, prior_scalar, target_scalar = tfpp_speed_correction_mask(
        prior_logits,
        target,
        values,
        mode="runtime_scalar",
        runtime_scalar_threshold_mps=1.0,
    )

    torch.testing.assert_close(support_mask, torch.tensor([0.0]))
    torch.testing.assert_close(runtime_mask, torch.tensor([1.0]))
    torch.testing.assert_close(prior_scalar, torch.tensor([1.2]), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(target_scalar, torch.tensor([0.0]))


def test_runtime_hazard_over_corrects_only_hazardous_over_speed():
    values = torch.tensor([0.0, 4.0, 8.0])
    # Row 0: hazardous over-speed -> correct.
    # Row 1: same over-speed without a hazard -> preserve.
    # Row 2: hazardous under-speed -> preserve.
    prior = torch.log(
        torch.tensor(
            [
                [0.05, 0.10, 0.85],
                [0.05, 0.10, 0.85],
                [0.85, 0.10, 0.05],
            ]
        )
    )
    target = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    mask, prior_scalar, target_scalar = tfpp_speed_correction_mask(
        prior,
        target,
        values,
        mode="runtime_hazard_over",
        runtime_scalar_threshold_mps=2.0,
        hazard_mask=torch.tensor([1.0, 0.0, 1.0]),
    )

    torch.testing.assert_close(mask, torch.tensor([1.0, 0.0, 0.0]))
    assert prior_scalar[0] > target_scalar[0]
    assert prior_scalar[2] < target_scalar[2]


def test_runtime_hazard_over_requires_matching_hazard_mask():
    values = torch.tensor([0.0, 4.0])
    logits = torch.zeros(2, 2)
    target = torch.tensor([[1.0, 0.0], [1.0, 0.0]])

    try:
        tfpp_speed_correction_mask(
            logits,
            target,
            values,
            mode="runtime_hazard_over",
            hazard_mask=torch.tensor([1.0]),
        )
    except ValueError as exc:
        assert "hazard mask batch differs" in str(exc)
    else:
        raise AssertionError("mismatched hazard mask must be rejected")


def test_runtime_vehicle_hazard_band_excludes_standstill_and_cruising():
    values = torch.tensor([0.0, 1.0, 2.0, 4.0])
    prior = torch.log(
        torch.tensor(
            [
                [0.01, 0.98, 0.01, 0.00],  # 1.0 m/s: correct
                [0.98, 0.01, 0.01, 0.00],  # near standstill: preserve
                [0.01, 0.01, 0.01, 0.97],  # cruising: preserve
                [0.01, 0.98, 0.01, 0.00],  # no hazard: preserve
            ]
        ).clamp_min(1e-6)
    )
    target = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
    mask, _, _ = tfpp_speed_correction_mask(
        prior,
        target,
        values,
        mode="runtime_vehicle_hazard_band",
        runtime_scalar_threshold_mps=0.5,
        runtime_scalar_max_prior_mps=2.0,
        hazard_mask=torch.tensor([1.0, 1.0, 1.0, 0.0]),
    )
    torch.testing.assert_close(mask, torch.tensor([1.0, 0.0, 0.0, 0.0]))


def test_runtime_vehicle_hazard_over_includes_high_speed_approach():
    values = torch.tensor([0.0, 1.0, 2.0, 4.0])
    prior = torch.log(
        torch.tensor(
            [
                [0.01, 0.98, 0.01, 0.00],  # low-speed vehicle approach
                [0.01, 0.01, 0.01, 0.97],  # high-speed vehicle approach
                [0.01, 0.01, 0.01, 0.97],  # same error without vehicle hazard
                [0.98, 0.01, 0.01, 0.00],  # no over-speed error
            ]
        ).clamp_min(1e-6)
    )
    target = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
    mask, _, _ = tfpp_speed_correction_mask(
        prior,
        target,
        values,
        mode="runtime_vehicle_hazard_over",
        runtime_scalar_threshold_mps=0.5,
        runtime_scalar_max_prior_mps=2.0,
        hazard_mask=torch.tensor([1.0, 1.0, 0.0, 1.0]),
    )
    torch.testing.assert_close(mask, torch.tensor([1.0, 1.0, 0.0, 0.0]))


def test_vehicle_hazard_lead_target_brakes_only_dilated_rows():
    target = torch.tensor(
        [
            [0.0, 0.25, 0.75],
            [0.0, 1.0, 0.0],
            [0.1, 0.9, 0.0],
        ]
    )
    result = tfpp_vehicle_hazard_lead_target(
        target, torch.tensor([1.0, 0.0, 1.0])
    )
    torch.testing.assert_close(
        result,
        torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
            ]
        ),
    )


def test_hazard_stop_latch_requires_gate_and_meaningful_downward_residual():
    for gate, adapted in ((0.49, 2.0), (0.9, 9.7)):
        triggered, active, remaining = update_hazard_stop_latch(
            0,
            speed_gate=gate,
            base_target_speed_mps=10.0,
            adapted_target_speed_mps=adapted,
            ego_speed_mps=5.0,
            gate_threshold=0.5,
            min_speed_drop_mps=0.5,
            min_ego_speed_mps=1.0,
            hold_frames=40,
        )
        assert (triggered, active, remaining) == (False, False, 0)


def test_hazard_stop_latch_holds_then_releases_without_new_trigger():
    triggered, active, remaining = update_hazard_stop_latch(
        0,
        speed_gate=0.8,
        base_target_speed_mps=10.0,
        adapted_target_speed_mps=4.0,
        ego_speed_mps=5.0,
        gate_threshold=0.5,
        min_speed_drop_mps=0.5,
        min_ego_speed_mps=1.0,
        hold_frames=3,
    )
    assert (triggered, active, remaining) == (True, True, 2)

    states = []
    for _ in range(3):
        triggered, active, remaining = update_hazard_stop_latch(
            remaining,
            speed_gate=0.0,
            base_target_speed_mps=10.0,
            adapted_target_speed_mps=10.0,
            ego_speed_mps=0.0,
            gate_threshold=0.5,
            min_speed_drop_mps=0.5,
            min_ego_speed_mps=1.0,
            hold_frames=3,
        )
        states.append((triggered, active, remaining))
    assert states == [
        (False, True, 1),
        (False, True, 0),
        (False, False, 0),
    ]


def test_hazard_stop_latch_does_not_refresh_while_vehicle_is_stopped():
    triggered, active, remaining = update_hazard_stop_latch(
        1,
        speed_gate=0.9,
        base_target_speed_mps=10.0,
        adapted_target_speed_mps=0.0,
        ego_speed_mps=0.0,
        gate_threshold=0.5,
        min_speed_drop_mps=0.5,
        min_ego_speed_mps=1.0,
        hold_frames=40,
    )
    assert (triggered, active, remaining) == (False, True, 0)


def test_lidar_forward_safety_is_exact_identity_without_cluster():
    points = torch.tensor(
        [
            [8.0, 2.0, 1.0],
            [9.0, 0.0, 0.1],
            [10.0, 0.0, 1.0],
        ]
    ).numpy()
    target, nearest, count, active = lidar_forward_safe_target_speed(
        points,
        base_target_speed_mps=10.0,
        ego_speed_mps=8.0,
        x_min_m=2.4,
        x_max_m=20.0,
        y_half_width_m=1.1,
        z_min_m=0.5,
        z_max_m=1.8,
        min_cluster_points=3,
        cluster_depth_m=0.8,
        standstill_buffer_m=1.0,
        reaction_time_s=0.3,
        comfortable_decel_mps2=4.5,
        min_speed_drop_mps=0.5,
    )
    assert (target, nearest, count, active) == (10.0, None, 1, False)


def test_lidar_forward_safety_bounds_speed_for_compact_obstacle_cluster():
    points = torch.tensor(
        [
            [8.00, -0.2, 0.8],
            [8.05, 0.1, 1.0],
            [8.10, 0.2, 1.2],
            [8.15, -0.1, 1.4],
            [8.20, 0.0, 0.9],
            [8.25, 0.3, 1.1],
        ]
    ).numpy()
    target, nearest, count, active = lidar_forward_safe_target_speed(
        points,
        base_target_speed_mps=10.0,
        ego_speed_mps=8.0,
        x_min_m=2.4,
        x_max_m=20.0,
        y_half_width_m=1.1,
        z_min_m=0.5,
        z_max_m=1.8,
        min_cluster_points=6,
        cluster_depth_m=0.8,
        standstill_buffer_m=1.0,
        reaction_time_s=0.3,
        comfortable_decel_mps2=4.5,
        min_speed_drop_mps=0.5,
    )
    assert active
    assert count == 6
    assert 8.0 < nearest < 8.3
    assert 4.0 < target < 5.0
