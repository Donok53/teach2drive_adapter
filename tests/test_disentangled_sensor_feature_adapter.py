from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from teach2drive_adapter.disentangled_sensor_feature_adapter import (
    FeatureOnlyPostAdapter,
    LidarDistributionAdapter,
    MultiStageDisentangledSensorAdapter,
    install_sensor_feature_adapters,
    restore_sensor_feature_adapters,
)


CAMERA_SHIFTED = [1.25, 0.0, 1.95, 0.0, 0.0, 0.0]
CAMERA_CANONICAL = [-1.5, 0.0, 2.0, 0.0, 0.0, 0.0]
LIDAR_SHIFTED = [0.2, 0.0, 2.35, 0.0, 0.0, -90.0]
LIDAR_CANONICAL = [0.0, 0.0, 2.5, 0.0, 0.0, -90.0]


def make_adapter() -> MultiStageDisentangledSensorAdapter:
    return MultiStageDisentangledSensorAdapter(
        {"layer_0": 8},
        image_anchor_size=(4, 4),
        lidar_anchor_size=(4, 4),
        actual_camera_pose=CAMERA_SHIFTED,
        canonical_camera_pose=CAMERA_CANONICAL,
        actual_lidar_pose=LIDAR_SHIFTED,
        canonical_lidar_pose=LIDAR_CANONICAL,
        hidden_channels=4,
    )


def test_zero_initialized_sensor_adapters_are_exact_identity() -> None:
    adapter = make_adapter()
    image = torch.randn(2, 8, 4, 4)
    lidar = torch.randn(2, 8, 4, 4)
    lidar_bev = torch.rand(2, 2, 32, 32)
    adapter.begin_forward(lidar_bev)
    image_out, lidar_out = adapter.adapt("layer_0", image, lidar)
    assert torch.equal(image_out, image)
    assert torch.equal(lidar_out, lidar)
    assert adapter.residual_l1(image).item() == 0.0


def test_lidar_condition_contains_density_occupancy_and_pose() -> None:
    lidar_bev = torch.zeros(2, 2, 16, 16)
    lidar_bev[:, :, :8, :8] = 2.0
    distribution = LidarDistributionAdapter.distribution_map(lidar_bev, (4, 4))
    assert distribution.shape == (2, 2, 4, 4)
    assert torch.all(distribution[:, 0, :2, :2] > 0)
    assert torch.all(distribution[:, 1, :2, :2] == 1)
    assert torch.all(distribution[:, 1, 2:, 2:] == 0)


def test_feature_only_post_is_identity_at_initialization() -> None:
    adapter = FeatureOnlyPostAdapter(channels=16, hidden_channels=4)
    features = torch.randn(3, 16, 8, 8)
    adapted, residual = adapter(features)
    assert torch.equal(adapted, features)
    assert torch.count_nonzero(residual) == 0


class _DummyGPT(nn.Module):
    def forward(self, image, lidar):
        return image + 1.0, lidar + 2.0


class _DummyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformers = nn.ModuleList([_DummyGPT()])

    def forward(self, image, lidar):
        pooled = torch.nn.functional.adaptive_avg_pool2d(lidar, (4, 4))
        pooled = pooled.repeat(1, 4, 1, 1)
        return self.transformers[0](image, pooled)


def test_install_and_restore_preserve_released_forward_contract() -> None:
    net = SimpleNamespace(backbone=_DummyBackbone())
    adapter = make_adapter()
    image = torch.randn(1, 8, 4, 4)
    lidar_bev = torch.rand(1, 2, 32, 32)
    expected = net.backbone(image, lidar_bev)
    installed = install_sensor_feature_adapters(net, adapter)
    actual = net.backbone(image, lidar_bev)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    restore_sensor_feature_adapters(net, installed)
    restored = net.backbone(image, lidar_bev)
    assert torch.equal(restored[0], expected[0])
    assert torch.equal(restored[1], expected[1])
