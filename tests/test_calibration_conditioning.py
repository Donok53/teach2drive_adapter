from types import SimpleNamespace

import torch
from torch import nn

from teach2drive_adapter.calibration_conditioning import (
    LidarPoseEncoder,
    MultiStageSensorCalibrationConditioner,
    calibration_conditioned_gpt_forward,
)


CAMERA_SHIFTED = [1.25, 0.0, 1.95, 0.0, 0.0, 0.0]
CAMERA_CANONICAL = [-1.5, 0.0, 2.0, 0.0, 0.0, 0.0]
LIDAR_SHIFTED = [0.2, 0.0, 2.35, 0.0, 0.0, -90.0]
LIDAR_CANONICAL = [0.0, 0.0, 2.5, 0.0, 0.0, -90.0]


class _IdentityGpt(nn.Module):
    def __init__(self, channels: int, image_tokens: int, lidar_tokens: int) -> None:
        super().__init__()
        self.n_embd = channels
        self.lidar_video = False
        self.lidar_time_frames = 1
        self.pos_emb = nn.Parameter(torch.zeros(1, image_tokens + lidar_tokens, channels))
        self.drop = nn.Identity()
        self.blocks = nn.Identity()
        self.ln_f = nn.Identity()
        self.config = SimpleNamespace()


def test_lidar_encoder_starts_at_exact_zero_and_matches_video_tokens() -> None:
    encoder = LidarPoseEncoder(16, LIDAR_SHIFTED, LIDAR_CANONICAL, hidden_dim=8)
    bias = encoder(4, 5, time_frames=2)

    assert bias.shape == (1, 40, 16)
    torch.testing.assert_close(bias, torch.zeros_like(bias))


def test_multistage_sensor_conditioner_returns_both_modalities() -> None:
    conditioner = MultiStageSensorCalibrationConditioner(
        {"layer_0": 12},
        actual_camera_pose=CAMERA_SHIFTED,
        canonical_camera_pose=CAMERA_CANONICAL,
        actual_lidar_pose=LIDAR_SHIFTED,
        canonical_lidar_pose=LIDAR_CANONICAL,
        hidden_dim=8,
    )
    image_bias, lidar_bias = conditioner("layer_0", 3, 4, 2, 5, lidar_time_frames=2)

    assert image_bias.shape == (1, 12, 12)
    assert lidar_bias.shape == (1, 20, 12)
    torch.testing.assert_close(image_bias, torch.zeros_like(image_bias))
    torch.testing.assert_close(lidar_bias, torch.zeros_like(lidar_bias))


def test_conditioned_gpt_adds_camera_and_lidar_bias_to_the_correct_tokens() -> None:
    gpt = _IdentityGpt(channels=3, image_tokens=4, lidar_tokens=4)
    image = torch.zeros(1, 3, 2, 2)
    lidar = torch.zeros(1, 3, 2, 2)
    image_bias = torch.full((1, 4, 3), 2.0)
    lidar_bias = torch.full((1, 4, 3), 5.0)

    image_out, lidar_out = calibration_conditioned_gpt_forward(
        gpt, image, lidar, image_bias, lidar_bias
    )

    torch.testing.assert_close(image_out, torch.full_like(image_out, 2.0))
    torch.testing.assert_close(lidar_out, torch.full_like(lidar_out, 5.0))
