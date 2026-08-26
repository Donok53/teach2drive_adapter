import torch

from teach2drive_adapter.calibration_conditioning import calibration_delta_ray_features
from teach2drive_adapter.train_spatial_calibration_adapter import SpatialCalibrationAdapter


CANONICAL_POSE = [-1.5, 0.0, 2.0, 0.0, 0.0, 0.0]
SHIFTED_POSE = [1.25, 0.0, 1.95, 0.0, 0.0, 0.0]


def test_calibration_geometry_is_zero_for_identical_rigs() -> None:
    geometry = calibration_delta_ray_features(
        8,
        8,
        CANONICAL_POSE,
        CANONICAL_POSE,
        actual_fov_deg=110.0,
        canonical_fov_deg=110.0,
    )

    assert geometry.shape == (8, 8, 10)
    torch.testing.assert_close(geometry, torch.zeros_like(geometry))


def test_calibration_geometry_changes_for_shifted_camera() -> None:
    geometry = calibration_delta_ray_features(
        8,
        8,
        SHIFTED_POSE,
        CANONICAL_POSE,
        actual_fov_deg=110.0,
        canonical_fov_deg=110.0,
    )

    assert geometry.shape == (8, 8, 10)
    assert torch.count_nonzero(geometry).item() > 0


def test_spatial_adapter_starts_as_an_exact_residual_identity() -> None:
    adapter = SpatialCalibrationAdapter(
        {"fused": (1512, 8, 8)},
        SHIFTED_POSE,
        CANONICAL_POSE,
        hidden_channels=64,
    )
    fused = torch.randn(2, 1512, 8, 8)

    with torch.no_grad():
        adapted = adapter.adapt("fused", fused)

    torch.testing.assert_close(adapted, fused)
