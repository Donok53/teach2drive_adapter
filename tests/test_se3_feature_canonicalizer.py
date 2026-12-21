import torch

from teach2drive_adapter.se3_feature_canonicalizer import (
    SE3EpipolarFeatureCanonicalizer,
    carla_pose_matrix,
    relative_camera_transform,
)


def test_pose_and_relative_transform() -> None:
    pose = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
    matrix = carla_pose_matrix(pose)
    assert torch.allclose(matrix[:3, 3], torch.tensor([1.0, 2.0, 3.0]))
    relative = relative_camera_transform(pose, pose)
    assert torch.allclose(relative, torch.eye(4), atol=1e-6)


def test_identity_calibration_is_identity() -> None:
    torch.manual_seed(3)
    model = SE3EpipolarFeatureCanonicalizer(
        channels=8,
        source_pose=[0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        target_pose=[0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        depth_bins=8,
    )
    source = torch.randn(2, 8, 12, 32)
    output, diagnostics = model(source)
    assert torch.allclose(output, source, atol=2e-5, rtol=2e-5)
    assert torch.all(diagnostics["coverage"] == 1)


def test_shifted_calibration_is_finite_and_differentiable() -> None:
    torch.manual_seed(5)
    model = SE3EpipolarFeatureCanonicalizer(
        channels=4,
        source_pose=[1.25, 0.0, 1.95, 0.0, 0.0, 0.0],
        target_pose=[-1.5, 0.0, 2.0, 0.0, 0.0, 0.0],
        depth_bins=12,
    )
    source = torch.randn(2, 4, 12, 32, requires_grad=True)
    output, diagnostics = model(source)
    assert output.shape == source.shape
    assert torch.isfinite(output).all()
    assert 0.0 < float(diagnostics["coverage"].mean()) <= 1.0
    output.square().mean().backward()
    assert source.grad is not None
    assert torch.isfinite(source.grad).all()


if __name__ == "__main__":
    test_pose_and_relative_transform()
    test_identity_calibration_is_identity()
    test_shifted_calibration_is_finite_and_differentiable()
    print("SE3_TESTS_OK")
