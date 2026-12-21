import json

import pytest

from teach2drive_adapter.first_order_yaw_adapter import FirstOrderYawAdapter


def _checkpoint(tmp_path, source, target, metadata=None):
    path = tmp_path / "adapter.json"
    path.write_text(json.dumps({
        "source_model": {"coefficients": source},
        "target_model": {"coefficients": target},
        "metadata": metadata or {},
    }))
    return path


def test_identical_models_preserve_base_steer(tmp_path):
    coefficients = [0.0, 0.7, 0.04, 0.1, -0.003, 0.0, 0.01]
    adapter = FirstOrderYawAdapter(_checkpoint(tmp_path, coefficients, coefficients))
    result = adapter.adapt(8.0, 0.1, 0.25, 0.0, 0.2)
    assert result["applied_steer"] == pytest.approx(0.25)


def test_weaker_target_receives_larger_bounded_command(tmp_path):
    source = [0.0, 0.7, 0.0, 0.10, 0.0, 0.0, 0.0]
    target = [0.0, 0.7, 0.0, 0.08, 0.0, 0.0, 0.0]
    adapter = FirstOrderYawAdapter(
        _checkpoint(tmp_path, source, target),
        maximum_steer_delta=0.03,
        virtual_source_anchor=1.0,
    )
    result = adapter.adapt(5.0, 0.0, 0.2)
    assert result["raw_target_steer"] == pytest.approx(0.25)
    assert result["applied_steer"] == pytest.approx(0.23)


def test_unobservable_low_speed_is_exact_identity_and_resets_virtual_state(tmp_path):
    source = [0.0, 0.7, 0.0, 0.10, 0.0, 0.0, 0.0]
    target = [0.0, 0.7, 0.0, 0.08, 0.0, 0.0, 0.0]
    adapter = FirstOrderYawAdapter(_checkpoint(tmp_path, source, target), minimum_speed=0.5)
    result = adapter.adapt(0.1, 0.35, -0.4)
    assert result["applied_steer"] == pytest.approx(-0.4)
    assert result["observable"] == 0.0
    assert adapter.virtual_source_yaw_rate == pytest.approx(0.35)



def test_crossdomain_model_uses_current_target_yaw_without_virtual_drift(tmp_path):
    source = [0.0, 0.5, 0.0, 0.10, 0.0, 0.0, 0.0]
    target = [0.0, 0.5, 0.0, 0.10, 0.0, 0.0, 0.0]
    adapter = FirstOrderYawAdapter(_checkpoint(
        tmp_path, source, target, {"source_uses_target_state": True},
    ))
    adapter.adapt(5.0, 0.0, 0.2)
    result = adapter.adapt(5.0, 0.3, 0.0)
    assert result["desired_next_yaw_rate"] == pytest.approx(0.15)
    assert result["applied_steer"] == pytest.approx(0.0)
    assert result["source_uses_target_state"] == 1.0
