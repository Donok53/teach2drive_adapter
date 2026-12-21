from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


class DirectVehicleInverseNet(nn.Module):
    """Predict bounded steer/throttle residuals from ego dynamics only."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        bounds: tuple[float, float],
    ) -> None:
        super().__init__()
        self.register_buffer("bounds", torch.as_tensor(bounds, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(features)) * self.bounds


@dataclass
class ControlEMA:
    time_constants: tuple[float, ...]

    def __post_init__(self) -> None:
        self.values = np.zeros((len(self.time_constants), 3), dtype=np.float32)

    def update(self, control: np.ndarray, dt: float) -> None:
        value = np.asarray(control, dtype=np.float32).reshape(1, 3)
        tau = np.asarray(self.time_constants, dtype=np.float32).reshape(-1, 1)
        alpha = 1.0 - np.exp(-max(float(dt), 1e-4) / np.maximum(tau, 1e-4))
        self.values += alpha * (value - self.values)

    def features(self) -> np.ndarray:
        return self.values.reshape(-1).copy()


def compose_physical_features(
    state: np.ndarray,
    base_action: np.ndarray,
    control_history: np.ndarray,
) -> np.ndarray:
    """Feature contract: no position, route, map, target speed, or perception."""

    state_value = np.asarray(state, dtype=np.float32).reshape(-1)
    if len(state_value) < 4:
        state_value = np.pad(state_value, (0, 4 - len(state_value)))
    base = np.asarray(base_action, dtype=np.float32).reshape(3)
    return np.concatenate(
        (state_value[:4], base, np.asarray(control_history, dtype=np.float32).reshape(-1)),
    ).astype(np.float32)


class DirectVehicleInverseV124:
    """Direct Lincoln-command to Tesla-command adapter with exact OOD fallback."""

    def __init__(self, checkpoint: str | Path, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        if payload.get("mode") != "direct_vehicle_inverse_v124":
            raise ValueError(f"unsupported checkpoint mode: {payload.get('mode')}")
        self.device = device
        self.time_constants = tuple(float(v) for v in payload["time_constants"])
        self.input_mean = torch.as_tensor(
            payload["input_mean"], dtype=torch.float32, device=device,
        )
        self.input_std = torch.as_tensor(
            payload["input_std"], dtype=torch.float32, device=device,
        )
        self.bounds = tuple(float(v) for v in payload["bounds"])
        self.thresholds = payload["thresholds"]
        self.feature_names = tuple(payload["feature_names"])
        forbidden = {
            "gps", "position", "map", "route", "mission", "waypoint",
            "target_speed", "camera", "lidar", "traffic_light",
        }
        lowered = {name.lower() for name in self.feature_names}
        if any(any(token in name for token in forbidden) for name in lowered):
            raise ValueError("checkpoint violates the physical-only feature contract")
        self.models: list[DirectVehicleInverseNet] = []
        for state_dict in payload["ensemble_states"]:
            model = DirectVehicleInverseNet(
                int(payload["input_dim"]), int(payload["hidden_dim"]), self.bounds,
            ).to(device)
            model.load_state_dict(state_dict)
            model.eval()
            self.models.append(model)
        self.reference_features = [
            torch.as_tensor(value, dtype=torch.float32, device=device)
            for value in payload["reference_features"]
        ]
        self.reference_labels = [
            torch.as_tensor(value, dtype=torch.float32, device=device)
            for value in payload["reference_labels"]
        ]
        self.neighbor_count = tuple(int(value) for value in payload["neighbor_count"])
        self.history = ControlEMA(self.time_constants)
        self.steps = 0

    @torch.inference_mode()
    def adapt(
        self,
        state: np.ndarray,
        base_action: np.ndarray,
        *,
        dt: float = 0.05,
        blend: float = 1.0,
        steer_blend: float | None = None,
        throttle_blend: float | None = None,
        warmup_steps: int = 12,
        enable_steer: bool = True,
        enable_throttle: bool = True,
    ) -> dict[str, Any]:
        state_value = np.asarray(state, dtype=np.float32).reshape(-1)[:4]
        base = np.asarray(base_action, dtype=np.float32).reshape(3).copy()
        raw = compose_physical_features(state_value, base, self.history.features())
        raw_z = (torch.from_numpy(raw).to(self.device) - self.input_mean) / self.input_std
        model_input = raw_z.clamp(-8.0, 8.0)
        predictions = torch.stack([model(model_input) for model in self.models], dim=0)
        neural_residual = predictions.mean(0)
        uncertainty = predictions.std(0, unbiased=False)
        max_abs_z = float(raw_z.abs().max().item())
        rms_z = float(torch.sqrt(torch.mean(raw_z.square())).item())
        ood_fraction = float(torch.mean((raw_z.abs() >= 4.0).float()).item())
        # The paired on-policy set contains only four low-speed, high-throttle
        # turning anchors.  A close point in the aggregate feature space is
        # therefore not sufficient lateral support for this joint regime.
        joint_launch_ood = bool(
            abs(float(state_value[0])) < 2.0
            and abs(float(base[0])) >= 0.12
            and float(base[1]) >= 0.8
            and float(base[2]) < 0.5
        )
        distances = []
        direct_residuals = []
        for axis, reference in enumerate(self.reference_features):
            if reference.numel() == 0:
                distances.append(float("inf"))
                direct_residuals.append(0.0)
            else:
                normalized_distance = (
                    torch.cdist(model_input.reshape(1, -1), reference).reshape(-1)
                    / np.sqrt(model_input.numel())
                )
                distances.append(float(normalized_distance.min().item()))
                count = min(self.neighbor_count[axis], len(normalized_distance))
                nearest_distance, nearest = torch.topk(
                    normalized_distance, count, largest=False,
                )
                squared = nearest_distance.square()
                bandwidth = torch.median(squared).clamp_min(1e-4)
                weight = torch.exp(-squared / bandwidth)
                direct_residuals.append(float(
                    torch.sum(weight * self.reference_labels[axis][nearest])
                    / weight.sum().clamp_min(1e-8)
                ))
        residual = torch.as_tensor(
            direct_residuals, dtype=torch.float32, device=self.device,
        )

        common_trusted = bool(
            self.steps >= int(warmup_steps)
            and max_abs_z <= float(self.thresholds["max_abs_z"])
            and rms_z <= float(self.thresholds["rms_z"])
            and not joint_launch_ood
        )
        trusted = [
            bool(
                common_trusted
                and distances[axis] <= float(self.thresholds["distance"][axis])
                and float(uncertainty[axis])
                <= float(self.thresholds["uncertainty"][axis])
            )
            for axis in range(2)
        ]
        if abs(float(state_value[0])) < 0.5:
            trusted[0] = False
        if float(base[2]) >= 0.5:
            trusted[1] = False
        if not enable_steer:
            trusted[0] = False
        if not enable_throttle:
            trusted[1] = False

        applied_residual = np.zeros(2, dtype=np.float32)
        axis_blend = (
            float(blend if steer_blend is None else steer_blend),
            float(blend if throttle_blend is None else throttle_blend),
        )
        for axis in range(2):
            if trusted[axis]:
                applied_residual[axis] = axis_blend[axis] * float(residual[axis])
        applied = base.copy()
        applied[0] = np.clip(base[0] + applied_residual[0], -1.0, 1.0)
        applied[1] = np.clip(base[1] + applied_residual[1], 0.0, 1.0)
        if base[2] >= 0.5:
            applied[1] = 0.0
        applied[2] = base[2]
        self.history.update(applied, dt)
        self.steps += 1

        reasons = []
        for axis in range(2):
            if self.steps <= int(warmup_steps):
                reason = "warmup"
            elif max_abs_z > float(self.thresholds["max_abs_z"]):
                reason = "max_z_ood"
            elif rms_z > float(self.thresholds["rms_z"]):
                reason = "rms_ood"
            elif joint_launch_ood:
                reason = "joint_launch_ood"
            elif distances[axis] > float(self.thresholds["distance"][axis]):
                reason = "nearest_support_ood"
            elif float(uncertainty[axis]) > float(self.thresholds["uncertainty"][axis]):
                reason = "ensemble_disagreement"
            elif axis == 0 and abs(float(state_value[0])) < 0.5:
                reason = "steer_unobservable"
            elif axis == 1 and float(base[2]) >= 0.5:
                reason = "braking"
            elif axis == 0 and not enable_steer:
                reason = "axis_disabled"
            elif axis == 1 and not enable_throttle:
                reason = "axis_disabled"
            else:
                reason = "trusted"
            reasons.append(reason)
        return {
            "base_action": base.tolist(),
            "predicted_residual": residual.cpu().tolist(),
            "neural_residual": neural_residual.cpu().tolist(),
            "applied_residual": applied_residual.tolist(),
            "applied_action": applied.tolist(),
            "trusted": trusted,
            "gate_reason": reasons,
            "ensemble_std": uncertainty.cpu().tolist(),
            "nearest_distance": distances,
            "max_abs_z": max_abs_z,
            "rms_z": rms_z,
            "ood_fraction": ood_fraction,
            "joint_launch_ood": joint_launch_ood,
            "axis_blend": list(axis_blend),
        }
