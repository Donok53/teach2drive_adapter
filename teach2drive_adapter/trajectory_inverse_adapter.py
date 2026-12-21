from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .expert_causal_vehicle_adapter import CausalControlSummary


DEFAULT_HORIZONS = (0.5, 1.0, 1.5, 2.0)


def temporal_path_features(
    trajectory: np.ndarray,
    future_speeds: np.ndarray,
    horizons: tuple[float, ...] = DEFAULT_HORIZONS,
) -> np.ndarray:
    """Rate/scale-stable desired-motion features from recorded future ego poses."""
    poses = np.asarray(trajectory, dtype=np.float32).reshape(len(horizons), 3)
    speeds = np.asarray(future_speeds, dtype=np.float32).reshape(len(horizons))
    radius2 = np.maximum(np.square(poses[:, 0]) + np.square(poses[:, 1]), 0.25)
    curvature = 2.0 * poses[:, 1] / radius2
    yaw_rate = poses[:, 2] / np.asarray(horizons, dtype=np.float32)
    return np.concatenate((curvature, yaw_rate, speeds)).astype(np.float32)


def checkpoint_path_features(
    checkpoints: np.ndarray,
    target_speed: float,
    horizons: tuple[float, ...] = DEFAULT_HORIZONS,
) -> np.ndarray:
    """Convert TF++ spatial checkpoints to the temporal representation used in training."""
    route = np.asarray(checkpoints, dtype=np.float32).reshape(-1, 2)
    route = np.concatenate((np.zeros((1, 2), dtype=np.float32), route), axis=0)
    segment = np.linalg.norm(np.diff(route, axis=0), axis=1)
    distance = np.concatenate(([0.0], np.cumsum(segment))).astype(np.float32)
    speed = max(float(target_speed), 0.0)
    curvatures, yaw_rates = [], []
    for horizon in horizons:
        query = float(np.clip(speed * horizon, 0.0, max(float(distance[-1]), 0.0)))
        upper = int(np.searchsorted(distance, query, side="left"))
        upper = min(max(upper, 1), len(route) - 1)
        lower = upper - 1
        width = max(float(distance[upper] - distance[lower]), 1e-5)
        alpha = float(np.clip((query - float(distance[lower])) / width, 0.0, 1.0))
        point = route[lower] + alpha * (route[upper] - route[lower])
        radius2 = max(float(np.dot(point, point)), 0.25)
        curvature = float(2.0 * point[1] / radius2)
        curvatures.append(curvature)
        yaw_rates.append(speed * curvature)
    return np.asarray(curvatures + yaw_rates + [speed] * len(horizons), dtype=np.float32)


class TrajectoryInverseResidual(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class TrajectoryInverseAdapter:
    def __init__(self, checkpoint: str | Path, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        spec = payload["spec"]
        self.device = device
        self.horizons = tuple(float(value) for value in spec["horizons"])
        self.maximum_steer_residual = float(spec["maximum_steer_residual"])
        self.acceleration_time_constant = float(spec["acceleration_time_constant"])
        self.yaw_rate_time_constant = spec.get("yaw_rate_time_constant")
        self.filtered_acceleration = 0.0
        self.filtered_yaw_rate = 0.0
        self.history = CausalControlSummary(
            tuple(float(value) for value in spec["history_time_constants"]),
        )
        self.input_mean = torch.as_tensor(payload["input_mean"], dtype=torch.float32, device=device)
        self.input_std = torch.as_tensor(payload["input_std"], dtype=torch.float32, device=device)
        self.model = TrajectoryInverseResidual(
            int(payload["input_dim"]), int(spec["hidden_dim"]),
        ).to(device)
        self.model.load_state_dict(payload["adapter_state"])
        self.model.eval()

    @torch.inference_mode()
    def adapt(
        self,
        checkpoints: np.ndarray,
        target_speed: float,
        speed: float,
        yaw_rate: float,
        longitudinal_acceleration: float,
        base_action: np.ndarray,
        dt: float = 0.05,
        blend: float = 1.0,
    ) -> dict[str, Any]:
        base = np.asarray(base_action, dtype=np.float32).reshape(3)
        alpha = 1.0 - np.exp(-max(float(dt), 1e-4) / self.acceleration_time_constant)
        self.filtered_acceleration += alpha * (
            float(longitudinal_acceleration) - self.filtered_acceleration
        )
        if self.yaw_rate_time_constant is None:
            effective_yaw_rate = float(yaw_rate)
        else:
            yaw_alpha = 1.0 - np.exp(-max(float(dt), 1e-4) / float(self.yaw_rate_time_constant))
            self.filtered_yaw_rate += yaw_alpha * (float(yaw_rate) - self.filtered_yaw_rate)
            effective_yaw_rate = self.filtered_yaw_rate
        desired = checkpoint_path_features(checkpoints, target_speed, self.horizons)
        raw_features = np.concatenate((
            np.asarray([abs(float(speed)), self.filtered_acceleration, effective_yaw_rate], dtype=np.float32),
            desired,
            self.history.features(),
        )).astype(np.float32)
        normalized = ((torch.from_numpy(raw_features).to(self.device) - self.input_mean) / self.input_std).clamp(-6.0, 6.0)
        raw = self.model(normalized.unsqueeze(0))[0]
        residual = float(torch.tanh(raw).cpu()) * self.maximum_steer_residual
        # Training contains no meaningful inverse-control label while the expert
        # is braking. Preserve the frozen policy exactly in that state.
        applied_residual = 0.0 if base[2] >= 0.5 else float(blend) * residual
        applied = base.copy()
        applied[0] = np.clip(applied[0] + applied_residual, -1.0, 1.0)
        if applied[2] >= 0.5:
            applied[1] = 0.0
        self.history.update(applied, dt)
        return {
            "base_action": base.tolist(),
            "applied_action": applied.tolist(),
            "desired_motion": desired.tolist(),
            "raw_residual_logit": float(raw.cpu()),
            "steer_residual": residual,
            "applied_steer_residual": applied_residual,
            "filtered_longitudinal_acceleration": self.filtered_acceleration,
            "filtered_yaw_rate": effective_yaw_rate,
            "control_history_summary": self.history.features().tolist(),
        }
