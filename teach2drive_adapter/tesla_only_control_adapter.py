from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .direct_vehicle_inverse_v124 import ControlEMA
from .trajectory_inverse_adapter import DEFAULT_HORIZONS, checkpoint_path_features


class TeslaOnlyControlResidualNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, bounds: tuple[float, float]) -> None:
        super().__init__()
        self.register_buffer("bounds", torch.as_tensor(bounds, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(features)) * self.bounds


def compose_features(
    state: np.ndarray,
    desired: np.ndarray,
    base_action: np.ndarray,
    history: np.ndarray,
) -> np.ndarray:
    return np.concatenate((
        np.asarray(state, dtype=np.float32).reshape(4),
        np.asarray(desired, dtype=np.float32).reshape(-1),
        np.asarray(base_action, dtype=np.float32).reshape(3),
        np.asarray(history, dtype=np.float32).reshape(-1),
    )).astype(np.float32)


@dataclass
class TeslaOnlyRuntimeState:
    previous_speed: float | None = None
    filtered_acceleration: float = 0.0
    filtered_yaw_rate: float = 0.0


class TeslaOnlyControlAdapter:
    """Trajectory-conditioned Tesla control residual trained without Lincoln data."""

    def __init__(self, checkpoint: str | Path, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        if payload.get("mode") != "tesla_only_trajectory_control_residual_v1":
            raise ValueError(f"unsupported checkpoint mode: {payload.get('mode')}")
        self.device = device
        self.horizons = tuple(float(value) for value in payload["horizons"])
        self.time_constants = tuple(float(value) for value in payload["history_time_constants"])
        self.bounds = tuple(float(value) for value in payload["bounds"])
        self.input_mean = torch.as_tensor(payload["input_mean"], dtype=torch.float32, device=device)
        self.input_std = torch.as_tensor(payload["input_std"], dtype=torch.float32, device=device)
        self.maximum_abs_z = float(payload.get("maximum_abs_z", 8.0))
        self.model = TeslaOnlyControlResidualNet(
            int(payload["input_dim"]), int(payload["hidden_dim"]), self.bounds,
        ).to(device)
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()
        self.history = ControlEMA(self.time_constants)
        self.runtime = TeslaOnlyRuntimeState()
        self.steps = 0

    @torch.inference_mode()
    def adapt(
        self,
        checkpoints: np.ndarray,
        target_speed: float,
        state: np.ndarray,
        base_action: np.ndarray,
        *,
        dt: float = 0.05,
        blend: float = 1.0,
        warmup_steps: int = 8,
    ) -> dict[str, Any]:
        physical = np.asarray(state, dtype=np.float32).reshape(4)
        base = np.asarray(base_action, dtype=np.float32).reshape(3).copy()
        desired = checkpoint_path_features(checkpoints, target_speed, self.horizons)
        raw = compose_features(physical, desired, base, self.history.features())
        normalized = (torch.from_numpy(raw).to(self.device) - self.input_mean) / self.input_std
        max_abs_z = float(normalized.abs().max().item())
        model_input = normalized.clamp(-8.0, 8.0)
        predicted = self.model(model_input).detach().cpu().numpy()
        trusted = bool(self.steps >= warmup_steps and max_abs_z <= self.maximum_abs_z)
        applied_residual = np.zeros(2, dtype=np.float32)
        if trusted:
            applied_residual[:] = float(blend) * predicted
            if abs(float(physical[0])) < 0.5:
                applied_residual[0] = 0.0
            if float(base[2]) >= 0.5:
                applied_residual[1] = 0.0
        applied = base.copy()
        applied[0] = np.clip(base[0] + applied_residual[0], -1.0, 1.0)
        applied[1] = np.clip(base[1] + applied_residual[1], 0.0, 1.0)
        applied[2] = base[2]
        if applied[2] >= 0.5:
            applied[1] = 0.0
        self.history.update(applied, dt)
        self.steps += 1
        return {
            "base_action": base.tolist(),
            "predicted_residual": predicted.tolist(),
            "applied_residual": applied_residual.tolist(),
            "applied_action": applied.tolist(),
            "trusted": trusted,
            "max_abs_z": max_abs_z,
            "desired_motion": desired.tolist(),
        }
