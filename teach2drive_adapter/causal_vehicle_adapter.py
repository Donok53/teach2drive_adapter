from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


class CausalVehicleResidual(nn.Module):
    """Small bounded action residual conditioned only on causal ego state."""

    def __init__(self, input_dim: int, hidden_dim: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        # The initial policy is exactly the validated static prior.  Training
        # therefore has to earn every additional intervention.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def static_prior_action(response_adapter, state: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Reproduce the complete v28b static response map, including launch."""

    speed = abs(float(state[0]))
    steer = response_adapter.steer(speed, float(base[0]))
    throttle, brake = float(base[1]), float(base[2])
    if brake < 0.5:
        throttle, _ = response_adapter.longitudinal(speed, throttle, 0.0)
        throttle = max(float(throttle), 0.0)
        if response_adapter.has_joint_launch_map:
            launch_speed = float(response_adapter.metadata.get("joint_launch_speed_mps", 1.0))
            weight = float(np.clip(1.0 - speed / max(launch_speed, 1e-6), 0.0, 1.0))
            launch_steer, launch_throttle = response_adapter.joint_launch(
                float(base[0]), float(base[1]),
            )
            steer += weight * (launch_steer - steer)
            throttle += weight * (launch_throttle - throttle)
        brake = 0.0
    else:
        throttle, brake = 0.0, float(base[2])
    return np.asarray(
        [np.clip(steer, -1.0, 1.0), np.clip(throttle, 0.0, 1.0), brake],
        dtype=np.float32,
    )


def compose_action(
    raw_residual: torch.Tensor,
    prior: torch.Tensor,
    base_brake: torch.Tensor,
    bounds: torch.Tensor,
) -> torch.Tensor:
    residual = torch.tanh(raw_residual) * bounds
    steer = torch.clamp(prior[:, 0] + residual[:, 0], -1.0, 1.0)
    throttle = torch.clamp(prior[:, 1] + residual[:, 1], 0.0, 1.0)
    braking = base_brake >= 0.5
    throttle = torch.where(braking, torch.zeros_like(throttle), throttle)
    return torch.stack((steer, throttle, base_brake), dim=1)


class CausalVehicleAdapter:
    def __init__(self, checkpoint: str | Path, response_adapter, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        spec = payload["spec"]
        self.state_dim = int(spec["state_dim"])
        self.state_history_length = int(spec["state_history"])
        self.control_history_length = int(spec["control_history"])
        self.device = device
        self.response_adapter = response_adapter
        self.model = CausalVehicleResidual(
            int(payload["input_dim"]), int(spec["hidden_dim"]),
        ).to(device)
        self.model.load_state_dict(payload["adapter_state"])
        self.model.eval()
        self.input_mean = torch.as_tensor(payload["input_mean"], dtype=torch.float32, device=device)
        self.input_std = torch.as_tensor(payload["input_std"], dtype=torch.float32, device=device)
        self.bounds = torch.as_tensor(
            [spec["maximum_steer_residual"], spec["maximum_throttle_residual"]],
            dtype=torch.float32,
            device=device,
        )
        zero_state = np.zeros(self.state_dim, dtype=np.float32)
        zero_control = np.zeros(3, dtype=np.float32)
        self.state_history: deque[np.ndarray] = deque(
            (zero_state.copy() for _ in range(self.state_history_length)),
            maxlen=self.state_history_length,
        )
        self.control_history: deque[np.ndarray] = deque(
            (zero_control.copy() for _ in range(self.control_history_length)),
            maxlen=self.control_history_length,
        )

    def _raw_features(self, state: np.ndarray, base: np.ndarray, prior: np.ndarray) -> np.ndarray:
        state_history = (
            np.stack(tuple(self.state_history)).reshape(-1)
            if self.state_history else np.empty(0, dtype=np.float32)
        )
        control_history = (
            np.stack(tuple(self.control_history)).reshape(-1)
            if self.control_history else np.empty(0, dtype=np.float32)
        )
        return np.concatenate((
            state,
            state_history,
            control_history,
            base,
            prior,
        )).astype(np.float32)

    @torch.inference_mode()
    def adapt(
        self,
        speed: float,
        yaw_rate: float,
        longitudinal_acceleration: float,
        lateral_acceleration: float,
        steer: float,
        throttle: float,
        brake: float,
        blend: float = 1.0,
    ) -> dict[str, Any]:
        state = np.asarray(
            [speed, yaw_rate, longitudinal_acceleration, lateral_acceleration],
            dtype=np.float32,
        )[: self.state_dim]
        base = np.asarray([steer, throttle, brake], dtype=np.float32)
        prior = static_prior_action(self.response_adapter, state, base)
        raw = torch.from_numpy(self._raw_features(state, base, prior)).to(self.device)
        normalized = ((raw - self.input_mean) / self.input_std).clamp(-8.0, 8.0)
        logits = self.model(normalized.unsqueeze(0))
        learned = compose_action(
            logits,
            torch.from_numpy(prior).to(self.device).unsqueeze(0),
            torch.tensor([float(brake)], dtype=torch.float32, device=self.device),
            self.bounds,
        )[0].cpu().numpy()
        applied = prior + float(blend) * (learned - prior)
        applied[0] = np.clip(applied[0], -1.0, 1.0)
        applied[1] = np.clip(applied[1], 0.0, 1.0)
        applied[2] = float(brake)
        if applied[2] >= 0.5:
            applied[1] = 0.0
        self.state_history.append(state.copy())
        self.control_history.append(applied.astype(np.float32).copy())
        return {
            "base_action": base.tolist(),
            "prior_action": prior.tolist(),
            "learned_action": learned.tolist(),
            "applied_action": applied.tolist(),
            "raw_residual_logits": logits[0].cpu().tolist(),
        }
