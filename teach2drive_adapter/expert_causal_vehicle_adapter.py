from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .causal_vehicle_adapter import static_prior_action


class ExpertCausalResidual(nn.Module):
    """Low-capacity, bounded residual over the validated v28b control prior."""

    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class CausalControlSummary:
    """Time-based control history whose meaning is independent of sample rate."""

    def __init__(self, time_constants: tuple[float, ...]) -> None:
        if not time_constants or any(value <= 0.0 for value in time_constants):
            raise ValueError("positive history time constants are required")
        self.time_constants = tuple(float(value) for value in time_constants)
        self.values = np.zeros((len(self.time_constants), 3), dtype=np.float32)

    def update(self, control: np.ndarray, dt: float) -> None:
        control = np.asarray(control, dtype=np.float32).reshape(1, 3)
        tau = np.asarray(self.time_constants, dtype=np.float32).reshape(-1, 1)
        alpha = 1.0 - np.exp(-max(float(dt), 1e-4) / tau)
        self.values += alpha * (control - self.values)

    def features(self) -> np.ndarray:
        return self.values.reshape(-1).copy()


def compose_expert_action(
    logits: torch.Tensor,
    center: torch.Tensor,
    base_brake: torch.Tensor,
    bounds: torch.Tensor,
) -> torch.Tensor:
    residual = torch.tanh(logits) * bounds
    steer = torch.clamp(center[:, 0] + residual[:, 0], -1.0, 1.0)
    throttle = torch.clamp(center[:, 1] + residual[:, 1], 0.0, 1.0)
    braking = base_brake >= 0.5
    throttle = torch.where(braking, torch.zeros_like(throttle), throttle)
    return torch.stack((steer, throttle, base_brake), dim=1)


class ExpertCausalVehicleAdapter:
    def __init__(self, checkpoint: str | Path, response_adapter, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        spec = payload["spec"]
        self.device = device
        self.response_adapter = response_adapter
        self.model = ExpertCausalResidual(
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
        self.residual_center = str(spec.get("residual_center", "prior"))
        if self.residual_center not in {"prior", "base"}:
            raise ValueError("checkpoint residual_center must be prior or base")
        self.history = CausalControlSummary(tuple(float(v) for v in spec["history_time_constants"]))
        self.acceleration_time_constant = float(spec["acceleration_time_constant"])
        self.filtered_acceleration = 0.0

    def _features(
        self,
        speed: float,
        longitudinal_acceleration: float,
        base: np.ndarray,
        prior: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        alpha = 1.0 - np.exp(-max(float(dt), 1e-4) / self.acceleration_time_constant)
        self.filtered_acceleration += alpha * (
            float(longitudinal_acceleration) - self.filtered_acceleration
        )
        return np.concatenate((
            np.asarray([abs(float(speed)), self.filtered_acceleration], dtype=np.float32),
            self.history.features(),
            base,
            prior,
        )).astype(np.float32)

    @torch.inference_mode()
    def adapt(
        self,
        speed: float,
        longitudinal_acceleration: float,
        steer: float,
        throttle: float,
        brake: float,
        dt: float = 0.05,
        blend: float = 1.0,
        commit_history: bool = True,
        blend_anchor: str = "prior",
    ) -> dict[str, Any]:
        base = np.asarray([steer, throttle, brake], dtype=np.float32)
        state = np.asarray([abs(float(speed)), 0.0, 0.0, 0.0], dtype=np.float32)
        prior = (
            static_prior_action(self.response_adapter, state, base)
            if self.response_adapter is not None
            else base.copy()
        )
        raw = torch.from_numpy(
            self._features(speed, longitudinal_acceleration, base, prior, dt),
        ).to(self.device)
        normalized = ((raw - self.input_mean) / self.input_std).clamp(-6.0, 6.0)
        logits = self.model(normalized.unsqueeze(0))
        residual_center = base if self.residual_center == "base" else prior
        learned = compose_expert_action(
            logits,
            torch.from_numpy(residual_center).to(self.device).unsqueeze(0),
            torch.tensor([float(brake)], dtype=torch.float32, device=self.device),
            self.bounds,
        )[0].cpu().numpy()
        if blend_anchor not in {"prior", "base"}:
            raise ValueError("blend_anchor must be prior or base")
        anchor = base if blend_anchor == "base" else prior
        applied = anchor + float(blend) * (learned - anchor)
        applied[0] = np.clip(applied[0], -1.0, 1.0)
        applied[1] = np.clip(applied[1], 0.0, 1.0)
        applied[2] = float(brake)
        if applied[2] >= 0.5:
            applied[1] = 0.0
        if commit_history:
            self.update_history(applied, dt)
        return {
            "base_action": base.tolist(),
            "prior_action": prior.tolist(),
            "learned_action": learned.tolist(),
            "applied_action": applied.tolist(),
            "raw_residual_logits": logits[0].cpu().tolist(),
            "filtered_longitudinal_acceleration": self.filtered_acceleration,
            "control_history_summary": self.history.features().tolist(),
            "blend_anchor": blend_anchor,
            "residual_center": self.residual_center,
        }

    def update_history(self, control: np.ndarray, dt: float) -> None:
        """Commit the action that was actually sent to the target vehicle.

        Composite adapters first predict independent lateral and longitudinal
        corrections, combine them, and then commit the same applied action to
        both histories.  This keeps every causal branch on the deployment
        history rather than on its private counterfactual action.
        """

        self.history.update(np.asarray(control, dtype=np.float32), dt)
