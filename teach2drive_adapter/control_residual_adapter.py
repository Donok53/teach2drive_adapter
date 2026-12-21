from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


class GatedControlResidualAdapter(nn.Module):
    """Small bounded residual applied after the released TFv5 PID.

    The adapter never replaces the planner or the controller.  It predicts a
    bounded steer/throttle/brake correction and a separate intervention gate.
    Zero initialization therefore reproduces the frozen sensor-only policy.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 96,
        maximum_steer_residual: float = 0.18,
        maximum_throttle_residual: float = 0.30,
        maximum_brake_residual: float = 1.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.register_buffer(
            "bounds",
            torch.tensor(
                [
                    maximum_steer_residual,
                    maximum_throttle_residual,
                    maximum_brake_residual,
                ],
                dtype=torch.float32,
            ),
        )
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 4),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.net[-1].bias.data[-1] = -3.0

    def forward(
        self, normalized_features: torch.Tensor, base_action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        raw = self.net(normalized_features)
        residual = torch.tanh(raw[:, :3]) * self.bounds
        gate = torch.sigmoid(raw[:, 3:4])
        action = base_action + gate * residual
        steer = action[:, 0].clamp(-1.0, 1.0)
        throttle = action[:, 1].clamp(0.0, 1.0)
        brake = action[:, 2].clamp(0.0, 1.0)
        # Keep the training path differentiable while discouraging simultaneous
        # throttle and braking.  Deployment applies the usual 0.5 brake cut.
        throttle = throttle * (1.0 - brake)
        action = torch.stack((steer, throttle, brake), dim=1)
        return {
            "action": action,
            "gate": gate[:, 0],
            "residual": residual,
            "raw": raw,
        }


class TimeBasedControlHistory:
    def __init__(self, time_constants: tuple[float, ...]) -> None:
        if not time_constants or any(value <= 0 for value in time_constants):
            raise ValueError("positive control-history time constants are required")
        self.time_constants = tuple(float(value) for value in time_constants)
        self.values = np.zeros((len(self.time_constants), 3), dtype=np.float32)

    def features(self) -> np.ndarray:
        return self.values.reshape(-1).copy()

    def update(self, action: np.ndarray, dt: float) -> None:
        action = np.asarray(action, dtype=np.float32).reshape(1, 3)
        tau = np.asarray(self.time_constants, dtype=np.float32).reshape(-1, 1)
        alpha = 1.0 - np.exp(-max(float(dt), 1e-4) / tau)
        self.values += alpha * (action - self.values)


class ControlResidualRuntime:
    """Stateful deployment wrapper with training-identical temporal features."""

    def __init__(self, checkpoint: str | Path, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        metadata = payload.get("metadata", {})
        valid_modes = {
            "tfv5_post_pid_segment_control_residual",
            "tfv5_post_pid_strict_dynamics_control_residual",
        }
        if metadata.get("mode") not in valid_modes:
            raise ValueError(f"unexpected control residual mode: {metadata.get('mode')!r}")
        spec = payload["spec"]
        self.device = device
        self.model = GatedControlResidualAdapter(
            input_dim=int(payload["input_dim"]),
            hidden_dim=int(spec["hidden_dim"]),
            maximum_steer_residual=float(spec["maximum_steer_residual"]),
            maximum_throttle_residual=float(spec["maximum_throttle_residual"]),
            maximum_brake_residual=float(spec["maximum_brake_residual"]),
        ).to(device)
        self.model.load_state_dict(payload["adapter_state"], strict=True)
        self.model.eval()
        self.input_mean = torch.as_tensor(
            payload["input_mean"], dtype=torch.float32, device=device
        )
        self.input_std = torch.as_tensor(
            payload["input_std"], dtype=torch.float32, device=device
        ).clamp_min(1e-4)
        self.history = TimeBasedControlHistory(
            tuple(float(value) for value in spec["history_time_constants"])
        )
        self.acceleration_time_constant = float(spec["acceleration_time_constant"])
        self.filtered_acceleration = 0.0
        self.previous_speed: float | None = None
        self.metadata = metadata
        self.strict_runtime_safety = bool(metadata.get("strict_runtime_safety", False))

    @torch.inference_mode()
    def adapt(
        self,
        checkpoint: np.ndarray,
        speed_probabilities: np.ndarray,
        ego_speed: float,
        target_point: np.ndarray,
        command: np.ndarray,
        base_action: np.ndarray,
        dt: float = 0.05,
    ) -> dict[str, Any]:
        speed = abs(float(ego_speed))
        raw_acceleration = (
            0.0
            if self.previous_speed is None
            else (speed - self.previous_speed) / max(float(dt), 1e-4)
        )
        self.previous_speed = speed
        alpha = 1.0 - np.exp(
            -max(float(dt), 1e-4) / self.acceleration_time_constant
        )
        self.filtered_acceleration += alpha * (
            raw_acceleration - self.filtered_acceleration
        )
        base_action = np.asarray(base_action, dtype=np.float32).reshape(3)
        raw_features = np.concatenate(
            (
                np.asarray(checkpoint, dtype=np.float32).reshape(-1),
                np.asarray(speed_probabilities, dtype=np.float32).reshape(-1),
                np.asarray([speed], dtype=np.float32),
                np.asarray(target_point, dtype=np.float32).reshape(2),
                np.asarray(command, dtype=np.float32).reshape(6),
                base_action,
                np.asarray([self.filtered_acceleration], dtype=np.float32),
                self.history.features(),
            )
        ).astype(np.float32)
        features = torch.from_numpy(raw_features).to(self.device)
        normalized = ((features - self.input_mean) / self.input_std).clamp(-8.0, 8.0)
        output = self.model(
            normalized.unsqueeze(0),
            torch.from_numpy(base_action).to(self.device).unsqueeze(0),
        )
        continuous = output["action"][0].cpu().numpy()
        applied = continuous.copy()
        applied[0] = np.clip(applied[0], -1.0, 1.0)
        if self.strict_runtime_safety:
            expected_target_speed = float(
                np.asarray(speed_probabilities, dtype=np.float32).reshape(-1)
                @ np.asarray(
                    (0.0, 4.0, 8.0, 10.0, 13.88888888, 16.0, 17.77777777, 20.0),
                    dtype=np.float32,
                )
            )
            # Never cancel a native safety brake.  Near a predicted stop, the
            # adapter may reduce throttle but cannot add acceleration.
            if base_action[2] >= 0.5:
                applied[2] = 1.0
            if expected_target_speed <= 0.5:
                applied[1] = min(float(applied[1]), float(base_action[1]))
        applied[2] = float(applied[2] >= 0.5)
        applied[1] = 0.0 if applied[2] >= 0.5 else np.clip(applied[1], 0.0, 1.0)
        # Training and deployment both summarize the unmodified PID action.
        # This prevents recursive drift when the residual is active.
        self.history.update(base_action, dt)
        return {
            "base_action": base_action.tolist(),
            "continuous_action": continuous.tolist(),
            "applied_action": applied.tolist(),
            "gate": float(output["gate"][0].cpu()),
            "residual": output["residual"][0].cpu().tolist(),
            "filtered_acceleration": float(self.filtered_acceleration),
        }
