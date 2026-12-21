from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn


class DirectThrottleModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, maximum_delta: float = 0.04) -> None:
        super().__init__()
        self.maximum_delta = float(maximum_delta)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.maximum_delta * torch.tanh(self.net(features)).squeeze(-1)


class DirectThrottleInverse:
    def __init__(self, checkpoint: str | Path, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        self.device = device
        self.history = int(payload["history"])
        self.state_dim = int(payload["state_dim"])
        self.input_dim = int(payload["input_dim"])
        self.maximum_delta = float(payload["maximum_delta"])
        self.maximum_ensemble_std = float(payload["maximum_ensemble_std"])
        self.maximum_distance = float(payload["maximum_distance"])
        self.x_mean = torch.as_tensor(payload["x_mean"], dtype=torch.float32, device=device)
        self.x_std = torch.as_tensor(payload["x_std"], dtype=torch.float32, device=device)
        self.reference_features = torch.as_tensor(
            payload["reference_features"], dtype=torch.float32, device=device
        )
        self.models = []
        for state_dict in payload["model_states"]:
            model = DirectThrottleModel(
                self.input_dim,
                int(payload["hidden_dim"]),
                self.maximum_delta,
            ).to(device)
            model.load_state_dict(state_dict)
            model.eval()
            self.models.append(model)
        zero_state = np.zeros(self.state_dim, dtype=np.float32)
        zero_control = np.zeros(3, dtype=np.float32)
        self.state_history = deque(
            (zero_state.copy() for _ in range(self.history)), maxlen=self.history
        )
        self.control_history = deque(
            (zero_control.copy() for _ in range(self.history)), maxlen=self.history
        )

    def _raw_features(
        self, state: np.ndarray, base_control: np.ndarray
    ) -> np.ndarray:
        current_and_controls = np.concatenate(
            (
                state.reshape(-1),
                np.stack(tuple(self.control_history)).reshape(-1),
                base_control.reshape(-1),
            )
        ).astype(np.float32)
        if len(current_and_controls) == self.input_dim:
            return current_and_controls
        with_state_history = np.concatenate(
            (
                state.reshape(-1),
                np.stack(tuple(self.state_history)).reshape(-1),
                np.stack(tuple(self.control_history)).reshape(-1),
                base_control.reshape(-1),
            )
        ).astype(np.float32)
        if len(with_state_history) == self.input_dim:
            return with_state_history
        raise ValueError(
            f"checkpoint input_dim={self.input_dim} is incompatible with "
            f"runtime feature sizes {len(current_and_controls)} and "
            f"{len(with_state_history)}"
        )

    @torch.inference_mode()
    def predict(
        self, state: np.ndarray, base_control: np.ndarray
    ) -> dict[str, float | bool]:
        raw = self._raw_features(state, base_control)
        normalized = (torch.from_numpy(raw).to(self.device) - self.x_mean) / self.x_std
        predictions = torch.stack([model(normalized) for model in self.models])
        mean = float(predictions.mean().item())
        std = float(predictions.std(unbiased=False).item())
        distance = float(
            torch.cdist(normalized.reshape(1, -1), self.reference_features)
            .min()
            .item()
            / np.sqrt(normalized.numel())
        )
        confident = std <= self.maximum_ensemble_std and distance <= self.maximum_distance
        return {
            "delta": mean,
            "ensemble_std": std,
            "distance": distance,
            "confident": confident,
        }

    def update(self, state: np.ndarray, applied_control: np.ndarray) -> None:
        self.state_history.append(state.astype(np.float32, copy=True))
        self.control_history.append(applied_control.astype(np.float32, copy=True))
