from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


FEATURE_NAMES = (
    "speed", "yaw_rate", "acceleration_x", "acceleration_y",
    "base_steer", "base_throttle", "base_brake", "tfpp_target_speed",
)
OUTPUT_NAMES = (
    "travel_h1", "speed_delta_h1",
    "travel_h4", "speed_delta_h4",
    "travel_h8", "speed_delta_h8",
)


class TemporalReferenceNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


class LincolnTemporalReferenceV128:
    """Causal Lincoln motion reference learned from unpaired native logs only."""

    def __init__(self, checkpoint: str | Path, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        if payload.get("mode") != "lincoln_temporal_reference_v128":
            raise ValueError(f"unsupported temporal-reference mode: {payload.get('mode')}")
        metadata = payload.get("metadata", {})
        if metadata.get("paired_vehicle_data_used", True):
            raise ValueError("v128 temporal reference must not use paired vehicle data")
        forbidden = set(metadata.get("forbidden_inputs", ()))
        if forbidden.intersection(payload.get("feature_names", ())):
            raise ValueError("v128 temporal reference contains a forbidden semantic input")

        self.history = int(payload["history"])
        self.feature_names = tuple(payload["feature_names"])
        self.output_names = tuple(payload["output_names"])
        self.output_index = {name: index for index, name in enumerate(self.output_names)}
        self.device = device
        input_dim = self.history * len(self.feature_names)
        self.model = TemporalReferenceNet(
            input_dim, int(payload["hidden_dim"]), len(self.output_names),
        ).to(device)
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()
        self.x_mean = torch.as_tensor(payload["x_mean"], dtype=torch.float32, device=device)
        self.x_std = torch.as_tensor(payload["x_std"], dtype=torch.float32, device=device)
        self.y_mean = torch.as_tensor(payload["y_mean"], dtype=torch.float32, device=device)
        self.y_std = torch.as_tensor(payload["y_std"], dtype=torch.float32, device=device)
        zero = np.zeros(len(self.feature_names), dtype=np.float32)
        self.rows: deque[np.ndarray] = deque(
            (zero.copy() for _ in range(self.history)), maxlen=self.history,
        )

    def predict(
        self,
        state: np.ndarray,
        base_action: np.ndarray,
        target_speed: float,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        state = np.asarray(state, dtype=np.float32).reshape(4)
        base = np.asarray(base_action, dtype=np.float32).reshape(3)
        row = np.asarray((*state.tolist(), *base.tolist(), float(target_speed)), dtype=np.float32)
        self.rows.append(row)
        raw = np.stack(tuple(self.rows), axis=0).reshape(-1)
        normalized = (torch.from_numpy(raw).to(self.device) - self.x_mean) / self.x_std
        absolute_z = normalized.abs()
        with torch.inference_mode():
            output = self.model(normalized) * self.y_std + self.y_mean
        values = output.detach().cpu().numpy()
        prediction = dict(zip(self.output_names, values.astype(float).tolist()))
        # Travel must be causal and non-decreasing across the three horizons.
        previous = 0.0
        for horizon in (1, 4, 8):
            name = f"travel_h{horizon}"
            value = max(float(prediction[name]), previous)
            prediction[name] = value
            previous = value
        report = {
            "temporal_feature_max_z": float(absolute_z.max()),
            "temporal_feature_ood_fraction": float(torch.mean((absolute_z >= 4.0).float())),
            "temporal_reference_ood": bool(
                float(absolute_z.max()) > 5.0
                or float(torch.mean((absolute_z >= 4.0).float())) > 0.10
            ),
        }
        return prediction, report
