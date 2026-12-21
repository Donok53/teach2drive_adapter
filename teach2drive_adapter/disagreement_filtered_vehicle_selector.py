from __future__ import annotations

import torch
from torch import nn


class DisagreementFilteredVehicleSelector(nn.Module):
    """Select how much of a frozen Filtered-Vehicle proposal to apply."""

    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -1.5)

    def forward(
        self,
        normalized_features: torch.Tensor,
        base_checkpoint: torch.Tensor,
        base_speed_probability: torch.Tensor,
        filtered_checkpoint: torch.Tensor,
        filtered_speed_probability: torch.Tensor,
        maximum_route_residual: float,
    ) -> dict[str, torch.Tensor]:
        gates = torch.sigmoid(self.net(normalized_features))
        route_gate = gates[:, 0]
        speed_gate = gates[:, 1]
        route_delta = (filtered_checkpoint - base_checkpoint).clamp(
            min=-float(maximum_route_residual),
            max=float(maximum_route_residual),
        )
        speed_delta = filtered_speed_probability - base_speed_probability
        checkpoint = base_checkpoint + route_gate[:, None, None] * route_delta
        speed_probability = (
            base_speed_probability + speed_gate[:, None] * speed_delta
        ).clamp_min(1e-6)
        speed_probability = speed_probability / speed_probability.sum(1, keepdim=True)
        return {
            "checkpoint": checkpoint,
            "speed_probability": speed_probability,
            "route_gate": route_gate,
            "speed_gate": speed_gate,
            "route_delta": route_delta,
            "speed_delta": speed_delta,
        }
