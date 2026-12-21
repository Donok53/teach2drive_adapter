from __future__ import annotations

import torch
from torch import nn


TARGET_SPEEDS = (0.0, 4.0, 8.0, 10.0, 13.88888888, 16.0, 17.77777777, 20.0)


class AdvantageFilteredBehaviorAdapter(nn.Module):
    """Expert-guided route/speed residuals with independent confidence gates."""

    def __init__(
        self,
        input_dim: int = 37,
        hidden_dim: int = 128,
        checkpoint_points: int = 10,
        speed_bins: int = 8,
        maximum_checkpoint_residual: float = 2.0,
        maximum_speed_logit_residual: float = 2.0,
    ) -> None:
        super().__init__()
        self.checkpoint_points = int(checkpoint_points)
        self.speed_bins = int(speed_bins)
        self.maximum_checkpoint_residual = float(maximum_checkpoint_residual)
        self.maximum_speed_logit_residual = float(maximum_speed_logit_residual)
        output_dim = 2 * self.checkpoint_points + self.speed_bins + 2
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), output_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.net[-1].bias.data[-2:] = -2.0

    def forward(
        self,
        normalized_features: torch.Tensor,
        base_checkpoint: torch.Tensor,
        base_speed_probabilities: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        raw = self.net(normalized_features)
        checkpoint_end = 2 * self.checkpoint_points
        speed_end = checkpoint_end + self.speed_bins
        checkpoint_delta = torch.tanh(raw[:, :checkpoint_end]).reshape(
            -1, self.checkpoint_points, 2
        ) * self.maximum_checkpoint_residual
        speed_delta = torch.tanh(raw[:, checkpoint_end:speed_end]) * self.maximum_speed_logit_residual
        route_gate = torch.sigmoid(raw[:, speed_end : speed_end + 1])
        speed_gate = torch.sigmoid(raw[:, speed_end + 1 : speed_end + 2])
        checkpoint = base_checkpoint + route_gate.unsqueeze(-1) * checkpoint_delta
        base_log_probability = torch.log(base_speed_probabilities.clamp_min(1e-6))
        speed_logits = base_log_probability + speed_gate * speed_delta
        speed_probabilities = torch.softmax(speed_logits, dim=1)
        return {
            "checkpoint": checkpoint,
            "speed_logits": speed_logits,
            "speed_probabilities": speed_probabilities,
            "route_gate": route_gate.squeeze(1),
            "speed_gate": speed_gate.squeeze(1),
            "checkpoint_delta": checkpoint_delta,
            "speed_logit_delta": speed_delta,
        }


def twohot_target_speed(values: torch.Tensor) -> torch.Tensor:
    bins = torch.as_tensor(TARGET_SPEEDS, dtype=values.dtype, device=values.device)
    values = values.reshape(-1).clamp(min=float(bins[0]), max=float(bins[-1]))
    upper = torch.searchsorted(bins, values, right=False).clamp(1, len(TARGET_SPEEDS) - 1)
    lower = upper - 1
    lower_value = bins[lower]
    upper_value = bins[upper]
    upper_weight = (values - lower_value) / (upper_value - lower_value).clamp_min(1e-6)
    result = values.new_zeros((len(values), len(TARGET_SPEEDS)))
    result.scatter_(1, lower[:, None], (1.0 - upper_weight)[:, None])
    result.scatter_add_(1, upper[:, None], upper_weight[:, None])
    return result
