from __future__ import annotations

import torch
from torch import nn


TARGET_SPEEDS = (0.0, 4.0, 8.0, 10.0, 13.88888888, 16.0, 17.77777777, 20.0)


def compose_policy_features(
    checkpoint: torch.Tensor,
    speed_probabilities: torch.Tensor,
    ego_speed: torch.Tensor,
    target_point: torch.Tensor,
    command: torch.Tensor,
) -> torch.Tensor:
    """Deployment-available inputs after the three-member TFv5 ensemble."""

    return torch.cat(
        (
            checkpoint.flatten(1),
            speed_probabilities,
            ego_speed.reshape(-1, 1),
            target_point.reshape(-1, 2),
            command.reshape(-1, 6),
        ),
        dim=1,
    )


class EnsembleExpertTrajectoryAdapter(nn.Module):
    """One gated residual after TFv5 ensemble averaging.

    This is intentionally not checkpoint/member specific.  The three frozen
    TFv5 members first produce the same averaged checkpoint and speed
    distribution used by the released agent.  A single Tesla adapter then
    corrects those controller inputs.
    """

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
        output_dim = 2 * self.checkpoint_points + self.speed_bins + 1
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), output_dim),
        )
        # Identity at initialization: a failed or interrupted training cannot
        # silently perturb the already validated sensor policy.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.net[-1].bias.data[-1] = -2.0

    def forward(
        self,
        normalized_features: torch.Tensor,
        base_checkpoint: torch.Tensor,
        base_speed_probabilities: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        raw = self.net(normalized_features)
        checkpoint_end = 2 * self.checkpoint_points
        checkpoint_delta = torch.tanh(raw[:, :checkpoint_end]).reshape(
            -1, self.checkpoint_points, 2
        ) * self.maximum_checkpoint_residual
        speed_delta = torch.tanh(
            raw[:, checkpoint_end : checkpoint_end + self.speed_bins]
        ) * self.maximum_speed_logit_residual
        gate = torch.sigmoid(raw[:, -1:])
        checkpoint = base_checkpoint + gate.unsqueeze(-1) * checkpoint_delta
        base_log_probability = torch.log(base_speed_probabilities.clamp_min(1e-6))
        speed_logits = base_log_probability + gate * speed_delta
        speed_probabilities = torch.softmax(speed_logits, dim=1)
        return {
            "checkpoint": checkpoint,
            "speed_logits": speed_logits,
            "speed_probabilities": speed_probabilities,
            "gate": gate.squeeze(1),
            "checkpoint_delta": checkpoint_delta,
            "speed_logit_delta": speed_delta,
        }


def twohot_target_speed(
    values: torch.Tensor,
    target_speeds: tuple[float, ...] = TARGET_SPEEDS,
) -> torch.Tensor:
    """Encode a continuous expert target speed on TFv5's released bins."""

    bins = torch.as_tensor(target_speeds, dtype=values.dtype, device=values.device)
    values = values.reshape(-1).clamp(min=float(bins[0]), max=float(bins[-1]))
    upper = torch.searchsorted(bins, values, right=False).clamp(1, len(target_speeds) - 1)
    lower = upper - 1
    low_value = bins[lower]
    high_value = bins[upper]
    upper_weight = (values - low_value) / (high_value - low_value).clamp_min(1e-6)
    output = values.new_zeros((len(values), len(target_speeds)))
    output.scatter_(1, lower[:, None], (1.0 - upper_weight)[:, None])
    output.scatter_add_(1, upper[:, None], upper_weight[:, None])
    return output
