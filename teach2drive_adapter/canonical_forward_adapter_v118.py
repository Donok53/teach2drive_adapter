from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn


class ResponseModel(nn.Module):
    """Small ensemble member used for both desired- and vehicle-response models."""

    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class _Ensemble:
    def __init__(self, payload: dict, prefix: str, device: torch.device) -> None:
        self.device = device
        self.input_dim = int(payload[f"{prefix}_input_dim"])
        self.x_mean = torch.as_tensor(
            payload[f"{prefix}_x_mean"], dtype=torch.float32, device=device
        )
        self.x_std = torch.as_tensor(
            payload[f"{prefix}_x_std"], dtype=torch.float32, device=device
        )
        self.y_mean = float(payload[f"{prefix}_y_mean"])
        self.y_std = float(payload[f"{prefix}_y_std"])
        self.reference = torch.as_tensor(
            payload[f"{prefix}_reference_features"], dtype=torch.float32, device=device
        )
        self.maximum_std = float(payload[f"{prefix}_maximum_ensemble_std"])
        self.maximum_distance = float(payload[f"{prefix}_maximum_distance"])
        self.models: list[ResponseModel] = []
        for state_dict in payload[f"{prefix}_model_states"]:
            model = ResponseModel(self.input_dim, int(payload["hidden_dim"])).to(device)
            model.load_state_dict(state_dict)
            model.eval()
            self.models.append(model)

    @torch.inference_mode()
    def predict(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.asarray(raw, dtype=np.float32)
        if values.ndim == 1:
            values = values[None]
        normalized = (torch.from_numpy(values).to(self.device) - self.x_mean) / self.x_std
        members = torch.stack([model(normalized) for model in self.models])
        members = self.y_mean + self.y_std * members
        mean = members.mean(0)
        std = members.std(0, unbiased=False)
        distance = torch.cdist(normalized, self.reference).min(dim=1).values
        distance = distance / np.sqrt(self.input_dim)
        return (
            mean.detach().cpu().numpy(),
            std.detach().cpu().numpy(),
            distance.detach().cpu().numpy(),
        )


class CanonicalForwardAdapter:
    """Canonical desired-motion generator plus a Tesla forward-response MPC.

    The source ensemble turns the explicit TF++ target speed into the response
    that the nominal Lincoln closed loop would have produced.  The Tesla
    ensemble predicts the response to candidate absolute controls.  Solving
    over those candidates each tick avoids accumulating a long-horizon inverse
    correction repeatedly.
    """

    def __init__(self, checkpoint: str | Path, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        if payload.get("schema") != "canonical_forward_adapter_v118":
            raise ValueError("checkpoint is not a v118 canonical-forward adapter")
        self.device = device
        self.history = int(payload["history"])
        self.horizon = int(payload["horizon"])
        self.state_dim = int(payload["state_dim"])
        self.fixed_delta = float(payload["fixed_delta"])
        self.coverage_margin = float(payload["coverage_margin"])
        self.maximum_correction = float(payload.get("maximum_correction", 0.35))
        self.monotonic_tolerance = float(payload.get("monotonic_tolerance", 0.04))
        self.source = _Ensemble(payload, "desired", device)
        self.target = _Ensemble(payload, "forward", device)
        zero_control = np.zeros(3, dtype=np.float32)
        self.control_history = deque(
            (zero_control.copy() for _ in range(self.history)), maxlen=self.history
        )

    def _history(self) -> np.ndarray:
        return np.stack(tuple(self.control_history)).reshape(-1).astype(np.float32)

    def _desired_features(
        self, state: np.ndarray, base_control: np.ndarray, target_speed: float
    ) -> np.ndarray:
        speed = float(state[0])
        values = np.concatenate(
            (
                np.asarray(state[: self.state_dim], dtype=np.float32),
                self._history(),
                np.asarray(base_control, dtype=np.float32),
                np.asarray([target_speed, target_speed - speed], dtype=np.float32),
            )
        ).astype(np.float32)
        if len(values) != self.source.input_dim:
            raise ValueError(
                f"desired feature size {len(values)} != {self.source.input_dim}"
            )
        return values

    def _forward_features(
        self, state: np.ndarray, candidate_controls: np.ndarray
    ) -> np.ndarray:
        controls = np.asarray(candidate_controls, dtype=np.float32)
        if controls.ndim == 1:
            controls = controls[None]
        context = np.concatenate(
            (
                np.asarray(state[: self.state_dim], dtype=np.float32),
                self._history(),
            )
        )
        values = np.concatenate(
            (np.repeat(context[None], len(controls), axis=0), controls), axis=1
        ).astype(np.float32)
        if values.shape[1] != self.target.input_dim:
            raise ValueError(
                f"forward feature size {values.shape[1]} != {self.target.input_dim}"
            )
        return values

    def solve(
        self,
        state: np.ndarray,
        base_control: np.ndarray,
        target_speed: float,
        previous_actuation: float,
        *,
        grid_size: int = 81,
        regularization: float = 0.02,
        previous_regularization: float = 0.01,
    ) -> dict[str, float | bool | str]:
        state = np.asarray(state, dtype=np.float32)
        base_control = np.asarray(base_control, dtype=np.float32)
        base_actuation = float(base_control[1] - base_control[2])

        desired_raw = self._desired_features(state, base_control, float(target_speed))
        desired_mean, desired_std, desired_distance = self.source.predict(desired_raw)
        desired_response = float(desired_mean[0])

        # A source-model extrapolation is never allowed to move away from the
        # explicit canonical target or overshoot it within this horizon.
        speed_error = float(target_speed - state[0])
        if speed_error >= 0.0:
            desired_response = float(np.clip(desired_response, 0.0, speed_error))
        else:
            desired_response = float(np.clip(desired_response, speed_error, 0.0))

        signed_grid = np.linspace(-1.0, 1.0, max(int(grid_size), 9), dtype=np.float32)
        signed_grid = np.unique(
            np.concatenate(
                ((signed_grid, np.asarray([base_actuation], dtype=np.float32)))
            )
        )
        candidates = np.zeros((len(signed_grid), 3), dtype=np.float32)
        candidates[:, 0] = float(base_control[0])
        candidates[:, 1] = np.maximum(signed_grid, 0.0)
        candidates[:, 2] = np.maximum(-signed_grid, 0.0)
        forward_raw = self._forward_features(state, candidates)
        response, response_std, response_distance = self.target.predict(forward_raw)

        # The learned response should be monotone in signed actuation.  The
        # accumulated curve is only used for optimization; the violation still
        # participates in the confidence gate and is logged.
        response_monotone = np.maximum.accumulate(response)
        monotonic_violation = float(max(0.0, -float(np.min(np.diff(response)))))
        costs = (
            np.square(response_monotone - desired_response)
            + float(regularization) * np.square(signed_grid - base_actuation)
            + float(previous_regularization)
            * np.square(signed_grid - float(previous_actuation))
        )
        selected_unbounded = int(np.argmin(costs))
        optimum = float(signed_grid[selected_unbounded])
        optimum = float(
            np.clip(
                optimum,
                base_actuation - self.maximum_correction,
                base_actuation + self.maximum_correction,
            )
        )
        # Confidence must describe the action that can actually be sent after
        # the safety correction bound, not a distant unconstrained grid point.
        selected = int(np.argmin(np.abs(signed_grid - optimum)))

        desired_in_domain = (
            float(desired_std[0]) <= self.source.maximum_std
            and float(desired_distance[0]) <= self.source.maximum_distance
        )
        forward_in_domain = (
            float(response_std[selected]) <= self.target.maximum_std
            and float(response_distance[selected]) <= self.target.maximum_distance
        )
        response_min = float(response_monotone[0])
        response_max = float(response_monotone[-1])
        bracketed = (
            response_min + self.coverage_margin
            <= desired_response
            <= response_max - self.coverage_margin
        )
        monotonic = monotonic_violation <= self.monotonic_tolerance
        confident = bool(desired_in_domain and forward_in_domain and bracketed and monotonic)
        if not desired_in_domain:
            reason = "desired_out_of_distribution"
        elif not forward_in_domain:
            reason = "forward_out_of_distribution"
        elif not monotonic:
            reason = "nonmonotonic_response"
        elif not bracketed:
            reason = "desired_not_bracketed"
        else:
            reason = "confident"
        return {
            "confident": confident,
            "gate_reason": reason,
            "desired_response": desired_response,
            "canonical_target_speed": float(target_speed),
            "speed_error": speed_error,
            "optimum_actuation": optimum,
            "base_actuation": base_actuation,
            "predicted_base_response": float(
                response[int(np.argmin(np.abs(signed_grid - base_actuation)))]
            ),
            "predicted_optimum_response": float(response[selected]),
            "response_min": response_min,
            "response_max": response_max,
            "desired_ensemble_std": float(desired_std[0]),
            "desired_distance": float(desired_distance[0]),
            "forward_ensemble_std": float(response_std[selected]),
            "forward_distance": float(response_distance[selected]),
            "monotonic_violation": monotonic_violation,
            "objective": float(costs[selected]),
        }

    def update(self, applied_control: np.ndarray) -> None:
        self.control_history.append(
            np.asarray(applied_control, dtype=np.float32).copy()
        )
