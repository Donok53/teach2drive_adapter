from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .train_paired_vehicle_dynamics import VehicleHorizonDynamics


class PairedVehicleDynamicsAdapter:
    """Invert target dynamics to reproduce the frozen source control response."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: torch.device,
        grid_size: int = 25,
        regularization: float = 0.02,
        minimum_steer_speed: float = 0.5,
        allow_brake_inverse: bool = False,
        longitudinal_tracking_only: bool = False,
        response_tracking_only: bool = False,
        maximum_throttle_delta: float | None = None,
        tracking_horizon: int | None = None,
        candidate_hold_steps: int | None = None,
        virtual_source: bool = False,
        hint_as_center: bool = False,
        maximum_steer_delta: float | None = None,
        virtual_source_anchor: float = 0.0,
        fixed_delta_seconds: float = 0.05,
    ) -> None:
        payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        self.mode = str(payload.get("mode", "separate_forward_models"))
        self.history = int(payload["spec"]["history"])
        self.horizon = int(payload["spec"]["horizon"])
        self.state_history_length = int(payload["spec"].get("state_history", 0))
        self.grid_size = max(int(grid_size), 3)
        self.regularization = float(regularization)
        self.minimum_steer_speed = float(minimum_steer_speed)
        self.allow_brake_inverse = bool(allow_brake_inverse)
        self.longitudinal_tracking_only = bool(longitudinal_tracking_only)
        self.response_tracking_only = bool(response_tracking_only)
        self.maximum_throttle_delta = (
            None if maximum_throttle_delta is None
            else max(float(maximum_throttle_delta), 0.0)
        )
        self.tracking_horizon = (
            None if tracking_horizon is None else int(tracking_horizon)
        )
        self.candidate_hold_steps = (
            self.horizon if candidate_hold_steps is None
            else int(np.clip(candidate_hold_steps, 1, self.horizon))
        )
        self.virtual_source = bool(virtual_source)
        self.hint_as_center = bool(hint_as_center)
        self.maximum_steer_delta = (
            None if maximum_steer_delta is None
            else max(float(maximum_steer_delta), 0.0)
        )
        self.virtual_source_anchor = float(np.clip(virtual_source_anchor, 0.0, 1.0))
        self.fixed_delta_seconds = max(float(fixed_delta_seconds), 1e-4)
        self.device = device
        self.output_names = tuple(payload.get("output_names", ("speed_delta", "yaw_rate")))
        self.state_dim = int(payload.get(
            "state_dim", int(payload["input_dim"]) - 3 * self.history - 3 * self.horizon,
        ))
        output_dim = int(payload.get("output_dim", len(self.output_names)))
        self.source_model = None
        self.gap_model = None
        if self.mode == "paired_response_gap":
            self.gap_model = VehicleHorizonDynamics(
                int(payload["input_dim"]), int(payload["spec"]["hidden_dim"]), output_dim,
            ).to(device)
            self.gap_model.load_state_dict(payload["gap_state"])
            self.gap_model.eval()
        else:
            self.source_model = VehicleHorizonDynamics(
                int(payload["input_dim"]), int(payload["spec"]["hidden_dim"]), output_dim,
            ).to(device)
            self.source_model.load_state_dict(payload["source_state"])
            self.source_model.eval()
        self.target_model = VehicleHorizonDynamics(
            int(payload["input_dim"]), int(payload["spec"]["hidden_dim"]), output_dim,
        ).to(device)
        self.target_model.load_state_dict(payload["target_state"])
        self.target_model.eval()
        self.x_mean = torch.as_tensor(payload["x_mean"], dtype=torch.float32, device=device)
        self.x_std = torch.as_tensor(payload["x_std"], dtype=torch.float32, device=device)
        self.y_mean = torch.as_tensor(payload["y_mean"], dtype=torch.float32, device=device)
        self.y_std = torch.as_tensor(payload["y_std"], dtype=torch.float32, device=device)
        self.gap_mean = torch.as_tensor(
            payload.get("gap_mean", np.zeros(output_dim, dtype=np.float32)),
            dtype=torch.float32,
            device=device,
        )
        self.gap_std = torch.as_tensor(
            payload.get("gap_std", payload["y_std"]),
            dtype=torch.float32,
            device=device,
        )
        # A tiny gap variance must not make the inverse amplify model noise.
        self.tracking_std = torch.maximum(self.gap_std, 0.1 * self.y_std).clamp_min(1e-4)
        zero = np.zeros(3, dtype=np.float32)
        self.source_history: deque[np.ndarray] = deque((zero.copy() for _ in range(self.history)), maxlen=self.history)
        self.target_history: deque[np.ndarray] = deque((zero.copy() for _ in range(self.history)), maxlen=self.history)
        zero_state = np.zeros(self.state_dim, dtype=np.float32)
        self.state_history: deque[np.ndarray] = deque(
            (zero_state.copy() for _ in range(self.state_history_length)),
            maxlen=self.state_history_length or None,
        )
        self.source_state_history: deque[np.ndarray] = deque(
            (zero_state.copy() for _ in range(self.state_history_length)),
            maxlen=self.state_history_length or None,
        )
        self.virtual_source_state: np.ndarray | None = None

    def _features(
        self, state: np.ndarray, state_past: np.ndarray, past: np.ndarray, future: np.ndarray,
    ) -> torch.Tensor:
        raw = np.concatenate(
            (state.reshape(-1), state_past.reshape(-1), past.reshape(-1), future.reshape(-1)),
        ).astype(np.float32)
        return ((torch.from_numpy(raw).to(self.device) - self.x_mean) / self.x_std).clamp(-8.0, 8.0)

    def _predict(self, model: VehicleHorizonDynamics, features: torch.Tensor) -> torch.Tensor:
        return model(features) * self.y_std + self.y_mean

    def _predict_gap(self, features: torch.Tensor) -> torch.Tensor:
        if self.gap_model is None:
            raise RuntimeError("This checkpoint has no paired response-gap model")
        return self.gap_model(features) * self.gap_std + self.gap_mean

    @torch.inference_mode()
    def adapt(
        self,
        speed: float,
        yaw_rate: float,
        base_steer: float,
        base_throttle: float,
        base_brake: float,
        blend: float = 1.0,
        target_steer_hint: float | None = None,
        target_throttle_hint: float | None = None,
        target_brake_hint: float | None = None,
        longitudinal_acceleration: float = 0.0,
        lateral_acceleration: float = 0.0,
    ) -> dict[str, Any]:
        state_values = [
            float(speed), float(yaw_rate),
            float(longitudinal_acceleration), float(lateral_acceleration),
        ]
        state = np.asarray(state_values[:self.state_dim], dtype=np.float32)
        if self.virtual_source_state is None:
            self.virtual_source_state = state.copy()
        base = np.asarray([base_steer, base_throttle, base_brake], dtype=np.float32)
        source_past = np.stack(tuple(self.source_history), axis=0)
        target_past = np.stack(tuple(self.target_history), axis=0)
        state_past = (
            np.stack(tuple(self.state_history), axis=0)
            if self.state_history_length else np.empty((0, self.state_dim), dtype=np.float32)
        )
        source_state_past = (
            np.stack(tuple(self.source_state_history), axis=0)
            if self.state_history_length else np.empty((0, self.state_dim), dtype=np.float32)
        )
        source_future = np.repeat(base[None], self.horizon, axis=0)
        target_base_features = self._features(
            state, state_past, target_past, source_future,
        )
        base_feature_abs_z = target_base_features.abs()
        base_feature_max_z = float(base_feature_abs_z.max().item())
        base_feature_ood_fraction = float(
            torch.mean((base_feature_abs_z >= 4.0).to(torch.float32)).item()
        )
        gap = None
        if self.mode == "paired_response_gap":
            target_base = self._predict(self.target_model, target_base_features)
            gap = self._predict_gap(target_base_features)
            desired = target_base + gap
        else:
            if self.source_model is None:
                raise RuntimeError("Separate dynamics checkpoint has no source model")
            source_state = self.virtual_source_state if self.virtual_source else state
            source_states = source_state_past if self.virtual_source else state_past
            desired = self._predict(
                self.source_model,
                self._features(source_state, source_states, source_past, source_future),
            )

        if target_steer_hint is not None and not self.hint_as_center:
            steer_grid = np.asarray([np.clip(float(target_steer_hint), -1.0, 1.0)], dtype=np.float32)
        elif abs(float(speed)) < self.minimum_steer_speed:
            # Steering response is unobservable at standstill.  An inverse model
            # can otherwise exploit tiny prediction noise and pick arbitrary
            # full-wheel commands before the vehicle starts moving.
            steer_center = base_steer if target_steer_hint is None else target_steer_hint
            steer_grid = np.asarray([np.clip(float(steer_center), -1.0, 1.0)], dtype=np.float32)
        else:
            steer_center = base_steer if target_steer_hint is None else target_steer_hint
            steer_radius = 0.65 if self.maximum_steer_delta is None else self.maximum_steer_delta
            steer_low = max(-1.0, float(steer_center) - steer_radius)
            steer_high = min(1.0, float(steer_center) + steer_radius)
            steer_grid = np.unique(np.append(
                np.linspace(steer_low, steer_high, self.grid_size), float(steer_center),
            ))
        if base_brake >= 0.5 and not self.allow_brake_inverse:
            throttle_grid = np.asarray([0.0], dtype=np.float32)
            brake_value = 1.0
        else:
            throttle_center = base_throttle if target_throttle_hint is None else target_throttle_hint
            throttle_radius = 0.65 if self.maximum_throttle_delta is None else self.maximum_throttle_delta
            throttle_low = max(0.0, float(throttle_center) - throttle_radius)
            throttle_high = min(1.0, float(throttle_center) + throttle_radius)
            throttle_grid = np.unique(np.append(
                np.linspace(throttle_low, throttle_high, self.grid_size), float(throttle_center),
            ))
            brake_value = 0.0
        if target_throttle_hint is not None and brake_value < 0.5:
            throttle_grid = np.unique(np.append(throttle_grid, np.clip(float(target_throttle_hint), 0.0, 1.0)))
        steer_mesh, throttle_mesh = np.meshgrid(steer_grid, throttle_grid, indexing="ij")
        candidates = np.stack(
            (steer_mesh.reshape(-1), throttle_mesh.reshape(-1), np.full(steer_mesh.size, brake_value)), axis=1,
        ).astype(np.float32)
        if self.allow_brake_inverse:
            brake_candidates = np.stack(
                (
                    steer_grid,
                    np.zeros_like(steer_grid),
                    np.ones_like(steer_grid),
                ),
                axis=1,
            ).astype(np.float32)
            candidates = np.unique(np.concatenate((candidates, brake_candidates), axis=0), axis=0)
        state_batch = np.repeat(state[None], len(candidates), axis=0)
        state_past_batch = np.repeat(state_past[None], len(candidates), axis=0)
        past_batch = np.repeat(target_past[None], len(candidates), axis=0)
        future_batch = np.repeat(source_future[None], len(candidates), axis=0)
        future_batch[:, :self.candidate_hold_steps, :] = candidates[:, None, :]
        raw = np.concatenate(
            (
                state_batch,
                state_past_batch.reshape(len(candidates), -1),
                past_batch.reshape(len(candidates), -1),
                future_batch.reshape(len(candidates), -1),
            ),
            axis=1,
        )
        normalized = ((torch.from_numpy(raw).to(self.device) - self.x_mean) / self.x_std).clamp(-8.0, 8.0)
        prediction = self._predict(self.target_model, normalized)
        tracking_std = (
            self.tracking_std if self.mode == "paired_response_gap"
            else self.y_std.clamp_min(1e-4)
        )
        normalized_error = (prediction - desired[None]) / tracking_std
        if self.longitudinal_tracking_only and target_steer_hint is not None:
            # Steering is supplied by an independently calibrated lateral
            # response map.  Throttle must not compensate for remaining yaw
            # model error; it should reproduce only longitudinal response.
            longitudinal_indices = [
                index for index, name in enumerate(self.output_names)
                if name.startswith("forward_displacement") or name.startswith("speed_delta")
            ]
            if self.tracking_horizon is not None:
                suffix = f"_h{self.tracking_horizon}"
                longitudinal_indices = [
                    index for index in longitudinal_indices
                    if self.output_names[index].endswith(suffix)
                ]
            if not longitudinal_indices:
                raise ValueError("Checkpoint has no longitudinal response outputs")
            tracking = torch.mean(normalized_error[:, longitudinal_indices].square(), dim=1)
        elif self.virtual_source or self.response_tracking_only:
            response_indices = [
                index for index, name in enumerate(self.output_names)
                if name.startswith("speed_delta") or name.startswith("yaw_rate")
            ]
            if self.tracking_horizon is not None:
                suffix = f"_h{self.tracking_horizon}"
                response_indices = [
                    index for index in response_indices
                    if self.output_names[index].endswith(suffix)
                ]
            if not response_indices:
                raise ValueError("Checkpoint has no causal speed/yaw response outputs")
            tracking = torch.mean(normalized_error[:, response_indices].square(), dim=1)
        else:
            tracking = torch.mean(normalized_error.square(), dim=1)
        candidate_tensor = torch.from_numpy(candidates).to(self.device)
        action_scale = torch.tensor([0.65, 0.65, 1.0], device=self.device)
        regularization_center = base.copy()
        if target_steer_hint is not None:
            regularization_center[0] = np.clip(float(target_steer_hint), -1.0, 1.0)
        if target_throttle_hint is not None:
            regularization_center[1] = np.clip(float(target_throttle_hint), 0.0, 1.0)
        if target_brake_hint is not None and self.allow_brake_inverse:
            regularization_center[2] = np.clip(float(target_brake_hint), 0.0, 1.0)
            if regularization_center[2] >= 0.5:
                regularization_center[1] = 0.0
        action_delta = (candidate_tensor - torch.from_numpy(regularization_center).to(self.device)) / action_scale
        objective = tracking + self.regularization * torch.mean(action_delta.square(), dim=1)
        index = int(torch.argmin(objective).item())
        base_distance = np.sum((candidates - base[None]) ** 2, axis=1)
        base_index = int(np.argmin(base_distance))
        base_objective = float(objective[base_index].item())
        selected_objective = float(objective[index].item())
        selected = candidates[index]
        blend_center = regularization_center if self.hint_as_center else base
        applied = blend_center + float(blend) * (selected - blend_center)
        applied[0] = np.clip(applied[0], -1.0, 1.0)
        applied[1] = np.clip(applied[1], 0.0, 1.0)
        applied[2] = np.clip(applied[2], 0.0, 1.0) if self.allow_brake_inverse else base[2]
        if self.maximum_throttle_delta is not None:
            throttle_center = float(blend_center[1])
            applied[1] = np.clip(
                applied[1],
                max(0.0, throttle_center - self.maximum_throttle_delta),
                min(1.0, throttle_center + self.maximum_throttle_delta),
            )
        if applied[2] >= 0.5:
            applied[1] = 0.0
        self.source_history.append(base.copy())
        self.target_history.append(applied.copy())
        if self.state_history_length:
            self.state_history.append(state.copy())
        desired_by_name = dict(zip(self.output_names, desired.detach().cpu().tolist()))
        predicted_by_name = dict(zip(self.output_names, prediction[index].detach().cpu().tolist()))
        def response_value(values: dict[str, float], name: str) -> float:
            if name in values:
                return float(values[name])
            if self.tracking_horizon is not None:
                tracked_name = f"{name}_h{self.tracking_horizon}"
                if tracked_name in values:
                    return float(values[tracked_name])
            matches = [
                (int(key.rsplit("_h", 1)[1]), value)
                for key, value in values.items()
                if key.startswith(f"{name}_h") and key.rsplit("_h", 1)[1].isdigit()
            ]
            return float(max(matches)[1]) if matches else 0.0
        virtual_source_before = self.virtual_source_state.copy()
        if self.virtual_source:
            if self.horizon != 1:
                raise ValueError("Virtual-source rollout requires a one-step dynamics checkpoint")
            next_source = virtual_source_before.copy()
            speed_delta = response_value(desired_by_name, "speed_delta")
            source_yaw_rate = response_value(desired_by_name, "yaw_rate")
            next_source[0] = max(0.0, float(next_source[0]) + speed_delta)
            if self.state_dim > 1:
                next_source[1] = source_yaw_rate
            if self.state_dim > 2:
                next_source[2] = speed_delta / self.fixed_delta_seconds
            if self.state_dim > 3:
                next_source[3] = float(next_source[0]) * source_yaw_rate
            if self.virtual_source_anchor > 0.0:
                next_source = (
                    (1.0 - self.virtual_source_anchor) * next_source
                    + self.virtual_source_anchor * state
                ).astype(np.float32)
            if self.state_history_length:
                self.source_state_history.append(virtual_source_before.copy())
            self.virtual_source_state = next_source

        result = {
            "steer": float(selected[0]), "throttle": float(selected[1]), "brake": float(selected[2]),
            "applied_steer": float(applied[0]), "applied_throttle": float(applied[1]), "applied_brake": float(applied[2]),
            "desired_speed_delta": response_value(desired_by_name, "speed_delta"),
            "desired_yaw_rate": response_value(desired_by_name, "yaw_rate"),
            "predicted_speed_delta": response_value(predicted_by_name, "speed_delta"),
            "predicted_yaw_rate": response_value(predicted_by_name, "yaw_rate"),
            "desired_response": desired_by_name, "predicted_response": predicted_by_name,
            "objective": selected_objective,
            "base_objective": base_objective,
            "objective_improvement": max(base_objective - selected_objective, 0.0),
            "base_feature_max_z": base_feature_max_z,
            "base_feature_ood_fraction": base_feature_ood_fraction,
            "candidate_count": int(len(candidates)),
            "maximum_throttle_delta": self.maximum_throttle_delta,
            "maximum_steer_delta": self.maximum_steer_delta,
            "tracking_horizon": self.tracking_horizon,
            "candidate_hold_steps": self.candidate_hold_steps,
            "virtual_source": self.virtual_source,
            "hint_as_center": self.hint_as_center,
            "virtual_source_state_before": virtual_source_before.tolist(),
            "virtual_source_state_after": self.virtual_source_state.tolist(),
        }
        if gap is not None:
            result["predicted_response_gap"] = dict(
                zip(self.output_names, gap.detach().cpu().tolist()),
            )
        return result
