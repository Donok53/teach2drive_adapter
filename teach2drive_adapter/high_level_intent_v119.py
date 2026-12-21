from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn


DEFAULT_HORIZONS = (0, 5, 10, 20)  # 20 Hz: now, 0.25 s, 0.5 s, 1.0 s
HAZARD_NAMES = (
    "vehicle_hazard",
    "light_hazard",
    "walker_hazard",
    "stop_sign_hazard",
)


@dataclass(frozen=True)
class ObservationSpec:
    checkpoint_count: int = 10
    maximum_boxes: int = 8

    @property
    def feature_dim(self) -> int:
        # speed, target speed, base steer/throttle/brake, checkpoints, boxes
        return 5 + self.checkpoint_count * 2 + self.maximum_boxes * 9


def _normalized_box(box: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(box), dtype=np.float32).reshape(-1)
    if values.size < 9:
        values = np.pad(values, (0, 9 - values.size))
    values = values[:9]
    scales = np.asarray((50.0, 20.0, 5.0, 3.0, np.pi, 20.0, 1.0, 10.0, 1.0), dtype=np.float32)
    return values / scales


def encode_observation(record: dict[str, Any], spec: ObservationSpec) -> np.ndarray:
    control = record.get("tfpp_control", {})
    scalars = np.asarray(
        (
            float(record.get("ego_speed_mps", 0.0)) / 15.0,
            float(record.get("tfpp_target_speed_mps", 0.0)) / 15.0,
            float(control.get("steer", 0.0)),
            float(control.get("throttle", 0.0)),
            float(control.get("brake", 0.0)),
        ),
        dtype=np.float32,
    )
    checkpoints = np.asarray(record.get("tfpp_checkpoints", []), dtype=np.float32).reshape(-1, 2)
    if len(checkpoints) == 0:
        checkpoints = np.zeros((spec.checkpoint_count, 2), dtype=np.float32)
    elif len(checkpoints) < spec.checkpoint_count:
        checkpoints = np.vstack(
            (checkpoints, np.tile(checkpoints[-1], (spec.checkpoint_count - len(checkpoints), 1)))
        )
    checkpoints = checkpoints[: spec.checkpoint_count] / 20.0

    raw_boxes = [np.asarray(box, dtype=np.float32).reshape(-1) for box in record.get("tfpp_boxes", [])]

    def risk_key(box: np.ndarray) -> tuple[float, float, float]:
        x = float(box[0]) if box.size else 1e3
        y = float(box[1]) if box.size > 1 else 1e3
        score = float(box[8]) if box.size > 8 else 0.0
        # Retain frontal/conflict objects first, while still allowing a few
        # rear objects when the detector returns fewer than maximum_boxes.
        rear_penalty = 100.0 if x < -3.0 else 0.0
        return rear_penalty + max(x, 0.0) + 1.5 * abs(y), abs(y), -score

    raw_boxes.sort(key=risk_key)
    boxes = np.zeros((spec.maximum_boxes, 9), dtype=np.float32)
    for index, box in enumerate(raw_boxes[: spec.maximum_boxes]):
        boxes[index] = _normalized_box(box)
    return np.concatenate((scalars, checkpoints.reshape(-1), boxes.reshape(-1))).astype(np.float32)


class HighLevelIntentNet(nn.Module):
    def __init__(self, input_dim: int, horizon_count: int, hazard_count: int, hidden_dim: int = 160):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
        )
        self.speed_head = nn.Linear(hidden_dim // 2, horizon_count)
        self.hazard_head = nn.Linear(hidden_dim // 2, hazard_count + 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(features)
        return self.speed_head(hidden), self.hazard_head(hidden)


class HighLevelIntentEnsemble:
    def __init__(self, checkpoint: str | Path, device: str | torch.device = "cpu"):
        try:
            payload = torch.load(
                Path(checkpoint).expanduser(),
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            payload = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
        self.device = torch.device(device)
        self.spec = ObservationSpec(**payload["observation_spec"])
        self.horizons = tuple(int(value) for value in payload["horizons"])
        self.feature_mean = np.asarray(payload["feature_mean"], dtype=np.float32)
        self.feature_std = np.asarray(payload["feature_std"], dtype=np.float32)
        self.speed_mean = np.asarray(payload["speed_mean"], dtype=np.float32)
        self.speed_std = np.asarray(payload["speed_std"], dtype=np.float32)
        self.thresholds = dict(payload.get("thresholds", {}))
        self.models: list[HighLevelIntentNet] = []
        for state in payload["ensemble_states"]:
            model = HighLevelIntentNet(
                self.spec.feature_dim,
                len(self.horizons),
                len(HAZARD_NAMES),
                int(payload["hidden_dim"]),
            )
            model.load_state_dict(state)
            model.to(self.device).eval()
            self.models.append(model)

    @torch.inference_mode()
    def predict(self, record: dict[str, Any]) -> dict[str, Any]:
        feature = encode_observation(record, self.spec)
        normalized = (feature - self.feature_mean) / self.feature_std
        tensor = torch.from_numpy(normalized[None]).to(self.device)
        speeds, hazards = [], []
        for model in self.models:
            speed_z, hazard_logits = model(tensor)
            speed = speed_z.cpu().numpy()[0] * self.speed_std + self.speed_mean
            speeds.append(np.maximum(speed, 0.0))
            hazards.append(torch.sigmoid(hazard_logits).cpu().numpy()[0])
        speed_stack = np.stack(speeds)
        hazard_stack = np.stack(hazards)
        return {
            "target_speed_mean": speed_stack.mean(0),
            "target_speed_std": speed_stack.std(0),
            "hazard_probability": hazard_stack.mean(0),
            "hazard_probability_std": hazard_stack.std(0),
            "normalized_distance": float(np.sqrt(np.mean(np.square(normalized)))),
        }
