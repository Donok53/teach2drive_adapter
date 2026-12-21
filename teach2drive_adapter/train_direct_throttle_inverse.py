from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .direct_throttle_inverse import DirectThrottleModel


def build_examples(source_path: str, target_path: str, history: int, horizon: int):
    source = np.load(source_path, allow_pickle=True)
    target = np.load(target_path, allow_pickle=True)
    episode_length = int(np.bincount(target["episode"]).max())
    variants = 5
    if episode_length != 24 or len(np.unique(target["episode"])) % variants:
        raise ValueError("unexpected calibration episode layout")
    groups = len(np.unique(target["episode"])) // variants

    def grouped(data, key):
        value = data[key]
        return value.reshape(groups, variants, episode_length, *value.shape[1:])

    source_state = grouped(source, "state")
    target_state = grouped(target, "state")
    target_control = grouped(target, "control")
    target_base = grouped(target, "base_control")
    target_variant = grouped(target, "variant")
    expected = np.asarray(["base", "steer_plus", "steer_minus", "throttle_plus", "throttle_minus"])
    if not np.all(target_variant[:, :, 0] == expected[None]):
        raise ValueError("calibration variants are not grouped in the expected order")

    start = history
    source_response = source_state[:, 0, start + horizon, 0] - source_state[:, 0, start, 0]
    target_responses = np.stack([
        target_state[:, 4, start + horizon, 0] - target_state[:, 4, start, 0],
        target_state[:, 0, start + horizon, 0] - target_state[:, 0, start, 0],
        target_state[:, 3, start + horizon, 0] - target_state[:, 3, start, 0],
    ], axis=1)
    perturbations = np.asarray([-0.08, 0.0, 0.08], dtype=np.float32)
    labels = np.zeros(groups, dtype=np.float32)
    identifiable = np.zeros(groups, dtype=bool)
    response_gap = source_response - target_responses[:, 1]
    for index, (desired, responses) in enumerate(zip(source_response, target_responses)):
        if abs(float(response_gap[index])) < 0.02:
            identifiable[index] = True
            labels[index] = 0.0
            continue
        order = np.argsort(responses)
        ordered_response = responses[order]
        ordered_delta = perturbations[order]
        bracketed = ordered_response[0] <= desired <= ordered_response[-1]
        responsive = abs(float(responses[2] - responses[0])) >= 0.01
        if bracketed and responsive:
            identifiable[index] = True
            labels[index] = float(np.interp(desired, ordered_response, ordered_delta))

    base_control = target_base[:, 0, start]
    identifiable &= base_control[:, 2] < 0.5
    labels = np.clip(labels, -0.04, 0.04)
    features = np.concatenate((
        target_state[:, 0, start],
        target_state[:, 0, start - history:start].reshape(groups, -1),
        target_control[:, 0, start - history:start].reshape(groups, -1),
        base_control,
    ), axis=1).astype(np.float32)
    trace_id = grouped(target, "trace_id")[:, 0, 0]
    return features[identifiable], labels[identifiable], trace_id[identifiable], {
        "groups": groups,
        "identifiable": int(identifiable.sum()),
        "nonzero": int(np.sum(np.abs(labels[identifiable]) > 1e-5)),
        "excluded": int((~identifiable).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--ensemble", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--maximum-delta", type=float, default=0.04)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    x, y, groups, report = build_examples(args.source, args.target, args.history, args.horizon)
    validation = groups % 5 == 0
    training = ~validation
    x_mean = x[training].mean(0)
    x_std = x[training].std(0).clip(1e-4)
    xn = ((x - x_mean) / x_std).astype(np.float32)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    xt = torch.from_numpy(xn).to(device)
    yt = torch.from_numpy(y).to(device)
    model_states = []
    validation_predictions = []
    for member in range(args.ensemble):
        torch.manual_seed(4100 + member)
        rng = np.random.default_rng(4100 + member)
        train_ids = np.flatnonzero(training)
        bootstrap = rng.choice(train_ids, size=len(train_ids), replace=True)
        model = DirectThrottleModel(x.shape[1], args.hidden_dim, args.maximum_delta).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_loss = float("inf")
        best_state = None
        stale = 0
        for _ in range(args.epochs):
            model.train()
            prediction = model(xt[bootstrap])
            weights = torch.where(yt[bootstrap].abs() > 1e-5, 4.0, 1.0)
            loss = torch.mean(weights * nn.functional.smooth_l1_loss(
                prediction, yt[bootstrap], reduction="none", beta=0.01,
            ))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.inference_mode():
                val_loss = float(nn.functional.l1_loss(model(xt[validation]), yt[validation]))
            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= 40:
                    break
        model.load_state_dict(best_state)
        model.eval()
        model_states.append({key: value.detach().cpu() for key, value in best_state.items()})
        with torch.inference_mode():
            validation_predictions.append(model(xt[validation]).cpu().numpy())

    ensemble_prediction = np.stack(validation_predictions)
    ensemble_std = ensemble_prediction.std(0)
    reference = torch.from_numpy(xn[training])
    validation_tensor = torch.from_numpy(xn[validation])
    validation_distance = (
        torch.cdist(validation_tensor, reference).min(dim=1).values.numpy() / np.sqrt(x.shape[1])
    )
    maximum_ensemble_std = max(float(np.quantile(ensemble_std, 0.95)), 0.003)
    maximum_distance = float(np.quantile(validation_distance, 0.95))
    mean_prediction = ensemble_prediction.mean(0)
    payload = {
        "model_states": model_states,
        "input_dim": int(x.shape[1]),
        "hidden_dim": int(args.hidden_dim),
        "history": int(args.history),
        "state_dim": 4,
        "maximum_delta": float(args.maximum_delta),
        "maximum_ensemble_std": maximum_ensemble_std,
        "maximum_distance": maximum_distance,
        "x_mean": torch.from_numpy(x_mean),
        "x_std": torch.from_numpy(x_std),
        "reference_features": torch.from_numpy(xn[training]),
        "metadata": {
            **report,
            "train": int(training.sum()),
            "validation": int(validation.sum()),
            "validation_mae": float(np.mean(np.abs(mean_prediction - y[validation]))),
            "validation_zero_mae": float(np.mean(np.abs(mean_prediction[np.abs(y[validation]) < 1e-5]))),
            "maximum_ensemble_std": maximum_ensemble_std,
            "maximum_distance": maximum_distance,
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps(payload["metadata"], indent=2), flush=True)


if __name__ == "__main__":
    main()
