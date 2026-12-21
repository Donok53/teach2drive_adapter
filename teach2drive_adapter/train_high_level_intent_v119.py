from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .high_level_intent_v119 import (
    DEFAULT_HORIZONS,
    HAZARD_NAMES,
    HighLevelIntentNet,
    ObservationSpec,
    encode_observation,
)


def _load_segments(paths: list[Path]) -> list[list[dict]]:
    segments: list[list[dict]] = []
    for path in paths:
        current: list[dict] = []
        previous_step = None
        previous_route = None
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("schema") != "v119_onpolicy_oracle_shadow_v1":
                continue
            if "oracle_target_speed_mps" not in record:
                continue
            step = int(record.get("step", 0))
            route = record.get("route_xml") or record.get("route_index")
            boundary = (
                current
                and (
                    (previous_step is not None and step <= previous_step)
                    or (route is not None and previous_route is not None and route != previous_route)
                )
            )
            if boundary:
                segments.append(current)
                current = []
            current.append(record)
            previous_step, previous_route = step, route
        if current:
            segments.append(current)
    return [segment for segment in segments if len(segment) > max(DEFAULT_HORIZONS)]


def _examples(segments: list[list[dict]], spec: ObservationSpec):
    features, speeds, hazards, segment_ids = [], [], [], []
    for segment_id, segment in enumerate(segments):
        for index in range(len(segment) - max(DEFAULT_HORIZONS)):
            record = segment[index]
            features.append(encode_observation(record, spec))
            speeds.append(
                [float(segment[index + horizon]["oracle_target_speed_mps"]) for horizon in DEFAULT_HORIZONS]
            )
            context = record.get("oracle_context", {})
            hazard = [float(bool(context.get(name, False))) for name in HAZARD_NAMES]
            future_stop = float(min(speeds[-1]) <= 0.5)
            hazards.append(hazard + [future_stop])
            segment_ids.append(segment_id)
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(speeds, dtype=np.float32),
        np.asarray(hazards, dtype=np.float32),
        np.asarray(segment_ids, dtype=np.int64),
    )


def _split_segments(segment_ids: np.ndarray, val_ratio: float, seed: int):
    unique = np.unique(segment_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    val_count = max(1, int(round(len(unique) * val_ratio)))
    if len(unique) > 1:
        val_count = min(val_count, len(unique) - 1)
    val_segments = set(unique[:val_count].tolist())
    val = np.asarray([value in val_segments for value in segment_ids])
    return np.flatnonzero(~val), np.flatnonzero(val), sorted(val_segments)


def _metrics(pred_speed: np.ndarray, target_speed: np.ndarray, pred_prob: np.ndarray, target_hazard: np.ndarray):
    stop_pred = pred_prob[:, -1] >= 0.5
    stop_true = target_hazard[:, -1] >= 0.5
    tp = int(np.sum(stop_pred & stop_true))
    fp = int(np.sum(stop_pred & ~stop_true))
    fn = int(np.sum(~stop_pred & stop_true))
    return {
        "speed_mae": float(np.mean(np.abs(pred_speed - target_speed))),
        "speed_mae_now": float(np.mean(np.abs(pred_speed[:, 0] - target_speed[:, 0]))),
        "stop_precision": float(tp / max(tp + fp, 1)),
        "stop_recall": float(tp / max(tp + fn, 1)),
        "stop_false_positive_rate": float(fp / max(int(np.sum(~stop_true)), 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v119 Tesla on-policy high-level intent ensemble")
    parser.add_argument("--trace", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ensemble-size", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=160)
    parser.add_argument("--maximum-boxes", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=11901)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    paths = [Path(value).expanduser() for value in args.trace]
    segments = _load_segments(paths)
    if len(segments) < 2:
        raise RuntimeError(f"need at least two completed/partial route segments, found {len(segments)}")
    spec = ObservationSpec(maximum_boxes=args.maximum_boxes)
    features, target_speed, target_hazard, segment_ids = _examples(segments, spec)
    train_ids, val_ids, val_segments = _split_segments(segment_ids, args.val_ratio, args.seed)
    feature_mean = features[train_ids].mean(0)
    feature_std = features[train_ids].std(0).clip(1e-4)
    speed_mean = target_speed[train_ids].mean(0)
    speed_std = target_speed[train_ids].std(0).clip(0.25)
    normalized = ((features - feature_mean) / feature_std).astype(np.float32)
    speed_z = ((target_speed - speed_mean) / speed_std).astype(np.float32)
    positive = target_hazard[train_ids].sum(0)
    negative = len(train_ids) - positive
    positive_weight = np.clip(negative / np.maximum(positive, 1.0), 1.0, 20.0).astype(np.float32)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")

    ensemble_states, reports, val_predictions, val_probabilities = [], [], [], []
    for member in range(args.ensemble_size):
        seed = args.seed + member
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        bootstrap = rng.choice(train_ids, size=len(train_ids), replace=True)
        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(normalized[bootstrap]),
                torch.from_numpy(speed_z[bootstrap]),
                torch.from_numpy(target_hazard[bootstrap]),
                torch.from_numpy(target_speed[bootstrap]),
                torch.from_numpy(features[bootstrap, 1] * 15.0),
            ),
            batch_size=args.batch_size,
            shuffle=True,
        )
        model = HighLevelIntentNet(spec.feature_dim, len(DEFAULT_HORIZONS), len(HAZARD_NAMES), args.hidden_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        pos_weight = torch.from_numpy(positive_weight).to(device)
        best, best_state, stale = float("inf"), None, 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            for batch_x, batch_speed_z, batch_hazard, batch_speed, batch_base in loader:
                batch_x = batch_x.to(device)
                batch_speed_z = batch_speed_z.to(device)
                batch_hazard = batch_hazard.to(device)
                batch_speed = batch_speed.to(device)
                batch_base = batch_base.to(device)
                pred_z, hazard_logits = model(batch_x)
                weight = 1.0 + 2.0 * batch_hazard[:, -1:]
                speed_loss = (nn.functional.smooth_l1_loss(pred_z, batch_speed_z, reduction="none") * weight).mean()
                hazard_loss = nn.functional.binary_cross_entropy_with_logits(
                    hazard_logits, batch_hazard, pos_weight=pos_weight
                )
                pred_speed = pred_z * torch.from_numpy(speed_std).to(device) + torch.from_numpy(speed_mean).to(device)
                agreement = ((batch_speed[:, 0] - batch_base).abs() <= 0.5) & (batch_hazard.sum(1) == 0)
                preservation = (
                    (pred_speed[agreement, 0] - batch_base[agreement]).square().mean()
                    if torch.any(agreement)
                    else pred_speed.sum() * 0.0
                )
                loss = speed_loss + 0.35 * hazard_loss + 0.03 * preservation
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))

            model.eval()
            with torch.inference_mode():
                vx = torch.from_numpy(normalized[val_ids]).to(device)
                pred_z, hazard_logits = model(vx)
                pred = pred_z.cpu().numpy() * speed_std + speed_mean
                probability = torch.sigmoid(hazard_logits).cpu().numpy()
            report = _metrics(np.maximum(pred, 0.0), target_speed[val_ids], probability, target_hazard[val_ids])
            selection = report["speed_mae"] + 0.5 * (1.0 - report["stop_recall"]) + report["stop_false_positive_rate"]
            if selection < best - 1e-5:
                best, stale = selection, 0
                best_state = copy.deepcopy({name: value.detach().cpu() for name, value in model.state_dict().items()})
            else:
                stale += 1
                if stale >= args.patience:
                    break
        if best_state is None:
            raise RuntimeError("training produced no checkpoint")
        model.load_state_dict(best_state)
        model.to(device).eval()
        with torch.inference_mode():
            pred_z, hazard_logits = model(torch.from_numpy(normalized[val_ids]).to(device))
            pred = np.maximum(pred_z.cpu().numpy() * speed_std + speed_mean, 0.0)
            probability = torch.sigmoid(hazard_logits).cpu().numpy()
        final_report = {"member": member, "seed": seed, **_metrics(pred, target_speed[val_ids], probability, target_hazard[val_ids])}
        print(json.dumps(final_report, sort_keys=True), flush=True)
        ensemble_states.append(best_state)
        reports.append(final_report)
        val_predictions.append(pred)
        val_probabilities.append(probability)

    stack = np.stack(val_predictions)
    probability_stack = np.stack(val_probabilities)
    ensemble_mean = stack.mean(0)
    ensemble_std = stack.std(0)
    ensemble_probability = probability_stack.mean(0)
    distance = np.sqrt(np.mean(np.square(normalized[val_ids]), axis=1))
    ensemble_report = _metrics(
        ensemble_mean,
        target_speed[val_ids],
        ensemble_probability,
        target_hazard[val_ids],
    )
    thresholds = {
        "speed_std_p90": float(np.quantile(ensemble_std[:, 0], 0.90)),
        "normalized_distance_p90": float(np.quantile(distance, 0.90)),
    }
    payload = {
        "mode": "v119_tesla_onpolicy_high_level_intent",
        "observation_spec": {
            "checkpoint_count": spec.checkpoint_count,
            "maximum_boxes": spec.maximum_boxes,
        },
        "horizons": list(DEFAULT_HORIZONS),
        "hazard_names": list(HAZARD_NAMES),
        "hidden_dim": args.hidden_dim,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "speed_mean": speed_mean,
        "speed_std": speed_std,
        "ensemble_states": ensemble_states,
        "thresholds": thresholds,
        "metadata": {
            "traces": [str(path) for path in paths],
            "segments": len(segments),
            "examples": len(features),
            "train_examples": len(train_ids),
            "val_examples": len(val_ids),
            "val_segments": val_segments,
            "member_reports": reports,
            "ensemble_speed_metrics": ensemble_report,
            "args": vars(args),
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps({"saved": str(output), "thresholds": thresholds, **ensemble_report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
