from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .temporal_reference_v128 import FEATURE_NAMES, OUTPUT_NAMES, TemporalReferenceNet


def _episodes(trace_path: Path) -> list[list[dict]]:
    rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    episodes: list[list[dict]] = []
    for row in rows:
        if not episodes or int(row["step"]) <= int(episodes[-1][-1]["step"]):
            episodes.append([])
        episodes[-1].append(row)
    return episodes


def _successful_missions(trace_path: Path) -> set[int]:
    summary = trace_path.parent.parent / "summary.tsv"
    with summary.open(newline="") as handle:
        return {
            int(row["index"])
            for row in csv.DictReader(handle, delimiter="\t")
            if row["outcome"] == "PASS"
        }


def _row_features(row: dict) -> np.ndarray:
    acceleration = list(row.get("acceleration", (0.0, 0.0, 0.0)))
    while len(acceleration) < 2:
        acceleration.append(0.0)
    return np.asarray((
        abs(float(row["speed"])), float(row["yaw_rate"]),
        float(acceleration[0]), float(acceleration[1]),
        float(row["base_steer"]), float(row["base_throttle"]),
        float(row["base_brake"]), float(row["target_speed"]),
    ), dtype=np.float32)


def _examples(
    paths: list[Path], history: int, horizons: tuple[int, ...], validation_missions: set[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    features, targets, validation = [], [], []
    audit = {"traces": [], "accepted_episodes": 0, "rejected_failed_episodes": 0}
    dt = 0.05
    for path in paths:
        episodes = _episodes(path)
        success = _successful_missions(path)
        audit["traces"].append(str(path))
        if len(episodes) != 20:
            raise ValueError(f"expected 20 mission episodes in {path}, got {len(episodes)}")
        for mission, rows in enumerate(episodes):
            if mission not in success:
                audit["rejected_failed_episodes"] += 1
                continue
            audit["accepted_episodes"] += 1
            row_features = np.stack([_row_features(row) for row in rows])
            speeds = np.asarray([abs(float(row["speed"])) for row in rows], dtype=np.float32)
            for index in range(len(rows) - max(horizons)):
                history_rows = row_features[max(0, index - history + 1) : index + 1]
                if len(history_rows) < history:
                    history_rows = np.concatenate((
                        np.zeros((history - len(history_rows), len(FEATURE_NAMES)), dtype=np.float32),
                        history_rows,
                    ))
                output = []
                for horizon in horizons:
                    segment = speeds[index : index + horizon + 1]
                    travel = float(np.sum(0.5 * (segment[:-1] + segment[1:])) * dt)
                    output.extend((travel, float(speeds[index + horizon] - speeds[index])))
                features.append(history_rows.reshape(-1))
                targets.append(output)
                validation.append(mission in validation_missions)
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(validation, dtype=bool),
        audit,
    )


def _metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    result = {}
    for index, name in enumerate(OUTPUT_NAMES):
        result[f"mae_{name}"] = float(np.mean(np.abs(prediction[:, index] - target[:, index])))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an unpaired Lincoln temporal reference")
    parser.add_argument("--traces", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument("--horizons", default="1,4,8")
    parser.add_argument("--validation-missions", default="3,10,13,16,17")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=12801)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    horizons = tuple(int(value) for value in args.horizons.split(","))
    if horizons != (1, 4, 8):
        raise ValueError("v128 runtime contract currently requires horizons 1,4,8")
    validation_missions = {int(value) for value in args.validation_missions.split(",")}
    x, y, validation, audit = _examples(
        [Path(value).expanduser() for value in args.traces],
        args.history, horizons, validation_missions,
    )
    train = ~validation
    if not np.any(train) or not np.any(validation):
        raise ValueError("empty train or validation split")
    x_mean, x_std = x[train].mean(0), x[train].std(0).clip(1e-4)
    y_mean, y_std = y[train].mean(0), y[train].std(0).clip(1e-4)
    nx = ((x - x_mean) / x_std).astype(np.float32)
    ny = ((y - y_mean) / y_std).astype(np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(nx[train]), torch.from_numpy(ny[train])),
        batch_size=args.batch_size, shuffle=True,
    )
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = TemporalReferenceNet(x.shape[1], args.hidden_dim, y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    best, best_state, stale = math.inf, None, 0
    vx = torch.from_numpy(nx[validation]).to(device)
    vy = torch.from_numpy(ny[validation]).to(device)
    for epoch in range(args.epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            loss = nn.functional.smooth_l1_loss(model(bx), by)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(nn.functional.smooth_l1_loss(model(vx), vy))
        print(json.dumps({"epoch": epoch + 1, "val_loss": val_loss}), flush=True)
        if val_loss < best - 1e-5:
            best = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        prediction = model(vx).cpu().numpy() * y_std + y_mean
    # Physics-only baseline used by v127: one acceleration time constant.
    current_speed = x[validation, -len(FEATURE_NAMES)]
    target_speed = x[validation, -1]
    baseline = np.zeros_like(y[validation])
    for output_index, horizon in enumerate(horizons):
        seconds = horizon * 0.05
        acceleration = np.clip((target_speed - current_speed) / 0.75, -3.5, 2.5)
        speed_delta = np.clip(acceleration * seconds, np.minimum(target_speed-current_speed, 0), np.maximum(target_speed-current_speed, 0))
        baseline[:, output_index * 2] = np.maximum(current_speed * seconds + 0.5 * acceleration * seconds**2, 0)
        baseline[:, output_index * 2 + 1] = speed_delta
    metrics = {
        "validation_missions": sorted(validation_missions),
        "train_samples": int(train.sum()),
        "validation_samples": int(validation.sum()),
        "model": _metrics(prediction, y[validation]),
        "tau075_baseline": _metrics(baseline, y[validation]),
        **audit,
    }
    payload = {
        "mode": "lincoln_temporal_reference_v128",
        "history": int(args.history),
        "hidden_dim": int(args.hidden_dim),
        "feature_names": FEATURE_NAMES,
        "output_names": OUTPUT_NAMES,
        "model_state": best_state,
        "x_mean": x_mean.astype(np.float32),
        "x_std": x_std.astype(np.float32),
        "y_mean": y_mean.astype(np.float32),
        "y_std": y_std.astype(np.float32),
        "metrics": metrics,
        "metadata": {
            "paired_vehicle_data_used": False,
            "source_vehicle": "vehicle.lincoln.mkz_2020",
            "runtime_inputs": list(FEATURE_NAMES),
            "forbidden_inputs": ["position", "gps", "map", "route", "mission", "waypoint", "camera", "lidar"],
            "split_contract": "missions 3,10,13,16,17 are completely held out",
            "label": "future realized Lincoln speed and speed-integrated travel",
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    print(json.dumps({"saved": str(output), "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
