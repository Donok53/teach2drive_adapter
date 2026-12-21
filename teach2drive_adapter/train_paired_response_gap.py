from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .train_paired_vehicle_dynamics import (
    PairedDynamicsSpec,
    VehicleHorizonDynamics,
    _metrics,
    build_horizon_examples,
)


def build_aligned_gap_examples(
    source: str | Path,
    target: str | Path,
    spec: PairedDynamicsSpec,
    output_horizons: tuple[int, ...] | None,
):
    """Use target-vehicle causal features to learn the paired source-target gap.

    Separate source and target forward models make two independent prediction
    errors.  Their difference can be larger than the vehicle response gap that
    the inverse controller is trying to recover.  Exact episode/step keys let
    us instead supervise that small gap directly.
    """

    sx, sy, _, source_names, source_keys = build_horizon_examples(
        source, spec, output_horizons, feature_path=target, return_keys=True,
    )
    tx, ty, tg, target_names, target_keys = build_horizon_examples(
        target, spec, output_horizons, return_keys=True,
    )
    if source_names != target_names:
        raise ValueError("Source and target output representations differ")
    source_lookup = {tuple(key): index for index, key in enumerate(source_keys.tolist())}
    target_lookup = {tuple(key): index for index, key in enumerate(target_keys.tolist())}
    common = sorted(source_lookup.keys() & target_lookup.keys())
    if not common:
        raise ValueError("Paired trajectories have no aligned valid examples")
    source_ids = np.asarray([source_lookup[key] for key in common], dtype=np.int64)
    target_ids = np.asarray([target_lookup[key] for key in common], dtype=np.int64)
    source_x = sx[source_ids]
    target_x = tx[target_ids]
    if not np.allclose(source_x, target_x, atol=1e-6):
        raise ValueError("Aligned paired examples do not share target causal features")
    target_response = ty[target_ids]
    response_gap = sy[source_ids] - target_response
    groups = tg[target_ids]
    return target_x, target_response, response_gap, groups, source_names, np.asarray(common)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train target dynamics plus the directly supervised source-target response gap",
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument("--state-history", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--horizons", default="4,8,12")
    parser.add_argument(
        "--max-aligned-step",
        type=int,
        default=None,
        help=(
            "Keep only paired examples at or before this episode step. "
            "Use the shared-state prefix of paired step-response episodes to "
            "avoid treating accumulated trajectory divergence as a vehicle gap."
        ),
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=3801)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    spec = PairedDynamicsSpec(
        history=args.history,
        horizon=args.horizon,
        hidden_dim=args.hidden_dim,
        state_history=args.state_history,
    )
    output_horizons = tuple(
        int(value) for value in args.horizons.split(",") if value.strip()
    ) or None
    x, target_y, gap_y, groups, output_names, keys = build_aligned_gap_examples(
        args.source, args.target, spec, output_horizons,
    )
    if args.max_aligned_step is not None:
        keep = keys[:, 1] <= int(args.max_aligned_step)
        x, target_y, gap_y, groups, keys = (
            values[keep] for values in (x, target_y, gap_y, groups, keys)
        )
        if len(x) == 0:
            raise ValueError("Shared-state prefix filter removed every example")
    validation = np.asarray([int(value) % 5 == 0 for value in groups])
    train = ~validation
    if not train.any() or not validation.any():
        raise ValueError("Episode split produced an empty train or validation set")
    x_mean = x[train].mean(0)
    x_std = x[train].std(0).clip(1e-4)
    y_mean = target_y[train].mean(0)
    y_std = target_y[train].std(0).clip(1e-4)
    gap_mean = gap_y[train].mean(0)
    gap_std = gap_y[train].std(0).clip(1e-4)
    xn = ((x - x_mean) / x_std).astype(np.float32)
    yn = ((target_y - y_mean) / y_std).astype(np.float32)
    gn = ((gap_y - gap_mean) / gap_std).astype(np.float32)
    dataset = TensorDataset(
        torch.from_numpy(xn), torch.from_numpy(yn), torch.from_numpy(gn),
    )
    loader = DataLoader(
        torch.utils.data.Subset(dataset, np.flatnonzero(train).tolist()),
        batch_size=args.batch_size,
        shuffle=True,
    )
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu",
    )
    target_model = VehicleHorizonDynamics(x.shape[1], spec.hidden_dim, target_y.shape[1]).to(device)
    gap_model = VehicleHorizonDynamics(x.shape[1], spec.hidden_dim, gap_y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        list(target_model.parameters()) + list(gap_model.parameters()),
        lr=args.lr,
        weight_decay=1e-5,
    )
    validation_ids = np.flatnonzero(validation)
    best = float("inf")
    best_state = None
    stale = 0
    for epoch in range(1, args.epochs + 1):
        target_model.train()
        gap_model.train()
        losses = []
        for bx, by, bg in loader:
            bx, by, bg = bx.to(device), by.to(device), bg.to(device)
            target_prediction = target_model(bx)
            gap_prediction = gap_model(bx)
            target_loss = nn.functional.smooth_l1_loss(target_prediction, by, beta=0.1)
            gap_loss = nn.functional.smooth_l1_loss(gap_prediction, bg, beta=0.1)
            loss = target_loss + gap_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(target_model.parameters()) + list(gap_model.parameters()), 5.0,
            )
            optimizer.step()
            losses.append(float(loss.detach()))
        target_model.eval()
        gap_model.eval()
        with torch.inference_mode():
            vx = torch.from_numpy(xn[validation_ids]).to(device)
            vy = torch.from_numpy(yn[validation_ids]).to(device)
            vg = torch.from_numpy(gn[validation_ids]).to(device)
            target_val = float(nn.functional.mse_loss(target_model(vx), vy))
            gap_val = float(nn.functional.mse_loss(gap_model(vx), vg))
            selection = target_val + gap_val
        report = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "target_val_loss": target_val,
            "gap_val_loss": gap_val,
            "selection": selection,
        }
        print(json.dumps(report), flush=True)
        if selection < best - 1e-5:
            best = selection
            stale = 0
            best_state = {
                "target": {k: v.detach().cpu().clone() for k, v in target_model.state_dict().items()},
                "gap": {k: v.detach().cpu().clone() for k, v in gap_model.state_dict().items()},
                "report": report,
            }
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    target_model.load_state_dict(best_state["target"])
    gap_model.load_state_dict(best_state["gap"])
    with torch.inference_mode():
        vx = torch.from_numpy(xn[validation_ids]).to(device)
        target_prediction = target_model(vx).cpu().numpy() * y_std + y_mean
        gap_prediction = gap_model(vx).cpu().numpy() * gap_std + gap_mean
    validation_report = {
        "target": _metrics(target_prediction, target_y[validation_ids], output_names),
        "gap": _metrics(gap_prediction, gap_y[validation_ids], output_names),
    }
    state_dim = int(
        np.load(Path(args.target).expanduser(), allow_pickle=True)["state"].shape[1],
    )
    payload = {
        "mode": "paired_response_gap",
        "target_state": best_state["target"],
        "gap_state": best_state["gap"],
        "spec": {**asdict(spec), "output_horizons": list(output_horizons or (spec.horizon,))},
        "input_dim": int(x.shape[1]),
        "output_dim": int(target_y.shape[1]),
        "state_dim": state_dim,
        "output_names": list(output_names),
        "x_mean": torch.from_numpy(x_mean),
        "x_std": torch.from_numpy(x_std),
        "y_mean": torch.from_numpy(y_mean),
        "y_std": torch.from_numpy(y_std),
        "gap_mean": torch.from_numpy(gap_mean),
        "gap_std": torch.from_numpy(gap_std),
        "metadata": {
            "source": str(Path(args.source).expanduser()),
            "target": str(Path(args.target).expanduser()),
            "aligned_examples": int(len(x)),
            "validation_examples": int(validation.sum()),
            "best": best_state["report"],
            "max_aligned_step": args.max_aligned_step,
            "validation": validation_report,
            "key_min": keys.min(axis=0).tolist(),
            "key_max": keys.max(axis=0).tolist(),
        },
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps(payload["metadata"], indent=2), flush=True)
    print(f"saved={output}", flush=True)


if __name__ == "__main__":
    main()
