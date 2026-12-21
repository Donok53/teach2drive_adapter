#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).expanduser().read_text().splitlines() if line.strip()]


def _segment(rows: list[dict], index: int) -> list[dict]:
    starts = [position for position, row in enumerate(rows) if int(row.get("step", -1)) == 0]
    if not starts:
        return rows if index == 0 else []
    start = starts[index]
    end = starts[index + 1] if index + 1 < len(starts) else len(rows)
    return rows[start:end]


def _xy(rows: list[dict], latitude_origin: float) -> np.ndarray:
    gps = np.asarray([row["gps"][:2] for row in rows], dtype=np.float64)
    latitude = gps[:, 0]
    longitude = gps[:, 1]
    return np.column_stack((
        (longitude - longitude[0]) * 111_320.0 * math.cos(math.radians(latitude_origin)),
        (latitude - latitude[0]) * 111_320.0,
    ))


def _nearest_path_distance(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    # Routes are short; chunking keeps the diagnostic bounded for long traces.
    distances = []
    for start in range(0, len(query), 512):
        delta = query[start:start + 512, None, :] - reference[None, :, :]
        distances.append(np.sqrt(np.square(delta).sum(axis=2)).min(axis=1))
    return np.concatenate(distances)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a target-vehicle trace with a native reference")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--reference-segment", type=int, default=0)
    parser.add_argument("--target-segment", type=int, default=0)
    args = parser.parse_args()
    reference = _segment(_load(args.reference), args.reference_segment)
    target = _segment(_load(args.target), args.target_segment)
    if not reference or not target:
        raise ValueError("Requested trace segment is empty")
    count = min(len(reference), len(target))
    latitude_origin = float(reference[0]["gps"][0])
    ref_xy = _xy(reference, latitude_origin)
    target_xy = _xy(target, latitude_origin)
    temporal = np.linalg.norm(ref_xy[:count] - target_xy[:count], axis=1)
    path = _nearest_path_distance(target_xy, ref_xy)
    ref_speed = np.asarray([row["speed"] for row in reference[:count]], dtype=np.float64)
    target_speed = np.asarray([row["speed"] for row in target[:count]], dtype=np.float64)
    ref_steer = np.asarray([row["base_steer"] for row in reference[:count]], dtype=np.float64)
    target_steer = np.asarray([row["base_steer"] for row in target[:count]], dtype=np.float64)
    result = {
        "reference_frames": len(reference),
        "target_frames": len(target),
        "aligned_frames": count,
        "temporal_position_mae_m": float(temporal.mean()),
        "temporal_position_p95_m": float(np.percentile(temporal, 95)),
        "path_nearest_mae_m": float(path.mean()),
        "path_nearest_p95_m": float(np.percentile(path, 95)),
        "speed_mae_mps": float(np.abs(ref_speed - target_speed).mean()),
        "speed_rmse_mps": float(np.sqrt(np.square(ref_speed - target_speed).mean())),
        "base_steer_mae": float(np.abs(ref_steer - target_steer).mean()),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
