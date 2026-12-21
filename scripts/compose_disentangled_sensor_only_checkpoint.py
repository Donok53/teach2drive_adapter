#!/usr/bin/env python3
"""Compose frozen camera and LiDAR adapter checkpoints for pre-Post evaluation."""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

import torch


def load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--lidar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    camera = load(args.camera)
    lidar = load(args.lidar)
    if camera.get("stage") != "camera" or lidar.get("stage") != "lidar":
        raise ValueError("expected camera-stage and lidar-stage checkpoints")
    camera_meta = camera.get("metadata", {})
    lidar_meta = lidar.get("metadata", {})
    invariants = (
        "mode", "stage_channels", "image_anchor_size", "lidar_anchor_size",
        "actual_pose", "canonical_pose", "actual_lidar_pose",
        "canonical_lidar_pose", "actual_fov", "canonical_fov",
        "use_lidar_pose_condition",
    )
    for key in invariants:
        if camera_meta.get(key) != lidar_meta.get(key):
            raise ValueError(f"camera/LiDAR metadata mismatch for {key}")
    camera_model = Path(str(camera_meta.get("args", {}).get("checkpoint", ""))).name
    lidar_model = Path(str(lidar_meta.get("args", {}).get("checkpoint", ""))).name
    if not camera_model or camera_model != lidar_model:
        raise ValueError(f"TFv5 member mismatch: camera={camera_model} lidar={lidar_model}")

    output = copy.deepcopy(camera)
    output["stage"] = "sensor_only"
    output["metadata"] = copy.deepcopy(camera_meta)
    output["metadata"]["stage"] = "sensor_only"
    output["camera_model_state"] = camera["camera_model_state"]
    output["lidar_model_state"] = lidar["lidar_model_state"]
    output["post_model_state"] = None
    output["components"] = {
        "camera": str(args.camera),
        "lidar": str(args.lidar),
        "camera_epoch": camera.get("epoch"),
        "lidar_epoch": lidar.get("epoch"),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    torch.save(output, temporary)
    os.replace(temporary, args.output)
    print(f"composed {args.output} from {args.camera} and {args.lidar}")


if __name__ == "__main__":
    main()
