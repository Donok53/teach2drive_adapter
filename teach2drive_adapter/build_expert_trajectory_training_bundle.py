from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .cache_transfuserpp_se3_pair_features import PdmLiteDualSensorDataset
from .train_ensemble_expert_trajectory_vehicle_adapter import (
    _agreement,
    _expert_arrays,
    _load_canonical_ensemble,
    _load_ensemble,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--member-cache", action="append", required=True)
    parser.add_argument("--canonical-cache", action="append", required=True)
    parser.add_argument("--pdm-dual-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steer-threshold", type=float, default=0.15)
    parser.add_argument("--throttle-threshold", type=float, default=0.25)
    parser.add_argument("--maximum-route-error", type=float, default=2.5)
    parser.add_argument("--route-weight-scale", type=float, default=1.5)
    parser.add_argument("--minimum-weight", type=float, default=0.10)
    parser.add_argument(
        "--teacher-mode", choices=("agreement_filtered",), default="agreement_filtered"
    )
    args = parser.parse_args()

    base_checkpoint, base_probability, episode, frame = _load_ensemble(
        [Path(value).expanduser() for value in args.member_cache]
    )
    canonical_checkpoint, canonical_probability = _load_canonical_ensemble(
        [Path(value).expanduser() for value in args.canonical_cache], episode, frame
    )
    dataset = PdmLiteDualSensorDataset(
        str(Path(args.pdm_dual_root).expanduser()),
        "rgb",
        "rgb_canonical",
        "lidar",
        "lidar_canonical",
        (1024, 512),
        256,
    )
    if len(dataset) != len(episode):
        raise ValueError(f"dataset/cache count mismatch: {len(dataset)} != {len(episode)}")
    expert = _expert_arrays(dataset)
    matched, agreement_weight, report = _agreement(
        canonical_checkpoint,
        canonical_probability,
        expert,
        episode,
        frame,
        args,
    )
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        base_checkpoint=base_checkpoint,
        base_probability=base_probability,
        canonical_checkpoint=canonical_checkpoint,
        canonical_probability=canonical_probability,
        episode=episode,
        frame=frame,
        expert_route=expert["route"],
        expert_target_speed=expert["target_speed"],
        expert_control=expert["control"],
        ego_speed=expert["ego_speed"],
        target_point=expert["target_point"],
        command=expert["command"],
        expert_valid=expert["valid"],
        matched=matched,
        agreement_weight=agreement_weight,
    )
    metadata = {
        "samples": int(len(episode)),
        "agreement_report": report,
        "args": vars(args),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), **metadata}, indent=2), flush=True)


if __name__ == "__main__":
    main()
