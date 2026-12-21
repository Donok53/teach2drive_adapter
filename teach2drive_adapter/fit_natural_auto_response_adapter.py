from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .fit_vehicle_response_adapter import (
    _metrics,
    _monotonic_inverse_map,
    _preserve_longitudinal_actuator_class,
    _response_at_map,
    _table,
)


def _straight_joint_table(payload: dict, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a longitudinal table from the zero-steer joint trials only.

    The natural-automatic sweep contains the same speed/throttle pair at many
    steering angles.  Passing all of those rows to ``_table`` makes duplicate
    cells overwrite one another, so the result silently depends on collection
    order (and previously selected the final, high-steer trial).  Longitudinal
    vehicle response must be identified from straight-line motion.
    """
    trials = [
        row for row in payload["trials"]
        if row.get("mode") == "joint"
        and abs(float(row.get("steer_action", float("nan")))) <= 1e-8
    ]
    if not trials:
        raise ValueError("Natural automatic response has no zero-steer joint trials")
    return _table(
        {"metadata": payload.get("metadata", {}), "trials": trials},
        "joint",
        metric,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replace an adapter's longitudinal map with naturally warmed automatic responses",
    )
    parser.add_argument("--base-adapter", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metric", choices=("mean_acceleration", "final_speed"), default="final_speed")
    parser.add_argument(
        "--base-map-blend", type=float, default=0.0,
        help="Regularize the natural-auto inverse toward the base longitudinal map.",
    )
    args = parser.parse_args()

    source = json.loads(Path(args.source).expanduser().read_text(encoding="utf-8"))
    target = json.loads(Path(args.target).expanduser().read_text(encoding="utf-8"))
    speeds, actions, source_response = _straight_joint_table(source, args.metric)
    target_speeds, target_actions, target_response = _straight_joint_table(target, args.metric)
    if not np.allclose(speeds, target_speeds):
        raise ValueError("Source and target speed grids differ")
    mapped = _monotonic_inverse_map(actions, source_response, target_actions, target_response)
    mapped = _preserve_longitudinal_actuator_class(actions, mapped)
    adapted_response = _response_at_map(target_actions, target_response, mapped)

    payload = json.loads(Path(args.base_adapter).expanduser().read_text(encoding="utf-8"))
    if not np.allclose(np.asarray(payload["speeds"], dtype=np.float64), speeds):
        raise ValueError("Base adapter and natural response speed grids differ")
    base_blend = float(np.clip(args.base_map_blend, 0.0, 1.0))
    if base_blend > 0.0:
        base_actions = np.asarray(payload["longitudinal_actions"], dtype=np.float64)
        base_map = np.asarray(payload["longitudinal_map"], dtype=np.float64)
        base_on_actions = np.asarray(
            [np.interp(actions, base_actions, row) for row in base_map], dtype=np.float64,
        )
        mapped = (1.0 - base_blend) * mapped + base_blend * base_on_actions
        adapted_response = _response_at_map(target_actions, target_response, mapped)
    payload["longitudinal_actions"] = actions.tolist()
    payload["longitudinal_map"] = mapped.tolist()
    payload.setdefault("metadata", {}).update({
        "natural_auto_source": str(Path(args.source).expanduser()),
        "natural_auto_target": str(Path(args.target).expanduser()),
        "natural_auto_metric": args.metric,
        "natural_auto_base_map_blend": base_blend,
        "natural_auto_longitudinal_metrics": _metrics(
            source_response, target_response, adapted_response,
        ),
    })
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "metrics": payload["metadata"]["natural_auto_longitudinal_metrics"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
