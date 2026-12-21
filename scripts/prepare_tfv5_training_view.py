#!/usr/bin/env python3
"""Build a non-destructive CARLA Garage/TFv5 training view.

The scenario-balanced collector stores routes as data/route_<id>.  The
upstream CARLA Garage loader instead expects
<root>/<scenario>/<name>_TownXX_Rep0 directories and silently excludes
non-perfect expert runs.  This script creates only directory symlinks and a
machine-readable audit report; it never modifies the collected corpus.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path


REQUIRED_STREAMS = (
    "rgb",
    "rgb_augmented",
    "semantics",
    "semantics_augmented",
    "bev_semantics",
    "bev_semantics_augmented",
    "depth",
    "depth_augmented",
    "lidar",
    "boxes",
    "measurements",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-routes", type=int, default=421)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def safe_component(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value or "noScenarios"


def load_selection(path: Path) -> dict[int, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    result: dict[int, dict[str, str]] = {}
    for row in rows:
        route_id = int(row["route_id"])
        if route_id in result:
            raise RuntimeError(f"duplicate route_id in selection manifest: {route_id}")
        result[route_id] = row
    return result


def official_quality(result_path: Path) -> tuple[bool, str, dict]:
    if not result_path.is_file():
        return False, "missing_results", {}
    try:
        with gzip.open(result_path, "rt", encoding="utf-8") as stream:
            result = json.load(stream)
        score = float(result["scores"]["score_composed"])
        num_infractions = int(result["num_infractions"])
        min_speed = len(result["infractions"]["min_speed_infractions"])
        status = str(result["status"])
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as error:
        return False, f"invalid_results:{type(error).__name__}", {}

    rejected_statuses = {
        "Failed - Agent couldn't be set up",
        "Failed",
        "Failed - Simulation crashed",
        "Failed - Agent crashed",
    }
    if status in rejected_statuses:
        return False, f"status:{status}", result
    if score < 100.0 and num_infractions != min_speed:
        return False, "non_min_speed_infraction", result
    return True, "accepted", result


def stream_stems(path: Path) -> set[str]:
    suffixes = (".json.gz", ".jpg", ".png", ".laz")
    stems: set[str] = set()
    for item in path.iterdir():
        for suffix in suffixes:
            if item.name.endswith(suffix):
                stems.add(item.name[: -len(suffix)])
                break
    return stems


def validate_route(route: Path) -> int:
    sensor_manifest_path = route / "paired_sensor_manifest.json"
    if not sensor_manifest_path.is_file():
        raise RuntimeError(f"{route}: missing paired_sensor_manifest.json")
    sensor_manifest = json.loads(sensor_manifest_path.read_text(encoding="utf-8"))
    streams = sensor_manifest.get("streams", {})
    if streams.get("rgb", {}).get("role") != "shifted":
        raise RuntimeError(f"{route}: rgb is not declared as the shifted stream")
    if streams.get("lidar", {}).get("role") != "shifted":
        raise RuntimeError(f"{route}: lidar is not declared as the shifted stream")

    reference: set[str] | None = None
    counts: dict[str, int] = {}
    for name in REQUIRED_STREAMS:
        stream = route / name
        if not stream.is_dir():
            raise RuntimeError(f"{route}: missing stream {name}")
        stems = stream_stems(stream)
        counts[name] = len(stems)
        if reference is None:
            reference = stems
        elif stems != reference:
            raise RuntimeError(f"{route}: unaligned official streams {counts}")
    if not reference or len(reference) <= 10:
        raise RuntimeError(f"{route}: insufficient aligned frames ({len(reference or ())})")
    return len(reference)


def main() -> int:
    args = parse_args()
    dataset = args.dataset_root.resolve()
    data_root = dataset / "data"
    selection_path = dataset / "selection_manifest.tsv"
    if not data_root.is_dir() or not selection_path.is_file():
        raise RuntimeError(f"invalid collected dataset root: {dataset}")

    selection = load_selection(selection_path)
    route_paths = sorted(data_root.glob("route_*"))
    if not args.allow_incomplete and len(route_paths) != args.expected_routes:
        raise RuntimeError(
            f"collection incomplete: routes={len(route_paths)}/{args.expected_routes}"
        )

    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    decisions: list[dict] = []
    expected_links: set[Path] = set()
    reason_counts: Counter[str] = Counter()
    accepted_frames = 0
    total_frames = 0

    for route in route_paths:
        match = re.fullmatch(r"route_(\d+)", route.name)
        if match is None:
            raise RuntimeError(f"unexpected route directory name: {route}")
        route_id = int(match.group(1))
        if route_id not in selection:
            raise RuntimeError(f"{route}: route_id absent from selection manifest")
        row = selection[route_id]
        town_match = re.search(r"Town(\d+)", row["town"])
        if town_match is None:
            raise RuntimeError(f"{route}: invalid town {row['town']!r}")
        frame_count = validate_route(route)
        total_frames += frame_count
        accepted, reason, result = official_quality(route / "results.json.gz")
        reason_counts[reason] += 1
        decision = {
            "route_id": route_id,
            "source": str(route.resolve()),
            "scenario": row["scenario_type"],
            "town": row["town"],
            "frames": frame_count,
            "accepted": accepted,
            "reason": reason,
            "score_composed": result.get("scores", {}).get("score_composed"),
            "status": result.get("status"),
        }
        if accepted:
            scenario_dir = output / safe_component(row["scenario_type"])
            scenario_dir.mkdir(exist_ok=True)
            link = scenario_dir / (
                f"TeslaShifted_Town{town_match.group(1)}_Rep0_route_{route_id:05d}"
            )
            expected_links.add(link)
            if link.is_symlink():
                if link.resolve() != route.resolve():
                    raise RuntimeError(f"stale training-view link: {link}")
            elif link.exists():
                raise RuntimeError(f"refusing to overwrite non-symlink: {link}")
            else:
                link.symlink_to(route.resolve(), target_is_directory=True)
            decision["training_link"] = str(link)
            accepted_frames += frame_count
        decisions.append(decision)

    managed_links = {
        path
        for scenario in output.iterdir()
        if scenario.is_dir() and scenario.name != "__pycache__"
        for path in scenario.iterdir()
        if path.is_symlink()
    }
    unexpected_links = sorted(str(path) for path in managed_links - expected_links)
    if unexpected_links:
        raise RuntimeError(f"unexpected stale links in training view: {unexpected_links[:10]}")

    report = {
        "schema": "tfv5_tesla_shifted_training_view_v1",
        "source_dataset": str(dataset),
        "sensor_input": {"camera": "rgb", "lidar": "lidar"},
        "quality_filter": "upstream_carla_garage_exact",
        "routes_seen": len(route_paths),
        "routes_accepted": sum(item["accepted"] for item in decisions),
        "routes_rejected": sum(not item["accepted"] for item in decisions),
        "frames_seen": total_frames,
        "frames_accepted": accepted_frames,
        "hours_accepted_at_4hz": accepted_frames / 4.0 / 3600.0,
        "reasons": dict(sorted(reason_counts.items())),
        "routes": decisions,
    }
    # GlobalConfig treats every direct child of root_dir as a scenario
    # directory, so metadata must itself live in a directory (not as a file at
    # the view root).
    metadata_dir = output / "_metadata"
    metadata_dir.mkdir(exist_ok=True)
    report_path = metadata_dir / "training_view_manifest.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "routes"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
