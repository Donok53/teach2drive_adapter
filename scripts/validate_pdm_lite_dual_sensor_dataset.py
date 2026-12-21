#!/usr/bin/env python3
"""Fail-closed validation for paired RGB + physical dual-LiDAR corpora."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


LEGACY_MANIFEST = {
    "ego_vehicle_model": "vehicle.tesla.model3",
    "primary_unchanged": {
        "rgb": {"position": [1.25, 0.0, 1.95], "rotation": [0.0, 0.0, 0.0]},
        "lidar": {"position": [0.0, 0.0, 2.5], "rotation": [0.0, 0.0, -90.0]},
    },
    "added_same_tick": {
        "rgb_canonical": {
            "position": [-1.5, 0.0, 2.0],
            "rotation": [0.0, 0.0, 0.0],
        },
        "lidar_shifted": {
            "position": [0.2, 0.0, 2.35],
            "rotation": [0.0, 0.0, -90.0],
        },
    },
}

SCENARIO_BALANCED_V1_MANIFEST = {
    "schema": "tesla_scenario_balanced_paired_rgb_lidar_v1",
    "ego_vehicle_model": "vehicle.tesla.model3",
    "streams": {
        "rgb": {
            "role": "shifted",
            "position": [1.25, 0.0, 1.95],
            "rotation": [0.0, 0.0, 0.0],
        },
        "rgb_canonical": {
            "role": "canonical",
            "position": [-1.5, 0.0, 2.0],
            "rotation": [0.0, 0.0, 0.0],
        },
        "lidar": {
            "role": "shifted",
            "position": [0.2, 0.0, 2.35],
            "rotation": [0.0, 0.0, -90.0],
        },
        "lidar_canonical": {
            "role": "canonical",
            "position": [0.0, 0.0, 2.5],
            "rotation": [0.0, 0.0, -90.0],
        },
    },
}

CONTRACTS = {
    "legacy_386": {
        "manifest": LEGACY_MANIFEST,
        "streams": ("measurements", "rgb", "rgb_canonical", "lidar", "lidar_shifted"),
        "source": {"camera": "rgb", "lidar": "lidar_shifted"},
        "target": {"camera": "rgb_canonical", "lidar": "lidar"},
    },
    "scenario_balanced_v1": {
        "manifest": SCENARIO_BALANCED_V1_MANIFEST,
        "streams": ("measurements", "rgb", "rgb_canonical", "lidar", "lidar_canonical"),
        "source": {"camera": "rgb", "lidar": "lidar"},
        "target": {"camera": "rgb_canonical", "lidar": "lidar_canonical"},
    },
}


def _fields(path: Path) -> dict[str, str]:
    return dict(
        line.split("=", 1)
        for line in path.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )


def _stems(route: Path, stream: str, pattern: str) -> set[str]:
    suffix = pattern.removeprefix("*")
    return {
        path.name[: -len(suffix)] if suffix else path.name
        for path in (route / stream).glob(pattern)
    }


def _validate_scenario_balanced_manifest(route: Path, manifest: dict, route_id: int) -> None:
    expected = SCENARIO_BALANCED_V1_MANIFEST
    if manifest.get("schema") != expected["schema"]:
        raise RuntimeError(f"{route}: invalid schema {manifest.get('schema')!r}")
    streams = manifest.get("streams")
    if not isinstance(streams, dict) or set(streams) != set(expected["streams"]):
        raise RuntimeError(f"{route}: invalid stream set {sorted(streams or {})}")
    for name, expected_sensor in expected["streams"].items():
        sensor = streams[name]
        for field in ("role", "position"):
            if sensor.get(field) != expected_sensor[field]:
                raise RuntimeError(
                    f"{route}: {name}.{field}={sensor.get(field)!r} "
                    f"!= {expected_sensor[field]!r}"
                )
        # Reused manifests predate the rotation field. New captures must carry
        # it, while reused captures are verified against their immutable raw
        # manifest and exact symlink mapping below.
        if "rotation" in sensor and sensor["rotation"] != expected_sensor["rotation"]:
            raise RuntimeError(
                f"{route}: {name}.rotation={sensor['rotation']!r} "
                f"!= {expected_sensor['rotation']!r}"
            )
    if manifest.get("reused") is True:
        if int(manifest.get("route_id", -1)) != int(route_id):
            raise RuntimeError(f"{route}: reused manifest route_id mismatch")
        raw = Path(str(manifest.get("raw_source", ""))).expanduser().resolve()
        raw_manifest_path = raw / "paired_sensor_manifest.json"
        if not raw.is_dir() or not raw_manifest_path.is_file():
            raise RuntimeError(f"{route}: invalid reused raw_source {raw}")
        raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
        if raw_manifest != LEGACY_MANIFEST:
            raise RuntimeError(f"{route}: reused source does not satisfy the legacy sensor contract")
        mapping = {
            "rgb": "rgb",
            "rgb_canonical": "rgb_canonical",
            "lidar": "lidar_shifted",
            "lidar_canonical": "lidar",
        }
        for destination, source in mapping.items():
            path = route / destination
            if not path.is_symlink() or path.resolve() != (raw / source).resolve():
                raise RuntimeError(
                    f"{route}: reused stream {destination} is not the required {source} symlink"
                )
    else:
        if manifest.get("ego_vehicle_model") != "vehicle.tesla.model3":
            raise RuntimeError(f"{route}: new route has invalid ego vehicle")
        for name, expected_sensor in expected["streams"].items():
            if streams[name].get("rotation") != expected_sensor["rotation"]:
                raise RuntimeError(f"{route}: new route {name} lacks the exact rotation")


def _validate_manifest(route: Path, manifest: dict, route_id: int, contract_name: str) -> None:
    if contract_name == "scenario_balanced_v1":
        _validate_scenario_balanced_manifest(route, manifest, route_id)
    elif manifest != CONTRACTS[contract_name]["manifest"]:
        raise RuntimeError(f"{route}: sensor manifest differs from the training contract")


def validate(
    dataset_root: Path,
    queue_root: Path,
    expected_routes: int,
    contract_name: str,
) -> dict:
    contract = CONTRACTS[contract_name]
    data_root = dataset_root / "data"
    done_root = queue_root / "done"
    selection_manifest = dataset_root / "selection_manifest.tsv"
    if selection_manifest.is_file():
        with selection_manifest.open(encoding="utf-8", newline="") as stream:
            selected_indices = [
                int(row["route_id"])
                for row in csv.DictReader(stream, delimiter="\t")
            ]
        if len(selected_indices) != int(expected_routes):
            raise RuntimeError(
                f"selection manifest contains {len(selected_indices)} routes, "
                f"expected {expected_routes}"
            )
        if len(set(selected_indices)) != len(selected_indices):
            raise RuntimeError("selection manifest contains duplicate route_id values")
        expected_indices = set(selected_indices)
    else:
        # Legacy corpora used dense route IDs 0..N-1 and did not carry a
        # selection manifest. Scenario-balanced corpora use sparse source IDs.
        expected_indices = set(range(int(expected_routes)))
    done_files = sorted(done_root.glob("route_*.done"))
    done_indices = {int(path.stem.split("_")[1]) for path in done_files}
    if done_indices != expected_indices:
        missing = sorted(expected_indices - done_indices)
        extra = sorted(done_indices - expected_indices)
        raise RuntimeError(
            f"collection is not complete: done={len(done_indices)}/{expected_routes} "
            f"missing={missing[:20]} extra={extra[:20]}"
        )
    skipped = sorted((queue_root / "skipped").glob("route_*.skip"))
    claims = sorted((queue_root / "claims").glob("route_*.claim"))
    if skipped or claims:
        raise RuntimeError(
            f"queue is not clean: skipped={len(skipped)} claims={len(claims)} "
            f"skipped_examples={[path.name for path in skipped[:10]]} "
            f"claim_examples={[path.name for path in claims[:10]]}"
        )

    route_paths: list[Path] = []
    seen: set[Path] = set()
    total_frames = 0
    stream_specs = tuple(
        (name, "*.json.gz" if name == "measurements" else "*.jpg" if name.startswith("rgb") else "*.laz")
        for name in contract["streams"]
    )
    for done_file in done_files:
        route_id = int(done_file.stem.split("_")[1])
        fields = _fields(done_file)
        if "data" not in fields:
            raise RuntimeError(f"{done_file}: missing data= provenance")
        route = Path(fields["data"]).expanduser().resolve()
        if route in seen:
            raise RuntimeError(f"duplicate route output referenced by queue: {route}")
        seen.add(route)
        if route.parent != data_root.resolve() or not route.is_dir():
            raise RuntimeError(f"{done_file}: invalid route output {route}")
        manifest_path = route / "paired_sensor_manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(f"{route}: missing paired_sensor_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _validate_manifest(route, manifest, route_id, contract_name)
        stems = {name: _stems(route, name, pattern) for name, pattern in stream_specs}
        counts = {name: len(value) for name, value in stems.items()}
        reference = stems["measurements"]
        if not reference or any(value != reference for value in stems.values()):
            raise RuntimeError(f"{route}: unaligned streams counts={counts}")
        total_frames += len(reference)
        route_paths.append(route)

    actual_routes = {path.resolve() for path in data_root.iterdir() if path.is_dir()}
    if actual_routes != seen:
        unclaimed = sorted(str(path) for path in actual_routes - seen)
        missing_dirs = sorted(str(path) for path in seen - actual_routes)
        raise RuntimeError(
            f"dataset/queue provenance mismatch: unclaimed={unclaimed[:10]} "
            f"missing={missing_dirs[:10]}"
        )
    return {
        "status": "complete_and_valid",
        "routes": len(route_paths),
        "frames": total_frames,
        "hours_at_4hz": total_frames / 4.0 / 3600.0,
        "contract": contract_name,
        "source": contract["source"],
        "target": contract["target"],
        "dataset_root": str(dataset_root.resolve()),
        "queue_root": str(queue_root.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--queue-root", required=True)
    parser.add_argument("--expected-routes", type=int, default=386)
    parser.add_argument("--contract", choices=tuple(CONTRACTS), default="legacy_386")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    summary = validate(
        Path(args.dataset_root).expanduser(),
        Path(args.queue_root).expanduser(),
        args.expected_routes,
        args.contract,
    )
    payload = json.dumps(summary, indent=2)
    if args.output:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
