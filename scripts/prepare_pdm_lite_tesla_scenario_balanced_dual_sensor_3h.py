#!/usr/bin/env python3
"""Prepare a deterministic, scenario-balanced 3-hour paired-sensor corpus.

The selected corpus uses 90% of its frame budget for equal allocation across
all scenario types in the route pool and 10% for no-scenario background
driving.  Towns are round-robin balanced inside every scenario type whenever
the source corpus provides more than one town.

Compatible routes from the earlier dual-LiDAR collection are exposed through
a normalized view without modifying or duplicating their raw sensor files:

  rgb/              shifted RGB
  rgb_canonical/    canonical RGB
  lidar/            shifted LiDAR
  lidar_canonical/  canonical LiDAR
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path


STREAM_PATTERNS = {
    "measurements": "*.json.gz",
    "rgb": "*.jpg",
    "rgb_canonical": "*.jpg",
    "lidar": "*.laz",
    "lidar_shifted": "*.laz",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--route-xml", type=Path, required=True)
    parser.add_argument("--route-meta", type=Path, required=True)
    parser.add_argument("--reuse-done", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--target-frames", type=int, default=43_200)
    parser.add_argument("--scenario-fraction", type=float, default=0.90)
    parser.add_argument("--max-route-frames", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_done_markers(done_root: Path, max_route_frames: int) -> dict[int, dict]:
    reusable: dict[int, dict] = {}
    for marker in sorted(done_root.glob("route_*.done")):
        try:
            fields = dict(
                line.split("=", 1)
                for line in marker.read_text(encoding="utf-8").splitlines()
                if "=" in line
            )
            route_id = int(fields["route"])
            raw = Path(fields["data"])
            counts = {
                stream: len(list((raw / stream).glob(pattern)))
                for stream, pattern in STREAM_PATTERNS.items()
            }
            frames = counts["measurements"]
            if (
                frames > 0
                and frames <= max_route_frames
                and len(set(counts.values())) == 1
            ):
                reusable[route_id] = {
                    "raw_path": str(raw),
                    "frames": frames,
                    "counts": counts,
                }
        except (KeyError, OSError, ValueError):
            continue
    return reusable


def route_rows(route_xml: Path, route_meta: Path) -> list[dict]:
    metadata = json.loads(route_meta.read_text(encoding="utf-8"))
    lengths = {
        int(row["index"]): float(row["length_m"])
        for row in metadata["selected"]
    }
    rows = []
    for index, route in enumerate(ET.parse(route_xml).getroot().findall("route")):
        scenario_types = sorted(
            {node.get("type", "unknown") for node in route.findall("./scenarios/scenario")}
        ) or ["noScenarios"]
        if len(scenario_types) != 1:
            raise RuntimeError(f"route {index} has multiple scenario types: {scenario_types}")
        rows.append(
            {
                "route_id": index,
                "scenario_type": scenario_types[0],
                "town": route.get("town"),
                "source_file": route.get("source_file", ""),
                "source_id": route.get("source_id", ""),
                "length_m": lengths[index],
            }
        )
    return rows


def stable_key(seed: int, *values: object) -> str:
    text = ":".join([str(seed), *(str(value) for value in values)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def select_routes(
    rows: list[dict],
    reusable: dict[int, dict],
    target_frames: int,
    scenario_fraction: float,
    max_route_frames: int,
    seed: int,
) -> tuple[list[dict], dict[str, int], float]:
    valid_ratios = [
        reusable[row["route_id"]]["frames"] / row["length_m"]
        for row in rows
        if row["route_id"] in reusable and row["length_m"] > 0
    ]
    if not valid_ratios:
        raise RuntimeError("no reusable routes were found to estimate route duration")
    global_ratio = statistics.median(valid_ratios)
    ratios_by_type: dict[str, list[float]] = collections.defaultdict(list)
    for row in rows:
        route_id = row["route_id"]
        if route_id in reusable and row["length_m"] > 0:
            ratios_by_type[row["scenario_type"]].append(
                reusable[route_id]["frames"] / row["length_m"]
            )

    scenario_types = sorted(
        {row["scenario_type"] for row in rows if row["scenario_type"] != "noScenarios"}
    )
    per_scenario = round(target_frames * scenario_fraction / len(scenario_types))
    quotas = {scenario_type: per_scenario for scenario_type in scenario_types}
    quotas["noScenarios"] = target_frames - sum(quotas.values())

    selected: list[dict] = []
    for scenario_type in [*scenario_types, "noScenarios"]:
        ratio = (
            statistics.median(ratios_by_type[scenario_type])
            if ratios_by_type[scenario_type]
            else global_ratio
        )
        groups: dict[str, list[dict]] = collections.defaultdict(list)
        for row in rows:
            if row["scenario_type"] != scenario_type or row["route_id"] == 276:
                continue
            reused = row["route_id"] in reusable
            estimate = (
                reusable[row["route_id"]]["frames"]
                if reused
                else round(row["length_m"] * ratio)
            )
            estimate = max(20, min(max_route_frames, estimate))
            candidate = {
                **row,
                "estimated_frames": estimate,
                "reuse": reused,
                "reuse_raw_path": (
                    reusable[row["route_id"]]["raw_path"] if reused else None
                ),
            }
            groups[row["town"]].append(candidate)

        for town, candidates in groups.items():
            candidates.sort(
                key=lambda row: (
                    not row["reuse"],
                    stable_key(seed, scenario_type, town, row["route_id"]),
                )
            )

        total = 0
        town_usage: collections.Counter[str] = collections.Counter()
        chosen: list[dict] = []
        while total < quotas[scenario_type]:
            nonempty = [town for town in sorted(groups) if groups[town]]
            if not nonempty:
                raise RuntimeError(
                    f"route pool exhausted for {scenario_type}: {total}/{quotas[scenario_type]}"
                )
            least_used = min(town_usage[town] for town in nonempty)
            towns = [town for town in nonempty if town_usage[town] == least_used]
            options = []
            remaining = quotas[scenario_type] - total
            for town in towns:
                candidate = min(
                    groups[town],
                    key=lambda row: (
                        0
                        if row["reuse"]
                        and row["estimated_frames"]
                        <= remaining + max(100, round(0.2 * quotas[scenario_type]))
                        else 1,
                        abs(remaining - row["estimated_frames"]),
                        row["route_id"],
                    ),
                )
                options.append(
                    (
                        abs(remaining - candidate["estimated_frames"]),
                        not candidate["reuse"],
                        town,
                        candidate,
                    )
                )
            _, _, town, candidate = min(options)
            groups[town].remove(candidate)
            town_usage[town] += 1
            chosen.append(candidate)
            total += candidate["estimated_frames"]
        selected.extend(chosen)

    selected.sort(key=lambda row: row["route_id"])
    return selected, quotas, global_ratio


def relative_symlink(target: Path, link: Path) -> None:
    link.symlink_to(os.path.relpath(target, start=link.parent), target_is_directory=True)


def create_reuse_view(row: dict, output_root: Path, work_root: Path) -> None:
    route_id = row["route_id"]
    raw = Path(row["reuse_raw_path"])
    view = output_root / "data" / f"route_{route_id:05d}"
    view.mkdir(parents=True, exist_ok=False)

    remap = {
        "rgb": raw / "rgb",
        "rgb_canonical": raw / "rgb_canonical",
        "lidar": raw / "lidar_shifted",
        "lidar_canonical": raw / "lidar",
    }
    excluded = {"rgb", "rgb_canonical", "lidar", "lidar_shifted"}
    for child in sorted(raw.iterdir()):
        if child.name in excluded or child.name == "paired_sensor_manifest.json":
            continue
        link = view / child.name
        if child.is_dir():
            relative_symlink(child, link)
        else:
            link.symlink_to(os.path.relpath(child, start=view))
    for name, target in remap.items():
        relative_symlink(target, view / name)

    manifest = {
        "schema": "tesla_scenario_balanced_paired_rgb_lidar_v1",
        "route_id": route_id,
        "scenario_type": row["scenario_type"],
        "town": row["town"],
        "reused": True,
        "raw_source": str(raw),
        "streams": {
            "rgb": {"role": "shifted", "position": [1.25, 0.0, 1.95]},
            "rgb_canonical": {"role": "canonical", "position": [-1.5, 0.0, 2.0]},
            "lidar": {"role": "shifted", "position": [0.2, 0.0, 2.35]},
            "lidar_canonical": {"role": "canonical", "position": [0.0, 0.0, 2.5]},
        },
    }
    (view / "paired_sensor_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    done = work_root / "queue" / "done" / f"route_{route_id:05d}.done"
    done.write_text(
        "\n".join(
            [
                f"route={route_id}",
                "source=reused",
                f"data={view}",
                f"raw={raw}",
                f"frames={row['estimated_frames']}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    if not 0.0 < args.scenario_fraction < 1.0:
        raise ValueError("--scenario-fraction must be between zero and one")
    manifest_json = args.output_root / "selection_manifest.json"
    if manifest_json.exists():
        raise RuntimeError(f"refusing to replace existing manifest: {manifest_json}")

    for path in (
        args.output_root / "data",
        args.output_root / "results",
        args.output_root / "partial_failed",
        args.work_root / "queue" / "claims",
        args.work_root / "queue" / "done",
        args.work_root / "queue" / "attempts",
        args.work_root / "queue" / "deferred",
        args.work_root / "queue" / "skipped",
        args.work_root / "logs",
        args.work_root / "staging",
    ):
        path.mkdir(parents=True, exist_ok=True)

    reusable = read_done_markers(args.reuse_done, args.max_route_frames)
    rows = route_rows(args.route_xml, args.route_meta)
    selected, quotas, ratio = select_routes(
        rows,
        reusable,
        args.target_frames,
        args.scenario_fraction,
        args.max_route_frames,
        args.seed,
    )

    for row in selected:
        if row["reuse"]:
            create_reuse_view(row, args.output_root, args.work_root)

    summary = {
        "dataset_name": args.output_root.name,
        "schema": "tesla_scenario_balanced_paired_rgb_lidar_v1",
        "target_frames": args.target_frames,
        "target_hours_at_4hz": args.target_frames / 4 / 3600,
        "scenario_fraction": args.scenario_fraction,
        "background_fraction": 1.0 - args.scenario_fraction,
        "seed": args.seed,
        "max_route_frames": args.max_route_frames,
        "route_xml": str(args.route_xml),
        "route_meta": str(args.route_meta),
        "frame_per_meter_estimate": ratio,
        "quotas_by_scenario_type": quotas,
        "selected_route_count": len(selected),
        "estimated_frames": sum(row["estimated_frames"] for row in selected),
        "reused_route_count": sum(row["reuse"] for row in selected),
        "reused_frames": sum(
            row["estimated_frames"] for row in selected if row["reuse"]
        ),
        "new_route_count": sum(not row["reuse"] for row in selected),
        "new_estimated_frames": sum(
            row["estimated_frames"] for row in selected if not row["reuse"]
        ),
        "selected": selected,
    }
    manifest_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output_root / "selection_manifest.tsv").open("w", encoding="utf-8") as stream:
        stream.write(
            "route_id\tscenario_type\ttown\testimated_frames\treuse\tsource_file\n"
        )
        for row in selected:
            stream.write(
                f"{row['route_id']}\t{row['scenario_type']}\t{row['town']}\t"
                f"{row['estimated_frames']}\t{int(row['reuse'])}\t{row['source_file']}\n"
            )
    (args.output_root / "DATASET_CARD.json").write_text(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "dataset_name",
                    "schema",
                    "target_frames",
                    "target_hours_at_4hz",
                    "scenario_fraction",
                    "background_fraction",
                    "seed",
                    "max_route_frames",
                    "selected_route_count",
                    "estimated_frames",
                    "reused_route_count",
                    "reused_frames",
                    "new_route_count",
                    "new_estimated_frames",
                    "quotas_by_scenario_type",
                )
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "selected"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
