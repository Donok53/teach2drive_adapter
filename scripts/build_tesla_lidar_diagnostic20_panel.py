#!/usr/bin/env python3
"""Freeze the agreed 10/5/5 Bench2Drive LiDAR diagnostic panel."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path


# Agreed composition: 10 LiDAR-sensitive, 5 stable, 5 commonly hard routes.
# Sensitive routes deliberately cover ten different towns while retaining a
# large canonical-minus-shifted LiDAR gap. Stable/hard routes add Town01 and
# Town11 and avoid repeated scenario types inside each subgroup.
SELECTION = {
    "sensitive": [25854, 24759, 23700, 25968, 28048, 24340, 27529, 26408, 3708, 25439],
    "stable": [24841, 24252, 23687, 3540, 26944],
    "hard": [26393, 25424, 2390, 3373, 26405],
}


def load_records(patterns: list[str]) -> dict[int, dict]:
    records: dict[int, dict] = {}
    for pattern in patterns:
        for path in sorted(Path(pattern).parent.glob(Path(pattern).name)):
            data = json.loads(path.read_text(encoding="utf-8"))
            for record in data.get("_checkpoint", {}).get("records", []):
                route_id = int(record["route_id"].split("_")[1])
                if route_id in records:
                    raise ValueError(f"duplicate route {route_id}: {path}")
                records[route_id] = record
    return records


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score(record: dict) -> float:
    return float(record["scores"]["score_composed"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--canonical-run", required=True)
    parser.add_argument("--shifted-clean-run", required=True)
    parser.add_argument("--shifted-rescue-run", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    canonical_run = Path(args.canonical_run).resolve()
    clean_run = Path(args.shifted_clean_run).resolve()
    rescue_run = Path(args.shifted_rescue_run).resolve()
    output = Path(args.output_dir).resolve()
    routes_dir = output / "routes"
    routes_dir.mkdir(parents=True, exist_ok=True)

    canonical = load_records([str(canonical_run / "results" / "*.json")])
    shifted = load_records(
        [str(clean_run / "results" / "*.json"), str(rescue_run / "results" / "*.json")]
    )
    if len(canonical) != 220 or len(shifted) != 220 or set(canonical) != set(shifted):
        raise ValueError(
            f"expected matched 220 records; canonical={len(canonical)} shifted={len(shifted)}"
        )

    xml_by_id: dict[int, Path] = {}
    for source in sorted((canonical_run / "queue" / "routes").glob("*.xml")):
        root = ET.parse(source).getroot()
        route = root.find("route")
        if route is None:
            raise ValueError(f"route element missing: {source}")
        route_id = int(route.attrib["id"])
        if route_id in xml_by_id:
            raise ValueError(f"duplicate route XML id {route_id}")
        xml_by_id[route_id] = source
    if len(xml_by_id) != 220:
        raise ValueError(f"expected 220 source XML files, found {len(xml_by_id)}")

    rows: list[dict[str, str | int | float]] = []
    task_lines: list[str] = []
    seen: set[int] = set()
    for group, route_ids in SELECTION.items():
        for group_index, route_id in enumerate(route_ids):
            if route_id in seen:
                raise ValueError(f"route selected twice: {route_id}")
            seen.add(route_id)
            can = canonical[route_id]
            shf = shifted[route_id]
            can_score, shf_score = score(can), score(shf)
            if group == "sensitive" and not (can_score >= 90 and can_score - shf_score >= 40):
                raise ValueError(f"sensitive criterion failed for route {route_id}")
            if group == "stable" and not (can_score >= 99.9 and shf_score >= 99.9):
                raise ValueError(f"stable criterion failed for route {route_id}")
            if group == "hard" and not (0 < can_score < 99.9 and 0 < shf_score < 99.9):
                raise ValueError(f"hard criterion failed for route {route_id}")

            key = f"{group}_n{group_index:02d}_r{route_id}"
            destination = routes_dir / f"{key}.xml"
            shutil.copyfile(xml_by_id[route_id], destination)
            task_lines.append(f"{key}\t{destination}")
            rows.append(
                {
                    "order": len(rows),
                    "group": group,
                    "group_index": group_index,
                    "key": key,
                    "route_id": route_id,
                    "town": can["town_name"],
                    "scenario": can["scenario_name"],
                    "weather": can["weather_id"],
                    "canonical_lidar_ds": can_score,
                    "shifted_lidar_ds": shf_score,
                    "canonical_minus_shifted": can_score - shf_score,
                    "canonical_status": can["status"],
                    "shifted_status": shf["status"],
                    "route_xml": str(destination),
                    "route_xml_sha256": sha256(destination),
                }
            )

    if len(rows) != 20 or len(seen) != 20:
        raise ValueError("diagnostic panel must contain exactly 20 unique routes")
    sensitive_towns = {row["town"] for row in rows if row["group"] == "sensitive"}
    if len(sensitive_towns) != 10:
        raise ValueError(f"sensitive set must cover ten towns, found {sorted(sensitive_towns)}")

    fieldnames = list(rows[0])
    with (output / "manifest.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    (output / "tasks.tsv").write_text("\n".join(task_lines) + "\n", encoding="utf-8")
    selection = {
        "name": "tesla_lidar_diagnostic20_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "count": 20,
            "composition": {key: len(value) for key, value in SELECTION.items()},
            "rep": 0,
            "seed": 0,
            "selection_basis": (
                "matched completed B2D220 shifted-camera runs; sensitive=canonical LiDAR good "
                "and shifted LiDAR sharply worse, stable=both DS100, hard=both partial"
            ),
            "sensitive_town_count": 10,
        },
        "sources": {
            "canonical_lidar": str(canonical_run),
            "shifted_lidar_clean": str(clean_run),
            "shifted_lidar_rescue": str(rescue_run),
        },
        "routes": rows,
    }
    (output / "selection.json").write_text(
        json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    panel_hash = hashlib.sha256(
        "".join(str(row["route_xml_sha256"]) for row in rows).encode("ascii")
    ).hexdigest()
    (output / "PANEL_SHA256.txt").write_text(panel_hash + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Tesla LiDAR diagnostic 20 v1\n\n"
        "Frozen Bench2Drive panel: 10 LiDAR-sensitive + 5 stable + 5 commonly hard routes.\n"
        "All comparisons use the exact copied route XMLs, rep0, seed0.\n\n"
        f"Panel SHA-256: `{panel_hash}`\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "routes": len(rows), "sha256": panel_hash}, indent=2))


if __name__ == "__main__":
    main()
