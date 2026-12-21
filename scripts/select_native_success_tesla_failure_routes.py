#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path


KNOWN_SCENARIO_SKIP_ROUTES = {"23700", "23901", "23910", "23918", "23930", "24078", "24098"}


def load_records(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["_checkpoint"]["records"]
    except (OSError, KeyError, TypeError, ValueError):
        return []


def route_id(record: dict) -> str:
    return str(record.get("route_id", "")).replace("RouteScenario_", "").replace("_rep0", "")


def success(record: dict) -> bool:
    if record.get("status") not in {"Completed", "Perfect"}:
        return False
    return not any(
        values for name, values in record.get("infractions", {}).items()
        if name != "min_speed_infractions"
    )


def score(record: dict, name: str) -> float:
    try:
        return float(record.get("scores", {}).get(name, 0.0))
    except (TypeError, ValueError):
        return 0.0


def index(paths: list[Path]) -> dict[str, dict]:
    output = {}
    for path in paths:
        for record in load_records(path):
            output[route_id(record)] = record
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-results", nargs="+", required=True)
    parser.add_argument("--tesla-results", nargs="+", required=True)
    parser.add_argument("--tesla-retry-root", required=True)
    parser.add_argument("--route-xmls", nargs="+", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()

    native = index([Path(value) for value in args.native_results])
    tesla = index([Path(value) for value in args.tesla_results])
    retry_root = Path(args.tesla_retry_root)
    retry_status = {}
    for status_path in (retry_root / "status").glob("route_*.status"):
        key = status_path.stem.replace("route_", "")
        retry_status[key] = status_path.read_text(encoding="utf-8").strip()
        if retry_status[key] == "VALID":
            replacement = load_records(retry_root / "results" / f"route_{key}.json")
            if len(replacement) == 1:
                tesla[key] = replacement[0]
    route28330 = Path(
        "/home/jovyan/dataset/byeongjae/runs/"
        "eval_bench2drive_tesla_shifted_se3_route28330_retry_gist_gpu1_20260826/validated_result.json"
    )
    replacement = load_records(route28330)
    if len(replacement) == 1:
        tesla[route_id(replacement[0])] = replacement[0]

    selected = []
    excluded = []
    for key in sorted(native, key=lambda value: int(value)):
        if key in KNOWN_SCENARIO_SKIP_ROUTES:
            excluded.append({"route": key, "reason": "native baseline scenario setup was not clean"})
            continue
        if key not in tesla:
            excluded.append({"route": key, "reason": "missing Tesla baseline"})
            continue
        native_record, tesla_record = native[key], tesla[key]
        infrastructure_failure = tesla_record.get("status") == "Failed - Simulation crashed"
        if success(native_record) and not success(tesla_record) and not infrastructure_failure:
            selected.append({
                "route": key,
                "native_status": native_record.get("status"),
                "native_route": score(native_record, "score_route"),
                "native_ds": score(native_record, "score_composed"),
                "tesla_status": tesla_record.get("status"),
                "tesla_route": score(tesla_record, "score_route"),
                "tesla_ds": score(tesla_record, "score_composed"),
            })

    route_nodes = {}
    root_tag, root_attrib = "routes", {}
    for xml_path in [Path(value) for value in args.route_xmls]:
        root = ET.parse(xml_path).getroot()
        root_tag, root_attrib = root.tag, root.attrib
        for route in root.findall("route"):
            route_nodes[str(route.get("id"))] = route
    missing = [item["route"] for item in selected if item["route"] not in route_nodes]
    if missing:
        raise RuntimeError(f"selected route ids are absent from XML sources: {missing}")

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for part in range(2):
        root = ET.Element(root_tag, root_attrib)
        for index_value, item in enumerate(selected):
            if index_value % 2 == part:
                root.append(copy.deepcopy(route_nodes[item["route"]]))
        ET.ElementTree(root).write(
            output_root / f"selected_part{part}.xml", encoding="utf-8", xml_declaration=True,
        )
    report = {
        "contract": "native B2D success and clean Tesla shifted+SE3 baseline failure",
        "selected_count": len(selected),
        "selected": selected,
        "excluded": excluded,
        "tesla_retry_status": retry_status,
    }
    (output_root / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output_root / "selection.tsv").open("w", encoding="utf-8") as handle:
        handle.write("route\tnative_ds\ttesla_ds\ttesla_status\n")
        for item in selected:
            handle.write(
                f"{item['route']}\t{item['native_ds']:.6f}\t{item['tesla_ds']:.6f}\t{item['tesla_status']}\n"
            )
    print(json.dumps({"selected_count": len(selected), "output_root": str(output_root)}, indent=2))


if __name__ == "__main__":
    main()
