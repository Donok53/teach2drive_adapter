#!/usr/bin/env bash
set -euo pipefail

CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
POLL_SEC=${POLL_SEC:-60}
DATA_ROOT=${DATA_ROOT:-/home/jovyan/dataset/byeongjae}
PANEL_DIR=${PANEL_DIR:-${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
PLACEMENT_TRAIN_RUN=${PLACEMENT_TRAIN_RUN:-${DATA_ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
PRE_RUN=${PRE_RUN:-${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_only_220_no_low_gist_4gpu_20260831}
POST_RUN=${POST_RUN:-${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_post_only_220_no_low_gist_2gpu_20260831}
RESCUE_ROOT=${RESCUE_ROOT:-${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_unresolved_rescue_before_disentangled_train_20260831}
WORKER=${WORKER:-${CODE}/scripts/run_tesla_se3_placement_b2d220_worker_gist_paper.sh}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"
}

evaluation_processes_active() {
  pgrep -f 'leaderboard_evaluator.py' >/dev/null ||
    pgrep -f 'run_tesla_se3_placement_b2d220_worker_gist_paper.sh' >/dev/null
}

build_rescue_panel() {
  local source_run=$1 output_panel=$2
  mkdir -p "${output_panel}/routes"
  "${PY}" - "${PANEL_DIR}/tasks.tsv" "${source_run}" "${output_panel}" <<'PY'
import hashlib
import json
import shutil
import sys
from pathlib import Path

tasks_path, source_text, output_text = sys.argv[1:]
source = Path(source_text)
output = Path(output_text)
missing = []
for line in Path(tasks_path).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    key, route_text = line.split("\t", 1)
    result = source / "results" / f"{key}.json"
    try:
        records = json.loads(result.read_text(encoding="utf-8"))["_checkpoint"]["records"]
    except Exception:
        records = []
    if len(records) != 1:
        missing.append((key, Path(route_text)))

lines = []
for key, route in missing:
    destination = output / "routes" / f"{key}.xml"
    shutil.copy2(route, destination)
    lines.append(f"{key}\t{destination}")
payload = "\n".join(lines) + ("\n" if lines else "")
(output / "tasks.tsv").write_text(payload, encoding="utf-8")
(output / "PANEL_SHA256.txt").write_text(
    hashlib.sha256(payload.encode("utf-8")).hexdigest() + "\n", encoding="utf-8"
)
print(len(missing))
PY
}

merge_rescue_results() {
  local source_run=$1 rescue_run=$2
  "${PY}" - "${PANEL_DIR}/tasks.tsv" "${source_run}" "${rescue_run}" <<'PY'
import csv
import json
import os
import shutil
import sys
from pathlib import Path

tasks_path, source_text, rescue_text = sys.argv[1:]
source = Path(source_text)
rescue = Path(rescue_text)
task_keys = {
    line.split("\t", 1)[0]
    for line in Path(tasks_path).read_text(encoding="utf-8").splitlines()
    if line.strip()
}
fields = [
    "mission", "group", "route_id", "town", "scenario", "weather",
    "outcome", "status", "score_route", "score_penalty", "score_composed",
    "num_infractions", "attempts",
]
summary_path = source / "summary_gpu0.tsv"

def record_row(key, record):
    scores = record.get("scores", {})
    route = float(scores.get("score_route", 0.0))
    penalty = float(scores.get("score_penalty", 0.0))
    composed = float(scores.get("score_composed", 0.0))
    return {
        "mission": key,
        "group": key.split("_n", 1)[0],
        "route_id": record.get("route_id", ""),
        "town": record.get("town_name", ""),
        "scenario": record.get("scenario_name", ""),
        "weather": record.get("weather_id", ""),
        "outcome": "PASS" if route >= 99.999 and penalty >= 0.999999 and composed >= 99.999 else "FAIL",
        "status": record.get("status", ""),
        "score_route": route,
        "score_penalty": penalty,
        "score_composed": composed,
        "num_infractions": record.get("num_infractions", 0),
        "attempts": "rescue",
    }

merged = []
for result in sorted((rescue / "results").glob("*.json")):
    key = result.stem
    if key not in task_keys:
        continue
    try:
        records = json.loads(result.read_text(encoding="utf-8"))["_checkpoint"]["records"]
    except Exception:
        continue
    if len(records) != 1:
        continue
    destination = source / "results" / result.name
    shutil.copy2(result, destination)
    merged.append(record_row(key, records[0]))
    done = source / "queue" / "done" / f"{key}.done"
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text("result=valid\ngpu=rescue\nattempt=rescue\n", encoding="utf-8")

if merged:
    replaced = {row["mission"] for row in merged}
    for path in source.glob("summary_gpu*.tsv"):
        try:
            with path.open(newline="", encoding="utf-8") as stream:
                rows = [row for row in csv.DictReader(stream, delimiter="\t") if row.get("mission") not in replaced]
        except (OSError, csv.Error):
            continue
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    existing = []
    if summary_path.exists():
        with summary_path.open(newline="", encoding="utf-8") as stream:
            existing = list(csv.DictReader(stream, delimiter="\t"))
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(existing + merged)
    with (source / "RESCUED_UNRESOLVED.tsv").open("a", encoding="utf-8") as stream:
        for row in merged:
            stream.write(f"{row['mission']}\t{rescue}\n")
print(len(merged))
PY
}

rescue_until_complete() {
  local variant=$1 source_run=$2 round=0 missing panel rescue_run merged rc
  while true; do
    round=$((round + 1))
    panel="${RESCUE_ROOT}/${variant}/round_${round}/panel"
    rescue_run="${RESCUE_ROOT}/${variant}/round_${round}/run"
    missing=$(build_rescue_panel "${source_run}" "${panel}")
    if (( missing == 0 )); then
      status "rescue complete variant=${variant}; valid=220/220"
      date --iso-8601=seconds > "${source_run}/RESCUE_COMPLETE"
      return
    fi
    status "rescue start variant=${variant} round=${round} unresolved=${missing} gpu=0 solo"
    mkdir -p "${rescue_run}"
    set +e
    env TRAIN_RUN="${PLACEMENT_TRAIN_RUN}" PANEL_DIR="${panel}" RUN_DIR="${rescue_run}" \
      EXPECTED_TASKS="${missing}" MAX_INFRA_RETRIES=5 ROUTE_TIMEOUT_SEC=7200 \
      PAPER_EVAL_MODE=0 CARLA_SERVER_ARGS=' ' \
      bash "${WORKER}" "${variant}" 0 42000 62000
    rc=$?
    set -e
    merged=$(merge_rescue_results "${source_run}" "${rescue_run}")
    status "rescue round complete variant=${variant} round=${round} rc=${rc} merged=${merged}"
    if (( merged == 0 )); then
      status "no rescue progress variant=${variant}; retrying solo after ${POLL_SEC}s"
      sleep "${POLL_SEC}"
    fi
  done
}

while evaluation_processes_active; do
  status 'Bench2Drive evaluation/worker still active; rescue and training remain queued.'
  sleep "${POLL_SEC}"
done

status 'No evaluator or queue worker remains; checking both evaluations for unresolved routes.'
mkdir -p "${RESCUE_ROOT}"
rescue_until_complete pre_only "${PRE_RUN}"
rescue_until_complete post_only "${POST_RUN}"

status 'Both evaluations have 220/220 valid results; starting disentangled 3-member training.'
exec "${CODE}/scripts/run_tesla_disentangled_sensor_feature_train_gist.sh"
