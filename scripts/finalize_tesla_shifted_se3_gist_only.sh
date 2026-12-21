#!/usr/bin/env bash
set -euo pipefail

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
GARAGE_ROOT=${HOME_ROOT}/teach2drive/workspace/carla_garage_vehicle_20260824
B2D_ROOT=${GARAGE_ROOT}/Bench2Drive
MAIN_RUN=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_220_gist_valid_v1_20260826
SHARD2_RUN=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_shard2_gist_helper_20260826
SHARD3_RUN=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_shard3_gist_helpers_20260826
LOG=${MAIN_RUN}/finalizer.log

mkdir -p "${MAIN_RUN}/results" "${MAIN_RUN}/metric_data" "${MAIN_RUN}/logs"

log() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "${LOG}"
}

record_count() {
  python3 - "$1" <<'PY'
import json, sys
try:
    print(len(json.load(open(sys.argv[1]))["_checkpoint"]["records"]))
except Exception:
    print(0)
PY
}

log "waiting for all four valid GIST shards"
while true; do
  s0=$(record_count "${MAIN_RUN}/results/bench2drive_0.json")
  s1=$(record_count "${MAIN_RUN}/results/bench2drive_1.json")
  s2=$(record_count "${SHARD2_RUN}/results/bench2drive_2.json")
  s3h=$(record_count "${SHARD3_RUN}/results/bench2drive_3_head.json")
  s3t=$(record_count "${SHARD3_RUN}/results/bench2drive_3_tail.json")
  if (( s0 == 55 && s1 == 55 && s2 == 55 && s3h == 28 && s3t == 27 )); then
    break
  fi
  sleep 30
done
log "all GIST evaluations complete; validating scenario initialization"

skip_total=$({ grep -h "Skipping scenario" \
  "${MAIN_RUN}/logs/shard0_gpu3.log" \
  "${MAIN_RUN}/logs/shard1_gpu2.log" \
  "${SHARD2_RUN}/shard2.log" \
  "${SHARD3_RUN}/logs/head.log" \
  "${SHARD3_RUN}/logs/tail.log" 2>/dev/null || true; } | wc -l)
if (( skip_total != 0 )); then
  log "refusing to finalize: detected ${skip_total} skipped scenarios"
  exit 8
fi

cp "${SHARD2_RUN}/results/bench2drive_2.json" "${MAIN_RUN}/results/bench2drive_2.json"
python3 - \
  "${SHARD3_RUN}/results/bench2drive_3_head.json" \
  "${SHARD3_RUN}/results/bench2drive_3_tail.json" \
  "${MAIN_RUN}/results/bench2drive_3.json" <<'PY'
import json
import sys

head_path, tail_path, output_path = sys.argv[1:]
head = json.load(open(head_path, "r", encoding="utf-8"))
tail = json.load(open(tail_path, "r", encoding="utf-8"))
records = head["_checkpoint"]["records"] + tail["_checkpoint"]["records"]
if len(records) != 55 or len({record["route_id"] for record in records}) != 55:
    raise SystemExit("invalid shard3 split results")
for index, record in enumerate(records):
    record["index"] = index
output = dict(head)
checkpoint = dict(head["_checkpoint"])
checkpoint["records"] = records
checkpoint["progress"] = [55, 55]
checkpoint["global_record"] = {}
output["_checkpoint"] = checkpoint
output["entry_status"] = "Finished"
with open(output_path, "w", encoding="utf-8") as stream:
    json.dump(output, stream, indent=2)
PY

cp -a "${SHARD2_RUN}/metric_data/." "${MAIN_RUN}/metric_data/"
cp -a "${SHARD3_RUN}/metric_data/head/." "${MAIN_RUN}/metric_data/"
cp -a "${SHARD3_RUN}/metric_data/tail/." "${MAIN_RUN}/metric_data/"

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
export CARLA_ROOT=${DATA_ROOT}/carla-simulator
export PYTHONPATH="${DATA_ROOT}/runtime/carla_py310:${CARLA_ROOT}/PythonAPI/carla:${GARAGE_ROOT}:${B2D_ROOT}/leaderboard:${B2D_ROOT}/scenario_runner:${PYTHONPATH:-}"
cd "${B2D_ROOT}"

log "running official Bench2Drive merge and reports on GIST"
python tools/merge_route_json.py -f "${MAIN_RUN}/results" > "${MAIN_RUN}/official_merge.log" 2>&1
python tools/ability_benchmark.py \
  -f leaderboard/data/bench2drive220.xml \
  -r "${MAIN_RUN}/results/merged.json" \
  > "${MAIN_RUN}/official_ability.log" 2>&1 || true
python tools/efficiency_smoothness_benchmark.py \
  -f "${MAIN_RUN}/results/merged.json" \
  -m "${MAIN_RUN}/metric_data" \
  > "${MAIN_RUN}/official_efficiency_smoothness.log" 2>&1 || true

date --iso-8601=seconds > "${MAIN_RUN}/ALL_COMPLETE"
log "GIST-only official Bench2Drive evaluation finalized"
