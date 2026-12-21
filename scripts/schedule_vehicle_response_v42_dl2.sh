#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
ADAPTER_ROOT=${ADAPTER_ROOT:-${ROOT}/code/teach2drive_adapter}
DATA_ROOT=${DATA_ROOT:-${ROOT}/data}
WAIT_SESSION=${WAIT_SESSION:-v41_h12_scheduler}
GPU=${GPU:-1}
PORT=${PORT:-2080}
TM_PORT=${TM_PORT:-8080}

CONTROL_RUN=eval_paired_response_gap_v38_fixed_blend000_selected8_seed0_20260821
SELECTED_RUN=eval_vehicle_response_v42_natural_auto_h12_cap008_selected8_seed0_20260821
FULL_PREFIX=eval_vehicle_response_v42_natural_auto_h12_cap008_full20
ADAPTER_PATH=/data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v32_straight_baseblend0.json

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do
  sleep 15
done
while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do
  sleep 3
done

run_eval() {
  local run_name=$1
  local seed=$2
  local total=$3
  local mission_indices=$4
  cd "${ADAPTER_ROOT}"
  env \
    GPU="${GPU}" CARLA_GRAPHICS_ADAPTER=1 PORT="${PORT}" TM_PORT="${TM_PORT}" \
    SEED="${seed}" RUN_NAME="${run_name}" TOTAL="${total}" \
    MISSION_INDICES="${mission_indices}" MAX_ATTEMPTS=12 \
    CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_vehicle_response_adapter_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_VEHICLE_RESPONSE_ADAPTER="${ADAPTER_PATH}" \
    TFPP_VEHICLE_RESPONSE_BLEND=1.0 \
    TFPP_VEHICLE_RESPONSE_LONGITUDINAL=1 \
    TFPP_VEHICLE_RESPONSE_LONGITUDINAL_BLEND=1.0 \
    TFPP_VEHICLE_RESPONSE_MAX_LONGITUDINAL_DELTA=0.08 \
    TFPP_VEHICLE_RESPONSE_TRACE="/data/dataset/byeongjae/runs/${run_name}/traces/vehicle_response.jsonl" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash scripts/supervise_policy_preserving_adapter_eval_dl2.sh
}

score_summary() {
  python3 - "$1" <<'PY_SCORE'
import csv
import statistics
import sys
with open(sys.argv[1], encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle, delimiter="\t"))
passes = sum(row["outcome"] == "PASS" for row in rows)
composed = [float(row["score_composed"]) for row in rows]
route = [float(row["score_route"]) for row in rows]
print(len(rows), passes, statistics.fmean(composed), statistics.fmean(route))
PY_SCORE
}

run_eval "${SELECTED_RUN}" 0 8 0,3,5,7,10,13,16,17

manifest=${DATA_ROOT}/runs/${SELECTED_RUN}/run_manifest.txt
grep -qx 'vehicle_response_longitudinal=1' "${manifest}"
grep -qx 'vehicle_response_max_longitudinal_delta=0.08' "${manifest}"

read -r control_rows control_pass control_mean control_route < <(
  score_summary "${DATA_ROOT}/runs/${CONTROL_RUN}/summary.tsv"
)
read -r candidate_rows candidate_pass candidate_mean candidate_route < <(
  score_summary "${DATA_ROOT}/runs/${SELECTED_RUN}/summary.tsv"
)
echo "control rows=${control_rows} pass=${control_pass} composed=${control_mean} route=${control_route}"
echo "candidate rows=${candidate_rows} pass=${candidate_pass} composed=${candidate_mean} route=${candidate_route}"

python3 - "${candidate_rows}" "${candidate_pass}" "${candidate_mean}" "${candidate_route}" \
  "${control_pass}" "${control_mean}" "${control_route}" <<'PY_GATE'
import sys
candidate_rows, candidate_pass = map(int, sys.argv[1:3])
candidate_mean, candidate_route = map(float, sys.argv[3:5])
control_pass = int(sys.argv[5])
control_mean, control_route = map(float, sys.argv[6:8])
ok = (
    candidate_rows == 8
    and candidate_pass >= control_pass
    and candidate_mean >= control_mean - 2.0
    and candidate_route >= control_route - 2.0
)
raise SystemExit(0 if ok else 1)
PY_GATE

for seed in 0 1 2; do
  run_name=${FULL_PREFIX}_seed${seed}_20260821
  run_eval "${run_name}" "${seed}" 20 ""
  read -r rows passes mean route < <(
    score_summary "${DATA_ROOT}/runs/${run_name}/summary.tsv"
  )
  echo "full20 seed=${seed} rows=${rows} pass=${passes} composed=${mean} route=${route}"
  if (( rows != 20 || passes < 14 )); then
    exit 20
  fi
done

echo "v42 reached the 14/20 target on seeds 0, 1, and 2"
