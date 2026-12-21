#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
GPU=${GPU:-1}
PORT=${PORT:-2080}
TM_PORT=${TM_PORT:-8080}
SELECTED_RUN=${SELECTED_RUN:-eval_vehicle_response_v67_v28_longitudinalonly_selected8_seed0_20260821}
FULL_PREFIX=${FULL_PREFIX:-eval_vehicle_response_v67_v28_longitudinalonly_full20}
PANEL=${PANEL:-0,3,5,7,10,13,16,17}
TARGET_PASSES=${TARGET_PASSES:-5}
ADAPTER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json

while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do sleep 3; done

run_eval() {
  local run_name=$1 seed=$2 total=$3 panel=$4
  cd "${REPO}"
  env GPU="${GPU}" CARLA_GRAPHICS_ADAPTER=0 PORT="${PORT}" TM_PORT="${TM_PORT}" \
    SEED="${seed}" RUN_NAME="${run_name}" TOTAL="${total}" MISSION_INDICES="${panel}" \
    MAX_ATTEMPTS=24 MISSION_TIMEOUT_SEC=1200 CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_vehicle_response_adapter_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_VEHICLE_RESPONSE_ADAPTER="${ADAPTER}" \
    TFPP_VEHICLE_RESPONSE_BLEND=0.0 \
    TFPP_VEHICLE_RESPONSE_LONGITUDINAL=1 \
    TFPP_VEHICLE_RESPONSE_LONGITUDINAL_BLEND=1.0 \
    TFPP_VEHICLE_RESPONSE_MAX_STEER_DELTA=0.02 \
    TFPP_VEHICLE_RESPONSE_TRACE="/data/dataset/byeongjae/runs/${run_name}/traces/vehicle_response.jsonl" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 \
    bash scripts/supervise_policy_preserving_adapter_eval_dl2.sh
}

score() {
  awk -F'\t' 'NR>1 {n++; if ($3=="PASS") p++; c+=$8; r+=$6} END {printf "%d %d %.6f %.6f\n",n+0,p+0,n?c/n:0,n?r/n:0}' "$1"
}

run_eval "${SELECTED_RUN}" 0 8 "${PANEL}"
manifest=${DATA}/runs/${SELECTED_RUN}/run_manifest.txt
grep -qx 'vehicle_response_blend=0.0' "${manifest}"
grep -qx 'vehicle_response_longitudinal=1' "${manifest}"
grep -qx 'vehicle_response_max_steer_delta=0.02' "${manifest}"
read -r rows passes mean route < <(score "${DATA}/runs/${SELECTED_RUN}/summary.tsv")
echo "selected rows=${rows} pass=${passes} composed=${mean} route=${route}"
if (( rows != 8 || passes < TARGET_PASSES )); then exit 20; fi

for seed in 0 1 2; do
  run_name=${FULL_PREFIX}_seed${seed}_20260821
  run_eval "${run_name}" "${seed}" 20 ""
  read -r rows passes mean route < <(score "${DATA}/runs/${run_name}/summary.tsv")
  echo "full20 seed=${seed} rows=${rows} pass=${passes} composed=${mean} route=${route}"
  if (( rows != 20 || passes < 14 )); then exit 21; fi
done

echo "v67 reached 14/20 on seeds 0, 1, and 2"
