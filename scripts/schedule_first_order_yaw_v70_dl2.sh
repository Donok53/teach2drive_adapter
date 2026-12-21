#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
GPU=${GPU:-0}
PORT=${PORT:-2090}
TM_PORT=${TM_PORT:-8090}
SELECTED_RUN=${SELECTED_RUN:-eval_first_order_yaw_v70_cap002_selected8_seed0_20260821}
FULL_PREFIX=${FULL_PREFIX:-eval_first_order_yaw_v70_cap002_full20}
PANEL=${PANEL:-0,3,5,7,10,13,16,17}
TARGET_PASSES=${TARGET_PASSES:-5}
RESPONSE_ADAPTER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json
YAW_ADAPTER=/data/dataset/byeongjae/runs/fit_first_order_yaw_v70_20260821/adapter.json

while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do sleep 3; done

run_eval() {
  local run_name=$1 seed=$2 total=$3 panel=$4
  cd "${REPO}"
  env GPU="${GPU}" CARLA_GRAPHICS_ADAPTER=1 PORT="${PORT}" TM_PORT="${TM_PORT}" \
    SEED="${seed}" RUN_NAME="${run_name}" TOTAL="${total}" MISSION_INDICES="${panel}" \
    MAX_ATTEMPTS=24 MISSION_TIMEOUT_SEC=1200 CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_first_order_yaw_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_VEHICLE_RESPONSE_ADAPTER="${RESPONSE_ADAPTER}" \
    TFPP_VEHICLE_RESPONSE_BLEND=0.0 \
    TFPP_VEHICLE_RESPONSE_LONGITUDINAL=1 \
    TFPP_VEHICLE_RESPONSE_LONGITUDINAL_BLEND=1.0 \
    TFPP_VEHICLE_RESPONSE_TRACE="/data/dataset/byeongjae/runs/${run_name}/traces/vehicle_response.jsonl" \
    TFPP_FIRST_ORDER_YAW_ADAPTER="${YAW_ADAPTER}" \
    TFPP_FIRST_ORDER_YAW_BLEND=1.0 \
    TFPP_FIRST_ORDER_YAW_MAX_STEER_DELTA=0.02 \
    TFPP_FIRST_ORDER_YAW_VIRTUAL_SOURCE_ANCHOR=0.02 \
    TFPP_FIRST_ORDER_YAW_MINIMUM_SPEED=0.5 \
    TFPP_FIRST_ORDER_YAW_TRACE="/data/dataset/byeongjae/runs/${run_name}/traces/first_order_yaw.jsonl" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 \
    bash scripts/supervise_policy_preserving_adapter_eval_dl2.sh
}

score() {
  awk -F'\t' 'NR>1 {n++; if ($3=="PASS") p++; if ($3=="INVALID") i++; c+=$8; r+=$6}
    END {printf "%d %d %d %.6f %.6f\n",n+0,p+0,i+0,n?c/n:0,n?r/n:0}' "$1"
}

run_eval "${SELECTED_RUN}" 0 8 "${PANEL}"
manifest=${DATA}/runs/${SELECTED_RUN}/run_manifest.txt
grep -qx 'ego_vehicle_model=vehicle.tesla.model3' "${manifest}"
grep -qx 'vehicle_response_blend=0.0' "${manifest}"
grep -qx 'vehicle_response_longitudinal=1' "${manifest}"
grep -qx 'first_order_yaw_blend=1.0' "${manifest}"
grep -qx 'first_order_yaw_max_steer_delta=0.02' "${manifest}"
read -r rows passes invalid mean route < <(score "${DATA}/runs/${SELECTED_RUN}/summary.tsv")
echo "selected rows=${rows} pass=${passes} invalid=${invalid} composed=${mean} route=${route}"
if (( rows != 8 || invalid != 0 || passes < TARGET_PASSES )); then exit 20; fi

for seed in 0 1 2; do
  run_name=${FULL_PREFIX}_seed${seed}_20260821
  run_eval "${run_name}" "${seed}" 20 ""
  read -r rows passes invalid mean route < <(score "${DATA}/runs/${run_name}/summary.tsv")
  echo "full20 seed=${seed} rows=${rows} pass=${passes} invalid=${invalid} composed=${mean} route=${route}"
  if (( rows != 20 || invalid != 0 || passes < 14 )); then exit 21; fi
done

echo "v70 reached 14/20 on seeds 0, 1, and 2"
