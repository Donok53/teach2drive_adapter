#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
WAIT_SESSION=${WAIT_SESSION:?Set WAIT_SESSION}
GPU=${GPU:-0}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-1}
PORT=${PORT:-2090}
TM_PORT=${TM_PORT:-8090}
ADAPTER_PATH=${ADAPTER_PATH:?Set ADAPTER_PATH}
FULL_PREFIX=${FULL_PREFIX:?Set FULL_PREFIX}

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do sleep 15; done
while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do sleep 3; done

run_eval() {
  local run_name=$1 seed=$2
  cd "${REPO}"
  env GPU="${GPU}" CARLA_GRAPHICS_ADAPTER="${CARLA_GRAPHICS_ADAPTER}" \
    PORT="${PORT}" TM_PORT="${TM_PORT}" SEED="${seed}" RUN_NAME="${run_name}" \
    CHECKPOINT=/dev/null TOTAL=20 MISSION_INDICES="" MAX_ATTEMPTS=24 \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_vehicle_response_adapter_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_VEHICLE_RESPONSE_ADAPTER="${ADAPTER_PATH}" \
    TFPP_VEHICLE_RESPONSE_BLEND=1.0 \
    TFPP_VEHICLE_RESPONSE_LONGITUDINAL=1 \
    TFPP_VEHICLE_RESPONSE_LONGITUDINAL_BLEND=1.0 \
    TFPP_VEHICLE_RESPONSE_MAX_STEER_DELTA=0.08 \
    TFPP_VEHICLE_RESPONSE_TRACE="/data/dataset/byeongjae/runs/${run_name}/traces/vehicle_response.jsonl" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash scripts/supervise_policy_preserving_adapter_eval_dl2.sh
}

score() {
  awk -F'\t' 'NR>1 {n++; if ($3=="PASS") p++; s+=$8; r+=$6} END {printf "%d %d %.6f %.6f\n",n+0,p+0,n?s/n:0,n?r/n:0}' "$1"
}

for seed in 0 1 2; do
  run_name=${FULL_PREFIX}_seed${seed}_20260821
  run_eval "${run_name}" "${seed}"
  read -r rows passes mean route < <(score "${DATA}/runs/${run_name}/summary.tsv")
  echo "full20 seed=${seed} rows=${rows} pass=${passes} composed=${mean} route=${route}"
  if (( rows != 20 || passes < 14 )); then exit 21; fi
done

echo "vehicle-response candidate reached 14/20 on seeds 0, 1, and 2"
