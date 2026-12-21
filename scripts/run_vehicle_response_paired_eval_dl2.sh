#!/usr/bin/env bash
set -euo pipefail

# Closed-loop A/B for a learned vehicle-response map.  All runs use the same
# TF++ agent path; blend=0 is therefore an exact execution-path control.
ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
DATE_TAG=${DATE_TAG:-20260819}
BASE_NAME=${BASE_NAME:-eval_vehicle_response_v1}
PANEL=${PANEL:-0,3,4,7,12,17}
TOTAL=${TOTAL:-6}
BLENDS=${BLENDS:-b0:0.0,b05:0.5,b1:1.0}
WAIT_SESSION=${WAIT_SESSION:-vehicle_response_pair_b0}
GPU=${GPU:-1}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-0}
PORT=${PORT:-2080}
TM_PORT=${TM_PORT:-8080}
SEED=${SEED:-0}
CHECKPOINT=${CHECKPOINT:-/data/dataset/byeongjae/runs/train_stage1a_speed_runtime_v21_conservative_lead4_gpu0_20260819/train/epoch_checkpoints/epoch_006.pt}
AGENT_PATH=${AGENT_PATH:-/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_vehicle_response_adapter_sensor_rig_agent.py}
RESPONSE_ADAPTER=${RESPONSE_ADAPTER:-/data/dataset/byeongjae/runs/vehicle_response_calibration_v1_20260819/adapter_mean_yaw_rate_monotonic.json}
RESPONSE_LONGITUDINAL=${RESPONSE_LONGITUDINAL:-0}
MODEL_ORDER=${MODEL_ORDER:-model_0030_1.pth,model_0030_0.pth,model_0030_2.pth}

rows_in() {
  local summary=$1
  [[ -s "${summary}" ]] || { printf '0\n'; return; }
  awk 'NR > 1 {n++} END {print n+0}' "${summary}"
}

IFS=',' read -ra blend_specs <<< "${BLENDS}"
for spec in "${blend_specs[@]}"; do
  label=${spec%%:*}
  blend=${spec#*:}
  run_name=${BASE_NAME}_${label}_pair${TOTAL}_${DATE_TAG}
  run_root=${DATA}/runs/${run_name}
  summary=${run_root}/summary.tsv

  if [[ "${label}" == b0 && -n "${WAIT_SESSION}" ]] && tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; then
    while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do
      sleep 20
    done
  fi
  if (( $(rows_in "${summary}") >= TOTAL )); then
    printf '[%s] skip complete %s\n' "$(date --iso-8601=seconds)" "${run_name}"
    continue
  fi

  mkdir -p "${run_root}"
  printf '[%s] start %s blend=%s\n' "$(date --iso-8601=seconds)" "${run_name}" "${blend}" | tee -a "${run_root}/sequence.log"
  env GPU="${GPU}" CARLA_GRAPHICS_ADAPTER="${CARLA_GRAPHICS_ADAPTER}" PORT="${PORT}" TM_PORT="${TM_PORT}" SEED="${SEED}" \
    RUN_NAME="${run_name}" CHECKPOINT="${CHECKPOINT}" \
    AGENT_PATH="${AGENT_PATH}" EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER="${MODEL_ORDER}" \
    TFPP_VEHICLE_RESPONSE_ADAPTER="${RESPONSE_ADAPTER}" \
    TFPP_VEHICLE_RESPONSE_BLEND="${blend}" \
    TFPP_VEHICLE_RESPONSE_LONGITUDINAL="${RESPONSE_LONGITUDINAL}" \
    TOTAL="${TOTAL}" MAX_ATTEMPTS=8 MISSION_INDICES="${PANEL}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
    >> "${run_root}/supervisor.log" 2>&1
  printf '[%s] complete %s rows=%s\n' \
    "$(date --iso-8601=seconds)" "${run_name}" "$(rows_in "${summary}")" | tee -a "${run_root}/sequence.log"
done
