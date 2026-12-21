#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
TRAIN_SESSION=${TRAIN_SESSION:-paired_vehicle_pose_dynamics_v9_train}
TRAIN_RUN=${TRAIN_RUN:-train_paired_vehicle_pose_dynamics_v9_onestep_gpu0_20260820}
AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py
CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_pose_dynamics_onpolicy_h1.pt
STATIC_STEER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v2_20260819/adapter_class_preserving.json
GPU=${GPU:-0}
PORT=${PORT:-2090}
TM_PORT=${TM_PORT:-8090}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-1}
while tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; do sleep 20; done
test -s "${DATA}/runs/${TRAIN_RUN}/paired_pose_dynamics_onpolicy_h1.pt"
rows_in() { [[ -s "$1" ]] && awk 'NR>1 {n++} END {print n+0}' "$1" || printf '0\n'; }
run_eval() {
  local name=$1 total=$2 missions=$3 static_steer=${4:-} root=${DATA}/runs/$1
  if (( $(rows_in "${root}/summary.tsv") >= total )); then return; fi
  mkdir -p "${root}"
  env GPU="${GPU}" CARLA_GRAPHICS_ADAPTER="${CARLA_GRAPHICS_ADAPTER}" \
    PORT="${PORT}" TM_PORT="${TM_PORT}" SEED=0 RUN_NAME="${name}" \
    CHECKPOINT=/dev/null AGENT_PATH="${AGENT}" EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${CHECKPOINT}" TFPP_PAIRED_DYNAMICS_BLEND=1.0 \
    TFPP_PAIRED_DYNAMICS_GRID_SIZE=25 TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.01 \
    TFPP_PAIRED_DYNAMICS_ALLOW_BRAKE_INVERSE=1 TFPP_VEHICLE_RESPONSE_ADAPTER="${static_steer}" \
    TOTAL="${total}" MAX_ATTEMPTS=12 MISSION_INDICES="${missions}" RECORD_VIDEO=0 \
    VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" >> "${root}/supervisor.log" 2>&1
}
run_eval eval_paired_vehicle_pose_v9_h1_brake_free_smoke_m3_20260820 1 3 ""
run_eval eval_paired_vehicle_pose_v9_h1_brake_hybrid_smoke_m3_20260820 1 3 "${STATIC_STEER}"
best_mode=$(for mode in free hybrid; do summary=${DATA}/runs/eval_paired_vehicle_pose_v9_h1_brake_${mode}_smoke_m3_20260820/summary.tsv; awk -F '\t' -v mode="${mode}" 'NR==2 {print ($3=="PASS"?1:0),$8+0,mode}' "${summary}"; done | sort -k1,1nr -k2,2nr | head -1 | awk '{print $3}')
echo "selected_mode=${best_mode}" | tee "${DATA}/runs/${TRAIN_RUN}/selection.log"
static_steer=""; [[ "${best_mode}" == hybrid ]] && static_steer=${STATIC_STEER}
run_eval "eval_paired_vehicle_pose_v9_h1_brake_${best_mode}_pair6_20260820" 6 0,3,4,7,12,17 "${static_steer}"
