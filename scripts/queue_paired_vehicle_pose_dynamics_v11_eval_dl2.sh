#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
TRAIN_RUN=${TRAIN_RUN:-train_paired_vehicle_pose_dynamics_v11_longhold_gpu1_20260820}
HOST_CHECKPOINT=${DATA}/runs/${TRAIN_RUN}/paired_pose_dynamics_longhold_multi_h4_8_12.pt
CONTAINER_CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_pose_dynamics_longhold_multi_h4_8_12.pt
GPU=${GPU:-1}
PORT=${PORT:-2080}
TM_PORT=${TM_PORT:-8080}

until [[ -s "${HOST_CHECKPOINT}" ]]; do
  if ! tmux has-session -t paired_vehicle_pose_v11_longhold 2>/dev/null; then
    echo "Training session ended without checkpoint: ${HOST_CHECKPOINT}" >&2
    exit 2
  fi
  sleep 20
done

run_eval() {
  local run_name=$1
  local total=$2
  local indices=$3
  env \
    GPU="${GPU}" CARLA_GRAPHICS_ADAPTER=0 PORT="${PORT}" TM_PORT="${TM_PORT}" SEED=0 \
    RUN_NAME="${run_name}" CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${CONTAINER_CHECKPOINT}" \
    TFPP_PAIRED_DYNAMICS_BLEND=1.0 TFPP_PAIRED_DYNAMICS_GRID_SIZE=25 \
    TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.01 \
    TFPP_VEHICLE_RESPONSE_ADAPTER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v2_20260819/adapter_class_preserving.json \
    TFPP_PAIRED_DYNAMICS_STATIC_LONGITUDINAL_PRIOR=0 \
    TOTAL="${total}" MAX_ATTEMPTS=8 MISSION_INDICES="${indices}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh"
}

smoke=eval_paired_vehicle_pose_v11_longhold_hybrid_smoke_m3_20260820
run_eval "${smoke}" 1 3
smoke_summary=${DATA}/runs/${smoke}/summary.tsv
if [[ $(awk -F '\t' 'NR==2 {print $3}' "${smoke_summary}") != PASS ]]; then
  echo "v11 rejected: mission 3 did not pass" >&2
  exit 3
fi

critical=eval_paired_vehicle_pose_v11_longhold_hybrid_critical3_20260820
run_eval "${critical}" 3 0,12,17
critical_summary=${DATA}/runs/${critical}/summary.tsv
critical_passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "${critical_summary}")
if (( critical_passes < 2 )); then
  echo "v11 rejected: critical panel passes=${critical_passes}/3" >&2
  exit 4
fi

panel=eval_paired_vehicle_pose_v11_longhold_hybrid_pair6_20260820
run_eval "${panel}" 6 0,3,4,7,12,17
panel_summary=${DATA}/runs/${panel}/summary.tsv
panel_passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "${panel_summary}")
if (( panel_passes < 4 )); then
  echo "v11 rejected: paired panel passes=${panel_passes}/6" >&2
  exit 5
fi

full=eval_paired_vehicle_pose_v11_longhold_hybrid_full20_s0_20260820
run_eval "${full}" 20 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19

