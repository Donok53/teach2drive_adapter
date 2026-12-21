#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
TRAIN_SESSION=${TRAIN_SESSION:-paired_vehicle_dynamics_v3}
TRAIN_RUN=${TRAIN_RUN:-train_paired_vehicle_dynamics_v3_gpu1_20260819}
CHECKPOINT_HOST=${DATA}/runs/${TRAIN_RUN}/paired_dynamics.pt
CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_dynamics.pt
BASE_CHECKPOINT=/data/dataset/byeongjae/runs/train_stage1a_speed_runtime_v21_conservative_lead4_gpu0_20260819/train/epoch_checkpoints/epoch_006.pt
AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py

while tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; do sleep 20; done
test -s "${CHECKPOINT_HOST}"

run_eval() {
  local name=$1 blend=$2 total=$3 missions=$4
  local root=${DATA}/runs/${name}
  mkdir -p "${root}"
  env GPU=1 CARLA_GRAPHICS_ADAPTER=0 PORT=2080 TM_PORT=8080 SEED=0 \
    RUN_NAME="${name}" CHECKPOINT="${BASE_CHECKPOINT}" \
    AGENT_PATH="${AGENT}" EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${CHECKPOINT}" \
    TFPP_PAIRED_DYNAMICS_BLEND="${blend}" \
    TFPP_PAIRED_DYNAMICS_GRID_SIZE=25 TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.02 \
    TOTAL="${total}" MAX_ATTEMPTS=8 MISSION_INDICES="${missions}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
    >> "${root}/supervisor.log" 2>&1
}

run_eval eval_paired_vehicle_dynamics_v3_smoke_m3_b05_20260819 0.5 1 3
for spec in b025:0.25 b05:0.5 b1:1.0; do
  label=${spec%%:*}; blend=${spec#*:}
  run_eval "eval_paired_vehicle_dynamics_v3_${label}_pair6_20260819" "${blend}" 6 0,3,4,7,12,17
done
