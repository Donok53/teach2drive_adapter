#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
GPU=${GPU:-0}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-1}
PORT=${PORT:-2090}
TM_PORT=${TM_PORT:-8090}
RUN_NAME=${RUN_NAME:?Set RUN_NAME}
TRAIN_RUN=${TRAIN_RUN:?Set TRAIN_RUN}
THROTTLE_TRAIN_RUN=${THROTTLE_TRAIN_RUN:-}
# Keep an explicitly empty PANEL empty so MISSION_INDICES="" selects all
# missions.  Only an unset PANEL receives the quick-screen default.
PANEL=${PANEL-0,3,4,13,14,16,17,18}
BLEND=${BLEND:-1.0}
RUN_ROOT=${DATA}/runs/${RUN_NAME}
THROTTLE_ADAPTER=
if [[ -n "${THROTTLE_TRAIN_RUN}" ]]; then
  THROTTLE_ADAPTER="/data/dataset/byeongjae/runs/${THROTTLE_TRAIN_RUN}/expert_causal_vehicle_adapter.pt"
fi

mkdir -p "${RUN_ROOT}"
env GPU="${GPU}" CARLA_GRAPHICS_ADAPTER="${CARLA_GRAPHICS_ADAPTER}" \
  PORT="${PORT}" TM_PORT="${TM_PORT}" SEED="${SEED:-0}" RUN_NAME="${RUN_NAME}" \
  CHECKPOINT=/dev/null \
  AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_expert_causal_vehicle_adapter_sensor_rig_agent.py \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
  TFPP_VEHICLE_RESPONSE_ADAPTER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json \
  TFPP_EXPERT_CAUSAL_ADAPTER="/data/dataset/byeongjae/runs/${TRAIN_RUN}/expert_causal_vehicle_adapter.pt" \
  TFPP_EXPERT_CAUSAL_BLEND="${BLEND}" \
  TFPP_EXPERT_CAUSAL_THROTTLE_ADAPTER="${THROTTLE_ADAPTER}" \
  TFPP_EXPERT_CAUSAL_THROTTLE_BLEND="${THROTTLE_BLEND:-1.0}" \
  TFPP_EXPERT_CAUSAL_TRACE="/data/dataset/byeongjae/runs/${RUN_NAME}/traces/expert_causal_vehicle.jsonl" \
  TFPP_PAIRED_DYNAMICS_CHECKPOINT="/data/dataset/byeongjae/runs/${TRAIN_RUN}/expert_causal_vehicle_adapter.pt" \
  TFPP_PAIRED_DYNAMICS_BLEND="${BLEND}" \
  TFPP_PAIRED_DYNAMICS_TRACE="/data/dataset/byeongjae/runs/${RUN_NAME}/traces/expert_causal_vehicle.jsonl" \
  TOTAL="${TOTAL:-8}" MAX_ATTEMPTS="${MAX_ATTEMPTS:-12}" MISSION_INDICES="${PANEL}" \
  RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 \
  MISSION_TIMEOUT_SEC="${MISSION_TIMEOUT_SEC:-1200}" \
  bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
  >> "${RUN_ROOT}/supervisor.log" 2>&1
