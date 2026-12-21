#!/usr/bin/env bash
set -euo pipefail

# Exact Lincoln reference for the same agent, model order, seed, and mission
# panel used by vehicle-response A/B runs.  Optionally waits for and then stops
# the dedicated system-identification CARLA instance on this port.
ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
WAIT_SESSION=${WAIT_SESSION:-response_v2_collect}
CARLA_SESSION=${CARLA_SESSION:-response_v2_carla}
RUN_NAME=${RUN_NAME:-eval_vehicle_response_v1_native_pair6_20260819}
PANEL=${PANEL:-0,3,4,7,12,17}
TOTAL=${TOTAL:-6}

if [[ -n "${WAIT_SESSION}" ]]; then
  while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do
    sleep 20
  done
fi
if [[ -n "${CARLA_SESSION}" ]] && tmux has-session -t "${CARLA_SESSION}" 2>/dev/null; then
  tmux kill-session -t "${CARLA_SESSION}"
fi
for _ in $(seq 1 30); do
  timeout 1 bash -c '</dev/tcp/127.0.0.1/2090' 2>/dev/null || break
  sleep 1
done

mkdir -p "${DATA}/runs/${RUN_NAME}"
env GPU=0 CARLA_GRAPHICS_ADAPTER=1 PORT=2090 TM_PORT=8090 SEED=0 \
  RUN_NAME="${RUN_NAME}" \
  CHECKPOINT=/data/dataset/byeongjae/runs/train_stage1a_speed_runtime_v21_conservative_lead4_gpu0_20260819/train/epoch_checkpoints/epoch_006.pt \
  AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_vehicle_response_adapter_sensor_rig_agent.py \
  EGO_VEHICLE_MODEL=vehicle.lincoln.mkz_2020 \
  TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
  TFPP_VEHICLE_RESPONSE_ADAPTER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v1_20260819/adapter_mean_yaw_rate_monotonic.json \
  TFPP_VEHICLE_RESPONSE_BLEND=0.0 TFPP_VEHICLE_RESPONSE_LONGITUDINAL=0 \
  TOTAL="${TOTAL}" MAX_ATTEMPTS=8 MISSION_INDICES="${PANEL}" \
  RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
  bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
  >> "${DATA}/runs/${RUN_NAME}/supervisor.log" 2>&1

