#!/usr/bin/env bash
set -euo pipefail

HOST_DATA_ROOT=${HOST_DATA_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/data}
ADAPTER_ROOT=${ADAPTER_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/code/teach2drive_adapter}
TRAIN_SESSION=${TRAIN_SESSION:-se3_lincoln_target_pair_full_v1}
TRAIN_RUN=${TRAIN_RUN:-se3_lincoln_target_pair_full_v1_20260824}
EVAL_RUN=${EVAL_RUN:-eval_se3_lincoln_target_pair_conditioner_v1_20m_20260824}
QUEUE_ROOT=${HOST_DATA_ROOT}/runs/${TRAIN_RUN}
TRAIN_ROOT=${QUEUE_ROOT}/train
EVAL_ROOT=${HOST_DATA_ROOT}/runs/${EVAL_RUN}
CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/train/best_model.pt
RIG_JSON=/data/users/byeongjae/code/teach2drive_adapter/configs/lincoln_shifted_camera_canonical_lidar.json

mkdir -p "${EVAL_ROOT}"
printf '[%s] waiting for training session=%s\n' "$(date --iso-8601=seconds)" "${TRAIN_SESSION}"
while tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; do
  sleep 30
done

if ! grep -q '^COMPLETE ' "${QUEUE_ROOT}/supervisor.log" 2>/dev/null; then
  printf '[%s] training chain did not complete successfully\n' "$(date --iso-8601=seconds)" >&2
  exit 3
fi
if [[ ! -s "${TRAIN_ROOT}/best_model.pt" || ! -s "${TRAIN_ROOT}/history.json" ]]; then
  printf '[%s] missing best_model.pt or history.json\n' "$(date --iso-8601=seconds)" >&2
  exit 4
fi

printf '[%s] training complete; starting shifted-camera SE(3) evaluation\n' "$(date --iso-8601=seconds)"
exec env \
  GPU=1 CARLA_GRAPHICS_ADAPTER=0 PORT=2076 TM_PORT=8076 SEED=0 \
  RUN_NAME="${EVAL_RUN}" CHECKPOINT=/dev/null \
  AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_calibration_conditioned_sensor_rig_agent.py \
  EGO_VEHICLE_MODEL=vehicle.lincoln.mkz_2020 \
  TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
  TFPP_SENSOR_RIG_JSON="${RIG_JSON}" TFPP_SENSOR_CAMERA=front TFPP_SENSOR_LIDAR=top \
  TFPP_CALIBRATION_CONDITIONER_CHECKPOINT="${CHECKPOINT}" \
  TFPP_CAMERA_CALIBRATION_POSE=1.25,0,1.95,0,0,0 TFPP_CAMERA_CALIBRATION_FOV=110 \
  TFPP_CALIBRATION_DEBUG_EVERY=200 \
  TOTAL=20 MAX_ATTEMPTS=30 MISSION_INDICES= \
  RECORD_VIDEO=1 VIDEO_RECORD_INDICES=0,1,2,3,4 \
  DEBUG=0 MISSION_TIMEOUT_SEC=900 \
  bash "${ADAPTER_ROOT}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh"
