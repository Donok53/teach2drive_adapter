#!/usr/bin/env bash
set -euo pipefail

HOST_ROOT=${HOST_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
ADAPTER_ROOT=${HOST_ROOT}/code/teach2drive_adapter
DATA_ROOT=${HOST_ROOT}/data
TRAIN_RUN=${TRAIN_RUN:-tesla_ensemble_spatial_se3_policy_v3_20260826}
EVAL_BASE=${EVAL_BASE:-eval_tesla_trained_ensemble_se3_on_tesla_20m_seed0_2gpu_v2_20260826}

TRAIN_ROOT=${DATA_ROOT}/runs/${TRAIN_RUN}/train
OUTPUT_ROOT=${DATA_ROOT}/runs/${EVAL_BASE}
SHARD0_RUN=${EVAL_BASE}_gpu1_m00_09
SHARD1_RUN=${EVAL_BASE}_gpu0_m10_19
SHARD0_ROOT=${DATA_ROOT}/runs/${SHARD0_RUN}
SHARD1_ROOT=${DATA_ROOT}/runs/${SHARD1_RUN}

CHECKPOINTS=/data/dataset/byeongjae/runs/${TRAIN_RUN}/train/model_0030_1/best_model.pt:/data/dataset/byeongjae/runs/${TRAIN_RUN}/train/model_0030_0/best_model.pt:/data/dataset/byeongjae/runs/${TRAIN_RUN}/train/model_0030_2/best_model.pt
AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_ensemble_spatial_calibration_sensor_rig_agent.py
RIG=/data/users/byeongjae/code/teach2drive_adapter/configs/tesla_shifted_camera_canonical_lidar.json

for model in model_0030_1 model_0030_0 model_0030_2; do
  [[ -s "${TRAIN_ROOT}/${model}/best_model.pt" ]]
done
[[ -s "${ADAPTER_ROOT}/configs/tesla_shifted_camera_canonical_lidar.json" ]]
mkdir -p "${OUTPUT_ROOT}" "${SHARD0_ROOT}" "${SHARD1_ROOT}"

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "${OUTPUT_ROOT}/supervisor.log"
}

run_shard() {
  local gpu=$1 graphics=$2 port=$3 tm_port=$4 run_name=$5 total=$6 floor=$7
  env \
    GPU="${gpu}" CARLA_GRAPHICS_ADAPTER="${graphics}" PORT="${port}" TM_PORT="${tm_port}" SEED=0 \
    RUN_NAME="${run_name}" CHECKPOINT=/dev/null \
    AGENT_PATH="${AGENT}" EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_SENSOR_RIG_JSON="${RIG}" TFPP_SENSOR_CAMERA=front TFPP_SENSOR_LIDAR=top \
    TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${CHECKPOINTS}" \
    TOTAL="${total}" START_INDEX_FLOOR="${floor}" MAX_ATTEMPTS=30 MISSION_INDICES= \
    RECORD_VIDEO=1 VIDEO_RECORD_INDICES=0,1,2,3,4 \
    DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${ADAPTER_ROOT}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh"
}

status "starting GPU1 missions 0-9 and GPU0 missions 10-19"
run_shard 1 0 2098 8098 "${SHARD0_RUN}" 10 0 \
  > "${SHARD0_ROOT}/evaluation_supervisor.log" 2>&1 &
pid0=$!
run_shard 0 1 2088 8088 "${SHARD1_RUN}" 20 10 \
  > "${SHARD1_ROOT}/evaluation_supervisor.log" 2>&1 &
pid1=$!
printf '%s\n' "${pid0}" > "${SHARD0_ROOT}/evaluation.pid"
printf '%s\n' "${pid1}" > "${SHARD1_ROOT}/evaluation.pid"

failed=0
wait "${pid0}" || failed=1
wait "${pid1}" || failed=1
if [[ "${failed}" != 0 ]]; then
  status "EVALUATION_FAILED"
  exit 2
fi

env SHARD0_ROOT="${SHARD0_ROOT}" SHARD1_ROOT="${SHARD1_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" PID0="${pid0}" PID1="${pid1}" \
  bash "${ADAPTER_ROOT}/scripts/merge_two_eval_shards_dl2.sh"
status "EVALUATION_COMPLETE merged_summary=${OUTPUT_ROOT}/summary.tsv"
