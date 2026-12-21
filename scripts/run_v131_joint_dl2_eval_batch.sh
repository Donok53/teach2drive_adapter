#!/usr/bin/env bash
set -euo pipefail

HOST_WORK_ROOT=${HOST_WORK_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
HOST_T2D_ROOT=${HOST_T2D_ROOT:-${HOST_WORK_ROOT}/teach2drive}
HOST_ADAPTER_ROOT=${HOST_ADAPTER_ROOT:-${HOST_T2D_ROOT}/code/teach2drive_adapter}
HOST_GARAGE_ROOT=${HOST_GARAGE_ROOT:-${HOST_T2D_ROOT}/code/carla_garage}
HOST_DATA_ROOT=${HOST_DATA_ROOT:-${HOST_T2D_ROOT}/data}
HOST_CARLA_ROOT=${HOST_CARLA_ROOT:-${HOST_WORK_ROOT}/carla/carla_0.9.15}
HOST_HF_CACHE=${HOST_HF_CACHE:-${HOST_DATA_ROOT}/runtime/huggingface}
IMAGE=${IMAGE:-teach2drive-eval-py310:dl2}

GPU=${GPU:?Set GPU}
PORT=${PORT:?Set PORT}
TM_PORT=${TM_PORT:?Set TM_PORT}
RUN_NAME=${RUN_NAME:?Set RUN_NAME}
MISSIONS=${MISSIONS:?Set MISSIONS}
SEED=${SEED:-0}

CONTAINER_ADAPTER_ROOT=/data/users/byeongjae/code/teach2drive_adapter
CONTAINER_GARAGE_ROOT=/data/users/byeongjae/code/carla_garage
CONTAINER_DATA_ROOT=/data/dataset/byeongjae
CONTAINER_CARLA_ROOT=/carla
TEAM_CONFIG=${CONTAINER_DATA_ROOT}/checkpoints/transfuserpp/pretrained_models/all_towns
MISSION_DIR=${CONTAINER_ADAPTER_ROOT}/runs/leaderboard_tfpp_missions/routes_validation_01
HOST_RUN_DIR=${HOST_DATA_ROOT}/runs/${RUN_NAME}
CONTAINER_RUN_DIR=${CONTAINER_DATA_ROOT}/runs/${RUN_NAME}
MISSION_LIST=${CONTAINER_RUN_DIR}/mission_routes.txt
SENSOR_ROOT=${CONTAINER_DATA_ROOT}/runs/ensemble_spatial_se3_policy_v2_20260825
VEHICLE_ROOT=${CONTAINER_DATA_ROOT}/runs/v131_tfpp3_joint_adapters_20260825/vehicle_members
SENSOR_MODELS=${SENSOR_ROOT}/train/model_0030_1/best_model.pt:${SENSOR_ROOT}/train/model_0030_0/best_model.pt:${SENSOR_ROOT}/train/model_0030_2/best_model.pt
VEHICLE_MODELS=${VEHICLE_ROOT}/model_0030_1_vehicle.pt:${VEHICLE_ROOT}/model_0030_0_vehicle.pt:${VEHICLE_ROOT}/model_0030_2_vehicle.pt
RIG_JSON=${CONTAINER_ADAPTER_ROOT}/configs/lincoln_shifted_camera_canonical_lidar.json

mkdir -p "${HOST_RUN_DIR}" "${HOST_HF_CACHE}"
: > "${HOST_RUN_DIR}/mission_routes.txt"
IFS=',' read -ra ids <<< "${MISSIONS}"
for id in "${ids[@]}"; do
  printf -v prefix 'mission_%03d_' "${id}"
  matches=("${HOST_ADAPTER_ROOT}"/runs/leaderboard_tfpp_missions/routes_validation_01/${prefix}*.xml)
  [[ -f "${matches[0]}" ]] || exit 2
  printf '%s/%s\n' "${MISSION_DIR}" "$(basename "${matches[0]}")" >> "${HOST_RUN_DIR}/mission_routes.txt"
done

server_pid=""
cleanup() {
  if [[ -n "${server_pid}" ]]; then
    kill -TERM -- -"${server_pid}" 2>/dev/null || true
    sleep 3
    kill -KILL -- -"${server_pid}" 2>/dev/null || true
    wait "${server_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
  echo "Port ${PORT} is occupied" >&2
  exit 3
fi
(
  cd "${HOST_CARLA_ROOT}"
  exec setsid env DISPLAY= ./CarlaUE4.sh -RenderOffScreen -nosound \
    -quality-level=Low -carla-rpc-port="${PORT}" -graphicsadapter="${GPU}"
) > "${HOST_RUN_DIR}/carla.log" 2>&1 & server_pid=$!
for _ in $(seq 1 120); do
  kill -0 "${server_pid}" 2>/dev/null || exit 4
  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then sleep 10; break; fi
  sleep 1
done

docker run --rm --network host --gpus "device=${GPU}" \
  -e CUDA_VISIBLE_DEVICES=0 -e ADAPTER_ROOT=${CONTAINER_ADAPTER_ROOT} \
  -e CARLA_ROOT=${CONTAINER_CARLA_ROOT} -e GARAGE_ROOT=${CONTAINER_GARAGE_ROOT} \
  -e TEAM_CONFIG=${TEAM_CONFIG} -e MISSION_DIR=${MISSION_DIR} -e MISSION_LIST=${MISSION_LIST} \
  -e RUN_DIR=${CONTAINER_RUN_DIR} -e SUMMARY_TSV=${CONTAINER_RUN_DIR}/summary.tsv \
  -e ATTEMPT_TSV=${CONTAINER_RUN_DIR}/summary_attempts.tsv -e START_INDEX=0 -e LIMIT=0 \
  -e PORT=${PORT} -e TM_PORT=${TM_PORT} -e SEED=${SEED} -e MISSION_TIMEOUT_SEC=900 \
  -e STOP_ON_TIMEOUT=0 -e STOP_ON_INVALID=0 -e INVALID_RETRY_LIMIT=2 \
  -e CLEANUP_AFTER_MISSION=1 -e CARLA_WATCHDOG=1 -e CARLA_WATCHDOG_INTERVAL=5 \
  -e CARLA_WATCHDOG_MISSES=12 -e RECORD_VIDEO=1 -e DEBUG=0 \
  -e EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  -e AGENT_PATH=${CONTAINER_ADAPTER_ROOT}/scripts/tfpp_v131_tfpp3_joint_sensor_vehicle_agent.py \
  -e TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
  -e TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS=${SENSOR_MODELS} \
  -e TFPP_TFPP3_VEHICLE_CHECKPOINTS=${VEHICLE_MODELS} \
  -e TFPP_DIRECT_VEHICLE_TRACE=${CONTAINER_RUN_DIR}/traces/v131.jsonl \
  -e TFPP_DIRECT_VEHICLE_BLEND=1.0 -e TFPP_DIRECT_VEHICLE_STEER_BLEND=0.10 \
  -e TFPP_DIRECT_VEHICLE_THROTTLE_BLEND=1.0 -e TFPP_DIRECT_VEHICLE_WARMUP=12 \
  -e TFPP_SENSOR_RIG_JSON=${RIG_JSON} -e TFPP_SENSOR_CAMERA=front -e TFPP_SENSOR_LIDAR=top \
  -e HF_HOME=/cache/huggingface \
  -e PYTHONPATH=/opt/carla_py310:${CONTAINER_ADAPTER_ROOT}:${CONTAINER_ADAPTER_ROOT}/scripts:${CONTAINER_GARAGE_ROOT}/team_code:${CONTAINER_GARAGE_ROOT}/scenario_runner:${CONTAINER_GARAGE_ROOT}/leaderboard \
  -v "${HOST_T2D_ROOT}/code:/data/users/byeongjae/code" \
  -v "${HOST_DATA_ROOT}:${CONTAINER_DATA_ROOT}" \
  -v "${HOST_CARLA_ROOT}:${CONTAINER_CARLA_ROOT}:ro" \
  -v "${HOST_DATA_ROOT}/runtime/carla_py310:/opt/carla_py310:ro" \
  -v "${HOST_HF_CACHE}:/cache/huggingface" \
  "${IMAGE}" bash ${CONTAINER_ADAPTER_ROOT}/scripts/run_tfpp_mission_batch.sh \
  > "${HOST_RUN_DIR}/supervisor.log" 2>&1
