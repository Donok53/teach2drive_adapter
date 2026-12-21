#!/usr/bin/env bash
set -euo pipefail

CONDITION=${CONDITION:?Set CONDITION to a_base, a_conditioned, b_base, or b_conditioned}
GPU=${GPU:?Set physical GPU index}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:?Set CARLA Vulkan adapter index}
PORT=${PORT:?Set CARLA RPC port}
TM_PORT=${TM_PORT:?Set traffic-manager port}
RUN_NAME=${RUN_NAME:-tfpp_calib20_${CONDITION}}

HOST_WORK_ROOT=/media/aimlab/HDD00/users/byeongjae/workspace
HOST_T2D_ROOT=${HOST_WORK_ROOT}/teach2drive
HOST_ADAPTER_ROOT=${HOST_T2D_ROOT}/code/teach2drive_adapter
HOST_DATA_ROOT=${HOST_T2D_ROOT}/data
HOST_CARLA_ROOT=${HOST_WORK_ROOT}/carla/carla_0.9.15
HOST_RUN_ROOT=${HOST_DATA_ROOT}/runs/${RUN_NAME}
HOST_CHECKPOINT=${HOST_DATA_ROOT}/runs/se3_lincoln_camera_v1_20260823/train_lincoln_paired240_smoke_v2/best_model.pt

CONTAINER_ADAPTER_ROOT=/data/users/byeongjae/code/teach2drive_adapter
CONTAINER_GARAGE_ROOT=/data/users/byeongjae/code/carla_garage
CONTAINER_DATA_ROOT=/data/dataset/byeongjae
CONTAINER_CARLA_ROOT=/carla
CONTAINER_RUN_DIR=${CONTAINER_DATA_ROOT}/runs/${RUN_NAME}
CONTAINER_CHECKPOINT=${CONTAINER_DATA_ROOT}/runs/se3_lincoln_camera_v1_20260823/train_lincoln_paired240_smoke_v2/best_model.pt
CONTAINER_MISSION_DIR=${CONTAINER_ADAPTER_ROOT}/runs/leaderboard_tfpp_missions/routes_validation_01
CONTAINER_MISSION_LIST=${CONTAINER_RUN_DIR}/mission_routes_container.txt
TEAM_CONFIG=${CONTAINER_DATA_ROOT}/checkpoints/transfuserpp/pretrained_models/all_towns
IMAGE=teach2drive-eval-py310:dl2
MODEL_ORDER=model_0030_0.pth,model_0030_1.pth,model_0030_2.pth
MISSION_TIMEOUT_SEC=${MISSION_TIMEOUT_SEC:-500}
INVALID_RETRY_LIMIT=${INVALID_RETRY_LIMIT:-3}
MAX_SERVER_RESTARTS=${MAX_SERVER_RESTARTS:-30}

case "${CONDITION}" in
  a_base)
    AGENT_PATH=${CONTAINER_ADAPTER_ROOT}/scripts/tfpp_sensor_rig_agent.py
    SENSOR_RIG=tfpp_ego
    SENSOR_RIG_JSON=
    CALIBRATION_CHECKPOINT=
    CALIBRATION_POSE=-1.5,0,2.0,0,0,0
    ;;
  a_conditioned)
    AGENT_PATH=${CONTAINER_ADAPTER_ROOT}/scripts/tfpp_calibration_conditioned_sensor_rig_agent.py
    SENSOR_RIG=tfpp_ego
    SENSOR_RIG_JSON=
    CALIBRATION_CHECKPOINT=${CONTAINER_CHECKPOINT}
    CALIBRATION_POSE=-1.5,0,2.0,0,0,0
    ;;
  b_base)
    AGENT_PATH=${CONTAINER_ADAPTER_ROOT}/scripts/tfpp_sensor_rig_agent.py
    SENSOR_RIG=
    SENSOR_RIG_JSON=${CONTAINER_ADAPTER_ROOT}/configs/sensor_rigs/front_camera_shifted_canonical_lidar.json
    CALIBRATION_CHECKPOINT=
    CALIBRATION_POSE=1.25,0,1.95,0,0,0
    ;;
  b_conditioned)
    AGENT_PATH=${CONTAINER_ADAPTER_ROOT}/scripts/tfpp_calibration_conditioned_sensor_rig_agent.py
    SENSOR_RIG=
    SENSOR_RIG_JSON=${CONTAINER_ADAPTER_ROOT}/configs/sensor_rigs/front_camera_shifted_canonical_lidar.json
    CALIBRATION_CHECKPOINT=${CONTAINER_CHECKPOINT}
    CALIBRATION_POSE=1.25,0,1.95,0,0,0
    ;;
  *)
    echo "unknown CONDITION=${CONDITION}" >&2
    exit 2
    ;;
esac

if [[ -n "${CALIBRATION_CHECKPOINT}" && ! -f "${HOST_CHECKPOINT}" ]]; then
  echo "missing calibration checkpoint: ${HOST_CHECKPOINT}" >&2
  exit 2
fi
mkdir -p "${HOST_RUN_ROOT}/carla_logs"

if [[ ! -f "${HOST_RUN_ROOT}/mission_routes_container.txt" ]]; then
  for route in "${HOST_ADAPTER_ROOT}"/runs/leaderboard_tfpp_missions/routes_validation_01/mission_*.xml; do
    printf '%s/%s\n' "${CONTAINER_MISSION_DIR}" "$(basename "${route}")"
  done > "${HOST_RUN_ROOT}/mission_routes_container.txt"
fi
MISSION_COUNT=$(awk 'NF {count += 1} END {print count + 0}' "${HOST_RUN_ROOT}/mission_routes_container.txt")
if [[ "${MISSION_COUNT}" -ne 20 ]]; then
  echo "expected 20 missions, found ${MISSION_COUNT}" >&2
  exit 2
fi

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'condition=%s\n' "${CONDITION}"
  printf 'gpu=%s\ncarla_graphics_adapter=%s\nport=%s\ntm_port=%s\n' \
    "${GPU}" "${CARLA_GRAPHICS_ADAPTER}" "${PORT}" "${TM_PORT}"
  printf 'ego_vehicle=vehicle.lincoln.mkz_2020\n'
  printf 'sensor_rig=%s\nsensor_rig_json=%s\nagent_path=%s\n' \
    "${SENSOR_RIG}" "${SENSOR_RIG_JSON}" "${AGENT_PATH}"
  printf 'calibration_checkpoint=%s\ncalibration_pose=%s\ncalibration_fov=110\n' \
    "${CALIBRATION_CHECKPOINT}" "${CALIBRATION_POSE}"
  printf 'model_order=%s\nmission_count=%s\nmission_timeout_sec=%s\ninvalid_retry_limit=%s\n' \
    "${MODEL_ORDER}" "${MISSION_COUNT}" "${MISSION_TIMEOUT_SEC}" "${INVALID_RETRY_LIMIT}"
  printf 'checkpoint_sha256=%s\n' "$(sha256sum "${HOST_CHECKPOINT}" 2>/dev/null | awk '{print $1}')"
  printf 'docker_image=%s\n' "$(docker image inspect "${IMAGE}" --format '{{.Id}}' 2>/dev/null || true)"
} > "${HOST_RUN_ROOT}/run_manifest.txt"

next_index() {
  python3 - "${HOST_RUN_ROOT}/summary.tsv" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    print(0)
else:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8"), delimiter="\t"))
    indices = [int(row["index"]) for row in rows if row.get("index", "").isdigit()]
    print(max(indices) + 1 if indices else 0)
PY
}

SERVER_PID=
stop_carla() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill -TERM -- -"${SERVER_PID}" 2>/dev/null || kill -TERM "${SERVER_PID}" 2>/dev/null || true
    sleep 3
    kill -KILL -- -"${SERVER_PID}" 2>/dev/null || kill -KILL "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  SERVER_PID=
}
trap stop_carla EXIT INT TERM

start_carla() {
  local restart_id=$1
  local log=${HOST_RUN_ROOT}/carla_logs/carla_restart_${restart_id}_$(date +%Y%m%d_%H%M%S).log
  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
    echo "port ${PORT} is already occupied; refusing to touch an unrelated process" >&2
    return 1
  fi
  (
    cd "${HOST_CARLA_ROOT}"
    exec setsid env DISPLAY= ./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low \
      -carla-rpc-port="${PORT}" -graphicsadapter="${CARLA_GRAPHICS_ADAPTER}"
  ) > "${log}" 2>&1 &
  SERVER_PID=$!
  local ready=0
  for _ in $(seq 1 90); do
    kill -0 "${SERVER_PID}" 2>/dev/null || break
    if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
      ready=1
      sleep 10
      break
    fi
    sleep 1
  done
  if [[ "${ready}" != 1 ]]; then
    echo "CARLA failed to start; log=${log}" >&2
    stop_carla
    return 1
  fi
}

run_batch() {
  local start=$1
  local remaining=$((20 - start))
  docker run --rm --network host --gpus "device=${GPU}" --shm-size=16g \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e ADAPTER_ROOT="${CONTAINER_ADAPTER_ROOT}" \
    -e CARLA_ROOT="${CONTAINER_CARLA_ROOT}" \
    -e GARAGE_ROOT="${CONTAINER_GARAGE_ROOT}" \
    -e TEAM_CONFIG="${TEAM_CONFIG}" \
    -e MISSION_DIR="${CONTAINER_MISSION_DIR}" \
    -e MISSION_LIST="${CONTAINER_MISSION_LIST}" \
    -e RUN_DIR="${CONTAINER_RUN_DIR}" \
    -e START_INDEX="${start}" -e LIMIT="${remaining}" \
    -e PORT="${PORT}" -e TM_PORT="${TM_PORT}" -e SEED=2026 \
    -e DEBUG=0 -e MISSION_TIMEOUT_SEC="${MISSION_TIMEOUT_SEC}" \
    -e STOP_ON_TIMEOUT=0 -e STOP_ON_INVALID=1 \
    -e INVALID_RETRY_LIMIT="${INVALID_RETRY_LIMIT}" \
    -e CARLA_WATCHDOG=1 -e CARLA_WATCHDOG_INTERVAL=5 -e CARLA_WATCHDOG_MISSES=6 \
    -e MISSION_HEARTBEAT_SEC=60 -e CLEANUP_AFTER_MISSION=1 \
    -e RECORD_VIDEO=0 -e TFPP_AGENT_RECORD_VIDEO=0 \
    -e EGO_VEHICLE_MODEL=vehicle.lincoln.mkz_2020 \
    -e AGENT_PATH="${AGENT_PATH}" \
    -e TFPP_SENSOR_RIG="${SENSOR_RIG}" \
    -e TFPP_SENSOR_RIG_JSON="${SENSOR_RIG_JSON}" \
    -e TFPP_SENSOR_CAMERA=front -e TFPP_SENSOR_LIDAR=top \
    -e TFPP_MODEL_ORDER="${MODEL_ORDER}" \
    -e TFPP_CALIBRATION_CONDITIONER_CHECKPOINT="${CALIBRATION_CHECKPOINT}" \
    -e TFPP_CAMERA_CALIBRATION_POSE="${CALIBRATION_POSE}" \
    -e TFPP_CAMERA_CALIBRATION_FOV=110 \
    -e TFPP_CALIBRATION_DEBUG_EVERY=0 \
    -e PYTHONPATH="/opt/carla_py310:${CONTAINER_ADAPTER_ROOT}:${CONTAINER_GARAGE_ROOT}/team_code" \
    -v "${HOST_T2D_ROOT}/code:/data/users/byeongjae/code" \
    -v "${HOST_DATA_ROOT}:${CONTAINER_DATA_ROOT}" \
    -v "${HOST_CARLA_ROOT}:${CONTAINER_CARLA_ROOT}:ro" \
    -v "${HOST_DATA_ROOT}/runtime/carla_py310:/opt/carla_py310:ro" \
    "${IMAGE}" bash "${CONTAINER_ADAPTER_ROOT}/scripts/run_tfpp_mission_batch.sh"
}

restart=0
while true; do
  current=$(next_index)
  if (( current >= 20 )); then
    break
  fi
  if (( restart >= MAX_SERVER_RESTARTS )); then
    echo "exceeded MAX_SERVER_RESTARTS=${MAX_SERVER_RESTARTS} at mission ${current}" >&2
    exit 3
  fi
  restart=$((restart + 1))
  echo "[$(date --iso-8601=seconds)] condition=${CONDITION} start=${current} server_attempt=${restart}"
  start_carla "${restart}" || continue
  set +e
  run_batch "${current}"
  batch_status=$?
  set -e
  stop_carla
  after=$(next_index)
  echo "[$(date --iso-8601=seconds)] condition=${CONDITION} batch_status=${batch_status} next=${after}"
  if (( after <= current )); then
    sleep 5
  fi
done

touch "${HOST_RUN_ROOT}/CONDITION_COMPLETE"
echo "[$(date --iso-8601=seconds)] condition=${CONDITION} complete"
