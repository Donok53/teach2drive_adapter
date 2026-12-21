#!/usr/bin/env bash
set -euo pipefail

GPU=${GPU:-0}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-1}
PORT=${PORT:-2160}
MAP=${MAP:-Town13}
EPISODES=${EPISODES:-1}
START_EPISODE_INDEX=${START_EPISODE_INDEX:-0}
EPISODE_SEC=${EPISODE_SEC:-60}
TRAFFIC_VEHICLES=${TRAFFIC_VEHICLES:-20}
TRAFFIC_MANAGER_PORT=${TRAFFIC_MANAGER_PORT:-8000}
TRAFFIC_SCHEDULE=${TRAFFIC_SCHEDULE:-fixed}
OUTPUT_NAME=${OUTPUT_NAME:-lincoln_camera_se3_paired_v1_smoke}
PROFILES=${PROFILES:-tfpp_ego,front_camera_shifted}
PRIMARY_PROFILE=${PRIMARY_PROFILE:-front_camera_shifted}

HOST_WORK_ROOT=${HOST_WORK_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
HOST_T2D_ROOT=${HOST_T2D_ROOT:-${HOST_WORK_ROOT}/teach2drive}
HOST_ADAPTER_ROOT=${HOST_T2D_ROOT}/code/teach2drive_adapter
HOST_DATA_ROOT=${HOST_T2D_ROOT}/data
HOST_CARLA_ROOT=${HOST_WORK_ROOT}/carla/carla_0.9.15
HOST_RUN_ROOT=${HOST_DATA_ROOT}/runs/se3_lincoln_camera_v1_20260823/collection_${PORT}
HOST_OUTPUT_ROOT=${HOST_DATA_ROOT}/datasets/${OUTPUT_NAME}
IMAGE=${IMAGE:-teach2drive-eval-py310:dl2}

mkdir -p "${HOST_RUN_ROOT}" "${HOST_OUTPUT_ROOT}"
if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
  echo "port ${PORT} is already occupied" >&2
  exit 2
fi

SERVER_PID=""
cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill -TERM -- -"${SERVER_PID}" 2>/dev/null || true
    sleep 3
    kill -KILL -- -"${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

(
  cd "${HOST_CARLA_ROOT}"
  exec setsid env DISPLAY= ./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Epic \
    -carla-rpc-port="${PORT}" -graphicsadapter="${CARLA_GRAPHICS_ADAPTER}"
) > "${HOST_RUN_ROOT}/carla.log" 2>&1 &
SERVER_PID=$!

ready=0
for _ in $(seq 1 90); do
  kill -0 "${SERVER_PID}" 2>/dev/null || { tail -100 "${HOST_RUN_ROOT}/carla.log"; exit 1; }
  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
    ready=1
    sleep 10
    break
  fi
  sleep 1
done
[[ "${ready}" == 1 ]] || { echo "CARLA did not become ready" >&2; exit 1; }

docker run --rm --network host --gpus "device=${GPU}" \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e PYTHONPATH=/opt/carla_py310:/data/users/byeongjae/code/teach2drive_adapter \
  -e HOST=127.0.0.1 -e PORT="${PORT}" -e MAP="${MAP}" \
  -e CARLA_ROOT=/carla -e OUTPUT_ROOT="/data/dataset/byeongjae/datasets/${OUTPUT_NAME}" \
  -e EPISODES="${EPISODES}" -e START_EPISODE_INDEX="${START_EPISODE_INDEX}" \
  -e EPISODE_SEC="${EPISODE_SEC}" -e TRAFFIC_VEHICLES="${TRAFFIC_VEHICLES}" \
  -e TRAFFIC_MANAGER_PORT="${TRAFFIC_MANAGER_PORT}" -e TRAFFIC_SCHEDULE="${TRAFFIC_SCHEDULE}" \
  -e PROFILES="${PROFILES}" -e PRIMARY_PROFILE="${PRIMARY_PROFILE}" \
  -e TRAFFIC_SCHEDULE_SEED="$((2026 + START_EPISODE_INDEX))" \
  -v "${HOST_T2D_ROOT}/code:/data/users/byeongjae/code" \
  -v "${HOST_DATA_ROOT}:/data/dataset/byeongjae" \
  -v "${HOST_CARLA_ROOT}:/carla:ro" \
  -v "${HOST_DATA_ROOT}/runtime/carla_py310:/opt/carla_py310:ro" \
  -w /data/users/byeongjae/code/teach2drive_adapter \
  "${IMAGE}" bash configs/collect_lincoln_camera_se3_paired_dl2.sh \
  2>&1 | tee "${HOST_RUN_ROOT}/collector.log"
