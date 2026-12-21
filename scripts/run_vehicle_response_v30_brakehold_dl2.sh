#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
DATA=${DATA:-${T2D}/data}
CARLA_ROOT=${CARLA_ROOT:-${ROOT}/carla/carla_0.9.15}
RUN_NAME=${RUN_NAME:-vehicle_response_calibration_v30_brakehold_20260820}
RUN_ROOT=${DATA}/runs/${RUN_NAME}
PORT=${PORT:-2080}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-0}
EVAL_IMAGE=${EVAL_IMAGE:-teach2drive-eval-py310:dl2}

mkdir -p "${RUN_ROOT}"
SERVER_PID=""
stop_carla() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill -TERM -- -"${SERVER_PID}" 2>/dev/null || true
    sleep 3
    kill -KILL -- -"${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
  fi
}
start_carla() {
  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
    echo "Port ${PORT} occupied" >&2
    exit 2
  fi
  (cd "${CARLA_ROOT}" && exec setsid env DISPLAY= ./CarlaUE4.sh -RenderOffScreen -nosound \
    -quality-level=Low -carla-rpc-port="${PORT}" -graphicsadapter="${CARLA_GRAPHICS_ADAPTER}") \
    >> "${RUN_ROOT}/carla.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 75); do
    kill -0 "${SERVER_PID}" 2>/dev/null || exit 3
    if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then sleep 8; return; fi
    sleep 1
  done
  exit 3
}
trap stop_carla EXIT INT TERM

for hold in 20 100; do
  for vehicle in lincoln tesla; do
    [[ "${vehicle}" == lincoln ]] && blueprint=vehicle.lincoln.mkz_2020 || blueprint=vehicle.tesla.model3
    output="${RUN_ROOT}/${vehicle}_brakehold${hold}.json"
    [[ -s "${output}" ]] && continue
    start_carla
    docker run --rm --network host \
      -e PYTHONPATH=/opt/carla_py310:/data/users/byeongjae/code/teach2drive_adapter \
      -v "${T2D}/code:/data/users/byeongjae/code" \
      -v "${DATA}:/data/dataset/byeongjae" \
      -v "${DATA}/runtime/carla_py310:/opt/carla_py310:ro" \
      "${EVAL_IMAGE}" python /data/users/byeongjae/code/teach2drive_adapter/scripts/collect_carla_vehicle_response.py \
        --host 127.0.0.1 --port "${PORT}" --vehicle "${blueprint}" \
        --output "/data/dataset/byeongjae/runs/${RUN_NAME}/${vehicle}_brakehold${hold}.json" \
        --settle-ticks 0 --response-ticks 20 --speeds 0 --automatic-gearbox \
        --joint-launch --joint-only --joint-steers=0 --precondition-brake-ticks "${hold}" \
        --joint-longitudinal-actions=0.5,0.6,0.62,0.64,0.66,0.68,0.7,0.72,0.74,0.76,0.78,0.8,0.85,0.9,1 \
        >> "${RUN_ROOT}/collect.log" 2>&1
    stop_carla
  done
done
trap - EXIT INT TERM

echo "brake-hold response collection complete: ${RUN_ROOT}"
