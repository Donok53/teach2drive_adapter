#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
CARLA_ROOT=${CARLA_ROOT:-${ROOT}/carla/carla_0.9.15}
RUN_NAME=${RUN_NAME:-vehicle_response_calibration_v16_autogear_dense_20260820}
RUN_ROOT=${DATA}/runs/${RUN_NAME}
PORT=${PORT:-2090}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-1}
RESPONSE_TICKS=${RESPONSE_TICKS:-12}
GEAR_MODE=${GEAR_MODE:-automatic}
EVAL_IMAGE=${EVAL_IMAGE:-teach2drive-eval-py310:dl2}
TRAIN_IMAGE=${TRAIN_IMAGE:-teach2drive-adapter:dl2}

mkdir -p "${RUN_ROOT}"
if [[ "${GEAR_MODE}" == warm ]]; then
  gear_args=(--warm-automatic-gears)
else
  gear_args=(--automatic-gearbox)
fi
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
    echo "Port ${PORT} occupied" >&2; exit 2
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

for vehicle in lincoln tesla; do
  [[ "${vehicle}" == lincoln ]] && blueprint=vehicle.lincoln.mkz_2020 || blueprint=vehicle.tesla.model3
  output="${RUN_ROOT}/${vehicle}_autogear_dense.json"
  [[ -s "${output}" ]] && continue
  start_carla
  docker run --rm --network host \
    -e PYTHONPATH=/opt/carla_py310:/data/users/byeongjae/code/teach2drive_adapter \
    -v "${T2D}/code:/data/users/byeongjae/code" -v "${DATA}:/data/dataset/byeongjae" \
    -v "${DATA}/runtime/carla_py310:/opt/carla_py310:ro" \
    "${EVAL_IMAGE}" python /data/users/byeongjae/code/teach2drive_adapter/scripts/collect_carla_vehicle_response.py \
      --host 127.0.0.1 --port "${PORT}" --vehicle "${blueprint}" \
      --output "/data/dataset/byeongjae/runs/${RUN_NAME}/${vehicle}_autogear_dense.json" \
      --settle-ticks 12 --response-ticks "${RESPONSE_TICKS}" "${gear_args[@]}" \
      --speeds 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
      --steers=-1,-0.8,-0.6,-0.4,-0.25,-0.1,0,0.1,0.25,0.4,0.6,0.8,1 \
      --longitudinal-actions=-1,-0.6,-0.3,0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1 \
      >> "${RUN_ROOT}/collect.log" 2>&1
  stop_carla
done
trap - EXIT INT TERM

docker run --rm -e PYTHONPATH=/workspace/teach2drive_adapter \
  -v "${REPO}:/workspace/teach2drive_adapter" -v "${DATA}:/data/dataset/byeongjae" \
  "${TRAIN_IMAGE}" python -m teach2drive_adapter.fit_vehicle_response_adapter \
    --source "/data/dataset/byeongjae/runs/${RUN_NAME}/lincoln_autogear_dense.json" \
    --target "/data/dataset/byeongjae/runs/${RUN_NAME}/tesla_autogear_dense.json" \
    --output "/data/dataset/byeongjae/runs/${RUN_NAME}/adapter_autogear_dense_h12.json" \
    --lateral-metric mean_yaw_rate --longitudinal-metric final_speed \
    > "${RUN_ROOT}/fit.log" 2>&1
