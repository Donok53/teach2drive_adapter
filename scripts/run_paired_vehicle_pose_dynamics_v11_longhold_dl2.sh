#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
CARLA_ROOT=${CARLA_ROOT:-${ROOT}/carla/carla_0.9.15}
RUN_NAME=${RUN_NAME:-train_paired_vehicle_pose_dynamics_v11_longhold_gpu0_20260820}
RUN_ROOT=${DATA}/runs/${RUN_NAME}
PORT=${PORT:-2090}
GPU=${GPU:-0}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-1}
EVAL_IMAGE=${EVAL_IMAGE:-teach2drive-eval-py310:dl2}
TRAIN_IMAGE=${TRAIN_IMAGE:-teach2drive-adapter:dl2}
EPISODES=${EPISODES:-1536}
EPISODE_TICKS=${EPISODE_TICKS:-48}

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
    echo "Port ${PORT} occupied; refusing to kill an unrelated process" >&2
    exit 2
  fi
  (
    cd "${CARLA_ROOT}"
    exec setsid env DISPLAY= ./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low \
      -carla-rpc-port="${PORT}" -graphicsadapter="${CARLA_GRAPHICS_ADAPTER}"
  ) >> "${RUN_ROOT}/carla.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 75); do
    kill -0 "${SERVER_PID}" 2>/dev/null || { echo "CARLA startup failed" >&2; exit 3; }
    if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then sleep 8; return; fi
    sleep 1
  done
  echo "CARLA did not open port ${PORT}" >&2
  exit 3
}
trap stop_carla EXIT INT TERM

# The online inverse queries both dynamics models with one candidate action
# repeated for the 12-tick prediction horizon.  Collect exactly that regime so
# inference is no longer an out-of-distribution constant-action extrapolation.
for vehicle in lincoln tesla; do
  if [[ "${vehicle}" == lincoln ]]; then
    blueprint=vehicle.lincoln.mkz_2020
  else
    blueprint=vehicle.tesla.model3
  fi
  output="${RUN_ROOT}/${vehicle}_pose_longhold_autogear.npz"
  if [[ -s "${output}" ]]; then
    echo "Reusing completed ${vehicle} collection: ${output}" >> "${RUN_ROOT}/collect.log"
    continue
  fi
  start_carla
  docker run --rm --network host \
    -e PYTHONPATH=/opt/carla_py310:/data/users/byeongjae/code/teach2drive_adapter \
    -v "${T2D}/code:/data/users/byeongjae/code" \
    -v "${DATA}:/data/dataset/byeongjae" \
    -v "${DATA}/runtime/carla_py310:/opt/carla_py310:ro" \
    "${EVAL_IMAGE}" bash -lc \
    "python /data/users/byeongjae/code/teach2drive_adapter/scripts/collect_carla_prbs_vehicle_dynamics.py \
       --host 127.0.0.1 --port ${PORT} --vehicle ${blueprint} \
       --output /data/dataset/byeongjae/runs/${RUN_NAME}/${vehicle}_pose_longhold_autogear.npz \
       --episodes ${EPISODES} --episode-ticks ${EPISODE_TICKS} --settle-ticks 12 \
       --hold-ticks 12,18,24,36,48 --automatic-gearbox --seed 20260822" \
    >> "${RUN_ROOT}/collect.log" 2>&1
  stop_carla
done
trap - EXIT INT TERM

docker run --rm --gpus "device=${GPU}" \
  -e CUDA_VISIBLE_DEVICES=0 -e PYTHONPATH=/workspace/teach2drive_adapter \
  -v "${REPO}:/workspace/teach2drive_adapter" -v "${DATA}:/data/dataset/byeongjae" \
  "${TRAIN_IMAGE}" bash -lc \
  "cd /workspace/teach2drive_adapter && python -m teach2drive_adapter.train_paired_vehicle_dynamics \
     --source /data/dataset/byeongjae/runs/${RUN_NAME}/lincoln_pose_longhold_autogear.npz \
     --target /data/dataset/byeongjae/runs/${RUN_NAME}/tesla_pose_longhold_autogear.npz \
     --output /data/dataset/byeongjae/runs/${RUN_NAME}/paired_pose_dynamics_longhold_multi_h4_8_12.pt \
     --history 12 --horizon 12 --horizons 4,8,12 --hidden-dim 384 \
     --epochs 140 --patience 14 --batch-size 1024 --device cuda" \
  > "${RUN_ROOT}/train.log" 2>&1
