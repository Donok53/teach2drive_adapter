#!/usr/bin/env bash
set -euo pipefail

# Collision-free paired system identification.  The two vehicles receive the
# same short excitation schedule from matched speed states; only their gearbox
# schedule differs.  No route/scenario labels are used.
ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
CARLA_ROOT=${CARLA_ROOT:-${ROOT}/carla/carla_0.9.15}
RUN_NAME=${RUN_NAME:-train_paired_vehicle_dynamics_v4_gpu1_20260820}
RUN_ROOT=${DATA}/runs/${RUN_NAME}
PORT=${PORT:-2080}
GPU=${GPU:-1}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-0}
EVAL_IMAGE=${EVAL_IMAGE:-teach2drive-eval-py310:dl2}
TRAIN_IMAGE=${TRAIN_IMAGE:-teach2drive-adapter:dl2}
EPISODES=${EPISODES:-1024}
EPISODE_TICKS=${EPISODE_TICKS:-36}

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
trap stop_carla EXIT INT TERM

if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
  echo "Port ${PORT} occupied; refusing to kill an unrelated process" >&2
  exit 2
fi
(
  cd "${CARLA_ROOT}"
  exec setsid env DISPLAY= ./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low \
    -carla-rpc-port="${PORT}" -graphicsadapter="${CARLA_GRAPHICS_ADAPTER}"
) > "${RUN_ROOT}/carla.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 75); do
  kill -0 "${SERVER_PID}" 2>/dev/null || { echo "CARLA startup failed" >&2; exit 3; }
  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then sleep 8; break; fi
  sleep 1
done

docker run --rm --network host --gpus "device=${GPU}" \
  -e PYTHONPATH=/opt/carla_py310:/data/users/byeongjae/code/teach2drive_adapter \
  -v "${T2D}/code:/data/users/byeongjae/code" \
  -v "${DATA}:/data/dataset/byeongjae" \
  -v "${DATA}/runtime/carla_py310:/opt/carla_py310:ro" \
  "${EVAL_IMAGE}" bash -lc \
  "python /data/users/byeongjae/code/teach2drive_adapter/scripts/collect_carla_prbs_vehicle_dynamics.py \
     --host 127.0.0.1 --port ${PORT} --vehicle vehicle.lincoln.mkz_2020 \
     --output /data/dataset/byeongjae/runs/${RUN_NAME}/lincoln_short_prbs.npz \
     --episodes ${EPISODES} --episode-ticks ${EPISODE_TICKS} --seed 20260820 \
     --gears 1,1,1,1,1,2,2,3,4 && \
   python /data/users/byeongjae/code/teach2drive_adapter/scripts/collect_carla_prbs_vehicle_dynamics.py \
     --host 127.0.0.1 --port ${PORT} --vehicle vehicle.tesla.model3 \
     --output /data/dataset/byeongjae/runs/${RUN_NAME}/tesla_short_prbs.npz \
     --episodes ${EPISODES} --episode-ticks ${EPISODE_TICKS} --seed 20260820 \
     --gears 1,1,1,1,1,1,1,1,1" \
  > "${RUN_ROOT}/collect.log" 2>&1

stop_carla
trap - EXIT INT TERM

for horizon in 4 8 12; do
  docker run --rm --gpus "device=${GPU}" \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e PYTHONPATH=/workspace/teach2drive_adapter \
    -v "${REPO}:/workspace/teach2drive_adapter" \
    -v "${DATA}:/data/dataset/byeongjae" \
    "${TRAIN_IMAGE}" bash -lc \
    "cd /workspace/teach2drive_adapter && python -m teach2drive_adapter.train_paired_vehicle_dynamics \
       --source /data/dataset/byeongjae/runs/${RUN_NAME}/lincoln_short_prbs.npz \
       --target /data/dataset/byeongjae/runs/${RUN_NAME}/tesla_short_prbs.npz \
       --output /data/dataset/byeongjae/runs/${RUN_NAME}/paired_dynamics_h${horizon}.pt \
       --history 12 --horizon ${horizon} --hidden-dim 256 \
       --epochs 100 --patience 10 --batch-size 1024 --device cuda" \
    > "${RUN_ROOT}/train_h${horizon}.log" 2>&1
done

