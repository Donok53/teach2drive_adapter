#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
CARLA_ROOT=${CARLA_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/carla/carla_0.9.15}
WAIT_SESSION=${WAIT_SESSION:-v47_speed_generic_scheduler}
RUN_NAME=${RUN_NAME:-validate_paired_dynamics_v58_h4_hold1_20260821}
RUN_ROOT=${DATA}/runs/${RUN_NAME}
PORT=${PORT:-2090}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-1}
IMAGE=${IMAGE:-teach2drive-eval-py310:dl2}

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do sleep 20; done
while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do sleep 5; done
mkdir -p "${RUN_ROOT}"

server_pid=""
stop_server() {
  if [[ -n "${server_pid}" ]]; then
    kill -TERM -- -"${server_pid}" 2>/dev/null || true
    sleep 3
    kill -KILL -- -"${server_pid}" 2>/dev/null || true
    wait "${server_pid}" 2>/dev/null || true
    server_pid=""
  fi
}
trap stop_server EXIT INT TERM

(
  cd "${CARLA_ROOT}"
  exec setsid env DISPLAY= ./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low \
    -carla-rpc-port="${PORT}" -graphicsadapter="${CARLA_GRAPHICS_ADAPTER}"
) > "${RUN_ROOT}/carla.log" 2>&1 &
server_pid=$!
ready=0
for _ in $(seq 1 90); do
  kill -0 "${server_pid}" 2>/dev/null || { echo "CARLA startup failed" >&2; exit 3; }
  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
    ready=1
    sleep 5
    break
  fi
  sleep 1
done
(( ready == 1 )) || { echo "CARLA did not open port ${PORT}" >&2; exit 4; }

docker run --rm -i --network host \
  -e PYTHONPATH=/opt/carla_py310:/workspace \
  -v "${REPO}:/workspace" \
  -v "${DATA}:/data/dataset/byeongjae" \
  -v "${DATA}/runtime/carla_py310:/opt/carla_py310:ro" \
  -w /workspace "${IMAGE}" \
  python3 scripts/eval_carla_paired_dynamics_adapter.py \
    --host 127.0.0.1 --port "${PORT}" \
    --output "/data/dataset/byeongjae/runs/${RUN_NAME}/metrics.json" \
    --checkpoint /data/dataset/byeongjae/runs/train_paired_vehicle_pose_dynamics_v58_crossdomain_multi_cpu_20260821/paired_pose_dynamics_crossdomain_multi_h4_8_12.pt \
    --vehicle-response-adapter /data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json \
    --episodes 64 --episode-ticks 36 --settle-ticks 12 \
    --control-trace /data/dataset/byeongjae/runs/eval_vehicle_response_v28b_full20_seed0_20260820/traces/vehicle_response.jsonl \
    --control-trace /data/dataset/byeongjae/runs/eval_vehicle_response_v28b_tail10_seed0_20260820/traces/vehicle_response.jsonl \
    --trace-stride 8 --blend 0.25 \
    --tracking-horizon 4 --candidate-hold-steps 1 \
  2>&1 | tee "${RUN_ROOT}/validation.log"
