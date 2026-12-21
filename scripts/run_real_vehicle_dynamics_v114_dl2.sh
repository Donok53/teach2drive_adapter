#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
CARLA_ROOT=${CARLA_ROOT:-${ROOT}/carla/carla_0.9.15}
RUN_NAME=${RUN_NAME:-train_real_vehicle_dynamics_v114_native3_gpu0_20260822}
RUN_ROOT=${DATA}/runs/${RUN_NAME}
PORT=${PORT:-2090}
TM_PORT=${TM_PORT:-8090}
GPU=${GPU:-0}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-1}
EVAL_IMAGE=${EVAL_IMAGE:-teach2drive-eval-py310:dl2}
TRAIN_IMAGE=${TRAIN_IMAGE:-teach2drive-adapter:dl2}
ANCHOR_LIMIT=${ANCHOR_LIMIT:-512}

TRACE0=/data/dataset/byeongjae/runs/eval_native_lincoln_repro_full20_seed0_20260821/traces/vehicle_response.jsonl
TRACE1=/data/dataset/byeongjae/runs/eval_native_lincoln_repro_full20_seed1_20260821/traces/vehicle_response.jsonl
TRACE2=/data/dataset/byeongjae/runs/eval_native_lincoln_repro_full20_seed2_20260821/traces/vehicle_response.jsonl
SOURCE_HOST=${RUN_ROOT}/lincoln_realcompat_native3.npz
TARGET_HOST=${RUN_ROOT}/tesla_realcompat_native3.npz
MODEL_HOST=${RUN_ROOT}/paired_realcompat_crossdomain_h2_4_8.pt
SOURCE_CONTAINER=/data/dataset/byeongjae/runs/${RUN_NAME}/lincoln_realcompat_native3.npz
TARGET_CONTAINER=/data/dataset/byeongjae/runs/${RUN_NAME}/tesla_realcompat_native3.npz
MODEL_CONTAINER=/data/dataset/byeongjae/runs/${RUN_NAME}/paired_realcompat_crossdomain_h2_4_8.pt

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

if [[ ! -s "${SOURCE_HOST}" || ! -s "${TARGET_HOST}" ]]; then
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

  docker run --rm --network host \
    -e PYTHONPATH=/opt/carla_py310:/data/users/byeongjae/code/teach2drive_adapter \
    -v "${T2D}/code:/data/users/byeongjae/code" \
    -v "${DATA}:/data/dataset/byeongjae" \
    -v "${DATA}/runtime/carla_py310:/opt/carla_py310:ro" \
    "${EVAL_IMAGE}" bash -lc \
    "set -e; for spec in \
       'vehicle.lincoln.mkz_2020 ${SOURCE_CONTAINER}' \
       'vehicle.tesla.model3 ${TARGET_CONTAINER}'; do \
       set -- \${spec}; python /data/users/byeongjae/code/teach2drive_adapter/scripts/collect_real_vehicle_compatible_dynamics.py \
         --host 127.0.0.1 --port ${PORT} --vehicle \$1 --output \$2 \
         --history-ticks 12 --horizon-ticks 12 --trace-stride 20 --anchor-limit ${ANCHOR_LIMIT} \
         --steer-delta 0.04 --throttle-delta 0.08 \
         --control-trace ${TRACE0} --control-trace ${TRACE1} --control-trace ${TRACE2}; \
     done; \
     python /data/users/byeongjae/code/teach2drive_adapter/scripts/audit_real_vehicle_dynamics_pair.py \
       --source ${SOURCE_CONTAINER} --target ${TARGET_CONTAINER}" \
    > "${RUN_ROOT}/collect_and_audit.log" 2>&1
  stop_carla
fi
trap - EXIT INT TERM

if [[ ! -s "${MODEL_HOST}" ]]; then
  docker run --rm --gpus "device=${GPU}" \
    -e CUDA_VISIBLE_DEVICES=0 -e PYTHONPATH=/workspace/teach2drive_adapter \
    -v "${REPO}:/workspace/teach2drive_adapter" \
    -v "${DATA}:/data/dataset/byeongjae" \
    "${TRAIN_IMAGE}" bash -lc \
    "cd /workspace/teach2drive_adapter && python -m teach2drive_adapter.train_paired_vehicle_dynamics \
       --source ${SOURCE_CONTAINER} --target ${TARGET_CONTAINER} --source-features-from-target \
       --output ${MODEL_CONTAINER} --history 12 --state-history 12 \
       --horizon 8 --horizons 2,4,8 --hidden-dim 512 \
       --epochs 160 --patience 16 --batch-size 1024 --device cuda" \
    > "${RUN_ROOT}/train.log" 2>&1
fi

run_eval() {
  local name=$1 total=$2 missions=$3 seed=${4:-0}
  local result_root=${DATA}/runs/${name}
  mkdir -p "${result_root}"
  env GPU=0 CARLA_GRAPHICS_ADAPTER=1 PORT="${PORT}" TM_PORT="${TM_PORT}" SEED="${seed}" \
    RUN_NAME="${name}" CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${MODEL_CONTAINER}" \
    TFPP_PAIRED_DYNAMICS_BLEND=1 TFPP_PAIRED_DYNAMICS_GRID_SIZE=17 \
    TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.05 \
    TFPP_PAIRED_DYNAMICS_MAX_STEER_DELTA=0.04 \
    TFPP_PAIRED_DYNAMICS_MAX_THROTTLE_DELTA=0.08 \
    TFPP_PAIRED_DYNAMICS_RESPONSE_TRACKING_ONLY=1 \
    TFPP_PAIRED_DYNAMICS_TRACKING_HORIZON=4 \
    TFPP_PAIRED_DYNAMICS_CANDIDATE_HOLD_STEPS=4 \
    TOTAL="${total}" MAX_ATTEMPTS=12 MISSION_INDICES="${missions}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
    >> "${result_root}/supervisor.log" 2>&1
}

passes_in() {
  awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "$1"
}

# These five missions are stable native successes and previously exposed the
# largest adapter regressions.  A dynamics candidate must preserve all five.
SENTINEL=eval_real_vehicle_dynamics_v114_sentinel5_seed0_20260822
run_eval "${SENTINEL}" 5 3,7,16,17,18 0
if (( $(passes_in "${DATA}/runs/${SENTINEL}/summary.tsv") != 5 )); then
  echo "REJECTED: native-pass sentinel regression" | tee "${RUN_ROOT}/selection.log"
  exit 4
fi

PRESERVE=eval_real_vehicle_dynamics_v114_nativepass14_seed0_20260822
run_eval "${PRESERVE}" 14 1,2,3,4,7,9,10,13,14,15,16,17,18,19 0
if (( $(passes_in "${DATA}/runs/${PRESERVE}/summary.tsv") != 14 )); then
  echo "REJECTED: stable native PASS set not preserved" | tee "${RUN_ROOT}/selection.log"
  exit 5
fi

echo "PROMOTED_TO_FULL20" | tee "${RUN_ROOT}/selection.log"
for seed in 0 1 2; do
  run_eval "eval_real_vehicle_dynamics_v114_full20_seed${seed}_20260822" 20 \
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 "${seed}"
done
