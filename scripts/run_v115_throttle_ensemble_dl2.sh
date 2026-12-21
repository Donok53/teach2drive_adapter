#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
TRAIN_IMAGE=${TRAIN_IMAGE:-teach2drive-adapter:dl2}
SOURCE_RUN=train_real_vehicle_dynamics_v114_native3_gpu0_20260822
RUN_NAME=train_real_vehicle_dynamics_v115_throttle_ensemble_20260823
RUN_ROOT=${DATA}/runs/${RUN_NAME}
SOURCE=/data/dataset/byeongjae/runs/${SOURCE_RUN}/lincoln_realcompat_native3.npz
TARGET=/data/dataset/byeongjae/runs/${SOURCE_RUN}/tesla_realcompat_native3.npz
MISSIONS=1,2,3,4,7,9,10,13,14,15,16,17,18,19
AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_v115_throttle_ensemble_sensor_rig_agent.py

mkdir -p "${RUN_ROOT}"

train_member() {
  local seed=$1 gpu=$2
  local model=/data/dataset/byeongjae/runs/${RUN_NAME}/paired_throttle_seed${seed}.pt
  docker run --rm --gpus "device=${gpu}" \
    -e CUDA_VISIBLE_DEVICES=0 -e PYTHONPATH=/workspace/teach2drive_adapter \
    -v "${REPO}:/workspace/teach2drive_adapter" \
    -v "${DATA}:/data/dataset/byeongjae" \
    "${TRAIN_IMAGE}" bash -lc \
    "cd /workspace/teach2drive_adapter && python -m teach2drive_adapter.train_paired_vehicle_dynamics \
       --source ${SOURCE} --target ${TARGET} --source-features-from-target \
       --output ${model} --history 12 --state-history 12 \
       --horizon 8 --horizons 2,4,8 --hidden-dim 512 \
       --epochs 160 --patience 16 --batch-size 1024 --device cuda --seed ${seed}" \
    > "${RUN_ROOT}/train_seed${seed}.log" 2>&1
}

train_member 2701 0 &
PID0=$!
train_member 2702 1 &
PID1=$!
wait "${PID0}"
wait "${PID1}"
train_member 2703 0

MODEL=/data/dataset/byeongjae/runs/${RUN_NAME}/paired_throttle_seed2701.pt
EVAL_NAME=eval_v115_throttle_ensemble_nativepass14_seed0_20260823
mkdir -p "${DATA}/runs/${EVAL_NAME}/traces"
env GPU=0 CARLA_GRAPHICS_ADAPTER=1 PORT=2090 TM_PORT=8090 SEED=0 \
  RUN_NAME="${EVAL_NAME}" CHECKPOINT=/dev/null AGENT_PATH="${AGENT}" \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
  TFPP_PAIRED_DYNAMICS_CHECKPOINT="${MODEL}" \
  TFPP_PAIRED_DYNAMICS_BLEND=1 TFPP_PAIRED_DYNAMICS_GRID_SIZE=17 \
  TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.05 \
  TFPP_PAIRED_DYNAMICS_MAX_STEER_DELTA=0 \
  TFPP_PAIRED_DYNAMICS_MAX_THROTTLE_DELTA=0.08 \
  TFPP_PAIRED_DYNAMICS_LONGITUDINAL_TRACKING_ONLY=1 \
  TFPP_PAIRED_DYNAMICS_RESPONSE_TRACKING_ONLY=0 \
  TFPP_PAIRED_DYNAMICS_TRACKING_HORIZON=4 \
  TFPP_PAIRED_DYNAMICS_CANDIDATE_HOLD_STEPS=4 \
  TFPP_PAIRED_DYNAMICS_TRACE=/data/dataset/byeongjae/runs/${EVAL_NAME}/traces/paired_dynamics.jsonl \
  TOTAL=14 MAX_ATTEMPTS=20 MISSION_INDICES="${MISSIONS}" \
  RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
  bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
  >> "${DATA}/runs/${EVAL_NAME}/supervisor.log" 2>&1
