#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
SOURCE_RUN=train_real_vehicle_dynamics_v114_native3_gpu0_20260822
RUN_NAME=train_v116_direct_throttle_20260823
RUN_ROOT=${DATA}/runs/${RUN_NAME}
SOURCE=/data/dataset/byeongjae/runs/${SOURCE_RUN}/lincoln_realcompat_native3.npz
TARGET=/data/dataset/byeongjae/runs/${SOURCE_RUN}/tesla_realcompat_native3.npz
MODEL=/data/dataset/byeongjae/runs/${RUN_NAME}/direct_throttle_inverse.pt
EVAL_NAME=eval_v116_direct_throttle_nativepass14_seed0_20260823
MISSIONS=1,2,3,4,7,9,10,13,14,15,16,17,18,19

mkdir -p "${RUN_ROOT}"
docker run --rm --gpus device=0 \
  -e CUDA_VISIBLE_DEVICES=0 -e PYTHONPATH=/workspace/teach2drive_adapter \
  -v "${REPO}:/workspace/teach2drive_adapter" -v "${DATA}:/data/dataset/byeongjae" \
  teach2drive-adapter:dl2 bash -lc \
  "cd /workspace/teach2drive_adapter && python -m teach2drive_adapter.train_direct_throttle_inverse \
     --source ${SOURCE} --target ${TARGET} --output ${MODEL} \
     --history 12 --horizon 4 --hidden-dim 64 --ensemble 5 --epochs 500 --device cuda" \
  > "${RUN_ROOT}/train.log" 2>&1

mkdir -p "${DATA}/runs/${EVAL_NAME}/traces"
env GPU=0 CARLA_GRAPHICS_ADAPTER=1 PORT=2090 TM_PORT=8090 SEED=0 \
  RUN_NAME="${EVAL_NAME}" CHECKPOINT=/dev/null \
  AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_v116_direct_throttle_sensor_rig_agent.py \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
  TFPP_PAIRED_DYNAMICS_CHECKPOINT="${MODEL}" \
  TFPP_PAIRED_DYNAMICS_TRACE=/data/dataset/byeongjae/runs/${EVAL_NAME}/traces/direct_throttle.jsonl \
  TOTAL=14 MAX_ATTEMPTS=20 MISSION_INDICES="${MISSIONS}" \
  RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
  bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
  >> "${DATA}/runs/${EVAL_NAME}/supervisor.log" 2>&1
