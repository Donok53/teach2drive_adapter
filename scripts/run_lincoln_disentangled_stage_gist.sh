#!/usr/bin/env bash
set -euo pipefail

MEMBER_INDEX=${1:?member index required}
GPU=${2:?GPU required}
STAGE=${3:?lidar or post required}

case "${MEMBER_INDEX}" in
  0) MODEL=model_0030_1 ;;
  1) MODEL=model_0030_0 ;;
  2) MODEL=model_0030_2 ;;
  *) exit 2 ;;
esac
[[ "${STAGE}" == lidar || "${STAGE}" == post ]] || exit 2

ROOT=/home/jovyan/dataset/byeongjae
CODE=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE=/home/jovyan/teach2drive/workspace/carla_garage
PY=/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python
MODELS=/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns
DATASET=${ROOT}/datasets/pdm_lite_lincoln_scenario_balanced_paired_rgb_lidar_3h_v1
RUN=${ROOT}/runs/lincoln_disentangled_sensor_post_3h_v1_20260914
CACHE=${RUN}/cache/${MODEL}
OUT=${RUN}/train/${STAGE}/${MODEL}

mkdir -p "${RUN}/logs" "${CACHE}" "${OUT}"
exec 9>"${RUN}/parallel_${STAGE}_${MEMBER_INDEX}.lock"
flock -n 9 || exit 0
exec > >(tee -a "${RUN}/logs/parallel_${STAGE}_${MEMBER_INDEX}.log") 2>&1
export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

status() { printf '[%s] member=%s model=%s gpu=%s stage=%s %s\n' "$(date --iso-8601=seconds)" "${MEMBER_INDEX}" "${MODEL}" "${GPU}" "${STAGE}" "$*"; }

if [[ ! -e "${CACHE}/CACHE_COMPLETE" ]]; then
  status 'teacher cache start'
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u -m teach2drive_adapter.cache_tfpp_ensemble_calibration \
    --pdm-dual-root "${DATASET}/data" \
    --source-image-dir rgb --target-image-dir rgb_canonical \
    --source-lidar-dir lidar --target-lidar-dir lidar_canonical \
    --output-root "${CACHE}" --garage-root "${GARAGE}" --team-config "${MODELS}" \
    --checkpoint "${MODELS}/${MODEL}.pth" --image-size 1024 512 --lidar-size 256 \
    --batch-size 16 --num-workers 6 --dtype float16 --log-every 20
  touch "${CACHE}/CACHE_COMPLETE"
  status 'teacher cache complete'
fi

if [[ -e "${OUT}/TRAIN_COMPLETE" ]]; then
  status 'already complete'
  exit 0
fi

args=(
  --stage "${STAGE}" --pdm-dual-root "${DATASET}/data"
  --target-cache "${CACHE}/target" --out-dir "${OUT}"
  --garage-root "${GARAGE}" --team-config "${MODELS}"
  --checkpoint "${MODELS}/${MODEL}.pth"
  --target-image-dir rgb_canonical --target-lidar-dir lidar_canonical
  --actual-pose 1.25,0,1.95,0,0,0 --canonical-pose=-1.5,0,2.0,0,0,0
  --actual-lidar-pose=0.2,0,2.35,0,0,-90
  --canonical-lidar-pose=0,0,2.5,0,0,-90
  --sensor-hidden-channels 64 --post-hidden-channels 64
  --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5
  --speed-weight 0.2 --residual-weight 0.001
  --lr 2e-4 --weight-decay 1e-4 --batch-size 4 --num-workers 4
  --epochs 15 --early-stop-patience 3 --early-stop-min-delta 1e-6
  --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026
  --selection-metric policy --selection-checkpoint-weight 1.0
  --selection-speed-weight 1.0 --log-every-batches 100
)
if [[ "${STAGE}" == lidar ]]; then
  args+=(--source-image-dir rgb_canonical --source-lidar-dir lidar)
else
  args+=(
    --source-image-dir rgb --source-lidar-dir lidar
    --camera-adapter-checkpoint "${RUN}/train/camera/${MODEL}/best_model.pt"
    --lidar-adapter-checkpoint "${RUN}/train/lidar/${MODEL}/best_model.pt"
  )
  test -s "${RUN}/train/camera/${MODEL}/best_model.pt"
  test -s "${RUN}/train/lidar/${MODEL}/best_model.pt"
fi

status 'training start'
CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u \
  -m teach2drive_adapter.train_disentangled_sensor_feature_adapter "${args[@]}"
test -s "${OUT}/best_model.pt"
test -s "${OUT}/history.json"
touch "${OUT}/TRAIN_COMPLETE"
status 'training complete'
