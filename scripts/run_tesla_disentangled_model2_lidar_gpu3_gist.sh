#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
BASE_CACHE_RUN=${BASE_CACHE_RUN:-${ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
RUN=${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831
WATCHER_PID=${WATCHER_PID:?set WATCHER_PID to the paused model-2 pipeline watcher}
MODEL=model_0030_2
OUT=${RUN}/train/lidar/${MODEL}

resume_watcher() {
  kill -CONT "${WATCHER_PID}" 2>/dev/null || true
}
trap resume_watcher EXIT INT TERM

mkdir -p "${OUT}"
[[ ! -e "${OUT}/TRAIN_COMPLETE" ]] || exit 0
export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

CUDA_VISIBLE_DEVICES=3 "${PY}" -u \
  -m teach2drive_adapter.train_disentangled_sensor_feature_adapter \
  --stage lidar \
  --pdm-dual-root "${DATASET}/data" \
  --target-cache "${BASE_CACHE_RUN}/cache/${MODEL}/target" \
  --out-dir "${OUT}" \
  --garage-root "${GARAGE}" \
  --team-config "${MODELS}" \
  --checkpoint "${MODELS}/${MODEL}.pth" \
  --source-image-dir rgb_canonical --source-lidar-dir lidar \
  --target-image-dir rgb_canonical --target-lidar-dir lidar_canonical \
  --actual-pose 1.25,0,1.95,0,0,0 \
  --canonical-pose=-1.5,0,2.0,0,0,0 \
  --actual-lidar-pose=0.2,0,2.35,0,0,-90 \
  --canonical-lidar-pose=0,0,2.5,0,0,-90 \
  --sensor-hidden-channels 64 --post-hidden-channels 64 \
  --feature-weight 1.0 --cosine-weight 0.1 \
  --checkpoint-weight 0.5 --speed-weight 0.2 --residual-weight 0.001 \
  --lr 2e-4 --weight-decay 1e-4 --batch-size 4 --num-workers 4 \
  --epochs 15 --early-stop-patience 3 --early-stop-min-delta 1e-6 \
  --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026 \
  --selection-metric policy --selection-checkpoint-weight 1.0 \
  --selection-speed-weight 1.0 --log-every-batches 100 \
  > "${RUN}/logs/lidar_${MODEL}.log" 2>&1

[[ -s "${OUT}/best_model.pt" && -s "${OUT}/history.json" ]]
touch "${OUT}/TRAIN_COMPLETE"
