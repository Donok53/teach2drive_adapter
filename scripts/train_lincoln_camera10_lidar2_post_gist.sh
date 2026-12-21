#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_lincoln_scenario_balanced_paired_rgb_lidar_3h_v1}
BASE_RUN=${BASE_RUN:-${ROOT}/runs/lincoln_disentangled_sensor_post_3h_v1_20260914}
CAMERA_RUN=${CAMERA_RUN:-${ROOT}/runs/lincoln_disentangled_sensor_post_3h_v1_20260914}
LIDAR_RUN=${LIDAR_RUN:-${ROOT}/runs/lincoln_camera_plucker6_sensor_post_v1_20261013}
RUN=${RUN:-${ROOT}/runs/lincoln_camera10_lidar2_post_v1_20261014}
SELF=$(readlink -f "$0")
models=(model_0030_1 model_0030_0 model_0030_2)

train_member() {
  local member=${1:?member required}
  local gpu=${2:?gpu required}
  local model=${models[$member]}
  local out=${RUN}/train/post/${model}
  local camera_checkpoint=${CAMERA_RUN}/train/camera/${model}/best_model.pt
  local lidar_checkpoint=${LIDAR_RUN}/train/lidar/${model}/best_model.pt
  mkdir -p "${RUN}/logs" "${out}"
  exec 9>"${RUN}/post_${member}.lock"
  flock -n 9 || exit 0
  trap 'date --iso-8601=seconds > "'"${out}"'/TRAIN_FAILED"' ERR
  exec > >(tee -a "${RUN}/logs/post_${model}.log") 2>&1
  export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

  for required in \
    "${DATASET}/MERGE_COMPLETE" "${DATASET}/data" \
    "${BASE_RUN}/cache/${model}/target/metadata.json" \
    "${camera_checkpoint}" "${lidar_checkpoint}" "${MODELS}/${model}.pth"; do
    [[ -e "${required}" ]] || { echo "missing: ${required}" >&2; exit 3; }
  done
  [[ ! -e "${out}/TRAIN_COMPLETE" ]] || exit 0

  echo "[$(date --iso-8601=seconds)] post member=${member} model=${model} gpu=${gpu} camera=delta10 lidar=density+occupancy start"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
    -m teach2drive_adapter.train_disentangled_sensor_feature_adapter \
    --stage post --pdm-dual-root "${DATASET}/data" \
    --target-cache "${BASE_RUN}/cache/${model}/target" --out-dir "${out}" \
    --garage-root "${GARAGE}" --team-config "${MODELS}" \
    --checkpoint "${MODELS}/${model}.pth" \
    --source-image-dir rgb --target-image-dir rgb_canonical \
    --source-lidar-dir lidar --target-lidar-dir lidar_canonical \
    --actual-pose 1.25,0,1.95,0,0,0 --canonical-pose=-1.5,0,2.0,0,0,0 \
    --actual-lidar-pose=0.2,0,2.35,0,0,-90 \
    --canonical-lidar-pose=0,0,2.5,0,0,-90 \
    --camera-condition-mode delta10 --no-lidar-pose-condition \
    --camera-adapter-checkpoint "${camera_checkpoint}" \
    --lidar-adapter-checkpoint "${lidar_checkpoint}" \
    --sensor-hidden-channels 64 --post-hidden-channels 64 \
    --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5 \
    --speed-weight 0.2 --residual-weight 0.001 \
    --lr 2e-4 --weight-decay 1e-4 --batch-size 4 --num-workers 4 \
    --epochs 15 --early-stop-patience 3 --early-stop-min-delta 1e-6 \
    --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026 \
    --selection-metric policy --selection-checkpoint-weight 1.0 \
    --selection-speed-weight 1.0 --log-every-batches 100
  test -s "${out}/best_model.pt"
  test -s "${out}/history.json"
  date --iso-8601=seconds > "${out}/TRAIN_COMPLETE"
  rm -f "${out}/TRAIN_FAILED"
  trap - ERR
  echo "[$(date --iso-8601=seconds)] post member=${member} complete"
}

if [[ ${1:-} == member ]]; then
  train_member "${2:?member required}" "${3:?gpu required}"
  exit 0
fi

mkdir -p "${RUN}/logs"
exec 8>"${RUN}/pipeline.lock"
flock -n 8 || { echo "camera10-lidar2 Post pipeline already active"; exit 0; }
echo $$ > "${RUN}/PIPELINE.pid"
trap 'rm -f "${RUN}/PIPELINE.pid"' EXIT
exec > >(tee -a "${RUN}/logs/pipeline.log") 2>&1

cat > "${RUN}/PROTOCOL.txt" <<EOF
experiment=Lincoln paired Camera delta10 + LiDAR distribution2 + retrained Post
camera_adapter=reuse V1 delta10 checkpoints from ${CAMERA_RUN}
lidar_adapter=reuse density+occupancy-only checkpoints from ${LIDAR_RUN}
post_adapter=retrained from scratch per TFv5 member
post_training=shifted RGB + shifted LiDAR -> canonical TFv5 teacher
vehicle_adapter=off
dataset=Lincoln simultaneous shifted+canonical RGB/LiDAR, 4 Hz
base_model=official TFv5 x3 frozen
split=episode, val_ratio=0.15, seed=2026
EOF

"${PY}" - "${CAMERA_RUN}" "${LIDAR_RUN}" <<'PY'
from pathlib import Path
import sys
import torch

camera_run, lidar_run = map(Path, sys.argv[1:])
for model in ('model_0030_1', 'model_0030_0', 'model_0030_2'):
    camera = torch.load(camera_run / 'train' / 'camera' / model / 'best_model.pt', map_location='cpu')
    lidar = torch.load(lidar_run / 'train' / 'lidar' / model / 'best_model.pt', map_location='cpu')
    camera_meta = camera.get('metadata', {})
    lidar_meta = lidar.get('metadata', {})
    assert camera.get('stage') == 'camera', model
    assert camera_meta.get('camera_condition_mode', 'delta10') == 'delta10', model
    assert lidar.get('stage') == 'lidar', model
    assert lidar_meta.get('use_lidar_pose_condition') is False, model
print('input checkpoint contract PASS: camera=delta10 x3, lidar=density+occupancy x3')
PY

printf 'POST_TRAINING\n' > "${RUN}/STATUS"
for member in 0 1 2; do
  session="lincoln_c10_l2_post_m${member}"
  tmux kill-session -t "${session}" 2>/dev/null || true
  tmux new-session -d -s "${session}" \
    "bash '${SELF}' member '${member}' '${member}'"
done

while true; do
  complete=0
  failed=0
  for model in "${models[@]}"; do
    [[ -s "${RUN}/train/post/${model}/TRAIN_COMPLETE" ]] && complete=$((complete + 1))
    [[ -s "${RUN}/train/post/${model}/TRAIN_FAILED" ]] && failed=$((failed + 1))
  done
  printf '[%s] post complete=%d/3 failed=%d\n' "$(date --iso-8601=seconds)" "${complete}" "${failed}"
  (( failed == 0 )) || exit 4
  (( complete == 3 )) && break
  sleep 30
done

printf 'TRAIN_DONE\n' > "${RUN}/STATUS"
date --iso-8601=seconds > "${RUN}/ALL_TRAIN_COMPLETE"
echo "[$(date --iso-8601=seconds)] camera10-lidar2-post training complete run=${RUN}"
