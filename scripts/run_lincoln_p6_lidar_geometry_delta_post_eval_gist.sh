#!/usr/bin/env bash
set -euo pipefail

# Lincoln paired-sensor experiment:
# fixed Camera Pluecker-6D -> geometry/delta-supervised LiDAR -> retrained Post
# -> official Bench2Drive220.

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_lincoln_scenario_balanced_paired_rgb_lidar_3h_v1}
BASE_RUN=${BASE_RUN:-${ROOT}/runs/lincoln_disentangled_sensor_post_3h_v1_20260914}
CAMERA_RUN=${CAMERA_RUN:-${ROOT}/runs/lincoln_camera_plucker6_sensor_post_v1_20261013}
RUN=${RUN:-${ROOT}/runs/lincoln_p6_lidar_signed_delta2_post_v1_20261016}
EVAL_RUN=${EVAL_RUN:-${ROOT}/runs/eval_lincoln_p6_lidar_signed_delta2_post_b2d220_gist_20261016}
EVAL_SCRIPT=${EVAL_SCRIPT:-${CODE}/scripts/wait_then_eval_lincoln_camera_plucker6_b2d220_gist.sh}
SELF=$(readlink -f "$0")
models=(model_0030_1 model_0030_0 model_0030_2)

train_member() {
  local stage=${1:?lidar or post required}
  local member=${2:?member required}
  local gpu=${3:?gpu required}
  local model=${models[$member]}
  local out=${RUN}/train/${stage}/${model}
  mkdir -p "${RUN}/logs" "${out}"
  trap 'date --iso-8601=seconds > "'"${out}"'/TRAIN_FAILED"' ERR
  exec 9>"${RUN}/${stage}_${member}_geometry_delta.lock"
  flock -n 9 || exit 0
  exec > >(tee -a "${RUN}/logs/${stage}_${model}.log") 2>&1
  export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

  for required in \
    "${DATASET}/MERGE_COMPLETE" "${DATASET}/data" \
    "${BASE_RUN}/cache/${model}/target/metadata.json" \
    "${CAMERA_RUN}/train/camera/${model}/best_model.pt" \
    "${MODELS}/${model}.pth"; do
    [[ -e "${required}" ]] || { echo "missing: ${required}" >&2; exit 3; }
  done
  [[ ! -e "${out}/TRAIN_COMPLETE" ]] || exit 0

  args=(
    --stage "${stage}" --pdm-dual-root "${DATASET}/data"
    --target-cache "${BASE_RUN}/cache/${model}/target" --out-dir "${out}"
    --garage-root "${GARAGE}" --team-config "${MODELS}"
    --checkpoint "${MODELS}/${model}.pth"
    --target-image-dir rgb_canonical --target-lidar-dir lidar_canonical
    --actual-pose 1.25,0,1.95,0,0,0 --canonical-pose=-1.5,0,2.0,0,0,0
    --actual-lidar-pose=0.2,0,2.35,0,0,-90
    --canonical-lidar-pose=0,0,2.5,0,0,-90
    --camera-condition-mode plucker_delta6
    --lidar-condition-mode signed_delta2 --no-lidar-pose-condition
    --sensor-hidden-channels 64 --post-hidden-channels 64
    --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5
    --speed-weight 0.2 --residual-weight 0.001
    --lidar-delta-density-weight 0.1 --lidar-delta-mask-weight 0.0
    --lidar-delta-occupancy-weight 0.1
    --lr 2e-4 --weight-decay 1e-4 --batch-size 4 --num-workers 4
    --epochs 15 --early-stop-patience 3 --early-stop-min-delta 1e-6
    --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026
    --selection-metric policy --selection-checkpoint-weight 1.0
    --selection-speed-weight 1.0 --log-every-batches 100
  )
  if [[ "${stage}" == lidar ]]; then
    # Canonical camera isolates LiDAR adaptation. Canonical LiDAR is loaded only
    # as the auxiliary delta target and is not part of the deployable forward.
    args+=(--source-image-dir rgb_canonical --source-lidar-dir lidar)
  elif [[ "${stage}" == post ]]; then
    test -s "${RUN}/train/lidar/${model}/best_model.pt"
    args+=(
      --source-image-dir rgb --source-lidar-dir lidar
      --camera-adapter-checkpoint "${CAMERA_RUN}/train/camera/${model}/best_model.pt"
      --lidar-adapter-checkpoint "${RUN}/train/lidar/${model}/best_model.pt"
    )
  else
    echo "invalid stage: ${stage}" >&2
    exit 2
  fi

  echo "[$(date --iso-8601=seconds)] stage=${stage} model=${model} gpu=${gpu} start"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
    -m teach2drive_adapter.train_disentangled_sensor_feature_adapter "${args[@]}"
  test -s "${out}/best_model.pt"
  test -s "${out}/history.json"
  date --iso-8601=seconds > "${out}/TRAIN_COMPLETE"
  rm -f "${out}/TRAIN_FAILED"
  trap - ERR
  echo "[$(date --iso-8601=seconds)] stage=${stage} model=${model} complete"
}

if [[ ${1:-} == member ]]; then
  train_member "${2:?stage required}" "${3:?member required}" "${4:?gpu required}"
  exit 0
fi

mkdir -p "${RUN}/logs"
exec 8>"${RUN}/pipeline.lock"
flock -n 8 || { echo "geometry-delta pipeline already active"; exit 0; }
echo $$ > "${RUN}/PIPELINE.pid"
trap 'rm -f "${RUN}/PIPELINE.pid"' EXIT
exec > >(tee -a "${RUN}/logs/pipeline.log") 2>&1

cat > "${RUN}/PROTOCOL.txt" <<EOF
experiment=Lincoln Camera P6 + LiDAR signed D/O delta2 + Post
order=fixed Camera P6 -> LiDAR signed_delta2 -> retrained Post -> B2D220
camera_checkpoint=${CAMERA_RUN}/train/camera/{model}/best_model.pt
camera_training=not repeated; Pluecker delta 6D checkpoint frozen
lidar_runtime_inputs=shifted ego-frame BEV only
lidar_runtime_condition=predicted signed density delta + signed occupancy delta (2 channels)
lidar_training_only_targets=canonical-shifted density delta and occupancy delta
lidar_se3=OFF
shifted_density_occupancy_as_condition=OFF
canonical_lidar_at_runtime=OFF
post_training=shifted RGB + shifted LiDAR with frozen Camera/LiDAR adapters
vehicle_adapter=OFF
dataset=Lincoln simultaneous shifted+canonical RGB/LiDAR, original 4 Hz only
base_model=official TFv5 x3 frozen
split=episode, val_ratio=0.15, seed=2026
EOF

run_round() {
  local stage=$1
  printf '%s_TRAINING\n' "${stage^^}" > "${RUN}/STATUS"
  for member in 0 1 2; do
    local session="lincoln_signed_delta2_${stage}_m${member}"
    tmux kill-session -t "${session}" 2>/dev/null || true
    tmux new-session -d -s "${session}" \
      "bash '${SELF}' member '${stage}' '${member}' '${member}'"
  done
  while true; do
    local complete=0 failed=0
    for model in "${models[@]}"; do
      [[ -s "${RUN}/train/${stage}/${model}/TRAIN_COMPLETE" ]] && complete=$((complete + 1))
      [[ -s "${RUN}/train/${stage}/${model}/TRAIN_FAILED" ]] && failed=$((failed + 1))
    done
    printf '[%s] %s complete=%d/3 failed=%d\n' \
      "$(date --iso-8601=seconds)" "${stage}" "${complete}" "${failed}"
    (( failed == 0 )) || exit 4
    (( complete == 3 )) && break
    sleep 30
  done
}

run_round lidar
run_round post
printf 'TRAIN_DONE\n' > "${RUN}/STATUS"
date --iso-8601=seconds > "${RUN}/ALL_TRAIN_COMPLETE"
echo "[$(date --iso-8601=seconds)] training complete; launching official B2D220"

env \
  TRAIN="${RUN}" RUN="${EVAL_RUN}" \
  CAMERA_CONDITION_MODE=plucker_delta6 \
  CAMERA_CHECKPOINT_ROOT="${CAMERA_RUN}/train/camera" \
  LIDAR_CHECKPOINT_ROOT="${RUN}/train/lidar" \
  LIDAR_CONDITION_MODE=signed_delta2 LIDAR_POSE_CONDITION=0 \
  LIDAR_DESCRIPTION='predicted signed density/occupancy delta 2D; SE(3) OFF' \
  SESSION_PREFIX=lincoln_signed_delta2_b2d_g \
  bash "${EVAL_SCRIPT}"
