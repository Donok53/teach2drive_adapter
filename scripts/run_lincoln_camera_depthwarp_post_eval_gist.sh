#!/usr/bin/env bash
set -euo pipefail

# Controlled camera ablation:
#   learned epipolar depth warp -> fixed signed-delta2 LiDAR -> retrained Post
#   -> official Bench2Drive220.
# No depth sensor or new dataset is used. Canonical RGB is a training-only
# teacher; deployment consumes the original shifted RGB + shifted LiDAR.

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_lincoln_scenario_balanced_paired_rgb_lidar_3h_v1}
BASE_RUN=${BASE_RUN:-${ROOT}/runs/lincoln_disentangled_sensor_post_3h_v1_20260914}
LIDAR_RUN=${LIDAR_RUN:-${ROOT}/runs/lincoln_p6_lidar_signed_delta2_post_v1_20261016}
RUN=${RUN:-${ROOT}/runs/lincoln_camera_depthwarp_lidar_signed_delta2_post_v1_20261105}
EVAL_RUN=${EVAL_RUN:-${ROOT}/runs/eval_lincoln_camera_depthwarp_lidar_signed_delta2_post_b2d220_gist_20261105}
EVAL_SCRIPT=${EVAL_SCRIPT:-${CODE}/scripts/wait_then_eval_lincoln_camera_plucker6_b2d220_gist.sh}
SELF=$(readlink -f "$0")
models=(model_0030_1 model_0030_0 model_0030_2)

common_args() {
  local stage=$1 model=$2 out=$3
  printf '%s\n' \
    --stage "${stage}" --pdm-dual-root "${DATASET}/data" \
    --target-cache "${BASE_RUN}/cache/${model}/target" --out-dir "${out}" \
    --garage-root "${GARAGE}" --team-config "${MODELS}" \
    --checkpoint "${MODELS}/${model}.pth" \
    --target-image-dir rgb_canonical --target-lidar-dir lidar_canonical \
    --actual-pose 1.25,0,1.95,0,0,0 --canonical-pose=-1.5,0,2.0,0,0,0 \
    --actual-lidar-pose=0.2,0,2.35,0,0,-90 \
    --canonical-lidar-pose=0,0,2.5,0,0,-90 \
    --camera-condition-mode depth_warp \
    --camera-depth-bins 16 --camera-min-depth 2 --camera-max-depth 80 \
    --camera-depth-spacing log \
    --lidar-condition-mode signed_delta2 --no-lidar-pose-condition \
    --sensor-hidden-channels 64 --post-hidden-channels 64 \
    --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5 \
    --speed-weight 0.2 --residual-weight 0.001 \
    --lidar-delta-density-weight 0.1 --lidar-delta-mask-weight 0 \
    --lidar-delta-occupancy-weight 0.1 \
    --lr 2e-4 --weight-decay 1e-4 --batch-size 4 --num-workers 4 \
    --epochs 15 --early-stop-patience 3 --early-stop-min-delta 1e-6 \
    --grad-clip 5 --split-mode episode --val-ratio 0.15 --seed 2026 \
    --selection-metric policy --selection-checkpoint-weight 1 \
    --selection-speed-weight 1 --log-every-batches 100
}

train_member() {
  local stage=${1:?camera or post required}
  local member=${2:?member required}
  local gpu=${3:?gpu required}
  local model=${models[$member]}
  local out=${RUN}/train/${stage}/${model}
  mkdir -p "${RUN}/logs" "${out}"
  trap 'date --iso-8601=seconds > "'"${out}"'/TRAIN_FAILED"' ERR
  exec 9>"${RUN}/${stage}_${member}.lock"
  flock -n 9 || exit 0
  exec > >(tee -a "${RUN}/logs/${stage}_${model}.log") 2>&1
  export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

  for required in \
    "${DATASET}/MERGE_COMPLETE" "${DATASET}/data" \
    "${BASE_RUN}/cache/${model}/target/metadata.json" \
    "${LIDAR_RUN}/train/lidar/${model}/best_model.pt" \
    "${MODELS}/${model}.pth"; do
    [[ -e "${required}" ]] || { echo "missing: ${required}" >&2; exit 3; }
  done
  [[ ! -e "${out}/TRAIN_COMPLETE" ]] || exit 0

  mapfile -t args < <(common_args "${stage}" "${model}" "${out}")
  if [[ "${stage}" == camera ]]; then
    # Canonical LiDAR isolates camera adaptation during Camera training.
    args+=(--source-image-dir rgb --source-lidar-dir lidar_canonical)
  elif [[ "${stage}" == post ]]; then
    test -s "${RUN}/train/camera/${model}/best_model.pt"
    args+=(
      --source-image-dir rgb --source-lidar-dir lidar
      --camera-adapter-checkpoint "${RUN}/train/camera/${model}/best_model.pt"
      --lidar-adapter-checkpoint "${LIDAR_RUN}/train/lidar/${model}/best_model.pt"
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

smoke_test() {
  local model=${models[0]}
  local out=${RUN}/smoke/${model}
  rm -rf "${out}"
  mkdir -p "${out}" "${RUN}/logs"
  mapfile -t args < <(common_args camera "${model}" "${out}")
  args+=(
    --source-image-dir rgb --source-lidar-dir lidar_canonical
    --max-train-samples 4 --max-val-samples 4
    --batch-size 2 --num-workers 0 --epochs 1 --log-every-batches 1
  )
  echo "[$(date --iso-8601=seconds)] one-batch depth-warp smoke start"
  CUDA_VISIBLE_DEVICES=3 PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 \
    "${PY}" -u -m teach2drive_adapter.train_disentangled_sensor_feature_adapter \
    "${args[@]}" 2>&1 | tee "${RUN}/logs/smoke.log"
  test -s "${out}/best_model.pt"
  "${PY}" - "${out}/best_model.pt" <<'PY'
import sys, torch
p = torch.load(sys.argv[1], map_location='cpu')
assert p['stage'] == 'camera'
assert p['metadata']['camera_condition_mode'] == 'depth_warp'
assert p['camera_model_state']
print('depth-warp smoke checkpoint PASS')
PY
  date --iso-8601=seconds > "${RUN}/SMOKE_COMPLETE"
}

if [[ ${1:-} == member ]]; then
  train_member "${2:?stage required}" "${3:?member required}" "${4:?gpu required}"
  exit 0
fi

mkdir -p "${RUN}/logs"
exec 8>"${RUN}/pipeline.lock"
flock -n 8 || { echo "depth-warp pipeline already active"; exit 0; }
echo $$ > "${RUN}/PIPELINE.pid"
trap 'rm -f "${RUN}/PIPELINE.pid"' EXIT
exec > >(tee -a "${RUN}/logs/pipeline.log") 2>&1

cat > "${RUN}/PROTOCOL.txt" <<EOF
experiment=Lincoln learned epipolar depth-warp Camera + fixed signed-delta2 LiDAR + Post
order=smoke -> Camera depth_warp x3 -> fixed LiDAR signed_delta2 -> Post x3 -> B2D220
camera_runtime_input=shifted RGB features plus known source/target calibration
camera_depth=learned 16-bin per-pixel distribution over 2..80m, log spaced
camera_operation=epipolar feature sampling then zero-initialized residual refinement
extra_depth_sensor=OFF
canonical_rgb_at_runtime=OFF
canonical_rgb_usage=training teacher only
lidar_checkpoint=${LIDAR_RUN}/train/lidar/{model}/best_model.pt
lidar_runtime_condition=predicted signed density/occupancy delta2; SE3 OFF
post_training=shifted RGB + shifted LiDAR with frozen Camera/LiDAR adapters
vehicle_adapter=OFF
dataset=existing paired Lincoln 4Hz only; no new samples
base_model=official TFv5 x3 frozen
split=episode, val_ratio=0.15, seed=2026
EOF

printf 'SMOKE\n' > "${RUN}/STATUS"
[[ -s "${RUN}/SMOKE_COMPLETE" ]] || smoke_test

run_round() {
  local stage=$1
  printf '%s_TRAINING\n' "${stage^^}" > "${RUN}/STATUS"
  for member in 0 1 2; do
    local session="lincoln_depthwarp_${stage}_m${member}"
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

run_round camera
run_round post
printf 'TRAIN_DONE\n' > "${RUN}/STATUS"
date --iso-8601=seconds > "${RUN}/ALL_TRAIN_COMPLETE"
echo "[$(date --iso-8601=seconds)] training complete; launching B2D220"

env \
  TRAIN="${RUN}" RUN="${EVAL_RUN}" \
  CAMERA_CONDITION_MODE=depth_warp \
  CAMERA_CHECKPOINT_ROOT="${RUN}/train/camera" \
  LIDAR_CHECKPOINT_ROOT="${LIDAR_RUN}/train/lidar" \
  CAMERA_DESCRIPTION='learned epipolar depth warp (16 bins, no depth sensor)' \
  LIDAR_CONDITION_MODE=signed_delta2 LIDAR_POSE_CONDITION=0 \
  LIDAR_DESCRIPTION='predicted signed density/occupancy delta2; SE3 OFF' \
  SESSION_PREFIX=lincoln_depthwarp_b2d_g \
  bash "${EVAL_SCRIPT}"
