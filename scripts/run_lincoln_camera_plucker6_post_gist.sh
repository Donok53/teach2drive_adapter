#!/usr/bin/env bash
set -euo pipefail

# Controlled camera-conditioning ablation:
#   camera: retrain with compact 6D relative Pluecker [delta direction, delta moment]
#   lidar:  reuse the completed 8D Lincoln paired adapter (density, occupancy, pose delta)
#   post:   retrain against the new camera + fixed LiDAR combination

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_lincoln_scenario_balanced_paired_rgb_lidar_3h_v1}
BASE_RUN=${BASE_RUN:-${ROOT}/runs/lincoln_disentangled_sensor_post_3h_v1_20260914}
RUN=${RUN:-${ROOT}/runs/lincoln_camera_plucker6_sensor_post_v1_20261013}
SELF=$(readlink -f "$0")

models=(model_0030_1 model_0030_0 model_0030_2)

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
    "${BASE_RUN}/train/lidar/${model}/best_model.pt" \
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
    --sensor-hidden-channels 64 --post-hidden-channels 64
    --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5
    --speed-weight 0.2 --residual-weight 0.001
    --lr 2e-4 --weight-decay 1e-4 --batch-size 4 --num-workers 4
    --epochs 15 --early-stop-patience 3 --early-stop-min-delta 1e-6
    --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026
    --selection-metric policy --selection-checkpoint-weight 1.0
    --selection-speed-weight 1.0 --log-every-batches 100
  )
  if [[ "${stage}" == camera ]]; then
    args+=(--source-image-dir rgb --source-lidar-dir lidar_canonical)
  elif [[ "${stage}" == post ]]; then
    test -s "${RUN}/train/camera/${model}/best_model.pt"
    args+=(
      --source-image-dir rgb --source-lidar-dir lidar
      --camera-adapter-checkpoint "${RUN}/train/camera/${model}/best_model.pt"
      --lidar-adapter-checkpoint "${BASE_RUN}/train/lidar/${model}/best_model.pt"
    )
  else
    echo "invalid stage: ${stage}" >&2
    exit 2
  fi

  echo "[$(date --iso-8601=seconds)] stage=${stage} member=${member} model=${model} gpu=${gpu} start"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
    -m teach2drive_adapter.train_disentangled_sensor_feature_adapter "${args[@]}"
  test -s "${out}/best_model.pt"
  test -s "${out}/history.json"
  date --iso-8601=seconds > "${out}/TRAIN_COMPLETE"
  rm -f "${out}/TRAIN_FAILED"
  trap - ERR
  echo "[$(date --iso-8601=seconds)] stage=${stage} member=${member} complete"
}

if [[ ${1:-} == member ]]; then
  train_member "${2:?stage required}" "${3:?member required}" "${4:?gpu required}"
  exit 0
fi

mkdir -p "${RUN}/logs"
exec 8>"${RUN}/pipeline.lock"
flock -n 8 || { echo "Pluecker6 camera pipeline already active"; exit 0; }
echo $$ > "${RUN}/PIPELINE.pid"
trap 'rm -f "${RUN}/PIPELINE.pid"' EXIT
exec > >(tee -a "${RUN}/logs/pipeline.log") 2>&1

cat > "${RUN}/PROTOCOL.txt" <<EOF
experiment=Lincoln paired camera-condition ablation
camera_condition=relative Pluecker 6D [delta direction(3), delta moment(3)]
camera_training=shifted RGB + canonical LiDAR -> canonical TFv5 teacher
lidar_adapter=reuse ${BASE_RUN}/train/lidar (density+occupancy+relative pose, 8D)
post_adapter=retrained for Pluecker6 camera + fixed LiDAR adapters
vehicle_adapter=off
dataset=Lincoln simultaneous shifted+canonical RGB/LiDAR, 4 Hz
base_model=official TFv5 x3 frozen
split=episode, val_ratio=0.15, seed=2026
all_other_hyperparameters=identical to Lincoln paired Sensor+Post V1
EOF

run_round() {
  local stage=$1
  printf '%s_TRAINING\n' "${stage^^}" > "${RUN}/STATUS"
  local pids=()
  for member in 0 1 2; do
    tmux kill-session -t "lincoln_p6_${stage}_m${member}" 2>/dev/null || true
    tmux new-session -d -s "lincoln_p6_${stage}_m${member}" \
      "bash '${SELF}' member '${stage}' '${member}' '${member}'"
  done
  while true; do
    local complete=0 failed=0
    for model in "${models[@]}"; do
      [[ -s "${RUN}/train/${stage}/${model}/TRAIN_COMPLETE" ]] && complete=$((complete + 1))
      [[ -s "${RUN}/train/${stage}/${model}/TRAIN_FAILED" ]] && failed=$((failed + 1))
    done
    printf '[%s] %s complete=%d/3 failed=%d\n' "$(date --iso-8601=seconds)" "${stage}" "${complete}" "${failed}"
    (( failed == 0 )) || exit 4
    (( complete == 3 )) && break
    sleep 30
  done
}

run_round camera
run_round post
printf 'TRAIN_DONE\n' > "${RUN}/STATUS"
date --iso-8601=seconds > "${RUN}/ALL_TRAIN_COMPLETE"
echo "[$(date --iso-8601=seconds)] all training complete run=${RUN}"
