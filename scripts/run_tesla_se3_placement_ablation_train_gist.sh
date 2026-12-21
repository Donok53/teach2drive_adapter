#!/usr/bin/env bash
set -euo pipefail

# Train exactly three placement variants on the same completed paired corpus:
#   post_only: camera-ray 10ch + LiDAR-pose 6ch after fusion
#   pre_only:  camera-ray 10ch and LiDAR-pose 6ch at every fusion GPT
#   pre_post:  both of the above
# This script performs training only. It never launches an online evaluation.

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
COLLECTION_RUN=${COLLECTION_RUN:-${ROOT}/runs/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1_collect}
RUN_NAME=${RUN_NAME:-tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
RUN=${ROOT}/runs/${RUN_NAME}
EXPECTED_ROUTES=${EXPECTED_ROUTES:-421}
MIN_FREE_GIB=${MIN_FREE_GIB:-70}
DEFAULT_EPOCHS=${DEFAULT_EPOCHS:-15}
PRE_POST_EPOCHS=${PRE_POST_EPOCHS:-20}

MODELS_IN_ORDER=(model_0030_1 model_0030_0 model_0030_2)
VARIANTS=(post_only pre_only pre_post)
# Run one placement experiment at a time.  Its three ensemble members are
# trained in parallel on GPU0-2; GPU3 stays free until the subsequent official
# 4-GPU TFv5 baseline starts.
GPU_IDS=(0 1 2)

mkdir -p "${RUN}/cache" "${RUN}/train" "${RUN}/tasks/pending" \
  "${RUN}/tasks/running" "${RUN}/tasks/done" "${RUN}/tasks/failed"
exec > >(tee -a "${RUN}/supervisor.log") 2>&1

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"
}

for required in "${PY}" "${GARAGE}" "${DATASET}/data" \
  "${DATASET}/selection_manifest.tsv" \
  "${CODE}/scripts/validate_pdm_lite_dual_sensor_dataset.py"; do
  [[ -e "${required}" ]] || { echo "missing required input: ${required}" >&2; exit 2; }
done
for model in "${MODELS_IN_ORDER[@]}"; do
  [[ -s "${MODELS}/${model}.pth" ]] || { echo "missing TF++ checkpoint: ${model}" >&2; exit 2; }
done

free_gib=$(df -BG --output=avail "${ROOT}" | tail -n 1 | tr -dc '0-9')
if (( free_gib < MIN_FREE_GIB )); then
  echo "insufficient free space: ${free_gib}GiB < ${MIN_FREE_GIB}GiB" >&2
  exit 3
fi

export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
"${PY}" "${CODE}/scripts/validate_pdm_lite_dual_sensor_dataset.py" \
  --dataset-root "${DATASET}" --queue-root "${COLLECTION_RUN}/queue" \
  --expected-routes "${EXPECTED_ROUTES}" --contract scenario_balanced_v1 \
  --output "${RUN}/dataset_validation.json"

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'run_name=%s\n' "${RUN_NAME}"
  printf 'dataset=%s\n' "${DATASET}"
  printf 'variants=post_only,pre_only,pre_post\n'
  printf 'source_camera=rgb\nsource_lidar=lidar\n'
  printf 'target_camera=rgb_canonical\ntarget_lidar=lidar_canonical\n'
  printf 'actual_camera_pose=1.25,0,1.95,0,0,0\n'
  printf 'canonical_camera_pose=-1.5,0,2.0,0,0,0\n'
  printf 'actual_lidar_pose=0.2,0,2.35,0,0,-90\n'
  printf 'canonical_lidar_pose=0,0,2.5,0,0,-90\n'
  printf 'split=episode\nseed=2026\ndefault_epochs=%s\npre_post_epochs=%s\nbatch_size=4\n' \
    "${DEFAULT_EPOCHS}" "${PRE_POST_EPOCHS}"
  printf 'loss_weights=feature:1.0,cosine:0.1,checkpoint:0.5,speed:0.2,residual:0.001\n'
  printf 'selection_metric=policy_balanced\n'
  for model in "${MODELS_IN_ORDER[@]}"; do
    sha256sum "${MODELS}/${model}.pth"
  done
} > "${RUN}/pipeline_manifest.txt"

wait_for_gpu() {
  local gpu=$1 used
  while true; do
    used=$(nvidia-smi --id="${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if (( used < 2048 )); then
      status "GPU${gpu} ready memory_used_mib=${used}"
      return
    fi
    status "waiting for GPU${gpu} memory_used_mib=${used}"
    sleep 30
  done
}

cache_model() {
  local gpu=$1
  local model=$2
  local cache=${RUN}/cache/${model}
  wait_for_gpu "${gpu}"
  if [[ -e "${cache}/CACHE_COMPLETE" ]]; then
    status "cache already complete model=${model}"
    return
  fi
  mkdir -p "${cache}"
  status "cache start model=${model} gpu=${gpu}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
    -m teach2drive_adapter.cache_tfpp_ensemble_calibration \
    --pdm-dual-root "${DATASET}/data" \
    --source-image-dir rgb --target-image-dir rgb_canonical \
    --source-lidar-dir lidar --target-lidar-dir lidar_canonical \
    --output-root "${cache}" --garage-root "${GARAGE}" --team-config "${MODELS}" \
    --checkpoint "${MODELS}/${model}.pth" --image-size 1024 512 --lidar-size 256 \
    --batch-size 16 --num-workers 6 --dtype float16 --log-every 20 \
    > "${RUN}/cache_${model}.log" 2>&1
  [[ -s "${cache}/source/metadata.json" && -s "${cache}/target/metadata.json" ]]
  touch "${cache}/CACHE_COMPLETE"
  status "cache complete model=${model} gpu=${gpu}"
}

cache_failed=0
cache_model 0 "${MODELS_IN_ORDER[0]}" & cache_p0=$!
cache_model 1 "${MODELS_IN_ORDER[1]}" & cache_p1=$!
cache_model 2 "${MODELS_IN_ORDER[2]}" & cache_p2=$!
wait "${cache_p0}" || cache_failed=1
wait "${cache_p1}" || cache_failed=1
wait "${cache_p2}" || cache_failed=1
if (( cache_failed )); then
  status "CACHE_FAILED; training was not started"
  exit 4
fi

create_tasks() {
  local index=0 variant model key task
  for variant in "${VARIANTS[@]}"; do
    for model in "${MODELS_IN_ORDER[@]}"; do
      key=$(printf '%02d_%s_%s' "${index}" "${variant}" "${model}")
      if [[ -e "${RUN}/train/${variant}/${model}/TRAIN_COMPLETE" ]]; then
        touch "${RUN}/tasks/done/${key}"
      elif ! compgen -G "${RUN}/tasks/*/${key}*" >/dev/null; then
        task="${RUN}/tasks/pending/${key}"
        printf 'variant=%s\nmodel=%s\n' "${variant}" "${model}" > "${task}"
      fi
      index=$((index + 1))
    done
  done
}

claim_task() {
  local gpu=$1 variant=$2
  (
    flock -x 9
    local pending key running
    pending=$(find "${RUN}/tasks/pending" -maxdepth 1 -type f \
      -name "*_${variant}_*" | sort | head -n 1)
    [[ -n "${pending}" ]] || exit 0
    key=$(basename "${pending}")
    running="${RUN}/tasks/running/${key}.gpu${gpu}"
    mv "${pending}" "${running}"
    printf '%s\n' "${running}"
  ) 9>"${RUN}/tasks/queue.lock"
}

run_training_task() {
  local gpu=$1 task=$2 variant model cache out common_args epochs
  # shellcheck disable=SC1090
  source "${task}"
  cache=${RUN}/cache/${model}
  out=${RUN}/train/${variant}/${model}
  epochs=${DEFAULT_EPOCHS}
  [[ "${variant}" != pre_post ]] || epochs=${PRE_POST_EPOCHS}
  mkdir -p "${out}"
  common_args=(
    --source-cache "${cache}/source" --target-cache "${cache}/target"
    --out-dir "${out}" --garage-root "${GARAGE}" --team-config "${MODELS}"
    --checkpoint "${MODELS}/${model}.pth"
    --actual-pose 1.25,0,1.95,0,0,0 --canonical-pose=-1.5,0,2.0,0,0,0
    --actual-lidar-pose=0.2,0,2.35,0,0,-90
    --canonical-lidar-pose=0,0,2.5,0,0,-90
    --actual-fov 110 --canonical-fov 110
    --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5
    --speed-weight 0.2 --residual-weight 0.001
    --lr 2e-4 --weight-decay 1e-4 --batch-size 4 --num-workers 4
    --epochs "${epochs}" --early-stop-patience 3 --early-stop-min-delta 1e-6
    --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026
    --selection-metric policy_balanced --selection-checkpoint-weight 1.0
    --selection-speed-weight 1.0 --log-every-batches 100
  )
  status "train start variant=${variant} model=${model} gpu=${gpu}"
  if [[ "${variant}" == post_only ]]; then
    if ! CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
      -m teach2drive_adapter.train_ensemble_spatial_calibration \
      "${common_args[@]}" --hidden-channels 64 \
      > "${RUN}/train_${variant}_${model}.log" 2>&1; then
      return 1
    fi
  else
    if ! CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
      -m teach2drive_adapter.train_ensemble_pre_fusion_calibration \
      --variant "${variant}" --pdm-dual-root "${DATASET}/data" \
      --source-image-dir rgb --target-image-dir rgb_canonical \
      --source-lidar-dir lidar --target-lidar-dir lidar_canonical \
      "${common_args[@]}" --pre-hidden-dim 64 --post-hidden-channels 64 \
      --bias-weight 0.0 \
      > "${RUN}/train_${variant}_${model}.log" 2>&1; then
      return 1
    fi
  fi
  [[ -s "${out}/best_model.pt" && -s "${out}/history.json" ]]
  touch "${out}/TRAIN_COMPLETE"
  status "train complete variant=${variant} model=${model} gpu=${gpu}"
}

training_worker() {
  local gpu=$1 variant=$2 task key failures=0
  wait_for_gpu "${gpu}"
  while task=$(claim_task "${gpu}" "${variant}") && [[ -n "${task}" ]]; do
    key=$(basename "${task}")
    key=${key%.gpu${gpu}}
    if run_training_task "${gpu}" "${task}"; then
      mv "${task}" "${RUN}/tasks/done/${key}"
    else
      mv "${task}" "${RUN}/tasks/failed/${key}.gpu${gpu}"
      status "train failed task=${key} gpu=${gpu}"
      failures=$((failures + 1))
    fi
  done
  (( failures == 0 ))
}

create_tasks
worker_failed=0
for variant in "${VARIANTS[@]}"; do
  status "variant batch start variant=${variant} members=3 gpus=0,1,2"
  worker_pids=()
  for gpu in "${GPU_IDS[@]}"; do
    training_worker "${gpu}" "${variant}" &
    worker_pids+=("$!")
  done
  for worker_pid in "${worker_pids[@]}"; do
    wait "${worker_pid}" || worker_failed=1
  done
  if (( worker_failed )); then
    status "variant batch failed variant=${variant}; later variants were not started"
    break
  fi
  status "variant batch complete variant=${variant}"
done
if (( worker_failed )) || compgen -G "${RUN}/tasks/failed/*" >/dev/null; then
  status "TRAIN_FAILED; successful jobs were preserved and failed jobs were not marked complete"
  exit 5
fi

for variant in "${VARIANTS[@]}"; do
  for model in "${MODELS_IN_ORDER[@]}"; do
    [[ -s "${RUN}/train/${variant}/${model}/best_model.pt" ]]
    sha256sum "${RUN}/train/${variant}/${model}/best_model.pt"
  done
done > "${RUN}/adapter_sha256.txt"
touch "${RUN}/ALL_TRAIN_COMPLETE"
status "ALL_TRAIN_COMPLETE run=${RUN} variants=3 ensemble_members=3 (training only)"
