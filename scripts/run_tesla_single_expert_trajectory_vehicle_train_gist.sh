#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
CANONICAL_RUN=${CANONICAL_RUN:-${ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
RUN_NAME=${RUN_NAME:-tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
RUN=${ROOT}/runs/${RUN_NAME}
CACHE_RUN=${CACHE_RUN:-${RUN}}
GPU_IDS_TEXT=${GPU_IDS:-"0"}
USE_POST=${USE_POST:-0}
TEACHER_MODE=${TEACHER_MODE:-agreement_filtered}
read -r -a GPU_IDS <<< "${GPU_IDS_TEXT}"
(( ${#GPU_IDS[@]} == 1 || ${#GPU_IDS[@]} == 2 )) || {
  echo 'GPU_IDS must contain one or two ids' >&2
  exit 2
}

MODELS_IN_ORDER=(model_0030_1 model_0030_0 model_0030_2)
case "${TEACHER_MODE}" in
  agreement_filtered|all_expert) ;;
  *) echo "unsupported TEACHER_MODE=${TEACHER_MODE}" >&2; exit 2 ;;
esac

mkdir -p "${CACHE_RUN}/cache" "${RUN}/logs" "${RUN}/train"
exec > >(tee -a "${RUN}/supervisor.log") 2>&1
export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"
}

case "${USE_POST}" in
  0) UPSTREAM=sensor_only ;;
  1) UPSTREAM=sensor_post ;;
  *) echo "USE_POST must be 0 or 1, got ${USE_POST}" >&2; exit 2 ;;
esac

for required in "${PY}" "${DATASET}/data"; do
  [[ -e "${required}" ]] || { echo "missing input: ${required}" >&2; exit 2; }
done
for model in "${MODELS_IN_ORDER[@]}"; do
  [[ -s "${MODELS}/${model}.pth" ]] || { echo "missing TFv5 member ${model}" >&2; exit 2; }
  [[ -s "${SENSOR_RUN}/train/camera/${model}/best_model.pt" ]] || exit 2
  [[ -s "${SENSOR_RUN}/train/lidar/${model}/best_model.pt" ]] || exit 2
  if [[ "${USE_POST}" == 1 ]]; then
    [[ -s "${SENSOR_RUN}/train/post/${model}/best_model.pt" ]] || {
      echo "missing Post adapter for ${model}" >&2
      exit 2
    }
  fi
  [[ -s "${CANONICAL_RUN}/cache/${model}/target/checkpoint.npy" ]] || exit 2
done

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'architecture=single_adapter_after_three_member_ensemble\n'
  printf 'upstream=%s\n' "${UPSTREAM}"
  printf 'post_adapter=%s\n' "$([[ "${USE_POST}" == 1 ]] && printf enabled || printf disabled)"
  printf 'teacher_mode=%s\n' "${TEACHER_MODE}"
  if [[ "${TEACHER_MODE}" == all_expert ]]; then
    printf 'teacher=all_valid_tesla_expert_route_and_target_speed\n'
    printf 'canonical_tfpp_role=diagnostics_only\n'
    printf 'nonagreement_behavior=not_applicable\n'
  else
    printf 'teacher=tesla_expert_route_and_target_speed_on_canonical_tfpp_agreement\n'
    printf 'canonical_tfpp_role=agreement_filter_only\n'
    printf 'nonagreement_behavior=identity\n'
  fi
  printf 'cache_run=%s\n' "${CACHE_RUN}"
  printf 'ensemble_members=%s\n' "${MODELS_IN_ORDER[*]}"
  printf 'gpus=%s\n' "${GPU_IDS_TEXT}"
} > "${RUN}/pipeline_manifest.txt"

cache_member() {
  local index=$1 gpu=$2 model
  model=${MODELS_IN_ORDER[index]}
  local output=${CACHE_RUN}/cache/${model}
  if [[ -e "${output}/CACHE_COMPLETE" ]]; then
    status "cache already complete model=${model}"
    return
  fi
  local post_args=()
  if [[ "${USE_POST}" == 1 ]]; then
    post_args+=(--use-post --post-adapter-checkpoint \
      "${SENSOR_RUN}/train/post/${model}/best_model.pt")
  fi
  status "cache start model=${model} gpu=${gpu} upstream=${UPSTREAM}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
    -m teach2drive_adapter.cache_disentangled_ensemble_member_policy \
    --pdm-dual-root "${DATASET}/data" \
    --output "${output}" \
    --garage-root "${GARAGE}" \
    --team-config "${MODELS}" \
    --checkpoint "${MODELS}/${model}.pth" \
    --camera-adapter-checkpoint "${SENSOR_RUN}/train/camera/${model}/best_model.pt" \
    --lidar-adapter-checkpoint "${SENSOR_RUN}/train/lidar/${model}/best_model.pt" \
    "${post_args[@]}" \
    --batch-size 4 --num-workers 4 --log-every 100 \
    > "${RUN}/logs/cache_${model}.log" 2>&1
  status "cache complete model=${model} gpu=${gpu}"
}

# With one GPU the three frozen members are cached sequentially.  Two GPUs are
# also supported for recovery/debug runs, but the scheduled production run
# deliberately leaves the other three GIST GPUs to Bench2Drive.
if (( ${#GPU_IDS[@]} == 1 )); then
  cache_member 0 "${GPU_IDS[0]}"
  cache_member 1 "${GPU_IDS[0]}"
  cache_member 2 "${GPU_IDS[0]}"
else
  cache_member 0 "${GPU_IDS[0]}" & pid0=$!
  cache_member 1 "${GPU_IDS[1]}" & pid1=$!
  cache_failed=0
  if wait "${pid0}"; then
    cache_member 2 "${GPU_IDS[0]}" & pid2=$!
  else
    cache_failed=1
    pid2=''
  fi
  wait "${pid1}" || cache_failed=1
  if [[ -n "${pid2}" ]]; then
    wait "${pid2}" || cache_failed=1
  fi
  if (( cache_failed )); then
    status 'cache phase failed; completed member caches are preserved for retry'
    exit 4
  fi
fi

if [[ -e "${RUN}/train/TRAIN_COMPLETE" ]]; then
  status 'single ensemble Vehicle adapter already complete'
  touch "${RUN}/ALL_TRAIN_COMPLETE"
  exit 0
fi

member_args=()
canonical_args=()
for model in "${MODELS_IN_ORDER[@]}"; do
  member_args+=(--member-cache "${CACHE_RUN}/cache/${model}")
  canonical_args+=(--canonical-cache "${CANONICAL_RUN}/cache/${model}/target")
done

status "train start gpu=${GPU_IDS[0]} model=single_after_ensemble"
CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" "${PY}" -u \
  -m teach2drive_adapter.train_ensemble_expert_trajectory_vehicle_adapter \
  "${member_args[@]}" "${canonical_args[@]}" \
  --pdm-dual-root "${DATASET}/data" \
  --output "${RUN}/train" \
  --upstream "${UPSTREAM}" \
  --teacher-mode "${TEACHER_MODE}" \
  --steer-threshold 0.15 \
  --throttle-threshold 0.25 \
  --maximum-route-error 2.5 \
  --batch-size 1024 --num-workers 4 \
  --epochs 80 --patience 10 \
  > "${RUN}/logs/train_single_vehicle.log" 2>&1

[[ -s "${RUN}/train/best_model.pt" && -e "${RUN}/train/TRAIN_COMPLETE" ]]
sha256sum "${RUN}/train/best_model.pt" > "${RUN}/final_adapter_sha256.txt"
touch "${RUN}/ALL_TRAIN_COMPLETE"
status "ALL_TRAIN_COMPLETE model=single_after_ensemble upstream=${UPSTREAM}"
