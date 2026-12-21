#!/usr/bin/env bash
set -euo pipefail

# Train one independent adapter stack for each released all_towns ensemble
# member. This script performs training only and never launches evaluation.
# Stages:
#   camera: shifted RGB + canonical LiDAR -> canonical teacher
#   lidar:  canonical RGB + shifted LiDAR -> canonical teacher
#   post:   shifted RGB + shifted LiDAR, frozen sensor adapters -> teacher

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
BASE_CACHE_RUN=${BASE_CACHE_RUN:-${ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
RUN_NAME=${RUN_NAME:-tesla_disentangled_sensor_feature_3h_v1_20260831}
RUN=${ROOT}/runs/${RUN_NAME}
REQUIRE_NO_EVALUATORS=${REQUIRE_NO_EVALUATORS:-1}
MEMBER_INDEXES_TEXT=${MEMBER_INDEXES:-"0 1 2"}
RESUME_INCOMPLETE=${RESUME_INCOMPLETE:-0}

MODELS_IN_ORDER=(model_0030_1 model_0030_0 model_0030_2)
GPU_IDS_TEXT=${GPU_IDS:-"0 1 2"}
read -r -a GPU_IDS <<< "${GPU_IDS_TEXT}"
[[ ${#GPU_IDS[@]} -eq 3 ]] || {
  echo "GPU_IDS must contain exactly three GPU ids in member order" >&2
  exit 2
}
STAGES_TEXT=${STAGES:-"camera lidar post"}
read -r -a STAGES_TO_RUN <<< "${STAGES_TEXT}"
read -r -a MEMBER_INDEXES_TO_RUN <<< "${MEMBER_INDEXES_TEXT}"

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"
}

if (( REQUIRE_NO_EVALUATORS )) && pgrep -f 'leaderboard_evaluator.py' >/dev/null; then
  echo 'Bench2Drive evaluator is still running; refusing to start training.' >&2
  echo 'Use the wait wrapper or set REQUIRE_NO_EVALUATORS=0 explicitly.' >&2
  exit 10
fi

for required in "${PY}" "${GARAGE}" "${DATASET}/data"; do
  [[ -e "${required}" ]] || { echo "missing required input: ${required}" >&2; exit 2; }
done
for model in "${MODELS_IN_ORDER[@]}"; do
  [[ -s "${MODELS}/${model}.pth" ]] || { echo "missing model: ${model}" >&2; exit 2; }
  [[ -s "${BASE_CACHE_RUN}/cache/${model}/target/fused.npy" ]] || {
    echo "missing canonical target cache for ${model}" >&2
    exit 2
  }
done
for index in "${MEMBER_INDEXES_TO_RUN[@]}"; do
  [[ "${index}" =~ ^[0-2]$ ]] || {
    echo "invalid member index: ${index}; require a subset of: 0 1 2" >&2
    exit 2
  }
done
for stage in "${STAGES_TO_RUN[@]}"; do
  case "${stage}" in
    camera|lidar|post|vehicle) ;;
    *) echo "invalid stage: ${stage}; require a subset of: camera lidar post vehicle" >&2; exit 2 ;;
  esac
done

mkdir -p "${RUN}/train" "${RUN}/logs"
exec > >(tee -a "${RUN}/supervisor.log") 2>&1
export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'mode=disentangled_sensor_feature_then_post\n'
  printf 'dataset=%s\n' "${DATASET}"
  printf 'base_cache_run=%s\n' "${BASE_CACHE_RUN}"
  printf 'ensemble_members=%s\n' "${MODELS_IN_ORDER[*]}"
  printf 'camera_stage=rgb+lidar_canonical\n'
  printf 'lidar_stage=rgb_canonical+lidar\n'
  printf 'post_stage=rgb+lidar\n'
  printf 'camera_condition=se3_ray_delta\n'
  printf 'lidar_condition=bev_density+occupancy+mount_se3\n'
  printf 'post_condition=feature_only\n'
  printf 'actual_camera_pose=1.25,0,1.95,0,0,0\n'
  printf 'canonical_camera_pose=-1.5,0,2.0,0,0,0\n'
  printf 'actual_lidar_pose=0.2,0,2.35,0,0,-90\n'
  printf 'canonical_lidar_pose=0,0,2.5,0,0,-90\n'
} > "${RUN}/pipeline_manifest.txt"

wait_for_gpu() {
  local gpu=$1 used
  while true; do
    used=$(nvidia-smi --id="${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if (( used < 2048 )); then
      return
    fi
    status "waiting gpu=${gpu} memory_used_mib=${used}"
    sleep 30
  done
}

run_member_stage() {
  local stage=$1 model=$2 gpu=$3
  local out="${RUN}/train/${stage}/${model}"
  local target_cache="${BASE_CACHE_RUN}/cache/${model}/target"
  local source_image source_lidar
  mkdir -p "${out}"
  if [[ -e "${out}/TRAIN_COMPLETE" ]]; then
    status "already complete stage=${stage} model=${model}"
    return
  fi
  case "${stage}" in
    camera)
      source_image=rgb
      source_lidar=lidar_canonical
      ;;
    lidar)
      source_image=rgb_canonical
      source_lidar=lidar
      ;;
    post)
      source_image=rgb
      source_lidar=lidar
      ;;
    vehicle)
      source_image=rgb
      source_lidar=lidar
      ;;
    *)
      echo "unknown stage: ${stage}" >&2
      return 2
      ;;
  esac
  local args=(
    --stage "${stage}"
    --pdm-dual-root "${DATASET}/data"
    --target-cache "${target_cache}"
    --out-dir "${out}"
    --garage-root "${GARAGE}"
    --team-config "${MODELS}"
    --checkpoint "${MODELS}/${model}.pth"
    --source-image-dir "${source_image}"
    --source-lidar-dir "${source_lidar}"
    --target-image-dir rgb_canonical
    --target-lidar-dir lidar_canonical
    --actual-pose 1.25,0,1.95,0,0,0
    --canonical-pose=-1.5,0,2.0,0,0,0
    --actual-lidar-pose=0.2,0,2.35,0,0,-90
    --canonical-lidar-pose=0,0,2.5,0,0,-90
    --sensor-hidden-channels 64
    --post-hidden-channels 64
    --feature-weight 1.0
    --cosine-weight 0.1
    --checkpoint-weight 0.5
    --speed-weight 0.2
    --residual-weight 0.001
    --lr 2e-4
    --weight-decay 1e-4
    --batch-size 4
    --num-workers 4
    --epochs 15
    --early-stop-patience 3
    --early-stop-min-delta 1e-6
    --grad-clip 5.0
    --split-mode episode
    --val-ratio 0.15
    --seed 2026
    --selection-metric policy
    --selection-checkpoint-weight 1.0
    --selection-speed-weight 1.0
    --log-every-batches 100
  )
  if [[ "${stage}" == post ]]; then
    args+=(
      --camera-adapter-checkpoint "${RUN}/train/camera/${model}/best_model.pt"
      --lidar-adapter-checkpoint "${RUN}/train/lidar/${model}/best_model.pt"
    )
  fi
  if [[ "${stage}" == vehicle ]]; then
    args+=(
      --camera-adapter-checkpoint "${RUN}/train/camera/${model}/best_model.pt"
      --lidar-adapter-checkpoint "${RUN}/train/lidar/${model}/best_model.pt"
      --post-adapter-checkpoint "${RUN}/train/post/${model}/best_model.pt"
      --feature-weight 0.1
      --cosine-weight 0.05
      --checkpoint-weight 1.0
      --speed-weight 0.5
      --residual-weight 0.005
    )
  fi
  if (( RESUME_INCOMPLETE )) && [[ -s "${out}/best_model.pt" && -s "${out}/history.json" ]]; then
    args+=(--resume-adapter-checkpoint "${out}/best_model.pt")
    status "warm resume stage=${stage} model=${model} checkpoint=${out}/best_model.pt"
  fi
  wait_for_gpu "${gpu}"
  status "start stage=${stage} model=${model} gpu=${gpu}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
    -m teach2drive_adapter.train_disentangled_sensor_feature_vehicle_adapter \
    "${args[@]}" >> "${RUN}/logs/${stage}_${model}.log" 2>&1
  [[ -s "${out}/best_model.pt" && -s "${out}/history.json" ]]
  touch "${out}/TRAIN_COMPLETE"
  status "complete stage=${stage} model=${model} gpu=${gpu}"
}

run_member_pipeline() {
  local index=$1
  local model=${MODELS_IN_ORDER[index]}
  local gpu=${GPU_IDS[index]}
  local stage
  status "member pipeline start index=${index} model=${model} gpu=${gpu}"
  for stage in "${STAGES_TO_RUN[@]}"; do
    run_member_stage "${stage}" "${model}" "${gpu}"
  done
  status "member pipeline complete index=${index} model=${model} gpu=${gpu}"
}

pids=()
for index in "${MEMBER_INDEXES_TO_RUN[@]}"; do
  run_member_pipeline "${index}" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "${pid}" || failed=1
done
if (( failed )); then
  status "member pipeline failed indexes=${MEMBER_INDEXES_TEXT}; preserving completed stages"
  exit 4
fi

all_complete=1
for model in "${MODELS_IN_ORDER[@]}"; do
  [[ -e "${RUN}/train/post/${model}/TRAIN_COMPLETE" ]] || all_complete=0
done
if (( all_complete )); then
  for model in "${MODELS_IN_ORDER[@]}"; do
    sha256sum "${RUN}/train/post/${model}/best_model.pt"
  done > "${RUN}/final_adapter_sha256.txt"
  touch "${RUN}/ALL_TRAIN_COMPLETE"
  status "ALL_TRAIN_COMPLETE run=${RUN} ensemble_members=3"
else
  status "requested stages complete stages=${STAGES_TEXT} indexes=${MEMBER_INDEXES_TEXT}; full post stack is not complete"
fi

vehicle_complete=1
for model in "${MODELS_IN_ORDER[@]}"; do
  [[ -e "${RUN}/train/vehicle/${model}/TRAIN_COMPLETE" ]] || vehicle_complete=0
done
if (( vehicle_complete )); then
  for model in "${MODELS_IN_ORDER[@]}"; do
    sha256sum "${RUN}/train/vehicle/${model}/best_model.pt"
  done > "${RUN}/final_vehicle_adapter_sha256.txt"
  touch "${RUN}/VEHICLE_TRAIN_COMPLETE"
  status "VEHICLE_TRAIN_COMPLETE run=${RUN} ensemble_members=3"
fi
