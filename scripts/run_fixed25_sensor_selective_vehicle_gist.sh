#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
CANONICAL_RUN=${CANONICAL_RUN:-${ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
RUN_NAME=${RUN_NAME:-tesla_fixed25_sensor_selective_vehicle_3h_v1_gist_20260906}
RUN=${ROOT}/runs/${RUN_NAME}
MODELS_IN_ORDER=(model_0030_1 model_0030_0 model_0030_2)

mkdir -p "${RUN}/logs" "${RUN}/train" "${RUN}/cache"
echo $$ > "${RUN}/PIPELINE.pid"
trap 'rm -f "${RUN}/PIPELINE.pid"' EXIT
exec > >(tee -a "${RUN}/pipeline.log") 2>&1
export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

for required in "${PY}" "${GARAGE}" "${DATASET}/data"; do
  [[ -e "${required}" ]] || { status "missing prerequisite=${required}"; exit 2; }
done
for model in "${MODELS_IN_ORDER[@]}"; do
  [[ -s "${MODELS}/${model}.pth" ]] || { status "missing model=${model}"; exit 2; }
  for cache_file in fused.npy checkpoint.npy speed_logits.npy metadata.json; do
    [[ -s "${CANONICAL_RUN}/cache/${model}/target/${cache_file}" ]] || {
      status "missing canonical cache model=${model} file=${cache_file}"
      exit 2
    }
  done
done

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'architecture=fixed25_disentangled_sensor_then_single_selective_vehicle\n'
  printf 'dataset=%s\n' "${DATASET}"
  printf 'sensor_epochs=40_fixed\n'
  printf 'sensor_early_stop=disabled\n'
  printf 'sensor_checkpoint_selection=best_validation_policy_across_all_40_epochs\n'
  printf 'sensor_stages=camera,lidar\n'
  printf 'post_adapter=disabled\n'
  printf 'vehicle_adapter=single_after_3member_ensemble\n'
  printf 'vehicle_teacher=agreement_filtered_tesla_expert\n'
  printf 'vehicle_epochs=80_fixed\n'
  printf 'vehicle_early_stop=disabled\n'
  printf 'vehicle_epoch_basis=prior_selection_best_at_epoch_78_of_80\n'
  printf 'gpus=0,1,2,3\n'
} > "${RUN}/pipeline_manifest.txt"

history_length() {
  "${PY}" - "$1" <<'PY'
import json, sys
print(len(json.load(open(sys.argv[1], encoding="utf-8"))))
PY
}

run_sensor_stage() {
  local stage=$1 model=$2 gpu=$3
  local output=${RUN}/train/${stage}/${model}
  local source_image source_lidar
  mkdir -p "${output}"
  if [[ -e "${output}/TRAIN_COMPLETE" ]] && \
     [[ -s "${output}/best_model.pt" ]] && \
     [[ -s "${output}/history.json" ]] && \
     [[ "$(history_length "${output}/history.json")" == 40 ]]; then
    status "sensor already complete stage=${stage} model=${model} epochs=$(history_length "${output}/history.json")"
    return
  fi
  case "${stage}" in
    camera) source_image=rgb; source_lidar=lidar_canonical ;;
    lidar) source_image=rgb_canonical; source_lidar=lidar ;;
    *) status "invalid sensor stage=${stage}"; return 2 ;;
  esac
  status "sensor start stage=${stage} model=${model} gpu=${gpu} epochs=40 fixed"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
    -m teach2drive_adapter.train_disentangled_sensor_feature_adapter \
    --stage "${stage}" \
    --pdm-dual-root "${DATASET}/data" \
    --target-cache "${CANONICAL_RUN}/cache/${model}/target" \
    --out-dir "${output}" \
    --garage-root "${GARAGE}" \
    --team-config "${MODELS}" \
    --checkpoint "${MODELS}/${model}.pth" \
    --source-image-dir "${source_image}" \
    --source-lidar-dir "${source_lidar}" \
    --target-image-dir rgb_canonical \
    --target-lidar-dir lidar_canonical \
    --actual-pose 1.25,0,1.95,0,0,0 \
    --canonical-pose=-1.5,0,2.0,0,0,0 \
    --actual-lidar-pose=0.2,0,2.35,0,0,-90 \
    --canonical-lidar-pose=0,0,2.5,0,0,-90 \
    --sensor-hidden-channels 64 --post-hidden-channels 64 \
    --feature-weight 1.0 --cosine-weight 0.1 \
    --checkpoint-weight 0.5 --speed-weight 0.2 --residual-weight 0.001 \
    --lr 2e-4 --weight-decay 1e-4 \
    --batch-size 4 --num-workers 4 \
    --epochs 40 --early-stop-patience 1000000 --early-stop-min-delta 1e-6 \
    --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026 \
    --selection-metric policy --selection-checkpoint-weight 1.0 \
    --selection-speed-weight 1.0 --log-every-batches 100 \
    > "${RUN}/logs/${stage}_${model}.log" 2>&1
  [[ -s "${output}/best_model.pt" && -s "${output}/history.json" ]]
  [[ "$(history_length "${output}/history.json")" == 40 ]] || {
    status "epoch count mismatch stage=${stage} model=${model}"
    return 5
  }
  touch "${output}/TRAIN_COMPLETE"
  status "sensor complete stage=${stage} model=${model} gpu=${gpu} epochs=40"
}

# Four jobs run at once without sharing a GPU; the remaining model_0030_2
# camera/LiDAR jobs start as soon as GPU 0/1 become free.
gpu0_queue() { run_sensor_stage camera model_0030_1 0; run_sensor_stage camera model_0030_2 0; }
gpu1_queue() { run_sensor_stage lidar  model_0030_1 1; run_sensor_stage lidar  model_0030_2 1; }
gpu2_queue() { run_sensor_stage camera model_0030_0 2; }
gpu3_queue() { run_sensor_stage lidar  model_0030_0 3; }

status "sensor phase start four_gpu_parallel"
gpu0_queue & p0=$!
gpu1_queue & p1=$!
gpu2_queue & p2=$!
gpu3_queue & p3=$!
failed=0
for pid in "${p0}" "${p1}" "${p2}" "${p3}"; do wait "${pid}" || failed=1; done
(( failed == 0 )) || { status "sensor phase failed"; exit 4; }

for model in "${MODELS_IN_ORDER[@]}"; do
  "${PY}" "${CODE}/scripts/compose_disentangled_sensor_only_checkpoint.py" \
    --camera "${RUN}/train/camera/${model}/best_model.pt" \
    --lidar "${RUN}/train/lidar/${model}/best_model.pt" \
    --output "${RUN}/train/sensor_only/${model}/best_model.pt"
done
touch "${RUN}/SENSOR_ONLY_CHECKPOINTS_COMPLETE"
status "sensor phase complete all_members=3"

cache_member() {
  local model=$1
  local gpu=$2
  local output=${RUN}/cache/${model}
  mkdir -p "${output}"
  if [[ -e "${output}/CACHE_COMPLETE" && -s "${output}/checkpoint.npy" ]]; then
    status "policy cache already complete model=${model}"
    return
  fi
  status "policy cache start model=${model} gpu=${gpu} post=off"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
    -m teach2drive_adapter.cache_disentangled_ensemble_member_policy \
    --pdm-dual-root "${DATASET}/data" \
    --output "${output}" \
    --garage-root "${GARAGE}" \
    --team-config "${MODELS}" \
    --checkpoint "${MODELS}/${model}.pth" \
    --camera-adapter-checkpoint "${RUN}/train/camera/${model}/best_model.pt" \
    --lidar-adapter-checkpoint "${RUN}/train/lidar/${model}/best_model.pt" \
    --batch-size 4 --num-workers 4 --log-every 100 \
    > "${RUN}/logs/cache_${model}.log" 2>&1
  [[ -e "${output}/CACHE_COMPLETE" && -s "${output}/checkpoint.npy" ]]
  status "policy cache complete model=${model} gpu=${gpu}"
}

status "policy cache phase start three_gpu_parallel"
cache_member model_0030_1 0 & c0=$!
cache_member model_0030_0 1 & c1=$!
cache_member model_0030_2 2 & c2=$!
failed=0
for pid in "${c0}" "${c1}" "${c2}"; do wait "${pid}" || failed=1; done
(( failed == 0 )) || { status "policy cache phase failed"; exit 4; }

vehicle_output=${RUN}/train/selective_vehicle
if [[ -e "${vehicle_output}/TRAIN_COMPLETE" ]] && \
   [[ -s "${vehicle_output}/best_model.pt" ]] && \
   [[ -s "${vehicle_output}/history.json" ]] && \
   [[ "$(history_length "${vehicle_output}/history.json")" == 80 ]]; then
  status "selective vehicle already complete epochs=80"
else
  status "selective vehicle start gpu=0 upstream=fixed25_sensor_only epochs=80 fixed"
  CUDA_VISIBLE_DEVICES=0 "${PY}" -u \
    -m teach2drive_adapter.train_ensemble_expert_trajectory_vehicle_adapter \
    --member-cache "${RUN}/cache/model_0030_1" \
    --member-cache "${RUN}/cache/model_0030_0" \
    --member-cache "${RUN}/cache/model_0030_2" \
    --canonical-cache "${CANONICAL_RUN}/cache/model_0030_1/target" \
    --canonical-cache "${CANONICAL_RUN}/cache/model_0030_0/target" \
    --canonical-cache "${CANONICAL_RUN}/cache/model_0030_2/target" \
    --pdm-dual-root "${DATASET}/data" \
    --output "${vehicle_output}" \
    --upstream sensor_only --teacher-mode agreement_filtered \
    --steer-threshold 0.15 --throttle-threshold 0.25 \
    --maximum-route-error 2.5 \
    --batch-size 1024 --num-workers 4 --epochs 80 --patience 1000000 \
    > "${RUN}/logs/train_selective_vehicle.log" 2>&1
fi

[[ -s "${vehicle_output}/best_model.pt" && -e "${vehicle_output}/TRAIN_COMPLETE" ]]
[[ "$(history_length "${vehicle_output}/history.json")" == 80 ]] || {
  status "vehicle epoch count mismatch"
  exit 5
}
sha256sum "${vehicle_output}/best_model.pt" > "${RUN}/final_selective_vehicle_sha256.txt"
touch "${RUN}/ALL_TRAIN_COMPLETE"
status "ALL_TRAIN_COMPLETE fixed25_sensor_plus_selective_vehicle"
