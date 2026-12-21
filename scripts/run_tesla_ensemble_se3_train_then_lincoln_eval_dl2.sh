#!/usr/bin/env bash
set -euo pipefail

# Train the final three-checkpoint SE(3) policy adapters on the legacy Tesla
# paired 3-hour dataset, then evaluate the resulting ensemble on a Tesla ego
# vehicle with the shifted-camera/canonical-LiDAR 20-mission protocol.

HOST_ROOT=${HOST_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
CODE_ROOT=${HOST_ROOT}/code
ADAPTER_ROOT=${CODE_ROOT}/teach2drive_adapter
DATA_ROOT=${HOST_ROOT}/data
TRAIN_IMAGE=${TRAIN_IMAGE:-teach2drive-adapter:dl2}

TRAIN_RUN=${TRAIN_RUN:-tesla_ensemble_spatial_se3_policy_v1_20260826}
EVAL_RUN=${EVAL_RUN:-eval_tesla_trained_ensemble_se3_on_tesla_20m_seed0_20260826}
HOST_RUN_ROOT=${DATA_ROOT}/runs/${TRAIN_RUN}
CONTAINER_RUN_ROOT=/data/dataset/byeongjae/runs/${TRAIN_RUN}

INDEX=/data/dataset/byeongjae/datasets/t2d_paired_shifted_3h_tfpp_exact_index.npz
EPISODE_ROOT=/data/dataset/byeongjae/datasets/t2d_paired_shifted_3h_tfpp_exact
TEACHER_VIEW_ROOT=/data/dataset/byeongjae/datasets/pdm_lite_tesla_paired_3h/data
GARAGE=/data/users/byeongjae/code/carla_garage
MODELS=/data/dataset/byeongjae/checkpoints/transfuserpp/pretrained_models/all_towns
RIG_JSON=/data/users/byeongjae/code/teach2drive_adapter/configs/tesla_shifted_camera_canonical_lidar.json

MODEL_1=model_0030_1
MODEL_0=model_0030_0
MODEL_2=model_0030_2

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "${HOST_RUN_ROOT}/supervisor.log"
}

host_path() {
  local path=$1
  printf '%s%s\n' "${DATA_ROOT}" "${path#/data/dataset/byeongjae}"
}

for required in "${INDEX}" "${EPISODE_ROOT}" "${TEACHER_VIEW_ROOT}" "${MODELS}/${MODEL_1}.pth" \
  "${MODELS}/${MODEL_0}.pth" "${MODELS}/${MODEL_2}.pth"; do
  if [[ ! -e "$(host_path "${required}")" ]]; then
    printf 'missing required input: %s\n' "$(host_path "${required}")" >&2
    exit 2
  fi
done
[[ -s "${ADAPTER_ROOT}/configs/tesla_shifted_camera_canonical_lidar.json" ]]

if [[ -e "${HOST_RUN_ROOT}/PIPELINE_COMPLETE" ]]; then
  echo "pipeline already complete: ${HOST_RUN_ROOT}"
  exit 0
fi
mkdir -p "${HOST_RUN_ROOT}/cache" "${HOST_RUN_ROOT}/train"

cat > "${HOST_RUN_ROOT}/pipeline_manifest.txt" <<EOF
created_at=$(date --iso-8601=seconds)
train_run=${TRAIN_RUN}
eval_run=${EVAL_RUN}
student_index=${INDEX}
student_episode_root=${EPISODE_ROOT}
teacher_view_root=${TEACHER_VIEW_ROOT}
teacher_view_dirname=rgb_canonical
models=${MODEL_1},${MODEL_0},${MODEL_2}
actual_pose=1.25,0,1.95,0,0,0
canonical_pose=-1.5,0,2.0,0,0,0
evaluation_vehicle=vehicle.tesla.model3
evaluation_seed=0
evaluation_missions=20
EOF

run_train_container() {
  local gpu=$1
  shift
  docker run --rm --gpus "device=${gpu}" --shm-size=16g \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e PYTHONUNBUFFERED=1 \
    -e PYTHONPATH=/data/users/byeongjae/code/teach2drive_adapter \
    -v "${CODE_ROOT}:/data/users/byeongjae/code" \
    -v "${DATA_ROOT}:/data/dataset/byeongjae" \
    -w /data/users/byeongjae/code/teach2drive_adapter \
    "${TRAIN_IMAGE}" "$@"
}

wait_for_training_gpus() {
  local used0 used1
  while true; do
    mapfile -t used < <(
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        | tr -d ' ' | head -n 2
    )
    used0=${used[0]:-999999}
    used1=${used[1]:-999999}
    if (( used0 < 1024 && used1 < 1024 )); then
      status "training GPUs available memory_used_mib=${used0},${used1}"
      return
    fi
    status "waiting for GPUs 0,1 memory_used_mib=${used0},${used1}"
    sleep 60
  done
}

smoke_cache() {
  local smoke=${CONTAINER_RUN_ROOT}/smoke/${MODEL_1}
  local host_smoke=${HOST_RUN_ROOT}/smoke/${MODEL_1}
  if [[ -e "${host_smoke}/SMOKE_COMPLETE" ]]; then
    status "Tesla TF++ cache smoke already complete"
    return
  fi
  # Create the marker parent on the host before Docker writes cache files.
  # Otherwise Docker creates it as root (0755) and the host supervisor cannot
  # write SMOKE_COMPLETE after a successful cache run.
  mkdir -p "${host_smoke}"
  status "Tesla TF++ cache smoke start"
  run_train_container 0 python -u -m teach2drive_adapter.cache_tfpp_ensemble_calibration \
    --index "${INDEX}" \
    --episode-root-override "${EPISODE_ROOT}" \
    --teacher-view-root "${TEACHER_VIEW_ROOT}" \
    --teacher-view-dirname rgb_canonical \
    --output-root "${smoke}" --garage-root "${GARAGE}" --team-config "${MODELS}" \
    --checkpoint "${MODELS}/${MODEL_1}.pth" \
    --image-size 1024 512 --lidar-size 256 --batch-size 2 --num-workers 2 \
    --max-samples 4 --dtype float16 --log-every 1 \
    > "${HOST_RUN_ROOT}/smoke_cache.log" 2>&1
  [[ -s "${host_smoke}/source/fused.npy" && -s "${host_smoke}/target/fused.npy" ]]
  touch "${host_smoke}/SMOKE_COMPLETE"
  status "Tesla TF++ cache smoke complete"
}

cache_and_train_model() {
  local gpu=$1
  local model=$2
  local cache=${CONTAINER_RUN_ROOT}/cache/${model}
  local out=${CONTAINER_RUN_ROOT}/train/${model}
  local host_cache=${HOST_RUN_ROOT}/cache/${model}
  local host_out=${HOST_RUN_ROOT}/train/${model}

  if [[ ! -e "${host_cache}/CACHE_COMPLETE" ]]; then
    # Keep the parent owned by the host supervisor so completion markers stay
    # writable even though the cache arrays themselves are produced by Docker.
    mkdir -p "${host_cache}"
    status "cache start model=${model} gpu=${gpu}"
    run_train_container "${gpu}" python -u -m teach2drive_adapter.cache_tfpp_ensemble_calibration \
      --index "${INDEX}" \
      --episode-root-override "${EPISODE_ROOT}" \
      --teacher-view-root "${TEACHER_VIEW_ROOT}" \
      --teacher-view-dirname rgb_canonical \
      --output-root "${cache}" \
      --garage-root "${GARAGE}" \
      --team-config "${MODELS}" \
      --checkpoint "${MODELS}/${model}.pth" \
      --image-size 1024 512 --lidar-size 256 \
      --batch-size 16 --num-workers 6 --dtype float16 --log-every 20 \
      > "${HOST_RUN_ROOT}/cache_${model}.log" 2>&1
    [[ -s "${host_cache}/source/metadata.json" && -s "${host_cache}/target/metadata.json" ]]
    touch "${host_cache}/CACHE_COMPLETE"
    status "cache complete model=${model}"
  else
    status "cache already complete model=${model}"
  fi

  if [[ ! -e "${host_out}/TRAIN_COMPLETE" ]]; then
    status "train start model=${model} gpu=${gpu}"
    mkdir -p "${host_out}"
    run_train_container "${gpu}" python -u -m teach2drive_adapter.train_ensemble_spatial_calibration \
      --source-cache "${cache}/source" --target-cache "${cache}/target" \
      --out-dir "${out}" --garage-root "${GARAGE}" --team-config "${MODELS}" \
      --checkpoint "${MODELS}/${model}.pth" \
      --actual-pose 1.25,0,1.95,0,0,0 \
      --canonical-pose=-1.5,0,2.0,0,0,0 \
      --actual-fov 110 --canonical-fov 110 --hidden-channels 64 \
      --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5 \
      --speed-weight 0.2 --residual-weight 0.001 \
      --lr 2e-4 --weight-decay 1e-4 \
      --batch-size 16 --num-workers 6 --epochs 15 \
      --early-stop-patience 3 --early-stop-min-delta 1e-6 --grad-clip 5.0 \
      --split-mode episode --val-ratio 0.15 --seed 2026 --log-every-batches 100 \
      > "${HOST_RUN_ROOT}/train_${model}.log" 2>&1
    [[ -s "${host_out}/best_model.pt" && -s "${host_out}/history.json" ]]
    touch "${host_out}/TRAIN_COMPLETE"
    status "train complete model=${model}"
  else
    status "train already complete model=${model}"
  fi
}

wait_for_training_gpus
smoke_cache

pipeline_failed=0
(
  cache_and_train_model 0 "${MODEL_1}"
  cache_and_train_model 0 "${MODEL_2}"
) & worker_gpu0_chain=$!
cache_and_train_model 1 "${MODEL_0}" & worker_gpu1=$!

wait "${worker_gpu0_chain}" || pipeline_failed=1
wait "${worker_gpu1}" || pipeline_failed=1
if [[ "${pipeline_failed}" != 0 ]]; then
  status "TRAIN_FAILED"
  exit 3
fi

for model in "${MODEL_1}" "${MODEL_0}" "${MODEL_2}"; do
  [[ -s "${HOST_RUN_ROOT}/train/${model}/best_model.pt" ]]
  [[ -e "${HOST_RUN_ROOT}/train/${model}/TRAIN_COMPLETE" ]]
done
touch "${HOST_RUN_ROOT}/ALL_TRAIN_COMPLETE"
status "all three Tesla-trained adapters complete; starting Tesla shifted-sensor evaluation"

ADAPTER_PATHS=${CONTAINER_RUN_ROOT}/train/${MODEL_1}/best_model.pt:${CONTAINER_RUN_ROOT}/train/${MODEL_0}/best_model.pt:${CONTAINER_RUN_ROOT}/train/${MODEL_2}/best_model.pt
env \
  GPU=1 CARLA_GRAPHICS_ADAPTER=0 PORT=2086 TM_PORT=8086 SEED=0 \
  RUN_NAME="${EVAL_RUN}" CHECKPOINT=/dev/null \
  AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_ensemble_spatial_calibration_sensor_rig_agent.py \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
  TFPP_SENSOR_RIG_JSON="${RIG_JSON}" TFPP_SENSOR_CAMERA=front TFPP_SENSOR_LIDAR=top \
  TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${ADAPTER_PATHS}" \
  TOTAL=20 MAX_ATTEMPTS=30 MISSION_INDICES= \
  RECORD_VIDEO=1 VIDEO_RECORD_INDICES=0,1,2,3,4 \
  DEBUG=0 MISSION_TIMEOUT_SEC=900 \
  bash "${ADAPTER_ROOT}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
  > "${HOST_RUN_ROOT}/evaluation_supervisor.log" 2>&1

touch "${HOST_RUN_ROOT}/PIPELINE_COMPLETE"
status "PIPELINE_COMPLETE evaluation_run=${EVAL_RUN}"
