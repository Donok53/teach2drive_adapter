#!/usr/bin/env bash
set -euo pipefail

# Direct target-domain TFv5 baseline. This is not an adapter: every TFv5
# parameter is optimized using Tesla + shifted RGB/LiDAR data.  It follows the
# upstream two-stage, four-A100 recipe and starts only after the adapter
# placement ablation has completed.

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE_SOURCE=${GARAGE_SOURCE:-/home/jovyan/teach2drive/workspace/carla_garage}
GARAGE_CLEAN=${GARAGE_CLEAN:-/home/jovyan/teach2drive/workspace/carla_garage_tfv5_clean_20260830}
CARLA_PYTHON_ROOT=${CARLA_PYTHON_ROOT:-/home/jovyan/teach2drive/workspace/carla_python_0915_py310}
PY_ROOT=${PY_ROOT:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8}
PY=${PY:-${PY_ROOT}/bin/python}
TORCHRUN=${TORCHRUN:-${PY_ROOT}/bin/torchrun}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
RUN_NAME=${RUN_NAME:-tfv5_tesla_shifted_scenario_balanced_3h_4gpu_v1_20260830}
RUN=${ROOT}/runs/${RUN_NAME}
GPU_IDS=${GPU_IDS:-0,1,2,3}
NPROC=${NPROC:-4}
EXPECTED_ROUTES=${EXPECTED_ROUTES:-421}
EPOCHS=${EPOCHS:-31}
BATCH_SIZE=${BATCH_SIZE:-16}
CPU_CORES=${CPU_CORES:-32}

mkdir -p "${RUN}"
exec > >(tee -a "${RUN}/supervisor.log") 2>&1
status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

for required in "${PY}" "${TORCHRUN}" "${GARAGE_SOURCE}/.git" \
  "${CARLA_PYTHON_ROOT}/carla/__init__.py" \
  "${DATASET}/data" "${DATASET}/selection_manifest.tsv" \
  "${CODE}/scripts/prepare_tfv5_training_view.py"; do
  [[ -e "${required}" ]] || { echo "missing required input: ${required}" >&2; exit 2; }
done
if [[ "${NPROC}" -ne 4 || "${GPU_IDS}" != "0,1,2,3" ]]; then
  echo "this official-comparison launcher requires GPU_IDS=0,1,2,3 and NPROC=4" >&2
  exit 2
fi

if [[ ! -e "${GARAGE_CLEAN}/.git" ]]; then
  garage_commit=$(git -C "${GARAGE_SOURCE}" rev-parse HEAD)
  status "creating clean CARLA Garage worktree commit=${garage_commit}"
  git -C "${GARAGE_SOURCE}" worktree add --detach "${GARAGE_CLEAN}" "${garage_commit}"
fi
garage_commit=$(git -C "${GARAGE_CLEAN}" rev-parse HEAD)
if [[ -n "$(git -C "${GARAGE_CLEAN}" status --porcelain --untracked-files=no)" ]]; then
  echo "clean CARLA Garage worktree has tracked modifications" >&2
  exit 3
fi

"${PY}" "${CODE}/scripts/prepare_tfv5_training_view.py" \
  --dataset-root "${DATASET}" --output-root "${RUN}/dataset_view" \
  --expected-routes "${EXPECTED_ROUTES}" > "${RUN}/prepare_view.log"

free_gib=$(df -BG --output=avail "${ROOT}" | tail -n 1 | tr -dc '0-9')
if (( free_gib < 80 )); then
  echo "insufficient free space: ${free_gib}GiB < 80GiB" >&2
  exit 4
fi

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'run_name=%s\nsource_dataset=%s\n' "${RUN_NAME}" "${DATASET}"
  printf 'garage_commit=%s\n' "${garage_commit}"
  printf 'carla_python=0.9.15 cp310 (isolated target directory)\n'
  printf 'vehicle=vehicle.tesla.model3\ncamera_stream=rgb (shifted)\nlidar_stream=lidar (shifted)\n'
  printf 'recipe=upstream_two_stage\nstage1_epochs=%s\nstage2_epochs=%s\n' "${EPOCHS}" "${EPOCHS}"
  printf 'gpu_ids=%s\nworld_size=%s\nbatch_size_per_gpu=%s\nglobal_batch_size=%s\n' \
    "${GPU_IDS}" "${NPROC}" "${BATCH_SIZE}" "$((BATCH_SIZE * NPROC))"
  printf 'initialization=image_encoder ImageNet pretrained; remaining modules random\n'
  printf 'disk_cache=disabled (I/O-only setting; source corpus remains immutable)\n'
} > "${RUN}/pipeline_manifest.txt"

wait_for_gpus() {
  local gpu used ready
  while true; do
    ready=1
    for gpu in 0 1 2 3; do
      used=$(nvidia-smi --id="${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      if (( used >= 2048 )); then
        ready=0
        status "waiting for GPU${gpu} memory_used_mib=${used}"
      fi
    done
    (( ready )) && return
    sleep 30
  done
}

run_stage() {
  local stage=$1 controller=$2 load_file=${3:-}
  local id="tfv5_tesla_shifted_3h_${stage}"
  local out="${RUN}/${id}"
  if [[ -s "${out}/model_0030.pth" ]]; then
    status "${stage} already complete"
    return
  fi
  local args=(
    --id "${id}" --logdir "${RUN}" --root_dir "${RUN}/dataset_view"
    --use_disk_cache 0 --crop_image 1 --seed 0 --epochs "${EPOCHS}"
    --batch_size "${BATCH_SIZE}" --lr 3e-4 --setting all
    --use_controller_input_prediction "${controller}" --continue_epoch 0
    --cpu_cores "${CPU_CORES}" --num_repetitions 1
    --use_cosine_schedule 1 --cosine_t0 1
    --image_architecture regnety_032 --lidar_architecture regnety_032
  )
  [[ -n "${load_file}" ]] && args+=(--load_file "${load_file}")
  status "${stage} start gpus=${GPU_IDS} epochs=${EPOCHS} batch_per_gpu=${BATCH_SIZE}"
  wait_for_gpus
  (
    cd "${GARAGE_CLEAN}/team_code"
    export CUDA_VISIBLE_DEVICES="${GPU_IDS}" OMP_NUM_THREADS="${CPU_CORES}"
    export OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
    export PYTHONPATH="${CARLA_PYTHON_ROOT}:${GARAGE_CLEAN}/team_code:${PYTHONPATH:-}"
    "${TORCHRUN}" --nnodes=1 --nproc_per_node="${NPROC}" --max_restarts=0 \
      --rdzv_id="tfv5_${stage}_$$" --rdzv_backend=c10d train.py "${args[@]}"
  ) > "${RUN}/${stage}.log" 2>&1
  [[ -s "${out}/model_0030.pth" ]]
  touch "${out}/STAGE_COMPLETE"
  status "${stage} complete"
}

run_stage stage1 0
run_stage stage2 1 "${RUN}/tfv5_tesla_shifted_3h_stage1/model_0030.pth"
sha256sum \
  "${RUN}/tfv5_tesla_shifted_3h_stage1/model_0030.pth" \
  "${RUN}/tfv5_tesla_shifted_3h_stage2/model_0030.pth" \
  > "${RUN}/checkpoint_sha256.txt"
touch "${RUN}/ALL_TRAIN_COMPLETE"
status "ALL_TRAIN_COMPLETE direct TFv5 Tesla/shifted baseline (training only)"
