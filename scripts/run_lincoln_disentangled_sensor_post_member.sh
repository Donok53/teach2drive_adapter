#!/usr/bin/env bash
set -euo pipefail

# Reproduce the original three-stage disentangled Sensor+Post training on the
# Lincoln paired corpus. Run exactly one TFv5 ensemble member per invocation.

MEMBER_INDEX=${1:?member index 0, 1, or 2 required}
GPU=${2:?physical GPU index required}

case "${MEMBER_INDEX}" in
  0) MODEL=model_0030_1 ;;
  1) MODEL=model_0030_0 ;;
  2) MODEL=model_0030_2 ;;
  *) echo "invalid member index: ${MEMBER_INDEX}" >&2; exit 2 ;;
esac

if [[ -d /media/aimlab/HDD00/users/byeongjae/workspace/teach2drive ]]; then
  BASE=${BASE:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
  ROOT=${ROOT:-${BASE}/data}
  CODE=${CODE:-${BASE}/code/teach2drive_adapter_tesla_helper_20260826}
  GARAGE=${GARAGE:-${BASE}/code/carla_garage}
  PY=${PY:-${ROOT}/runtime/tfv5_train_py310_torch230/bin/python}
else
  ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
  CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
  GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
  PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
fi

if [[ "${ROOT}" == /home/jovyan/dataset/byeongjae ]]; then
  MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
else
  MODELS=${MODELS:-${ROOT}/checkpoints/transfuserpp/pretrained_models/all_towns}
fi
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_lincoln_scenario_balanced_paired_rgb_lidar_3h_v1}
RUN_NAME=${RUN_NAME:-lincoln_disentangled_sensor_post_3h_v1_20260914}
RUN=${ROOT}/runs/${RUN_NAME}
CACHE=${RUN}/cache/${MODEL}
TRAIN=${RUN}/train

mkdir -p "${RUN}/logs" "${CACHE}" "${TRAIN}"
exec 9>"${RUN}/member_${MEMBER_INDEX}.lock"
flock -n 9 || { echo "member ${MEMBER_INDEX} is already active"; exit 0; }
exec > >(tee -a "${RUN}/logs/member_${MEMBER_INDEX}.log") 2>&1
export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

status() { printf '[%s] member=%s model=%s gpu=%s %s\n' "$(date --iso-8601=seconds)" "${MEMBER_INDEX}" "${MODEL}" "${GPU}" "$*"; }

for required in "${DATASET}/MERGE_COMPLETE" "${DATASET}/data" "${DATASET}/selection_manifest.tsv" \
  "${MODELS}/${MODEL}.pth" "${PY}" "${GARAGE}"; do
  [[ -e "${required}" ]] || { echo "missing required input: ${required}" >&2; exit 3; }
done

while pgrep -f 'leaderboard_evaluator.py' >/dev/null; do
  status "waiting for local Bench2Drive evaluator to finish"
  sleep 30
done
while true; do
  used=$(nvidia-smi --id="${GPU}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  (( used < 2048 )) && break
  status "waiting for GPU memory used_mib=${used}"
  sleep 30
done

if [[ ! -e "${CACHE}/CACHE_COMPLETE" ]]; then
  status "canonical teacher cache start"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u \
    -m teach2drive_adapter.cache_tfpp_ensemble_calibration \
    --pdm-dual-root "${DATASET}/data" \
    --source-image-dir rgb --target-image-dir rgb_canonical \
    --source-lidar-dir lidar --target-lidar-dir lidar_canonical \
    --output-root "${CACHE}" --garage-root "${GARAGE}" --team-config "${MODELS}" \
    --checkpoint "${MODELS}/${MODEL}.pth" --image-size 1024 512 --lidar-size 256 \
    --batch-size 16 --num-workers 6 --dtype float16 --log-every 20
  [[ -s "${CACHE}/source/metadata.json" && -s "${CACHE}/target/metadata.json" ]]
  touch "${CACHE}/CACHE_COMPLETE"
  status "canonical teacher cache complete"
fi

run_stage() {
  local stage=$1 source_image=$2 source_lidar=$3 out=${TRAIN}/$1/${MODEL}
  mkdir -p "${out}"
  if [[ -e "${out}/TRAIN_COMPLETE" ]]; then
    status "stage=${stage} already complete"
    return
  fi
  local args=(
    --stage "${stage}" --pdm-dual-root "${DATASET}/data"
    --target-cache "${CACHE}/target" --out-dir "${out}"
    --garage-root "${GARAGE}" --team-config "${MODELS}"
    --checkpoint "${MODELS}/${MODEL}.pth"
    --source-image-dir "${source_image}" --source-lidar-dir "${source_lidar}"
    --target-image-dir rgb_canonical --target-lidar-dir lidar_canonical
    --actual-pose 1.25,0,1.95,0,0,0 --canonical-pose=-1.5,0,2.0,0,0,0
    --actual-lidar-pose=0.2,0,2.35,0,0,-90
    --canonical-lidar-pose=0,0,2.5,0,0,-90
    --sensor-hidden-channels 64 --post-hidden-channels 64
    --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5
    --speed-weight 0.2 --residual-weight 0.001
    --lr 2e-4 --weight-decay 1e-4 --batch-size 4 --num-workers 4
    --epochs 15 --early-stop-patience 3 --early-stop-min-delta 1e-6
    --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026
    --selection-metric policy --selection-checkpoint-weight 1.0
    --selection-speed-weight 1.0 --log-every-batches 100
  )
  if [[ "${stage}" == post ]]; then
    args+=(
      --camera-adapter-checkpoint "${TRAIN}/camera/${MODEL}/best_model.pt"
      --lidar-adapter-checkpoint "${TRAIN}/lidar/${MODEL}/best_model.pt"
    )
  fi
  status "stage=${stage} start"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u \
    -m teach2drive_adapter.train_disentangled_sensor_feature_adapter "${args[@]}"
  [[ -s "${out}/best_model.pt" && -s "${out}/history.json" ]]
  touch "${out}/TRAIN_COMPLETE"
  status "stage=${stage} complete"
}

if [[ ! -e "${RUN}/pipeline_manifest.txt" ]]; then
  {
    printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'mode=lincoln_paired_disentangled_sensor_feature_then_post\n'
    printf 'dataset=%s\nvehicle=vehicle.lincoln.mkz_2020\n' "${DATASET}"
    printf 'source_camera=rgb\ntarget_camera=rgb_canonical\n'
    printf 'source_lidar=lidar\ntarget_lidar=lidar_canonical\n'
    printf 'stages=camera,lidar,post\ncanonical_teacher=member_specific_frozen_tfv5\n'
    printf 'reproduction_of=tesla_disentangled_sensor_feature_3h_v1_20260831\n'
    printf 'epochs=15\nearly_stop_patience=3\nbatch_size=4\nseed=2026\n'
    printf 'loss_weights=feature:1.0,cosine:0.1,checkpoint:0.5,speed:0.2,residual:0.001\n'
  } > "${RUN}/pipeline_manifest.txt"
fi

run_stage camera rgb lidar_canonical
run_stage lidar rgb_canonical lidar
run_stage post rgb lidar
sha256sum "${TRAIN}/post/${MODEL}/best_model.pt" > "${RUN}/member_${MEMBER_INDEX}_final.sha256"
date --iso-8601=seconds > "${RUN}/MEMBER_${MEMBER_INDEX}_COMPLETE"
status "all stages complete"
