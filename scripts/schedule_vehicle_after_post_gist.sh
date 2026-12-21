#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
RUN_NAME=${RUN_NAME:-tesla_disentangled_sensor_feature_3h_v1_20260831}
RUN=${ROOT}/runs/${RUN_NAME}
TRAINER=${CODE}/scripts/run_tesla_disentangled_vehicle_train_gist.sh
MODELS=(model_0030_1 model_0030_0 model_0030_2)
GPU_ORDER=(0 3 1 2)
POLL_SEC=${POLL_SEC:-20}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}

GPU_RESERVATIONS=${RUN}/gpu_reservations

mkdir -p "${RUN}/logs" "${RUN}/vehicle_scheduler" "${GPU_RESERVATIONS}"
date --iso-8601=seconds > "${RUN}/VEHICLE_PIPELINE_STARTED"

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" \
    | tee -a "${RUN}/logs/vehicle_scheduler.log"
}

pid_alive() {
  local pid=${1:-}
  [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null
}

release_dead_locks() {
  local lock pid
  for lock in "${GPU_RESERVATIONS}"/gpu*.lock; do
    [[ -e "${lock}" ]] || continue
    pid=$(sed -n '1p' "${lock}" 2>/dev/null || true)
    pid_alive "${pid}" || rm -f "${lock}"
  done
}

gpu_available() {
  local gpu=$1 used lock
  lock=${GPU_RESERVATIONS}/gpu${gpu}.lock
  [[ ! -e "${lock}" ]] || return 1
  used=$(nvidia-smi --id="${gpu}" --query-gpu=memory.used \
    --format=csv,noheader,nounits | tr -d ' ')
  (( used < 1500 ))
}

reserve_gpu() {
  local gpu=$1 lock=${GPU_RESERVATIONS}/gpu${gpu}.lock
  (set -o noclobber; printf '%s\n' "$$" > "${lock}") 2>/dev/null
}

launch_member() {
  local index=$1 gpu=$2 model=${MODELS[index]}
  local mapping=(0 1 2) attempt_file attempt pid
  mapping[index]=${gpu}
  attempt_file=${RUN}/vehicle_scheduler/${model}.attempt
  attempt=$(($(sed -n '1p' "${attempt_file}" 2>/dev/null || echo 0) + 1))
  printf '%d\n' "${attempt}" > "${attempt_file}"
  if (( attempt > MAX_ATTEMPTS )); then
    status "FAILED model=${model} attempts=$((attempt - 1))"
    touch "${RUN}/vehicle_scheduler/${model}.FAILED"
    return 1
  fi
  nohup env \
    STAGES=vehicle \
    MEMBER_INDEXES="${index}" \
    GPU_IDS="${mapping[*]}" \
    REQUIRE_NO_EVALUATORS=1 \
    RESUME_INCOMPLETE=1 \
    bash "${TRAINER}" \
    > "${RUN}/logs/vehicle_${model}.attempt${attempt}.launcher.log" 2>&1 < /dev/null &
  pid=$!
  printf '%s\n' "${pid}" > "${RUN}/vehicle_scheduler/${model}.pid"
  printf '%s\n' "${pid}" > "${GPU_RESERVATIONS}/gpu${gpu}.lock"
  printf '%s\n' "${gpu}" > "${RUN}/vehicle_scheduler/${model}.gpu"
  status "LAUNCH model=${model} index=${index} gpu=${gpu} pid=${pid} attempt=${attempt}"
}

while true; do
  release_dead_locks
  complete=0
  launched=0
  for index in 0 1 2; do
    model=${MODELS[index]}
    vehicle_dir=${RUN}/train/vehicle/${model}
    post_dir=${RUN}/train/post/${model}
    if [[ -e "${vehicle_dir}/TRAIN_COMPLETE" ]]; then
      complete=$((complete + 1))
      continue
    fi
    if [[ -e "${RUN}/vehicle_scheduler/${model}.FAILED" ]]; then
      continue
    fi
    [[ -e "${post_dir}/TRAIN_COMPLETE" && -s "${post_dir}/best_model.pt" ]] || continue
    member_pid=$(sed -n '1p' "${RUN}/vehicle_scheduler/${model}.pid" 2>/dev/null || true)
    pid_alive "${member_pid}" && continue
    for gpu in "${GPU_ORDER[@]}"; do
      if gpu_available "${gpu}" && reserve_gpu "${gpu}"; then
        launch_member "${index}" "${gpu}"
        launched=1
        break
      fi
    done
    (( launched == 0 )) || break
  done
  if (( complete == 3 )); then
    touch "${RUN}/VEHICLE_PIPELINE_COMPLETE"
    status 'COMPLETE vehicle ensemble members=3'
    exit 0
  fi
  if compgen -G "${RUN}/vehicle_scheduler/*.FAILED" >/dev/null; then
    failed_count=$(find "${RUN}/vehicle_scheduler" -maxdepth 1 -name '*.FAILED' | wc -l)
    if (( failed_count > 0 )); then
      status "BLOCKED failed_members=${failed_count}"
      exit 4
    fi
  fi
  sleep "${POLL_SEC}"
done
