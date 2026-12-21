#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TRAIN_RUN=${TRAIN_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
VEHICLE_EVAL_RUN=${VEHICLE_EVAL_RUN:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_disentangled_sensor_post_vehicle_220_gist_2gpu_20260902}
LINCOLN_RUN=${LINCOLN_RUN:-${ROOT}/runs/eval_bench2drive_tfv5_lincoln_disentangled_sensor_post_220_gist_2gpu_20260902}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
WORKER=${CODE}/scripts/run_tesla_se3_placement_b2d220_worker_gist_paper.sh
GPU=${GPU:-2}
PORT=$((42000 + GPU * 100))
TM_PORT=$((62000 + GPU * 100))
GPU_RESERVATIONS=${TRAIN_RUN}/gpu_reservations
POLL_SEC=${POLL_SEC:-20}

mkdir -p "${LINCOLN_RUN}/logs" "${GPU_RESERVATIONS}"
exec 9>"${LINCOLN_RUN}/third_worker_scheduler.lock"
flock -n 9 || { echo 'Lincoln third-worker scheduler is already active'; exit 0; }
date --iso-8601=seconds > "${LINCOLN_RUN}/THIRD_WORKER_SCHEDULER_STARTED"

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" \
    | tee -a "${LINCOLN_RUN}/third_worker_scheduler.log"
}

pid_alive() {
  local pid=${1:-}
  [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null
}

valid_routes() {
  local run=$1 count=0 file
  for file in "${run}"/queue/done/*.done; do
    [[ -e "${file}" ]] || continue
    grep -qx 'result=valid' "${file}" && count=$((count + 1))
  done
  printf '%d\n' "${count}"
}

release_dead_reservation() {
  local lock=${GPU_RESERVATIONS}/gpu${GPU}.lock owner
  [[ -e "${lock}" ]] || return 0
  owner=$(sed -n '1p' "${lock}" 2>/dev/null || true)
  pid_alive "${owner}" || rm -f "${lock}"
}

reserve_gpu() {
  local lock=${GPU_RESERVATIONS}/gpu${GPU}.lock used
  [[ ! -e "${lock}" ]] || return 1
  used=$(nvidia-smi --id="${GPU}" --query-gpu=memory.used \
    --format=csv,noheader,nounits | tr -d ' ')
  (( used < 1500 )) || return 1
  (set -o noclobber; printf '%s\n' "$$" > "${lock}") 2>/dev/null
}

status 'WAIT current Tesla Vehicle evaluation valid=220/220 before adding Lincoln worker 3/3'
while (( $(valid_routes "${VEHICLE_EVAL_RUN}") < 220 )); do
  sleep "${POLL_SEC}"
done
touch "${VEHICLE_EVAL_RUN}/ALL_EVAL_COMPLETE"
status "READY Tesla Vehicle evaluation complete; waiting GPU=${GPU}"

printf '%s\n' \
  'workers_initial=2' \
  'workers_after_vehicle_eval=3' \
  "extra_worker_gpu=${GPU}" \
  'vehicle=vehicle.lincoln.mkz_2020' \
  'adapter=disentangled_camera_lidar_plus_post' \
  > "${LINCOLN_RUN}/DYNAMIC_WORKERS.txt"

attempt=0
while (( $(valid_routes "${LINCOLN_RUN}") < 220 )); do
  release_dead_reservation
  if ! reserve_gpu; then
    sleep "${POLL_SEC}"
    continue
  fi
  attempt=$((attempt + 1))
  nohup env \
    TRAIN_RUN="${TRAIN_RUN}" PANEL_DIR="${PANEL_DIR}" RUN_DIR="${LINCOLN_RUN}" \
    EXPECTED_TASKS=220 MAX_INFRA_RETRIES=2 ROUTE_TIMEOUT_SEC=7200 \
    PAPER_EVAL_MODE=1 CARLA_SERVER_ARGS=' ' CARLA_STARTUP_SLEEP=60 \
    EGO_VEHICLE_MODEL=vehicle.lincoln.mkz_2020 DISENTANGLED_STAGE=post \
    bash "${WORKER}" disentangled "${GPU}" "${PORT}" "${TM_PORT}" \
    > "${LINCOLN_RUN}/logs/third_worker_gpu${GPU}.attempt${attempt}.log" 2>&1 < /dev/null &
  worker_pid=$!
  printf '%s\n' "${worker_pid}" > "${LINCOLN_RUN}/third_worker.pid"
  printf '%s\n' "${worker_pid}" > "${GPU_RESERVATIONS}/gpu${GPU}.lock"
  status "LAUNCH Lincoln worker=3/3 gpu=${GPU} pid=${worker_pid} attempt=${attempt} valid=$(valid_routes "${LINCOLN_RUN}")/220"
  while pid_alive "${worker_pid}"; do
    sleep "${POLL_SEC}"
  done
  lock=${GPU_RESERVATIONS}/gpu${GPU}.lock
  [[ $(sed -n '1p' "${lock}" 2>/dev/null || true) == "${worker_pid}" ]] && rm -f "${lock}"
  (( $(valid_routes "${LINCOLN_RUN}") >= 220 )) || status 'RETRY third worker exited before evaluation completion'
done

touch "${LINCOLN_RUN}/ALL_EVAL_COMPLETE"
status 'COMPLETE Lincoln Sensor+Post B2D valid=220/220 workers=3'
