#!/usr/bin/env bash
set -euo pipefail

WORKER=${1:?worker index required}
GPU=${2:?GPU index required}
PORT=${3:?CARLA port required}
TM_PORT=${4:?traffic-manager port required}

[[ "${WORKER}" =~ ^[0-3]$ ]] || { echo "worker must be 0..3" >&2; exit 2; }
[[ "${GPU}" =~ ^[0-3]$ ]] || { echo "GPU must be 0..3" >&2; exit 2; }

HOME_ROOT=${HOME_ROOT:-/home/jovyan}
DATA_ROOT=${DATA_ROOT:-${HOME_ROOT}/dataset/byeongjae}
CARLA_ROOT=${CARLA_ROOT:-${DATA_ROOT}/carla-simulator}
GARAGE_ROOT=${GARAGE_ROOT:-${HOME_ROOT}/teach2drive/workspace/carla_garage_vehicle_20260824}
ADAPTER_ROOT=${ADAPTER_ROOT:-${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TEAM_CONFIG=${TEAM_CONFIG:-${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
AGENT_PATH=${AGENT_PATH:-${ADAPTER_ROOT}/scripts/tfpp_ensemble_spatial_calibration_sensor_rig_agent.py}
ROUTE_ROOT=${ROUTE_ROOT:-${GARAGE_ROOT}/leaderboard/data/longest6_split}
RIG_JSON=${RIG_JSON-${ADAPTER_ROOT}/configs/tesla_shifted_camera_shifted_lidar.json}
EGO_VEHICLE_MODEL_NAME=${EGO_VEHICLE_MODEL_NAME:-vehicle.tesla.model3}
CONDITION_LABEL=${CONDITION_LABEL:-Tesla Model 3 + shifted front camera + shifted roof LiDAR + configured TFv5 adapters}
TRAIN_RUN=${TRAIN_RUN:-${DATA_ROOT}/runs/tesla_ensemble_spatial_se3_policy_v3_20260826}
ADAPTER_PATHS=${ADAPTER_PATHS-${TRAIN_RUN}/train/model_0030_1/best_model.pt:${TRAIN_RUN}/train/model_0030_0/best_model.pt:${TRAIN_RUN}/train/model_0030_2/best_model.pt}
DISENTANGLED_PATHS=${DISENTANGLED_PATHS-}
SINGLE_VEHICLE_CHECKPOINT=${SINGLE_VEHICLE_CHECKPOINT:-}
SINGLE_VEHICLE_EXPECTED_UPSTREAM=${SINGLE_VEHICLE_EXPECTED_UPSTREAM:-sensor_post}
RUN_DIR=${RUN_DIR:-${DATA_ROOT}/runs/eval_longest6_tesla_shifted_se3_gist_v1_20260827}
RESULT_DIR=${RUN_DIR}/results
LOG_DIR=${RUN_DIR}/logs
STATE_DIR=${RUN_DIR}/state
WORKER_LOG=${LOG_DIR}/worker${WORKER}_gpu${GPU}.log
RUNTIME_ROOT=${HOME_ROOT}/nvidia-runtime-575
NVIDIA_SHADER_CACHE_ROOT=${NVIDIA_SHADER_CACHE_ROOT:-${RUN_DIR}/nvidia_shader_cache_worker${WORKER}}
ROUTE_TIMEOUT_SEC=${ROUTE_TIMEOUT_SEC:-43200}
STALL_TIMEOUT_SEC=${STALL_TIMEOUT_SEC:-600}
MAX_TOTAL_ATTEMPTS=${MAX_TOTAL_ATTEMPTS:-1000}
ROUTE_RETRY_COOLDOWN_SEC=${ROUTE_RETRY_COOLDOWN_SEC:-120}
CARLA_QUALITY_LEVEL=${CARLA_QUALITY_LEVEL:-Low}
CARLA_STARTUP_SETTLE_SEC=${CARLA_STARTUP_SETTLE_SEC:-20}
CARLA_SERIAL_RENDER=${CARLA_SERIAL_RENDER:-1}
# The non-optimized Town02/03/05 packages reproducibly crash CARLA 0.9.15's
# Vulkan RenderThread on the GIST A100 host.  The _Opt maps preserve the road
# geometry and route coordinates while avoiding that renderer code path.
CARLA_USE_OPT_MAPS=${CARLA_USE_OPT_MAPS:-1}
BENCHMARK_LABEL=${BENCHMARK_LABEL:-CARLA-0.9.15-Leaderboard-2.0-Longest6-v2}
EXPECTED_ROUTES=${EXPECTED_ROUTES:-36}
ROUTE_IDS_TEXT=${ROUTE_IDS_TEXT:-"0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35"}
FULL_ROUTE_ORDER=(32 30 23 22 12 33 24 18 19 15 16 21 20 31 35 13 29 17 25 34 14 26 0 28 27 1 6 7 10 4 2 11 8 9 3 5)
read -r -a allowed_route_ids <<< "${ROUTE_IDS_TEXT}"
declare -A allowed_route_set=()
for route_id in "${allowed_route_ids[@]}"; do
  [[ "${route_id}" =~ ^([0-9]|[12][0-9]|3[0-5])$ ]] || {
    echo "invalid Longest6 route id: ${route_id}" >&2
    exit 2
  }
  allowed_route_set[${route_id}]=1
done
(( ${#allowed_route_set[@]} == EXPECTED_ROUTES )) || {
  echo "route partition mismatch expected=${EXPECTED_ROUTES} actual=${#allowed_route_set[@]}" >&2
  exit 2
}
ROUTE_ORDER=()
for route_id in "${FULL_ROUTE_ORDER[@]}"; do
  [[ -n "${allowed_route_set[${route_id}]:-}" ]] && ROUTE_ORDER+=("${route_id}")
done
EVALUATOR_PID_FILE=${STATE_DIR}/worker${WORKER}.evaluator_pid
CURRENT_ROUTE=
RUNTIME_ROUTE_DIR=${RUN_DIR}/routes_runtime

mkdir -p "${RESULT_DIR}" "${LOG_DIR}" "${STATE_DIR}" "${RUNTIME_ROUTE_DIR}" \
  "${NVIDIA_SHADER_CACHE_ROOT}" /tmp/runtime-jovyan

for required in "${CARLA_ROOT}/CarlaUE4.sh" "${TEAM_CONFIG}/config.json" \
  "${AGENT_PATH}"; do
  [[ -s "${required}" ]] || { echo "missing required path: ${required}" >&2; exit 2; }
done
if [[ -n "${RIG_JSON}" && ! -s "${RIG_JSON}" ]]; then
  echo "missing sensor rig: ${RIG_JSON}" >&2
  exit 2
fi
for checkpoint_group in "${ADAPTER_PATHS}" "${DISENTANGLED_PATHS}"; do
  [[ -n "${checkpoint_group}" ]] || continue
  IFS=: read -r -a checkpoint_array <<< "${checkpoint_group}"
  for checkpoint in "${checkpoint_array[@]}"; do
    [[ -s "${checkpoint}" ]] || { echo "missing adapter: ${checkpoint}" >&2; exit 2; }
  done
done
if [[ -n "${SINGLE_VEHICLE_CHECKPOINT}" && ! -s "${SINGLE_VEHICLE_CHECKPOINT}" ]]; then
  echo "missing vehicle adapter: ${SINGLE_VEHICLE_CHECKPOINT}" >&2
  exit 2
fi

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
export DISPLAY=:1 SDL_VIDEODRIVER=x11 XDG_RUNTIME_DIR=/tmp/runtime-jovyan
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${RUNTIME_ROOT}/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_LAYER_PATH="${RUNTIME_ROOT}/usr/share/vulkan/implicit_layer.d"
export __GL_SHADER_DISK_CACHE=1
export __GL_SHADER_DISK_CACHE_PATH="${NVIDIA_SHADER_CACHE_ROOT}"
export __GL_SHADER_DISK_CACHE_SIZE=4294967296
export PYTHON_EGG_CACHE="${HOME_ROOT}/.cache/python-eggs-longest6-se3-w${WORKER}"
export PYTHONUNBUFFERED=1 CARLA_ROOT GARAGE_ROOT ADAPTER_ROOT
export WORK_DIR="${GARAGE_ROOT}"
export SCENARIO_RUNNER_ROOT="${GARAGE_ROOT}/scenario_runner"
export LEADERBOARD_ROOT="${GARAGE_ROOT}/leaderboard"
export PYTHONPATH="${DATA_ROOT}/runtime/carla_py310:${CARLA_ROOT}/PythonAPI/carla:${ADAPTER_ROOT}:${ADAPTER_ROOT}/scripts:${GARAGE_ROOT}:${GARAGE_ROOT}/team_code:${LEADERBOARD_ROOT}:${SCENARIO_RUNNER_ROOT}:${PYTHONPATH:-}"
export CHALLENGE_TRACK_CODENAME=SENSORS
export DIRECT=1 UNCERTAINTY_WEIGHT=1 STOP_CONTROL=1 TUNED_AIM_DISTANCE=0 SLOWER=0 COMPILE=0
export BENCHMARK=longest6
export EGO_VEHICLE_MODEL="${EGO_VEHICLE_MODEL_NAME}"
export TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth
if [[ -n "${RIG_JSON}" ]]; then
  export TFPP_SENSOR_RIG_JSON="${RIG_JSON}" TFPP_SENSOR_CAMERA=front TFPP_SENSOR_LIDAR=top
else
  unset TFPP_SENSOR_RIG_JSON TFPP_SENSOR_CAMERA TFPP_SENSOR_LIDAR || true
fi
export TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${ADAPTER_PATHS}"
export TFPP_ENSEMBLE_DISENTANGLED_CHECKPOINTS="${DISENTANGLED_PATHS}"
if [[ -n "${DISENTANGLED_PATHS}" ]]; then
  export TFPP_DISENTANGLED_DISABLE_POST=0
fi
if [[ -n "${SINGLE_VEHICLE_CHECKPOINT}" ]]; then
  export TFPP_SINGLE_EXPERT_VEHICLE_CHECKPOINT="${SINGLE_VEHICLE_CHECKPOINT}"
  export TFPP_SINGLE_EXPERT_EXPECTED_UPSTREAM="${SINGLE_VEHICLE_EXPECTED_UPSTREAM}"
else
  unset TFPP_SINGLE_EXPERT_VEHICLE_CHECKPOINT TFPP_SINGLE_EXPERT_EXPECTED_UPSTREAM || true
fi
unset IS_BENCH2DRIVE SAVE_PATH TFPP_VEHICLE_CONTROL_ADAPTER_MODE \
  TFPP_TESLA_ONLY_ADAPTER_JSON TFPP_LINCOLN_TESLA_ADAPTER_PT || true

log() {
  printf '[%(%F %T)T] %s\n' -1 "$*" | tee -a "${WORKER_LOG}"
}

stop_carla() {
  fuser -k "${PORT}/tcp" >/dev/null 2>&1 || true
  mapfile -t pids < <(
    ps -eo pid=,args= | awk -v port="${PORT}" '
      index($0, "CarlaUE4") > 0 && index($0, "carla-rpc-port=" port) > 0 {print $1}
    '
  )
  if (( ${#pids[@]} > 0 )); then
    kill -TERM "${pids[@]}" 2>/dev/null || true
    sleep 3
    kill -KILL "${pids[@]}" 2>/dev/null || true
  fi
}

carla_ready() {
  PORT="${PORT}" timeout 8s python - <<'PY' >/dev/null 2>&1
import os
import carla
client = carla.Client("127.0.0.1", int(os.environ["PORT"]))
client.set_timeout(4.0)
client.get_world()
PY
}

record_count() {
  local result=$1
  python - "${result}" <<'PY'
import json, sys
try:
    print(len(json.load(open(sys.argv[1], encoding="utf-8"))["_checkpoint"]["records"]))
except Exception:
    print(0)
PY
}

global_record_count() {
  python - "${RESULT_DIR}" <<'PY'
import glob, json, os, sys
count = 0
for path in glob.glob(os.path.join(sys.argv[1], "longest6_*.json")):
    try:
        if json.load(open(path, encoding="utf-8"))["_checkpoint"]["records"]:
            count += 1
    except Exception:
        pass
print(count)
PY
}

release_own_stale_claims() {
  local claim owner
  for claim in "${STATE_DIR}"/route*.claim; do
    [[ -d "${claim}" ]] || continue
    owner=$(cat "${claim}/owner" 2>/dev/null || true)
    if [[ "${owner}" == "${WORKER}" ]]; then
      rm -rf -- "${claim}"
    fi
  done
  rm -f -- "${STATE_DIR}/worker${WORKER}.active"
}

claim_route() {
  local route_id route_tag result claim attempts cooldown_until now owner_pid
  exec 9>"${STATE_DIR}/queue.lock"
  flock 9
  now=$(date +%s)
  for route_id in "${ROUTE_ORDER[@]}"; do
    route_tag=$(printf '%02d' "${route_id}")
    result=${RESULT_DIR}/longest6_${route_tag}.json
    if (( $(record_count "${result}") > 0 )); then
      continue
    fi
    [[ -f "${STATE_DIR}/route${route_tag}.hard_failed" ]] && continue
    cooldown_until=$(cat "${STATE_DIR}/route${route_tag}.cooldown" 2>/dev/null || printf '0')
    if [[ "${cooldown_until}" =~ ^[0-9]+$ ]] && (( cooldown_until > now )); then
      continue
    fi
    rm -f -- "${STATE_DIR}/route${route_tag}.cooldown"
    claim=${STATE_DIR}/route${route_tag}.claim
    if [[ -d "${claim}" ]]; then
      owner_pid=$(cat "${claim}/pid" 2>/dev/null || printf '0')
      if [[ ! "${owner_pid}" =~ ^[1-9][0-9]*$ ]] || ! kill -0 "${owner_pid}" 2>/dev/null; then
        rm -rf -- "${claim}"
      fi
    fi
    if mkdir "${claim}" 2>/dev/null; then
      printf '%s\n' "${WORKER}" > "${claim}/owner"
      printf '%s\n' "$$" > "${claim}/pid"
      attempts=$(cat "${STATE_DIR}/route${route_tag}.attempts" 2>/dev/null || printf '0')
      attempts=$((attempts + 1))
      printf '%s\n' "${attempts}" > "${STATE_DIR}/route${route_tag}.attempts"
      printf '%s\n' "${route_tag}"
      flock -u 9
      return 0
    fi
  done
  flock -u 9
  return 1
}

release_claim() {
  local route_tag=$1
  rm -rf -- "${STATE_DIR}/route${route_tag}.claim"
  rm -f -- "${STATE_DIR}/worker${WORKER}.active"
}

start_carla() {
  local route_tag=$1
  local carla_log=${LOG_DIR}/carla_route${route_tag}_gpu${GPU}.log
  local -a render_thread_args=()
  if [[ "${CARLA_SERIAL_RENDER}" == 1 ]]; then
    # GIST's A100/driver-575 stack intermittently deadlocks UE4's RenderThread
    # while Town02/03/05 are loaded. This changes only Unreal's renderer
    # threading; synchronous physics and sensor definitions remain unchanged.
    render_thread_args=(-onethread -norhithread)
  fi
  stop_carla
  (
    cd "${CARLA_ROOT}"
    setsid ./CarlaUE4.sh -RenderOffScreen -nosound -quality-level="${CARLA_QUALITY_LEVEL}" \
      -fps=10 -ResX=640 -ResY=360 -windowed \
      "${render_thread_args[@]}" \
      "-graphicsadapter=${GPU}" "-carla-rpc-port=${PORT}" -stdout -FullStdOutLogOutput
  ) > "${carla_log}" 2>&1 &

  local deadline=$((SECONDS + 240))
  until carla_ready; do
    if (( SECONDS >= deadline )); then
      return 1
    fi
    sleep 3
  done
  # The RPC socket opens before Unreal has fully initialized the default map.
  sleep "${CARLA_STARTUP_SETTLE_SEC}"
  carla_ready
}

prepare_route_xml() {
  local source_xml=$1 route_tag=$2 output_xml
  if [[ "${CARLA_USE_OPT_MAPS}" != 1 ]]; then
    printf '%s\n' "${source_xml}"
    return 0
  fi
  output_xml=${RUNTIME_ROUTE_DIR}/longest6_${route_tag}_opt.xml
  python - "${source_xml}" "${output_xml}" <<'PY'
import re
import sys

source, output = sys.argv[1:3]
text = open(source, "r", encoding="utf-8").read()
text, count = re.subn(r'town="(Town0[1-6])"', r'town="\1_Opt"', text, count=1)
if count != 1:
    raise SystemExit(f"unable to rewrite Longest6 town in {source}")
with open(output, "w", encoding="utf-8") as handle:
    handle.write(text)
PY
  printf '%s\n' "${output_xml}"
}

run_route_once() {
  local route_tag=$1
  local route_xml=${ROUTE_ROOT}/longest6_${route_tag}.xml
  local evaluator_route_xml
  local result=${RESULT_DIR}/longest6_${route_tag}.json
  local attempt eval_log eval_pid start_epoch now_epoch last_write idle elapsed status
  attempt=$(cat "${STATE_DIR}/route${route_tag}.attempts")
  eval_log=${LOG_DIR}/route${route_tag}_attempt${attempt}_gpu${GPU}.log
  [[ -s "${route_xml}" ]] || { log "missing route ${route_xml}"; return 2; }
  evaluator_route_xml=$(prepare_route_xml "${route_xml}" "${route_tag}")
  [[ -s "${evaluator_route_xml}" ]] || { log "missing runtime route ${evaluator_route_xml}"; return 2; }
  rm -f -- "${result}"

  if ! start_carla "${route_tag}"; then
    log "route=${route_tag} CARLA readiness timeout"
    stop_carla
    return 3
  fi

  printf 'route=%s attempt=%s started=%s\n' \
    "${route_tag}" "${attempt}" "$(date +%s)" > "${STATE_DIR}/worker${WORKER}.active"
  : > "${eval_log}"
  setsid env CUDA_VISIBLE_DEVICES="${GPU}" PYTHONFAULTHANDLER=1 \
    GIST_LONGEST6_OPT_MAP_WORKAROUND=1 \
    python "${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator.py" \
      --host localhost \
      --port "${PORT}" \
      --traffic-manager-port "${TM_PORT}" \
      --traffic-manager-seed 0 \
      --routes "${evaluator_route_xml}" \
      --repetitions 1 \
      --track SENSORS \
      --agent "${AGENT_PATH}" \
      --agent-config "${TEAM_CONFIG}" \
      --checkpoint "${result}" \
      --debug 0 \
      --timeout 900 \
    > "${eval_log}" 2>&1 &
  eval_pid=$!
  printf '%s\n' "${eval_pid}" > "${EVALUATOR_PID_FILE}"
  start_epoch=$(date +%s)
  status=0

  while kill -0 "${eval_pid}" 2>/dev/null; do
    sleep 30
    now_epoch=$(date +%s)
    last_write=$(stat -c %Y "${eval_log}" 2>/dev/null || printf '%s' "${start_epoch}")
    idle=$((now_epoch - last_write))
    elapsed=$((now_epoch - start_epoch))
    if ! carla_ready; then
      log "route=${route_tag} watchdog=carla_dead elapsed=${elapsed}s"
      status=126
      break
    fi
    if (( idle >= STALL_TIMEOUT_SEC )); then
      log "route=${route_tag} watchdog=log_stalled idle=${idle}s elapsed=${elapsed}s"
      status=125
      break
    fi
    if (( elapsed >= ROUTE_TIMEOUT_SEC )); then
      log "route=${route_tag} watchdog=hard_timeout elapsed=${elapsed}s"
      status=124
      break
    fi
  done

  if kill -0 "${eval_pid}" 2>/dev/null; then
    kill -INT -- "-${eval_pid}" 2>/dev/null || true
    sleep 20
    kill -TERM -- "-${eval_pid}" 2>/dev/null || true
    sleep 5
    kill -KILL -- "-${eval_pid}" 2>/dev/null || true
  fi
  if wait "${eval_pid}"; then
    wait_status=0
  else
    wait_status=$?
  fi
  rm -f -- "${EVALUATOR_PID_FILE}"
  (( status == 0 )) && status=${wait_status}
  stop_carla
  log "route=${route_tag} evaluator_exit=${status} records=$(record_count "${result}")"
  return "${status}"
}

cleanup() {
  local evaluator_pid
  evaluator_pid=$(cat "${EVALUATOR_PID_FILE}" 2>/dev/null || true)
  if [[ "${evaluator_pid}" =~ ^[0-9]+$ ]]; then
    kill -TERM -- "-${evaluator_pid}" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-${evaluator_pid}" 2>/dev/null || true
  fi
  rm -f -- "${EVALUATOR_PID_FILE}" "${STATE_DIR}/worker${WORKER}.active"
  if [[ -n "${CURRENT_ROUTE}" ]]; then
    release_claim "${CURRENT_ROUTE}" || true
  fi
  stop_carla || true
}
trap cleanup EXIT INT TERM

release_own_stale_claims
cat <<EOF > "${RUN_DIR}/MANIFEST_WORKER${WORKER}.txt"
condition=${CONDITION_LABEL}
benchmark=${BENCHMARK_LABEL}, ${EXPECTED_ROUTES}-route server partition, dynamic longest-first queue
execution=GIST GPU${GPU}
ego_vehicle=${EGO_VEHICLE_MODEL_NAME}
sensor_rig=${RIG_JSON:-native checkpoint config}
adapter_checkpoints=${ADAPTER_PATHS}
disentangled_checkpoints=${DISENTANGLED_PATHS}
single_vehicle_checkpoint=${SINGLE_VEHICLE_CHECKPOINT}
route_ids=${ROUTE_IDS_TEXT}
map_mode=$([[ "${CARLA_USE_OPT_MAPS}" == 1 ]] && printf 'optimized-equivalent' || printf 'standard')
carla_quality=${CARLA_QUALITY_LEVEL}
carla_startup_settle_seconds=${CARLA_STARTUP_SETTLE_SEC}
carla_serial_render=${CARLA_SERIAL_RENDER}
nvidia_shader_cache=${NVIDIA_SHADER_CACHE_ROOT}
stall_timeout_seconds=${STALL_TIMEOUT_SEC}
route_hard_timeout_seconds=${ROUTE_TIMEOUT_SEC}
started=$(date --iso-8601=seconds)
EOF

while true; do
  if (( $(global_record_count) >= EXPECTED_ROUTES )); then
    break
  fi
  if ! route_tag=$(claim_route); then
    sleep 30
    continue
  fi
  CURRENT_ROUTE=${route_tag}
  attempts=$(cat "${STATE_DIR}/route${route_tag}.attempts")
  log "claimed route=${route_tag} global_attempt=${attempts}"
  if run_route_once "${route_tag}"; then
    route_status=0
  else
    route_status=$?
  fi
  result=${RESULT_DIR}/longest6_${route_tag}.json
  if (( $(record_count "${result}") > 0 )); then
    printf '%s\n' "${WORKER}" > "${STATE_DIR}/route${route_tag}.done"
    log "completed route=${route_tag} worker=${WORKER} gpu=${GPU}"
  elif (( attempts >= MAX_TOTAL_ATTEMPTS )); then
    printf 'route=%s attempts=%s last_status=%s\n' \
      "${route_tag}" "${attempts}" "${route_status}" > "${STATE_DIR}/route${route_tag}.hard_failed"
    log "hard-failed route=${route_tag} after attempts=${attempts}"
  else
    printf '%s\n' "$(( $(date +%s) + ROUTE_RETRY_COOLDOWN_SEC ))" \
      > "${STATE_DIR}/route${route_tag}.cooldown"
    log "releasing route=${route_tag} for retry status=${route_status}"
  fi
  release_claim "${route_tag}"
  CURRENT_ROUTE=
  sleep 5
done

date --iso-8601=seconds > "${RUN_DIR}/WORKER${WORKER}_COMPLETE"
log "worker=${WORKER} GPU=${GPU} complete"
