#!/usr/bin/env bash
set -euo pipefail

SHARD=${1:?shard index required}
GPU=${2:?gpu index required}
PORT=${3:?CARLA port required}
TM_PORT=${4:?traffic-manager port required}

[[ "${SHARD}" =~ ^[0-3]$ ]] || { echo "shard must be 0..3" >&2; exit 2; }
[[ "${GPU}" =~ ^[0-3]$ ]] || { echo "gpu must be 0..3" >&2; exit 2; }

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE_ROOT=${HOME_ROOT}/teach2drive/workspace/carla_garage
B2D_ROOT=${GARAGE_ROOT}/Bench2Drive
CARLA_ROOT=${DATA_ROOT}/carla-simulator
RUNTIME_ROOT=${HOME_ROOT}/nvidia-runtime-575
TRAIN_RUN=${DATA_ROOT}/runs/tesla_ensemble_spatial_se3_policy_v3_20260826
RUN_DIR=${RUN_DIR:-${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_clean_220_gist_4gpu_20260828}
RESULT=${RUN_DIR}/results/bench2drive_${SHARD}.json
METRIC_DIR=${RUN_DIR}/metric_data
LOG=${RUN_DIR}/logs/shard${SHARD}_gpu${GPU}.log
SOURCE_ROUTES=${B2D_ROOT}/leaderboard/data/bench2drive220_${SHARD}_tfpp_traj.xml
ROUTES=${RUN_DIR}/routes/bench2drive_${SHARD}_tfpp_traj.xml
TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_spatial_calibration_bench2drive_agent.py
TEAM_CONFIG=${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns
RIG_JSON=${ADAPTER_ROOT}/configs/tesla_shifted_camera_shifted_lidar.json
ADAPTER_PATHS=${TRAIN_RUN}/train/model_0030_1/best_model.pt:${TRAIN_RUN}/train/model_0030_0/best_model.pt:${TRAIN_RUN}/train/model_0030_2/best_model.pt
MAX_LOG_IDLE_SEC=${MAX_LOG_IDLE_SEC:-300}
WATCHDOG_POLL_SEC=${WATCHDOG_POLL_SEC:-15}
CARLA_START_GRACE_SEC=${CARLA_START_GRACE_SEC:-180}
DEFER_AFTER_ATTEMPTS=${DEFER_AFTER_ATTEMPTS:-2}

mkdir -p "${RUN_DIR}/results" "${METRIC_DIR}" "${RUN_DIR}/logs" "${RUN_DIR}/routes" /tmp/runtime-jovyan
if [[ ! -s "${ROUTES}" ]]; then
  cp "${SOURCE_ROUTES}" "${ROUTES}"
fi
EXPECTED_RECORDS=${EXPECTED_RECORDS:-$(python3 - "${ROUTES}" <<'PY'
import sys
import xml.etree.ElementTree as ET
print(len(ET.parse(sys.argv[1]).getroot().findall("route")))
PY
)}
[[ "${EXPECTED_RECORDS}" =~ ^[1-9][0-9]*$ ]] || {
  echo "invalid EXPECTED_RECORDS=${EXPECTED_RECORDS}" >&2
  exit 2
}
for required in "${CARLA_ROOT}/CarlaUE4.sh" "${TEAM_AGENT}" "${TEAM_CONFIG}/config.json" \
  "${RIG_JSON}" "${ROUTES}" "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh"; do
  [[ -s "${required}" ]] || { echo "missing: ${required}" >&2; exit 2; }
done
IFS=: read -r -a checkpoint_array <<< "${ADAPTER_PATHS}"
for checkpoint in "${checkpoint_array[@]}"; do
  [[ -s "${checkpoint}" ]] || { echo "missing: ${checkpoint}" >&2; exit 2; }
done

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
export DISPLAY=:1 SDL_VIDEODRIVER=x11 XDG_RUNTIME_DIR=/tmp/runtime-jovyan
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${RUNTIME_ROOT}/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_LAYER_PATH="${RUNTIME_ROOT}/usr/share/vulkan/implicit_layer.d"
export PYTHON_EGG_CACHE="${HOME_ROOT}/.cache/python-eggs-tesla-gist-shard${SHARD}"
export PYTHONUNBUFFERED=1 CARLA_ROOT GARAGE_ROOT ADAPTER_ROOT
# Match the stable native Lincoln/TF++ evaluator.  The current evaluator
# otherwise injects "-fps=10 -quality-level=Low", which correlated with
# repeated CARLA Signal 11 crashes while loading or switching worlds.
export CARLA_SERVER_ARGS=${CARLA_SERVER_ARGS-}
export WORK_DIR="${B2D_ROOT}"
export SCENARIO_RUNNER_ROOT="${B2D_ROOT}/scenario_runner"
export PYTHONPATH="${ADAPTER_ROOT}/scripts/bench2drive_overrides:${DATA_ROOT}/runtime/carla_py310:${CARLA_ROOT}/PythonAPI/carla:${ADAPTER_ROOT}:${ADAPTER_ROOT}/scripts:${GARAGE_ROOT}:${GARAGE_ROOT}/team_code:${B2D_ROOT}/leaderboard:${B2D_ROOT}/scenario_runner:${PYTHONPATH:-}"
export IS_BENCH2DRIVE=True SAVE_PATH="${METRIC_DIR}" DEBUG_CHALLENGE=0 RECORD_PATH=""
export EGO_VEHICLE_MODEL=vehicle.tesla.model3
export TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth
export TFPP_SENSOR_RIG_JSON="${RIG_JSON}" TFPP_SENSOR_CAMERA=front TFPP_SENSOR_LIDAR=top
export TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${ADAPTER_PATHS}"
unset TFPP_ADAPTER_CHECKPOINT TFPP_FEATURE_THEN_FUSION_ADAPTER_CHECKPOINT \
  TFPP_CALIBRATION_CONDITIONER_CHECKPOINT TFPP_VEHICLE_RESPONSE_ADAPTER \
  TFPP_PAIRED_DYNAMICS_CHECKPOINT TFPP_VEHICLE_DYNAMICS_CHECKPOINT \
  TFPP_OUTPUT_RESIDUAL_CHECKPOINT B2D_EXTERNAL_CARLA B2D_EXTERNAL_CARLA_PORT || true

scenario_count=$(find "${SCENARIO_RUNNER_ROOT}/srunner/scenarios" -maxdepth 1 -name '*.py' | wc -l)
(( scenario_count >= 30 )) || {
  echo "invalid SCENARIO_RUNNER_ROOT=${SCENARIO_RUNNER_ROOT}: only ${scenario_count} Python files" >&2
  exit 3
}

cat > "${RUN_DIR}/MANIFEST_SHARD${SHARD}.txt" <<EOF
condition=TFv5 official all_towns ensemble + Tesla Model 3 + shifted front camera + shifted roof LiDAR + checkpoint-specific SE(3) adapters
execution=GIST GPU${GPU}
routes=Bench2Drive rescue shard${SHARD}, ${EXPECTED_RECORDS} routes
working_routes=${ROUTES}
ego_vehicle=vehicle.tesla.model3
garage_root=${GARAGE_ROOT}
base_model=${TEAM_CONFIG}
model_order=${TFPP_MODEL_ORDER}
sensor_rig=${RIG_JSON}
adapter_checkpoints=${ADAPTER_PATHS}
scenario_runner_root=${SCENARIO_RUNNER_ROOT}
carla_server_args=${CARLA_SERVER_ARGS:-<none>}
started=$(date --iso-8601=seconds)
EOF

grep -q "EGO_VEHICLE_MODEL" "${B2D_ROOT}/leaderboard/leaderboard/scenarios/route_scenario.py" || {
  echo "route_scenario.py does not honor EGO_VEHICLE_MODEL; refusing mislabeled Tesla evaluation" >&2
  exit 4
}

record_count() {
  python3 - "${RESULT}" <<'PY'
import json, sys
try:
    print(len(json.load(open(sys.argv[1]))["_checkpoint"]["records"]))
except Exception:
    print(0)
PY
}

defer_current_route() {
  python3 - "${ROUTES}" "${RESULT}" "${RUN_DIR}/DEFERRED_SHARD${SHARD}.tsv" "${GPU}" <<'PY'
import datetime
import json
import os
import sys
import xml.etree.ElementTree as ET

routes_path, result_path, deferred_path, gpu = sys.argv[1:5]
try:
    progress = int(json.load(open(result_path))["_checkpoint"]["progress"][0])
except Exception:
    progress = 0

tree = ET.parse(routes_path)
root = tree.getroot()
routes = list(root)
if progress < 0 or progress >= len(routes) - 1:
    raise SystemExit(2)

route = routes[progress]
route_id = route.attrib.get("id", "unknown")
root.remove(route)
root.append(route)
temporary = routes_path + ".tmp"
tree.write(temporary, encoding="utf-8", xml_declaration=True)
os.replace(temporary, routes_path)

stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
with open(deferred_path, "a", encoding="utf-8") as stream:
    stream.write(f"{stamp}\tgpu={gpu}\troute={route_id}\tfrom={progress}\tto={len(routes)-1}\n")
print(route_id)
PY
}

overlapping_carla_pids() {
  local port=$1
  python3 - "${port}" "${CARLA_ROOT}" <<'PY'
import os
import re
import sys
from pathlib import Path

requested_base = int(sys.argv[1])
carla_root = os.path.realpath(sys.argv[2])
requested_ports = set(range(requested_base, requested_base + 3))
own_uid = os.getuid()

for proc in Path("/proc").iterdir():
    if not proc.name.isdigit():
        continue
    try:
        if proc.stat().st_uid != own_uid:
            continue
        command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(
            "utf-8", "replace"
        )
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if "CarlaUE4-Linux-Shipping" not in command:
        continue
    if carla_root not in command:
        continue
    match = re.search(r"-carla-rpc-port=(\d+)", command)
    if not match:
        continue
    process_base = int(match.group(1))
    process_ports = set(range(process_base, process_base + 3))
    if requested_ports & process_ports:
        print(proc.name)
PY
}

cleanup_port_range() {
  local port=$1
  local pids
  pids=$(overlapping_carla_pids "${port}" || true)
  [[ -n "${pids}" ]] || return 0
  echo "[$(date --iso-8601=seconds)] cleaning overlapping CARLA ports=${port}-$((port + 2)) pids=${pids//$'\n'/,}" | tee -a "${LOG}"
  kill ${pids} 2>/dev/null || true
  sleep 5
  pids=$(overlapping_carla_pids "${port}" || true)
  [[ -n "${pids}" ]] && kill -9 ${pids} 2>/dev/null || true
  sleep 2
}

active_pgid=""
cleanup_active() {
  if [[ -n "${active_pgid}" ]]; then
    kill -TERM -- "-${active_pgid}" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-${active_pgid}" 2>/dev/null || true
  fi
  cleanup_port_range "${PORT}"
}
terminate_worker() {
  trap - EXIT HUP INT TERM
  cleanup_active
  exit 130
}
trap cleanup_active EXIT
trap terminate_worker HUP INT TERM

attempt=0
no_progress_attempts=0
while (( $(record_count) < EXPECTED_RECORDS )); do
  current=$(record_count)
  attempt=$((attempt + 1))
  cleanup_port_range "${PORT}"
  remaining_conflicts=$(overlapping_carla_pids "${PORT}" || true)
  if [[ -n "${remaining_conflicts}" ]]; then
    echo "[$(date --iso-8601=seconds)] infrastructure port-range-busy=${PORT}-$((PORT + 2)) pids=${remaining_conflicts//$'\n'/,}; retrying without deferring a route" | tee -a "${LOG}"
    sleep 10
    continue
  fi
  echo "[$(date --iso-8601=seconds)] shard=${SHARD} attempt=${attempt} records=${current}/${EXPECTED_RECORDS} gpu=${GPU}" | tee -a "${LOG}"
  attempt_log_offset=$(stat -c %s "${LOG}" 2>/dev/null || echo 0)
  setsid bash "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh" \
    "${PORT}" "${TM_PORT}" True "${ROUTES}" "${TEAM_AGENT}" "${TEAM_CONFIG}" \
    "${RESULT}" "${METRIC_DIR}" traj "${GPU}" >> "${LOG}" 2>&1 &
  evaluator_pid=$!
  active_pgid=$(ps -o pgid= -p "${evaluator_pid}" | tr -d ' ')
  last_log_mtime=$(stat -c %Y "${LOG}")
  last_log_activity=$(date +%s)
  attempt_started=${last_log_activity}
  carla_seen=0
  watchdog_fired=0
  infrastructure_failure=0

  while kill -0 "${evaluator_pid}" 2>/dev/null; do
    sleep "${WATCHDOG_POLL_SEC}"
    now=$(date +%s)
    log_size=$(stat -c %s "${LOG}" 2>/dev/null || echo 0)
    crash_scan_start=$((attempt_log_offset + 1))
    if (( log_size - attempt_log_offset > 65536 )); then
      crash_scan_start=$((log_size - 65536 + 1))
    fi
    if (( log_size > attempt_log_offset )) && \
      tail -c "+${crash_scan_start}" "${LOG}" 2>/dev/null | \
        grep -aFq 'bind: Address already in use'; then
      echo "[$(date --iso-8601=seconds)] watchdog port-conflict records=$(record_count)/${EXPECTED_RECORDS} process-group=${active_pgid}" | tee -a "${LOG}"
      infrastructure_failure=1
      kill -TERM -- "-${active_pgid}" 2>/dev/null || true
      sleep 5
      kill -KILL -- "-${active_pgid}" 2>/dev/null || true
      watchdog_fired=1
      break
    fi
    if (( log_size > attempt_log_offset )) && \
      tail -c "+${crash_scan_start}" "${LOG}" 2>/dev/null | \
        grep -aEq 'Signal 11 caught|CommonUnixCrashHandler|Segmentation fault|CUDA out of memory'; then
      echo "[$(date --iso-8601=seconds)] watchdog crash-marker records=$(record_count)/${EXPECTED_RECORDS} process-group=${active_pgid}" | tee -a "${LOG}"
      kill -TERM -- "-${active_pgid}" 2>/dev/null || true
      sleep 10
      kill -KILL -- "-${active_pgid}" 2>/dev/null || true
      watchdog_fired=1
      break
    fi
    carla_pid=$(pgrep -f "CarlaUE4-Linux-Shipping.*-carla-rpc-port=${PORT}([[:space:]]|$)" || true)
    if [[ -n "${carla_pid}" ]]; then
      carla_seen=1
    elif (( carla_seen == 1 || now - attempt_started >= CARLA_START_GRACE_SEC )); then
      echo "[$(date --iso-8601=seconds)] watchdog carla-dead records=$(record_count)/${EXPECTED_RECORDS} process-group=${active_pgid}" | tee -a "${LOG}"
      kill -TERM -- "-${active_pgid}" 2>/dev/null || true
      sleep 10
      kill -KILL -- "-${active_pgid}" 2>/dev/null || true
      watchdog_fired=1
      break
    fi
    log_mtime=$(stat -c %Y "${LOG}" 2>/dev/null || echo 0)
    if (( log_mtime > last_log_mtime )); then
      last_log_mtime=${log_mtime}
      last_log_activity=${now}
    fi
    if (( now - last_log_activity >= MAX_LOG_IDLE_SEC )); then
      echo "[$(date --iso-8601=seconds)] watchdog log-idle=${MAX_LOG_IDLE_SEC}s records=$(record_count)/${EXPECTED_RECORDS}; restarting process-group=${active_pgid}" | tee -a "${LOG}"
      kill -TERM -- "-${active_pgid}" 2>/dev/null || true
      sleep 10
      kill -KILL -- "-${active_pgid}" 2>/dev/null || true
      watchdog_fired=1
      break
    fi
  done

  set +e
  wait "${evaluator_pid}"
  status=$?
  set -e
  active_pgid=""
  (( watchdog_fired == 1 )) && status=124
  cleanup_port_range "${PORT}"
  after=$(record_count)
  if (( infrastructure_failure == 1 )); then
    no_progress_attempts=0
    echo "[$(date --iso-8601=seconds)] infrastructure retry records=${after}/${EXPECTED_RECORDS}; route retained" | tee -a "${LOG}"
    sleep 10
    continue
  fi
  if (( after > current )); then
    no_progress_attempts=0
  else
    no_progress_attempts=$((no_progress_attempts + 1))
  fi
  echo "[$(date --iso-8601=seconds)] evaluator_exit=${status} records=${after}/${EXPECTED_RECORDS} no_progress_attempts=${no_progress_attempts}" | tee -a "${LOG}"
  if (( no_progress_attempts >= DEFER_AFTER_ATTEMPTS )); then
    set +e
    deferred_route=$(defer_current_route)
    defer_status=$?
    set -e
    if (( defer_status == 0 )); then
      echo "[$(date --iso-8601=seconds)] deferred route=${deferred_route} after=${no_progress_attempts} identical no-progress exits; continuing with next route" | tee -a "${LOG}"
      no_progress_attempts=0
      sleep 10
      continue
    fi
    # The repeatedly crashing route is already last, so there is no next
    # route to run. Hand it to a reliable GPU instead of dropping a result.
    cat > "${RUN_DIR}/HANDOFF_SHARD${SHARD}" <<EOF
shard=${SHARD}
gpu=${GPU}
records=${after}
attempts_without_progress=${no_progress_attempts}
reason=repeated_failure_on_last_deferred_route
created=$(date --iso-8601=seconds)
EOF
    echo "[$(date --iso-8601=seconds)] handoff requested: shard=${SHARD} gpu=${GPU} records=${after}/${EXPECTED_RECORDS}" | tee -a "${LOG}"
    exit 75
  fi
  sleep 10
done

date --iso-8601=seconds > "${RUN_DIR}/SHARD${SHARD}_COMPLETE"
echo "[$(date --iso-8601=seconds)] GIST shard${SHARD} complete records=${EXPECTED_RECORDS}/${EXPECTED_RECORDS}" | tee -a "${LOG}"
trap - EXIT HUP INT TERM
