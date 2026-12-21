#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?GPU index required}
PORT=${2:?CARLA port required}
TM_PORT=${3:?traffic-manager port required}
[[ "${GPU}" == 2 || "${GPU}" == 3 ]] || { echo "GPU must be 2 or 3"; exit 2; }

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE_ROOT=${HOME_ROOT}/teach2drive/workspace/carla_garage
B2D_ROOT=${GARAGE_ROOT}/Bench2Drive
CARLA_ROOT=${DATA_ROOT}/carla-simulator
RUNTIME_ROOT=${HOME_ROOT}/nvidia-runtime-575
TRAIN_RUN=${DATA_ROOT}/runs/tesla_ensemble_spatial_se3_policy_v3_20260826
RUN_DIR=${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_camera_canonical_lidar_se3_220_gist_2gpu_20260828
QUEUE=${RUN_DIR}/queue
LOG=${RUN_DIR}/logs/worker_gpu${GPU}.log
TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_spatial_calibration_bench2drive_agent.py
TEAM_CONFIG=${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns
RIG_JSON=${ADAPTER_ROOT}/configs/tesla_shifted_camera_canonical_lidar.json
ADAPTER_PATHS=${TRAIN_RUN}/train/model_0030_1/best_model.pt:${TRAIN_RUN}/train/model_0030_0/best_model.pt:${TRAIN_RUN}/train/model_0030_2/best_model.pt
ROUTE_TIMEOUT_SEC=${ROUTE_TIMEOUT_SEC:-1800}

mkdir -p "${QUEUE}/claims" "${QUEUE}/done" "${QUEUE}/attempts" \
  "${RUN_DIR}/logs" "${RUN_DIR}/results" "${RUN_DIR}/metric_data/gpu${GPU}" /tmp/runtime-jovyan
exec >> >(tee -a "${LOG}") 2>&1

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
export DISPLAY=:1 SDL_VIDEODRIVER=x11 XDG_RUNTIME_DIR=/tmp/runtime-jovyan
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${RUNTIME_ROOT}/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_LAYER_PATH="${RUNTIME_ROOT}/usr/share/vulkan/implicit_layer.d"
export PYTHON_EGG_CACHE="${HOME_ROOT}/.cache/python-eggs-canonical-lidar-gpu${GPU}"
export PYTHONUNBUFFERED=1 CARLA_ROOT GARAGE_ROOT ADAPTER_ROOT
export CARLA_SERVER_ARGS=${CARLA_SERVER_ARGS-}
export WORK_DIR="${B2D_ROOT}" SCENARIO_RUNNER_ROOT="${B2D_ROOT}/scenario_runner"
export PYTHONPATH="${ADAPTER_ROOT}/scripts/bench2drive_overrides:${DATA_ROOT}/runtime/carla_py310:${CARLA_ROOT}/PythonAPI/carla:${ADAPTER_ROOT}:${ADAPTER_ROOT}/scripts:${GARAGE_ROOT}:${GARAGE_ROOT}/team_code:${B2D_ROOT}/leaderboard:${B2D_ROOT}/scenario_runner:${PYTHONPATH:-}"
export IS_BENCH2DRIVE=True DEBUG_CHALLENGE=0 RECORD_PATH=""
export EGO_VEHICLE_MODEL=vehicle.tesla.model3
export TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth
export TFPP_SENSOR_RIG_JSON="${RIG_JSON}" TFPP_SENSOR_CAMERA=front TFPP_SENSOR_LIDAR=top
export TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${ADAPTER_PATHS}"
unset TFPP_ADAPTER_CHECKPOINT TFPP_FEATURE_THEN_FUSION_ADAPTER_CHECKPOINT \
  TFPP_CALIBRATION_CONDITIONER_CHECKPOINT TFPP_VEHICLE_RESPONSE_ADAPTER \
  TFPP_PAIRED_DYNAMICS_CHECKPOINT TFPP_VEHICLE_DYNAMICS_CHECKPOINT \
  TFPP_OUTPUT_RESIDUAL_CHECKPOINT B2D_EXTERNAL_CARLA B2D_EXTERNAL_CARLA_PORT || true

for required in "${CARLA_ROOT}/CarlaUE4.sh" "${TEAM_AGENT}" "${TEAM_CONFIG}/config.json" \
  "${RIG_JSON}" "${QUEUE}/tasks.tsv" "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh"; do
  [[ -s "${required}" ]] || { echo "missing: ${required}"; exit 2; }
done
IFS=: read -r -a checkpoints <<< "${ADAPTER_PATHS}"
for checkpoint in "${checkpoints[@]}"; do [[ -s "${checkpoint}" ]] || exit 2; done

cleanup_port() {
  local pids actual_port
  # Bench2Drive's launcher reserves PORT/PORT+1 and starts CARLA on PORT+2.
  # Clean both the requested and effective RPC ports so a crashed evaluator
  # cannot leave an orphan server that makes every following attempt fail bind().
  for actual_port in "${PORT}" "$((PORT + 2))"; do
    pids=$(pgrep -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${actual_port}([[:space:]]|$)" || true)
    [[ -z "${pids}" ]] || kill ${pids} 2>/dev/null || true
  done
  sleep 5
  for actual_port in "${PORT}" "$((PORT + 2))"; do
    pids=$(pgrep -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${actual_port}([[:space:]]|$)" || true)
    [[ -z "${pids}" ]] || kill -9 ${pids} 2>/dev/null || true
  done
}

handle_signal() {
  cleanup_port
  exit 130
}

trap cleanup_port EXIT
trap handle_signal HUP INT TERM

claim_next() {
  (
    flock -x 9
    python3 - "${QUEUE}" "${GPU}" "$$" <<'PY'
import sys, time
from pathlib import Path
queue, gpu, pid = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
now = time.time()
for line in (queue / "tasks.tsv").read_text().splitlines():
    key, route_xml = line.split("\t", 1)
    done, claim = queue / "done" / (key + ".done"), queue / "claims" / (key + ".claim")
    if done.exists():
        continue
    if claim.exists():
        try:
            fields = dict(x.split("=", 1) for x in claim.read_text().splitlines() if "=" in x)
            owner = int(fields.get("pid", "-1"))
            alive = owner > 0 and Path(f"/proc/{owner}").exists()
            age = now - claim.stat().st_mtime
        except Exception:
            alive, age = False, 10**9
        if alive or age < 2400:
            continue
        claim.unlink(missing_ok=True)
    claim.write_text(f"gpu={gpu}\npid={pid}\nclaimed={int(now)}\n")
    print(key + "\t" + route_xml)
    break
PY
  ) 9>"${QUEUE}/queue.lock"
}

valid_result() {
  python3 - "$1" <<'PY'
import json, sys
try:
    records = json.load(open(sys.argv[1]))["_checkpoint"]["records"]
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if len(records) == 1 else 1)
PY
}

echo "[$(date --iso-8601=seconds)] canonical-LiDAR B2D worker start gpu=${GPU}"
while true; do
  task=$(claim_next)
  if [[ -z "${task}" ]]; then
    done_count=$(find "${QUEUE}/done" -name '*.done' | wc -l)
    if (( done_count >= 220 )); then break; fi
    sleep 20
    continue
  fi
  key=${task%%$'\t'*}
  route_xml=${task#*$'\t'}
  claim="${QUEUE}/claims/${key}.claim"
  done_file="${QUEUE}/done/${key}.done"
  attempt_file="${QUEUE}/attempts/${key}.count"
  attempts=$(($(cat "${attempt_file}" 2>/dev/null || echo 0) + 1))
  echo "${attempts}" > "${attempt_file}"
  result="${RUN_DIR}/results/${key}.json"
  metric="${RUN_DIR}/metric_data/gpu${GPU}/${key}"
  mkdir -p "${metric}"
  echo "[$(date --iso-8601=seconds)] CLAIM key=${key} attempt=${attempts} gpu=${GPU}"
  cleanup_port
  rm -f "${result}"
  set +e
  SAVE_PATH="${metric}" timeout --kill-after=90s "${ROUTE_TIMEOUT_SEC}s" \
    bash "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh" \
      "${PORT}" "${TM_PORT}" True "${route_xml}" "${TEAM_AGENT}" "${TEAM_CONFIG}" \
      "${result}" "${metric}" traj "${GPU}"
  rc=$?
  set -e
  cleanup_port
  if valid_result "${result}"; then
    python3 - "${result}" "${done_file}" "${GPU}" "${attempts}" <<'PY'
import datetime, json, sys
result, out, gpu, attempts = sys.argv[1:]
record = json.load(open(result))["_checkpoint"]["records"][0]
scores = record.get("scores", {})
with open(out, "w") as f:
    f.write(f"gpu={gpu}\nattempt={attempts}\nstatus={record.get('status','')}\n")
    f.write(f"route_score={scores.get('score_route','')}\ndriving_score={scores.get('score_composed','')}\n")
    f.write(f"completed={datetime.datetime.now(datetime.timezone.utc).isoformat()}\n")
PY
    rm -f "${claim}"
    echo "[$(date --iso-8601=seconds)] VALID_RESULT key=${key} rc=${rc}; policy outcome counted once"
  else
    rm -f "${claim}" "${result}"
    echo "[$(date --iso-8601=seconds)] INFRA_RETRY key=${key} rc=${rc}; no valid record"
    sleep 15
  fi
done
date --iso-8601=seconds > "${RUN_DIR}/GPU${GPU}_COMPLETE"
echo "[$(date --iso-8601=seconds)] all 220 valid results complete"
