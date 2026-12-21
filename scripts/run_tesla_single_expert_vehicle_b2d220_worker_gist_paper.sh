#!/usr/bin/env bash
set -euo pipefail

VARIANT=${1:?variant required}
GPU=${2:?GPU index required}
PORT=${3:?CARLA port required}
TM_PORT=${4:?traffic-manager port required}
case "${VARIANT}" in native|post_only|pre_only|pre_post|disentangled) ;; *) echo "bad variant: ${VARIANT}"; exit 2;; esac
case "${GPU}" in 0|1|2|3) ;; *) echo "bad GPU: ${GPU}"; exit 2;; esac

HOME_ROOT=${HOME_ROOT:-/home/jovyan}
DATA_ROOT=${DATA_ROOT:-${HOME_ROOT}/dataset/byeongjae}
ADAPTER_ROOT=${ADAPTER_ROOT:-${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE_ROOT=${GARAGE_ROOT:-${HOME_ROOT}/teach2drive/workspace/carla_garage}
B2D_ROOT=${B2D_ROOT:-${GARAGE_ROOT}/Bench2Drive}
CARLA_ROOT=${CARLA_ROOT:-${DATA_ROOT}/carla-simulator}
RUNTIME_ROOT=${RUNTIME_ROOT:-${HOME_ROOT}/nvidia-runtime-575}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
TRAIN_RUN=${TRAIN_RUN:?TRAIN_RUN required}
PANEL_DIR=${PANEL_DIR:?PANEL_DIR required}
RUN_DIR=${RUN_DIR:?RUN_DIR required}
TEAM_CONFIG=${TEAM_CONFIG:-${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
NATIVE_TEAM_AGENT=${NATIVE_TEAM_AGENT:-${ADAPTER_ROOT}/scripts/tfpp_sensor_rig_bench2drive_agent.py}
RIG_JSON=${RIG_JSON:-${ADAPTER_ROOT}/configs/tesla_shifted_camera_shifted_lidar.json}
ROUTE_TIMEOUT_SEC=${ROUTE_TIMEOUT_SEC:-1800}
MAX_INFRA_RETRIES=${MAX_INFRA_RETRIES:-2}
EXPECTED_TASKS=${EXPECTED_TASKS:-220}
PAPER_EVAL_MODE=${PAPER_EVAL_MODE:-0}
EGO_VEHICLE_MODEL=${EGO_VEHICLE_MODEL:-vehicle.tesla.model3}
DISENTANGLED_STAGE=${DISENTANGLED_STAGE:-post}
SINGLE_VEHICLE_RUN=${SINGLE_VEHICLE_RUN:-${DATA_ROOT}/runs/tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
SINGLE_VEHICLE_CHECKPOINT=${SINGLE_VEHICLE_CHECKPOINT:-${SINGLE_VEHICLE_RUN}/train/best_model.pt}
SINGLE_VEHICLE_UPSTREAM_STAGE=${SINGLE_VEHICLE_UPSTREAM_STAGE:-sensor_only}
CONTROL_RESIDUAL_RUN=${CONTROL_RESIDUAL_RUN:-}
CONTROL_RESIDUAL_CHECKPOINT=${CONTROL_RESIDUAL_CHECKPOINT:-${CONTROL_RESIDUAL_RUN:+${CONTROL_RESIDUAL_RUN}/train/control_residual/best_model.pt}}

case "${EGO_VEHICLE_MODEL}" in
  vehicle.tesla.model3|vehicle.lincoln.mkz_2020) ;;
  *) echo "unsupported ego vehicle: ${EGO_VEHICLE_MODEL}" >&2; exit 2 ;;
esac
case "${DISENTANGLED_STAGE}" in
  post|sensor_only|vehicle|single_vehicle|control_residual) ;;
  *) echo "bad disentangled stage: ${DISENTANGLED_STAGE}" >&2; exit 2 ;;
esac

[[ "${EXPECTED_TASKS}" =~ ^[1-9][0-9]*$ ]] || {
  echo "EXPECTED_TASKS must be a positive integer: ${EXPECTED_TASKS}" >&2
  exit 2
}

MODELS=(model_0030_1 model_0030_0 model_0030_2)
CHECKPOINTS=
if [[ "${VARIANT}" != native ]]; then
  for model in "${MODELS[@]}"; do
    [[ -z "${CHECKPOINTS}" ]] || CHECKPOINTS+=:
    if [[ "${VARIANT}" == disentangled ]]; then
      if [[ "${DISENTANGLED_STAGE}" == single_vehicle ]]; then
        CHECKPOINTS+="${TRAIN_RUN}/train/${SINGLE_VEHICLE_UPSTREAM_STAGE}/${model}/best_model.pt"
      elif [[ "${DISENTANGLED_STAGE}" == control_residual ]]; then
        CHECKPOINTS+="${TRAIN_RUN}/train/sensor_only/${model}/best_model.pt"
      else
        CHECKPOINTS+="${TRAIN_RUN}/train/${DISENTANGLED_STAGE}/${model}/best_model.pt"
      fi
    else
      CHECKPOINTS+="${TRAIN_RUN}/train/${VARIANT}/${model}/best_model.pt"
    fi
  done
fi
if [[ "${VARIANT}" == native ]]; then
  TEAM_AGENT=${NATIVE_TEAM_AGENT}
  SPATIAL_PATHS=
  PLACEMENT_PATHS=
  PLACEMENT_VARIANT=
  DISENTANGLED_PATHS=
elif [[ "${VARIANT}" == post_only ]]; then
  TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_spatial_calibration_bench2drive_agent.py
  SPATIAL_PATHS=${CHECKPOINTS}
  PLACEMENT_PATHS=
  PLACEMENT_VARIANT=
  DISENTANGLED_PATHS=
elif [[ "${VARIANT}" == disentangled ]]; then
  if [[ "${DISENTANGLED_STAGE}" == single_vehicle ]]; then
    TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_single_expert_vehicle_bench2drive_agent.py
  elif [[ "${DISENTANGLED_STAGE}" == control_residual ]]; then
    TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_control_residual_bench2drive_agent.py
  elif [[ "${DISENTANGLED_STAGE}" == vehicle ]]; then
    TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_disentangled_sensor_feature_vehicle_bench2drive_agent.py
  else
    TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_disentangled_sensor_feature_bench2drive_agent.py
  fi
  SPATIAL_PATHS=
  PLACEMENT_PATHS=
  PLACEMENT_VARIANT=
  DISENTANGLED_PATHS=${CHECKPOINTS}
else
  TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_se3_placement_bench2drive_agent.py
  SPATIAL_PATHS=
  PLACEMENT_PATHS=${CHECKPOINTS}
  PLACEMENT_VARIANT=${VARIANT}
  DISENTANGLED_PATHS=
fi

LOG=${RUN_DIR}/worker_gpu${GPU}.log
mkdir -p "${RUN_DIR}/results" "${RUN_DIR}/metric_data" "${RUN_DIR}/attempts" /tmp/runtime-jovyan
exec >> >(tee -a "${LOG}") 2>&1

export DISPLAY=:1 SDL_VIDEODRIVER=x11 XDG_RUNTIME_DIR=/tmp/runtime-jovyan
export PATH="$(dirname "${PY}"):${PATH}"
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${RUNTIME_ROOT}/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_LAYER_PATH="${RUNTIME_ROOT}/usr/share/vulkan/implicit_layer.d"
export PYTHON_EGG_CACHE="${HOME_ROOT}/.cache/python-eggs-se3-placement-d20-${VARIANT}"
export PYTHONUNBUFFERED=1 CARLA_ROOT GARAGE_ROOT ADAPTER_ROOT
export CARLA_SERVER_ARGS=${CARLA_SERVER_ARGS:-"-fps=10 -quality-level=Low"}
export WORK_DIR="${B2D_ROOT}" SCENARIO_RUNNER_ROOT="${B2D_ROOT}/scenario_runner"
export PYTHONPATH="${ADAPTER_ROOT}/scripts/bench2drive_overrides:${DATA_ROOT}/runtime/carla_py310:${CARLA_ROOT}/PythonAPI/carla:${ADAPTER_ROOT}:${ADAPTER_ROOT}/scripts:${GARAGE_ROOT}:${GARAGE_ROOT}/team_code:${B2D_ROOT}/leaderboard:${B2D_ROOT}/scenario_runner:${PYTHONPATH:-}"
export IS_BENCH2DRIVE=True DEBUG_CHALLENGE=0 RECORD_PATH=""
export EGO_VEHICLE_MODEL
export TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth
export TFPP_SENSOR_RIG_JSON="${RIG_JSON}" TFPP_SENSOR_CAMERA=front TFPP_SENSOR_LIDAR=top
export TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${SPATIAL_PATHS}"
export TFPP_ENSEMBLE_SE3_PLACEMENT_CHECKPOINTS="${PLACEMENT_PATHS}"
export TFPP_SE3_PLACEMENT_VARIANT="${PLACEMENT_VARIANT}"
export TFPP_ENSEMBLE_DISENTANGLED_CHECKPOINTS="${DISENTANGLED_PATHS}"
if [[ "${DISENTANGLED_STAGE}" == sensor_only || "${DISENTANGLED_STAGE}" == control_residual || ( "${DISENTANGLED_STAGE}" == single_vehicle && "${SINGLE_VEHICLE_UPSTREAM_STAGE}" == sensor_only ) ]]; then
  export TFPP_DISENTANGLED_DISABLE_POST=1
else
  export TFPP_DISENTANGLED_DISABLE_POST=0
fi
if [[ "${DISENTANGLED_STAGE}" == single_vehicle ]]; then
  export TFPP_SINGLE_EXPERT_VEHICLE_CHECKPOINT="${SINGLE_VEHICLE_CHECKPOINT}"
  if [[ "${SINGLE_VEHICLE_UPSTREAM_STAGE}" == post ]]; then
    export TFPP_SINGLE_EXPERT_EXPECTED_UPSTREAM=sensor_post
  else
    export TFPP_SINGLE_EXPERT_EXPECTED_UPSTREAM=sensor_only
  fi
else
  unset TFPP_SINGLE_EXPERT_VEHICLE_CHECKPOINT TFPP_SINGLE_EXPERT_EXPECTED_UPSTREAM || true
fi
if [[ "${DISENTANGLED_STAGE}" == control_residual ]]; then
  export TFPP_CONTROL_RESIDUAL_CHECKPOINT="${CONTROL_RESIDUAL_CHECKPOINT}"
  export TFPP_CONTROL_RESIDUAL_TRACE="${RUN_DIR}/traces/control_residual_gpu${GPU}.jsonl"
else
  unset TFPP_CONTROL_RESIDUAL_CHECKPOINT TFPP_CONTROL_RESIDUAL_TRACE || true
fi
unset TFPP_ADAPTER_CHECKPOINT TFPP_FEATURE_THEN_FUSION_ADAPTER_CHECKPOINT \
  TFPP_CALIBRATION_CONDITIONER_CHECKPOINT TFPP_VEHICLE_RESPONSE_ADAPTER \
  TFPP_PAIRED_DYNAMICS_CHECKPOINT TFPP_VEHICLE_DYNAMICS_CHECKPOINT \
  TFPP_OUTPUT_RESIDUAL_CHECKPOINT B2D_EXTERNAL_CARLA B2D_EXTERNAL_CARLA_PORT || true

for required in "${PY}" "${CARLA_ROOT}/CarlaUE4.sh" "${TEAM_AGENT}" \
  "${TEAM_CONFIG}/config.json" "${RIG_JSON}" "${PANEL_DIR}/tasks.tsv" \
  "${PANEL_DIR}/PANEL_SHA256.txt" "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh"; do
  [[ -s "${required}" ]] || { echo "missing: ${required}"; exit 2; }
done
if [[ "${DISENTANGLED_STAGE}" == single_vehicle && ! -s "${SINGLE_VEHICLE_CHECKPOINT}" ]]; then
  echo "missing: ${SINGLE_VEHICLE_CHECKPOINT}" >&2
  exit 2
fi
if [[ "${DISENTANGLED_STAGE}" == control_residual && ! -s "${CONTROL_RESIDUAL_CHECKPOINT}" ]]; then
  echo "missing: ${CONTROL_RESIDUAL_CHECKPOINT}" >&2
  exit 2
fi
IFS=: read -r -a checkpoint_array <<< "${CHECKPOINTS}"
if [[ "${VARIANT}" != native ]]; then
  for checkpoint in "${checkpoint_array[@]}"; do [[ -s "${checkpoint}" ]] || { echo "missing: ${checkpoint}"; exit 2; }; done
fi
task_count=$(awk 'NF {count++} END {print count+0}' "${PANEL_DIR}/tasks.tsv")
(( task_count == EXPECTED_TASKS )) || {
  echo "task count mismatch: expected=${EXPECTED_TASKS} actual=${task_count}" >&2
  exit 2
}

cleanup_port() {
  local pids actual_port
  for ((actual_port=PORT; actual_port<=PORT+15; actual_port++)); do
    pids=$(pgrep -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${actual_port}([[:space:]]|$)" || true)
    [[ -z "${pids}" ]] || kill ${pids} 2>/dev/null || true
  done
  sleep 5
  for ((actual_port=PORT; actual_port<=PORT+15; actual_port++)); do
    pids=$(pgrep -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${actual_port}([[:space:]]|$)" || true)
    [[ -z "${pids}" ]] || kill -9 ${pids} 2>/dev/null || true
  done
}
trap cleanup_port EXIT
trap 'cleanup_port; exit 130' HUP INT TERM

valid_result() {
  "${PY}" - "$1" <<'PY'
import json, sys
try:
    records = json.load(open(sys.argv[1], encoding="utf-8"))["_checkpoint"]["records"]
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if len(records) == 1 else 1)
PY
}

write_summary() {
  "${PY}" - "$1" "$2" "$3" "$4" "$5" <<'PY'
import csv, json, sys
result, output, key, group, attempts = sys.argv[1:]
record = json.load(open(result, encoding="utf-8"))["_checkpoint"]["records"][0]
scores = record.get("scores", {})
route = float(scores.get("score_route", 0.0))
penalty = float(scores.get("score_penalty", 0.0))
composed = float(scores.get("score_composed", 0.0))
outcome = "PASS" if route >= 99.999 and penalty >= 0.999999 and composed >= 99.999 else "FAIL"
row = {
    "mission": key, "group": group, "route_id": record.get("route_id", ""),
    "town": record.get("town_name", ""), "scenario": record.get("scenario_name", ""),
    "weather": record.get("weather_id", ""), "outcome": outcome,
    "status": record.get("status", ""), "score_route": route,
    "score_penalty": penalty, "score_composed": composed,
    "num_infractions": record.get("num_infractions", 0), "attempts": attempts,
}
with open(output, "a", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(row), delimiter="\t")
    if handle.tell() == 0: writer.writeheader()
    writer.writerow(row)
PY
}

queue=${RUN_DIR}/queue
mkdir -p "${queue}/claims" "${queue}/done" "${queue}/attempts"
summary=${RUN_DIR}/summary_gpu${GPU}.tsv
[[ -e "${summary}" ]] || : > "${summary}"

claim_next() {
  (
    flock -x 9
    "${PY}" - "${PANEL_DIR}/tasks.tsv" "${queue}" "${GPU}" "$$" <<'PY'
import os, sys, time
from pathlib import Path
tasks, queue, gpu, pid = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
now = time.time()
for line in tasks.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    key, route_xml = line.split("\t", 1)
    done = queue / "done" / f"{key}.done"
    claim = queue / "claims" / f"{key}.claim"
    if done.exists():
        continue
    if claim.exists():
        try:
            fields = dict(item.split("=", 1) for item in claim.read_text().splitlines() if "=" in item)
            owner = int(fields.get("pid", "-1"))
            alive = owner > 0 and Path(f"/proc/{owner}").exists()
            age = now - claim.stat().st_mtime
        except Exception:
            alive, age = False, 10**9
        if alive or age < 2400:
            continue
        claim.unlink(missing_ok=True)
    claim.write_text(f"gpu={gpu}\npid={pid}\nclaimed={int(now)}\n", encoding="utf-8")
    print(f"{key}\t{route_xml}")
    break
PY
  ) 9>"${queue}/queue.lock"
}

echo "[$(date --iso-8601=seconds)] B2D worker start variant=${VARIANT} stage=${DISENTANGLED_STAGE} vehicle=${EGO_VEHICLE_MODEL} gpu=${GPU} tasks=${EXPECTED_TASKS} panel=$(cat "${PANEL_DIR}/PANEL_SHA256.txt")"
infra_exhausted=0
while true; do
  task=$(claim_next)
  if [[ -z "${task}" ]]; then
    valid_done_count=$(grep -l '^result=valid$' "${queue}"/done/*.done 2>/dev/null | wc -l)
    if (( valid_done_count >= EXPECTED_TASKS )); then break; fi
    unresolved_count=$(grep -lE '^result=(infra_exhausted|outer_timeout)$' \
      "${queue}"/done/*.done 2>/dev/null | wc -l)
    if (( unresolved_count > 0 )); then
      echo "[$(date --iso-8601=seconds)] INCOMPLETE ${unresolved_count} route(s) require a separate rescue; all remaining missions were processed"
      exit 8
    fi
    sleep 10
    continue
  fi
  key=${task%%$'\t'*}
  route_xml=${task#*$'\t'}
  claim=${queue}/claims/${key}.claim
  done_file=${queue}/done/${key}.done
  group=${key%%_n*}
  result=${RUN_DIR}/results/${key}.json
  metric=${RUN_DIR}/metric_data/${key}
  mkdir -p "${metric}"
  success=0
  outer_timeout=0
  max_attempts=$((MAX_INFRA_RETRIES + 1))
  for ((attempt=1; attempt<=max_attempts; attempt++)); do
    echo "${attempt}" > "${queue}/attempts/${key}.count"
    echo "[$(date --iso-8601=seconds)] START key=${key} attempt=${attempt}/${max_attempts} gpu=${GPU}"
    cleanup_port
    rm -f "${result}"
    attempt_log=${RUN_DIR}/attempts/${key}.attempt${attempt}.gpu${GPU}.log
    : > "${attempt_log}"
    set +e
    setsid env SAVE_PATH="${metric}" timeout --kill-after=90s "${ROUTE_TIMEOUT_SEC}s" \
      bash "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh" \
        "${PORT}" "${TM_PORT}" True "${route_xml}" "${TEAM_AGENT}" "${TEAM_CONFIG}" \
        "${result}" "${metric}" traj "${GPU}" \
        > >(tee -a "${attempt_log}") 2>&1 &
    eval_pid=$!
    seen_server=0
    missing_ticks=0
    server_failed=0
    while kill -0 "${eval_pid}" 2>/dev/null; do
      if grep -qE 'Engine crash handling finished|CommonUnixCrashHandler: Signal=11|CARLA server crashed' \
          "${attempt_log}" 2>/dev/null; then
        echo "[$(date --iso-8601=seconds)] CARLA_CRASH_LOG_DETECTED key=${key}; aborting evaluator for immediate retry"
        server_failed=1
        break
      fi
      server_pids=$(pgrep -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${PORT}([[:space:]]|$)" || true)
      if [[ -n "${server_pids}" ]]; then
        seen_server=1
        missing_ticks=0
      elif (( seen_server )); then
        missing_ticks=$((missing_ticks + 1))
        if (( missing_ticks >= 2 )); then
          echo "[$(date --iso-8601=seconds)] CARLA_EXIT_DETECTED key=${key}; aborting evaluator for immediate retry"
          server_failed=1
          break
        fi
      fi
      sleep 5
    done
    if (( server_failed )); then
      kill -TERM -- -"${eval_pid}" 2>/dev/null || true
      sleep 3
      kill -KILL -- -"${eval_pid}" 2>/dev/null || true
      wait "${eval_pid}" 2>/dev/null || true
      rc=91
    else
      wait "${eval_pid}"
      rc=$?
    fi
    set -e
    cleanup_port
    if valid_result "${result}"; then
      write_summary "${result}" "${summary}" "${key}" "${group}" "${attempt}"
      printf 'result=valid\ngpu=%s\nattempt=%s\n' "${GPU}" "${attempt}" > "${done_file}"
      rm -f "${claim}"
      echo "[$(date --iso-8601=seconds)] VALID_RESULT key=${key} rc=${rc}; policy outcome counted once"
      success=1
      break
    fi
    if [[ "${PAPER_EVAL_MODE}" == "1" && "${rc}" -eq 124 ]]; then
      (
        flock -x 9
        review_file=${RUN_DIR}/PAPER_UNRESOLVED_TIMEOUTS.tsv
        [[ -s "${review_file}" ]] || printf 'route\tgpu\tattempt\ttimeout_sec\ttime\n' > "${review_file}"
        printf '%s\t%s\t%s\t%s\t%s\n' \
          "${key}" "${GPU}" "${attempt}" "${ROUTE_TIMEOUT_SEC}" "$(date --iso-8601=seconds)" \
          >> "${review_file}"
      ) 9>"${RUN_DIR}/paper_timeout_review.lock"
      rm -f "${result}"
      outer_timeout=1
      echo "[$(date --iso-8601=seconds)] PAPER_ROUTE_UNRESOLVED key=${key}: outer emergency timeout fired; continuing with the next mission"
      break
    fi
    rm -f "${result}"
    echo "[$(date --iso-8601=seconds)] INFRA_INVALID key=${key} rc=${rc} attempt=${attempt}/${max_attempts}"
    (( attempt == max_attempts )) || sleep 15
  done
  if (( ! success )); then
    if (( outer_timeout )); then
      printf '%s\n' "${key}" >> "${RUN_DIR}/OUTER_TIMEOUT_UNRESOLVED_gpu${GPU}.txt"
      printf 'result=outer_timeout\ngpu=%s\nattempt=%s\n' \
        "${GPU}" "${attempt}" > "${done_file}"
    else
      printf '%s\n' "${key}" >> "${RUN_DIR}/INFRA_EXHAUSTED_gpu${GPU}.txt"
      printf 'result=infra_exhausted\ngpu=%s\nattempt=%s\n' \
        "${GPU}" "${max_attempts}" > "${done_file}"
    fi
    rm -f "${claim}"
    infra_exhausted=1
  fi
done

if (( infra_exhausted )); then
  echo "[$(date --iso-8601=seconds)] FAILED infrastructure retries exhausted"
  exit 8
fi
rows=$(awk 'END {print NR-1}' "${summary}")
date --iso-8601=seconds > "${RUN_DIR}/GPU${GPU}_COMPLETE"
echo "[$(date --iso-8601=seconds)] WORKER_COMPLETE variant=${VARIANT} gpu=${GPU} rows=${rows}"
