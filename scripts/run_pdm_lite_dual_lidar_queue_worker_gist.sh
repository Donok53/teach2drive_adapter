#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?GPU index required}
PORT=${2:?CARLA port required}
TM_PORT=${3:?traffic-manager port required}

HOME_ROOT=/home/jovyan
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
OUTPUT_ROOT=${DATA_ROOT}/datasets/pdm_lite_tesla_paired_rgb_dual_lidar_8town_3h
WORK_ROOT=${DATA_ROOT}/runs/pdm_lite_tesla_paired_rgb_dual_lidar_8town_3h_collect
QUEUE=${WORK_ROOT}/queue
LOG=${WORK_ROOT}/worker_gpu${GPU}.log
ROUTE_XML=${ROUTE_XML:-${DATA_ROOT}/runs/pdm_lite_tesla_front_triplet_shifted_full_collect/routes/pdm_lite_tesla_front_triplet_shifted_full_routes.xml}
CONFIG=configs/collect_tesla_pdm_lite_paired_rgb_dual_lidar_8town_3h.sh
TARGET_FRAMES=${TARGET_FRAMES:-43200}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-8}
ROUTE_TIMEOUT_SEC=${ROUTE_TIMEOUT_SEC:-7200}
MAX_CONSECUTIVE_FAILURES=${MAX_CONSECUTIVE_FAILURES:-2}
DEFER_SEC=${DEFER_SEC:-3600}

mkdir -p "${QUEUE}/claims" "${QUEUE}/done" "${QUEUE}/attempts" \
  "${QUEUE}/streaks" "${QUEUE}/deferred" "${QUEUE}/skipped" "${OUTPUT_ROOT}/results" \
  "${OUTPUT_ROOT}/data" "${OUTPUT_ROOT}/partial_failed" \
  "${WORK_ROOT}/logs" "${WORK_ROOT}/staging/gpu${GPU}"
exec >> >(tee -a "${LOG}") 2>&1

route_total=$(python3 - "${ROUTE_XML}" <<'PY'
import sys, xml.etree.ElementTree as ET
print(len(ET.parse(sys.argv[1]).getroot().findall("route")))
PY
)
(( route_total > 0 )) || { echo "route corpus is empty: ${ROUTE_XML}"; exit 2; }

cleanup_port() {
  local pids
  pids=$(pgrep -f "carla-rpc-port=${PORT}([[:space:]]|$)" || true)
  [[ -z "${pids}" ]] || kill ${pids} 2>/dev/null || true
  sleep 3
  pids=$(pgrep -f "carla-rpc-port=${PORT}([[:space:]]|$)" || true)
  [[ -z "${pids}" ]] || kill -9 ${pids} 2>/dev/null || true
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
    python3 - "${QUEUE}" "${route_total}" "${GPU}" "$$" "${TARGET_FRAMES}" <<'PY'
import os, sys, time
from pathlib import Path
queue, total, gpu, pid, target_frames = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])

frames = 0
for marker in (queue / "done").glob("route_*.done"):
    try:
        fields = dict(x.split("=", 1) for x in marker.read_text().splitlines() if "=" in x)
        if "frames" in fields:
            frames += int(fields["frames"])
        else:
            frames += len(list((Path(fields["data"]) / "measurements").glob("*.json.gz")))
    except Exception:
        pass
if frames >= target_frames:
    raise SystemExit(0)

now = time.time()
for index in range(total):
    done = queue / "done" / f"route_{index:03d}.done"
    skipped = queue / "skipped" / f"route_{index:03d}.skip"
    claim = queue / "claims" / f"route_{index:03d}.claim"
    deferred = queue / "deferred" / f"route_{index:03d}.until"
    if done.exists() or skipped.exists():
        continue
    if deferred.exists():
        try:
            until = int(deferred.read_text().strip())
        except Exception:
            until = 0
        if now < until:
            continue
        deferred.unlink(missing_ok=True)
    if claim.exists():
        try:
            fields = dict(x.split("=", 1) for x in claim.read_text().splitlines() if "=" in x)
            owner = int(fields.get("pid", "-1"))
            age = now - claim.stat().st_mtime
            alive = owner > 0 and Path(f"/proc/{owner}").exists()
        except Exception:
            alive, age = False, 10**9
        if alive or age < 1800:
            continue
        claim.unlink(missing_ok=True)
    claim.write_text(f"gpu={gpu}\npid={pid}\nclaimed={int(now)}\n")
    print(index)
    break
PY
  ) 9>"${QUEUE}/queue.lock"
}

collected_frames() {
  python3 - "${QUEUE}" <<'PY'
import sys
from pathlib import Path
queue = Path(sys.argv[1])
frames = 0
for marker in (queue / "done").glob("route_*.done"):
    try:
        fields = dict(x.split("=", 1) for x in marker.read_text().splitlines() if "=" in x)
        if "frames" in fields:
            frames += int(fields["frames"])
        else:
            frames += len(list((Path(fields["data"]) / "measurements").glob("*.json.gz")))
    except Exception:
        pass
print(frames)
PY
}

checkpoint_timestamp() {
  python3 - "$1" <<'PY'
import json, sys
try:
    records = json.load(open(sys.argv[1]))["_checkpoint"]["records"]
except Exception:
    raise SystemExit(1)
if len(records) != 1 or not records[0].get("timestamp"):
    raise SystemExit(1)
print(records[0]["timestamp"])
PY
}

validate_new_route_data() {
  python3 - "$1" "$2" <<'PY'
import sys
from pathlib import Path
root, timestamp = Path(sys.argv[1]), sys.argv[2]
candidates = [p for p in root.iterdir() if p.is_dir() and p.name.endswith(timestamp)]
for route in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
    counts = {name: len(list((route / name).glob(pattern))) for name, pattern in (
        ("measurements", "*.json.gz"), ("rgb", "*.jpg"),
        ("rgb_canonical", "*.jpg"), ("lidar", "*.laz"),
        ("lidar_shifted", "*.laz"),
    )}
    if min(counts.values(), default=0) > 0 and len(set(counts.values())) == 1:
        print(route)
        raise SystemExit(0)
raise SystemExit(1)
PY
}

echo "[$(date --iso-8601=seconds)] worker start gpu=${GPU} ports=${PORT}/${TM_PORT} routes=${route_total} target_frames=${TARGET_FRAMES}"
while true; do
  route=$(claim_next)
  if [[ -z "${route}" ]]; then
    frames=$(collected_frames)
    if (( frames >= TARGET_FRAMES )); then
      echo "[$(date --iso-8601=seconds)] target duration complete frames=${frames}/${TARGET_FRAMES}"
      break
    fi
    sleep 20
    continue
  fi

  claim="${QUEUE}/claims/route_$(printf '%03d' "${route}").claim"
  done_file="${QUEUE}/done/route_$(printf '%03d' "${route}").done"
  attempt_file="${QUEUE}/attempts/route_$(printf '%03d' "${route}").count"
  streak_file="${QUEUE}/streaks/route_$(printf '%03d' "${route}").count"
  deferred_file="${QUEUE}/deferred/route_$(printf '%03d' "${route}").until"
  attempts=$(($(cat "${attempt_file}" 2>/dev/null || echo 0) + 1))
  echo "${attempts}" > "${attempt_file}"
  checkpoint="${OUTPUT_ROOT}/results/route_$(printf '%03d' "${route}").json"
  debug="${OUTPUT_ROOT}/results/route_$(printf '%03d' "${route}")_live.txt"
  carla_log="${WORK_ROOT}/logs/carla_gpu${GPU}_route$(printf '%03d' "${route}").log"
  started=$(date +%s)
  attempt_root="${WORK_ROOT}/staging/gpu${GPU}/route_$(printf '%03d' "${route}")/attempt_${attempts}_${started}"
  mkdir -p "${attempt_root}/data" "${attempt_root}/results"
  echo "[$(date --iso-8601=seconds)] CLAIM route=${route} attempt=${attempts} gpu=${GPU}"
  cleanup_port
  set +e
  timeout --kill-after=60s "${ROUTE_TIMEOUT_SEC}s" env \
    PY="${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python" HOST=127.0.0.1 \
    PORT="${PORT}" TM_PORT="${TM_PORT}" CARLA_GRAPHICS_ADAPTER="${GPU}" \
    CARLA_ROOT="${DATA_ROOT}/carla-simulator" \
    GARAGE_ROOT="${HOME_ROOT}/teach2drive/workspace/carla_garage" \
    OUTPUT_ROOT="${attempt_root}" WORK_ROOT="${WORK_ROOT}" \
    ROUTE_SUBSET_XML="${ROUTE_XML}" ROUTES_SUBSET="${route}" \
    CHECKPOINT_ENDPOINT="${checkpoint}" DEBUG_CHECKPOINT="${debug}" \
    CARLA_LOG="${carla_log}" COLLECT_CONFIG="${CONFIG}" FORCE_RESTART_CARLA=1 \
    NVIDIA_RUNTIME_ROOT="${HOME_ROOT}/nvidia-runtime-575" \
    CARLA_PYTHONPATH_OVERRIDE="${DATA_ROOT}/runtime/carla_py310" \
    CARLA_DISPLAY=:1 CARLA_SDL_VIDEODRIVER=x11 \
    bash "${ADAPTER_ROOT}/configs/collect_autocarla_server.sh" &
  route_pid=$!
  fatal_carla=0
  while kill -0 "${route_pid}" 2>/dev/null; do
    sleep 10
    if [[ -f "${carla_log}" ]] && grep -aqE \
      'Signal 11 caught|GameThread timed out waiting for RenderThread|Engine crash handling finished' \
      "${carla_log}"; then
      echo "[$(date --iso-8601=seconds)] CARLA_FATAL route=${route}; stopping attempt immediately"
      fatal_carla=1
      kill -TERM "${route_pid}" 2>/dev/null || true
      break
    fi
  done
  wait "${route_pid}"
  rc=$?
  if (( fatal_carla )); then
    rc=139
  fi
  set -e
  cleanup_port

  if timestamp=$(checkpoint_timestamp "${checkpoint}") && \
      route_dir=$(validate_new_route_data "${attempt_root}/data" "${timestamp}"); then
    final_route_dir="${OUTPUT_ROOT}/data/$(basename "${route_dir}")"
    mv "${route_dir}" "${final_route_dir}"
    route_frames=$(find "${final_route_dir}/measurements" -name '*.json.gz' | wc -l)
    printf 'route=%s\ngpu=%s\nattempt=%s\ndata=%s\nframes=%s\ncompleted=%s\n' \
      "${route}" "${GPU}" "${attempts}" "${final_route_dir}" "${route_frames}" \
      "$(date --iso-8601=seconds)" > "${done_file}"
    rm -f "${claim}" "${streak_file}" "${deferred_file}"
    echo "[$(date --iso-8601=seconds)] DONE route=${route} rc=${rc} data=${final_route_dir}"
  else
    rm -f "${claim}" "${checkpoint}" "${debug}"
    quarantine="${OUTPUT_ROOT}/partial_failed/route_$(printf '%03d' "${route}")/$(basename "${attempt_root}")"
    mkdir -p "$(dirname "${quarantine}")"
    mv "${attempt_root}" "${quarantine}"
    streak=$(($(cat "${streak_file}" 2>/dev/null || echo 0) + 1))
    echo "${streak}" > "${streak_file}"
    echo "[$(date --iso-8601=seconds)] INFRA_RETRY route=${route} rc=${rc} attempt=${attempts} streak=${streak} quarantine=${quarantine}"
    if (( streak >= MAX_CONSECUTIVE_FAILURES || attempts >= MAX_ATTEMPTS )); then
      until=$(($(date +%s) + DEFER_SEC))
      echo "${until}" > "${deferred_file}"
      echo 0 > "${streak_file}"
      echo "[$(date --iso-8601=seconds)] DEFER route=${route} until=$(date -d "@${until}" --iso-8601=seconds); moving to next route"
    fi
    sleep 10
  fi
done

date --iso-8601=seconds > "${WORK_ROOT}/GPU${GPU}_COMPLETE"
