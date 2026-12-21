#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?GPU index required}
PORT=${2:?CARLA port required}
TM_PORT=${3:?traffic-manager port required}

HOME_ROOT=${HOME_ROOT:-/home/jovyan}
ADAPTER_ROOT=${ADAPTER_ROOT:-${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
DATA_ROOT=${DATA_ROOT:-${HOME_ROOT}/dataset/byeongjae}
NAME=${NAME:-pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
OUTPUT_ROOT=${OUTPUT_ROOT:-${DATA_ROOT}/datasets/${NAME}}
WORK_ROOT=${WORK_ROOT:-${DATA_ROOT}/runs/${NAME}_collect}
QUEUE=${QUEUE:-${WORK_ROOT}/queue}
LOG=${LOG:-${WORK_ROOT}/worker_gpu${GPU}.log}
ROUTE_XML=${ROUTE_XML:-${DATA_ROOT}/runs/pdm_lite_tesla_front_triplet_shifted_full_collect/routes/pdm_lite_tesla_front_triplet_shifted_full_routes.xml}
MANIFEST=${MANIFEST:-${OUTPUT_ROOT}/selection_manifest.tsv}
CONFIG=${CONFIG:-configs/collect_tesla_pdm_lite_scenario_balanced_dual_sensor_3h_v1.sh}
AGENT=${AGENT:-${ADAPTER_ROOT}/scripts/pdm_lite_tesla_scenario_balanced_dual_sensor_agent.py}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-8}
ROUTE_TIMEOUT_SEC=${ROUTE_TIMEOUT_SEC:-7200}
MAX_CONSECUTIVE_FAILURES=${MAX_CONSECUTIVE_FAILURES:-2}
DEFER_SEC=${DEFER_SEC:-600}
SHARD_INDEX=${SHARD_INDEX:-0}
SHARD_COUNT=${SHARD_COUNT:-1}

for required in "${ROUTE_XML}" "${MANIFEST}" \
  "${ADAPTER_ROOT}/${CONFIG}" \
  "${AGENT}"; do
  [[ -s "${required}" ]] || { echo "missing: ${required}" >&2; exit 2; }
done
mkdir -p "${QUEUE}/claims" "${QUEUE}/done" "${QUEUE}/attempts" \
  "${QUEUE}/streaks" "${QUEUE}/deferred" "${QUEUE}/skipped" \
  "${OUTPUT_ROOT}/results" "${OUTPUT_ROOT}/data" "${OUTPUT_ROOT}/partial_failed" \
  "${WORK_ROOT}/logs" "${WORK_ROOT}/staging/gpu${GPU}"
exec >> >(tee -a "${LOG}") 2>&1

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
    python3 - "${QUEUE}" "${MANIFEST}" "${GPU}" "$$" "${SHARD_INDEX}" "${SHARD_COUNT}" <<'PY'
import csv, os, sys, time
from pathlib import Path

queue, manifest, gpu, pid = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
shard_index, shard_count = int(sys.argv[5]), int(sys.argv[6])
now = time.time()
with manifest.open(encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream, delimiter="\t"))

for row_index, row in enumerate(rows):
    if row_index % shard_count != shard_index:
        continue
    route_id = int(row["route_id"])
    key = f"route_{route_id:05d}"
    done = queue / "done" / f"{key}.done"
    skipped = queue / "skipped" / f"{key}.skip"
    claim = queue / "claims" / f"{key}.claim"
    deferred = queue / "deferred" / f"{key}.until"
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
            fields = dict(
                line.split("=", 1)
                for line in claim.read_text().splitlines()
                if "=" in line
            )
            owner = int(fields.get("pid", "-1"))
            age = now - claim.stat().st_mtime
            alive = owner > 0 and Path(f"/proc/{owner}").exists()
        except Exception:
            alive, age = False, 10**9
        if alive or age < 1800:
            continue
        claim.unlink(missing_ok=True)
    claim.write_text(
        f"gpu={gpu}\npid={pid}\nclaimed={int(now)}\n"
        f"scenario_type={row['scenario_type']}\ntown={row['town']}\n"
    )
    print(route_id)
    break
PY
  ) 9>"${QUEUE}/queue.lock"
}

queue_counts() {
  python3 - "${QUEUE}" "${MANIFEST}" "${SHARD_INDEX}" "${SHARD_COUNT}" <<'PY'
import csv, sys
from pathlib import Path
queue, manifest = Path(sys.argv[1]), Path(sys.argv[2])
shard_index, shard_count = int(sys.argv[3]), int(sys.argv[4])
with manifest.open(encoding="utf-8") as stream:
    rows = [
        row for index, row in enumerate(csv.DictReader(stream, delimiter="\t"))
        if index % shard_count == shard_index
    ]
done = sum((queue / "done" / f"route_{int(row['route_id']):05d}.done").exists() for row in rows)
skipped = sum((queue / "skipped" / f"route_{int(row['route_id']):05d}.skip").exists() for row in rows)
claims = sum((queue / "claims" / f"route_{int(row['route_id']):05d}.claim").exists() for row in rows)
print(done, skipped, claims, len(rows))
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
candidates = [path for path in root.iterdir() if path.is_dir() and path.name.endswith(timestamp)]
for route in sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True):
    counts = {
        name: len(list((route / name).glob(pattern)))
        for name, pattern in (
            ("measurements", "*.json.gz"),
            ("rgb", "*.jpg"),
            ("rgb_canonical", "*.jpg"),
            ("lidar", "*.laz"),
            ("lidar_canonical", "*.laz"),
        )
    }
    if min(counts.values(), default=0) > 0 and len(set(counts.values())) == 1:
        print(route)
        raise SystemExit(0)
raise SystemExit(1)
PY
}

echo "[$(date --iso-8601=seconds)] worker start gpu=${GPU} ports=${PORT}/${TM_PORT} manifest=${MANIFEST} shard=${SHARD_INDEX}/${SHARD_COUNT}"
while true; do
  route=$(claim_next)
  if [[ -z "${route}" ]]; then
    read -r done_count skipped_count claim_count total_count < <(queue_counts)
    if (( done_count + skipped_count >= total_count )); then
      echo "[$(date --iso-8601=seconds)] manifest complete done=${done_count} skipped=${skipped_count} total=${total_count}"
      break
    fi
    sleep 20
    continue
  fi

  key=route_$(printf '%05d' "${route}")
  claim=${QUEUE}/claims/${key}.claim
  done_file=${QUEUE}/done/${key}.done
  attempt_file=${QUEUE}/attempts/${key}.count
  streak_file=${QUEUE}/streaks/${key}.count
  deferred_file=${QUEUE}/deferred/${key}.until
  attempts=$(($(cat "${attempt_file}" 2>/dev/null || echo 0) + 1))
  echo "${attempts}" > "${attempt_file}"
  checkpoint=${OUTPUT_ROOT}/results/${key}.json
  debug=${OUTPUT_ROOT}/results/${key}_live.txt
  carla_log=${WORK_ROOT}/logs/carla_gpu${GPU}_${key}.log
  started=$(date +%s)
  attempt_root=${WORK_ROOT}/staging/gpu${GPU}/${key}/attempt_${attempts}_${started}
  mkdir -p "${attempt_root}/data" "${attempt_root}/results"
  echo "[$(date --iso-8601=seconds)] CLAIM route=${route} attempt=${attempts} gpu=${GPU}"
  cleanup_port
  set +e
  timeout --kill-after=60s "${ROUTE_TIMEOUT_SEC}s" env \
    PY="${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python" \
    HOST=127.0.0.1 PORT="${PORT}" TM_PORT="${TM_PORT}" \
    CARLA_GRAPHICS_ADAPTER="${GPU}" CARLA_ROOT="${DATA_ROOT}/carla-simulator" \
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
      echo "[$(date --iso-8601=seconds)] CARLA_FATAL route=${route}; stopping attempt"
      fatal_carla=1
      kill -TERM "${route_pid}" 2>/dev/null || true
      break
    fi
  done
  wait "${route_pid}"
  rc=$?
  (( fatal_carla == 0 )) || rc=139
  set -e
  cleanup_port

  if timestamp=$(checkpoint_timestamp "${checkpoint}") && \
      route_dir=$(validate_new_route_data "${attempt_root}/data" "${timestamp}"); then
    final_route_dir=${OUTPUT_ROOT}/data/${key}
    mv "${route_dir}" "${final_route_dir}"
    route_frames=$(find "${final_route_dir}/measurements" -name '*.json.gz' | wc -l)
    printf 'route=%s\ngpu=%s\nattempt=%s\nsource=new\ndata=%s\nframes=%s\ncompleted=%s\n' \
      "${route}" "${GPU}" "${attempts}" "${final_route_dir}" "${route_frames}" \
      "$(date --iso-8601=seconds)" > "${done_file}"
    rm -f "${claim}" "${streak_file}" "${deferred_file}"
    echo "[$(date --iso-8601=seconds)] DONE route=${route} rc=${rc} frames=${route_frames} data=${final_route_dir}"
  else
    rm -f "${claim}" "${checkpoint}" "${debug}"
    quarantine=${OUTPUT_ROOT}/partial_failed/${key}/$(basename "${attempt_root}")
    mkdir -p "$(dirname "${quarantine}")"
    mv "${attempt_root}" "${quarantine}"
    streak=$(($(cat "${streak_file}" 2>/dev/null || echo 0) + 1))
    echo "${streak}" > "${streak_file}"
    echo "[$(date --iso-8601=seconds)] INFRA_RETRY route=${route} rc=${rc} attempt=${attempts} streak=${streak}"
    if (( attempts >= MAX_ATTEMPTS )); then
      printf 'route=%s\nattempts=%s\nlast_rc=%s\n' "${route}" "${attempts}" "${rc}" \
        > "${QUEUE}/skipped/${key}.skip"
      rm -f "${streak_file}" "${deferred_file}"
      echo "[$(date --iso-8601=seconds)] SKIP route=${route} after ${attempts} attempts"
    elif (( streak >= MAX_CONSECUTIVE_FAILURES )); then
      until=$(($(date +%s) + DEFER_SEC))
      echo "${until}" > "${deferred_file}"
      echo 0 > "${streak_file}"
      echo "[$(date --iso-8601=seconds)] DEFER route=${route}; moving to next manifest route"
    fi
    sleep 10
  fi
done

date --iso-8601=seconds > "${WORK_ROOT}/GPU${GPU}_COMPLETE"
