#!/usr/bin/env bash
set -u

RUN_DIR=/home/jovyan/dataset/byeongjae/runs/eval_bench2drive_tfv5_tesla_shifted_se3_clean_220_gist_4gpu_20260828
WORKER=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826/scripts/run_tesla_shifted_se3_bench2drive_tf5_clean_gist.sh
LOG=${RUN_DIR}/master_supervisor.log
POLL_SEC=${POLL_SEC:-60}
RPC_PORTS=(32100 32200 32300 32400)
TM_PORTS=(52100 52200 52300 52400)

mkdir -p "${RUN_DIR}"
exec 9>"${RUN_DIR}/master_supervisor.lock"
flock -n 9 || exit 0

record_count() {
  local shard=$1
  python3 - "${RUN_DIR}/results/bench2drive_${shard}.json" <<'PY'
import json, sys
try:
    print(len(json.load(open(sys.argv[1]))["_checkpoint"]["records"]))
except Exception:
    print(0)
PY
}

owner_gpu() {
  local shard=$1
  local assignment="${RUN_DIR}/assignment_shard${shard}"
  if [[ -s "${assignment}" ]]; then
    tr -dc '0-3' < "${assignment}"
  else
    printf '%s' "${shard}"
  fi
}

start_shard() {
  local shard=$1
  local gpu=$2
  local session="b2d_tf5_clean_gpu${shard}"
  echo "[$(date --iso-8601=seconds)] launch shard${shard} on GPU${gpu} records=$(record_count "${shard}")/55" >> "${LOG}"
  tmux new-session -d -s "${session}" \
    "bash ${WORKER} ${shard} ${gpu} ${RPC_PORTS[$gpu]} ${TM_PORTS[$gpu]}"
}

echo "[$(date --iso-8601=seconds)] master supervisor started" >> "${LOG}"
while true; do
  counts=()
  owners=()
  all_complete=1
  for shard in 0 1 2 3; do
    counts[$shard]=$(record_count "${shard}")
    owners[$shard]=$(owner_gpu "${shard}")
    (( counts[$shard] < 55 )) && all_complete=0
  done

  # GPU2/3 repeatedly stall or crash. Once a reliable GPU has completed its
  # own shard, transfer one unfinished shard to it exclusively.
  # Exclusive ownership avoids concurrent writes to the same checkpoint JSON.
  for free_gpu in 0 1; do
    (( counts[$free_gpu] >= 55 )) || continue
    tmux has-session -t "b2d_tf5_clean_gpu${free_gpu}" 2>/dev/null && continue
    in_use=0
    for shard in 0 1 2 3; do
      if (( counts[$shard] < 55 && owners[$shard] == free_gpu )); then
        in_use=1
      fi
    done
    (( in_use == 0 )) || continue

    target=-1
    priority=-1
    for shard in 0 1 2 3; do
      if (( counts[$shard] < 55 && owners[$shard] >= 2 )); then
        # Move GPU3 work first because its CARLA crashes are deterministic;
        # then move GPU2 work when the next reliable GPU becomes available.
        candidate=$((55 - counts[$shard] + (owners[$shard] == 3 ? 1000 : 0)))
        if (( candidate > priority )); then
          target=$shard
          priority=$candidate
        fi
      fi
    done
    (( target >= 0 )) || continue

    session="b2d_tf5_clean_gpu${target}"
    echo "[$(date --iso-8601=seconds)] steal shard${target}: GPU${owners[$target]} -> GPU${free_gpu}, records=${counts[$target]}/55" >> "${LOG}"
    tmux kill-session -t "${session}" 2>/dev/null || true
    sleep 8
    printf '%s\n' "${free_gpu}" > "${RUN_DIR}/assignment_shard${target}"
    rm -f "${RUN_DIR}/HANDOFF_SHARD${target}"
    owners[$target]=${free_gpu}
    start_shard "${target}" "${free_gpu}"
  done

  for shard in 0 1 2 3; do
    count=${counts[$shard]}
    session="b2d_tf5_clean_gpu${shard}"
    if (( count >= 55 )); then
      continue
    fi
    # A repeatedly crashing GPU2/3 shard waits for GPU0/1 instead of entering
    # an infinite crash/restart loop on the same route.
    if [[ -s "${RUN_DIR}/HANDOFF_SHARD${shard}" ]] && (( owners[$shard] >= 2 )); then
      continue
    fi
    if ! tmux has-session -t "${session}" 2>/dev/null; then
      start_shard "${shard}" "${owners[$shard]}"
    fi
  done
  if (( all_complete == 1 )); then
    echo "[$(date --iso-8601=seconds)] all shards complete" >> "${LOG}"
    exit 0
  fi
  sleep "${POLL_SEC}"
done
