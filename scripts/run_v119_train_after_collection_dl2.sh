#!/usr/bin/env bash
set -euo pipefail

HOST_WORK_ROOT=${HOST_WORK_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
HOST_T2D_ROOT=${HOST_T2D_ROOT:-${HOST_WORK_ROOT}/teach2drive}
HOST_ADAPTER_ROOT=${HOST_ADAPTER_ROOT:-${HOST_T2D_ROOT}/code/teach2drive_adapter}
HOST_DATA_ROOT=${HOST_DATA_ROOT:-${HOST_T2D_ROOT}/data}
IMAGE=${IMAGE:-teach2drive-eval-py310:dl2}
COLLECT_PREFIX=${COLLECT_PREFIX:-collect_v119_onpolicy_shadow_seed0_20260823}
RUN_NAME=${RUN_NAME:-train_v119_high_level_intent_20260823}
EXPECTED_PER_PART=${EXPECTED_PER_PART:-10}
POLL_SECONDS=${POLL_SECONDS:-30}

part0=${HOST_DATA_ROOT}/runs/${COLLECT_PREFIX}_part0
part1=${HOST_DATA_ROOT}/runs/${COLLECT_PREFIX}_part1
output_root=${HOST_DATA_ROOT}/runs/${RUN_NAME}
mkdir -p "${output_root}"

completed_rows() {
  local summary=$1
  if [[ ! -f "${summary}" ]]; then
    echo 0
    return
  fi
  local rows
  rows=$(wc -l < "${summary}")
  echo $((rows > 0 ? rows - 1 : 0))
}

while true; do
  count0=$(completed_rows "${part0}/summary.tsv")
  count1=$(completed_rows "${part1}/summary.tsv")
  printf '[%s] completed part0=%s/%s part1=%s/%s\n' \
    "$(date --iso-8601=seconds)" "${count0}" "${EXPECTED_PER_PART}" \
    "${count1}" "${EXPECTED_PER_PART}"
  if ((count0 >= EXPECTED_PER_PART && count1 >= EXPECTED_PER_PART)); then
    break
  fi
  if ! pgrep -f 'run_v119_onpolicy_shadow_collection_dl2.sh' >/dev/null; then
    echo "Collectors stopped before both partitions completed" >&2
    exit 1
  fi
  sleep "${POLL_SECONDS}"
done

docker run --rm --gpus device=0 --ipc=host \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e PYTHONPATH=/data/users/byeongjae/code/teach2drive_adapter \
  -v "${HOST_T2D_ROOT}/code:/data/users/byeongjae/code" \
  -v "${HOST_DATA_ROOT}:/data/dataset/byeongjae" \
  "${IMAGE}" \
  python -m teach2drive_adapter.train_high_level_intent_v119 \
    --trace "/data/dataset/byeongjae/runs/${COLLECT_PREFIX}_part0/traces/onpolicy_oracle.jsonl" \
    --trace "/data/dataset/byeongjae/runs/${COLLECT_PREFIX}_part1/traces/onpolicy_oracle.jsonl" \
    --output "/data/dataset/byeongjae/runs/${RUN_NAME}/high_level_intent_v119.pt" \
    --ensemble-size 3 --epochs 100 --patience 12 --batch-size 1024 --device cuda

sha256sum "${output_root}/high_level_intent_v119.pt" > "${output_root}/sha256.txt"
printf '[%s] training complete\n' "$(date --iso-8601=seconds)"
