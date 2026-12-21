#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT=/home/jovyan/dataset/byeongjae
MAIN_RUN=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_220_gist_valid_v1_20260826
SHARD2_RUN=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_shard2_gist_helper_20260826
SHARD3_RUN=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_shard3_gist_helpers_20260826
RETRY_ROOT=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_skipped7_retry_gist_20260826
RUNNER=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826/scripts/retry_tesla_skipped_routes_worker_gist.sh
LOG=${RETRY_ROOT}/queue.log

mkdir -p "${RETRY_ROOT}"
printf '[%s] queued: waiting for all current Tesla shards to complete\n' "$(date --iso-8601=seconds)" | tee -a "${LOG}"
while [[ ! -s "${MAIN_RUN}/SHARD0_COMPLETE" || \
         ! -s "${MAIN_RUN}/SHARD1_COMPLETE" || \
         ! -s "${SHARD2_RUN}/SHARD2_COMPLETE" || \
         ! -s "${SHARD3_RUN}/HEAD_COMPLETE" || \
         ! -s "${SHARD3_RUN}/TAIL_COMPLETE" ]]; do
  sleep 30
done

sleep 20
printf '[%s] main pass complete; launching seven isolated retries on four GPUs\n' "$(date --iso-8601=seconds)" | tee -a "${LOG}"
tmux new-session -d -s b2d_tesla_retry7_gpu0 "${RUNNER} 0 30900 50900 23700 23930"
tmux new-session -d -s b2d_tesla_retry7_gpu1 "${RUNNER} 1 30901 50901 23901 24078"
tmux new-session -d -s b2d_tesla_retry7_gpu2 "${RUNNER} 2 30902 50902 23910 24098"
tmux new-session -d -s b2d_tesla_retry7_gpu3 "${RUNNER} 3 30903 50903 23918"
date --iso-8601=seconds > "${RETRY_ROOT}/LAUNCHED"
