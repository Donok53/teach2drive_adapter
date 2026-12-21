#!/usr/bin/env bash
set -euo pipefail

SHARD2_RUN=/home/jovyan/dataset/byeongjae/runs/eval_bench2drive_tesla_shifted_se3_shard2_gist_helper_20260826
RUNNER=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826/scripts/run_tesla_shifted_se3_full_shard_gist.sh
QUEUE_LOG=/home/jovyan/dataset/byeongjae/runs/eval_bench2drive_tesla_shifted_se3_220_gist_valid_v1_20260826/logs/shard1_queue.log

mkdir -p "$(dirname "${QUEUE_LOG}")"
printf '[%s] waiting for valid shard2 on GIST GPU2 to complete\n' "$(date --iso-8601=seconds)" | tee -a "${QUEUE_LOG}"
while [[ ! -s "${SHARD2_RUN}/SHARD2_COMPLETE" ]]; do
  sleep 20
done
sleep 10
printf '[%s] shard2 complete; starting fresh shard1 on GIST GPU2\n' "$(date --iso-8601=seconds)" | tee -a "${QUEUE_LOG}"
exec bash "${RUNNER}" 1 2 30800 50800 >> "${QUEUE_LOG}" 2>&1
