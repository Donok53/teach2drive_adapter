#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
COLLECTION_RUN=${COLLECTION_RUN:-${ROOT}/runs/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1_collect}
EXPECTED_ROUTES=${EXPECTED_ROUTES:-421}
POLL_SEC=${POLL_SEC:-60}
QUEUE=${COLLECTION_RUN}/queue
WAIT_LOG=${COLLECTION_RUN}/wait_then_train_se3_placement.log

mkdir -p "${COLLECTION_RUN}"
exec > >(tee -a "${WAIT_LOG}") 2>&1

while true; do
  done_count=$(find "${QUEUE}/done" -maxdepth 1 -name 'route_*.done' 2>/dev/null | wc -l)
  skip_count=$(find "${QUEUE}/skipped" -maxdepth 1 -name 'route_*.skip' 2>/dev/null | wc -l)
  claim_count=$(find "${QUEUE}/claims" -maxdepth 1 -name 'route_*.claim' 2>/dev/null | wc -l)
  printf '[%s] collection done=%d/%d skipped=%d active_claims=%d\n' \
    "$(date --iso-8601=seconds)" "${done_count}" "${EXPECTED_ROUTES}" \
    "${skip_count}" "${claim_count}"
  if (( skip_count > 0 )); then
    printf '[%s] BLOCKED: skipped routes exist; refusing to train an incomplete corpus\n' \
      "$(date --iso-8601=seconds)"
    exit 3
  fi
  if (( done_count == EXPECTED_ROUTES && claim_count == 0 )); then
    break
  fi
  sleep "${POLL_SEC}"
done

printf '[%s] collection route queue complete; running fail-closed validation\n' \
  "$(date --iso-8601=seconds)"
exec bash "${CODE}/scripts/run_tesla_se3_placement_ablation_train_gist.sh"
