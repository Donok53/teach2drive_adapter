#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
COLLECTION_RUN=${COLLECTION_RUN:-${ROOT}/runs/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1_collect}
ADAPTER_RUN=${ADAPTER_RUN:-${ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
EXPECTED_ROUTES=${EXPECTED_ROUTES:-421}
POLL_SEC=${POLL_SEC:-60}
QUEUE=${COLLECTION_RUN}/queue
LOG=${COLLECTION_RUN}/wait_then_train_tfv5_4gpu.log

mkdir -p "${COLLECTION_RUN}"
exec > >(tee -a "${LOG}") 2>&1

while true; do
  done_count=$(find "${QUEUE}/done" -maxdepth 1 -name 'route_*.done' 2>/dev/null | wc -l)
  skip_count=$(find "${QUEUE}/skipped" -maxdepth 1 -name 'route_*.skip' 2>/dev/null | wc -l)
  claim_count=$(find "${QUEUE}/claims" -maxdepth 1 -name 'route_*.claim' 2>/dev/null | wc -l)
  adapter_state=WAITING
  [[ -e "${ADAPTER_RUN}/ALL_TRAIN_COMPLETE" ]] && adapter_state=COMPLETE
  printf '[%s] collection=%d/%d skipped=%d claims=%d adapter=%s\n' \
    "$(date --iso-8601=seconds)" "${done_count}" "${EXPECTED_ROUTES}" \
    "${skip_count}" "${claim_count}" "${adapter_state}"
  if (( skip_count > 0 )); then
    echo "BLOCKED: skipped collection routes exist; TFv5 training not started" >&2
    exit 3
  fi
  if (( done_count == EXPECTED_ROUTES && claim_count == 0 )) \
    && [[ "${adapter_state}" == COMPLETE ]]; then
    break
  fi
  sleep "${POLL_SEC}"
done

exec bash "${CODE}/scripts/run_tfv5_tesla_shifted_from_scratch_4gpu_gist.sh"
