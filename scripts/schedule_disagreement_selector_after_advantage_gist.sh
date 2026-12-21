#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
WAIT_RUN=${WAIT_RUN:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_advantage_behavior_v2_220_gist_2gpu_20260905}
TARGET_RUN=${TARGET_RUN:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_disagreement_filtered_vehicle_selector_220_gist_4gpu_20260905}
LAUNCHER=${LAUNCHER:-${CODE}/scripts/launch_tesla_disagreement_selector_b2d220_gist.sh}
POLL_SEC=${POLL_SEC:-20}

mkdir -p "${TARGET_RUN}"
exec 9>"${TARGET_RUN}/reservation.lock"
flock -n 9 || exit 0
exec > >(tee -a "${TARGET_RUN}/reservation.log") 2>&1
status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

valid_count() {
  local count=0 done
  for done in "${WAIT_RUN}"/queue/done/*.done; do
    [[ -e "${done}" ]] || continue
    grep -q '^result=valid$' "${done}" && count=$((count + 1))
  done
  printf '%d\n' "${count}"
}

status "WAIT source=${WAIT_RUN} target=${TARGET_RUN}"
while true; do
  count=$(valid_count)
  if [[ -e "${WAIT_RUN}/ALL_EVAL_COMPLETE" ]] && (( count == 220 )); then
    break
  fi
  status "source valid=${count}/220; waiting for verified completion"
  sleep "${POLL_SEC}"
done

status "SOURCE COMPLETE; launching disagreement-selector evaluation"
exec env RUN_DIR="${TARGET_RUN}" GPU_ORDER_TEXT="0 1 2 3" bash "${LAUNCHER}"
