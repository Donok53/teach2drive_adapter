#!/usr/bin/env bash
set -euo pipefail

# Convert the already-running stage-batched job to member-wise pipelining
# without interrupting its remaining camera training process.

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
RUN_NAME=${RUN_NAME:-tesla_disentangled_sensor_feature_3h_v1_20260831}
RUN=${ROOT}/runs/${RUN_NAME}
TRAIN_SCRIPT=${TRAIN_SCRIPT:-${CODE}/scripts/run_tesla_disentangled_sensor_feature_train_gist.sh}
ORIGINAL_PARENT_PID=${ORIGINAL_PARENT_PID:?set ORIGINAL_PARENT_PID to the stage-batched scheduler PID}
MODEL2_CAMERA_MARKER=${RUN}/train/camera/model_0030_2/TRAIN_COMPLETE

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"
}

parent_cmd=$(ps -p "${ORIGINAL_PARENT_PID}" -o args= 2>/dev/null || true)
[[ "${parent_cmd}" == *run_tesla_disentangled_sensor_feature_train_gist.sh* ]] || {
  echo "unexpected or missing original scheduler PID ${ORIGINAL_PARENT_PID}: ${parent_cmd}" >&2
  exit 2
}

resume_original() {
  if kill -0 "${ORIGINAL_PARENT_PID}" 2>/dev/null; then
    kill -CONT "${ORIGINAL_PARENT_PID}"
    status "resumed original scheduler pid=${ORIGINAL_PARENT_PID}"
  fi
}
trap resume_original EXIT INT TERM

kill -STOP "${ORIGINAL_PARENT_PID}"
status "paused original scheduler pid=${ORIGINAL_PARENT_PID}; active camera worker continues"

MEMBER_INDEXES="0 1" REQUIRE_NO_EVALUATORS=0 bash "${TRAIN_SCRIPT}" &
members01_pid=$!

(
  while [[ ! -e "${MODEL2_CAMERA_MARKER}" ]]; do
    if ! pgrep -f 'train_disentangled_sensor_feature_adapter.*--stage camera.*model_0030_2' >/dev/null; then
      echo 'model_0030_2 camera process exited without TRAIN_COMPLETE' >&2
      exit 5
    fi
    sleep 30
  done
  status 'model_0030_2 camera complete; starting its lidar/post pipeline'
  MEMBER_INDEXES="2" REQUIRE_NO_EVALUATORS=0 bash "${TRAIN_SCRIPT}"
) &
member2_pid=$!

failed=0
wait "${members01_pid}" || failed=1
wait "${member2_pid}" || failed=1
(( failed == 0 )) || exit 4
status 'all pipelined member jobs complete'
