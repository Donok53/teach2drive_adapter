#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jovyan/dataset/byeongjae
CODE=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE=/home/jovyan/teach2drive/workspace/carla_garage
B2D_RUN=${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_post_route_selective_e80_220_6gpu_20260908
RUN_DIR=${ROOT}/runs/eval_longest6_v2_tfv5_native_lincoln_canonical_gist_4gpu_20260909
WORKER=${CODE}/scripts/run_tesla_shifted_se3_longest6_gist_worker.sh
QUEUE=${CODE}/scripts/queue_tesla_shifted_se3_longest6_gist.sh
TEAM_CONFIG=/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns
AGENT_PATH=${GARAGE}/team_code/sensor_agent.py
ROUTE_IDS='0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35'
POLL_SEC=${POLL_SEC:-30}
REQUIRED_B2D_VALID=${REQUIRED_B2D_VALID:-147}
STABILITY_SEC=${STABILITY_SEC:-60}

log() { printf '[%(%F %T)T] %s\n' -1 "$*"; }
valid_count() {
  python3 - "${B2D_RUN}/results" <<'PY'
import glob
import json
import os
import sys

count = 0
for path in glob.glob(os.path.join(sys.argv[1], "*.json")):
    try:
        records = json.load(open(path, encoding="utf-8"))["_checkpoint"]["records"]
        if len(records) == 1:
            count += 1
    except Exception:
        pass
print(count)
PY
}
check_hash() {
  local path=$1 expected=$2 actual
  actual=$(sha256sum "${path}" | awk '{print $1}')
  [[ "${actual}" == "${expected}" ]] || {
    log "ERROR hash mismatch path=${path} expected=${expected} actual=${actual}"
    exit 3
  }
}

mkdir -p "${RUN_DIR}"
exec >> "${RUN_DIR}/scheduler.log" 2>&1
log "waiting for ${REQUIRED_B2D_VALID} valid GIST B2D JSON results and stable evaluator cleanup"
while true; do
  count=$(valid_count)
  if (( count < REQUIRED_B2D_VALID )); then
    log "B2D GIST valid=${count}/${REQUIRED_B2D_VALID}"
    sleep "${POLL_SEC}"
    continue
  fi
  if pgrep -f "leaderboard_evaluator.py.*$(basename "${B2D_RUN}")" >/dev/null 2>&1; then
    log "B2D has ${count} results; waiting for evaluator cleanup"
    sleep 10
    continue
  fi
  log "B2D appears complete; checking stability for ${STABILITY_SEC} seconds"
  sleep "${STABILITY_SEC}"
  count=$(valid_count)
  if (( count >= REQUIRED_B2D_VALID )) && \
      ! pgrep -f "leaderboard_evaluator.py.*$(basename "${B2D_RUN}")" >/dev/null 2>&1; then
    break
  fi
  log "B2D completion was not stable; returning to wait (valid=${count}/147)"
done

for required in \
  "${GARAGE}/leaderboard/data/longest6.xml" \
  "${GARAGE}/leaderboard/data/longest6_split/longest6_35.xml" \
  "${TEAM_CONFIG}/config.json" \
  "${TEAM_CONFIG}/model_0030_0.pth" \
  "${TEAM_CONFIG}/model_0030_1.pth" \
  "${TEAM_CONFIG}/model_0030_2.pth" \
  "${AGENT_PATH}" "${WORKER}" "${QUEUE}"; do
  [[ -s "${required}" ]] || { log "ERROR missing ${required}"; exit 2; }
done
[[ "$(git -C "${GARAGE}" branch --show-current)" == leaderboard_2 ]] || {
  log "ERROR GIST carla_garage is not on leaderboard_2"; exit 3;
}
check_hash "${GARAGE}/leaderboard/data/longest6.xml" 7ba2df7fe73842ed0941748e697ff7611b24a17d093affbb224bb83361b7a60b
check_hash "${TEAM_CONFIG}/model_0030_0.pth" d6fbdc28f7398354beadc7cf6765d866457c957f7b470c88ba206e73311a3b44
check_hash "${TEAM_CONFIG}/model_0030_1.pth" 0ff5062a234f5919385957c4b46df8a10adcf09a88a427198e0e2e655b5935cb
check_hash "${TEAM_CONFIG}/model_0030_2.pth" 09e04af4bc06c8b96979309a22e96263079fb5782c18897eff293fedb647bcac

printf '%s\n' \
  'benchmark=Longest6 v2' 'carla=0.9.15' 'leaderboard_branch=leaderboard_2' \
  'vehicle=vehicle.lincoln.mkz_2020' \
  'camera=native config x=-1.5 y=0.0 z=2.0 roll=0 pitch=0 yaw=0 width=1024 height=512 fov=110' \
  'lidar=native config x=0.0 y=0.0 z=2.5 roll=0 pitch=0 yaw=-90' \
  'policy=unmodified TFv5 all_towns x3; all adapters disabled' \
  'execution=GIST GPUs 0,1,2,3; all 36 routes' > "${RUN_DIR}/PROTOCOL.txt"

if [[ -s "${RUN_DIR}/ALL_COMPLETE" ]]; then log "native Longest6 already complete"; exit 0; fi
if pid=$(cat "${RUN_DIR}/queue.pid" 2>/dev/null) && kill -0 "${pid}" 2>/dev/null; then
  log "native Longest6 already running pid=${pid}"; exit 0
fi

log "launching native Longest6 v2, all 36 routes on GIST GPUs 0,1,2,3"
nohup env \
  GARAGE_ROOT="${GARAGE}" ROUTE_ROOT="${GARAGE}/leaderboard/data/longest6_split" \
  RUN_DIR="${RUN_DIR}" WORKER_SCRIPT="${WORKER}" \
  TEAM_CONFIG="${TEAM_CONFIG}" AGENT_PATH="${AGENT_PATH}" \
  RIG_JSON= ADAPTER_PATHS= DISENTANGLED_PATHS= SINGLE_VEHICLE_CHECKPOINT= \
  EGO_VEHICLE_MODEL_NAME=vehicle.lincoln.mkz_2020 \
  CONDITION_LABEL='Native Lincoln + canonical sensors + unmodified TFv5 all_towns x3' \
  EXPECTED_ROUTES=36 ROUTE_IDS_TEXT="${ROUTE_IDS}" \
  BENCHMARK_LABEL=CARLA-0.9.15-Leaderboard-2.0-Longest6-v2-native \
  bash "${QUEUE}" > "${RUN_DIR}/launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "${RUN_DIR}/queue.pid"
log "launched native GIST queue pid=$(cat "${RUN_DIR}/queue.pid")"
