#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jovyan/dataset/byeongjae
CODE=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE=/home/jovyan/teach2drive/workspace/carla_garage
B2D_RUN=${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_post_route_selective_e80_220_6gpu_20260908
SENSOR_RUN=${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831
VEHICLE_CHECKPOINT=${ROOT}/runs/tesla_sensor_post_route_selective_vehicle_e10_e80_3h_v1_gist_20260908/train/route_selective_vehicle/epoch_0080.pt
RUN_DIR=${ROOT}/runs/eval_longest6_v2_tfv5_tesla_sensor_post_route_selective_e80_6gpu_20260909
WORKER=${CODE}/scripts/run_tesla_shifted_se3_longest6_gist_worker.sh
QUEUE=${CODE}/scripts/queue_tesla_shifted_se3_longest6_gist.sh
ROUTE_IDS='1 2 4 5 7 8 10 11 13 14 16 17 19 20 22 23 25 26 28 29 31 32 34 35'
POLL_SEC=${POLL_SEC:-30}

log() { printf '[%(%F %T)T] %s\n' -1 "$*"; }
valid_count() { find "${B2D_RUN}/queue/done" -maxdepth 1 -type f -name '*.done' 2>/dev/null | wc -l; }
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
log "waiting for GIST e80 B2D partition valid=147/147"
while (( $(valid_count) < 147 )); do
  log "B2D GIST valid=$(valid_count)/147"
  sleep "${POLL_SEC}"
done
while pgrep -f "leaderboard_evaluator.py.*$(basename "${B2D_RUN}")" >/dev/null 2>&1; do
  log "waiting for final B2D evaluator cleanup"
  sleep 10
done
sleep 20

for required in \
  "${GARAGE}/leaderboard/data/longest6.xml" \
  "${GARAGE}/leaderboard/data/longest6_split/longest6_35.xml" \
  "${VEHICLE_CHECKPOINT}" \
  "${CODE}/configs/tesla_shifted_camera_shifted_lidar.json" \
  "${CODE}/scripts/tfpp_ensemble_single_expert_vehicle_bench2drive_agent.py"; do
  [[ -s "${required}" ]] || { log "ERROR missing ${required}"; exit 2; }
done
[[ "$(git -C "${GARAGE}" branch --show-current)" == leaderboard_2 ]] || {
  log "ERROR GIST carla_garage is not on leaderboard_2"; exit 3;
}
check_hash "${GARAGE}/leaderboard/data/longest6.xml" 7ba2df7fe73842ed0941748e697ff7611b24a17d093affbb224bb83361b7a60b
check_hash "${CODE}/configs/tesla_shifted_camera_shifted_lidar.json" e27dc2c2b9b5b5bac22aa7693a061e321ce9e6d1c74cd762783899aa5e5eabd9
check_hash "${VEHICLE_CHECKPOINT}" 8f7c7d1865478cd98bbd6a41eb58834f82926b7c71c4d653336e910dd9a77f04
grep -q "EGO_VEHICLE_MODEL" "${GARAGE}/leaderboard/leaderboard/scenarios/route_scenario.py" || {
  log "ERROR evaluator lacks explicit ego-vehicle override"; exit 3;
}

DISENTANGLED_PATHS=
for model in model_0030_1 model_0030_0 model_0030_2; do
  checkpoint=${SENSOR_RUN}/train/post/${model}/best_model.pt
  [[ -s "${checkpoint}" ]] || { log "ERROR missing ${checkpoint}"; exit 2; }
  [[ -z "${DISENTANGLED_PATHS}" ]] || DISENTANGLED_PATHS+=:
  DISENTANGLED_PATHS+=${checkpoint}
done
check_hash "${SENSOR_RUN}/train/post/model_0030_0/best_model.pt" e90b4d3d002bbc817dda805984803d3ed44b731d573067272967391f9a663c1a
check_hash "${SENSOR_RUN}/train/post/model_0030_1/best_model.pt" ccadf8c5044be6fc74491d5bd3d1e333b29d26c9e42be1c16f6948c8e5463b15
check_hash "${SENSOR_RUN}/train/post/model_0030_2/best_model.pt" f82290f13e1c5f986091be0a766f7490da9ee5a5169bce5eb8d4be8ebb2dde6e
check_hash /home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns/model_0030_0.pth d6fbdc28f7398354beadc7cf6765d866457c957f7b470c88ba206e73311a3b44
check_hash /home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns/model_0030_1.pth 0ff5062a234f5919385957c4b46df8a10adcf09a88a427198e0e2e655b5935cb
check_hash /home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns/model_0030_2.pth 09e04af4bc06c8b96979309a22e96263079fb5782c18897eff293fedb647bcac

printf '%s\n' \
  'benchmark=Longest6 v2' 'carla=0.9.15' 'leaderboard_branch=leaderboard_2' \
  'vehicle=vehicle.tesla.model3' \
  'camera=front x=1.25 y=0.0 z=1.95 roll=0 pitch=0 yaw=0' \
  'lidar=top x=0.2 y=0.0 z=2.35 roll=0 pitch=0 yaw=-90' \
  'policy=TFv5 all_towns x3 + Sensor + Post + route-selective Vehicle e80' \
  "partition=GIST routes ${ROUTE_IDS}" > "${RUN_DIR}/PROTOCOL.txt"

if [[ -s "${RUN_DIR}/ALL_COMPLETE" ]]; then log "GIST partition already complete"; exit 0; fi
if pid=$(cat "${RUN_DIR}/queue.pid" 2>/dev/null) && kill -0 "${pid}" 2>/dev/null; then
  log "GIST partition already running pid=${pid}"; exit 0
fi

log "launching 24 Longest6 v2 routes on GIST GPUs 0,1,2,3"
nohup env \
  GARAGE_ROOT="${GARAGE}" ROUTE_ROOT="${GARAGE}/leaderboard/data/longest6_split" \
  RUN_DIR="${RUN_DIR}" WORKER_SCRIPT="${WORKER}" AGENT_PATH="${CODE}/scripts/tfpp_ensemble_single_expert_vehicle_bench2drive_agent.py" \
  ADAPTER_PATHS= DISENTANGLED_PATHS="${DISENTANGLED_PATHS}" \
  SINGLE_VEHICLE_CHECKPOINT="${VEHICLE_CHECKPOINT}" SINGLE_VEHICLE_EXPECTED_UPSTREAM=sensor_post \
  EXPECTED_ROUTES=24 ROUTE_IDS_TEXT="${ROUTE_IDS}" \
  BENCHMARK_LABEL=CARLA-0.9.15-Leaderboard-2.0-Longest6-v2 \
  bash "${QUEUE}" > "${RUN_DIR}/launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "${RUN_DIR}/queue.pid"
log "launched GIST queue pid=$(cat "${RUN_DIR}/queue.pid")"
