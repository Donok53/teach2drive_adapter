#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
BLOCKING_EVAL=${BLOCKING_EVAL:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_full_expert_vehicle_220_gist_4gpu_20260903}
RUN_DIR=${RUN_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_official_tesla_shifted_no_adapter_220_gist_4gpu_20260903}
TEAM_CONFIG=${TEAM_CONFIG:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
RIG_JSON=${RIG_JSON:-${CODE}/configs/tesla_shifted_camera_shifted_lidar.json}
EVALUATOR=${EVALUATOR:-${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh}
NATIVE_AGENT=${NATIVE_AGENT:-${CODE}/scripts/tfpp_sensor_rig_bench2drive_agent.py}
POLL_SEC=${POLL_SEC:-20}

mkdir -p "${RUN_DIR}"
exec 9>"${RUN_DIR}/baseline_scheduler.lock"
flock -n 9 || { echo 'Official TFv5 shifted baseline scheduler is already active'; exit 0; }
exec > >(tee -a "${RUN_DIR}/baseline_scheduler.log") 2>&1

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"
}

for required in "${TEAM_CONFIG}/config.json" \
  "${TEAM_CONFIG}/model_0030_0.pth" "${TEAM_CONFIG}/model_0030_1.pth" \
  "${TEAM_CONFIG}/model_0030_2.pth" "${RIG_JSON}" "${NATIVE_AGENT}" \
  "${PANEL_DIR}/tasks.tsv" "${EVALUATOR}"; do
  [[ -s "${required}" ]] || { status "missing input=${required}"; exit 2; }
done

status "WAIT current evaluation=${BLOCKING_EVAL}/ALL_EVAL_COMPLETE"
while [[ ! -e "${BLOCKING_EVAL}/ALL_EVAL_COMPLETE" ]]; do
  sleep "${POLL_SEC}"
done

cat > "${RUN_DIR}/MANIFEST.txt" <<EOF
condition=official all_towns TFv5 3-member ensemble + Tesla Model 3 + shifted camera/LiDAR
team_config=${TEAM_CONFIG}
agent=${NATIVE_AGENT}
sensor_rig=${RIG_JSON}
adapter=none
vehicle_adapter=none
routes=Bench2Drive220 v0.0.3 official panel
gpus=0,1,2,3 dynamic queue
EOF

cat > "${RUN_DIR}/PROTOCOL.txt" <<EOF
benchmark=Bench2Drive220_v0.0.3
carla=0.9.15
tasks=220
repetitions=1
traffic_manager_seed=0
ego_vehicle=vehicle.tesla.model3
sensor_rig=shifted_camera_shifted_lidar
base_model=official_all_towns_tfv5_ensemble
adapter=disabled
post_adapter=disabled
vehicle_adapter=disabled
ensemble_members=model_0030_1,model_0030_0,model_0030_2
quality=default_epic
forced_fps=none
outer_route_timeout_sec=7200
EOF

date --iso-8601=seconds > "${RUN_DIR}/STARTED"
status 'LAUNCH official TFv5 no-adapter baseline on Tesla shifted rig'
env TRAIN_RUN="${SENSOR_RUN}" PANEL_DIR="${PANEL_DIR}" RUN_DIR="${RUN_DIR}" \
  TEAM_CONFIG="${TEAM_CONFIG}" NATIVE_TEAM_AGENT="${NATIVE_AGENT}" \
  RIG_JSON="${RIG_JSON}" EVAL_VARIANT=native EVAL_STAGE=sensor_only \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 GPU_ORDER_TEXT="0 1 2 3" EXPECTED_TASKS=220 \
  bash "${EVALUATOR}"

[[ -e "${RUN_DIR}/ALL_EVAL_COMPLETE" ]] || {
  status 'evaluation ended without completion marker'
  exit 3
}
status 'COMPLETE official TFv5 no-adapter baseline valid=220/220'
