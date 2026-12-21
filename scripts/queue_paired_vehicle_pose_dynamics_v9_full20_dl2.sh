#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}; REPO=${REPO:-${ROOT}/code/teach2drive_adapter}; DATA=${DATA:-${ROOT}/data}
PANEL_SESSION=${PANEL_SESSION:-paired_vehicle_pose_dynamics_v9_eval}; TRAIN_RUN=${TRAIN_RUN:-train_paired_vehicle_pose_dynamics_v9_onestep_gpu0_20260820}
AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py
CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_pose_dynamics_onpolicy_h1.pt; STATIC_STEER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v2_20260819/adapter_class_preserving.json
GPU=${GPU:-0}; PORT=${PORT:-2090}; TM_PORT=${TM_PORT:-8090}; CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-1}
while tmux has-session -t "${PANEL_SESSION}" 2>/dev/null; do sleep 30; done
mode=$(awk -F= '/selected_mode/ {print $2}' "${DATA}/runs/${TRAIN_RUN}/selection.log" | tail -1); static_steer=""; [[ "$mode" == hybrid ]] && static_steer=$STATIC_STEER
name=eval_paired_vehicle_pose_v9_h1_brake_${mode}_full20_20260820; root=${DATA}/runs/$name; mkdir -p "$root"; rows=0; [[ -s "$root/summary.tsv" ]] && rows=$(awk 'NR>1{n++}END{print n+0}' "$root/summary.tsv")
if (( rows < 20 )); then env GPU="$GPU" CARLA_GRAPHICS_ADAPTER="$CARLA_GRAPHICS_ADAPTER" PORT="$PORT" TM_PORT="$TM_PORT" SEED=0 RUN_NAME="$name" CHECKPOINT=/dev/null AGENT_PATH="$AGENT" EGO_VEHICLE_MODEL=vehicle.tesla.model3 TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth TFPP_PAIRED_DYNAMICS_CHECKPOINT="$CHECKPOINT" TFPP_PAIRED_DYNAMICS_BLEND=1.0 TFPP_PAIRED_DYNAMICS_GRID_SIZE=25 TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.01 TFPP_PAIRED_DYNAMICS_ALLOW_BRAKE_INVERSE=1 TFPP_VEHICLE_RESPONSE_ADAPTER="$static_steer" TOTAL=20 MAX_ATTEMPTS=30 MISSION_INDICES= RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 bash "$REPO/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" >> "$root/supervisor.log" 2>&1; fi
python3 - "$root/summary.tsv" "$DATA/runs/$TRAIN_RUN/full20_result.json" <<'PY'
import csv,json,sys
from pathlib import Path
s,o=map(Path,sys.argv[1:]); rows=list(csv.DictReader(s.open(),delimiter='\t')); p={"missions":len(rows),"passes":sum(r["outcome"]=="PASS" for r in rows),"mean_composed":sum(float(r["score_composed"]) for r in rows)/max(len(rows),1),"pass_indices":[int(r["index"]) for r in rows if r["outcome"]=="PASS"]}; o.write_text(json.dumps(p,indent=2)); print(json.dumps(p,indent=2))
PY
