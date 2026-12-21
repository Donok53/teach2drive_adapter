#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
for session in vehicle_response_v2_queue vehicle_response_v2_b1_queue; do
  while tmux has-session -t "${session}" 2>/dev/null; do sleep 20; done
done

selection=$(python3 - "${DATA}" <<'PY'
import csv, sys
from pathlib import Path
root = Path(sys.argv[1]) / "runs"
candidates = [("b025", 0.25), ("b05", 0.5), ("b1", 1.0)]
ranked = []
for label, blend in candidates:
    path = root / f"eval_vehicle_response_v2_joint_{label}_pair6_20260819" / "summary.tsv"
    if not path.exists():
        continue
    rows = list(csv.DictReader(path.open(), delimiter="\t"))
    if len(rows) < 6:
        continue
    passes = sum(row["outcome"] == "PASS" for row in rows)
    composed = sum(float(row["score_composed"]) for row in rows) / len(rows)
    ranked.append((passes, composed, -abs(blend - 0.5), label, blend))
if not ranked:
    raise SystemExit("No complete v2 panel")
best = max(ranked)
print(best[3], best[4], best[0], best[1])
PY
)
read -r label blend passes composed <<< "${selection}"
RUN_NAME=eval_vehicle_response_v2_best_${label}_full20_20260819
RUN_ROOT=${DATA}/runs/${RUN_NAME}
mkdir -p "${RUN_ROOT}"
printf 'selected=%s blend=%s panel_pass=%s panel_composed=%s\n' \
  "${label}" "${blend}" "${passes}" "${composed}" | tee "${RUN_ROOT}/selection.txt"

env GPU=0 CARLA_GRAPHICS_ADAPTER=1 PORT=2090 TM_PORT=8090 SEED=0 \
  RUN_NAME="${RUN_NAME}" \
  CHECKPOINT=/data/dataset/byeongjae/runs/train_stage1a_speed_runtime_v21_conservative_lead4_gpu0_20260819/train/epoch_checkpoints/epoch_006.pt \
  AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_vehicle_response_adapter_sensor_rig_agent.py \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
  TFPP_VEHICLE_RESPONSE_ADAPTER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v2_20260819/adapter_class_preserving.json \
  TFPP_VEHICLE_RESPONSE_BLEND="${blend}" TFPP_VEHICLE_RESPONSE_LONGITUDINAL=1 \
  TOTAL=20 MAX_ATTEMPTS=12 MISSION_INDICES= \
  RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
  bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
  >> "${RUN_ROOT}/supervisor.log" 2>&1
