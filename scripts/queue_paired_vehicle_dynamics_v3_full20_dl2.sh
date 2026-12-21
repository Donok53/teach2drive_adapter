#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
while tmux has-session -t paired_vehicle_dynamics_v3_eval 2>/dev/null; do sleep 20; done

selection=$(python3 - "${DATA}" <<'PY'
import csv, sys
from pathlib import Path
root = Path(sys.argv[1]) / "runs"
ranked = []
for label, blend in (("b025", .25), ("b05", .5), ("b1", 1.0)):
    path = root / f"eval_paired_vehicle_dynamics_v3_{label}_pair6_20260819" / "summary.tsv"
    if not path.exists(): continue
    rows = list(csv.DictReader(path.open(), delimiter="\t"))
    if len(rows) < 6: continue
    passes = sum(row["outcome"] == "PASS" for row in rows)
    composed = sum(float(row["score_composed"]) for row in rows) / len(rows)
    ranked.append((passes, composed, -abs(blend - .5), label, blend))
if not ranked: raise SystemExit("No complete paired-dynamics v3 panel")
best = max(ranked)
print(best[3], best[4], best[0], best[1])
PY
)
read -r label blend passes composed <<< "${selection}"
RUN_NAME=eval_paired_vehicle_dynamics_v3_best_${label}_full20_20260819
RUN_ROOT=${DATA}/runs/${RUN_NAME}
mkdir -p "${RUN_ROOT}"
printf 'selected=%s blend=%s panel_pass=%s panel_composed=%s\n' \
  "${label}" "${blend}" "${passes}" "${composed}" | tee "${RUN_ROOT}/selection.txt"

env GPU=1 CARLA_GRAPHICS_ADAPTER=0 PORT=2080 TM_PORT=8080 SEED=0 \
  RUN_NAME="${RUN_NAME}" \
  CHECKPOINT=/data/dataset/byeongjae/runs/train_stage1a_speed_runtime_v21_conservative_lead4_gpu0_20260819/train/epoch_checkpoints/epoch_006.pt \
  AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
  TFPP_PAIRED_DYNAMICS_CHECKPOINT=/data/dataset/byeongjae/runs/train_paired_vehicle_dynamics_v3_gpu1_20260819/paired_dynamics.pt \
  TFPP_PAIRED_DYNAMICS_BLEND="${blend}" \
  TFPP_PAIRED_DYNAMICS_GRID_SIZE=25 TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.02 \
  TOTAL=20 MAX_ATTEMPTS=12 MISSION_INDICES= \
  RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
  bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
  >> "${RUN_ROOT}/supervisor.log" 2>&1
