#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
PANEL_SESSION=${PANEL_SESSION:-paired_vehicle_dynamics_v4_eval}
TRAIN_RUN=${TRAIN_RUN:-train_paired_vehicle_dynamics_v4_gpu1_20260820}
AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py

while tmux has-session -t "${PANEL_SESSION}" 2>/dev/null; do sleep 30; done
selection=${DATA}/runs/${TRAIN_RUN}/selection.log
test -s "${selection}"
horizon=$(awk -F= '/selected_horizon/ {print $2}' "${selection}" | tail -1)
test -n "${horizon}"

best=$(
  for spec in b025:0.25 b05:0.5 b075:0.75 b1:1.0; do
    label=${spec%%:*}; blend=${spec#*:}
    summary=${DATA}/runs/eval_paired_vehicle_dynamics_v4b_h${horizon}_${label}_pair6_20260820/summary.tsv
    awk -F '\t' -v label="${label}" -v blend="${blend}" '
      NR>1 {n++; p+=($3=="PASS"); c+=$8}
      END {if(n==6) print p, c/n, label, blend}
    ' "${summary}"
  done | sort -k1,1nr -k2,2nr | head -1
)
read -r panel_pass panel_composed label blend <<< "${best}"
echo "selected_horizon=${horizon} selected=${label} blend=${blend} panel_pass=${panel_pass} panel_composed=${panel_composed}"

name=eval_paired_vehicle_dynamics_v4b_h${horizon}_${label}_full20_20260820
root=${DATA}/runs/${name}
rows=0
if [[ -s "${root}/summary.tsv" ]]; then rows=$(awk 'NR>1 {n++} END {print n+0}' "${root}/summary.tsv"); fi
if (( rows < 20 )); then
  mkdir -p "${root}"
  env GPU=1 CARLA_GRAPHICS_ADAPTER=0 PORT=2080 TM_PORT=8080 SEED=0 \
    RUN_NAME="${name}" CHECKPOINT=/dev/null \
    AGENT_PATH="${AGENT}" EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_dynamics_h${horizon}.pt \
    TFPP_PAIRED_DYNAMICS_BLEND="${blend}" \
    TFPP_PAIRED_DYNAMICS_GRID_SIZE=25 TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.01 \
    TOTAL=20 MAX_ATTEMPTS=24 MISSION_INDICES= \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
    >> "${root}/supervisor.log" 2>&1
fi

# Emit an authoritative machine-readable result for the next iteration.
python3 - "${root}/summary.tsv" "${DATA}/runs/${TRAIN_RUN}/full20_result.json" <<'PY'
import csv, json, sys
from pathlib import Path
summary, output = map(Path, sys.argv[1:])
with summary.open(encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle, delimiter="\t"))
payload = {
    "missions": len(rows),
    "passes": sum(row["outcome"] == "PASS" for row in rows),
    "mean_composed": sum(float(row["score_composed"]) for row in rows) / max(len(rows), 1),
    "pass_indices": [int(row["index"]) for row in rows if row["outcome"] == "PASS"],
}
output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
PY
