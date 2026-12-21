#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
TRAIN_RUN=train_real_vehicle_dynamics_v114_native3_gpu0_20260822
MODEL=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_realcompat_crossdomain_h2_4_8.pt
AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_v114_causal_ablation_sensor_rig_agent.py
MISSIONS=1,2,3,4,7,9,10,13,14,15,16,17,18,19

run_axis() {
  local mode=$1 gpu=$2 graphics=$3 port=$4 tm_port=$5
  local name=eval_v114_${mode}_nativepass14_seed0_fixed_20260823
  local host_root=${DATA}/runs/${name}
  mkdir -p "${host_root}/traces"
  env GPU="${gpu}" CARLA_GRAPHICS_ADAPTER="${graphics}" PORT="${port}" TM_PORT="${tm_port}" SEED=0 \
    RUN_NAME="${name}" CHECKPOINT=/dev/null AGENT_PATH="${AGENT}" \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${MODEL}" \
    TFPP_PAIRED_DYNAMICS_BLEND=1 TFPP_PAIRED_DYNAMICS_GRID_SIZE=17 \
    TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.05 \
    TFPP_PAIRED_DYNAMICS_MAX_STEER_DELTA=0.04 \
    TFPP_PAIRED_DYNAMICS_MAX_THROTTLE_DELTA=0.08 \
    TFPP_PAIRED_DYNAMICS_RESPONSE_TRACKING_ONLY=1 \
    TFPP_PAIRED_DYNAMICS_TRACKING_HORIZON=4 \
    TFPP_PAIRED_DYNAMICS_CANDIDATE_HOLD_STEPS=4 \
    TFPP_V114_ABLATION_MODE="${mode}" TFPP_V114_HISTORY_WARMUP_TICKS=12 \
    TFPP_PAIRED_DYNAMICS_TRACE=/data/dataset/byeongjae/runs/${name}/traces/paired_dynamics.jsonl \
    TOTAL=14 MAX_ATTEMPTS=20 MISSION_INDICES="${MISSIONS}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
    >> "${host_root}/supervisor.log" 2>&1
}

run_axis steer_only 0 1 2090 8090 &
PID_STEER=$!
run_axis throttle_only 1 0 2080 8080 &
PID_THROTTLE=$!
wait "${PID_STEER}"
wait "${PID_THROTTLE}"

python3 - <<'PY' > "${DATA}/runs/${TRAIN_RUN}/single_axis_nativepass14_fixed_summary.log"
import csv
import json
from pathlib import Path

root = Path("/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/data/runs")
report = {}
for mode in ("steer_only", "throttle_only"):
    path = root / f"eval_v114_{mode}_nativepass14_seed0_fixed_20260823" / "summary.tsv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    report[mode] = {
        "pass": sum(row["outcome"] == "PASS" for row in rows),
        "total": len(rows),
        "mean_composed": sum(float(row["score_composed"]) for row in rows) / len(rows),
        "failed_missions": [row["mission"] for row in rows if row["outcome"] != "PASS"],
    }
print(json.dumps(report, indent=2))
PY
