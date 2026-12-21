#!/usr/bin/env bash
set -euo pipefail

# Wait for all nine placement-ablation checkpoints, validate them fail-closed,
# then compare the three variants on the frozen B2D LiDAR diagnostic-20 panel.

HOME_ROOT=${HOME_ROOT:-/home/jovyan}
DATA_ROOT=${DATA_ROOT:-${HOME_ROOT}/dataset/byeongjae}
CODE=${CODE:-${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-${HOME_ROOT}/teach2drive/workspace/carla_garage}
CARLA_ROOT=${CARLA_ROOT:-${DATA_ROOT}/carla-simulator}
RUNTIME_ROOT=${RUNTIME_ROOT:-${HOME_ROOT}/nvidia-runtime-575}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
TEAM_CONFIG=${TEAM_CONFIG:-${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
TRAIN_RUN=${TRAIN_RUN:-${DATA_ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
EVAL_RUN=${EVAL_RUN:-${DATA_ROOT}/runs/eval_tesla_se3_placement_ablation_b2d_diagnostic20_seed0_20260830}
PANEL_DIR=${PANEL_DIR:-${EVAL_RUN}/panel}
RIG_JSON=${RIG_JSON:-${CODE}/configs/tesla_shifted_camera_shifted_lidar.json}
CANONICAL_RUN=${CANONICAL_RUN:-${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_camera_canonical_lidar_se3_220_gist_2gpu_20260828}
SHIFTED_CLEAN_RUN=${SHIFTED_CLEAN_RUN:-${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_clean_220_gist_4gpu_20260828}
SHIFTED_RESCUE_RUN=${SHIFTED_RESCUE_RUN:-${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_rescue102_gist_4gpu_20260828}

MODELS=(model_0030_1 model_0030_0 model_0030_2)
VARIANTS=(post_only pre_only pre_post)
GPUS=(0 1 2 3)
PORTS=(37100 37200 37300 37400)
TM_PORTS=(57100 57200 57300 57400)

mkdir -p "${EVAL_RUN}"
exec > >(tee -a "${EVAL_RUN}/supervisor.log") 2>&1

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"
}

for required in "${PY}" "${CARLA_ROOT}/CarlaUE4.sh" "${TEAM_CONFIG}/config.json" \
  "${RIG_JSON}" "${CODE}/scripts/build_tesla_lidar_diagnostic20_panel.py" \
  "${CODE}/scripts/run_tesla_se3_placement_diagnostic20_worker_gist.sh" \
  "${CODE}/scripts/tfpp_ensemble_spatial_calibration_bench2drive_agent.py" \
  "${CODE}/scripts/tfpp_ensemble_se3_placement_bench2drive_agent.py" \
  "${CODE}/scripts/summarize_tesla_se3_placement_20m_eval.py"; do
  [[ -s "${required}" ]] || { status "missing required input: ${required}"; exit 2; }
done

status "WAITING_FOR_TRAINING marker=${TRAIN_RUN}/ALL_TRAIN_COMPLETE"
while [[ ! -e "${TRAIN_RUN}/ALL_TRAIN_COMPLETE" ]]; do
  if compgen -G "${TRAIN_RUN}/tasks/failed/*" >/dev/null; then
    status "TRAINING_FAILED failed task exists; evaluation will not start"
    touch "${EVAL_RUN}/BLOCKED_BY_TRAIN_FAILURE"
    exit 3
  fi
  if ! tmux has-session -t t2d_wait_se3_placement_train 2>/dev/null \
      && ! pgrep -f '[r]un_tesla_se3_placement_ablation_train_gist.sh' >/dev/null; then
    status "TRAINING_STOPPED without ALL_TRAIN_COMPLETE; evaluation will not start"
    touch "${EVAL_RUN}/BLOCKED_BY_INCOMPLETE_TRAINING"
    exit 4
  fi
  completed=$(find "${TRAIN_RUN}/train" -name TRAIN_COMPLETE 2>/dev/null | wc -l)
  status "training progress=${completed}/9"
  sleep 60
done

status "training marker found; validating all checkpoint contracts"
"${PY}" - "${TRAIN_RUN}" "${EVAL_RUN}/checkpoint_validation.json" <<'PY'
import json
import sys
from pathlib import Path

import torch

run = Path(sys.argv[1])
output = Path(sys.argv[2])
models = ("model_0030_1", "model_0030_0", "model_0030_2")
variants = ("post_only", "pre_only", "pre_post")
expected = {
    "actual_pose": [1.25, 0.0, 1.95, 0.0, 0.0, 0.0],
    "canonical_pose": [-1.5, 0.0, 2.0, 0.0, 0.0, 0.0],
    "actual_lidar_pose": [0.2, 0.0, 2.35, 0.0, 0.0, -90.0],
    "canonical_lidar_pose": [0.0, 0.0, 2.5, 0.0, 0.0, -90.0],
}
report = {"valid": True, "checkpoints": []}
for variant in variants:
    for model in models:
        path = run / "train" / variant / model / "best_model.pt"
        marker = path.parent / "TRAIN_COMPLETE"
        if not path.is_file() or not marker.exists():
            raise SystemExit(f"missing completed checkpoint: {path}")
        checkpoint = torch.load(path, map_location="cpu")
        metadata = checkpoint.get("metadata", {})
        expected_max_epochs = 20 if variant == "pre_post" else 15
        actual_max_epochs = int(metadata.get("args", {}).get("epochs", -1))
        if actual_max_epochs != expected_max_epochs:
            raise SystemExit(
                f"training budget mismatch {path}: {actual_max_epochs} != {expected_max_epochs}"
            )
        if variant == "post_only":
            if metadata.get("mode") != "tfpp_checkpoint_specific_spatial_se3_policy_adapter":
                raise SystemExit(f"bad post_only mode: {path}")
            if set(metadata.get("feature_shapes", {})) != {"fused"}:
                raise SystemExit(f"post_only is not fused-only: {path}")
            checkpoint_model = Path(str(metadata.get("tfpp_checkpoint", ""))).stem
            if "model_state" not in checkpoint:
                raise SystemExit(f"post_only state missing: {path}")
        else:
            if metadata.get("mode") != "tfpp_sensor_se3_placement_ablation":
                raise SystemExit(f"bad {variant} mode: {path}")
            if metadata.get("variant") != variant:
                raise SystemExit(f"variant mismatch: {path}")
            checkpoint_model = Path(str(metadata.get("args", {}).get("checkpoint", ""))).stem
            if not isinstance(checkpoint.get("pre_model_state"), dict):
                raise SystemExit(f"pre state missing: {path}")
            if variant == "pre_post":
                if set(metadata.get("post_feature_shapes", {})) != {"fused"}:
                    raise SystemExit(f"pre_post fused shape metadata missing: {path}")
                if not isinstance(checkpoint.get("post_model_state"), dict):
                    raise SystemExit(f"post state missing: {path}")
            elif checkpoint.get("post_model_state") is not None:
                raise SystemExit(f"pre_only unexpectedly contains post state: {path}")
        if checkpoint_model != model:
            raise SystemExit(f"model mapping mismatch {path}: {checkpoint_model} != {model}")
        for key, values in expected.items():
            actual = [float(value) for value in metadata.get(key, [])]
            if actual != values:
                raise SystemExit(f"sensor contract mismatch {key} in {path}: {actual} != {values}")
        report["checkpoints"].append(
            {"variant": variant, "model": model, "path": str(path), "epoch": checkpoint.get("epoch")}
        )
output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
PY

status "building/verifying frozen B2D LiDAR diagnostic-20 panel"
"${PY}" "${CODE}/scripts/build_tesla_lidar_diagnostic20_panel.py" \
  --canonical-run "${CANONICAL_RUN}" \
  --shifted-clean-run "${SHIFTED_CLEAN_RUN}" \
  --shifted-rescue-run "${SHIFTED_RESCUE_RUN}" \
  --output-dir "${PANEL_DIR}" > "${EVAL_RUN}/panel_build.log"
mission_count=$(wc -l < "${PANEL_DIR}/tasks.tsv")
[[ "${mission_count}" -eq 20 ]] || { status "diagnostic panel is not 20 routes"; exit 5; }
panel_sha=$(tr -d '\n' < "${PANEL_DIR}/PANEL_SHA256.txt")

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'training_run=%s\n' "${TRAIN_RUN}"
  printf 'panel=tesla_lidar_diagnostic20_v1\n'
  printf 'panel_sha256=%s\n' "${panel_sha}"
  printf 'missions=%s\ncomposition=sensitive10,stable5,hard5\nseed=0\n' "${mission_count}"
  printf 'ego_vehicle=vehicle.tesla.model3\n'
  printf 'camera=shifted_front_1.25_0_1.95\n'
  printf 'lidar=shifted_top_0.2_0_2.35_yaw-90\n'
  printf 'variants=post_only,pre_only,pre_post\n'
  printf 'max_epochs=post_only:15,pre_only:15,pre_post:20\n'
  printf 'early_stop_patience=3\n'
  printf 'model_order=model_0030_1,model_0030_0,model_0030_2\n'
  printf 'evaluation_workers=4\nworker_policy=shared_dynamic_route_queue_per_variant\n'
  printf 'policy_failure=score_once_no_retry\n'
  printf 'infrastructure_invalid=retry_twice_then_block_ranking\n'
} > "${EVAL_RUN}/EVAL_CONTRACT.txt"

mkdir -p /tmp/runtime-jovyan
export DISPLAY=:1 SDL_VIDEODRIVER=x11 XDG_RUNTIME_DIR=/tmp/runtime-jovyan
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${RUNTIME_ROOT}/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_LAYER_PATH="${RUNTIME_ROOT}/usr/share/vulkan/implicit_layer.d"
export PATH="$(dirname "${PY}"):${PATH}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${DATA_ROOT}/runtime/carla_py310:${CARLA_ROOT}/PythonAPI/carla:${CODE}:${CODE}/scripts:${GARAGE}:${GARAGE}/team_code:${GARAGE}/leaderboard:${GARAGE}/scenario_runner:${PYTHONPATH:-}"

run_variant() {
  local variant=$1 gpu=$2 port=$3 tm_port=$4
  local variant_dir=${EVAL_RUN}/${variant}
  mkdir -p "${variant_dir}"

  status "B2D diagnostic20 start variant=${variant} gpu=${gpu} port=${port}"
  env \
    ADAPTER_ROOT="${CODE}" CARLA_ROOT="${CARLA_ROOT}" GARAGE_ROOT="${GARAGE}" \
    TEAM_CONFIG="${TEAM_CONFIG}" TRAIN_RUN="${TRAIN_RUN}" PANEL_DIR="${PANEL_DIR}" \
    RUN_DIR="${variant_dir}" RIG_JSON="${RIG_JSON}" \
    ROUTE_TIMEOUT_SEC=1800 MAX_INFRA_RETRIES=2 \
    bash "${CODE}/scripts/run_tesla_se3_placement_diagnostic20_worker_gist.sh" \
      "${variant}" "${gpu}" "${port}" "${tm_port}"
  status "evaluation process ended variant=${variant} gpu=${gpu}"
}

for variant in "${VARIANTS[@]}"; do
  status "variant round start=${variant}; four GPUs share its 20-route queue"
  pids=()
  for index in 0 1 2 3; do
    run_variant "${variant}" "${GPUS[index]}" "${PORTS[index]}" "${TM_PORTS[index]}" &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do
    wait "${pid}" || failed=1
  done
  if (( failed )); then
    status "EVALUATION_PROCESS_FAILED variant=${variant}; preserving all partial results"
    touch "${EVAL_RUN}/EVAL_PROCESS_FAILED"
    exit 6
  fi
  "${PY}" - "${EVAL_RUN}/${variant}" <<'PY'
import csv, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("summary_gpu*.tsv")):
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows.extend(csv.DictReader(handle, delimiter="\t"))
if len(rows) != 20 or len({row["mission"] for row in rows}) != 20:
    raise SystemExit(f"expected 20 unique rows in {root}, found {len(rows)}")
rows.sort(key=lambda row: row["mission"])
with (root / "summary.tsv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
(root / "COMPLETE").touch()
PY
  status "variant round complete=${variant} rows=20"
done

status "all evaluation processes ended; validating and ranking"
if ! "${PY}" "${CODE}/scripts/summarize_tesla_se3_placement_20m_eval.py" \
  --run-dir "${EVAL_RUN}" > "${EVAL_RUN}/comparison.log" 2>&1; then
  status "EVALUATION_INVALID_OR_INCOMPLETE; see comparison.log"
  touch "${EVAL_RUN}/EVAL_VALIDATION_FAILED"
  exit 7
fi
status "ALL_EVAL_COMPLETE best=$(tr -d '\n' < "${EVAL_RUN}/BEST_VARIANT.txt") report=${EVAL_RUN}/comparison.md"
