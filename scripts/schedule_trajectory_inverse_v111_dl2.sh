#!/usr/bin/env bash
set -u

ROOT=/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive
CODE="$ROOT/code/teach2drive_adapter"
DATA="$ROOT/data"
LOGS="$DATA/runs/scheduler_logs"
PREVIOUS=v109_chain_reporter
PREVIOUS_REPORT="$LOGS/v109_chain_report.tsv"
CHECKPOINT=/data/dataset/byeongjae/runs/train_trajectory_inverse_v111_yawderived_gpu1_20260822/trajectory_inverse_adapter.pt
PRIOR=/data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json
DATE_TAG=20260822

mkdir -p "$LOGS"

while tmux has-session -t "$PREVIOUS" 2>/dev/null; do
  sleep 30
done

qualified_previous=$(tail -n +2 "$PREVIOUS_REPORT" 2>/dev/null | cut -f3 | grep -c -E '^(1[4-9]|20)$' || true)
if [ "$qualified_previous" -ge 3 ]; then
  echo "previous chain already qualified: $qualified_previous seeds" | tee "$LOGS/v111_chain.log"
  exit 0
fi

run_eval() {
  local run_name=$1
  local seed=$2
  local missions=$3
  local blend=$4
  cd "$CODE" || return 1
  env GPU=0 CARLA_GRAPHICS_ADAPTER=1 PORT=2090 TM_PORT=8090 \
    RUN_NAME="$run_name" SEED="$seed" MISSION_INDICES="$missions" \
    START_INDEX=0 LIMIT=20 RECORD_VIDEO=0 DEBUG=0 \
    MISSION_TIMEOUT_SEC=1200 INVALID_RETRY_LIMIT=5 \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_trajectory_inverse_sensor_rig_agent.py \
    CHECKPOINT=/dev/null EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_VEHICLE_RESPONSE_ADAPTER="$PRIOR" \
    TFPP_TRAJECTORY_INVERSE_ADAPTER="$CHECKPOINT" \
    TFPP_TRAJECTORY_INVERSE_BLEND="$blend" \
    TFPP_TRAJECTORY_INVERSE_TRACE="/data/dataset/byeongjae/runs/$run_name/traces/trajectory_inverse.jsonl" \
    bash scripts/run_policy_preserving_adapter_eval_dl2.sh
}

gate_ok() {
  local summary=$1
  local preserved=0
  local mission status
  for mission in 003 007 016 017; do
    status=$(grep "mission_${mission}_" "$summary" 2>/dev/null | tail -1 | cut -f3)
    [ "$status" != PASS ] || preserved=$((preserved + 1))
  done
  status=$(grep 'mission_010_' "$summary" 2>/dev/null | tail -1 | cut -f3)
  [ "$preserved" -eq 4 ] && [ "$status" = PASS ]
}

chosen=
chosen_blend=
printf 'blend\tpasses\tpreserved_3_7_16_17\tm10\n' > "$LOGS/v111_gate_report.tsv"
for item in '025 0.25' '05 0.5' '10 1.0'; do
  set -- $item
  code=$1
  blend=$2
  run_name="eval_trajectory_inverse_v111_b${code}_gate5_seed0_${DATE_TAG}"
  run_eval "$run_name" 0 '3,7,10,16,17' "$blend" 2>&1 | tee "$LOGS/v111_b${code}_gate.log"
  summary="$DATA/runs/$run_name/summary.tsv"
  passes=$(cut -f3 "$summary" 2>/dev/null | grep -c '^PASS$' || true)
  preserved=0
  for mission in 003 007 016 017; do
    status=$(grep "mission_${mission}_" "$summary" 2>/dev/null | tail -1 | cut -f3)
    [ "$status" != PASS ] || preserved=$((preserved + 1))
  done
  m10=$(grep 'mission_010_' "$summary" 2>/dev/null | tail -1 | cut -f3)
  printf '%s\t%s\t%s\t%s\n' "$code" "$passes" "$preserved" "$m10" >> "$LOGS/v111_gate_report.tsv"
  if gate_ok "$summary"; then
    chosen=$code
    chosen_blend=$blend
    break
  fi
done

printf '%s\n' "$chosen" > "$LOGS/v111_chosen_blend.txt"
if [ -z "$chosen" ]; then
  echo 'no v111 blend preserved the four baseline passes while fixing mission 10' | tee -a "$LOGS/v111_chain.log"
  exit 0
fi

printf 'seed\trows\tpasses\n' > "$LOGS/v111_chain_report.tsv"
for seed in 0 1 2; do
  run_name="eval_trajectory_inverse_v111_b${chosen}_full20_seed${seed}_${DATE_TAG}"
  run_eval "$run_name" "$seed" '' "$chosen_blend" 2>&1 | tee "$LOGS/v111_full${seed}.log"
  summary="$DATA/runs/$run_name/summary.tsv"
  rows=$(tail -n +2 "$summary" 2>/dev/null | wc -l)
  passes=$(cut -f3 "$summary" 2>/dev/null | grep -c '^PASS$' || true)
  printf '%s\t%s\t%s\n' "$seed" "$rows" "$passes" >> "$LOGS/v111_chain_report.tsv"
  if [ "$rows" -ne 20 ] || [ "$passes" -lt 14 ]; then
    echo "v111 rejected at seed $seed: rows=$rows passes=$passes" | tee -a "$LOGS/v111_chain.log"
    break
  fi
done

cat "$LOGS/v111_gate_report.tsv"
cat "$LOGS/v111_chain_report.tsv"
