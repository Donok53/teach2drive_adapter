#!/usr/bin/env bash
set -euo pipefail

REAL_PY=/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python
TARGET_EPOCHS=${PRE_POST_EPOCHS:-20}
args=("$@")
variant_ok=0
epoch_index=-1
for ((index=0; index<${#args[@]}; index++)); do
  if [[ "${args[index]}" == --variant && $((index + 1)) -lt ${#args[@]} \
      && "${args[index + 1]}" == pre_post ]]; then
    variant_ok=1
  fi
  if [[ "${args[index]}" == --epochs && $((index + 1)) -lt ${#args[@]} ]]; then
    epoch_index=$((index + 1))
  fi
done
(( variant_ok == 1 )) || { echo "epoch override refused: variant is not pre_post" >&2; exit 64; }
(( epoch_index >= 0 )) || { echo "epoch override refused: --epochs missing" >&2; exit 64; }
original=${args[epoch_index]}
args[epoch_index]=${TARGET_EPOCHS}
echo "pre_post epoch override: ${original} -> ${TARGET_EPOCHS}; early-stop settings unchanged" >&2
exec "${REAL_PY}" "${args[@]}"
