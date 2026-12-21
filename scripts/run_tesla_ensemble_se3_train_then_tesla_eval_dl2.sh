#!/usr/bin/env bash
set -euo pipefail

# Correctly named entry point. The implementation is kept in the original
# script path so any already queued invocations remain reproducible.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "${SCRIPT_DIR}/run_tesla_ensemble_se3_train_then_lincoln_eval_dl2.sh" "$@"
