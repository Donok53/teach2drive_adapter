#!/usr/bin/env bash
set -euo pipefail

# Backward-compatible alias. Despite the historical filename, the validated
# workflow evaluates on the Tesla ego vehicle. New automation should use the
# correctly named entry point below.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
printf 'warning: use run_tesla_ensemble_se3_train_then_tesla_eval_dl2.sh\n' >&2
exec bash "${SCRIPT_DIR}/run_tesla_ensemble_se3_train_then_tesla_eval_dl2.sh" "$@"
