#!/usr/bin/env bash
# Runs inside tmux. Preserves the trainer's exit code and always attempts
# final archival after the training process exits.
set -uo pipefail

CONFIG_SCRIPT="${1:?Usage: run_training.sh <config-script> [args...]}"
shift

LOG="logs/training_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs

echo "==> Training command: bash ${CONFIG_SCRIPT} $*"
set +e
bash "${CONFIG_SCRIPT}" "$@" 2>&1 | tee "${LOG}"
TRAIN_EXIT_CODE=${PIPESTATUS[0]}
set -e

echo "==> Training process exited with code ${TRAIN_EXIT_CODE}"
set +e
NO_SHUTDOWN="${NO_SHUTDOWN:-0}" \
TRAIN_EXIT_CODE="${TRAIN_EXIT_CODE}" \
    bash infra/post_training.sh
POST_EXIT_CODE=$?
set -e

if [[ "${TRAIN_EXIT_CODE}" -ne 0 ]]; then
    echo "==> Training failed (exit ${TRAIN_EXIT_CODE}); finalization exit ${POST_EXIT_CODE}"
    exit "${TRAIN_EXIT_CODE}"
fi

exit "${POST_EXIT_CODE}"
