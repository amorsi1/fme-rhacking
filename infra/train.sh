#!/bin/bash
# Launch a training script on the VM inside a named tmux session.
# Disconnect-safe: training keeps running after you close the terminal.
#
# Usage:
#   bash infra/train.sh [--no-shutdown] <config-script> [extra verl args]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

NO_SHUTDOWN=0
if [[ "${1:-}" == "--no-shutdown" ]]; then
    NO_SHUTDOWN=1
    shift
fi

CONFIG_SCRIPT="${1:?Usage: train.sh [--no-shutdown] <config-script> [extra args]}"
shift || true
SESSION="training"

echo "==> Launching '${CONFIG_SCRIPT}' on ${GCP_INSTANCE}"

"${GCLOUD_SSH[@]}" <<REMOTE
set -euo pipefail
source "\${HOME}/.local/bin/env"
cd "${REMOTE_DIR}"
source .env

# Avoid accidentally killing an existing training job without warning.
if tmux has-session -t ${SESSION} 2>/dev/null; then
    echo "ERROR: tmux session '${SESSION}' already exists. Inspect it before relaunching." >&2
    exit 1
fi

pkill -9 -f "ray::" 2>/dev/null || true
"\${REMOTE_DIR}/.venv/bin/ray" stop --force >/dev/null 2>&1 || true
sleep 3
echo "GPU compute apps before launch: [\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"
mkdir -p logs

# The wrapper preserves the training exit code, then runs final archival.
tmux new-session -d -s ${SESSION} \
    "cd ${REMOTE_DIR} && source .env && source \${HOME}/.local/bin/env && \
     source ${REMOTE_DIR}/.venv/bin/activate && \
     source ${REMOTE_DIR}/infra/vm_env.sh && \
     NO_SHUTDOWN=${NO_SHUTDOWN} bash infra/run_training.sh ${CONFIG_SCRIPT} $*"

# Live-log sidecar.
nohup bash -c 'while sleep 30; do
    LOG=\$(ls -t ${REMOTE_DIR}/logs/training_*.log 2>/dev/null | head -1)
    [[ -n "\$LOG" ]] && gsutil -q cp "\$LOG" "gs://${GCP_BUCKET}/logs/live.log" 2>/dev/null || true
done' >> "${REMOTE_DIR}/logs/logsync.log" 2>&1 &
echo "\$!" > "${REMOTE_DIR}/logs/logsync.pid"

# Checkpoint sidecar: upload stable global_step_* directories every 5 minutes.
nohup bash "${REMOTE_DIR}/infra/sync_checkpoints.sh" --watch \
    >> "${REMOTE_DIR}/logs/checkpoint_sync.log" 2>&1 &
echo "$!" > "${REMOTE_DIR}/logs/checkpoint_sync.pid"

echo ""
echo "Training started in tmux session '${SESSION}'."
echo "Attach: tmux attach -t ${SESSION}"
echo "Live log: bash infra/watch_log.sh"
echo "Checkpoint sync: every 5 minutes (stable checkpoints only)."
REMOTE

# The watcher must run on the machine that launched train.sh (normally your PC),
# not inside the VM. It fetches from GCS after the VM terminates.
REPO_ROOT="${SCRIPT_DIR}/.."
PID_FILE="${REPO_ROOT}/logs/fetch_watcher.pid"
mkdir -p "${REPO_ROOT}/logs"
if [[ -f "${PID_FILE}" ]]; then
    OLD_PID="$(cat "${PID_FILE}")"
    if kill -0 "${OLD_PID}" 2>/dev/null; then
        echo "==> Stopping previous fetch watcher (PID ${OLD_PID})"
        kill "${OLD_PID}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
fi

nohup bash "${SCRIPT_DIR}/fetch_watcher.sh" \
    >> "${REPO_ROOT}/logs/fetch_watcher.log" 2>&1 &
WATCHER_PID=$!
disown "${WATCHER_PID}" 2>/dev/null || true
echo "${WATCHER_PID}" > "${PID_FILE}"
echo "==> Local fetch watcher started (PID ${WATCHER_PID})."
