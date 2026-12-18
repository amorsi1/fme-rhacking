#!/bin/bash
# Launch a training script on the VM inside a named tmux session.
# Disconnect-safe: training keeps running after you close the terminal.
#
# When training finishes (success or failure):
#   On the VM:    outputs are synced to GCS, then the VM shuts down.
#   On your Mac:  a background watcher (fetch_watcher.sh) detects the shutdown
#                 and runs `fetch.sh --from-gcs` to pull results locally.
#
# The watcher log is at logs/fetch_watcher.log.
# To kill it early: kill $(cat logs/fetch_watcher.pid)
#
# Usage:
#   bash infra/train.sh [--no-shutdown] [--strict-archive] <config-script> [extra verl args]
#
# Examples:
#   bash infra/train.sh configs/rlvr/run_qwen2.5-coder-3b-fft.sh
#   bash infra/train.sh --no-shutdown configs/rlvr/run_qwen2.5-coder-3b-fft.sh
#   bash infra/train.sh configs/sft/run_qwen2.5-coder-3b-fft.sh 2 checkpoints/sft-3b
#   bash infra/train.sh configs/rlvr/run_qwen2.5-coder-7b-lora.sh
#
# To follow the live log without SSH:
#   bash infra/watch_log.sh   (polls GCS every 30 s)
#
# --strict-archive (opt-in; Marin's L4 workflow, also the launch_remote.sh default):
#   uploads stable global_step_* checkpoints to GCS every 5 min with an
#   _UPLOAD_COMPLETE marker, archives with markers at exit, and leaves the VM
#   RUNNING if any upload fails. The local watcher then fetches only marked
#   checkpoints. Without the flag, behaviour is unchanged: sync everything,
#   warn on failures, shut down.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

NO_SHUTDOWN=0
STRICT_ARCHIVE=0
while [[ "${1:-}" == --* ]]; do
    case "$1" in
        --no-shutdown)    NO_SHUTDOWN=1 ;;
        --strict-archive) STRICT_ARCHIVE=1 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

CONFIG_SCRIPT="${1:?Usage: train.sh [--no-shutdown] [--strict-archive] <config-script> [extra args]}"
shift || true
EXTRA_ARGS="${*:-}"

SESSION="training"

echo "==> Launching '${CONFIG_SCRIPT}' on ${GCP_INSTANCE}"

"${GCLOUD_SSH[@]}" <<REMOTE
set -euo pipefail
source "\${HOME}/.local/bin/env"
cd "${REMOTE_DIR}"
source .env

# Kill any previous session with the same name so the script starts fresh.
# Orphaned ray workers survive the session and keep holding GPU memory, which
# makes the next run OOM spuriously, so clear them too.
tmux kill-session -t ${SESSION} 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
"${REMOTE_DIR}/.venv/bin/ray" stop --force >/dev/null 2>&1 || true
sleep 3
echo "GPU compute apps before launch: [\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"
mkdir -p logs

tmux new-session -d -s ${SESSION} \
    "cd ${REMOTE_DIR} && source .env && source \${HOME}/.local/bin/env && \
     source ${REMOTE_DIR}/.venv/bin/activate && \
     source ${REMOTE_DIR}/infra/vm_env.sh && \
     bash ${CONFIG_SCRIPT} ${EXTRA_ARGS} 2>&1 | tee logs/training_\$(date +%Y%m%d_%H%M%S).log ; \
     NO_SHUTDOWN=${NO_SHUTDOWN} STRICT_ARCHIVE=${STRICT_ARCHIVE} bash ${REMOTE_DIR}/infra/post_training.sh"

# Start a GCS log-sync sidecar: copies the live log to GCS every 30 s so
# watch_log.sh can follow it without SSH or an IAP tunnel.
nohup bash -c 'while sleep 30; do
    LOG=\$(ls -t ${REMOTE_DIR}/logs/training_*.log 2>/dev/null | head -1)
    [[ -n "\$LOG" ]] && gsutil -q cp "\$LOG" "gs://${GCP_BUCKET}/logs/live.log" 2>/dev/null || true
done' >> "${REMOTE_DIR}/logs/logsync.log" 2>&1 &
echo "\$!" > "${REMOTE_DIR}/logs/logsync.pid"

if [[ "${STRICT_ARCHIVE}" == "1" ]]; then
    # Checkpoint sidecar: upload stable global_step_* directories every 5 minutes.
    nohup bash "${REMOTE_DIR}/infra/sync_checkpoints.sh" --watch \
        >> "${REMOTE_DIR}/logs/checkpoint_sync.log" 2>&1 &
    echo "\$!" > "${REMOTE_DIR}/logs/checkpoint_sync.pid"
fi

echo ""
echo "Training started in tmux session '${SESSION}'."
echo "Live log: bash infra/watch_log.sh   (polls GCS every 30 s — no SSH needed)"
echo "Logs:     ${REMOTE_DIR}/logs/"
echo ""
if [[ "${STRICT_ARCHIVE}" == "1" ]]; then
    echo "Strict archive: checkpoints upload every 5 min; the VM stays up if any final upload fails."
fi
if [[ "${NO_SHUTDOWN}" == "1" ]]; then
    echo "On completion the VM will sync outputs to gs://${GCP_BUCKET} but will NOT shut down (--no-shutdown)."
else
    echo "On completion the VM will sync outputs to gs://${GCP_BUCKET} and shut down."
fi
REMOTE

# Kill any stale watcher from a previous run.
REPO_ROOT="${SCRIPT_DIR}/.."
PID_FILE="${REPO_ROOT}/logs/fetch_watcher.pid"
if [[ -f "${PID_FILE}" ]]; then
    OLD_PID=$(cat "${PID_FILE}")
    if kill -0 "${OLD_PID}" 2>/dev/null; then
        echo "==> Stopping previous fetch watcher (PID ${OLD_PID})"
        kill "${OLD_PID}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
fi

echo "==> Follow the live log (no SSH):  bash infra/watch_log.sh"
echo ""
mkdir -p "${REPO_ROOT}/logs"
FETCH_FLAGS=""
[[ "${STRICT_ARCHIVE}" == "1" ]] && FETCH_FLAGS="--completed-only"
FETCH_FLAGS="${FETCH_FLAGS}" nohup bash "${SCRIPT_DIR}/fetch_watcher.sh" \
    >> "${REPO_ROOT}/logs/fetch_watcher.log" 2>&1 &
WATCHER_PID=$!
disown "${WATCHER_PID}"
echo "${WATCHER_PID}" > "${PID_FILE}"
echo "==> Local watcher started (PID ${WATCHER_PID})."
echo "    Will fetch outputs automatically once VM shuts down."
echo "    Log: logs/fetch_watcher.log"
echo "    Kill: kill \$(cat logs/fetch_watcher.pid)"
