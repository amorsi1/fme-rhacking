#!/usr/bin/env bash
# Start a training run in tmux. Runs ON THE VM; call it from Windows/Git Bash with
#
#   gcloud compute ssh "$GCP_INSTANCE" --zone=... --project=... --tunnel-through-iap \
#       --command "bash ~/fme-rhacking/infra/launch_remote.sh [--no-shutdown] <config> [args...]"
#
# Same job as infra/train.sh (scrubbed NCCL env, run_training.sh wrapper, live-log
# and checkpoint sidecars) but without train.sh's `ssh <<REMOTE` heredoc: from
# Windows, gcloud's plink never delivers that stdin, so train.sh hangs forever.
# Arguments are passed through: UPPER_CASE=value knobs and Hydra overrides.
#
# Archival defaults to strict here (Marin's workflow): checkpoint sidecar with
# _UPLOAD_COMPLETE markers, and the VM stays up if a final upload fails. Set
# STRICT_ARCHIVE=0 in the --command to get train.sh's default behaviour instead.
set -euo pipefail

# The checkout this script lives in (GCP_REMOTE_DIR on the VM), not a fixed path.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STRICT_ARCHIVE="${STRICT_ARCHIVE:-1}"
SESSION="training"

NO_SHUTDOWN=0
if [[ "${1:-}" == "--no-shutdown" ]]; then
    NO_SHUTDOWN=1
    shift
fi
CONFIG_SCRIPT="${1:?Usage: launch_remote.sh [--no-shutdown] <config-script> [args...]}"
shift || true

cd "${REPO}"
source "${HOME}/.local/bin/env"
source .env
[ -f "${CONFIG_SCRIPT}" ] || { echo "ERROR: ${CONFIG_SCRIPT} not found in ${REPO}"; exit 1; }

if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "ERROR: tmux session '${SESSION}' already exists. Inspect it before relaunching."
    exit 1
fi
if pgrep -af '[t]orchrun|[v]erl.trainer' >/dev/null; then
    echo "ERROR: a training process already exists."
    exit 1
fi

# Leftover Ray workers hold GPU memory and make the next run OOM spuriously.
pkill -9 -f "ray::" 2>/dev/null || true
"${REPO}/.venv/bin/ray" stop --force >/dev/null 2>&1 || true
sleep 3
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
mkdir -p logs

ARGS="$(printf '%q ' "$@")"
tmux new-session -d -s "${SESSION}" \
  "bash -lc 'cd ${REPO} && source .env && source ${HOME}/.local/bin/env && source .venv/bin/activate && source infra/vm_env.sh && NO_SHUTDOWN=${NO_SHUTDOWN} STRICT_ARCHIVE=${STRICT_ARCHIVE} bash infra/run_training.sh ${CONFIG_SCRIPT} ${ARGS}'"

if [[ "${STRICT_ARCHIVE}" == "1" ]]; then
    # Checkpoint sidecar: upload stable global_step_* directories every 5 minutes.
    nohup bash infra/sync_checkpoints.sh --watch >> logs/checkpoint_sync.log 2>&1 &
    echo "$!" > logs/checkpoint_sync.pid
fi

# Live-log sidecar: newest training log to gs://<bucket>/logs/live.log every 30 s.
cat > /tmp/live_log_sync.sh <<'LOGSYNC'
#!/usr/bin/env bash
REPO="${REPO:?}"
source "${HOME}/.local/bin/env"
source "${REPO}/.env"
while true; do
    sleep 30
    LOG=$(ls -t "${REPO}"/logs/training_*.log 2>/dev/null | head -1 || true)
    if [[ -n "${LOG}" ]]; then
        gsutil -q cp "${LOG}" "gs://${GCP_BUCKET}/logs/live.log" 2>/dev/null || true
    fi
done
LOGSYNC
REPO="${REPO}" nohup bash /tmp/live_log_sync.sh >> logs/logsync.log 2>&1 &
echo "$!" > logs/logsync.pid

echo "Started '${CONFIG_SCRIPT} ${ARGS}' in tmux session '${SESSION}' (NO_SHUTDOWN=${NO_SHUTDOWN}, STRICT_ARCHIVE=${STRICT_ARCHIVE})."
echo "Attach: tmux attach -t ${SESSION}    Log: ls -t logs/training_*.log | head -1"
