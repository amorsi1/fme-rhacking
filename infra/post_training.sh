#!/bin/bash
# Called by run_training.sh after training exits. Archives completed checkpoints,
# rollouts and logs. The VM is shut down only if all archival operations succeed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../.env"
REMOTE_DIR="${GCP_REMOTE_DIR:-/home/${USER}/fme-rhacking}"
LOG="${REMOTE_DIR}/logs/post_training.log"
TRAIN_EXIT_CODE="${TRAIN_EXIT_CODE:-0}"
SYNC_FAILED=0

mkdir -p "${REMOTE_DIR}/logs"
ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*" | tee -a "${LOG}"; }

stop_sidecar() {
    local pid_file="$1" pid
    if [[ -f "${REMOTE_DIR}/logs/${pid_file}" ]]; then
        pid="$(cat "${REMOTE_DIR}/logs/${pid_file}")"
        if [[ "${pid}" =~ ^[0-9]+$ ]]; then
            kill "${pid}" 2>/dev/null || true
        fi
        rm -f "${REMOTE_DIR}/logs/${pid_file}"
    fi
}

log "==> Training exit code: ${TRAIN_EXIT_CODE}"
stop_sidecar checkpoint_sync.pid
stop_sidecar logsync.pid

log "==> Uploading completed checkpoints to gs://${GCP_BUCKET}/checkpoints"
if ! bash "${SCRIPT_DIR}/sync_checkpoints.sh" --final 2>&1 | tee -a "${LOG}"; then
    log "ERROR: final checkpoint archival failed."
    SYNC_FAILED=1
fi

for dir in rollouts logs; do
    log "==> Syncing ${dir}/ to gs://${GCP_BUCKET}/${dir}"
    if ! gcloud storage rsync "${REMOTE_DIR}/${dir}" "gs://${GCP_BUCKET}/${dir}" --recursive 2>&1 | tee -a "${LOG}"; then
        log "ERROR: GCS sync failed for ${dir}/"
        SYNC_FAILED=1
    fi
done

# Copy the final post-training log after all messages above have been written.
gcloud storage cp "${LOG}" "gs://${GCP_BUCKET}/logs/post_training.log" || SYNC_FAILED=1

if [[ "${SYNC_FAILED}" -ne 0 ]]; then
    log "ERROR: archival incomplete. VM will NOT shut down automatically."
    exit 1
fi

log "==> GCS archival completed successfully."
if [[ "${NO_SHUTDOWN:-0}" == "1" ]]; then
    log "NO_SHUTDOWN=1 — skipping shutdown."
else
    log "Shutting down VM in 60 seconds. To cancel: sudo shutdown -c"
    sudo shutdown -h +1
fi

exit "${TRAIN_EXIT_CODE}"
