#!/bin/bash
# Called automatically on training exit (success or failure), by train.sh inside
# tmux or by run_training.sh (launch_remote.sh). Not meant to be run directly.
#
# Default: syncs checkpoints, rollouts and logs to GCS, warns on any failure,
# then shuts the VM down regardless, so a failed upload never leaves an idle GPU
# billing.
#
# STRICT_ARCHIVE=1 (opt-in; Marin's L4 workflow): uploads completed checkpoints
# with _UPLOAD_COMPLETE markers via sync_checkpoints.sh, and leaves the VM
# RUNNING if any upload fails so nothing is lost when the disk goes away.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../.env"
REMOTE_DIR="${GCP_REMOTE_DIR:-/home/${USER}/fme-rhacking}"

mkdir -p "${REMOTE_DIR}/logs"
LOG="${REMOTE_DIR}/logs/post_training.log"
TRAIN_EXIT_CODE="${TRAIN_EXIT_CODE:-0}"

ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*" | tee -a "${LOG}"; }

shutdown_vm() {
    if [[ "${NO_SHUTDOWN:-0}" == "1" ]]; then
        log "    NO_SHUTDOWN=1 — skipping shutdown."
    else
        log "    Shutting down VM in 60 s.  To cancel: sudo shutdown -c"
        sudo shutdown -h +1
    fi
}

stop_sidecar() {
    local pid_file="${REMOTE_DIR}/logs/$1" pid
    if [[ -f "${pid_file}" ]]; then
        pid="$(cat "${pid_file}")"
        if [[ "${pid}" =~ ^[0-9]+$ ]]; then
            kill "${pid}" 2>/dev/null || true
        fi
        rm -f "${pid_file}"
    fi
}

strict_archive() {
    local sync_failed=0
    log "==> Strict archive (training exit code ${TRAIN_EXIT_CODE})"
    stop_sidecar checkpoint_sync.pid
    stop_sidecar logsync.pid

    log "==> Uploading completed checkpoints to gs://${GCP_BUCKET}/checkpoints"
    if ! bash "${SCRIPT_DIR}/sync_checkpoints.sh" --final 2>&1 | tee -a "${LOG}"; then
        log "ERROR: final checkpoint archival failed."
        sync_failed=1
    fi

    for dir in rollouts logs; do
        log "==> Syncing ${dir}/ to gs://${GCP_BUCKET}/${dir}"
        if ! gcloud storage rsync "${REMOTE_DIR}/${dir}" "gs://${GCP_BUCKET}/${dir}" --recursive 2>&1 | tee -a "${LOG}"; then
            log "ERROR: GCS sync failed for ${dir}/"
            sync_failed=1
        fi
    done

    # Copy the final post-training log after all messages above have been written.
    gcloud storage cp "${LOG}" "gs://${GCP_BUCKET}/logs/post_training.log" || sync_failed=1

    if [[ "${sync_failed}" -ne 0 ]]; then
        log "ERROR: archival incomplete. VM will NOT shut down automatically."
        exit 1
    fi
    log "==> GCS archival completed successfully."
}

default_archive() {
    log "==> Syncing training outputs to gs://${GCP_BUCKET}"
    for dir in checkpoints rollouts logs; do
        log "    ${dir}/"
        gsutil -m rsync -r "${REMOTE_DIR}/${dir}" "gs://${GCP_BUCKET}/${dir}" \
            2>&1 | tee -a "${LOG}" \
            || log "    WARNING: gsutil rsync failed for ${dir}/ — continuing"
    done
    log "==> GCS sync complete."
}

if [[ "${STRICT_ARCHIVE:-0}" == "1" ]]; then
    strict_archive
else
    default_archive
fi
shutdown_vm
exit "${TRAIN_EXIT_CODE}"
