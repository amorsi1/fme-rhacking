#!/usr/bin/env bash
# Upload only completed/stable VERL global_step_* checkpoints to GCS.
# A completion marker is written only after rsync succeeds. Fetch scripts
# use that marker to avoid restoring an interrupted/partial upload.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

MODE="${1:---watch}"
INTERVAL_SECONDS=300
STABLE_MINUTES=2
CHECKPOINT_ROOT="${REMOTE_DIR}/checkpoints"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

sync_one() {
    local dir="$1"
    local relative dest marker tmp

    relative="${dir#${CHECKPOINT_ROOT}/}"
    dest="gs://${GCP_BUCKET}/checkpoints/${relative}"
    marker="${dest}/_UPLOAD_COMPLETE"

    if gsutil -q stat "${marker}" >/dev/null 2>&1; then
        return 0
    fi

    if [[ "${MODE}" != "--final" ]]; then
        # A checkpoint is considered stable only when no file inside it has
        # changed in the last two minutes.
        if find "${dir}" -type f -mmin "-${STABLE_MINUTES}" -print -quit | grep -q .; then
            log "Skipping still-changing checkpoint: ${relative}"
            return 0
        fi
    fi

    log "Uploading checkpoint: ${relative}"
    if ! gcloud storage rsync "${dir}" "${dest}" --recursive; then
        log "ERROR: upload failed: ${relative}"
        return 1
    fi

    tmp="$(mktemp)"
    printf 'uploaded_at=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "${tmp}"
    if ! gcloud storage cp "${tmp}" "${marker}"; then
        rm -f "${tmp}"
        log "ERROR: could not write completion marker: ${relative}"
        return 1
    fi
    rm -f "${tmp}"
    log "Checkpoint archived: ${relative}"
}

sync_all() {
    local failed=0 dir
    if [[ ! -d "${CHECKPOINT_ROOT}" ]]; then
        log "No local checkpoints directory; nothing to upload."
        return 0
    fi

    while IFS= read -r -d '' dir; do
        if ! sync_one "${dir}"; then
            failed=1
        fi
    done < <(find "${CHECKPOINT_ROOT}" -mindepth 2 -maxdepth 4 -type d -name 'global_step_*' -print0)

    return "${failed}"
}

case "${MODE}" in
    --final)
        sync_all
        ;;
    --watch)
        log "Checkpoint sync watcher started (interval: ${INTERVAL_SECONDS}s)."
        while true; do
            sleep "${INTERVAL_SECONDS}"
            sync_all || log "WARNING: one or more checkpoint uploads failed; will retry."
        done
        ;;
    *)
        echo "Usage: $0 [--watch|--final]" >&2
        exit 2
        ;;
esac
