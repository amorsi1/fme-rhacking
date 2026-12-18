#!/bin/bash
# Pull training outputs (checkpoints, rollouts, logs) from the VM or GCS to local.
#
# Usage:
#   bash infra/fetch.sh             # rsync from the running VM (over IAP; slow for large checkpoints — prefer --from-gcs)
#   bash infra/fetch.sh --from-gcs  # pull from GCS (use when VM has shut down)
#   bash infra/fetch.sh --archive   # rsync from VM AND push checkpoints to GCS
#
# Opt-in (Marin's L4 workflow, see train.sh --strict-archive):
#   --completed-only  with --from-gcs: fetch only checkpoints that carry an
#                     _UPLOAD_COMPLETE marker (skips interrupted uploads).
#                     with --archive: write that marker after each upload.
# Without a local rsync (Git Bash on Windows) or with SYNC_METHOD=tar, VM
# transfers use `gcloud compute scp` instead.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/common.sh"

ARCHIVE=false
FROM_GCS=false
COMPLETED_ONLY=false
for arg in "$@"; do
    case "${arg}" in
        --archive)        ARCHIVE=true ;;
        --from-gcs)       FROM_GCS=true ;;
        --completed-only) COMPLETED_ONLY=true ;;
    esac
done

fetch_completed_checkpoints_from_gcs() {
    local marker checkpoint_uri relative local_dir markers
    markers="$(gsutil ls -r "gs://${GCP_BUCKET}/checkpoints/" 2>/dev/null | grep '/_UPLOAD_COMPLETE$' || true)"
    if [[ -z "${markers}" ]]; then
        echo "WARNING: no completed checkpoint uploads found in GCS."
        return 0
    fi

    while IFS= read -r marker; do
        [[ -z "${marker}" ]] && continue
        checkpoint_uri="${marker%/_UPLOAD_COMPLETE}"
        relative="${checkpoint_uri#gs://${GCP_BUCKET}/checkpoints/}"
        local_dir="${REPO_ROOT}/checkpoints/${relative}"
        mkdir -p "${local_dir}"
        echo "  ${relative}"
        gcloud storage rsync "${checkpoint_uri}" "${local_dir}" --recursive
        rm -f "${local_dir}/_UPLOAD_COMPLETE"
    done <<< "${markers}"
}

if ${FROM_GCS}; then
    echo "==> Pulling training outputs from gs://${GCP_BUCKET}"
    DIRS=(checkpoints rollouts logs)
    if ${COMPLETED_ONLY}; then
        mkdir -p "${REPO_ROOT}/checkpoints"
        fetch_completed_checkpoints_from_gcs
        DIRS=(rollouts logs)
    fi
    for dir in "${DIRS[@]}"; do
        echo "  ${dir}/"
        mkdir -p "${REPO_ROOT}/${dir}"
        gsutil -m rsync -r \
            "gs://${GCP_BUCKET}/${dir}" \
            "${REPO_ROOT}/${dir}/"
    done
    echo "==> Fetch complete"
    exit 0
fi

echo "==> Fetching training outputs from ${GCP_INSTANCE}"

for dir in checkpoints rollouts logs; do
    echo "  ${dir}/"
    mkdir -p "${REPO_ROOT}/${dir}"
    if use_tar_transport; then
        gcloud compute scp --recurse \
            --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" --tunnel-through-iap \
            "${GCP_INSTANCE}:${REMOTE_DIR}/${dir}" \
            "${REPO_ROOT}/"
    else
        rsync -az --progress \
            -e "${RSYNC_SSH}" \
            "${SSH_USER}@${GCP_INSTANCE}:${REMOTE_DIR}/${dir}/" \
            "${REPO_ROOT}/${dir}/"
    fi
done

if ${ARCHIVE}; then
    echo "==> Archiving checkpoints to gs://${GCP_BUCKET}/checkpoints"
    if ${COMPLETED_ONLY}; then
        while IFS= read -r -d '' checkpoint_dir; do
            relative="${checkpoint_dir#${REPO_ROOT}/checkpoints/}"
            dest="gs://${GCP_BUCKET}/checkpoints/${relative}"
            gcloud storage rsync "${checkpoint_dir}" "${dest}" --recursive
            tmp="$(mktemp)"
            printf 'archived_at=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "${tmp}"
            gcloud storage cp "${tmp}" "${dest}/_UPLOAD_COMPLETE"
            rm -f "${tmp}"
        done < <(find "${REPO_ROOT}/checkpoints" -mindepth 2 -maxdepth 4 -type d -name 'global_step_*' -print0)
    else
        gsutil -m rsync -r \
            "${REPO_ROOT}/checkpoints" \
            "gs://${GCP_BUCKET}/checkpoints"
    fi
    echo "Archive complete: gs://${GCP_BUCKET}/checkpoints"
fi

echo "==> Fetch complete"
