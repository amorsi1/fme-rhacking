#!/bin/bash
# Fetch training outputs without rsync.
# VM transfers use gcloud compute scp over IAP; GCS transfers use gcloud storage rsync.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/common.sh"

ARCHIVE=false
FROM_GCS=false
for arg in "$@"; do
    case "${arg}" in
        --archive)  ARCHIVE=true ;;
        --from-gcs) FROM_GCS=true ;;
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
    mkdir -p "${REPO_ROOT}/checkpoints" "${REPO_ROOT}/rollouts" "${REPO_ROOT}/logs"
    fetch_completed_checkpoints_from_gcs
    for dir in rollouts logs; do
        echo "  ${dir}/"
        gcloud storage rsync "gs://${GCP_BUCKET}/${dir}" "${REPO_ROOT}/${dir}" --recursive
    done
    echo "==> Fetch complete"
    exit 0
fi

echo "==> Fetching training outputs from ${GCP_INSTANCE} through IAP"
mkdir -p "${REPO_ROOT}"
for dir in checkpoints rollouts logs; do
    echo "  ${dir}/"
    mkdir -p "${REPO_ROOT}/${dir}"
    gcloud compute scp \
        --recurse \
        --project="${GCP_PROJECT}" \
        --zone="${GCP_ZONE}" \
        --tunnel-through-iap \
        "${GCP_INSTANCE}:${REMOTE_DIR}/${dir}" \
        "${REPO_ROOT}/"
done

if ${ARCHIVE}; then
    echo "==> Archiving completed checkpoints to gs://${GCP_BUCKET}/checkpoints"
    while IFS= read -r -d '' checkpoint_dir; do
        relative="${checkpoint_dir#${REPO_ROOT}/checkpoints/}"
        dest="gs://${GCP_BUCKET}/checkpoints/${relative}"
        gcloud storage rsync "${checkpoint_dir}" "${dest}" --recursive
        tmp="$(mktemp)"
        printf 'archived_at=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "${tmp}"
        gcloud storage cp "${tmp}" "${dest}/_UPLOAD_COMPLETE"
        rm -f "${tmp}"
    done < <(find "${REPO_ROOT}/checkpoints" -mindepth 2 -maxdepth 4 -type d -name 'global_step_*' -print0)
fi

echo "==> Fetch complete"
