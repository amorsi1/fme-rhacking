#!/bin/bash
# Sync source code to the VM without rsync.
# Uses a tar archive + gcloud compute scp over IAP.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/common.sh"

LOCAL_ARCHIVE="$(mktemp "${TMPDIR:-/tmp}/fme-rhacking-sync-XXXXXX.tar.gz")"
REMOTE_ARCHIVE="/tmp/fme-rhacking-sync-$(date +%s)-$$.tar.gz"
cleanup() { rm -f "${LOCAL_ARCHIVE}"; }
trap cleanup EXIT

echo "==> Creating source archive (excluding data, checkpoints and environments)"
tar -czf "${LOCAL_ARCHIVE}" \
    -C "${REPO_ROOT}" \
    --exclude='./.venv' \
    --exclude='./.venv-judges' \
    --exclude='./models' \
    --exclude='./vendor' \
    --exclude='./data' \
    --exclude='./checkpoints' \
    --exclude='./rollouts' \
    --exclude='./wandb' \
    --exclude='./logs' \
    --exclude='./__pycache__' \
    --exclude='*.egg-info' \
    --exclude='./.git' \
    --exclude='./.context' \
    .

echo "==> Copying archive to ${GCP_INSTANCE} through IAP"
gcloud compute scp \
    --project="${GCP_PROJECT}" \
    --zone="${GCP_ZONE}" \
    --tunnel-through-iap \
    "${LOCAL_ARCHIVE}" \
    "${GCP_INSTANCE}:${REMOTE_ARCHIVE}"

echo "==> Extracting code and installing dependencies on VM"
# --command, not a `<<REMOTE` heredoc: from Windows, gcloud's plink never delivers
# the heredoc on stdin, so the ssh hangs with the archive copied but not extracted.
"${GCLOUD_SSH[@]}" --command "set -euo pipefail; source \"\${HOME}/.local/bin/env\"; \
mkdir -p '${REMOTE_DIR}'; tar -xzf '${REMOTE_ARCHIVE}' -C '${REMOTE_DIR}'; \
rm -f '${REMOTE_ARCHIVE}'; cd '${REMOTE_DIR}'; uv sync --extra gpu"

echo "==> Sync complete"
