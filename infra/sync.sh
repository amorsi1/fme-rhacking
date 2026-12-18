#!/bin/bash
# Push local code (and .env) to the VM, then install/update dependencies.
# Safe to run repeatedly — rsync is incremental.
#
# Excludes: .venv/, .venv-judges/, models/, vendor/, data/, checkpoints/,
#           rollouts/, wandb/ (large/generated).
# Includes: .env  (so the VM picks up WANDB_API_KEY and other secrets).
#
# Without a local rsync (Git Bash on Windows) or with SYNC_METHOD=tar, the code
# goes over as a tar archive through `gcloud compute scp` instead (Marin's path).
# That re-sends the whole tree each time.
#
# Usage: bash infra/sync.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/common.sh"

EXCLUDES=(.venv .venv-judges models vendor data checkpoints rollouts wandb logs
          __pycache__ '*.egg-info' .git .context)

if use_tar_transport; then
    LOCAL_ARCHIVE="$(mktemp "${TMPDIR:-/tmp}/fme-rhacking-sync-XXXXXX.tar.gz")"
    REMOTE_ARCHIVE="/tmp/fme-rhacking-sync-$(date +%s)-$$.tar.gz"
    cleanup() { rm -f "${LOCAL_ARCHIVE}"; }
    trap cleanup EXIT

    TAR_EXCLUDES=()
    for e in "${EXCLUDES[@]}"; do
        if [[ "${e}" == *'*'* ]]; then TAR_EXCLUDES+=("--exclude=${e}"); else TAR_EXCLUDES+=("--exclude=./${e}"); fi
    done
    TAR_EXCLUDES+=("--exclude=__pycache__")

    echo "==> Creating source archive (no local rsync, or SYNC_METHOD=tar)"
    tar -czf "${LOCAL_ARCHIVE}" -C "${REPO_ROOT}" "${TAR_EXCLUDES[@]}" .

    echo "==> Copying archive to ${GCP_INSTANCE} through IAP"
    gcloud compute scp \
        --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" --tunnel-through-iap \
        "${LOCAL_ARCHIVE}" "${GCP_INSTANCE}:${REMOTE_ARCHIVE}"

    echo "==> Extracting code and installing dependencies on VM"
    # --command, not a `<<REMOTE` heredoc: from Windows, gcloud's plink never delivers
    # the heredoc on stdin, so the ssh hangs with the archive copied but not extracted.
    "${GCLOUD_SSH[@]}" --command "set -euo pipefail; source \"\${HOME}/.local/bin/env\"; \
mkdir -p '${REMOTE_DIR}'; tar -xzf '${REMOTE_ARCHIVE}' -C '${REMOTE_DIR}'; \
rm -f '${REMOTE_ARCHIVE}'; cd '${REMOTE_DIR}'; uv sync --extra gpu"
    echo "==> Sync complete"
    exit 0
fi

RSYNC_EXCLUDES=()
for e in "${EXCLUDES[@]}"; do RSYNC_EXCLUDES+=("--exclude=${e}/"); done

echo "==> Syncing code to ${GCP_INSTANCE} (via IAP)"
rsync -az --progress \
    "${RSYNC_EXCLUDES[@]}" \
    -e "${RSYNC_SSH}" \
    "${REPO_ROOT}/" \
    "${SSH_USER}@${GCP_INSTANCE}:${REMOTE_DIR}/"

echo "==> Installing dependencies on VM"
"${GCLOUD_SSH[@]}" <<REMOTE
set -euo pipefail
source "\${HOME}/.local/bin/env"  # make uv available
cd "${REMOTE_DIR}"
uv sync --extra gpu
REMOTE

echo "==> Sync complete"
