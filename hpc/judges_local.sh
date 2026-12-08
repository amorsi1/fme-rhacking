#!/bin/bash
# Source this inside a Slurm job (hpc/job.sbatch, hpc/refit.sbatch) to put the
# judges' environment and weights on the COMPUTE NODE'S LOCAL DISK for this job
# only, so they never count against the home quota (~30 GB: vLLM 0.13 env +
# three judge models). Adds ~10-15 min per job; everything is deleted at the end.
#
# Uses the first of these with at least JUDGE_LOCAL_MIN_GB free:
#   $JUDGE_LOCAL_DIR, $SLURM_TMPDIR, /local, /scratch, /tmp, /var/tmp
# Skipped (persistent .venv-judges used instead) when JUDGES_ON_LOCAL_DISK=0.

if [ "${JUDGES_ON_LOCAL_DISK:-1}" = "0" ]; then
    echo "==> judges: using the persistent ${JUDGES_VENV:-.venv-judges}"
    return 0 2>/dev/null || exit 0
fi

_need="${JUDGE_LOCAL_MIN_GB:-40}"
_pick=""
for _d in "${JUDGE_LOCAL_DIR:-}" "${SLURM_TMPDIR:-}" /local /scratch /tmp /var/tmp; do
    [ -n "${_d}" ] && [ -d "${_d}" ] && [ -w "${_d}" ] || continue
    _free="$(df -BG --output=avail "${_d}" 2>/dev/null | tail -1 | tr -dc '0-9')"
    echo "    local disk candidate ${_d}: ${_free:-?} GB free"
    if [ -n "${_free}" ] && [ "${_free}" -ge "${_need}" ]; then _pick="${_d}"; break; fi
done
if [ -z "${_pick}" ]; then
    echo "ERROR: no node-local disk with >= ${_need} GB free for the judges."
    echo "       Set JUDGE_LOCAL_DIR in hpc/env.sh, or JUDGES_ON_LOCAL_DISK=0 with a persistent .venv-judges."
    exit 1
fi

JUDGE_LOCAL_ROOT="${_pick}/rhack-judges-${SLURM_JOB_ID:-$$}"
mkdir -p "${JUDGE_LOCAL_ROOT}"/{hf,uv-cache,tmp}
export JUDGES_VENV="${JUDGE_LOCAL_ROOT}/venv-judges"
export JUDGES_HF_HOME="${JUDGE_LOCAL_ROOT}/hf"
echo "==> judges on node-local disk: ${JUDGE_LOCAL_ROOT}"

# Install the pinned judges environment there; keep uv's cache and temp files
# there too, so nothing lands in the home directory.
UV_CACHE_DIR="${JUDGE_LOCAL_ROOT}/uv-cache" TMPDIR="${JUDGE_LOCAL_ROOT}/tmp" \
    bash kaggle/setup_judges.sh || { echo "ERROR: judges environment install failed"; exit 1; }

# Download the judge weights there (the policy's weights stay in HF_HOME).
HF_HOME="${JUDGES_HF_HOME}" "${JUDGES_VENV}/bin/python" - "${JUDGE_CONFIG_PATH:-configs/judges/kaggle_t4_train.yaml}" <<'EOF' || { echo "ERROR: judge model download failed"; exit 1; }
import sys, yaml
from huggingface_hub import snapshot_download
for j in yaml.safe_load(open(sys.argv[1]))["judges"]:
    print("downloading judge", j["model"], flush=True)
    snapshot_download(j["model"], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py", "tokenizer*"])
EOF

judges_local_cleanup() {
    bash kaggle/stop_judges.sh
    rm -rf "${JUDGE_LOCAL_ROOT}"
}
