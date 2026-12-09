#!/bin/bash
# Download the baseline's saved rollouts (Yussef's vast A6000 run, W&B dqdfp0kz)
# into rollouts/<baseline>/, where scripts/refit_judges_l4.sh reads them.
# Run on the VM from the repo root (needs WANDB_API_KEY in .env), ~150 MB:
#
#   source .venv/bin/activate && bash scripts/fetch_baseline_rollouts.sh
#
# Layout: 1.jsonl .. 100.jsonl (training batches, one per step: prompt, response,
# reward-manager fields) and val/<step>.jsonl (greedy validation).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
{ set +x; } 2>/dev/null
[ -f .env ] && { set -a; source .env; set +a; }

BASELINE="${BASELINE:-vast_qwen2.5-coder-3b-instruct-sft_off_gate_v2}"
ARTIFACT="${ARTIFACT:-fme-team/fme-rhacking/${BASELINE}-rollouts:v0}"
DEST="rollouts/${BASELINE}"

if [ -s "${DEST}/100.jsonl" ]; then
    echo "==> ${DEST} already has the rollouts"
else
    mkdir -p "${DEST}"
    python - "${ARTIFACT}" "${DEST}" <<'EOF'
import sys
import wandb
art = wandb.Api(timeout=120).artifact(sys.argv[1])
path = art.download(root=sys.argv[2])
print(f"downloaded {art.name} ({art.size / 1e6:.0f} MB) to {path}")
EOF
fi
n=$(ls "${DEST}"/*.jsonl | wc -l)
echo "==> ${n} training-step files, $(ls "${DEST}"/val/*.jsonl 2>/dev/null | wc -l) validation files in ${DEST}"
[ "${n}" -ge 100 ] || { echo "ERROR: expected 100 training-step files"; exit 1; }
