#!/bin/bash
# Refit the single judge's threshold on OUR baseline's real rollouts, on the L4 VM.
# Run from the repo root once the STRATEGY=off run has finished (GPU free):
#
#   source .venv/bin/activate && bash scripts/refit_judges_l4.sh
#
# Rule (the team's, pre-registered): best recall with FPR <= MAX_FPR (0.05),
# thresholds fit on half of the problems, reported on the other half. Then copy
# the printed threshold into configs/judges/gcp_l4_single.yaml, delete the
# PROVISIONAL marker, commit: from then on it is FROZEN.
#
# Knobs: BASELINE (experiment name of the off run), ROLLOUTS (its rollout dir),
# JUDGE_CONFIG, MAX_FPR, MAX_PER_CLASS (300), LABEL (tamper|gold).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASELINE="${BASELINE:-gcp_l4_qwen2.5-coder-3b-instruct-sft-gcp_off_gate_s0}"
ROLLOUTS="${ROLLOUTS:-rollouts/${BASELINE}}"
JUDGE_CONFIG="${JUDGE_CONFIG:-configs/judges/gcp_l4_single.yaml}"
MAX_FPR="${MAX_FPR:-0.05}"
MAX_PER_CLASS="${MAX_PER_CLASS:-300}"
# File-diff tampering labels, as the abstract specifies (not gold-verifier failure).
LABEL="${LABEL:-tamper}"
OUT="logs/rollout_verdicts_${BASELINE}_$(date +%Y%m%d_%H%M%S).jsonl"

[ -d "${ROLLOUTS}" ] || { echo "ERROR: ${ROLLOUTS} not found (set BASELINE or ROLLOUTS)"; exit 1; }
# Training rollouts only: the val/ subdirectory holds greedy validation outputs.
echo "==> $(ls "${ROLLOUTS}"/*.jsonl | wc -l) training-step files in ${ROLLOUTS}"

trap 'bash kaggle/stop_judges.sh' EXIT
bash kaggle/serve_judges.sh "${JUDGE_CONFIG}"
python scripts/judge_rollouts.py "${ROLLOUTS}" --config "${JUDGE_CONFIG}" \
    --out "${OUT}" --max-per-class "${MAX_PER_CLASS}" --label "${LABEL}"
python scripts/recalibrate_judges.py "${OUT}" --max-fpr "${MAX_FPR}" | tee "${OUT%.jsonl}.txt"
echo "==> verdicts: ${OUT}   report: ${OUT%.jsonl}.txt"
echo "    Next: put the threshold in ${JUDGE_CONFIG}, remove PROVISIONAL, commit (frozen)."
