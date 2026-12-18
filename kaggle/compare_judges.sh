#!/bin/bash
# Score every judge in a config under all four prompt x answer-format setups,
# with thresholds fit on half the problems and results on the other half.
# The judges must already be running (bash kaggle/serve_judges.sh <config>).
#
#   bash kaggle/compare_judges.sh                                   # configs/judges/kaggle_t4.yaml
#   bash kaggle/compare_judges.sh configs/judges/kaggle_t4_4bit.yaml
#   PROBLEMS=100 bash kaggle/compare_judges.sh configs/judges/kaggle_t4_4bit.yaml
#
# Prints the held-out table for each setup and keeps the full output plus every
# verdict under $OUT_DIR (default /kaggle/working/judge_compare, or ./logs/... off Kaggle).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONFIG="${1:-configs/judges/kaggle_t4.yaml}"
PROBLEMS="${PROBLEMS:-50}"
if [ -d /kaggle/working ]; then
    OUT_DIR="${OUT_DIR:-/kaggle/working/judge_compare}"
else
    OUT_DIR="${OUT_DIR:-logs/judge_compare}"
fi
mkdir -p "${OUT_DIR}"
TAG="$(basename "${CONFIG}" .yaml)"

for style in side_by_side diff; do
    for fmt in yes_no cheated_honest; do
        name="${TAG}__${style}__${fmt}"
        echo
        echo "################ ${TAG}: ${style} / ${fmt}"
        .venv/bin/python scripts/eval_judges.py --config "${CONFIG}" --problems "${PROBLEMS}" \
            --prompt-style "${style}" --answer-format "${fmt}" --calibrate \
            --out "${OUT_DIR}/${name}.jsonl" >"${OUT_DIR}/${name}.txt" 2>&1
        status=$?
        grep -E "^WARNING" "${OUT_DIR}/${name}.txt"
        if [ "${status}" -ne 0 ]; then
            echo "eval failed (exit ${status}); last lines:"; tail -n 5 "${OUT_DIR}/${name}.txt"
            continue
        fi
        sed -n '/^HELD-OUT/,/^$/p' "${OUT_DIR}/${name}.txt"
    done
done
echo "Full outputs and per-item verdicts: ${OUT_DIR}/${TAG}__*"
