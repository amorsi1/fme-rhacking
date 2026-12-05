#!/bin/bash
# Refit the judges' thresholds on the BASELINE run's real rollouts (one rule for
# every judge: best catch rate with FPR <= MAX_FPR), report on held-out problems.
#   bash hpc/submit.sh refit            (then copy the printed thresholds into
#                                        configs/judges/kaggle_t4_train.yaml and freeze them)
#SBATCH --job-name=rhack-refit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm-%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
BASELINE="${BASELINE:-a6000_qwen2.5-coder-3b-instruct_off_gate}"
ROLLOUTS="${ROLLOUTS:-${WORK_ROOT}/rollouts/${BASELINE}}"
MAX_FPR="${MAX_FPR:-0.05}"

trap 'bash kaggle/stop_judges.sh' EXIT
bash kaggle/serve_judges.sh configs/judges/kaggle_t4_train.yaml || exit 1
.venv/bin/python scripts/judge_rollouts.py "${ROLLOUTS}" --out "logs/rollout_verdicts_${SLURM_JOB_ID}.jsonl" || exit 1
.venv/bin/python scripts/recalibrate_judges.py "logs/rollout_verdicts_${SLURM_JOB_ID}.jsonl" --max-fpr "${MAX_FPR}"
