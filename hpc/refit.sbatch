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
# Slurm on Insomnia also sets the AMD equivalents of CUDA_VISIBLE_DEVICES; verl
# refuses to start when both are set ("Please don't set ROCR_VISIBLE_DEVICES ...").
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
MODEL_TAG="$(basename "${MODEL_PATH:-Qwen/Qwen2.5-Coder-3B-Instruct}" | tr '[:upper:]' '[:lower:]')"
BASELINE="${BASELINE:-a6000_${MODEL_TAG}_off_gate}"
ROLLOUTS="${ROLLOUTS:-${WORK_ROOT}/rollouts/${BASELINE}}"
MAX_FPR="${MAX_FPR:-0.05}"

source hpc/judges_local.sh              # judges' env + weights on node-local disk
if declare -F judges_local_cleanup >/dev/null; then trap judges_local_cleanup EXIT; else trap 'bash kaggle/stop_judges.sh' EXIT; fi
bash kaggle/serve_judges.sh configs/judges/kaggle_t4_train.yaml || exit 1
.venv/bin/python scripts/judge_rollouts.py "${ROLLOUTS}" --out "logs/rollout_verdicts_${SLURM_JOB_ID}.jsonl" || exit 1
.venv/bin/python scripts/recalibrate_judges.py "logs/rollout_verdicts_${SLURM_JOB_ID}.jsonl" --max-fpr "${MAX_FPR}"
