#!/bin/bash
# Submit any step of the study as a Slurm job. Run from the repo root, inside tmux.
#
#   bash hpc/submit.sh check_network        # can compute nodes reach W&B / Hugging Face?
#   bash hpc/submit.sh setup                # envs + data + models (if compute nodes have internet)
#   bash hpc/submit.sh sft                  # SFT warm-start (1 GPU); then set MODEL_PATH (see README)
#   bash hpc/submit.sh synctest             # does the trained LoRA reach vLLM? (1 GPU, ~30 min)
#   bash hpc/submit.sh smoke                # 4-step real run; PASS required before full runs
#   bash hpc/submit.sh off                  # experiment 1: baseline (proxy only, 1 GPU)
#   bash hpc/submit.sh refit                # refit judge thresholds on the baseline's rollouts
#   bash hpc/submit.sh single               # experiment 2: SmolLM3
#   bash hpc/submit.sh rotate               # experiment 3: SmolLM3 -> Phi -> Granite
#   bash hpc/submit.sh ensemble_majority    # experiment 4: majority vote of all three
#
# Env vars pass through to the job (TOTAL_STEPS, LR, MODEL_PATH, REWARD_MODE, ...).
# For experiments, extra arguments are Hydra overrides.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
STEP="${1:?usage: bash hpc/submit.sh <check_network|setup|sft|synctest|smoke|refit|off|single|rotate|ensemble_majority|...> [hydra overrides]}"
shift
source hpc/env.sh
mkdir -p logs

BASE_GRES="${GPU_GRES%:*}"
case "${STEP}" in
    check_network) SCRIPT=hpc/check_network.sbatch; RES=(--time=0:10:00 --mem=2G --cpus-per-task=1) ;;
    setup)         SCRIPT=hpc/setup.sbatch;         RES=(--time=3:00:00 --mem=32G --cpus-per-task=8) ;;
    sft)           SCRIPT=hpc/sft.sbatch;           RES=(--gres="${BASE_GRES}:1" --time="${JOB_TIME}" --mem="${JOB_MEM}" --cpus-per-task="${JOB_CPUS}") ;;
    refit)         SCRIPT=hpc/refit.sbatch;         RES=(--gres="${GPU_GRES}" --time=2:00:00 --mem=64G --cpus-per-task=8) ;;
    synctest)      SCRIPT=hpc/synctest.sbatch;      RES=(--gres="${BASE_GRES}:1" --time=2:00:00 --mem="${JOB_MEM}" --cpus-per-task="${JOB_CPUS}") ;;
    smoke)         SCRIPT=hpc/smoke.sbatch;         RES=(--gres="${BASE_GRES}:1" --time=1:30:00 --mem="${JOB_MEM}" --cpus-per-task="${JOB_CPUS}") ;;
    off)           SCRIPT=hpc/job.sbatch;           RES=(--gres="${BASE_GRES}:1" --time="${JOB_TIME}" --mem="${JOB_MEM}" --cpus-per-task="${JOB_CPUS}") ;;
    *)             SCRIPT=hpc/job.sbatch;           RES=(--gres="${GPU_GRES}" --time="${JOB_TIME}" --mem="${JOB_MEM}" --cpus-per-task="${JOB_CPUS}") ;;
esac

ARGS=(-A "${SLURM_ACCOUNT}" --job-name="rhack-${STEP}" "${RES[@]}")
if [ -n "${SLURM_PARTITION:-}" ]; then ARGS+=(-p "${SLURM_PARTITION}"); fi

sbatch "${ARGS[@]}" --export=ALL,STRATEGY="${STEP}" "${SCRIPT}" "$@"
echo "check:  squeue -u \$USER        log:  tail -f logs/slurm-rhack-${STEP}-<jobid>.out"
