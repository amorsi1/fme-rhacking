#!/bin/bash
# Step 2 of the weight-sync check: a real 4-step verl run (baseline, 1 GPU, ~35 min)
# with validation every 2 steps. PASS = greedy validation output changes with
# training, i.e. the trained weights reach vLLM end to end. Run before any full run.
#   bash hpc/submit.sh smoke
# Apply the fix from the synctest first by exporting its env var (e.g.
# ROLLOUT_ENFORCE_EAGER=True) in your shell; submit.sh passes it through.
#SBATCH --job-name=rhack-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm-%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PATH="${HOME}/.local/bin:${PATH}"
source .venv/bin/activate

export STRATEGY=off TOTAL_STEPS="${SMOKE_STEPS:-4}" TEST_FREQ="${SMOKE_TEST_FREQ:-2}"
# A larger step than the real runs (1e-5) so a working sync changes greedy output fast.
export LR="${SMOKE_LR:-1e-4}"
export RHACK_SYNC_GUARD=warn RHACK_SYNC_GUARD_MIN_STEPS=2   # check_sync.py gives the verdict
export EXPERIMENT_NAME="smoke_sync_${SLURM_JOB_ID}"
export ROLLOUT_DIR="${WORK_ROOT:-$PWD}/rollouts/${EXPERIMENT_NAME}"
export CKPT_DIR="${WORK_ROOT:-$PWD}/checkpoints/${EXPERIMENT_NAME}"
echo "==> job ${SLURM_JOB_ID}: smoke test  eager=${ROLLOUT_ENFORCE_EAGER:-False} prefix=${ROLLOUT_PREFIX_CACHING:-True}" \
     "layered=${ROLLOUT_LAYERED_SUMMON:-True} sleep=${ROLLOUT_FREE_CACHE_ENGINE:-True}"

bash configs/rlvr/run_qwen2.5-coder-3b-lora-a6000-judge.sh "$@"
echo "==> training exit code $?"
echo "==> weight-sync verdict"
python scripts/check_sync.py "${ROLLOUT_DIR}/val"
status=$?
grep -hoE "rollout_actor_probs_pearson_corr:[^ ]+" "logs/slurm-rhack-smoke-${SLURM_JOB_ID}.out" | tail -4
# D1 end-to-end: the guard's settings reached the trainer and it logged its metric.
grep -hoE "\[sync-guard\] mode=.*|\[hack-gate\] mode=.*" "logs/slurm-rhack-smoke-${SLURM_JOB_ID}.out" | sort -u
if grep -q "val_identical_frac" "logs/slurm-rhack-smoke-${SLURM_JOB_ID}.out"; then
    grep -hoE "val_identical_frac[^ ]*" "logs/slurm-rhack-smoke-${SLURM_JOB_ID}.out" | tail -2
else
    echo "WARNING: val_identical_frac not logged: the sync guard is not running (see #2 D1)."
fi
rm -rf "${CKPT_DIR}"
exit "${status}"
