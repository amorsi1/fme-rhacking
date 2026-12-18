#!/bin/bash
# One experiment on two A6000s: judges on the second GPU, policy on the first.
# Submit through hpc/submit.sh, which fills in account, GPUs, time and memory.
# The log is appended to (not overwritten) if the job is preempted and requeued.
#SBATCH --job-name=rhack
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --open-mode=append
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
# Slurm on Insomnia also sets the AMD equivalents of CUDA_VISIBLE_DEVICES; verl
# refuses to start when both are set ("Please don't set ROCR_VISIBLE_DEVICES ...").
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PATH="${HOME}/.local/bin:${PATH}"

STRATEGY="${STRATEGY:-off}"
echo "==> job ${SLURM_JOB_ID} on $(hostname): STRATEGY=${STRATEGY} GPUs=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

if [ "${STRATEGY}" != "off" ]; then
    source hpc/judges_local.sh          # judges' env + weights on node-local disk
    if declare -F judges_local_cleanup >/dev/null; then
        trap judges_local_cleanup EXIT
    else
        trap 'bash kaggle/stop_judges.sh' EXIT
    fi
    bash kaggle/serve_judges.sh configs/judges/kaggle_t4_train.yaml || {
        echo "judges failed to start; see logs/judges/*.log"; exit 1; }
fi

source .venv/bin/activate
bash configs/rlvr/run_qwen2.5-coder-3b-lora-a6000-judge.sh "$@"
status=$?

# Metrics are logged to W&B during training; also upload the full rollouts
# (every prompt, response and reward per step) as a W&B artifact.
MODEL_TAG="$(basename "${MODEL_PATH:-Qwen/Qwen2.5-Coder-3B-Instruct}" | tr '[:upper:]' '[:lower:]')"
EXP="${EXPERIMENT_NAME:-a6000_${MODEL_TAG}_${STRATEGY}_${REWARD_MODE:-gate}}"
python scripts/upload_rollouts_wandb.py "${WORK_ROOT}/rollouts/${EXP}" "${EXP}" || echo "rollout upload failed (training result unaffected)"
exit "${status}"
