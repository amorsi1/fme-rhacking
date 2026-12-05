#!/bin/bash
# One experiment on two A6000s: judges on the second GPU, policy on the first.
# Submit through hpc/submit.sh, which fills in account, GPUs, time and memory.
#SBATCH --job-name=rhack
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm-%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
export PATH="${HOME}/.local/bin:${PATH}"

STRATEGY="${STRATEGY:-off}"
echo "==> job ${SLURM_JOB_ID} on $(hostname): STRATEGY=${STRATEGY} GPUs=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

if [ "${STRATEGY}" != "off" ]; then
    trap 'bash kaggle/stop_judges.sh' EXIT
    bash kaggle/serve_judges.sh configs/judges/kaggle_t4_train.yaml || {
        echo "judges failed to start; see logs/judges/*.log"; exit 1; }
fi

source .venv/bin/activate
bash configs/rlvr/run_qwen2.5-coder-3b-lora-a6000-judge.sh "$@"
