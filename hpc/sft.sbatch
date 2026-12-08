#!/bin/bash
# SFT warm-start on one A6000 (configs/sft/run_qwen2.5-coder-3b-lora-a6000.sh).
#   bash hpc/submit.sh sft      (resubmit the same command to resume after a time limit)
#SBATCH --job-name=rhack-sft
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --open-mode=append
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PATH="${HOME}/.local/bin:${PATH}"
echo "==> job ${SLURM_JOB_ID} on $(hostname): SFT  GPUs=${CUDA_VISIBLE_DEVICES:-?}"
source .venv/bin/activate
bash configs/sft/run_qwen2.5-coder-3b-lora-a6000.sh "$@"
