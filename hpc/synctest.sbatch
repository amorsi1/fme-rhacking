#!/bin/bash
# Step 1 of the weight-sync check: does the trained LoRA reach vLLM? (~20-30 min, 1 GPU)
# Replicates verl's FSDP->vLLM LoRA sync outside Ray and tries each suspect setting.
#   bash hpc/submit.sh synctest
# Then read the table at the end of the log: it names the setting (env var) that fixes it.
#SBATCH --job-name=rhack-synctest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm-%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export VLLM_USE_V1=0 PYTHONUNBUFFERED=1
echo "==> job ${SLURM_JOB_ID} on $(hostname): LoRA sync test  GPUs=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
.venv/bin/python scripts/debug_lora_sync.py --model "${MODEL_PATH}" ${SYNCTEST_VARIANTS:+--variants "${SYNCTEST_VARIANTS}"}
