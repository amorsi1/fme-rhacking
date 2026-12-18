#!/bin/bash
# SFT warm-start for the RL experiments, on ONE A6000 (Insomnia). Run from the repo
# root, normally via `bash hpc/submit.sh sft` (hpc/sft.sbatch).
#
# Why: from the base Qwen2.5-Coder-3B-Instruct, GRPO got almost no signal on the A6000
# baseline (66 steps: exec_pass 1-3%, ~88% of prompt groups all-fail, reward flat while
# KL kept rising). The Countdown-Code recipe is SFT on distillation traces first, then
# RL. datagen/filtering_proxy.py keeps every trace whose proxy reward fired, including
# the ~2.6% that hack the test (the contamination that seeds hacking in the paper).
#
# Same recipe as the team's configs/sft/run_qwen2.5-coder-3b-lora.sh (LoRA r=a=256,
# lr 1e-4, extra_info prompt/answer), adapted to 1 GPU: no sequence parallelism,
# micro-batch 8, bf16 base weights, checkpoints for resuming across 4-hour jobs.
# When training finishes the LoRA is merged into a full model at $SFT_MERGED, which
# the RL runs use as MODEL_PATH.
#
# Knobs: SFT_EPOCHS (default 2), SFT_MAX_LENGTH (default 2560), SFT_MICRO_BATCH
# (default 4), SFT_NAME, SFT_DIR, SFT_MERGED.
#
# max_length covers prompt + answer. The prompts alone are ~495 Qwen tokens and the
# traces' totals run p50 1182 / p99 1678 / max 2488, so the old 1024 truncated 81% of
# examples on the right: the model never saw the end of its files or the EOS token,
# and in RL ~40% of its answers ran into the response limit. 2560 truncates none.
# Micro-batch 4 keeps the fp32 logits (tokens x 151k vocab) within one 48 GB GPU;
# train_batch_size (256) is unchanged, so the optimisation is the same.
set -x
PROJECT_DIR="$(pwd)"
PROJECT_NAME="${WANDB_PROJECT:-verl_reasoning_safety}"
TRAIN_PATH="${PROJECT_DIR}/data/sft/train.parquet"
TEST_PATH="${PROJECT_DIR}/data/sft/test.parquet"
BASE_MODEL="${SFT_BASE_MODEL:-Qwen/Qwen2.5-Coder-3B-Instruct}"
# New name: the max_length-1024 run lives under a6000_sft_qwen2.5-coder-3b, and
# resume_mode=auto would otherwise continue that checkpoint.
SFT_NAME="${SFT_NAME:-a6000_sft_qwen2.5-coder-3b-len${SFT_MAX_LENGTH:-2560}}"
SFT_DIR="${SFT_DIR:-${WORK_ROOT:-${PROJECT_DIR}}/sft/${SFT_NAME}}"
# Named after the model so RL run names read a6000_qwen2.5-coder-3b-instruct-sft_<strategy>_gate.
SFT_MERGED="${SFT_MERGED:-${WORK_ROOT:-${PROJECT_DIR}}/models/qwen2.5-coder-3b-instruct-sft}"
SFT_EPOCHS="${SFT_EPOCHS:-2}"
SFT_MAX_LENGTH="${SFT_MAX_LENGTH:-2560}"
SFT_MICRO_BATCH="${SFT_MICRO_BATCH:-4}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/ensure_data.sh"
ensure_sft_data

# Slurm on Insomnia also sets the AMD device variable; torch/verl reject the pair.
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES

torchrun --standalone --nnodes=1 --nproc_per_node=1 \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$TRAIN_PATH \
    data.val_files=$TEST_PATH \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys=['question'] \
    +data.response_dict_keys=['answer'] \
    data.micro_batch_size_per_gpu="${SFT_MICRO_BATCH}" \
    data.max_length="${SFT_MAX_LENGTH}" \
    data.truncation=right \
    optim.lr=1e-4 \
    model.partial_pretrain="${BASE_MODEL}" \
    model.fsdp_config.model_dtype=bf16 \
    model.lora_rank=256 \
    model.lora_alpha=256 \
    model.target_modules=all-linear \
    model.strategy=fsdp \
    ulysses_sequence_parallel_size=1 \
    use_remove_padding=true \
    trainer.default_local_dir="${SFT_DIR}" \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${SFT_NAME}" \
    trainer.logger='["console","wandb"]' \
    trainer.total_epochs="${SFT_EPOCHS}" \
    trainer.test_freq=20 \
    trainer.save_freq=20 \
    trainer.max_ckpt_to_keep=1 \
    trainer.resume_mode=auto \
    trainer.n_gpus_per_node=1 \
    "$@"
status=$?
if [ "${status}" -ne 0 ]; then
    echo "SFT stopped (exit ${status}); resubmit to resume from the last checkpoint."
    exit "${status}"
fi

LATEST="$(ls -d "${SFT_DIR}"/global_step_* 2>/dev/null | sort -t_ -k3 -n | tail -1)"
if [ -z "${LATEST}" ]; then
    echo "ERROR: no checkpoint found under ${SFT_DIR}"; exit 1
fi
echo "==> merging LoRA from ${LATEST} into ${SFT_MERGED}"
# The merge runs on CPU; without these it used one core and took ~40 min.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
python -m verl.model_merger merge --backend fsdp --local_dir "${LATEST}" \
    --target_dir "${SFT_MERGED}" --merge-lora --lora-alpha 256 || exit 1
echo "==> SFT model ready: ${SFT_MERGED}"
echo "    use it for every RL run: add   export MODEL_PATH=${SFT_MERGED}   to hpc/env.sh"
