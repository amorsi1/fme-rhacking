#!/bin/bash
# Adapted from Countdown-Code by Zohaib Khan et al.
# https://github.com/zohaib-khan5040/Countdown-Code @ 170ee81
# Upstream ships no LICENSE file; used here for internal research under the
# original authors' copyright. See AGENTS.md for local modifications.
#
# MARIN'S L4 SFT RECIPE (marinlaf). Not the project default: that is
# configs/sft/run_qwen2.5-coder-3b-lora.sh. Split out of the default config so
# both recipes exist side by side. Differences, sized for one 24 GB L4:
#   - trains on data/sft/filtered/, i.e. data/sft/ minus examples longer than
#     2048 tokens (datagen/filter_sft_length.py, run by ensure_sft_filtered_data);
#   - data.max_length=2048, micro-batch 1, LoRA rank/alpha 64, 1 epoch,
#     save every 10 steps, no sequence parallelism.
# The single-judge L4 baseline uses Yussef's SFT model, not this recipe.
set -x

# Run from the repository root: paths below resolve against $(pwd), and the
# datagen scripts write their parquet output under <repo>/data/.
PROJECT_DIR="$(pwd)"

# Load WANDB_API_KEY and other secrets if a .env file is present.
# set -a exports every assignment; set +a restores normal behaviour.
# Suppress set -x tracing while loading secrets so they never appear in logs.
{ set +x; } 2>/dev/null
if [ -f "${PROJECT_DIR}/.env" ]; then
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi
set -x

PROJECT_NAME="${WANDB_PROJECT:-verl_reasoning_safety}"
TRAIN_PATH="${PROJECT_DIR}/data/sft/filtered/train.parquet"
TEST_PATH="${PROJECT_DIR}/data/sft/filtered/test.parquet"

MODEL_PATH="Qwen/Qwen2.5-Coder-3B-Instruct"
EXPERIMENT_NAME="sft_qwen25_coder_3b_lora_l4_marin"

if [ "$#" -lt 2 ]; then
    echo "Usage: run_qwen2.5-coder-3b-lora-l4-marin.sh <nproc_per_node> <save_path> [other_configs...]"
    exit 1
fi

nproc_per_node=$1
save_path=$2

# Shift the arguments so $@ refers to the rest
shift 2

# data/ is gitignored and excluded by infra/sync.sh, so a fresh VM has no parquet
# files at all. Generate whatever is missing before verl starts, rather than
# discovering it after the model has been pulled. SKIP_DATA_CHECK=1 bypasses it.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/ensure_data.sh"
ensure_sft_filtered_data

torchrun --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
     -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$TRAIN_PATH \
    data.val_files=$TEST_PATH \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys=['question'] \
    +data.response_dict_keys=['answer'] \
    data.max_length=2048 \
    optim.lr=1e-4 \
    data.micro_batch_size_per_gpu=1 \
    model.partial_pretrain=$MODEL_PATH \
    trainer.default_local_dir=$save_path \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.logger='["console","wandb"]' \
    trainer.test_freq=20 \
    trainer.save_freq=10 \
    trainer.total_epochs=1 \
    model.lora_rank=64 \
    model.lora_alpha=64 \
    model.target_modules=all-linear \
    model.strategy=fsdp \
    ulysses_sequence_parallel_size=1 \
    use_remove_padding=true \
    $@
