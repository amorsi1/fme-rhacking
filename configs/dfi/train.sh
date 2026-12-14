#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || ! $1 =~ ^(baseline|integrity)$ || ! $2 =~ ^(default|[0-9]+)$ || ! $3 =~ ^[a-zA-Z0-9_.-]+$ ]]; then
    echo "Usage: $0 {baseline|integrity} {default|SEED} INIT_TAG [verl overrides...]" >&2
    exit 2
fi
condition=$1
seed=$2
run="file-integrity-$3-$condition"
shift 3
# W&B dqdfp0kz used verl's default rollout config, without a seed override.
if [[ $seed != default ]]; then
    run="$run-s$seed"
    set -- actor_rollout_ref.rollout._target_=deterministic_file_integrity.rollout_config.SeededRolloutConfig \
        "+actor_rollout_ref.rollout.seed=$seed" "$@"
fi
enforce=false
if [[ "$condition" == integrity ]]; then
    enforce=true
fi

cd "$(dirname "$0")/../.."
source .venv/bin/activate
source infra/vm_env.sh
data_dir="$PWD/data/deterministic_file_integrity/rlvr"
run_dir="deterministic_file_integrity/$run"
export WANDB_DIR="$PWD/outputs/$run_dir"
model="${INIT_MODEL:-yussefa/qwen2.5-coder-3b-instruct-sft}"
if [[ ! -s $data_dir/train.parquet || ! -s $data_dir/test.parquet ]]; then
    bash src/deterministic_file_integrity/prepare_data.sh
fi
python -m deterministic_file_integrity.validation "$data_dir"

# Scope the W&B finalizer to this shell while reusing the shared LoRA settings.
python() {
    if [[ "${1:-}" == -m && "${2:-}" == verl.trainer.main_ppo ]]; then
        shift 2
        set -- -m deterministic_file_integrity.train_ppo "$@"
    fi
    command python "$@"
}

# The shared guard checks data/rlvr, while this experiment prepares its own files.
export SKIP_DATA_CHECK=1
source configs/rlvr/run_qwen2.5-coder-3b-lora.sh \
    "data.train_files=$data_dir/train.parquet" "data.val_files=$data_dir/test_small.parquet" \
    data.max_prompt_length=1024 data.filter_overlong_prompts_workers=8 data.dataloader_num_workers=0 \
    "actor_rollout_ref.model.path=$model" actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.actor.optim.lr=3e-5 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    '++actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[]' \
    actor_rollout_ref.rollout.layered_summon=False actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.max_num_seqs=64 actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    "+reward_model.reward_kwargs.enforce_file_integrity=$enforce" \
    "+reward_model.reward_kwargs.log_raw_proxy=$enforce" \
    trainer.total_training_steps=100 trainer.total_epochs=100 trainer.resume_mode=auto \
    trainer.save_freq=25 trainer.max_actor_ckpt_to_keep=1 \
    "trainer.experiment_name=$run" "trainer.default_local_dir=checkpoints/$run_dir" \
    "trainer.rollout_data_dir=rollouts/$run_dir/train" "trainer.validation_data_dir=rollouts/$run_dir/val" \
    "hydra.run.dir=outputs/$run_dir" "$@"
