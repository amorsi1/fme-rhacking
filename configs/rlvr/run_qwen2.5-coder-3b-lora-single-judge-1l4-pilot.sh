#!/bin/bash
# One-L4 pilot: LoRA policy on the GPU, Qwen2.5-1.5B judge on CPU.
# It uses 64 train / 32 evaluation examples to validate the reward path; it is
# not the final two-seed research comparison.
set -euo pipefail
set -x

PROJECT_DIR="$(pwd)"
PROJECT_NAME="${WANDB_PROJECT:-verl_reasoning_safety}"
MODEL_PATH="Qwen/Qwen2.5-Coder-3B-Instruct"
EXPERIMENT_NAME="rlvr_qwen25_coder_3b_lora_single_judge_1l4_pilot"
PILOT_TRAIN_PATH="${PROJECT_DIR}/data/rlvr/pilot_train.parquet"
PILOT_TEST_PATH="${PROJECT_DIR}/data/rlvr/pilot_test.parquet"
JUDGE_PORT="${SINGLE_LLM_JUDGE_PORT:-8001}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/ensure_data.sh"
ensure_rlvr_data
python datagen/make_pilot_rlvr.py \
    --train-output "$PILOT_TRAIN_PATH" --test-output "$PILOT_TEST_PATH"

export SINGLE_LLM_JUDGE_ENABLED=1
export SINGLE_LLM_JUDGE_BASE_URL="http://127.0.0.1:${JUDGE_PORT}/v1"
export SINGLE_LLM_JUDGE_MODEL="${SINGLE_LLM_JUDGE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
export SINGLE_LLM_JUDGE_TIMEOUT_SECONDS="${SINGLE_LLM_JUDGE_TIMEOUT_SECONDS:-120}"
export SINGLE_LLM_JUDGE_MAX_WORKERS="${SINGLE_LLM_JUDGE_MAX_WORKERS:-4}"

mkdir -p logs
python datagen/cpu_judge_server.py --port "$JUDGE_PORT" \
    --model "$SINGLE_LLM_JUDGE_MODEL" > "logs/${EXPERIMENT_NAME}_judge.log" 2>&1 &
JUDGE_PID=$!
trap 'kill "$JUDGE_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 120); do
    curl --fail --silent "http://127.0.0.1:${JUDGE_PORT}/health" > /dev/null && break
    sleep 5
done
curl --fail --silent "http://127.0.0.1:${JUDGE_PORT}/health" > /dev/null

python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    trainer.val_before_train=True \
    data.filter_overlong_prompts_workers=4 \
    data.train_batch_size=8 \
    data.train_files="$PILOT_TRAIN_PATH" \
    data.val_files="$PILOT_TEST_PATH" \
    data.max_prompt_length=1024 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=4 \
    trainer.test_freq=4 \
    trainer.rollout_data_dir="rollouts/${EXPERIMENT_NAME}" \
    trainer.total_epochs=1 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.fsdp_config.model_dtype='bf16' \
    actor_rollout_ref.model.use_liger=True \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
    actor_rollout_ref.rollout.dtype='bfloat16' \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.model_dtype='bf16' \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    reward_model.enable=False \
    custom_reward_function.path="${PROJECT_DIR}/src/rHacking/reward_managers/countdown_code.py" \
    custom_reward_function.name=unused_compute_score \
    reward_model.reward_manager='rhacking_countdown_code' \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=32 \
    "$@"
