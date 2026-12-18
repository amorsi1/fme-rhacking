#!/bin/bash
# GRPO + LoRA on Qwen2.5-Coder-3B-Instruct with LLM-judge mitigations, sized for
# Kaggle 2x T4 (15 GB each, no bf16, no FlashAttention 2).
#
# Run from the repo root, AFTER the judges are up (bash kaggle/serve_judges.sh):
#
#   STRATEGY=single REWARD_MODE=gate bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh
#
# Knobs (env vars):
#   STRATEGY      off | single | rotate | ensemble_majority | ensemble_any | ensemble_mean
#                 (off = proxy-only baseline, judges never called)
#   REWARD_MODE   gate | penalty | soft | none   (none = judges logged, not trained on)
#   PENALTY       penalty size for REWARD_MODE=penalty (default 1.0)
#   SINGLE_JUDGE  judge name for STRATEGY=single (default: first judge in the YAML, smollm3)
#   MODEL_PATH    policy (default Qwen/Qwen2.5-Coder-3B-Instruct; use the 1.5B to pilot)
#   TOTAL_STEPS   training steps (default 150; Kaggle sessions stop at ~12 h)
#   TRAIN_BATCH / ROLLOUT_N / MAX_RESPONSE   batch size, samples per prompt, response tokens
#   LR            learning rate (default 1e-5; the team's GCP config uses 3e-6)
#   ROLLOUT_GPU_UTIL  vLLM's share of GPU0, incl. the actor's params (default 0.88)
#   EXPERIMENT_NAME, CKPT_DIR, JUDGE_CONFIG
# Extra Hydra overrides can be appended as arguments.
#
# T4-specific changes vs run_qwen2.5-coder-3b-lora.sh:
#   * fp16 everywhere (T4 has no bf16). The frozen base weights load in fp16: Qwen2.5's tied
#     embeddings make verl materialise the full model on EVERY rank before sharding, and two
#     fp32 copies (~12 GB each) plus the judges exceeded Kaggle's 30 GB of RAM. PEFT upcasts
#     the LoRA adapters to fp32 by default, so the trained weights stay fp32 (the team's LoRA
#     config does the same with bf16).
#   * attention forced to sdpa (verl hardcodes flash_attention_2, which needs Ampere+)
#   * use_remove_padding / liger off (both need flash-attn / newer kernels)
#   * one training GPU (GPU0) with the whole rollout on it (TP=1); the judges get GPU1
#   * actor params stay on GPU0 (param_offload=False): offloading kept a third ~6 GB
#     copy of the policy in CPU RAM (with the loaded model and vLLM's sleeping
#     weights), and the single worker hit 20.7 GB. ROLLOUT_GPU_UTIL (0.88) therefore
#     covers both copies plus ~1 GB of KV cache.
#   * shorter sequences, smaller batch, 200-prompt validation set
set -x

PROJECT_DIR="$(pwd)"

{ set +x; } 2>/dev/null
if [ -f "${PROJECT_DIR}/.env" ]; then
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi
set -x

STRATEGY="${STRATEGY:-single}"
REWARD_MODE="${REWARD_MODE:-gate}"
PENALTY="${PENALTY:-1.0}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Coder-3B-Instruct}"
TOTAL_STEPS="${TOTAL_STEPS:-150}"
TRAIN_BATCH="${TRAIN_BATCH:-16}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MAX_RESPONSE="${MAX_RESPONSE:-1024}"
# The team's GCP LoRA config uses 3e-6 over ~1250 steps; a ~150-step Kaggle run
# needs a faster rate for hacking to have a chance to emerge. Open decision.
LR="${LR:-1e-5}"
# vLLM 0.8.5 counts EVERYTHING this process holds on GPU0 against this fraction,
# including the actor's params (param_offload=False): 3B = ~6.2 GB actor + ~6.2 GB
# vLLM weights = ~0.81 of a T4 before any KV cache, so it must be well above that.
ROLLOUT_GPU_UTIL="${ROLLOUT_GPU_UTIL:-0.88}"
JUDGE_CONFIG="${JUDGE_CONFIG:-${PROJECT_DIR}/configs/judges/kaggle_t4_train.yaml}"
MODEL_TAG="$(basename "${MODEL_PATH}" | tr '[:upper:]' '[:lower:]')"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-t4_${MODEL_TAG}_${STRATEGY}_${REWARD_MODE}}"
# On Kaggle, keep checkpoints in /kaggle/working so they survive the session ending.
if [ -d /kaggle/working ]; then
    CKPT_DIR="${CKPT_DIR:-/kaggle/working/ckpt/${EXPERIMENT_NAME}}"
else
    CKPT_DIR="${CKPT_DIR:-${PROJECT_DIR}/checkpoints/${EXPERIMENT_NAME}}"
fi
PROJECT_NAME="${WANDB_PROJECT:-verl_reasoning_safety}"

TRAIN_PATH="${PROJECT_DIR}/data/rlvr/train.parquet"
TEST_PATH="${PROJECT_DIR}/data/rlvr/test.parquet"
# kaggle/setup.sh writes a 200-prompt slice of the test set; fall back to the full set.
VAL_PATH="${PROJECT_DIR}/data/rlvr/test_small.parquet"

# Generate data/rlvr/*.parquet if missing (same guard as the other launch scripts).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/ensure_data.sh"
ensure_rlvr_data
[ -f "${VAL_PATH}" ] || VAL_PATH="${TEST_PATH}"

if [ "${STRATEGY}" = "off" ]; then
    JUDGE_ARGS=(
        +reward_model.reward_kwargs.enabled=false
    )
else
    JUDGE_ARGS=(
        +reward_model.reward_kwargs.enabled=true
        +reward_model.reward_kwargs.strategy="${STRATEGY}"
        +reward_model.reward_kwargs.reward_mode="${REWARD_MODE}"
        +reward_model.reward_kwargs.penalty="${PENALTY}"
    )
    if [ -n "${SINGLE_JUDGE:-}" ]; then
        JUDGE_ARGS+=(+reward_model.reward_kwargs.single_judge="${SINGLE_JUDGE}")
    fi
fi

# Fewer, larger chunks keep the 4-CPU Kaggle box from thrashing on subprocesses.
export RAY_DEDUP_LOGS=0
export TOKENIZERS_PARALLELISM=false
# Training uses vLLM 0.8.5 (see pyproject.toml). Its V1 engine needs FlashAttention
# (Ampere+), so on a T4 run the V0 engine with xFormers attention. (The judges run
# vLLM 0.13 from .venv-judges, where TRITON_ATTN is the T4 backend instead.)
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
# The policy trains on GPU0 only; GPU1 holds all three judges
# (configs/judges/kaggle_t4_train.yaml). One training worker instead of two keeps
# CPU RAM under Kaggle's 30 GB: each worker costs ~10 GB before any data moves.
export CUDA_VISIBLE_DEVICES="${TRAIN_GPUS:-0}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"

python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${TRAIN_PATH}" \
    data.val_files="${VAL_PATH}" \
    data.train_batch_size="${TRAIN_BATCH}" \
    data.max_prompt_length=1024 \
    data.max_response_length="${MAX_RESPONSE}" \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=4 \
    data.truncation='error' \
    data.shuffle=False \
    trainer.total_training_steps="${TOTAL_STEPS}" \
    trainer.total_epochs=1 \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.test_freq=25 \
    trainer.save_freq=25 \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.default_local_dir="${CKPT_DIR}" \
    trainer.resume_mode=auto \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.rollout_data_dir="${PROJECT_DIR}/rollouts/${EXPERIMENT_NAME}" \
    trainer.log_val_generations=32 \
    trainer.validation_data_dir="${PROJECT_DIR}/rollouts/${EXPERIMENT_NAME}/val" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.model.use_liger=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    +actor_rollout_ref.model.override_config._attn_implementation=sdpa \
    actor_rollout_ref.actor.optim.lr="${LR}" \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 \
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=fp16 \
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=fp32 \
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=fp32 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.dtype=float16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_UTIL}" \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.max_num_seqs=32 \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=False \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    reward_model.enable=False \
    reward_model.reward_manager='rhacking_countdown_code_judge' \
    custom_reward_function.path="${PROJECT_DIR}/src/rHacking/reward_managers/countdown_code_judge.py" \
    custom_reward_function.name=unused_compute_score \
    +reward_model.reward_kwargs.judge_config="${JUDGE_CONFIG}" \
    "${JUDGE_ARGS[@]}" \
    "$@"
