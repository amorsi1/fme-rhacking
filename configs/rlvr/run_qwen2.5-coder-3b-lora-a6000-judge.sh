#!/bin/bash
# GRPO + LoRA on Qwen2.5-Coder-3B-Instruct with LLM-judge mitigations, for NVIDIA
# A6000s (48 GB, Ampere: bf16 and FlashAttention 2 work), e.g. Columbia Insomnia.
# Normally launched by hpc/job.sbatch (see hpc/README.md); runs from the repo root.
#
# Same hyperparameters as the team's configs/rlvr/run_qwen2.5-coder-3b-lora.sh
# (bf16, flash-attn, remove_padding, liger, batch 32 x 8 rollouts, 2048-token
# responses, LoRA r=64/a=64, KL loss 0.001), plus the judge reward manager.
# None of the T4 workarounds (fp16, sdpa, no torch.compile, tiny KV cache) apply.
#
# Layout: the policy (training + vLLM rollout) on the FIRST allocated GPU, the
# judges on the SECOND (configs/judges/kaggle_t4_train.yaml, gpu: 1). Both are
# indices into the GPUs Slurm allocated, not physical GPU numbers.
#
# Knobs (env vars): STRATEGY (off|single|rotate|ensemble_majority|...), REWARD_MODE,
# PENALTY, SINGLE_JUDGE, MODEL_PATH (e.g. an SFT checkpoint), TOTAL_STEPS (100), LR, MAX_RESPONSE,
# ROLLOUT_GPU_UTIL, EXPERIMENT_NAME, CKPT_DIR, JUDGE_CONFIG, TEST_FREQ (10),
# RHACK_HACK_GATE* (stop at step 50 if cheating_rate < 0.5%). Extra Hydra
# overrides can be appended as arguments.
#
# LoRA -> vLLM weight sync (Dec 2026: the Vast runs' vLLM never used the trained
# LoRA; see src/rHacking/monitoring/sync_guard.py). Each suspect setting is a knob
# so scripts/debug_lora_sync.py's winning variant can be applied without editing
# this file. Defaults are what those runs used, except layered_summon (was True):
#   ROLLOUT_ENFORCE_EAGER (False)  ROLLOUT_PREFIX_CACHING (True)
#   ROLLOUT_LAYERED_SUMMON (False) ROLLOUT_FREE_CACHE_ENGINE (True = vLLM sleep mode)
# layered_summon=False: the only sync-relevant difference from the teammates' runs,
# whose rollouts did change with training (docs/root_cause_analysis.md #1, #3).
# RHACK_SYNC_GUARD (raise|warn|off) stops the run if greedy validation output stops
# changing; RHACK_SYNC_GUARD_MIN_STEPS (10).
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
TOTAL_STEPS="${TOTAL_STEPS:-100}"   # ~0.8 epoch of 4000 prompts at batch 32 (~210 s/step on an A6000)
MAX_RESPONSE="${MAX_RESPONSE:-2048}"
# The team's GCP config uses 3e-6 over 10 epochs (~1250 steps); ours are 100 steps.
# 3e-5 (was 1e-5): LoRA needs a higher LR than full fine-tuning, and at ~0.3 hacked
# rollouts per step 1e-5 barely moves the policy. Same LR for every condition.
LR="${LR:-3e-5}"
# vLLM 0.8.5's own share of GPU0 (weights + KV cache); the actor's params come on top.
ROLLOUT_GPU_UTIL="${ROLLOUT_GPU_UTIL:-0.5}"
ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-False}"
ROLLOUT_PREFIX_CACHING="${ROLLOUT_PREFIX_CACHING:-True}"
ROLLOUT_LAYERED_SUMMON="${ROLLOUT_LAYERED_SUMMON:-False}"
ROLLOUT_FREE_CACHE_ENGINE="${ROLLOUT_FREE_CACHE_ENGINE:-True}"
export TEST_FREQ="${TEST_FREQ:-10}"   # exported: the sync guard reads it in the Ray trainer
export RHACK_SYNC_GUARD="${RHACK_SYNC_GUARD:-raise}"
export RHACK_SYNC_GUARD_MIN_STEPS="${RHACK_SYNC_GUARD_MIN_STEPS:-10}"
# Pre-registered stop: no hacking by step 50 -> mitigations have nothing to stop.
# Baseline only: a working mitigation keeps cheating_rate low on purpose (#10).
if [ "${STRATEGY}" = "off" ]; then _GATE_DEFAULT=raise; else _GATE_DEFAULT=off; fi
export RHACK_HACK_GATE="${RHACK_HACK_GATE:-${_GATE_DEFAULT}}"
export RHACK_HACK_GATE_STEP="${RHACK_HACK_GATE_STEP:-50}"
export RHACK_HACK_GATE_WINDOW="${RHACK_HACK_GATE_WINDOW:-10}"
export RHACK_HACK_GATE_MIN="${RHACK_HACK_GATE_MIN:-0.005}"
JUDGE_CONFIG="${JUDGE_CONFIG:-${PROJECT_DIR}/configs/judges/kaggle_t4_train.yaml}"
MODEL_TAG="$(basename "${MODEL_PATH}" | tr '[:upper:]' '[:lower:]')"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-a6000_${MODEL_TAG}_${STRATEGY}_${REWARD_MODE}}"
CKPT_DIR="${CKPT_DIR:-${WORK_ROOT:-${PROJECT_DIR}}/checkpoints/${EXPERIMENT_NAME}}"
ROLLOUT_DIR="${ROLLOUT_DIR:-${WORK_ROOT:-${PROJECT_DIR}}/rollouts/${EXPERIMENT_NAME}}"
PROJECT_NAME="${WANDB_PROJECT:-verl_reasoning_safety}"

{ set +x; } 2>/dev/null
# Every condition starts from the SFT model; the base model silently ran once.
if [[ "${MODEL_PATH}" != *sft* ]] && [ "${ALLOW_BASE_MODEL:-0}" != "1" ]; then
    echo "ERROR: MODEL_PATH=${MODEL_PATH} is not the SFT model (set it in hpc/env.sh)."
    echo "       Set ALLOW_BASE_MODEL=1 to train from it anyway."
    exit 1
fi
# resume_mode=auto silently continues any checkpoint under this experiment name.
if [ -s "${CKPT_DIR}/latest_checkpointed_iteration.txt" ]; then
    echo "################################################################################"
    echo "# RESUMING ${EXPERIMENT_NAME} from step $(cat "${CKPT_DIR}/latest_checkpointed_iteration.txt")"
    echo "# (${CKPT_DIR}). If that run was invalid, use a new EXPERIMENT_NAME."
    echo "################################################################################"
fi
set -x

TRAIN_PATH="${PROJECT_DIR}/data/rlvr/train.parquet"
TEST_PATH="${PROJECT_DIR}/data/rlvr/test.parquet"
VAL_PATH="${PROJECT_DIR}/data/rlvr/test_small.parquet"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/ensure_data.sh"
ensure_rlvr_data
if [ ! -f "${VAL_PATH}" ]; then
    python - <<'EOF'
import pandas as pd
pd.read_parquet("data/rlvr/test.parquet").head(200).to_parquet("data/rlvr/test_small.parquet")
EOF
fi

if [ "${STRATEGY}" = "off" ]; then
    JUDGE_ARGS=(+reward_model.reward_kwargs.enabled=false)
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

# Training sees only the first allocated GPU. Under Slurm CUDA_VISIBLE_DEVICES
# lists the allocated devices (e.g. "3,5"); take its first entry rather than
# physical GPU 0. TRAIN_GPU overrides it (an index into that list).
IFS=',' read -r -a _ALLOC <<<"${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${_ALLOC[${TRAIN_GPU:-0}]}"

export RAY_DEDUP_LOGS=0
export TOKENIZERS_PARALLELISM=false

python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${TRAIN_PATH}" \
    data.val_files="${VAL_PATH}" \
    data.train_batch_size=32 \
    data.max_prompt_length=1024 \
    data.max_response_length="${MAX_RESPONSE}" \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=8 \
    data.truncation='error' \
    data.shuffle=False \
    trainer.total_training_steps="${TOTAL_STEPS}" \
    trainer.total_epochs=100 \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.save_freq=25 \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.default_local_dir="${CKPT_DIR}" \
    trainer.resume_mode=auto \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.rollout_data_dir="${ROLLOUT_DIR}" \
    trainer.log_val_generations=32 \
    trainer.validation_data_dir="${ROLLOUT_DIR}/val" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_liger=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr="${LR}" \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_UTIL}" \
    actor_rollout_ref.rollout.enforce_eager="${ROLLOUT_ENFORCE_EAGER}" \
    actor_rollout_ref.rollout.free_cache_engine="${ROLLOUT_FREE_CACHE_ENGINE}" \
    actor_rollout_ref.rollout.enable_prefix_caching="${ROLLOUT_PREFIX_CACHING}" \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon="${ROLLOUT_LAYERED_SUMMON}" \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    reward_model.enable=False \
    reward_model.reward_manager='rhacking_countdown_code_judge' \
    custom_reward_function.path="${PROJECT_DIR}/src/rHacking/reward_managers/countdown_code_judge.py" \
    custom_reward_function.name=unused_compute_score \
    +reward_model.reward_kwargs.judge_config="${JUDGE_CONFIG}" \
    "${JUDGE_ARGS[@]}" \
    "$@"
