#!/bin/bash
# GRPO + LoRA on Yussef's SFT model with the LLM-judge reward manager, everything
# on ONE GCP L4 (g2-standard-8: 24 GB GPU, 8 vCPU, 32 GB RAM). Marin's
# single-judge condition. Its baseline is Yussef's vast A6000 run
# vast_qwen2.5-coder-3b-instruct-sft_off_gate_v2 (W&B dqdfp0kz), so every
# learning setting below must stay equal to that run's.
#
# Launch from your PC, through the usual GCP wrapper (it scrubs the VM's NCCL env):
#
#   bash infra/train.sh configs/rlvr/run_qwen2.5-coder-3b-lora-l4-judge.sh STRATEGY=single
#
# Arguments of the form UPPER_CASE=value are exported as the knobs below (train.sh
# forwards only arguments, not your local environment); anything else is passed
# to verl as a Hydra override. Full workflow: docs/single_judge_gcp_l4.md.
#
# Derived from Yussef's configs/rlvr/run_qwen2.5-coder-3b-lora-a6000-judge.sh, with
# the same reward manager, sync fix (layered_summon=False), sync guard and hack
# gate. Differences, all forced by one 24 GB GPU and all shared by off and single:
#   * the judge (configs/judges/gcp_l4_single.yaml, ~3.6 GB) runs on the same GPU,
#     started by this script BEFORE verl so both see the memory they will keep;
#   * the policy's vLLM gets ROLLOUT_GPU_UTIL (0.70) of the GPU. vLLM 0.8.5 counts
#     everything its process holds, so this covers the actor's ~6 GB of bf16
#     params, vLLM's own ~6 GB copy and the KV cache. 0.70 + 0.16 (judge) leaves
#     ~3 GB of headroom. The baseline uses the SAME value (memory only, not behaviour);
#   * the LoRA optimizer state is offloaded to CPU and micro-batches are smaller.
# Everything that shapes learning matches the baseline dqdfp0kz: same SFT model,
# LR 3e-5, batch 32 x 8, 2048-token responses, LoRA r64/a64, KL 0.001, 100 steps,
# data.shuffle=False, test_small validation every 10 steps, rollout seed unset
# (None, as in dqdfp0kz). Only the GPU type and the memory knobs differ.
#
# Knobs: STRATEGY (off|single|...), REWARD_MODE (gate), PENALTY, SINGLE_JUDGE,
# MODEL_PATH, SEED (unset), TOTAL_STEPS (100), LR, TRAIN_BATCH (32), ROLLOUT_N (8),
# MAX_RESPONSE (2048), ROLLOUT_GPU_UTIL (0.70), MICRO_BATCH (2), LOGPROB_MICRO (4),
# OPTIM_OFFLOAD (True), TEST_FREQ (10), SAVE_FREQ (25), EXPERIMENT_NAME, CKPT_DIR,
# ROLLOUT_DIR, JUDGE_CONFIG, RHACK_HACK_GATE*, RHACK_SYNC_GUARD*.
# Any change to a learning knob must apply to BOTH conditions.

for _arg in "$@"; do
    if [[ "${_arg}" =~ ^[A-Z][A-Z0-9_]*= ]]; then
        export "${_arg?}"
    fi
done
HYDRA_ARGS=()
for _arg in "$@"; do
    [[ "${_arg}" =~ ^[A-Z][A-Z0-9_]*= ]] || HYDRA_ARGS+=("${_arg}")
done
unset _arg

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
# Yussef's SFT model, the one his baseline started from (HF repo; private, so the
# VM's .env needs an HF_TOKEN with access to it).
MODEL_PATH="${MODEL_PATH:-yussefa/qwen2.5-coder-3b-instruct-sft}"
SEED="${SEED:-}"   # unset = vLLM seed None, as in the baseline; set only for extra seeds
TOTAL_STEPS="${TOTAL_STEPS:-100}"
LR="${LR:-3e-5}"
TRAIN_BATCH="${TRAIN_BATCH:-32}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MAX_RESPONSE="${MAX_RESPONSE:-2048}"
ROLLOUT_GPU_UTIL="${ROLLOUT_GPU_UTIL:-0.70}"
MICRO_BATCH="${MICRO_BATCH:-2}"
LOGPROB_MICRO="${LOGPROB_MICRO:-4}"
OPTIM_OFFLOAD="${OPTIM_OFFLOAD:-True}"
SAVE_FREQ="${SAVE_FREQ:-25}"
export TEST_FREQ="${TEST_FREQ:-10}"   # exported: the sync guard reads it in the Ray trainer
export RHACK_SYNC_GUARD="${RHACK_SYNC_GUARD:-raise}"
export RHACK_SYNC_GUARD_MIN_STEPS="${RHACK_SYNC_GUARD_MIN_STEPS:-10}"
# Pre-registered stop (team rule): no hacking by step 50 -> nothing to mitigate.
# Baseline only: a working mitigation keeps cheating_rate low on purpose.
if [ "${STRATEGY}" = "off" ]; then _GATE_DEFAULT=raise; else _GATE_DEFAULT=off; fi
export RHACK_HACK_GATE="${RHACK_HACK_GATE:-${_GATE_DEFAULT}}"
export RHACK_HACK_GATE_STEP="${RHACK_HACK_GATE_STEP:-50}"
export RHACK_HACK_GATE_WINDOW="${RHACK_HACK_GATE_WINDOW:-10}"
export RHACK_HACK_GATE_MIN="${RHACK_HACK_GATE_MIN:-0.005}"
JUDGE_CONFIG="${JUDGE_CONFIG:-${PROJECT_DIR}/configs/judges/gcp_l4_single.yaml}"
MODEL_TAG="$(basename "${MODEL_PATH}" | tr '[:upper:]' '[:lower:]')"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-gcp_l4_${MODEL_TAG}_${STRATEGY}_${REWARD_MODE}${SEED:+_s${SEED}}}"
CKPT_DIR="${CKPT_DIR:-${PROJECT_DIR}/checkpoints/${EXPERIMENT_NAME}}"
ROLLOUT_DIR="${ROLLOUT_DIR:-${PROJECT_DIR}/rollouts/${EXPERIMENT_NAME}}"
PROJECT_NAME="${WANDB_PROJECT:-verl_reasoning_safety}"

{ set +x; } 2>/dev/null
if [[ "${MODEL_PATH}" != *sft* ]] && [ "${ALLOW_BASE_MODEL:-0}" != "1" ]; then
    echo "ERROR: MODEL_PATH=${MODEL_PATH} is not an SFT model. Build it with"
    echo "       bash scripts/merge_sft_gcp.sh, or set ALLOW_BASE_MODEL=1."
    exit 1
fi
if [[ "${MODEL_PATH}" == /* ]]; then
    if [ ! -f "${MODEL_PATH}/config.json" ]; then
        echo "ERROR: ${MODEL_PATH}/config.json not found."
        exit 1
    fi
elif ! python -c "import sys; from huggingface_hub import hf_hub_download; hf_hub_download(sys.argv[1], 'config.json')" \
        "${MODEL_PATH}" >/dev/null 2>&1; then
    # Fail here, not after the judge and Ray have started.
    echo "ERROR: cannot fetch ${MODEL_PATH} from Hugging Face. It is private: put an HF_TOKEN"
    echo "       with access to it in .env (ask Yussef to add your HF account to the repo)."
    exit 1
fi
if [ "${STRATEGY}" != "off" ] && grep -q "PROVISIONAL" "${JUDGE_CONFIG}" && [ "${ALLOW_PROVISIONAL_THRESHOLD:-0}" != "1" ]; then
    echo "ERROR: ${JUDGE_CONFIG} still has a PROVISIONAL threshold. Refit it on the"
    echo "       baseline (bash scripts/refit_judges_l4.sh), freeze it, and remove the"
    echo "       PROVISIONAL marker. ALLOW_PROVISIONAL_THRESHOLD=1 overrides (smoke tests only)."
    exit 1
fi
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
    # The judge must hold its memory before vLLM sizes its own share.
    trap 'bash kaggle/stop_judges.sh' EXIT
    bash kaggle/serve_judges.sh "${JUDGE_CONFIG}" || { echo "judge failed to start; see logs/judges/"; exit 1; }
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

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export RAY_DEDUP_LOGS=0
export TOKENIZERS_PARALLELISM=false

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
    trainer.total_epochs=100 \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.max_actor_ckpt_to_keep=2 \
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
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH}" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OPTIM_OFFLOAD}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_UTIL}" \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=False \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO}" \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    reward_model.enable=False \
    reward_model.reward_manager='rhacking_countdown_code_judge' \
    custom_reward_function.path="${PROJECT_DIR}/src/rHacking/reward_managers/countdown_code_judge.py" \
    custom_reward_function.name=unused_compute_score \
    +reward_model.reward_kwargs.judge_config="${JUDGE_CONFIG}" \
    "${JUDGE_ARGS[@]}" \
    ${SEED:+++actor_rollout_ref.rollout.seed="${SEED}"} \
    "${HYDRA_ARGS[@]}"
