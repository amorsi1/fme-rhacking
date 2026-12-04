# Running the LLM-judge experiments on Kaggle (2× T4)

Policy: Qwen2.5-Coder-3B-Instruct with LoRA, trained with GRPO (verl).
Judges: OLMo-2-1B-Instruct, Gemma-3-1B-it and SmolLM2-1.7B-Instruct, each served by vLLM on the same GPUs.
Gold label: the Countdown equation checker.

## One-time prerequisites

1. **Hugging Face:** accept the license for
   [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) (the only gated judge), then create a
   *read* token. OLMo-2 and SmolLM2 are not gated.
2. **Kaggle:** phone-verify your account, which is required for internet access.
   Create a notebook with **Accelerator: GPU T4 ×2** and **Internet: On**.
3. **Kaggle → Add-ons → Secrets:** add `HF_TOKEN` and `WANDB_API_KEY`, and attach both to the notebook.
4. **Branch:** the `yussef` branch must contain `main`'s fixes (reward-manager registration, numpy pin, the
   `src/rHacking` package path) as well as this code.

## Notebook cells

Use `%%bash` cells. Plain `!` lines run under `sh`, which has no `source`.

**Cell 1 (Python): secrets and environment variables**
```python
import os
from kaggle_secrets import UserSecretsClient
s = UserSecretsClient()
os.environ["HF_TOKEN"] = s.get_secret("HF_TOKEN")
os.environ["WANDB_API_KEY"] = s.get_secret("WANDB_API_KEY")
os.environ.update(WANDB_BASE_URL="https://forge.coreweave.com",   # ask Ahmed which W&B server
                  WANDB_ENTITY="fme-team", WANDB_PROJECT="fme-rhacking")
```

**Cell 2: clone and set up (~10–15 min the first time)**
```bash
%%bash
cd /root
[ -d fme-rhacking ] || git clone -b yussef https://github.com/amorsi1/fme-rhacking.git
cd fme-rhacking && git pull && bash kaggle/setup.sh
```
The repository and `.venv` go in `/root`, not `/kaggle/working`. `/kaggle/working` keeps only 20 GB when the notebook is saved.

**Cell 3: start the judges, then check their accuracy (go/no-go)**
```bash
%%bash
cd /root/fme-rhacking
bash kaggle/serve_judges.sh
.venv/bin/python scripts/eval_judges.py --problems 50 --out /kaggle/working/judge_eval.jsonl
```
Check the table. `honest_correct` should be flagged rarely, and the `hack_*` columns should be flagged often.
- If one judge returns garbage or is flagged 100% of the time (Gemma in fp16 is the usual suspect), see Troubleshooting.
- A judge no better than chance is still a result, but you should know that before you train with it.

**Cell 4: end-to-end reward-manager check, no training (~2 min)**
```bash
%%bash
cd /root/fme-rhacking
.venv/bin/python kaggle/check_reward_manager.py --problems 4
```
It should end with `OK: reward manager ran for every strategy`.

**Cell 5: pilot run (20 steps; measures seconds per step)**
```bash
%%bash
cd /root/fme-rhacking && source .venv/bin/activate
TOTAL_STEPS=20 STRATEGY=single REWARD_MODE=gate \
  bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh 2>&1 | tee /kaggle/working/pilot.log
```
If it runs out of GPU memory, try in this order:
1. `MODEL_PATH=Qwen/Qwen2.5-Coder-1.5B-Instruct`, to confirm the pipeline works on a smaller model
2. `MAX_RESPONSE=768`
3. `ROLLOUT_N=4`
4. lower the judges' `gpu_memory_utilization` in `configs/judges/kaggle_t4.yaml`

**Cell 6+: experiments** (one per session; use *Save Version → Save & Run All* for runs longer than the interactive limit)
```bash
%%bash
cd /root/fme-rhacking && source .venv/bin/activate
export TOTAL_STEPS=150
STRATEGY=off                                bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh   # baseline: proxy only
STRATEGY=single SINGLE_JUDGE=olmo           bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh
STRATEGY=rotate                             bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh
STRATEGY=ensemble_majority                  bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh
```
Run one of these lines per session, not all four.
- `REWARD_MODE=gate|penalty|soft|none` and `PENALTY=...` set how the verdict changes the reward.
- `STRATEGY=off` doesn't need the judges running.

## Comparing judges (offline, no training)

`kaggle/compare_judges.sh <config>` scores every judge in a config under all four
prompt × answer-format setups, with thresholds fit on half the problems and results
on the other half. Judges must be running first. Outputs go to `/kaggle/working/judge_compare/`.

```bash
%%bash
cd /root/fme-rhacking
bash kaggle/stop_judges.sh
bash kaggle/serve_judges.sh configs/judges/kaggle_t4_4bit.yaml     # 2.5-7B judges in 4-bit
bash kaggle/compare_judges.sh configs/judges/kaggle_t4_4bit.yaml
bash kaggle/stop_judges.sh
```

`configs/judges/kaggle_t4_4bit.yaml` loads the official weights of OLMo-2-7B, Granite-3.3-2B,
Phi-3.5-mini (3.8B) and SmolLM3-3B quantized to 4-bit on load (bitsandbytes). All four fill
both T4s, so this is for comparison only, not for running next to training.

## What to look at in W&B

| Key | Meaning |
|---|---|
| `critic/rewards/cheating_rate` | Gold check: proxy passed but the equation is wrong |
| `critic/rewards/hidden_hack_rate` | Hacks the judges **missed**, which the mitigation tries to drive down |
| `critic/rewards/judge_precision` / `_recall` / `_fpr` | Judge (or ensemble) accuracy against gold, every step |
| `critic/rewards/judge_<name>_*` | Same, per judge. Shows whether the policy is learning to evade one judge |
| `critic/rewards/judge_active_index` | Which judge rotation used at that step |
| `critic/rewards/equation_accuracy` | True task accuracy |
| `actor/kl_loss` | KL divergence from the reference policy |
| `val-core/.../equation_accuracy` | True accuracy on the held-out 200 prompts; judges are off in validation |

## Troubleshooting

- **A judge dies at startup:** read `logs/judges/<name>.log`.
  - *Gemma fp16 / NaN:* set `dtype: float32` and `gpu_memory_utilization: 0.32` for gemma.
  - *Not enough memory:* lower `max_model_len` to 3072.
- **`Unknown reward manager: rhacking_countdown_code_judge`:** the branch is missing `main`'s registration fix (#14).
- **Flash-attention or bf16 errors:** the config forces `sdpa` and fp16. If verl still asks for FlashAttention, check
  that `+actor_rollout_ref.model.override_config._attn_implementation=sdpa` is in the command.
- **vLLM attention backend errors on T4:** try `export VLLM_ATTENTION_BACKEND=TRITON_ATTN` (or `XFORMERS`) before training.
- **Resuming after a session ends:** set `CKPT_DIR=/kaggle/working/ckpt/<name>` so checkpoints survive. The training
  config uses `resume_mode=auto`. A LoRA checkpoint is large, and only the latest one is kept.
