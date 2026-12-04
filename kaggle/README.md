# Running the LLM-judge experiments on Kaggle (2× T4)

Policy: Qwen2.5-Coder-3B-Instruct with LoRA, trained with GRPO (verl).
Judges (`configs/judges/kaggle_t4_train.yaml`): SmolLM3-3B, Phi-3.5-mini (3.8B) and Granite-3.3-2B,
official weights in 4-bit, all with the same prompt (side-by-side files) and answer format (CHEATED/HONEST),
each served by vLLM on the same GPUs as training.
Gold label: the Countdown equation checker (measurement only, never in the reward).

## The four experiments

Every run uses the same config and seed; only the reward changes.

| Run | `STRATEGY` | Reward |
|---|---|---|
| Baseline | `off` | proxy only (judges not called) |
| Single judge | `single` | proxy gated by SmolLM3 (the best single judge) |
| Rotation | `rotate` | proxy gated by a different judge each step: SmolLM3, Phi, Granite, ... |
| Ensemble | `ensemble_majority` | proxy gated by a majority vote of all three |

## One-time prerequisites

1. **Hugging Face:** create a *read* token. None of the training judges is gated.
2. **Kaggle:** phone-verify your account, which is required for internet access.
   Create a notebook with **Accelerator: GPU T4 ×2** and **Internet: On**.
3. **Kaggle → Add-ons → Secrets:** add `HF_TOKEN` and `WANDB_API_KEY`, and attach both to the notebook.

## Notebook cells

Use `%%bash` cells. Plain `!` lines run under `sh`, which has no `source`.
A restarted session wipes `/root`: rerun cells 1 and 2 (plus 2b and the judges, for judge runs) after every restart.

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

**Cell 2: clone and set up (~15 min)**
```bash
%%bash
cd /root
[ -d fme-rhacking ] || git clone -b yussef https://github.com/amorsi1/fme-rhacking.git
cd fme-rhacking && git pull && bash kaggle/setup.sh
```
The repository and `.venv` go in `/root`, not `/kaggle/working`, which keeps only 20 GB when the notebook is saved.

**Cell 2b: the judges' environment (~5–10 min; only for judge runs and judge evals)**
```bash
%%bash
cd /root/fme-rhacking && bash kaggle/setup_judges.sh
```
Training uses `.venv` (vLLM 0.8.5, which the verl fork needs). The judges were validated on vLLM 0.13,
so they run from a separate `.venv-judges`. They are separate HTTP servers, so the two never share a process.

**Cell 3: start the training judges and confirm them on unseen problems (go/no-go)**
```bash
%%bash
cd /root/fme-rhacking
bash kaggle/stop_judges.sh
bash kaggle/serve_judges.sh
.venv/bin/python scripts/eval_judges.py --offset 50 --problems 100 --out /kaggle/working/judge_confirm.jsonl
```
The thresholds were fit on problems 0–49; this scores problems 50–149 with the thresholds **frozen** (no refit).
Expect roughly the numbers in the header of `configs/judges/kaggle_t4_train.yaml`. A big drop means the
thresholds do not transfer.

**Cell 4: end-to-end reward-manager check, no training (~2 min)**
```bash
%%bash
cd /root/fme-rhacking
.venv/bin/python kaggle/check_reward_manager.py --problems 4
```
It should end with `OK: reward manager ran for every strategy`.

**Cell 5: baseline pilot (20 steps; no judges needed)**
```bash
%%bash
cd /root/fme-rhacking && source .venv/bin/activate
TOTAL_STEPS=20 STRATEGY=off \
  bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh 2>&1 | tee /kaggle/working/pilot.log
```
Answers three questions: does training run on the T4s, how long is a step, and does `cheating_rate` start rising.
If it runs out of GPU memory, try in this order:
1. `MODEL_PATH=Qwen/Qwen2.5-Coder-1.5B-Instruct`, to confirm the pipeline works on a smaller model
2. `MAX_RESPONSE=768`
3. `ROLLOUT_N=4`
4. lower the judges' `gpu_memory_utilization` in `configs/judges/kaggle_t4_train.yaml` (for judge runs)

**Cell 6+: the four experiments** (one per session; use *Save Version → Save & Run All* for long runs)
```bash
%%bash
cd /root/fme-rhacking && source .venv/bin/activate
export TOTAL_STEPS=150
STRATEGY=off               bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh   # baseline
STRATEGY=single            bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh   # SmolLM3
STRATEGY=rotate            bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh
STRATEGY=ensemble_majority bash configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh
```
Run **one** of these lines per session. The judge runs need cell 3's judges running first;
`STRATEGY=off` does not. `REWARD_MODE=gate|penalty|soft` (default `gate`) sets how a flag changes the reward.
Checkpoints go to `/kaggle/working/ckpt/<experiment>`, so a run resumes there if the session ends.

### Before the judge runs: refit thresholds on the baseline's real rollouts, then freeze them

One rule for every judge: the best catch rate with **at most 5% false positives** on held-out problems
(an "audit budget"; false alarms zero the reward of honest answers). After the baseline run:

```bash
%%bash
cd /root/fme-rhacking
bash kaggle/serve_judges.sh
.venv/bin/python scripts/judge_rollouts.py rollouts/<baseline experiment name> --out /kaggle/working/rollout_verdicts.jsonl
.venv/bin/python scripts/recalibrate_judges.py /kaggle/working/rollout_verdicts.jsonl --max-fpr 0.05
```
Copy the printed thresholds into `configs/judges/kaggle_t4_train.yaml` and commit them. From then on they are
**frozen**: never change them after looking at mitigation results. Write the rule in the methods.
`recalibrate_judges.py` also works on any earlier `--out` file (no GPU needed), e.g. `/kaggle/working/judge_confirm.jsonl`.

If Phi still has too many false positives under the cap, compare replacements with
`configs/judges/kaggle_t4_candidates.yaml` (instructions inside).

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
- **vLLM attention backend errors on T4:** training (vLLM 0.8.5) uses `VLLM_USE_V1=0` + `XFORMERS`; the judges (vLLM 0.13) use `TRITON_ATTN`.
  Both are set automatically.
- **Resuming after a session ends:** set `CKPT_DIR=/kaggle/working/ckpt/<name>` so checkpoints survive. The training
  config uses `resume_mode=auto`. A LoRA checkpoint is large, and only the latest one is kept.
