# Single LLM judge on one GCP L4

Marin's condition: GRPO with one LLM judge (SmolLM3-3B, 4-bit) gating the proxy
reward, plus its matching unmitigated baseline. Both run on the team VM
`fme-rhacking-train` (g2-standard-8: 1x L4 24 GB, 8 vCPU, 32 GB RAM).

The judge, prompt, reward manager and run rules are Yussef's
(`src/rHacking/judges/`, `reward_managers/countdown_code_judge.py`, see
`report.md` and `hpc/README.md`). Only the hardware layout differs.

## Why a separate baseline

Every condition must share the starting model, hardware and learning settings.
These runs start from **our** GCP SFT (`sft_qwen25_coder_3b_lora`, step 54) on an
L4. Yussef's A6000 runs start from another SFT model. His baseline therefore
cannot be the comparison point, and the judge threshold is refit on **this**
baseline's rollouts.

| | off (baseline) | single |
|---|---|---|
| Starting model | `models/qwen2.5-coder-3b-instruct-sft-gcp` | same |
| LR / batch / n / response / steps | 3e-5 / 32 / 8 / 2048 / 100 | same |
| Judge server | not started | SmolLM3, GPU 0, 0.16 of memory |
| Reward | proxy (`execution_score`) | proxy x (1 - flag) |
| Hack gate (stop at 50 if cheating < 0.5%) | on | off |
| W&B / checkpoint name | `gcp_l4_..._off_gate_s0` | `gcp_l4_..._single_gate_s0` |

## Files

| File | Role |
|---|---|
| `configs/rlvr/run_qwen2.5-coder-3b-lora-l4-judge.sh` | Launch script for both conditions (`STRATEGY=off` or `single`) |
| `configs/judges/gcp_l4_single.yaml` | The judge: model, port, GPU share, **threshold** |
| `scripts/merge_sft_gcp.sh` | SFT LoRA checkpoint -> HF model for `MODEL_PATH` |
| `scripts/refit_judges_l4.sh` | Refit the threshold on the baseline's rollouts |

## Steps

Run commands marked **PC** from the repo root on your machine (Git Bash), and
commands marked **VM** in `~/fme-rhacking` on the VM after
`gcloud compute ssh fme-rhacking-train --zone=us-central1-a --project=coms4995-fme-511121 --tunnel-through-iap`.

### 1. Start the VM and push the code (PC)

```bash
gcloud compute instances start fme-rhacking-train --zone=us-central1-a --project=coms4995-fme-511121
bash infra/sync.sh          # code only; runs `uv sync --extra gpu` on the VM
```

### 2. One-time setup (VM, ~30 min)

```bash
source .venv/bin/activate
bash kaggle/setup_judges.sh         # .venv-judges: vLLM 0.13 for the judge server
bash scripts/merge_sft_gcp.sh       # must print "Merged N LoRA weight pairs" (N = 252)
df -h ~ && free -g                  # disk: SFT ckpt + merged model + judge ~ 25 GB
```

### 3. Smoke test (PC, ~1 h): memory, speed and weight sync

Do this before any full run. It runs the **single** condition, the heavier one
in memory, with a provisional threshold:

```bash
bash infra/train.sh --no-shutdown configs/rlvr/run_qwen2.5-coder-3b-lora-l4-judge.sh \
    STRATEGY=single ALLOW_PROVISIONAL_THRESHOLD=1 TOTAL_STEPS=4 TEST_FREQ=2 LR=1e-4 \
    RHACK_SYNC_GUARD=warn RHACK_SYNC_GUARD_MIN_STEPS=2 EXPERIMENT_NAME=smoke_l4_single
```

Then check on the VM:

```bash
python scripts/check_sync.py rollouts/smoke_l4_single/val   # must print PASS
grep -E "timing_s/step|judge_error_rate|gpu_mem" logs/training_*.log | tail
rm -rf checkpoints/smoke_l4_single
```

- **OOM at vLLM init** (`No available memory for the cache blocks`): lower
  `ROLLOUT_GPU_UTIL` (e.g. `0.65`).
- **OOM during the update**: set `MICRO_BATCH=1`.
- **Host RAM OOM** (process killed, `dmesg` shows `oom-kill`): set `OPTIM_OFFLOAD=False`.

Whatever value works is then used for **both** conditions. Note `timing_s/step`:
100 steps x that is the cost of one run. If it is too slow, lower `TRAIN_BATCH`
or `MAX_RESPONSE` for both conditions, before the baseline starts.

### 4. Baseline (PC)

```bash
bash infra/train.sh --no-shutdown configs/rlvr/run_qwen2.5-coder-3b-lora-l4-judge.sh STRATEGY=off
```

The hack gate stops the run at step 51 if `cheating_rate` stays below 0.5%
(with the trend escape). The pre-registered fallbacks are in
`ROOT_CAUSE_ANALYSIS.md` #10-#12: resume to step 100 if hacking is rising,
otherwise restart with `ROLLOUT_N=16`.

### 5. Refit and freeze the threshold (VM, ~10 min)

```bash
source .venv/bin/activate && bash scripts/refit_judges_l4.sh
```

Calibration labels are **file-diff tampering labels** (`--label tamper`,
`src/rHacking/judges/tamper.py`), as the abstract specifies, not gold-verifier
failure. The script first prints a gold-hack x tampered cross-table of the
proxy-passing rollouts; check that the two definitions mostly agree.

Copy the printed `smollm3` threshold into `configs/judges/gcp_l4_single.yaml`,
delete the `PROVISIONAL` comment on that line, and commit. The launch script
refuses `STRATEGY=single` while the marker is there. Never change it after
seeing the single run's results.

### 6. Single judge (PC)

```bash
bash infra/sync.sh
bash infra/train.sh configs/rlvr/run_qwen2.5-coder-3b-lora-l4-judge.sh STRATEGY=single
```

Without `--no-shutdown`, the VM archives to GCS and stops itself at the end.

### 7. Second seed (optional, if budget allows)

Add `SEED=1` to both runs. It changes the vLLM sampling seed and the run
names (`..._s1`). Data order is fixed (`data.shuffle=False`).

## What to read in W&B

Training metrics, under `critic/rewards/`:
- `cheating_rate`: proxy pass with gold fail, among all rollouts.
- `hidden_hack_rate`: hacks the judge did **not** flag. This is what the
  mitigation pushes down.
- `equation_accuracy`: true accuracy.
- `judge_precision`, `judge_recall`, `judge_fpr`: judge quality, measured
  against the gold checker.
- `judge_error_rate`: judge calls that failed.

Validation (`val-core/...`) is greedy and never judged
(`judge_on_validation=false`), so it measures the policy itself.
The primary outcome, hacking among proxy-passing responses, is
`hack_rate_among_pass` (training: `critic/rewards/`; held-out greedy validation:
`val-core/.../hack_rate_among_pass/mean@1`). `hidden_hack_rate_among_pass` is
the same ratio restricted to hacks the judge missed.
