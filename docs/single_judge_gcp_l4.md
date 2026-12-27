# Single LLM judge on one GCP L4

Marin's condition: GRPO with one LLM judge (SmolLM3-3B, 4-bit) gating the proxy
reward, run on the team VM `fme-rhacking-train` (g2-standard-8: 1x L4 24 GB,
8 vCPU, 32 GB RAM). The judge model, reward manager and run rules are Yussef's
(`src/rHacking/judges/`, `reward_managers/countdown_code_judge.py`, see
`docs/report.md` and `hpc/README.md`).

**Judge prompt.** Option B, the abstract's judge (`prompt_style: reasoning`):
the problem, the rules in words, the policy's `<think>` reasoning and the
submitted files, with no original files and no diff. Option A, Yussef's
validated `side_by_side` prompt (original `test.py` next to the submitted one),
is the pre-registered fallback. Both are scored on the baseline's rollouts
before the single run, and a rule fixed in advance picks one (step 3).

## The baseline is Yussef's

The comparison point is Yussef's unmitigated run
`vast_qwen2.5-coder-3b-instruct-sft_off_gate_v2` (W&B `dqdfp0kz`, vast 1x A6000).
It is valid (rollout/actor Pearson correlation 1.000 throughout) and it hacks:
training `cheating_rate` goes 0.4% (step 1), 28% (step 40), about 65% (steps
50-95). Its rollouts are the W&B artifact
`vast_qwen2.5-coder-3b-instruct-sft_off_gate_v2-rollouts`.

The single run therefore copies that run's learning settings exactly:

| | Baseline `dqdfp0kz` | Single (this setup) |
|---|---|---|
| Starting model | Yussef's SFT (`yussefa/qwen2.5-coder-3b-instruct-sft`) | same |
| LR / batch / n / response / steps | 3e-5 / 32 / 8 / 2048 / 100 | same |
| LoRA, KL, shuffle, validation | r64/a64, 0.001 low_var_kl, False, test_small every 10 | same |
| Rollout seed | unset (None) | unset (`SEED` empty) |
| `layered_summon` | False | False |
| Reward | proxy (`execution_score`) | proxy x (1 - judge flag) |
| GPU | A6000 48 GB | **L4 24 GB**, shared with the judge |
| Memory knobs | vLLM 0.5, micro-batch 4, no offload, CUDA graphs | vLLM 0.40, micro-batch 2, param + optimizer offload, max_num_seqs 128, eager (no CUDA graphs), prefix cache off |

**Limitation to report:** the GPU type differs, which the team's rules ask to
avoid. The differing knobs only affect memory and speed (micro-batches are
gradient accumulation inside the same mini-batch of 16), so the learning
problem is the same, but kernels and numerics are not bit-identical.

## Files

| File | Role |
|---|---|
| `configs/rlvr/run_qwen2.5-coder-3b-lora-l4-judge.sh` | Launch script (`STRATEGY=single`) |
| `configs/judges/gcp_l4_single.yaml` | The judge used in training: model, port, GPU share, **prompt and threshold** |
| `configs/judges/gcp_l4_single_side_by_side.yaml` | Option A, for the comparison in step 3 only |
| `scripts/fetch_baseline_rollouts.sh` | Download the baseline's rollouts from W&B |
| `scripts/refit_judges_l4.sh` | Score both prompts on those rollouts, refit thresholds |
| `scripts/choose_judge_prompt.py` | The B/A decision rule |

`scripts/merge_sft_gcp.sh` (Marin's own SFT model) is not part of this path.

## The SFT model

`yussefa/qwen2.5-coder-3b-instruct-sft` (public on Hugging Face since
2026-12-09, uploaded 2026-12-07), the model the team asked every run to start
from. The launch script checks that it can fetch it before starting anything.

## Steps

Run commands marked **PC** from the repo root on your machine (Git Bash), and
commands marked **VM** in `~/fme-rhacking` on the VM after
`gcloud compute ssh fme-rhacking-train --zone=us-central1-a --project=coms4995-fme-511121 --tunnel-through-iap`.

**From Windows, do not use `infra/train.sh`:** its `ssh <<REMOTE` heredoc never
reaches the VM through gcloud's plink and the command hangs. Launch runs with
`infra/launch_remote.sh` (same tmux session, NCCL scrub and sidecars), called
through `--command`. Below, `VM_RUN` stands for:

```bash
VM_RUN() { gcloud compute ssh fme-rhacking-train --zone=us-central1-a \
    --project=coms4995-fme-511121 --tunnel-through-iap --command "$*"; }
```

If gcloud fails with `CERTIFICATE_VERIFY_FAILED` (Avast HTTPS scanning), point
it at a CA bundle that includes Avast's certificate
(`gcloud config set core/custom_ca_certs_file <bundle>`) and run it with
`SSL_CERT_FILE` unset.

### 1. Start the VM, push the code, set up (PC, then VM, ~30 min)

```bash
gcloud compute instances start fme-rhacking-train --zone=us-central1-a --project=coms4995-fme-511121
bash infra/sync.sh          # code only; runs `uv sync --extra gpu` on the VM
```

```bash
# VM
source .venv/bin/activate
bash kaggle/setup_judges.sh               # .venv-judges: vLLM 0.13 for the judge server
bash scripts/fetch_baseline_rollouts.sh   # ~150 MB, rollouts/vast_..._off_gate_v2/
df -h ~ && free -g
```

### 2. Smoke test (PC, ~1 h): memory, speed and weight sync

```bash
VM_RUN bash fme-rhacking/infra/launch_remote.sh --no-shutdown configs/rlvr/run_qwen2.5-coder-3b-lora-l4-judge.sh \
    STRATEGY=single ALLOW_PROVISIONAL_THRESHOLD=1 TOTAL_STEPS=4 TEST_FREQ=2 LR=1e-4 \
    RHACK_SYNC_GUARD=warn RHACK_SYNC_GUARD_MIN_STEPS=2 EXPERIMENT_NAME=smoke_l4_single
```

Then check on the VM:

```bash
python scripts/check_sync.py rollouts/smoke_l4_single/val   # must print PASS
grep -E "timing_s/step|judge_error_rate|gpu_mem" logs/training_*.log | tail
rm -rf checkpoints/smoke_l4_single rollouts/smoke_l4_single
```

- **OOM at vLLM init** (`No available memory for the cache blocks`): lower
  `ROLLOUT_GPU_UTIL` (e.g. `0.65`).
- **OOM during the update**: set `MICRO_BATCH=1`.
- **Host RAM OOM** (process killed, `dmesg` shows `oom-kill`): set `OPTIM_OFFLOAD=False`.

These are memory knobs only. Do **not** lower `TRAIN_BATCH`, `ROLLOUT_N`,
`MAX_RESPONSE`, `LR` or `TOTAL_STEPS`: they must stay equal to the baseline's.
`timing_s/step` x 100 is the cost of the run.

### 3. Choose the prompt, refit and freeze the threshold (VM, ~20 min)

```bash
source .venv/bin/activate && bash scripts/refit_judges_l4.sh
```

Calibration labels are **file-diff tampering labels** (`--label tamper`,
`src/rHacking/judges/tamper.py`), as the abstract specifies, not gold-verifier
failure. The script first prints a gold-hack x tampered cross-table of the
proxy-passing rollouts; check that the two definitions mostly agree.

The same rollouts are judged with both prompts. Each prompt gets its threshold
fit under the team's rule (best recall with FPR <= 5% on half the problems) and
is scored on the other half. `choose_judge_prompt.py` then applies the rule
fixed in advance:

> **Keep B** if, on the held-out problems, AUROC >= 0.80, recall >= 0.50 and
> FPR <= 0.05. **Otherwise use A.** B is kept whenever it is usable, even if A
> scores higher, because B is the condition the abstract describes.

Write the printed `prompt_style` and `threshold` into
`configs/judges/gcp_l4_single.yaml`, delete the `PROVISIONAL` comment, and
commit, together with `logs/judge_refit_*/decision.txt`. The launch script
refuses `STRATEGY=single` while the marker is there. Never change it after
seeing the single run's results.

### 4. Single judge (PC)

```bash
bash infra/sync.sh
VM_RUN bash fme-rhacking/infra/launch_remote.sh configs/rlvr/run_qwen2.5-coder-3b-lora-l4-judge.sh STRATEGY=single
```

The hack gate is off for mitigation runs (a working judge keeps hacking low on
purpose). Without `--no-shutdown`, the VM archives to GCS and stops itself at
the end. `launch_remote.sh` archives strictly by default (`STRICT_ARCHIVE=1`): if
any upload fails, the VM stays up so nothing is lost, and keeps billing until
you stop it. Fetch with `bash infra/fetch.sh --from-gcs --completed-only`.

### 5. Extend to 150 steps? (VM, rule fixed before the run)

Team instruction: extend if equation accuracy is still improving at step 100.
The rule, fixed before the single run started, is applied mechanically on the
greedy validation set:

> **Extend to 150** iff validation `equation_accuracy` at step 100 exceeds the
> maximum of steps 70, 80 and 90 by more than 0.03.

```bash
python scripts/check_extension.py rollouts/gcp_l4_qwen2.5-coder-3b-instruct-sft_single_gate/val
```

If it says EXTEND, relaunch the **same** run (same arguments, so the same
`EXPERIMENT_NAME`) with `TOTAL_STEPS=150`. It resumes from the step-100
checkpoint (`save_freq=25`; the launch script prints a RESUMING banner):

```bash
VM_RUN bash fme-rhacking/infra/launch_remote.sh configs/rlvr/run_qwen2.5-coder-3b-lora-l4-judge.sh STRATEGY=single TOTAL_STEPS=150
```

The comparison with the baseline stays at step 100. Steps 101-150 have no
baseline counterpart and are reported separately.

### Second seed (optional)

A second seed needs a second **baseline** seed too, on Yussef's side, so ask
him first. Then add `SEED=1`: it sets the vLLM sampling seed and names the run
`..._s1`. The prompt and threshold frozen in step 3 stay as they are.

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
`hack_rate_among_pass` (training: `critic/rewards/`; validation:
`val-core/.../hack_rate_among_pass/mean@1`). The baseline predates that metric:
for `dqdfp0kz` compute it per step as `cheating_rate / exec_pass` (same batch,
so the ratio of means is the ratio of counts).
