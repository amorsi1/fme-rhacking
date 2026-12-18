# Running the LLM-judge experiments on Insomnia (Slurm, NVIDIA A6000)

Replaces the Kaggle notebook. Each experiment is one Slurm job:
- **Policy:** Qwen2.5-Coder-3B-Instruct, GRPO + LoRA, on the first allocated A6000.
- **Judges:** SmolLM3-3B, Phi-3.5-mini and Granite-3.3-2B in 4-bit, on the second.

The A6000 (48 GB, Ampere) runs the team's normal settings: bf16, FlashAttention 2, padding removal and Liger.
None of the T4 workarounds apply. Training config: `configs/rlvr/run_qwen2.5-coder-3b-lora-a6000-judge.sh`.
Insomnia basics: Slurm, login host `insomnia.rcs.columbia.edu`, A6000 nodes with 8 GPUs
([getting started](https://columbiauniversity.atlassian.net/wiki/x/dEK0Aw),
[job examples](https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/62145126/Insomnia+-+Job+Examples),
[cluster footprint](https://www.cuit.columbia.edu/cluster-footprint)). Account and partition questions:
hpc-support@columbia.edu.

## Workflow: tmux on the login node, every step a Slurm job

Work inside **tmux**, so a dropped SSH connection doesn't lose your session. Run every heavy step as a
**submitted job** (`bash hpc/submit.sh <step>`), not on the login node.

```bash
ssh <uni>@insomnia.rcs.columbia.edu
tmux new -s rhack            # later: tmux attach -t rhack   (detach: Ctrl-b then d)
```

## One-time setup

```bash
git clone -b yussef https://github.com/amorsi1/fme-rhacking.git && cd fme-rhacking
cp hpc/env.sh.example hpc/env.sh && nano hpc/env.sh    # account, WORK_ROOT, tokens

bash hpc/submit.sh check_network                         # 1-2 min
cat logs/slurm-rhack-check_network-*.out                 # last line says what to do
bash hpc/submit.sh setup                                 # if compute nodes have internet (~30-60 min)
#   short on space? baseline-only setup (~16 GB), add the judges later:
#   SKIP_JUDGES=1 bash hpc/submit.sh setup
#   otherwise, in tmux on the login node:   bash hpc/setup.sh
```

Fill these into `hpc/env.sh` first:
- **`SLURM_ACCOUNT`:** `sacctmgr show assoc user=$USER format=account%30`
- **`GPU_GRES`:** `gpu:2`, or with a type name if required (`sinfo -o "%P %G"` lists them).
- **`WORK_ROOT`:** your group's project or scratch directory. Home quotas are too small for ~25 GB of models plus checkpoints.
- **Internet:** if `check_network` reports blocked sites, set `HF_HUB_OFFLINE=1` and `WANDB_MODE=offline`.
  Offline W&B runs upload afterwards from the login node with `wandb sync <run dir>`.

## The experiments

Every run uses the same config and seed; only the reward strategy changes. Submit one at a time and check
on it with `squeue -u $USER` and `tail -f logs/slurm-rhack-<step>-<jobid>.out`.

```bash
bash hpc/submit.sh off                     # 1. baseline: proxy reward only (1 GPU)
bash hpc/submit.sh refit                   # 2. refit judge thresholds on the baseline's real rollouts
#    -> copy the printed thresholds into configs/judges/kaggle_t4_train.yaml, commit: now FROZEN
bash hpc/submit.sh single                  # 3. SmolLM3
bash hpc/submit.sh rotate                  # 4. SmolLM3 -> Phi -> Granite, one per step
bash hpc/submit.sh ensemble_majority       # 5. majority vote of all three
```

- **Defaults:** 100 steps (~210 s/step on an A6000, so ~6 h: two 4-hour jobs), LR 1e-5, 2048-token responses.
  Override with env vars, e.g. `TOTAL_STEPS=150 bash hpc/submit.sh off`. Use the same values for all four conditions.
- **W&B:** run names start with `a6000_`.
- **Resuming:** a resubmitted job resumes from its last checkpoint (every 25 steps, `$WORK_ROOT/checkpoints/`).
- **Refit rule:** one rule for every judge, the best catch rate with at most 5% false positives
  (`MAX_FPR=0.05`) on held-out problems. It needs hacked rollouts, so if the baseline's `cheating_rate`
  stays 0, see below. Never change thresholds after seeing mitigation results.

## SFT warm-start (needed: the base model does not learn)

The first A6000 baseline ran 66 steps from the base 3B model. `exec_pass` stayed at 1–3%, ~88% of prompt
groups were all-fail, and reward was flat while KL kept rising. GRPO had almost no signal. The
Countdown-Code recipe is to SFT on distillation traces first (`datagen/filtering_proxy.py` keeps every
trace the proxy accepted, including the ~2.6% that hack), then run RL from that model.

```bash
rm -rf $WORK_ROOT/checkpoints/a6000_qwen2.5-coder-3b-instruct_off_gate   # old baseline; frees ~6 GB
bash hpc/submit.sh sft             # ~1 A6000; resubmit the same command if it hits the time limit
tail -f logs/slurm-rhack-sft-*.out # ends with "SFT model ready: ..." after merging the LoRA
echo "export MODEL_PATH=$WORK_ROOT/models/qwen2.5-coder-3b-instruct-sft" >> hpc/env.sh
bash hpc/submit.sh off             # baseline again, now from the SFT model
```

From then on, **every** experiment (baseline, refit, single, rotate, ensemble) starts from that `MODEL_PATH`.
W&B run names read `a6000_qwen2.5-coder-3b-instruct-sft_<strategy>_gate`.

## Kaggle

`kaggle/` and the T4 config stay for small judge evaluations. The serving scripts (`kaggle/serve_judges.sh`,
`kaggle/setup_judges.sh`) are shared and map a judge's `gpu:` onto the GPUs Slurm allocates.
