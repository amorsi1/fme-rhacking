## Launching SFT training (Marin's L4 recipe)

This is Marin's L4 recipe (`configs/sft/run_qwen2.5-coder-3b-lora-l4-marin.sh`);
the project default is `configs/sft/run_qwen2.5-coder-3b-lora.sh`. From Git Bash
on Windows, where `train.sh`'s heredoc never reaches the VM, use
`infra/launch_remote.sh` instead (see `docs/single_judge_gcp_l4.md`).

Run these commands from your **local development machine** (Git Bash on Windows),
not from an interactive SSH session on the VM:

```bash
bash infra/sync.sh
bash infra/train.sh --strict-archive configs/sft/run_qwen2.5-coder-3b-lora-l4-marin.sh \
  1 checkpoints/sft_qwen25_coder_3b_lora_l4_marin
```

The SFT script saves a VERL checkpoint every 10 training steps. With
`--strict-archive`, the VM-side checkpoint watcher uploads stable checkpoints to GCS every 5 minutes. A
completion marker is written only after each checkpoint upload succeeds.

`infra/train.sh` launches the job in tmux, so closing SSH does not terminate
training. The local fetch watcher runs on the machine that launched `train.sh`.
