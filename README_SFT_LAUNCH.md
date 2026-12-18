## Launching SFT training

Run these commands from your **local development machine** (Git Bash on Windows),
not from an interactive SSH session on the VM:

```bash
bash infra/sync.sh
bash infra/train.sh configs/sft/run_qwen2.5-coder-3b-lora.sh \
  1 checkpoints/sft_qwen25_coder_3b_lora
```

The SFT script saves a VERL checkpoint every 10 training steps. The VM-side
checkpoint watcher uploads stable checkpoints to GCS every 5 minutes. A
completion marker is written only after each checkpoint upload succeeds.

`infra/train.sh` launches the job in tmux, so closing SSH does not terminate
training. The local fetch watcher runs on the machine that launched `train.sh`.
