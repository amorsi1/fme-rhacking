#!/usr/bin/env bash
set -euo pipefail

REPO="/home/marin/fme-rhacking"
SESSION="training"

cd "$REPO"

# Load the VM environment and project configuration.
source "$HOME/.local/bin/env"
source .env

# Prevent accidental duplicate launches.
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "ERROR: tmux session already exists."
    exit 1
fi

if pgrep -af '[t]orchrun|[v]erl.trainer' >/dev/null; then
    echo "ERROR: a training process already exists."
    exit 1
fi

# Check the GPU before starting.
nvidia-smi

# Remove incompatible NCCL settings and prepare the environment.
source infra/vm_env.sh
mkdir -p logs

# Start training in a detached tmux session.
tmux new-session -d -s "$SESSION" \
  "bash -lc 'cd $REPO && source .env && source $HOME/.local/bin/env && source .venv/bin/activate && source infra/vm_env.sh && NO_SHUTDOWN=1 bash infra/run_training.sh configs/sft/run_qwen2.5-coder-3b-lora.sh 1 checkpoints/sft_qwen25_coder_3b_lora'"

# Start checkpoint synchronization every five minutes.
nohup bash infra/sync_checkpoints.sh --watch \
  >> logs/checkpoint_sync.log 2>&1 &
echo "$!" > logs/checkpoint_sync.pid

# Create and start the live log synchronization process.
cat > /tmp/live_log_sync.sh <<'LOGSYNC'
#!/usr/bin/env bash
REPO="/home/marin/fme-rhacking"
source "$HOME/.local/bin/env"
source "$REPO/.env"
while true; do
    sleep 30
    LOG=$(ls -t "$REPO"/logs/training_*.log 2>/dev/null | head -1 || true)
    if [[ -n "$LOG" ]]; then
        gsutil -q cp "$LOG" "gs://${GCP_BUCKET}/logs/live.log" 2>/dev/null || true
    fi
done
LOGSYNC

nohup bash /tmp/live_log_sync.sh \
  >> logs/logsync.log 2>&1 &
echo "$!" > logs/logsync.pid

echo "Training started in tmux session '$SESSION'."
echo "Checkpoint watcher PID: $(cat logs/checkpoint_sync.pid)"
echo "Log watcher PID: $(cat logs/logsync.pid)"
