# FME-rHacking reliability patch — no local rsync required

This patch removes the **local `rsync` executable** dependency from Windows/Git Bash.

> **Now opt-in.** These paths are no longer the defaults. `sync.sh` and
> `fetch.sh` use rsync and switch to the tar / `gcloud compute scp` path
> automatically when no local `rsync` exists (or with `SYNC_METHOD=tar`).
> Marker-based archival is `train.sh --strict-archive` / `launch_remote.sh`, and
> the L4 SFT settings live in `configs/sft/run_qwen2.5-coder-3b-lora-l4-marin.sh`.
> The "Apply" steps below are historical: the patch is already in the repo.

## What changes

- `infra/sync.sh`: creates a tar.gz source archive, transfers it with `gcloud compute scp --tunnel-through-iap`, then extracts it on the VM.
- `infra/fetch.sh`: fetches VM directories with `gcloud compute scp`; GCS transfers use `gcloud storage rsync`.
- `infra/sync_checkpoints.sh` and `infra/post_training.sh`: use `gcloud storage rsync` for GCS synchronization.
- `configs/sft/run_qwen2.5-coder-3b-lora.sh`: uses filtered train/test data, a 2048-token sequence limit, micro-batch size 1, LoRA rank/alpha 64, one epoch, and checkpoint saving every 10 steps. These settings were adapted for the L4 GPU.

The existing reliability behavior is retained: checkpoint watcher every 5 minutes, completion markers for uploaded checkpoints, and final archival after training exits.

## Apply

From the repository root in Git Bash:

```bash
unzip -o /path/to/fme-rhacking-no-rsync-patch.zip -d .
```

Review before syncing:

```bash
git diff -- infra/sync.sh infra/fetch.sh infra/train.sh infra/run_training.sh infra/post_training.sh infra/sync_checkpoints.sh configs/sft/run_qwen2.5-coder-3b-lora.sh
```

Then sync code to the VM:

```bash
bash infra/sync.sh
```

This only transfers code and runs `uv sync --extra gpu`. **It does not launch training.**

## Notes

- `gcloud`, `gcloud compute scp`, and IAP access must already work from Git Bash.
- The VM must have `gcloud storage` available and authenticated for the configured bucket.
- No `rsync` package, MSYS2, or WSL is required locally.
- `gcloud storage rsync` is Google's Cloud Storage sync command; it is not the missing Unix `rsync` executable.
