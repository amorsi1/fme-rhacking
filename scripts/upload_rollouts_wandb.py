"""Upload a run's saved rollouts (verl's rollout_data_dir: one JSONL per step, with
every prompt, response, reward and reward-manager field) to W&B as an artifact.

Called by hpc/job.sbatch when training ends; safe to rerun (each upload is a new
artifact version). Uses WANDB_* from the environment.

    python scripts/upload_rollouts_wandb.py <rollout dir> <experiment name>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    rollout_dir, experiment = Path(sys.argv[1]), sys.argv[2]
    files = sorted(rollout_dir.rglob("*.jsonl")) if rollout_dir.is_dir() else []
    if not files:
        print(f"no rollouts under {rollout_dir}; nothing to upload")
        return
    import wandb

    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", "verl_reasoning_safety"),
        entity=os.environ.get("WANDB_ENTITY") or None,
        name=f"{experiment}-rollouts",
        job_type="upload-rollouts",
        group=experiment,
    )
    art = wandb.Artifact(name=f"{experiment}-rollouts", type="rollouts",
                         metadata={"experiment": experiment, "files": len(files)})
    art.add_dir(str(rollout_dir))
    run.log_artifact(art)
    run.finish()
    print(f"uploaded {len(files)} rollout files from {rollout_dir} as artifact {experiment}-rollouts")


if __name__ == "__main__":
    main()
