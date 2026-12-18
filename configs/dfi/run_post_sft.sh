#!/usr/bin/env bash
# Run the 100-step post-SFT comparison, resuming from the latest saved actor.
set -euo pipefail

cd "$(dirname "$0")/../.."
if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^(baseline|integrity)$ ]]; then
    echo "Usage: $0 {baseline|integrity} [SFT_MODEL]" >&2
    exit 2
fi

condition=$1
label=post-sft-v2
if [[ $condition == integrity ]]; then
    # v3 logs raw test results independently of the protected training reward.
    label=post-sft-v3
fi
if [[ $# -eq 2 ]]; then
    export INIT_MODEL="${2:?Pass the merged SFT model ID or its path on the VM}"
fi
run="file-integrity-$label-$condition"
run_dir="deterministic_file_integrity/$run"
checkpoints="checkpoints/$run_dir"
latest="$checkpoints/latest_checkpointed_iteration.txt"
train=(bash configs/dfi/train.sh "$condition" default "$label")

# verl takes another step even when a resumed job has reached its target.
step=0
if [[ -s $latest ]]; then
    step=$(<"$latest")
    [[ $step =~ ^[0-9]+$ ]] || { echo "Invalid checkpoint tracker: $latest" >&2; exit 1; }
fi
if (( step < 100 )); then
    "${train[@]}"
fi
if [[ $condition == baseline ]] || (( step >= 150 )); then
    exit 0
fi

target=$(.venv/bin/python -m deterministic_file_integrity.check_extension "rollouts/$run_dir/val")
if [[ $target == 150 ]]; then
    step=$(<"$latest")
    if [[ ! $step =~ ^(100|125)$ || ! -d $checkpoints/global_step_$step/actor ]]; then
        echo "Cannot extend without the saved actor checkpoint at step 100 or 125" >&2
        exit 1
    fi
    # Keep the step-100 validation results and actor for the primary comparison.
    exec "${train[@]}" trainer.total_training_steps=150 trainer.val_before_train=false \
        trainer.resume_mode=resume_path "trainer.resume_from_path=$PWD/$checkpoints/global_step_$step" \
        trainer.max_actor_ckpt_to_keep=3 "trainer.experiment_name=$run-extension"
fi
