#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

# Existing jobs passed a condition to this script to request a full run.
if (( $# )); then
    exec bash configs/dfi/run_post_sft.sh "$@"
fi

exec bash configs/dfi/train.sh integrity default post-sft-pilot \
    trainer.total_training_steps=10 trainer.resume_mode=disable trainer.save_freq=-1
