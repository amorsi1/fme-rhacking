#!/bin/bash
# hpc/setup.sh as a Slurm job (needs internet on compute nodes; check with
# `bash hpc/submit.sh check_network` first, else run hpc/setup.sh on the login node in tmux).
#   bash hpc/submit.sh setup
#SBATCH --job-name=rhack-setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
bash hpc/setup.sh
