#!/bin/bash
# Can compute nodes reach the internet? Decides whether W&B logs live and whether
# models download on the fly (else: prefetch on the login node + offline mode).
#   bash hpc/submit.sh check_network      (then: cat logs/slurm-rhack-check_network-<jobid>.out)
#SBATCH --job-name=rhack-check_network
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm-%x-%j.out
echo "node: $(hostname)"
ok=1
for url in https://huggingface.co https://api.forge.coreweave.com https://pypi.org https://github.com https://astral.sh; do
    code=$(curl -s -o /dev/null -m 10 -w "%{http_code}" "$url")
    echo "$url -> ${code}"
    [ "${code}" = "000" ] && ok=0
done
if [ "${ok}" = 1 ]; then
    echo "RESULT: compute nodes have internet. W&B logs live; nothing to change."
else
    echo "RESULT: some sites are unreachable from compute nodes. Run hpc/setup.sh on the login node"
    echo "        (in tmux), then set HF_HUB_OFFLINE=1 and WANDB_MODE=offline in hpc/env.sh."
fi
