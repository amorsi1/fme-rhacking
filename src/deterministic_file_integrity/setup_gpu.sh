#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "Run this on the Linux x86_64 GPU VM." >&2
    exit 1
fi

cd "$(dirname "$0")/../.."
uv sync --extra gpu
source infra/vm_env.sh

.venv/bin/python - <<'PY'
from importlib.metadata import version

import torch
from flash_attn.bert_padding import unpad_input
from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance
from verl.workers.fsdp_workers import ActorRolloutRefWorker
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout
from deterministic_file_integrity.rollout_config import SeededRolloutConfig

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot see a CUDA GPU. Check nvidia-smi on the VM.")
print(f"GPU preflight passed: vLLM {version('vllm')}, torch {torch.__version__}, {torch.cuda.get_device_name()}")
PY
