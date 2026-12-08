#!/bin/bash
# One-time setup on a Kaggle "GPU T4 x2" notebook (internet ON). Run from anywhere:
#   bash kaggle/setup.sh
# Installs uv + the GPU environment, builds the RL data, and checks the GPUs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO="$(pwd)"

if ! command -v uv >/dev/null 2>&1; then
    pip install -q uv
fi

echo "==> uv sync --extra gpu (first run downloads torch/vllm/verl, ~10 min)"
uv sync --extra gpu
PY="${REPO}/.venv/bin/python"

echo "==> RL data"
if [ ! -s data/rlvr/train.parquet ] || [ ! -s data/rlvr/test.parquet ]; then
    (cd datagen && "${PY}" create_datasets.py && "${PY}" format_for_rl.py)
fi
# A 200-prompt validation set keeps each validation pass to minutes on T4s.
"${PY}" - <<'EOF'
import pandas as pd
df = pd.read_parquet("data/rlvr/test.parquet")
df.head(200).to_parquet("data/rlvr/test_small.parquet")
print(f"train/test/test_small ready ({len(df)} test rows, 200 in test_small)")
EOF

echo "==> libcuda for FlashInfer JIT"
bash kaggle/fix_libcuda.sh

echo "==> GPUs"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
"${PY}" - <<'EOF'
import torch, vllm, verl, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus", torch.cuda.device_count())
print("vllm", vllm.__version__, "| verl", getattr(verl, "__version__", "?"), "| transformers", transformers.__version__)
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), "capability", torch.cuda.get_device_capability(i))
EOF

if [ -z "${HF_TOKEN:-}" ]; then
    echo "WARNING: HF_TOKEN is not set; Gemma-3 is gated and will fail to download."
fi
if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "WARNING: WANDB_API_KEY is not set; training will fail at wandb.init."
fi
echo "==> setup done"
