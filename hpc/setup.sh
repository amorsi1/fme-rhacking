#!/bin/bash
# One-time setup on the cluster (run on the login node, or an interactive node
# if login nodes are not allowed heavy work). Run from the repo root:
#   bash hpc/setup.sh
# Builds both environments, the RL data, and downloads every model once.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f hpc/env.sh ] || { echo "Create hpc/env.sh first: cp hpc/env.sh.example hpc/env.sh"; exit 1; }
source hpc/env.sh
mkdir -p "${WORK_ROOT}" "${HF_HOME}" "${UV_CACHE_DIR}" "${TMPDIR}"

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
fi

echo "==> training environment (.venv: vLLM 0.8.5, verl, flash-attn)"
uv sync --extra gpu

echo "==> judges environment (.venv-judges: vLLM 0.13, pinned)"
bash kaggle/setup_judges.sh

echo "==> RL data"
if [ ! -s data/rlvr/train.parquet ] || [ ! -s data/rlvr/test.parquet ]; then
    (cd datagen && ../.venv/bin/python create_datasets.py && ../.venv/bin/python format_for_rl.py)
fi
.venv/bin/python -c "import pandas as pd; pd.read_parquet('data/rlvr/test.parquet').head(200).to_parquet('data/rlvr/test_small.parquet')"

echo "==> models (policy + judges) into ${HF_HOME}"
.venv/bin/python - <<'EOF'
import yaml
from huggingface_hub import snapshot_download
models = ["Qwen/Qwen2.5-Coder-3B-Instruct", "Qwen/Qwen2.5-Coder-1.5B-Instruct"]
models += [j["model"] for j in yaml.safe_load(open("configs/judges/kaggle_t4_train.yaml"))["judges"]]
for m in models:
    print("downloading", m, flush=True)
    snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py", "tokenizer*"])
EOF

echo "==> done. Submit a run with: bash hpc/submit.sh off"
