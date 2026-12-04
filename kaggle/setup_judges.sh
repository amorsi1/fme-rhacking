#!/bin/bash
# Separate environment for the judge servers: .venv-judges
#
# Training needs vLLM 0.8.5 (the verl fork imports `CompilationLevel`, gone in
# later vLLM). The judges were validated on vLLM 0.13: SmolLM3 is not supported
# by 0.8.5, and 4-bit loading and the T4 attention fallbacks differ. The judges
# are separate HTTP servers, so they run from their own environment and the
# measured judge accuracy stays valid. Needed only for judge runs, not the baseline.
#
#   bash kaggle/setup_judges.sh        # ~5-10 min
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v uv >/dev/null 2>&1; then
    pip install -q uv
fi
if [ ! -x .venv-judges/bin/python ]; then
    uv venv .venv-judges --python 3.12
fi
# vllm 0.13 brings torch 2.9 and numba 0.61, which itself caps numpy below 2.3
# (no override here, so pip-style resolution keeps that cap).
uv pip install --python .venv-judges/bin/python \
    "vllm==0.13.0" "bitsandbytes==0.50.2" "numpy>=2.0,<2.3" pyyaml

bash kaggle/fix_libcuda.sh
.venv-judges/bin/python -c "import vllm, numpy, bitsandbytes; print('judges env: vllm', vllm.__version__, '| numpy', numpy.__version__, '| bitsandbytes', bitsandbytes.__version__)"
echo "==> judges env ready (.venv-judges)"
