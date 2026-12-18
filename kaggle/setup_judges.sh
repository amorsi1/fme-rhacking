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
#   JUDGES_VENV=/local/disk/venv-judges bash kaggle/setup_judges.sh   # elsewhere
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v uv >/dev/null 2>&1; then
    pip install -q uv
fi
JV="${JUDGES_VENV:-.venv-judges}"
if [ ! -x "${JV}/bin/python" ]; then
    uv venv "${JV}" --python 3.12
fi
# Pinned to the exact environment the judges were validated in
# (kaggle/judges-constraints.txt): an unpinned install pulls newer web/logging
# dependencies that break vLLM 0.13's API server (HTTP 500 on every request).
uv pip install --python "${JV}/bin/python" --constraints kaggle/judges-constraints.txt \
    "vllm==0.13.0" "bitsandbytes==0.50.2" "numpy>=2.0,<2.3" pyyaml

bash kaggle/fix_libcuda.sh
"${JV}/bin/python" -c "import vllm, numpy, bitsandbytes; print('judges env: vllm', vllm.__version__, '| numpy', numpy.__version__, '| bitsandbytes', bitsandbytes.__version__)"
echo "==> judges env ready (${JV})"
