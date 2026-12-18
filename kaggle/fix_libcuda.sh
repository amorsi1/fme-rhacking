#!/bin/bash
# FlashInfer (used by vLLM on some paths) JIT-compiles kernels and links them
# with `-lcuda -L/usr/local/cuda/lib64/stubs`. Kaggle ships the driver as
# libcuda.so.1 only, with no libcuda.so for the linker to find, so the build
# dies with `ld: cannot find -lcuda`. Point the stub path at the real driver.
# Idempotent; called by kaggle/setup.sh.
set -uo pipefail  # never fatal: setup.sh must carry on if this can't be fixed
STUBS=/usr/local/cuda/lib64/stubs
if [ -e "${STUBS}/libcuda.so" ]; then
    echo "libcuda: ${STUBS}/libcuda.so already present"
    exit 0
fi
LIBCUDA="$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 /{print $NF; exit}')"
if [ -z "${LIBCUDA}" ]; then
    LIBCUDA="$(find / -name 'libcuda.so.1' -not -path '*/proc/*' 2>/dev/null | head -n 1 || true)"
fi
if [ -z "${LIBCUDA}" ]; then
    echo "libcuda: libcuda.so.1 not found; FlashInfer JIT will fail (Triton attention is unaffected)"
    exit 0
fi
if mkdir -p "${STUBS}" 2>/dev/null && ln -sf "${LIBCUDA}" "${STUBS}/libcuda.so" 2>/dev/null; then
    echo "libcuda: linked ${STUBS}/libcuda.so -> ${LIBCUDA}"
else
    echo "libcuda: ${STUBS} is read-only here; skipped (harmless with TRITON_ATTN / FLEX_ATTENTION)"
fi
exit 0
