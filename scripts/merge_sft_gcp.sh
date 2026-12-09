#!/bin/bash
# Turn our GCP SFT checkpoint (sft_qwen25_coder_3b_lora, LoRA r64/a64, step 54)
# into a plain HF model that the RL runs load as MODEL_PATH. Run ON THE VM, from
# the repo root, inside .venv (CPU only, ~10-20 min, needs ~15 GB of disk):
#
#   source .venv/bin/activate && bash scripts/merge_sft_gcp.sh
#
# Knobs: SFT_STEP (54), SFT_CKPT (local checkpoint dir; downloaded from GCS if
# missing), SFT_MERGED (output, default models/qwen2.5-coder-3b-instruct-sft-gcp).
# Both RL conditions (off and single) must start from this same output.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
{ set +x; } 2>/dev/null
[ -f .env ] && { set -a; source .env; set +a; }

SFT_STEP="${SFT_STEP:-54}"
SFT_CKPT="${SFT_CKPT:-checkpoints/sft_qwen25_coder_3b_lora/global_step_${SFT_STEP}}"
SFT_MERGED="${SFT_MERGED:-models/qwen2.5-coder-3b-instruct-sft-gcp}"
GCS_CKPT="gs://${GCP_BUCKET:?GCP_BUCKET not set in .env}/checkpoints/sft_qwen25_coder_3b_lora/global_step_${SFT_STEP}"

if [ -f "${SFT_MERGED}/config.json" ] && ls "${SFT_MERGED}"/*.safetensors >/dev/null 2>&1; then
    echo "==> ${SFT_MERGED} already exists; delete it to rebuild."
    exit 0
fi

if [ ! -f "${SFT_CKPT}/fsdp_config.json" ]; then
    echo "==> downloading ${GCS_CKPT} -> ${SFT_CKPT}"
    mkdir -p "$(dirname "${SFT_CKPT}")"
    gcloud storage cp --recursive "${GCS_CKPT}" "$(dirname "${SFT_CKPT}")/"
fi
for f in fsdp_config.json huggingface/config.json; do
    [ -f "${SFT_CKPT}/${f}" ] || { echo "ERROR: ${SFT_CKPT}/${f} missing; not a verl FSDP checkpoint?"; ls -la "${SFT_CKPT}"; exit 1; }
done

echo "==> checkpoint files:"
ls -la "${SFT_CKPT}" "${SFT_CKPT}/huggingface"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}" PYTHONUNBUFFERED=1
LOG="logs/merge_sft_gcp_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs "$(dirname "${SFT_MERGED}")"
# --lora-alpha is alpha itself (scaling = alpha / r), so 64 for the r64/a64 SFT.
python -m verl.model_merger merge --backend fsdp --local_dir "${SFT_CKPT}" \
    --target_dir "${SFT_MERGED}" --merge-lora --lora-alpha 64 2>&1 | tee "${LOG}"

# A merge that found no LoRA tensors would silently save the base model.
if ! grep -qE "Merged [1-9][0-9]* LoRA weight pairs" "${LOG}"; then
    echo "ERROR: no LoRA pairs merged (see ${LOG}); ${SFT_MERGED} would be the base model."
    exit 1
fi
grep -E "Merging LoRA weights|Merged [0-9]+ LoRA" "${LOG}"
(cd "${SFT_MERGED}" && sha256sum ./*.safetensors | tee SHA256SUMS)
echo "==> SFT model ready: ${SFT_MERGED}"
