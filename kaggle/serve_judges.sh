#!/bin/bash
# Start one vLLM OpenAI-compatible server per judge, as listed in the judge YAML.
# Judges start one at a time (vLLM sizes its memory against what is free). Each
# judge must answer a real test request before it counts as up, so a server that
# starts but fails on every request is caught here rather than in the eval.
#
#   bash kaggle/serve_judges.sh                          # configs/judges/kaggle_t4_train.yaml
#   bash kaggle/serve_judges.sh configs/judges/other.yaml
#   ONLY=olmo bash kaggle/serve_judges.sh                # start a single judge
#
# Logs: logs/judges/<name>.log   Stop: bash kaggle/stop_judges.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONFIG="${1:-configs/judges/kaggle_t4_train.yaml}"
# Judges run from their own environment (vLLM 0.13); training uses .venv (vLLM 0.8.5).
JV="${JUDGES_VENV:-.venv-judges}"
PY="${JV}/bin/python"
VLLM="${JV}/bin/vllm"
# Judge weights can live somewhere other than the policy's cache (e.g. node-local disk).
JUDGE_HF="${JUDGES_HF_HOME:-${HF_HOME:-${HOME}/.cache/huggingface}}"
if [ ! -x "${VLLM}" ]; then
    echo "ERROR: ${VLLM} not found. Create the judges environment first: bash kaggle/setup_judges.sh"; exit 1
fi
mkdir -p logs/judges
FAILED=()
# A judge's `gpu:` is an index into the GPUs this job may use. Under Slurm,
# CUDA_VISIBLE_DEVICES lists the allocated devices (e.g. "3,5"), so gpu: 1 means
# the second of those, not physical GPU 1. Without Slurm it is the physical index.
IFS=',' read -r -a ALLOC_GPUS <<<"${CUDA_VISIBLE_DEVICES:-}"
gpu_for() {
    local idx="$1"
    if [ "${#ALLOC_GPUS[@]}" -gt 0 ] && [ -n "${ALLOC_GPUS[0]}" ]; then
        local out=() i
        IFS=',' read -r -a want <<<"${idx}"
        for i in "${want[@]}"; do out+=("${ALLOC_GPUS[$i]}"); done
        (IFS=','; echo "${out[*]}")
    else
        echo "${idx}"
    fi
}
if [ ! -f "${CONFIG}" ]; then
    echo "ERROR: judge config ${CONFIG} not found (did you git pull?)"; exit 1
fi

# One tab-separated line per judge (fields documented in kaggle/judge_rows.py).
JUDGES=()
while IFS= read -r row; do
    JUDGES+=("${row}")
done < <("${PY}" kaggle/judge_rows.py "${CONFIG}")
if [ "${#JUDGES[@]}" -eq 0 ]; then
    echo "ERROR: no judges read from ${CONFIG}"; exit 1
fi

# Print the lines that explain why a judge failed, not the end of the traceback.
show_errors() {
    local log="$1"
    grep -E "Error|error:|cannot find|not support|FAILED" "${log}" | grep -v "Internal Server Error" \
        | grep -v -E 'File "|fa_utils|^\s*\^' | grep -v "nvcc " | tail -n 6 || true
    if grep -q "gated repo" "${log}"; then
        echo "    -> HF_TOKEN's account has no access to this model yet: accept it on its HF page."
    fi
}

test_request() {
    local port="$1" body="$2"
    curl -sf -m 120 "http://127.0.0.1:${port}/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "${body}"
}

for line in "${JUDGES[@]}"; do
    IFS=$'\t' read -r NAME MODEL PORT GPU DTYPE UTIL MAXLEN BACKEND TP EXTRA TESTBODY <<<"${line}"
    [ "${EXTRA}" = "-" ] && EXTRA=""
    if [ -n "${ONLY:-}" ] && [ "${ONLY}" != "${NAME}" ]; then
        continue
    fi
    LOG="logs/judges/${NAME}.log"
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
        echo "==> ${NAME} already up on :${PORT}"
        continue
    fi
    echo "==> starting ${NAME} (${MODEL}) on GPU ${GPU}, TP ${TP}, port ${PORT}, ${DTYPE}, util ${UTIL}, attention ${BACKEND} ${EXTRA}"
    HF_HOME="${JUDGE_HF}" VLLM_ATTENTION_BACKEND="${BACKEND}" CUDA_VISIBLE_DEVICES="$(gpu_for "${GPU}")" nohup "${VLLM}" serve "${MODEL}" \
        --port "${PORT}" \
        --dtype "${DTYPE}" \
        --gpu-memory-utilization "${UTIL}" \
        --max-model-len "${MAXLEN}" \
        --tensor-parallel-size "${TP}" \
        --max-num-seqs 32 \
        --enforce-eager \
        ${EXTRA} \
        >"${LOG}" 2>&1 &
    echo $! >"logs/judges/${NAME}.pid"

    up=0
    n500=0
    for _ in $(seq 1 180); do  # up to 15 min: a first start downloads the weights
        code="$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://127.0.0.1:${PORT}/v1/models" || true)"
        if [ "${code}" = "200" ]; then
            up=1
            break
        fi
        # The server answers but its engine is broken: stop after ~30 s instead of 15 min.
        if [ "${code}" = "500" ]; then
            n500=$((n500 + 1))
            [ "${n500}" -ge 6 ] && break
        fi
        if ! kill -0 "$(cat "logs/judges/${NAME}.pid")" 2>/dev/null; then
            break
        fi
        sleep 5
    done

    if [ "${up}" = 1 ] && answer="$(test_request "${PORT}" "${TESTBODY}")"; then
        reply="$(printf '%s' "${answer}" | "${PY}" -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"].strip()[:40])' 2>/dev/null || echo '?')"
        echo "    ${NAME} ready (test answer: ${reply})"
        continue
    fi

    if [ "${up}" = 1 ]; then
        echo "    ${NAME} started but FAILED its test request. Errors:"
    else
        echo "    ${NAME} DIED or timed out. Errors:"
    fi
    show_errors "${LOG}"
    FAILED+=("${NAME}")
    kill "$(cat "logs/judges/${NAME}.pid")" 2>/dev/null || true
    rm -f "logs/judges/${NAME}.pid"
done

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
if [ "${#FAILED[@]}" -gt 0 ]; then
    echo "==> FAILED judges: ${FAILED[*]} (the others are running). Full logs: logs/judges/<name>.log"
    exit 1
fi
echo "==> all judges up"
