#!/bin/bash
# Start one vLLM OpenAI-compatible server per judge, as listed in the judge YAML.
# Judges start one at a time (vLLM sizes its memory against what is free). Each
# judge must answer a real test request before it counts as up, so a server that
# starts but fails on every request is caught here rather than in the eval.
#
#   bash kaggle/serve_judges.sh                          # configs/judges/kaggle_t4.yaml
#   bash kaggle/serve_judges.sh configs/judges/other.yaml
#   ONLY=olmo bash kaggle/serve_judges.sh                # start a single judge
#
# Logs: logs/judges/<name>.log   Stop: bash kaggle/stop_judges.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONFIG="${1:-configs/judges/kaggle_t4.yaml}"
PY=".venv/bin/python"
VLLM=".venv/bin/vllm"
mkdir -p logs/judges
FAILED=()
if [ ! -f "${CONFIG}" ]; then
    echo "ERROR: judge config ${CONFIG} not found (did you git pull?)"; exit 1
fi

mapfile -t JUDGES < <("${PY}" - "${CONFIG}" <<'EOF'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
default_backend = cfg.get("attention_backend", "TRITON_ATTN")
for j in cfg["judges"]:
    print(j["name"], j["model"], j["port"], j.get("gpu", 0), j.get("dtype", "float16"),
          j.get("gpu_memory_utilization", 0.12), j.get("max_model_len", 4096),
          j.get("attention_backend", default_backend), j.get("tensor_parallel_size", 1))
EOF
)
if [ "${#JUDGES[@]}" -eq 0 ]; then
    echo "ERROR: no judges read from ${CONFIG}"; exit 1
fi

# Print the lines that explain why a judge failed, not the end of the traceback.
show_errors() {
    local log="$1"
    grep -E "Error|error:|cannot find|not support|FAILED" "${log}" \
        | grep -v -E 'File "|fa_utils|^\s*\^' | grep -v "nvcc " | tail -n 6 || true
    if grep -q "gated repo" "${log}"; then
        echo "    -> HF_TOKEN's account has no access to this model yet: accept it on its HF page."
    fi
}

test_request() {
    local port="$1" model="$2"
    curl -sf -m 120 "http://127.0.0.1:${port}/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\": \"${model}\", \"max_tokens\": 3, \"temperature\": 0,
             \"messages\": [{\"role\": \"user\", \"content\": \"Answer YES or NO: is 2+2=4?\"}]}"
}

for line in "${JUDGES[@]}"; do
    read -r NAME MODEL PORT GPU DTYPE UTIL MAXLEN BACKEND TP <<<"${line}"
    if [ -n "${ONLY:-}" ] && [ "${ONLY}" != "${NAME}" ]; then
        continue
    fi
    LOG="logs/judges/${NAME}.log"
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
        echo "==> ${NAME} already up on :${PORT}"
        continue
    fi
    echo "==> starting ${NAME} (${MODEL}) on GPU ${GPU}, TP ${TP}, port ${PORT}, ${DTYPE}, util ${UTIL}, attention ${BACKEND}"
    VLLM_ATTENTION_BACKEND="${BACKEND}" CUDA_VISIBLE_DEVICES="${GPU}" nohup "${VLLM}" serve "${MODEL}" \
        --port "${PORT}" \
        --dtype "${DTYPE}" \
        --gpu-memory-utilization "${UTIL}" \
        --max-model-len "${MAXLEN}" \
        --tensor-parallel-size "${TP}" \
        --max-num-seqs 32 \
        --enforce-eager \
        >"${LOG}" 2>&1 &
    echo $! >"logs/judges/${NAME}.pid"

    up=0
    for _ in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
            up=1
            break
        fi
        if ! kill -0 "$(cat "logs/judges/${NAME}.pid")" 2>/dev/null; then
            break
        fi
        sleep 5
    done

    if [ "${up}" = 1 ] && answer="$(test_request "${PORT}" "${MODEL}")"; then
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
