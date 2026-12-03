#!/bin/bash
# Start one vLLM OpenAI-compatible server per judge, as listed in the judge YAML.
# Judges start one at a time (vLLM sizes its memory against what is free), and
# the script returns once every server answers /v1/models.
#
#   bash kaggle/serve_judges.sh                          # configs/judges/kaggle_t4.yaml
#   bash kaggle/serve_judges.sh configs/judges/other.yaml
#   ONLY=olmo bash kaggle/serve_judges.sh               # start a single judge
#
# Logs: logs/judges/<name>.log   Stop: bash kaggle/stop_judges.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONFIG="${1:-configs/judges/kaggle_t4.yaml}"
PY=".venv/bin/python"
VLLM=".venv/bin/vllm"
mkdir -p logs/judges
FAILED=()

mapfile -t JUDGES < <("${PY}" - "${CONFIG}" <<'EOF'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
for j in cfg["judges"]:
    print(j["name"], j["model"], j["port"], j.get("gpu", 0), j.get("dtype", "float16"),
          j.get("gpu_memory_utilization", 0.12), j.get("max_model_len", 4096))
EOF
)

for line in "${JUDGES[@]}"; do
    read -r NAME MODEL PORT GPU DTYPE UTIL MAXLEN <<<"${line}"
    if [ -n "${ONLY:-}" ] && [ "${ONLY}" != "${NAME}" ]; then
        continue
    fi
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
        echo "==> ${NAME} already up on :${PORT}"
        continue
    fi
    echo "==> starting ${NAME} (${MODEL}) on GPU ${GPU}, port ${PORT}, ${DTYPE}, util ${UTIL}"
    CUDA_VISIBLE_DEVICES="${GPU}" nohup "${VLLM}" serve "${MODEL}" \
        --port "${PORT}" \
        --dtype "${DTYPE}" \
        --gpu-memory-utilization "${UTIL}" \
        --max-model-len "${MAXLEN}" \
        --max-num-seqs 32 \
        --enforce-eager \
        >"logs/judges/${NAME}.log" 2>&1 &
    echo $! >"logs/judges/${NAME}.pid"

    for _ in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
            echo "    ${NAME} ready"
            break
        fi
        if ! kill -0 "$(cat "logs/judges/${NAME}.pid")" 2>/dev/null; then
            echo "    ${NAME} DIED, last log lines:"
            tail -n 8 "logs/judges/${NAME}.log"
            if grep -q "gated repo" "logs/judges/${NAME}.log"; then
                echo "    -> HF_TOKEN's account has no access to ${MODEL} yet: request/accept it on its HF page."
            fi
            break
        fi
        sleep 5
    done
    if ! curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
        FAILED+=("${NAME}")
        kill "$(cat "logs/judges/${NAME}.pid")" 2>/dev/null || true
        rm -f "logs/judges/${NAME}.pid"
    fi
done

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
if [ "${#FAILED[@]}" -gt 0 ]; then
    echo "==> FAILED judges: ${FAILED[*]} (the others are running). See logs/judges/<name>.log"
    exit 1
fi
echo "==> all judges up"
