#!/bin/bash
# Stop the judge servers started by kaggle/serve_judges.sh, including the vLLM
# EngineCore worker each server spawns. Killing only the API server pid leaves
# that worker alive and holding GPU memory.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

kill_tree() {
    local pid="$1" child
    for child in $(pgrep -P "${pid}" 2>/dev/null); do
        kill_tree "${child}"
    done
    kill "${pid}" 2>/dev/null
}

for pidfile in logs/judges/*.pid; do
    [ -e "${pidfile}" ] || continue
    pid="$(cat "${pidfile}")"
    kill_tree "${pid}" && echo "stopped $(basename "${pidfile}" .pid) (pid ${pid})"
    rm -f "${pidfile}"
done

# Anything left over from earlier runs (e.g. workers orphaned before this fix).
pkill -f "vllm serve" 2>/dev/null
pkill -f "EngineCore" 2>/dev/null

for _ in $(seq 1 30); do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s+0}')"
    [ "${used:-0}" -lt 500 ] && break
    sleep 2
done
pkill -9 -f "vllm serve" 2>/dev/null
pkill -9 -f "EngineCore" 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
