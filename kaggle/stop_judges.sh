#!/bin/bash
# Stop the judge servers started by kaggle/serve_judges.sh.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for pidfile in logs/judges/*.pid; do
    [ -e "${pidfile}" ] || continue
    pid="$(cat "${pidfile}")"
    if kill "${pid}" 2>/dev/null; then
        echo "stopped $(basename "${pidfile}" .pid) (pid ${pid})"
    fi
    rm -f "${pidfile}"
done
