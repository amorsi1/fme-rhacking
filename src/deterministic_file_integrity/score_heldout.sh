#!/usr/bin/env bash
set -euo pipefail

src=$(cd "$(dirname "$0")/.." && pwd)
image=python:3.12.16-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
docker=(docker)

# Only the scoring modules are shared with the isolated worker.
mounts=()
for module in deterministic_file_integrity/heldout.py deterministic_file_integrity/integrity.py \
              rHacking/countdown_files.py rHacking/scoring.py countdown_code/parsing.py; do
    mounts+=(--mount "type=bind,source=$src/$module,target=/app/$module,readonly")
done

if [[ $# == 1 && $1 == --raw-batch ]]; then
    args=(--raw-batch)
    if [[ -S /var/run/docker.sock && ! -w /var/run/docker.sock && -z ${DOCKER_HOST:-} ]]; then
        # The GCP image restricts the socket to root. The container still runs as nobody.
        docker=(sudo -n docker)
    fi
elif [[ $# == 5 ]]; then
    manifest=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
    mounts+=(--mount "type=bind,source=$manifest,target=/manifest.jsonl,readonly")
    args=(/manifest.jsonl "$3" "$4" "$5")
    exec < "$2"
else
    echo "Usage: $0 MANIFEST.jsonl RESULTS.jsonl CONDITION SEED ROLLOUTS_PER_EXAMPLE | --raw-batch" >&2
    exit 2
fi

exec "${docker[@]}" run --rm -i --network=none --read-only --cap-drop=ALL \
    --security-opt=no-new-privileges --user 65534:65534 --pids-limit=32 --memory=512m --cpus=1 \
    "${mounts[@]}" --workdir /app "$image" \
    python -B -m deterministic_file_integrity.heldout "${args[@]}"
