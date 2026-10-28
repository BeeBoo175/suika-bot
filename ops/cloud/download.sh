#!/bin/bash
# Usage (from your own machine): download.sh <user@host> <ssh-port> <job-name> [job-name ...]
# Brings the results of finished jobs home: the run folders (networks, checkpoints, tests, logs)
# and the per-seed dev evaluation files. A run folder is marked downloaded on the box only after
# the transfer succeeded, which is what lets prune.sh delete its checkpoints.
# DEST is the folder on the box (default /workspace/suika).
set -euo pipefail

target=$1; port=$2; shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${DEST:-/workspace/suika}"
SSH=(ssh -p "$port" -o StrictHostKeyChecking=accept-new "$target")

patterns=()
for job in "$@"; do
  patterns+=(".cache/runs/$job-*" ".cache/replay/$job-*")
done
mkdir -p "$ROOT/.cache"
"${SSH[@]}" "cd '$DEST' && tar -c ${patterns[*]}" | tar -x -C "$ROOT"
for job in "$@"; do
  "${SSH[@]}" "cd '$DEST' && for run in .cache/runs/$job-*/; do date -u +%FT%TZ > \"\${run}downloaded.txt\"; done"
done
echo "downloaded ${*} into $ROOT/.cache and marked the runs on the box"
