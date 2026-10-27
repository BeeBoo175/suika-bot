#!/bin/bash
# Usage (from your own machine): download.sh <user@host> <ssh-port> <job-name> [job-name ...]
# Brings the results of finished jobs home: the run folders (networks, checkpoints, tests, logs)
# and the per-seed dev evaluation files. DEST is the folder on the box (default /workspace/suika).
set -euo pipefail

target=$1; port=$2; shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${DEST:-/workspace/suika}"

patterns=()
for job in "$@"; do
  patterns+=(".cache/runs/$job-*" ".cache/replay/$job-*")
done
mkdir -p "$ROOT/.cache"
ssh -p "$port" -o StrictHostKeyChecking=accept-new "$target" \
  "cd '$DEST' && tar -c ${patterns[*]}" | tar -x -C "$ROOT"
echo "downloaded ${*} into $ROOT/.cache"
