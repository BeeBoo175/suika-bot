#!/bin/bash
# Usage (from your own machine): download.sh <user@host> <ssh-port> <job-name> [job-name ...]
# Brings the results of finished jobs home: the run folders (networks, checkpoints, tests, logs),
# the imitation network and the evaluation files. A job name is a run name such as avg-r200-g4-s0,
# or up-s0 for the shared stages. A run folder is marked downloaded on the box only after the
# transfer succeeded, which is what lets prune.sh delete its checkpoints.
# DEST is the folder on the box (default /workspace/suika).
set -euo pipefail

target=$1; port=$2; shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${DEST:-/workspace/suika}"
SSH=(ssh -p "$port" -o StrictHostKeyChecking=accept-new "$target")

patterns=()
for job in "$@"; do
  patterns+=(".cache/runs/$job-*" ".cache/replay/$job-*" ".cache/models/$job-*")
done
mkdir -p "$ROOT/.cache"
# A job has files in only some of these places, so the box drops the patterns that match nothing.
"${SSH[@]}" "cd '$DEST' && shopt -s nullglob && files=(${patterns[*]}) &&
  [ \${#files[@]} -gt 0 ] && tar -c \"\${files[@]}\"" | tar -x -C "$ROOT"
for job in "$@"; do
  "${SSH[@]}" "cd '$DEST' && shopt -s nullglob && for run in .cache/runs/$job-*/; do date -u +%FT%TZ > \"\${run}downloaded.txt\"; done"
done
echo "downloaded ${*} into $ROOT/.cache and marked the runs on the box"
