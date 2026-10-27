#!/bin/bash
# Usage (from your own machine): append.sh <user@host> <ssh-port> [--backlog] "<command line>"
# Adds one line to the local record of the box's queue (or its backlog, which the runner uses only
# when the queue is empty) and pushes both files with push_queue.sh.
set -euo pipefail

target=$1; port=$2; shift 2
file=queue.txt
if [ "${1:-}" = "--backlog" ]; then file=backlog.txt; shift; fi
line=$1
case "$line" in *$'\n'*) echo "one line only" >&2; exit 2 ;; esac
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCAL_QUEUE="${LOCAL_QUEUE:-${DATA_ROOT:-$ROOT}/.cache/cloud-queue}"

mkdir -p "$LOCAL_QUEUE"
printf '%s\n' "$line" >> "$LOCAL_QUEUE/$file"
bash "$ROOT/ops/cloud/push_queue.sh" "$target" "$port"
