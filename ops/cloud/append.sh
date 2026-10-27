#!/bin/bash
# Usage (from your own machine): append.sh <user@host> <ssh-port> [--backlog] "<command line>"
# Adds one line to the box's queue (or to its backlog, which is used only when the queue is empty).
# The line goes through ssh's standard input, so no quoting survives except your own.
set -euo pipefail

target=$1; port=$2; shift 2
file=queue.txt
if [ "${1:-}" = "--backlog" ]; then file=backlog.txt; shift; fi
line=$1
case "$line" in *$'\n'*) echo "one line only" >&2; exit 2 ;; esac
DEST="${DEST:-/workspace/suika}"
printf '%s\n' "$line" | ssh -p "$port" -o StrictHostKeyChecking=accept-new "$target" \
  "cat >> '$DEST/.cache/queue/$file'"
echo "appended to $file on $target"
