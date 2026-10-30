#!/bin/bash
# Usage (on the box, or through ssh): status.sh
# One screen of what the queue is doing: recent results, lines left, running jobs, GPU use.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QUEUE_DIR="${QUEUE_DIR:-$ROOT/.cache/queue}"
cd "$QUEUE_DIR" 2>/dev/null || { echo "no queue folder at $QUEUE_DIR"; exit 1; }
touch status.txt
echo "== code on this box: $(cat "$ROOT/.cache/synced-commit.txt" 2>/dev/null || echo unknown)"
echo "== last status lines"
tail -n 6 status.txt | cut -c1-260
queued=$(( $(wc -l < queue.txt) - $(cat taken.txt 2>/dev/null || echo 0) ))
backlog=$(( $(wc -l < backlog.txt) - $(cat backlog_taken.txt 2>/dev/null || echo 0) ))
echo "== lines left: queue $queued, backlog $backlog"
echo "== running: $(grep -c '^START' status.txt) started, $(grep -c '^DONE' status.txt) done, $(grep -c '^FAILED' status.txt) failed"
if command -v pgrep >/dev/null; then echo "== runner: $(pgrep -fc 'ops/cloud/queue.sh' || true) process(es)"; fi
df -h "$ROOT" | tail -1 | awk '{print "== disk: " $3 " used of " $2 " (" $5 ")"}'
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
