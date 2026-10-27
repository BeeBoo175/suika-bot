#!/bin/bash
# Usage (from your own machine): push_queue.sh <user@host> <ssh-port>
# Makes the box's queue.txt and backlog.txt equal to the local copies in LOCAL_QUEUE (default
# .cache/cloud-queue), replacing each file in one atomic step. The local copies are the record:
# edit lines the runner has not handed out yet (add, change, or comment out) and push again.
# It refuses when the lines the runner has already handed out differ from the local copy, because
# the runner counts lines and would otherwise start the wrong ones.
set -euo pipefail

target=$1; port=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCAL_QUEUE="${LOCAL_QUEUE:-${DATA_ROOT:-$ROOT}/.cache/cloud-queue}"
DEST="${DEST:-/workspace/suika}"
REMOTE_QUEUE="$DEST/.cache/queue"
SSH=(ssh -p "$port" -o StrictHostKeyChecking=accept-new "$target")

mkdir -p "$LOCAL_QUEUE"
touch "$LOCAL_QUEUE/queue.txt" "$LOCAL_QUEUE/backlog.txt"
"${SSH[@]}" "mkdir -p '$REMOTE_QUEUE/logs' && touch '$REMOTE_QUEUE/queue.txt' '$REMOTE_QUEUE/backlog.txt'"

push_file() {
  local file=$1 counter=$2 taken local_head remote_head
  taken=$("${SSH[@]}" "cat '$REMOTE_QUEUE/$counter' 2>/dev/null || echo 0")
  if [ "$(wc -l < "$LOCAL_QUEUE/$file")" -lt "$taken" ]; then
    echo "$file: the runner has handed out $taken lines but the local copy is shorter" >&2
    return 1
  fi
  local_head=$(head -n "$taken" "$LOCAL_QUEUE/$file" | md5sum | cut -d' ' -f1)
  remote_head=$("${SSH[@]}" "head -n $taken '$REMOTE_QUEUE/$file' | md5sum | cut -d' ' -f1")
  if [ "$local_head" != "$remote_head" ]; then
    echo "$file: the first $taken lines (already handed out) differ from the box's; fix the local copy" >&2
    return 1
  fi
  "${SSH[@]}" "cat > '$REMOTE_QUEUE/$file.new' && mv '$REMOTE_QUEUE/$file.new' '$REMOTE_QUEUE/$file'" \
    < "$LOCAL_QUEUE/$file"
  echo "$file: pushed $(wc -l < "$LOCAL_QUEUE/$file") lines ($taken already handed out)"
}

push_file queue.txt taken.txt
push_file backlog.txt backlog_taken.txt
