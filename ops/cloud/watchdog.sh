#!/bin/bash
# Usage (on the box): watchdog.sh   (normally started by start_queue.sh)
# Keeps the queue runner alive: every minute, if no runner is running and the queue or backlog
# still has lines nobody has taken, it starts the runner with the saved settings. It exits when the
# runner finishes by itself (idle stop) with nothing left, so it never keeps a box busy for nothing.
# Jobs that were running when a runner died keep running and keep their line numbers; nothing is
# started twice because lines are counted, not searched.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QUEUE_DIR="${QUEUE_DIR:-$ROOT/.cache/queue}"
POLL_SECONDS="${WATCHDOG_POLL_SECONDS:-60}"
log() { echo "$(date -u +%FT%TZ) $*" >> "$QUEUE_DIR/watchdog.log"; }

unclaimed() {
  local file=$1 counter=$2
  echo $(( $(wc -l < "$QUEUE_DIR/$file" 2>/dev/null || echo 0) - $(cat "$QUEUE_DIR/$counter" 2>/dev/null || echo 0) ))
}

start_runner() {
  ( set -a; source "$QUEUE_DIR/runner.env"; set +a
    nohup bash "$ROOT/ops/cloud/queue.sh" >> "$QUEUE_DIR/queue.out" 2>&1 & )
}

first=1
while true; do
  if ! pgrep -f "[o]ps/cloud/queue.sh" > /dev/null; then
    left=$(( $(unclaimed queue.txt taken.txt) + $(unclaimed backlog.txt backlog_taken.txt) ))
    if [ "$first" = 1 ] || [ "$left" -gt 0 ]; then
      log "runner not running, $left unclaimed lines: starting it"
      start_runner
    else
      log "runner finished and nothing is left: watchdog exits"
      exit 0
    fi
  fi
  first=0
  sleep "$POLL_SECONDS"
done
