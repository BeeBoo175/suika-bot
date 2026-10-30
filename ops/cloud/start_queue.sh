#!/bin/bash
# Usage (on the box): start_queue.sh
# Starts the queue runner and its watchdog, both detached from your ssh session. The settings are
# saved in .cache/queue/runner.env so the watchdog restarts the runner exactly as it was started.
# Environment (defaults suit the 128 vCPU, 2 GPU box): TOTAL_CPUS=128 SLOTS=4 GPUS=2 FINISH=1
# IDLE_SECONDS=900. Refuses to start a second runner.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QUEUE_DIR="${QUEUE_DIR:-$ROOT/.cache/queue}"
mkdir -p "$QUEUE_DIR"
if pgrep -f "[o]ps/cloud/queue.sh" > /dev/null; then
  echo "a queue runner is already running" >&2
  exit 1
fi
cat > "$QUEUE_DIR/runner.env" <<ENV
export QUEUE_DIR="$QUEUE_DIR"
export TOTAL_CPUS="${TOTAL_CPUS:-128}"
export SLOTS="${SLOTS:-4}"
export GPUS="${GPUS:-2}"
export FINISH="${FINISH:-1}"
export IDLE_SECONDS="${IDLE_SECONDS:-900}"
ENV
nohup bash "$ROOT/ops/cloud/watchdog.sh" >> "$QUEUE_DIR/watchdog.log" 2>&1 &
echo "runner and watchdog started; settings in $QUEUE_DIR/runner.env"
