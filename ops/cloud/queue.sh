#!/bin/bash
# Runs a queue of shell lines on a cloud box, several at once, and stops the instance when idle.
# Usage: queue.sh        Environment: TOTAL_CPUS (required: the vCPUs you are entitled to),
#   SLOTS (jobs at once, default 3), GPUS (default 1; slot n uses GPU n mod GPUS), QUEUE_DIR
#   (default .cache/queue), IDLE_SECONDS (default 900), POLL_SECONDS (default 20), FINISH=1 to run
#   finish.sh once every slot has been idle that long.
# Files in QUEUE_DIR: queue.txt (one command per line, append any time; lines are handed out in
# order and never reused), backlog.txt (taken only while queue.txt has nothing unclaimed, so the
# box keeps working when a result sends the plan elsewhere), status.txt (START, DONE or FAILED
# lines), taken.txt and backlog_taken.txt (how many lines each file has handed out), logs/.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QUEUE_DIR="${QUEUE_DIR:-$ROOT/.cache/queue}"
: "${TOTAL_CPUS:?set TOTAL_CPUS to the vCPUs you are entitled to}"
SLOTS="${SLOTS:-3}"; GPUS="${GPUS:-1}"
IDLE_SECONDS="${IDLE_SECONDS:-900}"; POLL_SECONDS="${POLL_SECONDS:-20}"
export PYTHONPATH="${SUIKA_RUST_DIR:-$ROOT/.cache/rust}${PYTHONPATH:+:$PYTHONPATH}"
PER_SLOT_CPUS=$(( TOTAL_CPUS / SLOTS ))
[ "$PER_SLOT_CPUS" -ge 1 ] || { echo "TOTAL_CPUS must be at least SLOTS" >&2; exit 2; }

mkdir -p "$QUEUE_DIR/logs"
cd "$QUEUE_DIR"
touch queue.txt backlog.txt status.txt
LOCK="$QUEUE_DIR/claim.lock"

# Prints "<number><TAB><command>" for the next real line of a file and counts it as handed out.
next_line() {
  local file=$1 counter=$2 taken total line
  taken=$(cat "$counter" 2>/dev/null || echo 0)
  total=$(wc -l < "$file")
  while [ "$taken" -lt "$total" ]; do
    taken=$((taken + 1))
    echo "$taken" > "$counter"
    line=$(sed -n "${taken}p" "$file")
    case "$line" in "" | "#"*) continue ;; esac
    printf '%s\t%s\n' "$taken" "$line"
    return 0
  done
  return 1
}

# Prints "<q|b><TAB><number><TAB><command>" or nothing; one slot at a time holds the lock.
claim() {
  local entry
  while ! mkdir "$LOCK" 2>/dev/null; do sleep 0.1; done
  if entry=$(next_line queue.txt taken.txt); then
    printf 'q\t%s\n' "$entry"
  elif entry=$(next_line backlog.txt backlog_taken.txt); then
    printf 'b\t%s\n' "$entry"
  fi
  rmdir "$LOCK"
}

worker() {
  local slot=$1 idle_since=$SECONDS entry source number command log code
  while true; do
    entry=$(claim)
    if [ -z "$entry" ]; then
      [ $((SECONDS - idle_since)) -ge "$IDLE_SECONDS" ] && return 0
      sleep "$POLL_SECONDS"
      continue
    fi
    IFS=$'\t' read -r source number command <<< "$entry"
    log="logs/$source$number.log"
    echo "START: [slot $slot, $source$number] $command" >> status.txt
    SLOT="$slot" SUIKA_CPUS="$PER_SLOT_CPUS" RAYON_NUM_THREADS="$PER_SLOT_CPUS" \
      CUDA_VISIBLE_DEVICES=$((slot % GPUS)) bash -c "cd '$ROOT' && $command" > "$log" 2>&1
    code=$?
    if [ "$code" -eq 0 ]; then
      echo "DONE: [slot $slot, $source$number] $command | $(tail -n 3 "$log" | tr '\n' ' ' | cut -c1-300)" >> status.txt
    else
      echo "FAILED($code): [slot $slot, $source$number] $command | $(tail -n 3 "$log" | tr '\n' ' ' | cut -c1-300)" >> status.txt
    fi
    idle_since=$SECONDS
  done
}

for slot in $(seq 0 $((SLOTS - 1))); do
  worker "$slot" &
done
wait
echo "IDLE: no work for ${IDLE_SECONDS}s in any slot" >> status.txt
if [ "${FINISH:-0}" = "1" ]; then
  bash "$ROOT/ops/cloud/finish.sh"
fi
