#!/bin/bash
# Usage (on the box, or through ssh): health.sh
# Checks that training is really progressing and prints one line per finding, starting with OK,
# INFO, WARN or ALERT; the exit status is 0 (nothing to do), 1 (WARN) or 2 (ALERT).
# Thresholds (environment): STALL_MINUTES=25 without a new training round (a round with a test of
# 128 games can take several minutes), DISK_WARN=80 and DISK_ALERT=90 (percent of the disk).
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QUEUE_DIR="${QUEUE_DIR:-$ROOT/.cache/queue}"
STALL_SECONDS=$(( ${STALL_MINUTES:-25} * 60 ))
DISK_WARN="${DISK_WARN:-80}"; DISK_ALERT="${DISK_ALERT:-90}"
RUNS="$ROOT/.cache/runs"; RESULTS="$ROOT/.cache/replay"
worst=0
say() { echo "$1: $2"; case "$1" in WARN) [ $worst -lt 1 ] && worst=1 ;; ALERT) worst=2 ;; esac; }

[ -d "$QUEUE_DIR" ] || { say ALERT "no queue folder at $QUEUE_DIR"; exit 2; }
touch "$QUEUE_DIR/status.txt"
queue_left=$(( $(wc -l < "$QUEUE_DIR/queue.txt") - $(cat "$QUEUE_DIR/taken.txt" 2>/dev/null || echo 0) ))
backlog_left=$(( $(wc -l < "$QUEUE_DIR/backlog.txt") - $(cat "$QUEUE_DIR/backlog_taken.txt" 2>/dev/null || echo 0) ))

# Jobs that started and have not ended: a START line whose "[slot n, id]" has no DONE or FAILED.
running=()
while IFS= read -r line; do
  id=$(sed -E 's/^START: \[slot [0-9]+, ([qb][0-9]+)\].*/\1/' <<< "$line")
  grep -qE "^(DONE|FAILED\([0-9]+\)): \[slot [0-9]+, $id\]" "$QUEUE_DIR/status.txt" || running+=("$line")
done < <(grep '^START' "$QUEUE_DIR/status.txt")

if pgrep -f "[o]ps/cloud/queue.sh" > /dev/null; then
  say OK "runner alive; ${#running[@]} job(s) running; $queue_left queued, $backlog_left in backlog"
elif [ "${#running[@]}" -gt 0 ] || [ $((queue_left + backlog_left)) -gt 0 ]; then
  say ALERT "no runner process but ${#running[@]} job(s) unfinished and $((queue_left + backlog_left)) lines left: the watchdog should restart it; check watchdog.log"
else
  say ALERT "box idle: runner finished and nothing is left, so the instance should be stopped (check the console)"
fi

now=$(date +%s)
for line in "${running[@]:-}"; do
  [ -n "$line" ] || continue
  command=${line#*] }
  name=$(awk '{for (i = 1; i <= NF; i++) {
      if ($i ~ /run_job\.sh$/) print $(i + 1)
      if ($i == "--recipe") recipe = $(i + 1)
      if ($i == "--seed") seed = $(i + 1) }}
    END { if (recipe != "") print recipe "-s" seed }' <<< "$command")
  if [ -z "$name" ]; then
    say INFO "running (not a training job): $(cut -c1-90 <<< "$command")"
    continue
  fi
  if [ -f "$RUNS/$name-distill/finished.txt" ]; then
    say INFO "$name finished training and is now evaluating or measuring"
    continue
  fi
  log="$RUNS/$name-distill/log.txt"
  if [ ! -f "$log" ]; then
    say WARN "$name started but has no training log yet (setup or the first test may still be running)"
    continue
  fi
  last=$(grep -aE "INFO round [0-9]+/[0-9]+ \(" "$log" | tail -n 1)
  round=$(sed -nE 's/.*round ([0-9]+\/[0-9]+) \(([0-9.]+)s\).*/\1 (\2 s per round)/p' <<< "$last")
  age=$(( now - $(stat -c %Y "$log") ))
  if [ "$age" -gt "$STALL_SECONDS" ]; then
    say ALERT "$name has written nothing for $((age / 60)) minutes (last: ${round:-no round yet}): stalled"
  elif grep -q "v_loss nan" <<< "$last" && [ "$(sed -nE 's/.*round ([0-9]+)\/.*/\1/p' <<< "$last")" -gt 3 ]; then
    say ALERT "$name has a non-finite loss after round 3: $(cut -c1-150 <<< "$last")"
  else
    say OK "$name at round ${round:-0}; log updated $((age / 60)) min ago"
  fi
done

failed=$(grep -c '^FAILED' "$QUEUE_DIR/status.txt")
if [ "$failed" -gt 0 ]; then
  say WARN "$failed failed line(s); latest: $(grep '^FAILED' "$QUEUE_DIR/status.txt" | tail -n 1 | cut -c1-170) (FAILED(75) means paused)"
fi

used=$(df "$ROOT" | awk 'NR==2 {gsub("%", "", $5); print $5}')
if [ "$used" -ge "$DISK_ALERT" ]; then say ALERT "disk ${used}% full"
elif [ "$used" -ge "$DISK_WARN" ]; then say WARN "disk ${used}% full: download and prune"
else say OK "disk ${used}% full"; fi

if command -v nvidia-smi > /dev/null && [ "${#running[@]}" -gt 0 ]; then
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr '\n' ' ')
  case "$util" in *[1-9]*) ;; *) say WARN "jobs are running but every GPU shows 0% ($util): fine during self-play, suspicious if it persists" ;; esac
fi

# Work for the operator: checkpoints nobody evaluated, finished runs not yet downloaded.
for run in "$RUNS"/*-distill; do
  [ -d "$run" ] || continue
  name=$(basename "$run" -distill)
  for ckpt in "$run"/ckpt-r*.pt; do
    [ -e "$ckpt" ] || continue
    round=$(sed -nE 's/.*ckpt-r0*([0-9]+)\.pt/\1/p' <<< "$ckpt")
    [ "$round" -ge 50 ] 2>/dev/null || continue
    [ -f "$RESULTS/$name-r$round-dev-a.jsonl" ] || say INFO "$name round $round checkpoint has no evaluation yet (append eval.sh and value_screen lines)"
  done
  if [ -f "$run/finished.txt" ] && [ ! -f "$run/downloaded.txt" ]; then
    say INFO "$name finished and is not downloaded yet"
  fi
done
exit $worst
