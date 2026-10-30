#!/bin/bash
# Usage (on the box, as one queue line): screen_rounds.sh <rounds, comma separated> <job> [job ...]
# For each round in turn (so every job is measured at the same round), waits for the checkpoint
# ckpt-rNNNN.pt of each job's distillation run, evaluates it on the 512 dev seeds with eval.sh and
# scores its value on the measured one-watermelon boards, appending one line to screens.txt.
# It skips a checkpoint that was already evaluated, and gives up on one that does not appear within
# SCREEN_MAX_WAIT_SECONDS (a paused or finished job), so a rerun picks up where it stopped.
# DRY_RUN=1 prints the commands instead of running them.
set -euo pipefail

rounds=${1:?rounds, for example 50,100,150,200}; shift
[ "$#" -ge 1 ] || { echo "name at least one job" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-$ROOT/learner/.venv/bin/python}"
RUNS="$ROOT/.cache/runs"; RESULTS="$ROOT/.cache/replay"
: "${SUIKA_CPUS:?set SUIKA_CPUS to the vCPUs you are entitled to}"
POLL_SECONDS="${SCREEN_POLL_SECONDS:-60}"
MAX_WAIT_SECONDS="${SCREEN_MAX_WAIT_SECONDS:-5400}"
# The checkpoint is written by another process: let the file finish before reading it.
SETTLE_SECONDS="${SCREEN_SETTLE_SECONDS:-20}"

log() { echo "$(date -u +%FT%TZ) screen_rounds: $*"; }

evaluated() { [ -s "$RESULTS/$1-dev-a.jsonl" ] && [ -s "$RESULTS/$1-dev-b.jsonl" ]; }

wait_for_checkpoint() {
  local checkpoint=$1 waited=0
  while [ ! -s "$checkpoint" ]; do
    [ "$waited" -lt "$MAX_WAIT_SECONDS" ] || return 1
    sleep "$POLL_SECONDS"
    waited=$((waited + POLL_SECONDS))
  done
  sleep "$SETTLE_SECONDS"
}

screen_checkpoint() {
  local checkpoint=$1 tag=$2
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "+ bash $ROOT/ops/cloud/eval.sh $checkpoint $tag"
    echo "+ $PY value_screen.py $checkpoint $tag >> screens.txt"
    return
  fi
  bash "$ROOT/ops/cloud/eval.sh" "$checkpoint" "$tag"
  (cd "$ROOT/learner" && "$PY" "$RESULTS/tools/value_screen.py" "$checkpoint" "$tag" >> "$RESULTS/screens.txt")
}

IFS=',' read -ra round_list <<< "$rounds"
for round in "${round_list[@]}"; do
  for job in "$@"; do
    tag="$job-r$round"
    checkpoint="$(printf '%s/%s-distill/ckpt-r%04d.pt' "$RUNS" "$job" "$round")"
    if evaluated "$tag"; then
      log "$tag already evaluated"
      continue
    fi
    if ! wait_for_checkpoint "$checkpoint"; then
      log "$tag: no checkpoint after ${MAX_WAIT_SECONDS}s, skipped"
      continue
    fi
    log "$tag: evaluating"
    screen_checkpoint "$checkpoint" "$tag"
  done
done
log "done"
