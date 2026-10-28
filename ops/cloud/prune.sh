#!/bin/bash
# Usage (on the box): prune.sh <job-name> [round ...]
# Frees disk by deleting the checkpoints (ckpt-r*.pt) of a job's distillation run, keeping best.pt,
# the tests, the logs and any rounds named on the command line. It refuses unless download.sh has
# marked the run as downloaded, so nothing is deleted that has not already reached your machine.
# DRY_RUN=1 lists what would go.
set -euo pipefail

job=$1; shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
run="$ROOT/.cache/runs/$job-distill"
[ -d "$run" ] || { echo "no run folder $run" >&2; exit 1; }
[ -f "$run/downloaded.txt" ] || { echo "$job-distill is not marked as downloaded; run download.sh first" >&2; exit 1; }

keep=()
for round in "$@"; do keep+=("$(printf 'ckpt-r%04d.pt' "$round")"); done

freed=0
for file in "$run"/ckpt-r*.pt; do
  [ -e "$file" ] || continue
  name=$(basename "$file")
  skip=0
  for kept in "${keep[@]:-}"; do [ "$name" = "$kept" ] && skip=1; done
  [ "$skip" = 1 ] && continue
  size=$(stat -c %s "$file")
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "would delete $name"
  else
    rm -f "$file"
  fi
  freed=$((freed + size))
done
echo "$job: $(( freed / 1048576 )) MB of checkpoints ${DRY_RUN:+would be }freed"
