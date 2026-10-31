#!/bin/bash
# Usage (from your own machine): upload.sh <user@host> <ssh-port> [upstream [teacher-run ...]]
# Sends the committed code of the checked-out branch and the data jobs need to a rented box: the
# expert dataset and the replays; with an upstream run also its imitation network and warm-up, and
# the best network of each named teacher run. Without one the box builds every model from scratch.
# Local analysis tools are sent when they exist. Files are streamed as tar over ssh.
# The data is read from DATA_ROOT (default: this checkout).
# DRY_RUN=1 lists what would be sent. DEST is the folder on the box (default /workspace/suika).
set -euo pipefail

target=$1; port=$2; shift 2
upstream="${1:-}"
if [ $# -gt 0 ]; then shift; fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT}"
DEST="${DEST:-/workspace/suika}"
SSH=(ssh -p "$port" -o StrictHostKeyChecking=accept-new "$target")

files=(
  .cache/datasets/expert-c32
  .cache/inputs
)
for tool in .cache/replay/tools/compare_sets.py .cache/replay/tools/seed_luck.py \
  .cache/replay/tools/value_screen.py .cache/replay/b2-labels.npz; do
  if [ -e "$DATA_ROOT/$tool" ]; then files+=("$tool"); fi
done
if [ -n "$upstream" ]; then
  files+=(".cache/models/$upstream-imitation.pt" ".cache/runs/$upstream-warm")
fi
for teacher in "$@"; do
  files+=(".cache/runs/$teacher/best.pt")
done

for path in "${files[@]}"; do
  [ -e "$DATA_ROOT/$path" ] || { echo "missing $DATA_ROOT/$path" >&2; exit 1; }
done

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "code: git archive HEAD of $(git -C "$ROOT" branch --show-current)"
  (cd "$DATA_ROOT" && du -sh "${files[@]}")
  exit 0
fi

"${SSH[@]}" "mkdir -p '$DEST'"
echo "sending the code"
bash "$ROOT/ops/cloud/sync.sh" "$target" "$port"
echo "sending the data"
tar -c -C "$DATA_ROOT" "${files[@]}" | "${SSH[@]}" "tar -x -C '$DEST'"
echo "uploaded to $target:$DEST; next: ssh in and run ops/cloud/setup.sh"
