#!/bin/bash
# Usage (from your own machine): verify_download.sh <user@host> <ssh-port>
# Run before destroying a box: compares the checksum of every result file there with the file at
# the same path here, lists what is missing or different and fails if anything is. The expert
# dataset and the built Rust extension are skipped, as both are rebuilt from the repository.
# It only reads. DEST is the folder on the box (default /workspace/suika).
set -euo pipefail

target=$1; port=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${DEST:-/workspace/suika}"
SSH=(ssh -n -p "$port" -o StrictHostKeyChecking=accept-new "$target")

sums=$(mktemp)
trap 'rm -f "$sums"' EXIT
"${SSH[@]}" "cd '$DEST' && find .cache -type f ! -path '.cache/rust/*' ! -path '.cache/datasets/*' \
  ! -name downloaded.txt ! -name '*.lock' -print0 | xargs -0 -r sha256sum" > "$sums"
[ -s "$sums" ] || { echo "no result files found in $target:$DEST" >&2; exit 1; }

if (cd "$ROOT" && sha256sum --check --quiet "$sums"); then
  echo "all $(wc -l < "$sums") result files on the box are here and identical"
else
  echo "do not destroy the box: the files above are missing or different here" >&2
  exit 1
fi
