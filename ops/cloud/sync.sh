#!/bin/bash
# Usage (from your own machine): sync.sh <user@host> <ssh-port>
# Sends the committed code of the checked-out branch to the box, replacing its files. Jobs already
# running keep the code they loaded; jobs started afterwards use the new code, as on a local queue.
set -euo pipefail

target=$1; port=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${DEST:-/workspace/suika}"
git -C "$ROOT" archive --format=tar HEAD \
  | ssh -p "$port" -o StrictHostKeyChecking=accept-new "$target" "tar -x -C '$DEST'"
echo "code of $(git -C "$ROOT" rev-parse --short HEAD) is on $target:$DEST"
