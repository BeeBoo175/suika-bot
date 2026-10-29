#!/bin/bash
# Usage (from your own machine): sync.sh <user@host> <ssh-port>
# Sends the committed code of the checked-out branch to the box. Files are unpacked beside the
# live folder and then replaced one by one (rsync writes a new file and renames it), so a bash
# script that is running keeps reading the old file instead of finding its text changed under it.
# Jobs already running keep the code they loaded; jobs started afterwards use the new code.
# Files deleted from the repository are not deleted on the box.
set -euo pipefail

target=$1; port=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${DEST:-/workspace/suika}"
git -C "$ROOT" archive --format=tar HEAD \
  | ssh -p "$port" -o StrictHostKeyChecking=accept-new "$target" \
    "rm -rf '$DEST.stage' && mkdir -p '$DEST.stage' '$DEST' && tar -x -C '$DEST.stage' && rsync -a '$DEST.stage/' '$DEST/' && rm -rf '$DEST.stage'"
echo "code of $(git -C "$ROOT" rev-parse --short HEAD) is on $target:$DEST"
