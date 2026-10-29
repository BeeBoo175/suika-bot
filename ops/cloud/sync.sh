#!/bin/bash
# Usage (from your own machine): sync.sh <user@host> <ssh-port>
# Sends the committed code of the checked-out branch to the box and records which commit it is in
# .cache/synced-commit.txt there (status.sh shows it). It refuses unless you are on dev with no
# uncommitted changes to tracked files, so a stray branch cannot reach the box; FORCE=1 overrides.
# Files are unpacked beside the live folder and then replaced one by one (rsync writes a new file
# and renames it), so a bash script that is running keeps reading the old file instead of finding
# its text changed under it. Jobs already running keep the code they loaded; jobs started
# afterwards use the new code. Files deleted from the repository are not deleted on the box.
set -euo pipefail

target=$1; port=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${DEST:-/workspace/suika}"

branch=$(git -C "$ROOT" branch --show-current)
if [ "${FORCE:-0}" != "1" ]; then
  if [ "$branch" != "dev" ]; then
    echo "refusing: the checked-out branch is '$branch', not dev (FORCE=1 overrides)" >&2
    exit 1
  fi
  if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]; then
    echo "refusing: tracked files have uncommitted changes (FORCE=1 overrides)" >&2
    exit 1
  fi
fi

commit=$(git -C "$ROOT" rev-parse --short HEAD)
label="$commit ${branch//[^A-Za-z0-9._\/-]/_} $(date -u +%FT%TZ)"
git -C "$ROOT" archive --format=tar HEAD \
  | ssh -p "$port" -o StrictHostKeyChecking=accept-new "$target" \
    "rm -rf '$DEST.stage' && mkdir -p '$DEST.stage' '$DEST/.cache' && tar -x -C '$DEST.stage' && rsync -a '$DEST.stage/' '$DEST/' && rm -rf '$DEST.stage' && echo '$label' > '$DEST/.cache/synced-commit.txt'"
echo "code of $label is on $target:$DEST"
