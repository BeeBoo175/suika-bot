#!/bin/bash
# Usage: finish.sh   (last command of a job chain, on the rented box)
# Stops this instance so it stops costing money; FINISH_ACTION=destroy deletes it and its disk,
# so download the results first. The instance names itself through CONTAINER_ID and its own
# CONTAINER_API_KEY; what that key is allowed to do is not stated in the provider's documentation,
# so check the instance is really stopped from your own machine (`vastai show instances`).
# DRY_RUN=1 prints the command instead of running it.
set -euo pipefail

action="${FINISH_ACTION:-stop}"
case "$action" in stop | destroy) ;; *) echo "FINISH_ACTION must be stop or destroy" >&2; exit 2 ;; esac
: "${CONTAINER_ID:?not on a Vast.ai instance: CONTAINER_ID is not set}"
: "${CONTAINER_API_KEY:?not on a Vast.ai instance: CONTAINER_API_KEY is not set}"

command=(vastai "$action" instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY")
if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "+ vastai $action instance $CONTAINER_ID --api-key <hidden>"
  exit 0
fi
if ! command -v vastai >/dev/null; then
  pip install --quiet --user vastai
  export PATH="$HOME/.local/bin:$PATH"
fi
"${command[@]}"
