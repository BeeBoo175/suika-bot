#!/bin/bash
# Usage (on the box, or through ssh): pause.sh <job-name>
# Asks a running job's pipeline to save its state and stop after the current round (at most about
# a minute). The queue records the job as FAILED(75), which means paused: to continue it, append
# the same command line to the queue again; the pipeline resumes from the last saved state. A
# resume is refused if the training settings changed, so a changed experiment needs a new job name.
set -euo pipefail

job=$1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT/learner"
"$ROOT/learner/.venv/bin/python" -m suika_learner.pipeline --name "$job" --pause
