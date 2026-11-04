#!/bin/bash
# Usage (on a new box, after setup.sh): SUIKA_CPUS=<vCPUs> bash ops/cloud/smoke.sh
# Proves every piece works before real work is queued, with tiny settings, one step at a time: the
# reference recipe from imitation to evaluation, each ablation network through its warm-up (the
# later stages are the same for all), every measurement once and one final-set evaluation. The
# other recipes change only numbers, which the unit tests cover. It stops at the first failure.
# Everything it writes is named smoke-* and means nothing. DRY_RUN=1 prints the commands instead.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-$ROOT/learner/.venv/bin/python}"
: "${SUIKA_CPUS:?set SUIKA_CPUS to the vCPUs you are entitled to}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-$SUIKA_CPUS}"
export PYTHONPATH="${SUIKA_RUST_DIR:-$ROOT/.cache/rust}${PYTHONPATH:+:$PYTHONPATH}"
reference=avg-r200-g4

run() {
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "+ $*"
  else
    echo "== $*"
    "$PY" -m "$@" --seed 0 --smoke
  fi
}

cd "$ROOT"
run suika_learner.pipeline --recipe "$reference"
for kind in checkpoints boards references search; do
  run suika_learner.measurements "$kind" --recipe "$reference"
done
run suika_learner.pipeline --recipe "$reference" --eval-set final
for ablation in no-pairwise no-column-attn no-raycast no-imitation; do
  run suika_learner.pipeline --recipe "$reference-$ablation" --until warm
done
echo "smoke test passed; delete .cache/*/smoke-* before queueing real work"
