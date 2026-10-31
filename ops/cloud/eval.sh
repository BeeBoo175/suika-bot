#!/bin/bash
# Usage: eval.sh <model.pt> <tag>
# Evaluates a network on the 512 dev seeds (300000-300511) in two halves with exact planning and the
# 8x4 search, writing .cache/replay/<tag>-dev-a.jsonl and -b.jsonl. EVAL_SEEDS=<n> shortens each
# half and EVAL_MAX_DROPS=<n> caps each game, for functionality checks. DRY_RUN=1 prints the commands.
set -euo pipefail

model=$1; tag=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-$ROOT/learner/.venv/bin/python}"
RESULTS="$ROOT/.cache/replay"
: "${SUIKA_CPUS:?set SUIKA_CPUS to the vCPUs you are entitled to}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-$SUIKA_CPUS}"
export PYTHONPATH="${SUIKA_RUST_DIR:-$ROOT/.cache/rust}${PYTHONPATH:+:$PYTHONPATH}"
half=$(( (SUIKA_CPUS + 1) / 2 ))
mkdir -p "$RESULTS"

# Evaluates 256 dev seeds (or EVAL_SEEDS) from <first-seed>, writing <tag>-dev-<part>.jsonl.
evaluate_half() {
  local first=$1 part=$2 out="$RESULTS/$tag-dev-$2.jsonl"
  local command=("$PY" -m suika_learner.evaluate --model "$model" --first-seed "$first"
    --games "${EVAL_SEEDS:-256}" --max-drops "${EVAL_MAX_DROPS:-2000}" --workers "$half" --output "$out")
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "+ ${command[*]}"
  else
    "${command[@]}" > "$out.out" 2> "$out.err"
  fi
}

evaluate_half 300000 a &
evaluate_half 300256 b &
wait
echo "$tag evaluated: $RESULTS/$tag-dev-a.jsonl and -b.jsonl"
