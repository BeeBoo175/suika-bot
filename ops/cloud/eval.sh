#!/bin/bash
# Usage: eval.sh <model.pt> <tag>
# Evaluates a network on 512 held-out seeds in two halves with exact planning and the 8x4 search,
# writing .cache/replay/<tag>-<set>.jsonl (and its two halves -a and -b). EVAL_SET is dev (seeds 300000-300511, the
# default) or final (seeds 310000-310511, only to confirm a finished choice). EVAL_SEEDS=<n>
# shortens each half and EVAL_MAX_DROPS=<n> caps each game. DRY_RUN=1 prints the commands.
set -euo pipefail

model=$1; tag=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-$ROOT/learner/.venv/bin/python}"
RESULTS="$ROOT/.cache/replay"
: "${SUIKA_CPUS:?set SUIKA_CPUS to the vCPUs you are entitled to}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-$SUIKA_CPUS}"
export PYTHONPATH="${SUIKA_RUST_DIR:-$ROOT/.cache/rust}${PYTHONPATH:+:$PYTHONPATH}"
half=$(( (SUIKA_CPUS + 1) / 2 ))
set_name="${EVAL_SET:-dev}"
case "$set_name" in
  dev) first_seed=300000 ;;
  final) first_seed=310000 ;;
  *) echo "EVAL_SET must be dev or final, not '$set_name'" >&2; exit 2 ;;
esac
mkdir -p "$RESULTS"

# Two processes of 256 seeds each (or EVAL_SEEDS each) run at once. The whole set also lands in
# <tag>-<set>.jsonl, written only when both succeed.
out="$RESULTS/$tag-$set_name.jsonl"
command=("$PY" -m suika_learner.evaluate --model "$model" --first-seed "$first_seed"
  --games "$(( 2 * ${EVAL_SEEDS:-256} ))" --halves 2 --max-drops "${EVAL_MAX_DROPS:-2000}"
  --workers "$half" --output "$out")
if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "+ ${command[*]}"
else
  "${command[@]}" > "$out.out" 2> "$out.err"
fi
echo "$tag evaluated: $RESULTS/$tag-$set_name.jsonl"
