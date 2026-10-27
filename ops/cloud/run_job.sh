#!/bin/bash
# Usage: run_job.sh <name> <seed> <upstream-name> [--set stage:--flag=value ...]
# One distillation experiment on a cloud box, the portable form of the local run_variant2 and
# eval_model scripts: copies the upstream imitation network and warm-up, runs the pipeline's
# distillation stage, then evaluates the result on the 512 dev seeds in two halves.
# DRY_RUN=1 prints the commands instead of running them; EVAL_SEEDS=<n> shortens each evaluation half.
set -euo pipefail

name=$1; seed=$2; upstream=$3; shift 3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-$ROOT/learner/.venv/bin/python}"
RUNS="$ROOT/.cache/runs"; MODELS="$ROOT/.cache/models"; RESULTS="$ROOT/.cache/replay"
: "${SUIKA_CPUS:?set SUIKA_CPUS to the vCPUs you are entitled to}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-$SUIKA_CPUS}"
export PYTHONPATH="${SUIKA_RUST_DIR:-$ROOT/.cache/rust}${PYTHONPATH:+:$PYTHONPATH}"

run() { if [ "${DRY_RUN:-0}" = "1" ]; then echo "+ $*"; else "$@"; fi; }

# Evaluates 256 dev seeds from <first-seed>, writing <name>-dev-<tag>.jsonl.
evaluate_half() {
  local first=$1 tag=$2 out="$RESULTS/$name-dev-$2.jsonl"
  local command=("$PY" "$RESULTS/python_eval.py" "$model" "$first" "${EVAL_SEEDS:-256}" "$out" 8 4 exact 0.3 "$half")
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "+ ${command[*]}"
  else
    "${command[@]}" > "$out.out" 2> "$out.err"
  fi
}

mkdir -p "$RUNS" "$MODELS" "$RESULTS" "$ROOT/.cache/rebuild"
[ -f "$MODELS/$name-imitation.pt" ] || run cp "$MODELS/$upstream-imitation.pt" "$MODELS/$name-imitation.pt"
[ -d "$RUNS/$name-warm" ] || run cp -r "$RUNS/$upstream-warm" "$RUNS/$name-warm"
cd "$ROOT/learner"
run "$PY" -m suika_learner.pipeline --name "$name" --seed "$seed" --until distill "$@"

model="$RUNS/$name-distill/best.pt"
half=$(( (SUIKA_CPUS + 1) / 2 ))
evaluate_half 300000 a &
evaluate_half 300256 b &
wait
echo "$name evaluated: $RESULTS/$name-dev-a.jsonl and -b.jsonl"
