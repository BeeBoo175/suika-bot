#!/bin/bash
# Prepares a fresh Ubuntu container (a rented GPU instance) for training: system packages, the
# learner's Python environment, and the Rust extension. Safe to run again.
# SKIP_PYTHON_DEPS=1 skips the (large) PyTorch install, for build checks on a machine without it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"

export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq build-essential pkg-config curl git rsync ca-certificates unzip python3

if [ "${SKIP_PYTHON_DEPS:-0}" != "1" ]; then
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:$PATH"
  (cd "$ROOT/learner" && uv sync --frozen)
fi

bash "$ROOT/ops/cloud/build_rust.sh"
echo "setup finished; run jobs with SUIKA_CPUS=<your vCPUs> RAYON_NUM_THREADS=<your vCPUs>"
