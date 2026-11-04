#!/bin/bash
# Builds the Rust physics extension for this machine (Linux, or Windows under Git Bash) and proves
# it still plays the recorded 30,732-point game to the exact score. The extension is put in
# $SUIKA_RUST_DIR (default .cache/rust), where the learner finds it; add any other folder to
# PYTHONPATH. On Windows, PYO3_PYTHON picks the Python to build for (default: the learner's).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${SUIKA_RUST_DIR:-$ROOT/.cache/rust}"
export PATH="$HOME/.cargo/bin:$PATH"

if ! command -v cargo >/dev/null; then
  echo "installing the Rust toolchain"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi

case "$(uname -s)" in
  Linux) built=libsuika_rust_env.so; module=suika_rust_env.so ;;
  MINGW* | MSYS* | CYGWIN*)
    built=suika_rust_env.dll; module=suika_rust_env.pyd
    export PYO3_PYTHON="${PYO3_PYTHON:-$ROOT/learner/.venv/Scripts/python.exe}"
    ;;
  *) echo "build_rust.sh builds on Linux and Windows; use cargo directly elsewhere" >&2; exit 2 ;;
esac

cd "$ROOT/packages/rust-engine"
echo "replay fidelity (the recorded game must reproduce its exact score)"
cargo test --release --test replay_fidelity
echo "building the Python extension"
cargo build --release --features python
mkdir -p "$OUT"
cp "target/release/$built" "$OUT/$module"
echo "extension ready: $OUT/$module"
