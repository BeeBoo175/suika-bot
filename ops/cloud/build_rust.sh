#!/bin/bash
# Builds the Rust physics extension for this machine and proves it still plays the recorded
# 30,732-point game to the exact score. The extension is put in $SUIKA_RUST_DIR (default
# .cache/rust) as suika_rust_env.so; put that directory on PYTHONPATH to use it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${SUIKA_RUST_DIR:-$ROOT/.cache/rust}"
export PATH="$HOME/.cargo/bin:$PATH"

if ! command -v cargo >/dev/null; then
  echo "installing the Rust toolchain"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi

cd "$ROOT/packages/rust-engine"
echo "replay fidelity (the recorded game must reproduce its exact score)"
cargo test --release --test replay_fidelity
echo "building the Python extension"
cargo build --release --features python
mkdir -p "$OUT"
case "$(uname -s)" in
  Linux) cp target/release/libsuika_rust_env.so "$OUT/suika_rust_env.so" ;;
  *) echo "build_rust.sh is for Linux machines; use cargo directly elsewhere" >&2; exit 2 ;;
esac
echo "extension ready: $OUT/suika_rust_env.so (add $OUT to PYTHONPATH)"
