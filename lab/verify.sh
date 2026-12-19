#!/usr/bin/env bash
# Linux source-preview verification. Run with: bash lab/verify.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}"
case "$CARGO_TARGET_DIR" in
  /*) ;;
  *) CARGO_TARGET_DIR="$PWD/$CARGO_TARGET_DIR" ;;
esac

cargo test --workspace --release --locked --offline
cargo build --release --locked --offline -p prism-cli -p prism-ffi
cargo build --release --locked --offline -p prism-wasm --target wasm32-unknown-unknown

release_dir="$CARGO_TARGET_DIR/release"
export PRISM_BIN="$release_dir/prism"
export PRISM_WASM="$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/prism_wasm.wasm"
export MATRIX_WASM=1
test -x "$PRISM_BIN"
test -s "$PRISM_WASM"
python3 samples/generate_showcase.py --verify-payloads --prism-bin "$PRISM_BIN"
node web/test_decoder.mjs
node web/test_matrix.mjs

tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "$tmp_dir"' EXIT
cc -std=c99 -Wall -Wextra -Werror -Icrates/prism-ffi/include \
  crates/prism-ffi/tests/c_smoke.c -L"$release_dir" -lprism_ffi \
  "-Wl,-rpath,$release_dir" -o "$tmp_dir/prism_c_smoke"
"$tmp_dir/prism_c_smoke"
PRISM_FFI_LIB="$release_dir/libprism_ffi.so" python3 crates/prism-ffi/examples/prism_py.py
