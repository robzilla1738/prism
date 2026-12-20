#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
TOOLCHAIN_BIN="$HOME/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin"
export PATH="$TOOLCHAIN_BIN:$PATH"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target/w-search-bench}"
OUT_BIN="$TARGET_DIR/release/prism_search_bench"

cd "$REPO_ROOT"
CARGO_TARGET_DIR="$TARGET_DIR" cargo build --release --offline -p prism-search --lib

find_rlib() {
  local name="$1"
  find "$TARGET_DIR/release" -name "lib${name}-*.rlib" -print0 | xargs -0 ls -t | head -n1
}

SEARCH_RLIB="$(find_rlib prism_search)"
VAULT_RLIB="$(find_rlib prism_vault)"
LZX_RLIB="$(find_rlib prism_lzx)"

DEP_FLAGS=()
while IFS= read -r d; do
  DEP_FLAGS+=(-L "dependency=$d")
done < <(find "$TARGET_DIR/release" -name '*.rlib' -exec dirname {} \; | sort -u)

rustc --edition 2021 -C opt-level=3 -C lto=fat -C codegen-units=1 \
  "$REPO_ROOT/lab/realworld/search_bench/prism_search_bench.rs" \
  --extern "prism_search=$SEARCH_RLIB" \
  --extern "prism_vault=$VAULT_RLIB" \
  --extern "prism_lzx=$LZX_RLIB" \
  "${DEP_FLAGS[@]}" \
  -o "$OUT_BIN"

echo "Built $OUT_BIN"
