#!/usr/bin/env bash
# Build the Phase 4 equal-transform control harness against the frozen phase4-checkpoint snapshot.
# Usage: bash lab/realworld/v7_bench/build_eq_ctrl.sh [OUT_DIR]
set -euo pipefail

out_dir="${1:-target/w-inmem}"
p4_src="$out_dir/p4-src"

if ! command -v rustc >/dev/null 2>&1; then
  for dir in "$HOME/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin" "$HOME/.cargo/bin"; do
    if [[ -x "$dir/rustc" ]]; then
      export PATH="$dir:$PATH"
      break
    fi
  done
fi

command -v rustc >/dev/null 2>&1 || { echo "error: rustc not found" >&2; exit 1; }
command -v pkg-config >/dev/null 2>&1 || { echo "error: pkg-config not found" >&2; exit 1; }

mkdir -p "$out_dir"
if [[ ! -f "$p4_src/crates/prism-lzx/src/lib.rs" ]]; then
  mkdir -p "$p4_src"
  git archive phase4-checkpoint crates/prism-lzx/src | tar -x -C "$p4_src"
fi

flags=(--edition=2021 -O -C codegen-units=1)
rustc "${flags[@]}" --crate-type=rlib --crate-name prism_lzx \
  "$p4_src/crates/prism-lzx/src/lib.rs" -o "$out_dir/libprism_lzx_p4.rlib"

read -r -a libs <<< "$(pkg-config --libs libbrotlienc libbrotlidec libzstd)"
rustc "${flags[@]}" lab/realworld/v7_bench/equal_transform_ctrl.rs \
  --extern prism_lzx="$out_dir/libprism_lzx_p4.rlib" \
  "${libs[@]}" -o "$out_dir/equal_transform_ctrl"

echo "Built $out_dir/equal_transform_ctrl (snapshot=phase4-checkpoint)"
