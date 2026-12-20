#!/usr/bin/env bash
# Build the standalone in-memory native codec benchmark into target/w-inmem/.
# Usage: bash lab/realworld/v7_bench/build_inmem.sh [--v7] [--bwt] [--mt] [OUT_DIR]
set -euo pipefail

enable_v7=0
enable_bwt=0
enable_mt=0
out_dir="target/w-inmem"
for arg in "$@"; do
  case "$arg" in
    --v7) enable_v7=1 ;;
    --bwt) enable_v7=1; enable_bwt=1 ;;
    --mt) enable_v7=1; enable_mt=1 ;;
    *) out_dir="$arg" ;;
  esac
done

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
flags=(--edition=2021 -O -C codegen-units=1)
cfg_flags=()
if [[ "$enable_v7" -eq 1 ]]; then
  cfg_flags+=(--cfg v7)
fi
if [[ "$enable_bwt" -eq 1 ]]; then
  cfg_flags+=(--cfg v7_bwt)
fi
if [[ "$enable_mt" -eq 1 ]]; then
  cfg_flags+=(--cfg v7_mt)
fi

rustc "${flags[@]}" --crate-type=rlib --crate-name prism_lzx \
  crates/prism-lzx/src/lib.rs -o "$out_dir/libprism_lzx.rlib"

read -r -a libs <<< "$(pkg-config --libs libbrotlienc libbrotlidec libzstd liblz4 liblzma)"
opt_libs=()
if pkg-config --exists zlib 2>/dev/null; then
  cfg_flags+=(--cfg has_zlib)
  read -r -a zlibs <<< "$(pkg-config --libs zlib)"
  opt_libs+=("${zlibs[@]}")
fi
if pkg-config --exists bzip2 2>/dev/null; then
  cfg_flags+=(--cfg has_bzip2)
  read -r -a bzlibs <<< "$(pkg-config --libs bzip2)"
  opt_libs+=("${bzlibs[@]}")
fi
if [[ "$(uname -s)" == "Darwin" ]] && [[ -f /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include/compression.h || -f /usr/include/compression.h ]]; then
  cfg_flags+=(--cfg has_lzfse)
  opt_libs+=(-lcompression)
fi

rustc "${flags[@]}" "${cfg_flags[@]}" lab/realworld/v7_bench/inmem_bench.rs \
  --extern prism_lzx="$out_dir/libprism_lzx.rlib" \
  "${libs[@]}" "${opt_libs[@]}" -o "$out_dir/inmem_bench"

echo "Built $out_dir/inmem_bench (v7=$enable_v7 bwt=$enable_bwt mt=$enable_mt opt=[${opt_libs[*]:-}])"
