#!/usr/bin/env bash
# Emit CSV on stdout. The hypothetical alternative streams are size controls only.
set -euo pipefail
cache=${1:-target/field-fresh}
here=lab/realworld/production
python3 "$here/fetch.py" "$cache" >&2
mkdir -p target
build=$(mktemp -d target/control.XXXXXXXX)
flags=(--edition=2021 -O -C codegen-units=1)
rustc "${flags[@]}" --crate-type=rlib --crate-name prism_lzx crates/prism-lzx/src/lib.rs \
    -o "$build/libprism_lzx.rlib"
read -r -a libs <<< "$(pkg-config --libs libbrotlienc libbrotlidec libzstd)"
rustc "${flags[@]}" "$here/control.rs" --extern prism_lzx="$build/libprism_lzx.rlib" \
    "${libs[@]}" -o "$build/control"
"$build/control" "$cache"
