#!/usr/bin/env bash
# From the repository root, run with bash lab/realworld/production/run.sh OUT [CACHE] [FILE].
set -euo pipefail
export LC_ALL=C
unset PRISM_FILE_SIZES
out=${1:?Provide a fresh output directory}
cache=${2:-target/field-fresh}
lab=lab/realworld
here=$lab/production
preset=table:6
manifest="$here/manifest.tsv"
if [[ ${4:-} == --raster ]]; then
    preset=raster:6
    manifest="$lab/nontable/manifest.tsv"
fi
mkdir -p target "$out"
mkdir "$out/raw"
build=$(mktemp -d target/production.XXXXXXXX)
{
    uname -smr
    if [[ $(uname) == Darwin ]]; then
        sysctl -n machdep.cpu.brand_string
    elif [[ -r /proc/cpuinfo ]]; then
        grep -m1 'model name' /proc/cpuinfo || true
    fi
    rustc -Vv
    for lib in libbrotlienc libbrotlidec libzstd; do
        printf '%s ' "$lib"
        pkg-config --modversion "$lib"
    done
} | tee "$out/environment.txt"

cp "$manifest" "$out/manifest.tsv"
python3 "$here/fetch.py" "$cache" --manifest "$manifest" --file "${3:-}"
flags=(--edition=2021 -O -C codegen-units=1)
rustc "${flags[@]}" --crate-type=rlib --crate-name prism_lzx crates/prism-lzx/src/lib.rs \
    -o "$build/libprism_lzx.rlib"
read -r -a libs <<< "$(pkg-config --libs libbrotlienc libbrotlidec libzstd)"
rustc "${flags[@]}" "$lab/compare.rs" --extern prism_lzx="$build/libprism_lzx.rlib" \
    "${libs[@]}" -o "$build/compare"

tail -n +2 "$manifest" | while IFS=$'\t' read -r name rest; do
    if [[ -n ${3:-} && "$name" != "$3" ]]; then continue; fi
    echo "Benchmarking $name"
    "$build/compare" 3 "$preset",lzx:6,br:5,br:11,zstd:3,zstd:19,zstd:22 "$cache/$name" \
        | tee "$out/raw/$name.rounds.csv"
done
python3 "$here/summary.py" "$out" --preset "$preset" --file "${3:-}"
