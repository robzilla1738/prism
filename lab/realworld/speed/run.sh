#!/usr/bin/env bash
# Run from the repository root with a fresh OUT, optional cache and station cache.
set -euo pipefail
export LC_ALL=C
out=${1:?Usage: run.sh OUT [CACHE] [STATION_CACHE]}
cache=${2:-target/field-fresh}
here=lab/realworld/speed
old=97c02a866a24b74c6cbd38dd9e3031f22cbdf7c5
src=crates/prism-lzx/src
mkdir -p target "$out"
mkdir "$out/production"
build=$(mktemp -d target/speed.XXXXXXXX)
git archive "$old" "$src" | tar -x -C "$build"
cp -R "$src" "$build/current"
{
    uname -smr
    if [[ $(uname) == Darwin ]]; then
        sysctl -n machdep.cpu.brand_string
    elif [[ -r /proc/cpuinfo ]]; then
        grep -m1 'model name' /proc/cpuinfo || true
    fi
    rustc -Vv
    printf 'libzstd '
    pkg-config --modversion libzstd
    echo "Baseline $old"
    (cd "$build" && shasum -a 256 current/*.rs)
} | tee "$out/environment.txt"

flags=(--edition=2021 -O -C codegen-units=1)
compile_prism() {
    rustc "${flags[@]}" --crate-type=rlib --crate-name prism_lzx -C "metadata=$1" \
        "$2/lib.rs" -o "$build/lib$1.rlib"
}
compile_prism baseline "$build/$src"
compile_prism current "$build/current"
read -r -a libs <<< "$(pkg-config --libs libbrotlienc libbrotlidec libzstd)"
rustc "${flags[@]}" "$here/bench.rs" --extern prism_lzx="$build/libcurrent.rlib" \
    --extern baseline="$build/libbaseline.rlib" "${libs[@]}" -o "$build/bench"

python3 "$here/../production/fetch.py" "$cache"
stations=${3:-target/more-stations}
python3 "$here/../production/fetch.py" "$stations" --manifest "$here/manifest.tsv"
python3 "$here/measure.py" "$build/bench" "$out" "$cache" "$stations"
python3 "$here/summary.py" "$out"
