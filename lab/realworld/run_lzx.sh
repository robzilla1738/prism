#!/usr/bin/env bash
# Run from any directory with rustc, Python 3, curl, unzip and pkg-config.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LC_ALL=C
lab=lab/realworld
mkdir -p target
work=$(mktemp -d "$PWD/target/lzx.XXXXXXXX")
echo "Benchmark directory: $work"
rustc -V
pkg-config --modversion libbrotlienc libbrotlidec libzstd
python3 "$lab/fetch_web.py" "$work/web"
curl -fsSL https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip -o "$work/silesia.zip"
(
    cd "$work"
    echo '0626e25f45c0ffb5dc801f13b7c82a3b75743ba07e3a71835a41e3d9f63c77af  silesia.zip' | shasum -a 256 -c -
    unzip -p silesia.zip > silesia.raw
    echo 'cc3b55db1901a40a0de1c6ad5a3fdd469c487b626a5359279d4e201a552bf45b  silesia.raw' | shasum -a 256 -c -
)
flags=(--edition=2021 -O -C codegen-units=1)
rustc "${flags[@]}" --crate-type=rlib --crate-name prism_lzx crates/prism-lzx/src/lib.rs -o "$work/libprism_lzx.rlib"
read -r -a libs <<< "$(pkg-config --libs libbrotlienc libbrotlidec libzstd)"
rustc "${flags[@]}" "$lab/compare.rs" --extern prism_lzx="$work/libprism_lzx.rlib" \
    "${libs[@]}" -o "$work/compare"
"$work/compare" 3 lzx:5,zstd:5,br:5,lzx:9,zstd:9,br:9,lzx:12,zstd:12,zstd:14,lzx:19,zstd:19,br:11 "$work"/web/* | tee "$work/web.csv"
"$work/compare" 3 lzx:9,zstd:12,zstd:14,br:9 "$work/silesia.raw" | tee "$work/silesia.csv"
"$work/compare" 3 lzx:8,zstd:10,zstd:11,lzx:10,br:6 "$work/silesia.raw" | tee "$work/nearby.csv"
"$work/compare" 3 lzx:22,zstd:22 "$work"/web/* | tee "$work/web-max.csv"
python3 "$lab/summarize_lzx.py" "$work"/*.csv
