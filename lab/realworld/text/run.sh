#!/usr/bin/env bash
# Rebuild and compare on the original web set and independent controls.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export LC_ALL=C
lab=lab/realworld
mkdir -p target
work=$(mktemp -d "$PWD/target/text.XXXXXXXX")
echo "Measurements: $work"
rustc -V
pkg-config --modversion libbrotlienc libbrotlidec libzstd
python3 "$lab/fetch_web.py" "$work/web"
mkdir "$work/hold"
while read -r sha name url; do
    curl -fsSL --max-time 90 "$url" -o "$work/hold/$name"
    echo "$sha  $work/hold/$name" | shasum -a 256 -c -
done < "$lab/text/holdout.txt"
flags=(--edition=2021 -O -C codegen-units=1)
rustc "${flags[@]}" --crate-type=rlib --crate-name prism_lzx crates/prism-lzx/src/lib.rs -o "$work/libprism_lzx.rlib"
read -r -a libs <<< "$(pkg-config --libs libbrotlienc libbrotlidec libzstd)"
rustc "${flags[@]}" "$lab/compare.rs" --extern prism_lzx="$work/libprism_lzx.rlib" \
    "${libs[@]}" -o "$work/compare"
for set in web hold; do
    PRISM_FILE_SIZES="$work/$set-files.csv" "$work/compare" 3 text:22,lzx:22,br:11 "$work/$set"/* | tee "$work/$set.csv"
    python3 "$lab/summarize_lzx.py" "$work/$set.csv"
done
