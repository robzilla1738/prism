#!/usr/bin/env bash
# Compare against the scalar encoder from b0dcbaf on the run_lzx.sh input.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=${1:?Pass the directory printed by run_lzx.sh}
case "$(uname -m)" in
    arm64|aarch64) ;;
    *) echo "This comparison requires ARM64" >&2; exit 1 ;;
esac
test -f "$work/silesia.raw"
baseline=$(mktemp -d "$work/baseline.XXXXXXXX")
git archive b0dcbaf crates/prism-lzx/src | tar -xf - -C "$baseline"
src="$baseline/crates/prism-lzx/src"
# The original fails to compile on ARM. Drop only the two unguarded
# target_feature attributes. The x86-only entry point stays cfg-gated.
python3 - "$src/enc.rs" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text()
attr = '#[target_feature(enable = "bmi1,bmi2,lzcnt")]\n'
for fn in ("write_seqs", "codes_pass"):
    signature = f"#[inline(never)]\nunsafe fn {fn}"
    assert attr + signature in text
    text = text.replace(attr + signature, signature)
path.write_text(text)
PY
flags=(--edition=2021 -O -C codegen-units=1)
read -r -a libs <<< "$(pkg-config --libs libbrotlienc libbrotlidec libzstd)"
rustc "${flags[@]}" --crate-type=rlib --crate-name prism_lzx "$src/lib.rs" -o "$baseline/libbefore.rlib"
rustc "${flags[@]}" --cfg legacy_lzx lab/realworld/compare.rs --extern prism_lzx="$baseline/libbefore.rlib" "${libs[@]}" -o "$baseline/before"
for mode in before hint; do
    lib="$baseline/libbefore.rlib"
    if [[ $mode == hint ]]; then lib="$work/libprism_lzx.rlib"; fi
    rustc "${flags[@]}" lab/codec-bench/src/bin/pzc.rs --extern prism_lzx="$lib" -o "$baseline/pzc-$mode"
    "$baseline/pzc-$mode" "$work/silesia.raw" 9 "$baseline/$mode.pzs"
done
cmp "$baseline/before.pzs" "$baseline/hint.pzs"
shasum -a 256 "$baseline"/*.pzs
for mode in before hint hint before before hint; do
    exe="$baseline/before"
    if [[ $mode == hint ]]; then exe="$work/compare"; fi
    "$exe" 1 lzx:9 "$work/silesia.raw" | tail -1 | sed "s/^1,/$mode,/"
done
