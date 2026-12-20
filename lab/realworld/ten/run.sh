#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p target/ten
out=$(mktemp -d "$PWD/target/ten/run.XXXXXXXX")
echo "Measurements: $out"
if [[ ${1:-} == --web ]]; then
    python3 lab/realworld/fetch_web.py "$out/web"
fi
rustc -V
brotli --version
zstd --version
pkg-config --modversion libbrotlienc libbrotlidec libzstd
cargo build -p prism-cli --release --locked --offline --target-dir "$out"
export FIXTURE="$out/fixture.rs"
{
    echo 'fn fixture() -> Vec<u8> {'
    sed -n '/^fn test_skeleton_value_lifter_edge_cases_and_ratio() {/,/^    let frame =/ { /^    let frame =/d; /^fn /d; p; }' crates/prism-archive/tests/conformance.rs
    echo 'jsonl }'
} > "$FIXTURE"
flags=(--edition=2021 -O -C codegen-units=1 -L "$out")
for name in isa vm lift lzx; do
    rustc "${flags[@]}" --crate-type=rlib --crate-name "prism_$name" \
        "crates/prism-$name/src/lib.rs" -o "$out/libprism_$name.rlib"
    flags+=(--extern "prism_$name=$out/libprism_$name.rlib")
done
read -ra libs <<< "$(pkg-config --libs libbrotlienc libbrotlidec libzstd)"
rustc "${flags[@]}" lab/realworld/ten/run.rs "${libs[@]}" -o "$out/bench"
(
    cd "$out"
    if [[ -d web ]]; then ./bench web; else ./bench; fi
    echo '25fd1cc9c3fa52f7487dec97e7759cf30d11925bc9bf95454482412f72dd97a0  data.jsonl' | shasum -a 256 -c -
)
python3 lab/realworld/summarize_lzx.py "$out"/*.csv
