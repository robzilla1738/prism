#!/usr/bin/env bash
# Portable, zero-secret Prism PZS v7 reproduction script for Intel, AMD, and ARM hosts.
# Usage:
#   bash lab/realworld/v7_bench/reproduce_anywhere.sh [OUT_DIR] [--suite dev|holdout-v1|all] [--quick] [--threads N]
set -euo pipefail

out_dir=""
suite="all"
quick=0
mt_threads=4
while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite) suite="$2"; shift 2 ;;
    --quick) quick=1; shift ;;
    --threads) mt_threads="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,4p' "$0"
      exit 0
      ;;
    *)
      if [[ -z "$out_dir" ]]; then
        out_dir="$1"
      else
        echo "error: unexpected arg: $1" >&2
        exit 1
      fi
      shift
      ;;
  esac
done

out_dir="${out_dir:-target/repro-out}"
mkdir -p "$out_dir"

if ! command -v rustc >/dev/null 2>&1; then
  for dir in "$HOME/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin" "$HOME/.cargo/bin"; do
    if [[ -x "$dir/rustc" ]]; then
      export PATH="$dir:$PATH"
      break
    fi
  done
fi

for tool in rustc cargo pkg-config python3 git; do
  command -v "$tool" >/dev/null 2>&1 || { echo "error: required tool not found: $tool" >&2; exit 1; }
done

env_file="$out_dir/environment.txt"
{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_sha=$(git rev-parse HEAD)"
  echo "git_describe=$(git describe --tags --always 2>/dev/null || echo unknown)"
  echo "git_dirty=$(git status --porcelain | wc -l | tr -d ' ')"
  echo "os=$(uname -s) kernel=$(uname -r) arch=$(uname -m)"
  if command -v lscpu >/dev/null 2>&1; then
    echo "--- lscpu ---"
    lscpu | grep -E '^(Architecture|Vendor ID|Model name|CPU\(s\)|Core\(s\) per socket|Thread\(s\) per core|L1d|L2|L3):' || true
  fi
  if [[ -r /proc/meminfo ]]; then
    grep '^MemTotal:' /proc/meminfo || true
  fi
  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "cpu_brand=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo apple-silicon)"
    echo "physical_cores=$(sysctl -n hw.physicalcpu 2>/dev/null || echo unknown)"
    echo "logical_cores=$(sysctl -n hw.logicalcpu 2>/dev/null || echo unknown)"
    echo "mem_bytes=$(sysctl -n hw.memsize 2>/dev/null || echo unknown)"
    echo "macos=$(sw_vers -productVersion 2>/dev/null || echo unknown)"
  fi
  echo "rustc=$(rustc --version)"
  echo "cargo=$(cargo --version)"
  echo "libzstd=$(pkg-config --modversion libzstd 2>/dev/null || echo missing)"
  echo "libbrotlienc=$(pkg-config --modversion libbrotlienc 2>/dev/null || echo missing)"
  echo "liblz4=$(pkg-config --modversion liblz4 2>/dev/null || echo missing)"
  echo "liblzma=$(pkg-config --modversion liblzma 2>/dev/null || echo missing)"
  echo "zstd_cli=$(zstd --version 2>&1 | head -n1 || echo missing)"
  echo "brotli_cli=$(brotli --version 2>&1 | head -n1 || echo missing)"
  echo "lz4_cli=$(lz4 --version 2>&1 | head -n1 || echo missing)"
  echo "gzip_cli=$(gzip --version 2>&1 | head -n1 || echo missing)"
  echo "suite=$suite quick=$quick mt_threads=$mt_threads"
  echo "note=no -C target-cpu=native; portable release build"
} > "$env_file"
cat "$env_file"

build_dir="$out_dir/build"
mkdir -p "$build_dir"
echo "--- Building release prism-cli and inmem_bench (--v7 --mt) ---"
CARGO_TARGET_DIR="$build_dir/cargo" cargo build --release --locked -p prism-cli
prism_bin="$build_dir/cargo/release/prism"
bash lab/realworld/v7_bench/build_inmem.sh --mt "$build_dir/inmem"
bench_bin="$build_dir/inmem/inmem_bench"

rounds=3
warmup=1
ultra_rounds=1
ultra_warmup=0
if [[ "$quick" -eq 1 ]]; then
  rounds=1
  warmup=0
fi

verify_cli_subset() {
  local label="$1"
  shift
  python3 - "$prism_bin" "$out_dir/cli_verify_${label}.csv" "$@" <<'PY'
import csv, hashlib, subprocess, sys, tempfile
from pathlib import Path

prism = sys.argv[1]
csv_out = Path(sys.argv[2])
files = [Path(p) for p in sys.argv[3:] if Path(p).is_file()]
assert files, "no files to verify"

def sha(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return hashlib.sha256(path_or_bytes).hexdigest()
    h = hashlib.sha256()
    with open(path_or_bytes, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

rows = []
with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    for src in files:
        want = sha(src)
        for mode, flags in [("v7_auto", ["--v7"]), ("v7_ultra", ["--ultra"])]:
            comp = td_p / f"{src.name}.{mode}.pzm"
            raw_in = src.read_bytes()
            r1 = subprocess.run([prism, "compress", *flags, "-", str(comp)], input=raw_in, check=True)
            r2 = subprocess.run([prism, "decompress", str(comp), "-"], capture_output=True, check=True)
            got = sha(r2.stdout)
            assert got == want and len(r2.stdout) == len(raw_in), f"SHA mismatch {src} {mode}"
            rows.append([src.name, mode, str(len(raw_in)), str(comp.stat().st_size), "true"])
with csv_out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "mode", "raw_bytes", "comp_bytes", "sha256_ok"])
    w.writerows(rows)
print(f"CLI fresh-process SHA-256 PASS: {len(rows)}/{len(rows)} ({csv_out})")
PY
}

summary="$out_dir/summary.md"
{
  echo "# Prism PZS v7 Cross-Architecture Reproduction"
  echo ""
  echo "Note: When executed via GitHub Actions (\`.github/workflows/bench_v7.yml\`), this is project-run CI, distinct from independent third-party human replication."
  echo ""
  echo "## Environment"
  echo '```text'
  cat "$env_file"
  echo '```'
  echo ""
} > "$summary"

if [[ "$suite" == "dev" || "$suite" == "all" ]]; then
  if [[ "$quick" -eq 1 ]]; then
    dev_dir="target/more-stations"
    dev_manifest="lab/realworld/speed/manifest.tsv"
    if [[ ! -d "$dev_dir" ]]; then
      python3 lab/realworld/production/fetch.py --manifest "$dev_manifest" "$dev_dir"
    fi
    "$bench_bin" --rounds "$rounds" --warmup "$warmup" --seed 42 --category tables_ctrl \
      --codecs v7:auto,v7:l6,table:6,lzx:3,zstd:3,br:5,lz4:1 \
      --manifest "$dev_manifest" --data-dir "$dev_dir" \
      --csv "$out_dir/dev_fast_tables_ctrl.csv" --summary "$out_dir/dev_fast_tables_ctrl.md"
    "$bench_bin" --rounds "$ultra_rounds" --warmup "$ultra_warmup" --seed 42 --category tables_ctrl \
      --codecs v7:l8,v7:ultra,v7:l10,zstd:19,zstd:22,br:11 \
      --manifest "$dev_manifest" --data-dir "$dev_dir" \
      --csv "$out_dir/dev_ultra_tables_ctrl.csv" --summary "$out_dir/dev_ultra_tables_ctrl.md"
    verify_cli_subset "dev_quick" "$dev_dir"/*
    {
      echo "## Dev Quick (\`tables_ctrl\`)"
      cat "$out_dir/dev_fast_tables_ctrl.md"
      cat "$out_dir/dev_ultra_tables_ctrl.md"
      echo ""
    } >> "$summary"
  else
    for pair in "speed:tables_ctrl:target/more-stations:table:6" "nontable:nontable:target/nontable:raster:6"; do
      IFS=: read -r mdir cat ddir legacy <<< "$pair"
      mp="lab/realworld/$mdir/manifest.tsv"
      [[ -d "$ddir" ]] || python3 lab/realworld/production/fetch.py --manifest "$mp" "$ddir"
      "$bench_bin" --rounds "$rounds" --warmup "$warmup" --seed 42 --category "$cat" \
        --codecs "v7:auto,v7:l6,$legacy,lzx:3,zstd:3,br:5,lz4:1" \
        --manifest "$mp" --data-dir "$ddir" \
        --csv "$out_dir/dev_fast_${cat}.csv" --summary "$out_dir/dev_fast_${cat}.md"
      "$bench_bin" --rounds "$ultra_rounds" --warmup "$ultra_warmup" --seed 42 --category "$cat" \
        --codecs "v7:l8,v7:ultra,v7:l10,$legacy,zstd:19,zstd:22,br:11" \
        --manifest "$mp" --data-dir "$ddir" \
        --csv "$out_dir/dev_ultra_${cat}.csv" --summary "$out_dir/dev_ultra_${cat}.md"
      {
        echo "## Dev (\`$cat\`)"
        cat "$out_dir/dev_fast_${cat}.md"
        cat "$out_dir/dev_ultra_${cat}.md"
        echo ""
      } >> "$summary"
    done
    verify_cli_subset "dev_tables_ctrl" target/more-stations/*
  fi
fi

if [[ "$suite" == "holdout-v1" || "$suite" == "all" ]]; then
  h1_dir="$out_dir/holdout-v1-data"
  h1_manifest="lab/realworld/holdout-v1/manifest.tsv"
  python3 lab/realworld/v7_bench/fetch_holdout_v1.py \
    --manifest "$h1_manifest" --out-dir "$h1_dir" \
    --dev-manifests lab/realworld/production/manifest.tsv lab/realworld/speed/manifest.tsv lab/realworld/nontable/manifest.tsv
  "$bench_bin" --rounds "$rounds" --warmup "$warmup" --seed 20261299 \
    --codecs v7:auto,v7:l6,zstd:3,br:5,lz4:1 \
    --manifest "$h1_manifest" --data-dir "$h1_dir" \
    --csv "$out_dir/holdout_v1_fast_t1.csv" --summary "$out_dir/holdout_v1_fast_t1.md"
  "$bench_bin" --threads "$mt_threads" --mt-dec --rounds "$rounds" --warmup "$warmup" --seed 20261299 \
    --codecs v7:auto,zstd:3 \
    --manifest "$h1_manifest" --data-dir "$h1_dir" \
    --csv "$out_dir/holdout_v1_fast_t${mt_threads}.csv" --summary "$out_dir/holdout_v1_fast_t${mt_threads}.md"
  "$bench_bin" --rounds "$ultra_rounds" --warmup "$ultra_warmup" --seed 20261299 \
    --codecs v7:l8,v7:ultra,v7:l10,zstd:19,zstd:22,br:11 \
    --manifest "$h1_manifest" --data-dir "$h1_dir" \
    --csv "$out_dir/holdout_v1_ultra.csv" --summary "$out_dir/holdout_v1_ultra.md"
  verify_cli_subset "holdout_v1" "$h1_dir"/*
  {
    echo "## \`holdout-v1\` (ST \`-T1\`)"
    cat "$out_dir/holdout_v1_fast_t1.md"
    echo ""
    echo "## \`holdout-v1\` (MT \`-T${mt_threads}\` + \`decompress_mt\`)"
    cat "$out_dir/holdout_v1_fast_t${mt_threads}.md"
    echo ""
    echo "## \`holdout-v1\` (Ultra)"
    cat "$out_dir/holdout_v1_ultra.md"
    echo ""
  } >> "$summary"
fi

echo "Reproduction complete: $summary"
