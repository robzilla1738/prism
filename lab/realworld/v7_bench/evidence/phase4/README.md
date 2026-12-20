# Phase 4 Checkpoint Evidence (`PZS\x07`, `EXP-003`)

Frozen raw benchmark artifacts for the Phase 4 `phase4-checkpoint` commit (base commit `09e1f9d59570528dbce727b1a595e820db6e3e10`). All datasets here are **development/regression evidence only** (not unseen holdouts); `dev-extra` is synthetic/local dev data.

## Environment

- **Host:** Apple M5 Max (`arm64`, 18 cores), 128 GiB RAM (`137438953472` B), macOS `27.2.1` (Darwin `27.2.0`)
- **Toolchain:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)` (`~/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin`)
- **Python:** `3.15.3`
- **Competitor CLIs & Native Libraries:**
  - `zstd` / `libzstd`: `1.6.0`
  - `brotli` / `libbrotlienc` / `libbrotlidec`: `1.2.1`
  - `lz4` / `liblz4`: `1.11.1`
  - `xz` / `liblzma`: `5.8.5`
  - `gzip`: Apple `gzip 487.40.2`
  - `bzip2`: `1.0.8`

## Files

- **In-memory native library suite (`target/w-inmem/v7-p4/`, clean uncontended host, single-thread, CRC32C charged, zero hints/dicts):**
  - `fast_{tables_prod,tables_ctrl,nontable,web_dev,web_hold,silesia,dev_extra}.{csv,md}`
  - `ultra_{tables_prod,tables_ctrl,nontable,web_dev,web_hold,dev_extra}.{csv,md}`
  - Round counts: `fast_tables*`/`nontable`/`web_*` = `9r+1w`; `fast_dev_extra` = `5r+1w`; `fast_silesia`, `ultra_nontable`, `ultra_web_*`, `ultra_tables_ctrl` = `3r+1w`; `ultra_tables_prod`, `ultra_dev_extra` = `1r+0w`.
- **CLI end-to-end `stdin -> stdout` suite (`target/w-bench-p4/`, 14 files = `target/nontable` + `target/more-stations`, 13 codecs, `warmup=1`, `rounds=3`, `small_rounds=3`, `seed=20261220`, `usr_bin_time_l`):**
  - `scorecard.md`, `scorecard.json`, `raw_samples.csv`
  - `182/182` SHA-256 PASS, `182/182` unknown-size streaming decode PASS, `182/182` `size_spread_bytes == 0`.
  - Note: an unrelated background build (`AuxReleaseJobs`) overlapped `w-bench-p4`, so byte counts, SHA-256, determinism, and RSS are exact while CLI timing ratios should not be compared across runs.

## Reproduction Commands

```bash
export PATH="$HOME/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin:$PATH"

# 1. Workspace release tests (locked, offline)
CARGO_TARGET_DIR="$PWD/target/w-verifier" \
  cargo test --workspace --release --locked --offline

# 2. Standalone in-memory benchmark binary (links libzstd/libbrotli/liblz4/liblzma)
bash lab/realworld/v7_bench/build_inmem.sh --v7 target/w-inmem
# Run target/w-inmem/inmem_bench against target/field-fresh, target/more-stations,
# target/nontable, target/text.uZhazno8/{web,hold}, target/evidence/silesia.raw,
# and target/w-inmem/dev-extra (generated via lab/realworld/v7_bench/gen_dev_extra.py).

# 3. CLI end-to-end stdin -> stdout scorecard
python3 lab/realworld/v7_bench/bench_v7.py \
  --inputs target/nontable target/more-stations \
  --prism target/w-verifier/release/prism \
  --prism-modes prism-v1-6,prism-lzx-6,prism-table,prism-raster,prism-v7,prism-v7-ultra,zstd-3,zstd-19,zstd-22,brotli-5,brotli-11,gzip-6,lz4-1 \
  --warmup 1 --rounds 3 --small-rounds 3 \
  --out-dir target/w-bench-p4
```

See [docs/RESEARCH-JOURNAL.md](../../../../../docs/RESEARCH-JOURNAL.md) (`EXP-003`) for the full analyzed scorecard, counterexamples, and open pre-publication gates.
