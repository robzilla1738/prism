# Phase 5 Checkpoint Evidence (`PZS\x07`, `EXP-004`)

Frozen raw benchmark artifacts for the Phase 5 `phase5-checkpoint` commit (branched from Phase 4 `phase4-checkpoint` = `cc4c37df220eeb34a20580d1019f44deb3b99eee`). All datasets here are **development/regression evidence only** (not unseen holdouts); `dev-extra` is synthetic/local dev data reported separately from the 47/46 external realworld files.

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

- **In-memory native library suite (`target/w-inmem/v7-p5/`, clean uncontended host, CRC32C charged, zero hints/static dicts, `v7_mt=true`):**
  - `fast_{tables_prod,tables_ctrl,nontable,web_dev,web_hold,silesia,dev_extra}.{csv,md}` (`v7:auto` L3, `v7:l6` vs `zstd:3`/`lzx:*`/`br:5`/`lz4:1`)
  - `ultra_{tables_prod,tables_ctrl,nontable,web_dev,web_hold,dev_extra}.{csv,md}` (`v7:l8` fast-decode dense, `v7:ultra` L9 w/ `BwtCm` vs `br:11`/`zstd:19`/`zstd:22`)
  - `silesia_l8.{csv,md}` (`v7:l8`, `v7:ultra` vs `zstd:3`, `zstd:19` on 211.94 MB `silesia.raw`, 1r+0w)
  - `mt_silesia_{t4,t8}.{csv,md}` (`v7:auto -T4/-T8` vs `zstd:3 -T4/-T8` on 211.94 MB `silesia.raw`, 3r+1w)
- **CLI end-to-end `stdin -> stdout` suite (`cli_stream/`, copied from `target/w-bench-p5/`):**
  - `scorecard.md`, `scorecard.json`, `raw_samples.csv` (14 files = `target/nontable` + `target/more-stations`, 13 codecs, `warmup=1`, `rounds=3`, `small_rounds=3`, `usr_bin_time_l`).

## Reproduction Commands

```bash
export PATH="$HOME/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin:$PATH"

# 1. Workspace release tests (locked, offline)
CARGO_TARGET_DIR="$PWD/target/w-verifier" \
  cargo test --workspace --release --locked --offline

# 2. Standalone in-memory benchmark binary (with v7 + MT support)
bash lab/realworld/v7_bench/build_inmem.sh --v7 --mt target/w-inmem

# 3. CLI end-to-end stdin -> stdout scorecard
python3 lab/realworld/v7_bench/bench_v7.py \
  --inputs target/nontable target/more-stations \
  --prism target/w-verifier/release/prism \
  --prism-modes prism-v1-6,prism-lzx-6,prism-table,prism-raster,prism-v7,prism-v7-ultra,zstd-3,zstd-19,zstd-22,brotli-5,brotli-11,gzip-6,lz4-1 \
  --warmup 1 --rounds 3 --small-rounds 3 \
  --out-dir target/w-bench-p5
```

See [docs/RESEARCH-JOURNAL.md](../../../../../docs/RESEARCH-JOURNAL.md) (`EXP-004`) for the full analyzed scorecard, equal-transform control summary, honest counterexamples, and Phase 6 roadmap.
