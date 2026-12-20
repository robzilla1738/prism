# Phase 6 Checkpoint Evidence (`PZS\x07`, `EXP-005`)

Frozen raw benchmark artifacts for the Phase 6 `phase6-checkpoint` commit (branched from Phase 5 `phase5-checkpoint` = `92ee1ece792773fb4bf190d9db40bcf612d28966`). All datasets here are **development/regression evidence only** (not unseen holdouts); `dev_extra` is synthetic/local dev data reported separately from the 47/46 external realworld files. `holdout-v1` remains strictly sealed as Phase 5's one-shot unseen evaluation (`../phase5/holdout_v1/`).

## Environment & Host Condition

- **Host:** Apple M5 Max (`arm64`, 18 cores), 128 GiB RAM (`137438953472` B), macOS `27.2.1` (Darwin `27.2.0`)
- **Toolchain:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)` (`~/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin`)
- **Python:** `3.15.3`
- **Competitor Libraries:** `libzstd 1.6.0`, `libbrotlienc/libbrotlidec 1.2.1`, `liblz4 1.11.1`, `liblzma 5.8.5`
- **Host load caveat:** `active_rustc_cargo: 0`, external non-cargo `load_before: { 11.98 11.08 11.93 } → load_after: { 10.00 10.86 11.50 }` (`zstd:3` on `silesia.raw` measured `443.48 MB/s` vs `472.85 MB/s` in Phase 5, `-6.2%`, so raw speeds carry slight shared-host variance while byte counts and within-run win ratios are exact).

## Files (32 raw artifacts from `target/w-inmem/v7-p6/`, 100% `roundtrip_ok=true`)

- `fast_{tables_prod,tables_ctrl,nontable,web_dev,web_hold,silesia,dev_extra}.{csv,md}` (`v7:auto` L3, `v7:l6` vs `zstd:3`/`lzx:*`/`br:5`/`lz4:1`; `376/376` roundtrips PASS)
- `ultra_{tables_prod,tables_ctrl,nontable,web_dev,web_hold,dev_extra}.{csv,md}` (`v7:l8`, `v7:ultra` L9 `bwt_cm` v3 `rANS`, `v7:l10` `min(rANS, EMA16)` vs `br:11`/`zstd:19`/`zstd:22`; `414/414` roundtrips PASS)
- `mt_silesia_t4.{csv,md}`, `mt_silesia_t4_mtdec.{csv,md}`, `mt_silesia_t8_mtdec.{csv,md}` (`v7:auto -T4/-T8` ST-dec and `--mt-dec` `decompress_mt` vs `zstd:3 -T4/-T8` on 211.94 MB `silesia.raw`)

## Reproduction Commands

```bash
export PATH="$HOME/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin:$PATH"

# 1. Workspace release tests (locked, offline)
CARGO_TARGET_DIR="$PWD/target/w-verifier" \
  cargo test --workspace --release --locked --offline

# 2. Standalone in-memory benchmark binary (with v7 + MT + --mt-dec support)
bash lab/realworld/v7_bench/build_inmem.sh --v7 --mt target/w-inmem

# 3. Showcase & web decoder verification
CARGO_TARGET_DIR="$PWD/target/w-verifier" \
  cargo build --release --locked --offline -p prism-cli
python3 samples/generate_showcase.py --verify-payloads --prism-bin "$PWD/target/w-verifier/release/prism"
node web/test_decoder.mjs
```

See [docs/RESEARCH-JOURNAL.md](../../../../../docs/RESEARCH-JOURNAL.md) (`EXP-005`) for the full verified scorecard, `P4 → P5 → P6` progression, honest counterexamples (including the `v7:l10` `arm64_bin.macho` `+30.8 KB` anomaly), and the 5 user-prioritized Phase 7 objectives.
