# Phase 7 Checkpoint Evidence (`PZS\x07`, `EXP-006`)

Frozen raw benchmark artifacts for the Phase 7 `phase7-checkpoint` commit (branched from Phase 6 `phase6-checkpoint` = `e155950b5cb04fe48df6d98c40fa2174760df07f`). All datasets archived in this directory are **development/regression evidence only** (`dev_extra` is synthetic/local dev data reported separately from the 47/46 external realworld files). The newly acquired **1.284 GiB / 124-file `holdout-v2`** corpus (`../../holdout-v2/manifest.tsv`) remains strictly sealed until `phase7-checkpoint` is pushed!

## Environment & Host Condition

- **Host:** Apple M5 Max (`arm64`, 18 cores), 128 GiB RAM (`137438953472` B), macOS `27.2.1` (Darwin `27.2.0`)
- **Toolchain:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`
- **Competitor Libraries:** `libzstd 1.6.0`, `libbrotlienc/libbrotlidec 1.2.1`, `liblz4 1.11.1`, `liblzma 5.8.5`
- **Host load caveat:** `active_rustc_cargo: 0`, external non-cargo `load_before: { 10.71 11.99 12.08 } → load_after: { 9.29 10.22 11.06 }` (`zstd:3` on `silesia.raw` measured `482.83 / 1,773.50 MB/s`).

## Files (33 raw artifacts, 100% `roundtrip_ok=true`)

- `fast_{tables_prod,tables_ctrl,nontable,web_dev,web_hold,silesia,dev_extra}.{csv,md}` (`v7:auto` L3, `v7:l6` vs `zstd:3`/`lzx:*`/`br:5`/`lz4:1`; `376/376` roundtrips PASS)
- `ultra_{tables_prod,tables_ctrl,nontable,web_dev,web_hold,dev_extra}.{csv,md}` (`v7:l8`, `v7:ultra` L9 `bwt_cm` v4, `v7:l10` `min(rANS, EMA16)` vs `br:11`/`zstd:19`/`zstd:22`; `414/414` roundtrips PASS)
- `mt_silesia_t4.{csv,md}`, `mt_silesia_t4_mtdec.{csv,md}`, `mt_silesia_t8_mtdec.{csv,md}` (`v7:auto -T4/-T8` ST-dec and `--mt-dec` `decompress_mt` vs `zstd:3 -T4/-T8` on 211.94 MB `silesia.raw`)
- `vault_bench_results.json` (15-commit real repository history benchmark via `lab/realworld/v7_bench/vault_bench.py`: legacy PZM vs `--v7` vs `--ultra` vs `tar+zstd -3/-19` vs `git gc`)

## Reproduction Commands

```bash
bash lab/realworld/v7_bench/reproduce_anywhere.sh target/repro-out --suite all --threads 4
python3 lab/realworld/v7_bench/vault_bench.py --out target/w-vault/vault_bench_results.json
```

See [docs/RESEARCH-JOURNAL.md](../../../../../docs/RESEARCH-JOURNAL.md) (`EXP-006`) for the full verified scorecard, `P4 → P5 → P6 → P7` progression, `prism-vault` summary, and post-freeze `holdout-v2` evaluation plan.
