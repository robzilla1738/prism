# Prism Roadmap

Prism is an open-source (Apache-2.0) lossless compression engine and content-addressed storage workspace organized around five products: **Prism Core**, **Prism Vault**, **Prism Drive**, **Prism Search**, and **Prism Research**. The long-term research charter lives in [`docs/MOONSHOT.md`](docs/MOONSHOT.md).

## Current Status: **Level 1 — Competitive** *(Phase 10 + Prism Search Frozen & Evaluated on Sealed `5.363 GiB` `holdout-v5`)*

Verified baseline: **`cf63f4a` (`phase10-checkpoint`)** — `Verify` `50697467966` PASS, `bench_v7.yml` `50697467895` PASS (`310/310` bit-exact across AMD EPYC 7763 / AMD EPYC 9V74 / ARM Neoverse-V3, `276/276` CLI SHA-256), sealed `holdout-v5` (`230` files, `5.363 GiB`, `2,067/2,067` `0` fail). See [`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md) and [`lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md`](lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md).

| Product / Track | Shipped Baseline (`cf63f4a`, `phase10-checkpoint`) | Phase 11 Next Objective |
| --- | --- | --- |
| **General-purpose `v7:auto` vs `zstd-3`** | Sealed `holdout-v5`: **`-9.22%`, `893.8 > 847.9` enc, `1,872.8 < 1,933.4` dec, `14/230` j (`8` non-ML)**; ex-largest **wins all 3 axes** (`-9.55%`); vs `lzfse:1` **`-10.33%`, `4.03×` enc, `+24.9%` dec, `50/230` j** | Fix `foundry_v111_linux_amd64.tar.gz` (`+5.68 MB`) & `orc_test_seek.orc` raw bailouts, `orc_date2038.jsonl` (`+419 KB`, >256 KiB window), `raylib_*.wav` (`+176–294%`), `excl. ml_tensors` L3 speed |
| **Dense / Ultra (`v7:l8`, `v7:ultra`, `v7:l10`)** | `holdout-v5` (`166` `<= 8 MiB`): `v7:l8` **`686.6 > 509.5` dec (`+34.8%`)**, `+1.03%`; `v7:ultra` **`-1.26%`** (`+0.16%` ex-audio, **`14` j / `9` non-audio**); **`v7:l10` `-1.51%` (`-0.13%` ex-audio WIN!)** | Wide CSVs (`oa_runways.csv +207 KB`), `pb_auxiliary.db`, `gpd_qgis_union.shp`, `pypdf_fontsampler.pdf`, `v7:ultra` ST dec (`262.4` vs `509.5 MB/s`) |
| **ML Tensors & Streaming RSS** | `holdout-v5`: **`8/8` sm, `6/8` strict joint, `-11.04%` (`-323.9 MB`)**; `tensor::compress_stream` built (`4.3/4.6 MiB` scratch) | Wire `tensor::compress_stream` into `router.rs` (`6.02 GB` RSS on `670 MB` `hf_mxbai`), close `hf_mxbai`/`hf_jina` speed gap |
| **Prism Vault** | `PVM3+WAL` + `PVAE\x01` + `DeferredFlush`: **all 3 modern modes `< .git/`** (`--ultra -18.9%`, **`2.55×` vs Git**); **`12.74 ms` in-proc full-walk / `7.92 ms` warm / `1.34 ms` min deferred** | Passphrase prompt UX, wire `/opt/homebrew/bin/restic` into `vault_bench.py`, sub-2 ms durable warm path |
| **Prism Search** | `crates/prism-search` (`#![forbid(unsafe_code)]`, `13/13` pass): `PSFM\x01` `-17.47%` < `z3` / **`2.09×` vs `rg`**, `TableV2` **`-30.44%` < `Parquet`**, `UnifiedFmIndex` **`31×` vs `git grep`** | AEAD-encrypted `.prism/search/` sidecars for `PVAE` vaults, larger `dim_csv` join parity fixture, delta-manifest caching (`inc600 < 2 ms`) |
| **Prism Drive & Ecosystem** | Pure-Rust `PrismDrive` prototype (median `+5.6%` hot read) + `inspector.rs` + standalone dashboard [`bindings/dashboard/index.html`](bindings/dashboard/index.html) | Mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp), `PZS\x07` `1.0` freeze |
| **Reliability & Verification** | `54/54` workspace suites (`345` pass, `0` real warnings), expanded `v7_adversarial.rs`, `310/310` bit-exact across 6 CPU gens | Continuous nightly `cargo-fuzz`, independent third-party human replication (`Level 3`), fresh sealed **`holdout-v6`** |

## Release-Candidate Gate (Every Phase)

1. Freeze candidate implementation & tag BEFORE opening fresh sealed holdout (`holdout-v6` for Phase 11, `>= 5 GiB`, zero overlap with dev/`holdout-v1..v5`).
2. Pass full workspace tests, `v7_adversarial.rs`, cross-arch `verify.yml` + `bench_v7.yml`, and fresh-process CLI SHA-256 verification.
3. Publish uncontended Phase 8B scorecards covering all [`docs/MOONSHOT.md`](docs/MOONSHOT.md) §7 mandatory metrics (byte-weighted, equal-weight category, excl-largest, excl-each-category, tail percentiles, worst-10 regressions, memory-bandwidth %, RSS).
4. Preserve every failure publicly in [`docs/FAILED-EXPERIMENTS.md`](docs/FAILED-EXPERIMENTS.md); reclassify any inspected holdout permanently as dev/validation.
5. Never claim a breakthrough level beyond verified evidence ([`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md)).
