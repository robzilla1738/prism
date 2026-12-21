# Prism Roadmap

Prism is an open-source (Apache-2.0) lossless compression engine and content-addressed storage workspace organized around five products: **Prism Core**, **Prism Vault**, **Prism Drive**, **Prism Search**, and **Prism Research**. The long-term research charter lives in [`docs/MOONSHOT.md`](docs/MOONSHOT.md).

## Current Status: **Level 1 — Competitive** *(Phase 11 + Prism Search v2 Frozen & Evaluated on Sealed 50/50 `5.251 GiB` `holdout-v6`)*

Verified baseline: **`ede8292` (`phase11-checkpoint`)** — `Verify` `50704244084` PASS, `bench_v7.yml` `50704244020` PASS (`310/310` strict `out_bytes` bit-exact across AMD EPYC 9V45 / Intel Xeon 6975P-C / ARM Neoverse-N2 — **7 cumulative CPU gens**, `276/276` CLI SHA-256), sealed 50/50 `holdout-v6` (`234` files, `5.251 GiB`, `2,206/2,206` `0` fail). See [`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md) and [`lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md`](lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md).

| Product / Track | Shipped Baseline (`ede8292`, `phase11-checkpoint`) | Phase 12 Next Objective |
| --- | --- | --- |
| **General-purpose `v7:auto` vs `zstd-3`** | Sealed 50/50 `holdout-v6`: **`-13.70%` (`p50=-0.14%`), `+51.8%` e, `+53.0%` d, `15/234` j** (`21/22` leave-one-cat-out!); ex-ML (`2.620 GiB`) `-5.73%`, `-15.7%` e / `-3.3%` d; **ex-ML vs `lzfse:1` wins all 3 axes (`-8.78%`, `3.19×` e, `+5.7%` d)** | Close ex-ML `zstd:3` speed gap (`tables_csv_tsv`, `financial_ts`, `scientific_med_ind`, `multilingual_utf8`), `<= 4 MiB` overhead, `bin_wasm` (`+1.66%`), `ol_ch_bw.tif`, `sunpy_go15.fits`, `pqjava_nocolidx.parquet` |
| **Dense / Ultra (`v7:l8`, `v7:ultra`, `v7:l10`)** | `holdout-v6` (`182` `<= 8 MiB`): **`v7:ultra` `-0.77%` (`-0.83%` ex-audio — first unseen `< br:11`!)**; `v7:l10` `-1.24%` (`-1.32%` ex-audio); `v7:l8` **`971.7 > 496.1` dec (`+95.9%`)** | **URGENT:** fix **`pdfjs_issue19517.pdf` `153.6 s` `L8+` encode blowup** (+ `libsql_fuzzdata5.db` `5.9 s`, `ol_ufo_sighting.csv` `1.7 s`); lift `v7:ultra` ST dec (`392.9 < 496.1`) |
| **ML Tensors & Streaming RSS** | `holdout-v6`: **`6/6` sm, `6/6` strict joint, `-18.00%`** (`+195%` e, `+143%` d); standalone `hf_mxbai` RSS `6.02 → 2.59 GB`, `fast_h6_gt4m` `ru_maxrss` `5.124 GB` | Reduce multi-file sequential `ru_maxrss` (`5.124 GB`) via bounded workspace scratch |
| **Prism Vault** | `PVM3+WAL` + `PVAE\x01` + `DeferredFlush`: **all 3 modern modes beat both `.git/` & `restic 0.20.0`** (`--ultra -23.9%` vs `.git/` / **`-53.6%` vs `restic`**; `--v7 PVAE +0.033%`, **`24.5×` `--changed/FullFsync` vs `restic`**); cold CLI `--changed` **`16.84 ms` / `13.56 ms` deferred** | Passphrase prompt UX, sub-2 ms durable warm path, optional `borg`/`kopia` comparison when installed |
| **Prism Search v2 (`prism search`)** | CLI wired (`#![forbid(unsafe_code)]`), `PVAE`-encrypted `.prism/search/`, `PSFM` v2 **`3.62 ms` (`3.25×` `rg`) / `4.14%` pure ovh / `19.14 ms` `locate+snippets`**, `UnifiedFmIndex` **`4.18 ms` (`58.4×` `git grep` / `436×` `checkout+rg`)**, 53,940-row `hash_join` parity, `VaultSearchSession` **`2.20 ms` med (`min 1.64 ms`)** | Persistent neural/embedding retrieval option alongside char-3gram sketch; `inc600` median strictly `< 2 ms` |
| **Prism Drive & Ecosystem** | Zero-clone `PrismDrive` hot read median **`+4.4%`** (`< 5%`!) + `inspector.rs` + refreshed [`bindings/dashboard/index.html`](bindings/dashboard/index.html) | Mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp), `PZS\x07` `1.0` freeze |
| **Reliability & Verification** | `54/54` workspace suites (`352` pass, `0` real warnings), `v7_adversarial.rs` `6/6`, **`310/310` bit-exact across 7 CPU gens** | Continuous nightly `cargo-fuzz`, independent third-party human replication (`Level 3`), fresh sealed **`holdout-v7`** |

## Release-Candidate Gate (Every Phase)

1. Freeze candidate implementation & tag BEFORE opening fresh sealed holdout (`holdout-v7` for Phase 12, `>= 5 GiB`, zero overlap with dev/`holdout-v1..v6`).
2. Pass full workspace tests, `v7_adversarial.rs`, cross-arch `verify.yml` + `bench_v7.yml`, and fresh-process CLI SHA-256 verification.
3. Publish uncontended Phase 8B scorecards covering all [`docs/MOONSHOT.md`](docs/MOONSHOT.md) §7 mandatory metrics (byte-weighted, equal-weight category, excl-largest, excl-each-category, tail percentiles, worst-10 regressions, memory-bandwidth %, RSS).
4. Preserve every failure publicly in [`docs/FAILED-EXPERIMENTS.md`](docs/FAILED-EXPERIMENTS.md); reclassify any inspected holdout permanently as dev/validation.
5. Never claim a breakthrough level beyond verified evidence ([`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md)).
