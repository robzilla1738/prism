# Prism Roadmap

Prism is an open-source (Apache-2.0) lossless compression engine and content-addressed storage workspace organized around five products: **Prism Core**, **Prism Vault**, **Prism Drive**, **Prism Search**, and **Prism Research**. The long-term research charter lives in [`docs/MOONSHOT.md`](docs/MOONSHOT.md).

## Current Status: **Level 1 — Competitive** *(Phase 12 + Prism Search v3 Frozen & Evaluated on Sealed 51/49 `5.258 GiB` `holdout-v7`)*

Verified baseline: **`497a83d` (`phase12-checkpoint`)** — `Verify` `50710971901` PASS, `bench_v7.yml` `50712410950` PASS (`310/310` strict `out_bytes` bit-exact across AMD EPYC 9V74 ×2 / ARM Neoverse-N2 — **7 cumulative CPU gens**, `276/276` CLI SHA-256), sealed 51/49 `holdout-v7` (`233` files, `5.258 GiB`, `2,155/2,155` `0` fail). See [`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md) and [`lab/realworld/v7_bench/evidence/phase12/holdout_v7/scorecard.md`](lab/realworld/v7_bench/evidence/phase12/holdout_v7/scorecard.md).

| Product / Track | Shipped Baseline (`497a83d`, `phase12-checkpoint`) | Phase 13 Next-Session Backlog |
| --- | --- | --- |
| **General-purpose `v7:auto` vs `zstd-3`** | Sealed 51/49 `holdout-v7`: **`-10.40%` (`p50=-1.30%`, eq `+47.72%*` / `-6.93%` ex-`raster_raw`), `+26.2%` e, `+54.9%` d, `154/233` sm, `25` j (`18` non-ML!)** (`21/22` leave-one-cat-out!); ex-ML (`2.575 GiB`) **`-6.74%`, `-1.4%` d, `-17.2%` e** | **BUG-009** (`piston_utc{32,24,16}.tga` `+6,064%` / `+4,634%` / `+1,994%`), **BUG-010** (`pydub_test-192khz-24bit.wav` `+33.91%`), close ex-ML speed gap (`bin_arm64`/`bin_x86_64`, `tables_csv_tsv`, `financial_ts`, `<= 4 MiB`), fix `bin_wasm` (`+0.80%`) & `prose` (`+0.68%`) |
| **Dense / Ultra (`v7:l8`, `v7:ultra`, `v7:l10`)** | **`BUG-008` FIXED** (`pdfjs_issue19517.pdf` **`336.7×` faster**; `holdout-v7` max enc `5.78 s`). **`v7:l8` wins ALL 3 axes vs `br:11` (first unseen! `-4.73%` / `-0.13%` ex-audio, `3.46×`/`3.09×` e, `+22.9%`/`+30.8%` d)**; `v7:ultra` **`-6.78%` / `-2.49%` ex-audio** (`3.17×` e) | Fix **`ghost_world-states.json`** (`+52.76%` vs `br:11` at `v7:ultra`); lift `v7:ultra` ST dec (`304.4 < 701.7 MB/s`, `-56.6%`) |
| **ML Tensors & Streaming RSS** | `holdout-v7`: **`7/7` sm, `7/7` strict joint, `-11.73%`** (`+151.5%` e, `+150.9%` d); `fast_h7_gt4m` `ru_maxrss` **`7.609 GB`** (`h6_gt4m` `7.989 GB`) | Cap multi-file sequential `ru_maxrss` (`7.609 GB`) via bounded workspace scratch / arena reuse |
| **Prism Vault (`PV7P\x02`)** | **All 3 modern modes beat both `.git/` & `restic 0.20.0`** (`159.42 MiB` logical): `--ultra` **`-19.3%` vs `.git/` (`-52.6%` vs `restic`, `sel_restore 48.7 ms` = `15.8×` `restic`, `1-file 51.7 ms`)**; `--v7 PVAE` `-2.22%` (**`+0.025%`** enc ovh, **`23.9×` `--changed/FullFsync` vs `restic`**); cold CLI `--changed` `16.90 ms` / `15.83 ms` `SyncData` / `12.14 ms` deferred | Passphrase prompt UX, sub-15 ms durable cold CLI path, optional `borg`/`kopia` comparison when installed |
| **Prism Search v3 (`prism search`)** | **`TableV2 (hash_join_agg)` beats `PyArrow/Parquet zstd` on ALL 3 axes (`294,201 B -30.44%`, `1.44×` build, `2.300 ms = 1.78×`, join `0.303 ms`)**; **`sync_changed_at` `50 µs` med** (`min 39 µs`, `flush=4.20 ms`); `PSFM` v2 `3.65 ms` (`3.15×` `rg`), `UnifiedFmIndex` **`4.19 ms` (`57.0×` `git grep`)** | Persistent neural/embedding retrieval option alongside char-3gram sketch; validate authenticated/crash-safe `sync_changed_at` caller contracts |
| **Prism Drive & Ecosystem** | Zero-clone `PrismDrive` hot read median **`-2.9%`** (mean `-2.2%`) + `inspector.rs` + refreshed [`bindings/dashboard/index.html`](bindings/dashboard/index.html) (`59` sources) | Mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp), `PZS\x07` `1.0` freeze |
| **Reliability & Verification** | `54/54` workspace suites (`358` pass, `0` real warnings), `v7_adversarial.rs` `7/7`, **`310/310` bit-exact across 7 CPU gens** | Continuous nightly `cargo-fuzz`, independent third-party human replication (`Level 3`), fresh sealed **`holdout-v8`** |

## Release-Candidate Gate (Every Phase)

1. Freeze candidate implementation & tag BEFORE opening fresh sealed holdout (`holdout-v8` for Phase 13, `>= 5 GiB`, zero overlap with dev/`holdout-v1..v7`).
2. Pass full workspace tests, `v7_adversarial.rs`, cross-arch `verify.yml` + `bench_v7.yml`, and fresh-process CLI SHA-256 verification.
3. Publish uncontended Phase 8B scorecards covering all [`docs/MOONSHOT.md`](docs/MOONSHOT.md) §7 mandatory metrics (byte-weighted, equal-weight category, excl-largest, excl-each-category, tail percentiles, worst-10 regressions, memory-bandwidth %, RSS).
4. Preserve every failure publicly in [`docs/FAILED-EXPERIMENTS.md`](docs/FAILED-EXPERIMENTS.md); reclassify any inspected holdout permanently as dev/validation.
5. Never claim a breakthrough level beyond verified evidence ([`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md)).
