# Prism Roadmap

Prism is an open-source (Apache-2.0) lossless compression engine and content-addressed storage workspace organized around four products: **Prism Core**, **Prism Vault**, **Prism Drive**, and **Prism Research**. The long-term research charter lives in [`docs/MOONSHOT.md`](docs/MOONSHOT.md).

## Current Status: **Level 1 — Competitive** *(Phase 8 Frozen & Evaluated on Sealed `holdout-v3`)*

Verified baseline: **`b1837e7` (`phase8-checkpoint`)** — `Verify` `50684732604` PASS, `bench_v7.yml` `50684747489` PASS (`310/310` bit-exact, `276/276` CLI SHA-256), sealed `holdout-v3` (`207` files, `2.547 GiB`, `0` failures). See [`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md) and [`lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md`](lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md).

| Product / Track | Shipped Baseline (`b1837e7`, `phase8-checkpoint`) | Phase 9 Next Objective |
| --- | --- | --- |
| **General-purpose `v7:auto` vs `zstd-3`** | Sealed `holdout-v3`: **`-8.81%` bytes, enc `592.71 > 589.32 MB/s`, `16/207` strict joint** (`79/207` sm; ex-`ml_tensors` `-1.70%` / `10` j); `silesia.raw` `-T8` MT dec `6.56 GB/s` (`3.40×` vs `z3`) | Fix `fastapi_src.tar` (`+1.72 MB`), `scipy_test_44k_i32_le.wav` (`+346%`), `pfm` (`+298%`), `wasm`, and push strict joint wins broadly beyond `16/207` |
| **Dense / Ultra (`v7:l8`, `v7:ultra`, `v7:l10`)** | `holdout-v3` (`165` `<= 8 MiB`): `v7:l10` **`-4.62%`** vs `br:11` (`-3.04%` ex-audio); `v7:ultra` `-1.68%` (`+0.05%` ex-audio, `-5.79%` ex-`geojson_gis`, `-6.62%` vs `z22`); `v7:l8` `-1.48%` (`+0.26%` ex-audio, `780.9 > 597.2` dec) | Fix `L9` vs `L10` gap (`tailwind_2219.min.css +36.3%` vs `-4.5%`, `ne_10m_time_zones +42.6%` vs `+1.5%`), tiny `source_code +8.21%`, `> 8 MiB` ultra coverage, `bwt_cm` dec `450+ MB/s` |
| **ML Tensors & Compressed Queries** | `10/10` unseen HF `safetensors`: **`-13.61%`, `796.2 > 620.0` enc, `6/10` strict joint**; `prism query` live (`query.rs`) | Expand tensor quantization/layout guards (`quickdraw_house.npy +237 KB`) and push `prism query` pushdown predicates |
| **Prism Vault** | `PVM3+WAL`: `--ultra` **`-11.2%` vs total `.git/`** (ALL metadata charged), `1-file = 32.7 ms` (`2.0×` vs `git`), `restore = 275.5 ms` (`9.5×` vs `tar+zstd -3`) | Drive cold-CLI `32.7 ms` toward `< 15 ms` / `< 2 ms`, add encryption at rest, benchmark vs `restic`/`borg`/`kopia` |
| **Prism Drive & Inspector** | Pure-Rust `PrismDrive` prototype (`drive.rs`, `-11.8%` hot 256 KiB read overhead) + read-only `inspector.rs` | Mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp) |
| **Prism Research & Ecosystem** | `lab/prism_research/` (MDL gap, discovery engine, CDC delta sync) + `prism-ffi` v7 C ABI + `bindings/{c,python,go,lzbench,wasm}` | Wire `PZS\x07` `1.0` freeze, scale autonomous transform discovery, external packaging |
| **Reliability & Verification** | `49/49` workspace suites (`320` pass), `v7_adversarial.rs`, `310/310` cross-arch bit-exact (`b1837e7` & `f188785`) | Continuous nightly `cargo-fuzz` / libFuzzer, independent third-party human replication (`Level 3`), fresh sealed `holdout-v4` |

## Release-Candidate Gate (Every Phase)

1. Freeze candidate implementation & tag BEFORE opening fresh sealed holdout (`holdout-v4` for Phase 9, `>= 2–5 GiB`, zero overlap with dev/`holdout-v1..v3`).
2. Pass full workspace tests, `v7_adversarial.rs`, cross-arch `verify.yml` + `bench_v7.yml`, and fresh-process CLI SHA-256 verification.
3. Publish uncontended Phase 8B scorecards covering all [`docs/MOONSHOT.md`](docs/MOONSHOT.md) §7 mandatory metrics (byte-weighted, equal-weight category, excl-largest, excl-each-category, tail percentiles, worst-10 regressions, memory-bandwidth %, RSS).
4. Preserve every failure publicly in [`docs/FAILED-EXPERIMENTS.md`](docs/FAILED-EXPERIMENTS.md); reclassify any inspected holdout permanently as dev/validation.
5. Never claim a breakthrough level beyond verified evidence ([`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md)).
