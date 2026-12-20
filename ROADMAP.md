# Prism Roadmap

Prism is an open-source (Apache-2.0) lossless compression engine and content-addressed storage workspace organized around four products: **Prism Core**, **Prism Vault**, **Prism Drive**, and **Prism Research**. The long-term research charter lives in [`docs/MOONSHOT.md`](docs/MOONSHOT.md).

## Current Status: **Level 1 — Competitive** *(Phase 8 Underway)*

Verified baseline: `42b1bf8` (`phase7-checkpoint` `bcc4d33` + hotfixes `effd225`, `f188785`). See [`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md) and [`lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md`](lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md).

| Product / Track | Shipped Baseline (`42b1bf8`) | Phase 8 Active Objective |
| --- | --- | --- |
| **General-purpose `v7:auto` vs `zstd-3`** | `-1.04%` bytes, `53/124` smaller, **`0/124` strict joint** on `holdout-v2`; `silesia.raw` `-T8` MT decode `5.75 GB/s` (`3.23×` vs `z3`) | Single-pass L1-hot `LzFast` + SIMD fast L3 audio/raster/table + speed-aware universal router |
| **Dense / Ultra (`v7:l8`, `v7:ultra`)** | `-1.97%` / `-3.09%` vs `br:11` (`-9.05%` vs `z22`), **`+0.82%` / `-0.63%` ex-`audio_pcm`** | Input-learned grammar/phrase coding + UTF-8 codepoint planes + `bwt_cm` v5 MLP decode + structural WASM |
| **Streaming `--v7`** | `+1.89%` size penalty (Phase 5) | `< 1%` breakthrough / `< 0.1%` moonshot via rolling cross-block history |
| **ML Tensors & Compressed Queries** | `numeric_vec` (ALP floats / int stride) | Lossless BF16/FP16/FP32/FP64 `tensor.rs` + zero-full-decomp `query.rs` |
| **Prism Vault** | `PV7P\x01` solid packs (`-18.7%` vs `git gc`), `91.4 ms` 1-file incremental | `< 15 ms` / `< 2 ms` commit path, similarity delta, GC, crash-recovery fault injection |
| **Prism Drive & Inspector** | Architectural motivation only | OS-aware `inspector.rs` + pure-Rust `PrismDrive` temp-fixture VFS engine (`docs/PRISM-DRIVE.md`) |
| **Prism Research & Ecosystem** | Manual experiments + `prism-ffi` (`.pzm` archive C ABI) | Autonomous MDL gap + Pareto discovery engine (`lab/prism_research/`), `v7` C ABI, Python/Go/`lzbench` adapters |
| **Reliability & Verification** | `310/310` cross-arch bit-exact (Intel/AMD/ARM CI), `v7_adversarial.rs` | Expanded differential tests, continuous fuzzing, independent third-party replication |

## Release-Candidate Gate (Every Phase)

1. Freeze candidate implementation & tag BEFORE opening fresh sealed holdout (`holdout-v3`, `2–5 GiB`, zero overlap with dev/`holdout-v1`/`holdout-v2`).
2. Pass full workspace tests, `v7_adversarial.rs`, cross-arch `verify.yml` + `bench_v7.yml`, and fresh-process CLI SHA-256 verification.
3. Publish uncontended Phase 8B scorecards covering all [`docs/MOONSHOT.md`](docs/MOONSHOT.md) §7 mandatory metrics (byte-weighted, equal-weight category, excl-largest, excl-each-category, tail percentiles, worst-10 regressions, memory-bandwidth %, RSS).
4. Preserve every failure publicly in [`docs/FAILED-EXPERIMENTS.md`](docs/FAILED-EXPERIMENTS.md); reclassify any inspected holdout permanently as dev/validation.
5. Never claim a breakthrough level beyond verified evidence ([`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md)).
