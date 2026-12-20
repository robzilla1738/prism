# Prism Roadmap

Prism is an open-source (Apache-2.0) lossless compression engine and content-addressed storage workspace organized around four products: **Prism Core**, **Prism Vault**, **Prism Drive**, and **Prism Research**. The long-term research charter lives in [`docs/MOONSHOT.md`](docs/MOONSHOT.md).

## Current Status: **Level 1 — Competitive** *(Phase 9 Frozen & Evaluated on Sealed `holdout-v4`)*

Verified baseline: **`8928447` (`phase9-checkpoint`)** — `Verify` `50691461845` PASS, `bench_v7.yml` `50691468399` PASS (`310/310` bit-exact across Xeon 8573C / 6975P-C / Neoverse-N2, `276/276` CLI SHA-256), sealed `holdout-v4` (`227` files, `4.187 GiB`, `2,267/2,267` `0` fail). See [`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md) and [`lab/realworld/v7_bench/evidence/phase9/holdout_v4/scorecard.md`](lab/realworld/v7_bench/evidence/phase9/holdout_v4/scorecard.md).

| Product / Track | Shipped Baseline (`8928447`, `phase9-checkpoint`) | Phase 10 Next Objective |
| --- | --- | --- |
| **General-purpose `v7:auto` vs `zstd-3`** | Sealed `holdout-v4`: **all 3 aggregate axes won** (`-12.30%`, `1,042.5 > 734.0` enc, `2,029.3 > 1,748.5` dec, `12/227` j; ex-`ml_tensors` `-2.69%`, `668.8 < 818.5` enc); `silesia.raw` `-T8` `6.78 GB/s` (`3.50×`, `-0.27%`) | Fix `difft_x64_archive.tar.gz` raw bailout (`+670 KB`), `hf_qwen25_05b` `7.89 GiB` RSS, `excl. ml_tensors` L3 speed, `oiio_g08*.bmp` / `pillow_16_bit_binary.pgm` |
| **Dense / Ultra (`v7:l8`, `v7:ultra`, `v7:l10`)** | `holdout-v4` (`194` `<= 8 MiB`, `#320`): `v7:l8` **`669.5 > 456.5` dec (`+46.6%`)**, `+1.92%`; `v7:ultra` `-0.53%` (`+0.30%` ex-audio, `-5.34%` vs `z22`); `v7:l10` `-0.65%` (`+0.17%` ex-audio) | Fix `skimg_astronaut_GRAY_hog_*.npy` (`+347 KB`), `sakila_master.db` (`+130.5 KB`), small `source_code` (`+10.8%`), `BwtCm` ST dec `450+ MB/s` |
| **ML Tensors & Compressed Queries** | `holdout-v4`: **`10/10` sm, `9/10` strict joint, `-14.03%` (`-351.1 MB`), `1,398.9 / 1,911.3` vs `700.9 / 1,502.5`** | Cap streaming/in-mem RSS `<= 2–3×` raw on `>= 1 GiB` models |
| **Prism Vault** | `PVM3+WAL` + **`PVAE\x01` RFC 8439 AEAD (`+0.047%`)**: `--ultra` **`-16.5%` vs total `.git/`**; `14.24 ms` in-proc full-walk / `7.67–9.12 ms` warm / `17.09 ms` cold CLI `--changed` | Passphrase prompt UX, sub-2 ms warm durability on Linux/macOS, benchmark vs `restic`/`borg`/`kopia` |
| **Prism Drive & Inspector** | Pure-Rust `PrismDrive` prototype (median `+1.8%` hot 256 KiB read overhead) + read-only `inspector.rs` | Mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp) |
| **Prism Research & Ecosystem** | `lab/prism_research/` + standalone raw-evidence dashboard [`bindings/dashboard/index.html`](bindings/dashboard/index.html) + `prism-ffi` v7 C ABI | Wire `PZS\x07` `1.0` freeze, scale autonomous transform discovery, external packaging |
| **Reliability & Verification** | `50/50` workspace suites (`329` pass, `0` real warnings), `v7_adversarial.rs`, `310/310` bit-exact across 4 CPU gens | Continuous nightly `cargo-fuzz`, independent third-party human replication (`Level 3`), fresh sealed `holdout-v5` |

## Release-Candidate Gate (Every Phase)

1. Freeze candidate implementation & tag BEFORE opening fresh sealed holdout (`holdout-v5` for Phase 10, `>= 3–5 GiB`, zero overlap with dev/`holdout-v1..v4`).
2. Pass full workspace tests, `v7_adversarial.rs`, cross-arch `verify.yml` + `bench_v7.yml`, and fresh-process CLI SHA-256 verification.
3. Publish uncontended Phase 8B scorecards covering all [`docs/MOONSHOT.md`](docs/MOONSHOT.md) §7 mandatory metrics (byte-weighted, equal-weight category, excl-largest, excl-each-category, tail percentiles, worst-10 regressions, memory-bandwidth %, RSS).
4. Preserve every failure publicly in [`docs/FAILED-EXPERIMENTS.md`](docs/FAILED-EXPERIMENTS.md); reclassify any inspected holdout permanently as dev/validation.
5. Never claim a breakthrough level beyond verified evidence ([`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md)).
