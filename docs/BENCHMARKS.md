# Prism Benchmarks Index

Single index to all frozen, raw CSV evidence committed in this repository. Never quote numbers without linking to the underlying frozen commit and raw artifact. Detailed experiment logs live in [`docs/RESEARCH-JOURNAL.md`](RESEARCH-JOURNAL.md).

## Frozen Evidence Directory

| Checkpoint | Commit | Corpus Scope | Raw Evidence |
| --- | --- | --- | --- |
| **Phase 4** (`EXP-003`) | `cc4c37d` (`phase4-checkpoint`) | Dev / regression (57 files, 7 suites) | [`lab/realworld/v7_bench/evidence/phase4/`](../lab/realworld/v7_bench/evidence/phase4/) |
| **Phase 5** (`EXP-004`) | `92ee1ec` (`phase5-checkpoint`) | Dev (57 files) + **sealed `holdout-v1`** (40 files, 29.2 MB) | [`lab/realworld/v7_bench/evidence/phase5/`](../lab/realworld/v7_bench/evidence/phase5/) |
| **Phase 6** (`EXP-005`) | `e155950` (`phase6-checkpoint`) | Dev (57 files) + `silesia.raw` MT decode | [`lab/realworld/v7_bench/evidence/phase6/`](../lab/realworld/v7_bench/evidence/phase6/) |
| **Phase 7** (`EXP-006`) | `bcc4d33` (`phase7-checkpoint`) | Dev (57 files) + `prism-vault` 15-commit bench | [`lab/realworld/v7_bench/evidence/phase7/`](../lab/realworld/v7_bench/evidence/phase7/) |
| **Phase 7 Sealed `holdout-v2`** | `bcc4d33` (`phase7-checkpoint`) | **124 real files, `1.284 GiB`, 17 categories** *(incl. `owid_co2_data.csv` `roundtrip_ok=false` preserved honestly)* + 4 MiB CSPRNG control | [`lab/realworld/v7_bench/evidence/phase7/holdout_v2/scorecard.md`](../lab/realworld/v7_bench/evidence/phase7/holdout_v2/scorecard.md) |
| **Phase 7.2 Cross-Arch CI** | `f188785` (`bench_v7.yml` `50676185142`) | Intel Xeon 8573C, AMD EPYC 9V74, ARM Neoverse-N2 (`dev` + `holdout-v1` + CLI SHA-256) | [`lab/realworld/v7_bench/evidence/phase7/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase7/cross_arch/README.md) |
| **Phase 8 Frontier Audit** | `42b1bf8` (`audit_frontier.py`) | Programmatic recalculation of Phases 4–7 + excl-largest/excl-category ablations + worst-10 regressions | [`lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md`](../lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md) / [`.json`](../lab/realworld/v7_bench/evidence/phase8/frontier_baseline.json) |
| **Phase 8B.1 Dev / `dev-retrospective`** | `phase8-checkpoint` | Clean uncontended dev 57, `silesia` ST+MT8, reclassified `holdout-v2` (`124/124` + `99/99`, `0` fail) | [`lab/realworld/v7_bench/evidence/phase8/dev_val/scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/dev_val/scorecard.md) |
| **Phase 8B.2 Vault & Drive** | `phase8-checkpoint` | Clean uncontended 15-commit Vault (`PVM3+WAL`, ALL metadata) + `PrismDrive` hot-read | [`lab/realworld/v7_bench/evidence/phase8/vault/scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/vault/scorecard.md) |
| **Phase 8 Sealed `holdout-v3`** | *strictly sealed until `phase8-checkpoint` pushed* | `207` real files, `2.547 GiB`, `21` categories, `0` collisions | [`lab/realworld/holdout-v3/manifest.tsv`](../lab/realworld/holdout-v3/manifest.tsv) *(unopened)* |

## Pre-Phase-8 Snapshot (`bcc4d33` / `f188785`, Key Figures Only)

- **Sealed `holdout-v2` Fast (`123` passing / `1` fail, `1,363,142,063 B`):** `v7:auto` `807,005,986 B` (`1.69×`, `-1.04%` byte-wtd, `-3.63%` eq-cat vs `zstd:3` `815,471,759 B`) @ `620.85 / 1,671.53 MB/s` vs `zstd:3` `714.57 / 2,487.73 MB/s` (`53/124` smaller, `10/124` s+e, **`0/124` strict joint**).
- **Sealed `holdout-v2` Ultra `<= 8 MiB` (`99` files, `97,794,736 B`):** `v7:ultra` `42,998,005 B` (`2.27×`, `-3.09%` vs `br:11`, `-0.63%` ex-`audio_pcm`, `-9.05%` vs `z22`) @ `4.73 / 307.06 MB/s` (`36/99` s+e, `15/99` j vs `br:11`); `v7:l8` `43,496,487 B` (`-1.97%` vs `br:11`, **`+0.82%` ex-`audio_pcm`**) @ `3.64 / 625.23 MB/s` (`21/99` s+e, `15/99` j, `7/91` ex-audio).
- **Cross-arch `holdout-v1` (Intel / AMD / ARM):** `310/310` `v7:*` bit-exact matches, `276/276` CLI SHA-256 passes; `v7:ultra` `6,992,027 B` (`-3.65%` vs `br:11`, `6.1–6.4×` faster encode, `-8.59%` to `-8.91%` vs `z22`).
- **Incompressible CSPRNG control (`4 MiB`, `seed=20261298`):** `v7:auto` `+18 B` @ `18,265.9 / 42,242.1 MB/s`, `v7:l8` `45,059.8 MB/s` dec vs `zstd:3` `+106 B` @ `8,217.4 / 68,107.0 MB/s`.

*All benchmark methodology rules (warmups, bootstrap CI, equal-thread parity, RSS, streaming TTFB, and mandatory ablations) live in [`docs/RESEARCH-JOURNAL.md`](RESEARCH-JOURNAL.md) and [`docs/MOONSHOT.md`](MOONSHOT.md) §7.*
