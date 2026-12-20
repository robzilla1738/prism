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
| **Phase 8B.1 Dev / `dev-retrospective`** | `b1837e7` (`phase8-checkpoint`) | Clean uncontended dev 57, `silesia` ST+MT8, reclassified `holdout-v2` (`124/124` + `99/99`, `0` fail) | [`lab/realworld/v7_bench/evidence/phase8/dev_val/scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/dev_val/scorecard.md) |
| **Phase 8B.2 Vault & Drive** | `b1837e7` (`phase8-checkpoint`) | Clean uncontended 15-commit Vault (`PVM3+WAL`, ALL metadata) + `PrismDrive` hot-read | [`lab/realworld/v7_bench/evidence/phase8/vault/scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/vault/scorecard.md) |
| **Phase 8 Sealed `holdout-v3`** | `b1837e7` (`phase8-checkpoint`) | **207 unseen real files, `2.547 GiB`, 21 categories, `0` collisions, `0` failures** (`165` dense `<= 8 MiB` + `42` fast-only) + 4 MiB CSPRNG control | [`lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md) |
| **Phase 8 Cross-Arch CI** | `b1837e7` (`bench_v7.yml` `50684747489`) | AMD EPYC 9V74 (`ubuntu-22.04`, `24.04`), ARM Neoverse-N2 (`310/310` bit-exact, `276/276` CLI SHA-256) | [`lab/realworld/v7_bench/evidence/phase8/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase8/cross_arch/README.md) |
| **Phase 9B.1 Dev / `h3_devretro`** | `8928447` (`phase9-checkpoint`, pre-`#320`) | Clean uncontended dev 57, `silesia` ST+MT8 (`6.78 GB/s`), reclassified `holdout-v3` (`207/207` + `165/165`, `0` fail) | [`lab/realworld/v7_bench/evidence/phase9/dev_val/scorecard.md`](../lab/realworld/v7_bench/evidence/phase9/dev_val/scorecard.md) |
| **Phase 9B.2 Vault `PVAE` & Latency** | `8928447` (`phase9-checkpoint`) | Uncontended 15-commit Vault (plain + `PVAE` AEAD) + 600-file latency matrix + `PrismDrive` hot read | [`lab/realworld/v7_bench/evidence/phase9/vault/scorecard.md`](../lab/realworld/v7_bench/evidence/phase9/vault/scorecard.md) |
| **Phase 9 Sealed `holdout-v4`** | `8928447` (`phase9-checkpoint`) | **227 unseen real files, `4.187 GiB`, 22 categories, `0` collisions, `2,267/2,267` `0` fail** (`194` dense `<= 8 MiB` + `33` fast-only) + 4 MiB CSPRNG | [`lab/realworld/v7_bench/evidence/phase9/holdout_v4/scorecard.md`](../lab/realworld/v7_bench/evidence/phase9/holdout_v4/scorecard.md) |
| **Phase 9 Cross-Arch CI** | `8928447` (`bench_v7.yml` `50691468399`) | Intel Xeon 8573C, Intel Xeon 6975P-C, ARM Neoverse-N2 (`310/310` bit-exact, `276/276` CLI SHA-256) | [`lab/realworld/v7_bench/evidence/phase9/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase9/cross_arch/README.md) |

## Phase 9 Snapshot (`8928447` / `phase9-checkpoint`, Key Figures Only)

- **Sealed `holdout-v4` Fast (`227/227`, `4,496,165,914 B`, `2,267/2,267` `0` fail; `load_after` caveat `{6.57}→{28.01}`):** `v7:auto` **`2,590,088,183 B` (`-12.30%`, eq `-4.92%` vs `zstd:3` `2,953,305,992 B`), enc `1,042.45 > 733.97 MB/s` (`+42.0%`), dec `2,029.34 > 1,748.50 MB/s` (`+16.1%`)**, `96/227` sm, `12/227` j (`ml_tensors` `10/10` sm, **`9/10` j**, `-14.03%`; ex-`ml_tensors` `-2.69%`, `668.79 < 818.52` enc, `2,347.29 < 2,728.04` dec, `3` j). vs `lzfse:1`: **`-13.33%`, `5.63×` enc, `1.64×` dec, `47/227` j**.
- **Sealed `holdout-v4` Dense `<= 8 MiB` (`194/194`, `85,098,872 B`, `#320` fix verified):** `v7:l8` **`669.50 > 456.54 MB/s` dec (`+46.6%`)**, `2.86 > 0.85` enc (`3.36×`), `+1.92%` size; `v7:ultra` **`-0.53%`** (`+0.30%` ex-audio, `-5.34%` vs `z22`, `107/194` sm); `v7:l10` **`-0.65%`** (`+0.17%` ex-audio / `-0.06%` eq).
- **Cross-arch CI (`bench_v7.yml` `50691468399`, project-run CI):** `310/310` `v7:*` bit-exact across Xeon 8573C, Xeon 6975P-C, and Neoverse-N2; `276/276` CLI SHA-256 passes; `nontable` `8/8` smaller all 3; `holdout-v1` `v7:ultra` **`-4.39%` vs `br:11` (`3.80–3.96×` enc, `18/40` s+e)**, `v7:l10` **`-4.73%` (`20/40` s+e)**.
- **Vault & Drive (`dev` 15 commits, `83.8 MB` logical, `PVM3+WAL`):** `--ultra` **`-16.5%` vs total `.git/`** (`-24.8%` packs); `--v7 PVAE` **`+0.047%`** (`+1,413 B`); 600-file latency `14.24 ms` in-proc full-walk / `7.67–9.12 ms` warm `VaultSession` / `17.09 ms` cold CLI `--changed`.

## Phase 8 Historical Snapshot (`b1837e7` / `phase8-checkpoint`)

- **Sealed `holdout-v3` Fast (`207/207`, `2,735,102,925 B`, `0` fail):** `v7:auto` **`1,474,556,663 B` (`-8.81%`, eq-cat `-7.55%` vs `zstd:3` `1,617,072,996 B`)** @ **`592.71 / 1,704.2 MB/s`** vs `zstd:3` `589.32 / 1,706.7 MB/s` (`79/207` smaller, `20` s+e, **`16/207` strict joint**; ex-`ml_tensors` `-1.70%` / `10` j; ex-`audio_pcm` `-8.78%` / `10` j; `10/10` unseen HF `safetensors` `-13.61%`, `6` j). vs `lzfse:1`: **`-9.82%`, `3.58×` enc, `+17.3%` dec, `37/207` j**.
- **Sealed `holdout-v3` Dense `<= 8 MiB` (`165/165`, `132,225,630 B`, `0` fail):** `v7:l10` **`-4.62%`** vs `br:11` (`-3.04%` ex-audio, `61/165` sm, `18` j); `v7:ultra` **`-1.68%`** (`+0.05%` ex-audio, **`-5.79%` ex-`geojson_gis`**, `-6.62%` vs `z22`, `115/165` sm); `v7:l8` `-1.48%` (`+0.26%` ex-audio, **`780.9 > 597.2 MB/s` dec**, `17` j).
- **Cross-arch CI (`bench_v7.yml` `50684747489`, project-run CI):** `310/310` `v7:*` bit-exact matches, `276/276` CLI SHA-256 passes; `holdout-v1` `v7:ultra` **`6,948,354 B` (`-4.25%` vs `br:11`, `3.09–3.43×` faster enc; `-9.16%` to `-9.48%` vs `z22`)**; `v7:l10` `-4.36%` vs `br:11`.
- **Vault & Drive (`dev` 15 commits, `66.4 MB` logical, `PVM3+WAL`):** `--ultra` **`-11.2%` vs total `.git/`** (ALL metadata charged, packs `-19.2%`); `--v7` `1-file = 32.7 ms` (`2.0×` vs `git`); `PrismDrive` hot 256 KiB read `-11.8%` overhead.
- **Incompressible CSPRNG control (`4 MiB`, `seed=20261298`):** `v7:auto` `+18 B` @ `22,846.8 / 44,659.7 MB/s`, `v7:ultra` `45,797.3 MB/s` dec vs `zstd:3` `+106 B` @ `8,243.6 / 71,140.5 MB/s`, `lzfse:1` `+41,595 B` @ `320.8 / 1,209.1 MB/s`.

## Pre-Phase-8 Historical Snapshot (`bcc4d33` / `f188785`)

- **Sealed `holdout-v2` Fast (`123` passing / `1` fail, `1,363,142,063 B`):** `v7:auto` `807,005,986 B` (`1.69×`, `-1.04%` byte-wtd, `-3.63%` eq-cat vs `zstd:3` `815,471,759 B`) @ `620.85 / 1,671.53 MB/s` vs `zstd:3` `714.57 / 2,487.73 MB/s` (`53/124` smaller, `10/124` s+e, **`0/124` strict joint**).
- **Sealed `holdout-v2` Ultra `<= 8 MiB` (`99` files, `97,794,736 B`):** `v7:ultra` `42,998,005 B` (`2.27×`, `-3.09%` vs `br:11`, `-0.63%` ex-`audio_pcm`, `-9.05%` vs `z22`) @ `4.73 / 307.06 MB/s` (`36/99` s+e, `15/99` j vs `br:11`); `v7:l8` `43,496,487 B` (`-1.97%` vs `br:11`, **`+0.82%` ex-`audio_pcm`**) @ `3.64 / 625.23 MB/s` (`21/99` s+e, `15/99` j, `7/91` ex-audio).
- **Cross-arch `holdout-v1` (Intel / AMD / ARM):** `310/310` `v7:*` bit-exact matches, `276/276` CLI SHA-256 passes; `v7:ultra` `6,992,027 B` (`-3.65%` vs `br:11`, `6.1–6.4×` faster encode, `-8.59%` to `-8.91%` vs `z22`).
- **Incompressible CSPRNG control (`4 MiB`, `seed=20261298`):** `v7:auto` `+18 B` @ `18,265.9 / 42,242.1 MB/s`, `v7:l8` `45,059.8 MB/s` dec vs `zstd:3` `+106 B` @ `8,217.4 / 68,107.0 MB/s`.

*All benchmark methodology rules (warmups, bootstrap CI, equal-thread parity, RSS, streaming TTFB, and mandatory ablations) live in [`docs/RESEARCH-JOURNAL.md`](RESEARCH-JOURNAL.md) and [`docs/MOONSHOT.md`](MOONSHOT.md) §7.*
