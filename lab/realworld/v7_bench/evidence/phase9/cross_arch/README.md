# Phase 9 Cross-Architecture GitHub CI Scorecards (`bench_v7.yml`)

> **Replication status:** Project-run GitHub Actions CI (`workflow_dispatch`, portable release build without `-C target-cpu=native`), **distinct from independent third-party human replication**.

- **Frozen Commit:** `892844768f38d2ac1ea0ce59e9da480772d8c278` (annotated tag `phase9-checkpoint` → `1c2bd7b907f5bb9cc767c9619441ea516a7c9cfd`)
- **Workflow Runs:**
  - `Verify`: [`50691461845`](https://github.com/robzilla1738/prism/actions/runs/50691461845) — **PASS** (`arm64-codec` `2m52s`, `conformance` `8m16s`)
  - `Cross-Arch Benchmark (PZS v7)`: [`50691468399`](https://github.com/robzilla1738/prism/actions/runs/50691468399) — **PASS** (all 3 runners)
- **Previous Cross-Arch Archives:** Phase 7.2 (`f188785`, [`../../phase7/cross_arch/README.md`](../../phase7/cross_arch/README.md)) and Phase 8 (`b1837e7`, [`../../phase8/cross_arch/README.md`](../../phase8/cross_arch/README.md)).

## Runner Matrix (`rustc 1.100.1`, `zstd_cli v1.6.0`, 4 vCPU, ~16 GiB RAM)

| Directory | Runner | Vendor & Model | Native Libraries | Duration | CLI SHA-256 |
| --- | --- | --- | --- | ---: | ---: |
| [`ubuntu-22.04-x86_64/`](ubuntu-22.04-x86_64/) | `ubuntu-22.04` | `GenuineIntel` — `INTEL(R) XEON(R) PLATINUM 8573C` | `libzstd=1.4.8` (no MT → `status=skipped_no_mt`), `libbrotli=1.0.9`, `liblz4=1.9.3`, `liblzma=5.2.5` | `5m11s` | `12/12` + `80/80` |
| [`ubuntu-24.04-x86_64/`](ubuntu-24.04-x86_64/) | `ubuntu-24.04` | `GenuineIntel` — `Intel(R) Xeon(R) 6975P-C` | `libzstd=1.5.5`, `libbrotli=1.1.0`, `liblz4=1.9.4`, `liblzma=5.4.5` | `4m48s` | `12/12` + `80/80` |
| [`ubuntu-24.04-arm64/`](ubuntu-24.04-arm64/) | `ubuntu-24.04-arm` | `ARM` — `Neoverse-N2` | `libzstd=1.5.5`, `libbrotli=1.1.0`, `liblz4=1.9.4`, `liblzma=5.4.5` | `4m31s` | `12/12` + `80/80` |

*(AMD EPYC 9V74 remains archived from Phase 7.2 `f188785` and Phase 8 `b1837e7`.)*

## Cross-Arch Determinism & Summary

- **Bit-exact determinism:** **310/310** `v7:*` file×codec pairs produce identical `out_bytes` across Intel Xeon 8573C, Intel Xeon 6975P-C, and ARM Neoverse-N2 (`0` mismatches).
- **CLI fresh-process SHA-256 verification:** **276/276 PASS** (`92/92` per runner).
- **Suite status:** `holdout-v1` is permanently reclassified as **dev/validation** (historical Phase 5 holdout).

| Suite (Raw B) | Codec | Out B (exact all 3) | Enc MB/s (8573C / 6975P / ARM) | Dec MB/s (8573C / 6975P / ARM) | Wins vs baseline |
| --- | --- | ---: | ---: | ---: | --- |
| `tables_ctrl` (3,938,825) | `v7:auto` | **40,148 (98.11×)** | **662.31 / 793.06 / 627.55** | **1,429.03 / 1,603.17 / 1,352.39** | `6/6` s+e; **`5/6`, `4/6`, `3/6` j** |
| `tables_ctrl` | `zstd:3` | 696,866 / 686,122 / 686,122 | 388.96 / 457.15 / 358.77 | 1,105.95 / 1,268.22 / 1,223.12 | — |
| `nontable` (6,381,581) | `v7:auto` | **2,924,123 (2.18×)** | 236.81 / 260.68 / 185.77 | 732.32 / 744.35 / 894.99 | **`8/8` s all 3**, `3–4/8` s+e, **`1/8` j (ARM64)** vs `z3` |
| `holdout-v1` (29,194,632) | `v7:auto` ST | **8,270,817 (3.53×)** | 142.82 / 156.96 / 138.70 | 498.71 / 567.89 / 541.24 | `21–27/40` s, `0–4/40` s+e, `0/40` j (`-T4`: **`1/40` j on ARM64**) |
| `holdout-v1` | `zstd:3` ST | 9,224,502 / 9,201,195 / 9,201,195 | 261.23 / 302.43 / 224.06 | 1,191.43 / 1,418.01 / 1,215.04 | — |
| `holdout-v1` ultra | **`v7:ultra`** | **6,938,329 (4.21×)** | **2.46 / 2.70 / 2.69** | 126.72 / 146.63 / 135.66 | **`-4.39%` vs `br:11` (`18/40` s+e, `1/40` j); `-9.29%` to `-9.61%` vs `z22` (`36/40` s, `6–8/40` s+e, `0/40` j)** |
| `holdout-v1` ultra | `v7:l10` | **6,913,061 (4.22×)** | 2.19 / 2.39 / 2.34 | 72.19 / 82.33 / 69.59 | **`-4.73%` vs `br:11` (`20/40` s+e, `1/40` j)** |
| `holdout-v1` ultra | `v7:l8` | 7,267,552 (4.02×) | 2.45 / 2.70 / 2.72 | 307.47 / 341.59 / 347.30 | `+0.15%` vs `br:11` (`4/40` s+e, `1/40` j; `#320` fast dec preserved) |
| `holdout-v1` ultra | `br:11` | 7,256,566 (4.02×) | 0.63 / 0.68 / 0.71 | 349.28 / 396.02 / 430.19 | `v7:ultra` enc **`3.80–3.96×` faster** all 3 |
| `holdout-v1` ultra | `zstd:22` | 7,675,783 / 7,648,720 / 7,648,720 | 3.50 / 3.46 / 3.43 | 1,145.14 / 1,310.20 / 1,195.88 | `v7:ultra` gained both size & enc speed vs Phase 8 |

*(Caveat: Ubuntu 22.04 ships `libzstd 1.4.8` without `ZSTD_c_nbWorkers` support, so `holdout_v1_fast_t4.csv` skips `zstd:3` with explicit `status=skipped_no_mt` rather than silently falling back to ST; Ubuntu 24.04 ships `libzstd 1.5.5`, macOS M5 Max runs `libzstd 1.6.0`.)*
