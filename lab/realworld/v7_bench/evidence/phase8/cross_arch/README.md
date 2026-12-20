# Phase 8 Cross-Architecture GitHub CI Scorecards (`bench_v7.yml`)

> **Replication status:** Project-run GitHub Actions CI (`workflow_dispatch`, portable release build without `-C target-cpu=native`), **distinct from independent third-party human replication**.

- **Frozen Commit:** `b1837e74b49de7d3ecd305486c67eddc71665297` (annotated tag `phase8-checkpoint` → `00ae3d2fbd04e1708d039bea56ba83f44a84c9b0`)
- **Workflow Runs:**
  - `Verify`: [`50684732604`](https://github.com/robzilla1738/prism/actions/runs/50684732604) — **PASS** (`arm64-codec` `3m18s`, `conformance` `5m36s`)
  - `Cross-Arch Benchmark (PZS v7)`: [`50684747489`](https://github.com/robzilla1738/prism/actions/runs/50684747489) — **PASS** (all 3 runners)
- **Previous Cross-Arch Archive:** Phase 7.2 (`f188785`, incl. Intel Xeon Platinum 8573C) remains preserved at [`../../phase7/cross_arch/README.md`](../../phase7/cross_arch/README.md).

## Runner Matrix (`rustc 1.100.1`, `zstd_cli v1.6.0`, 4 vCPU, ~16 GiB RAM)

| Directory | Runner | Vendor & Model | Native Libraries | Duration | CLI SHA-256 |
| --- | --- | --- | --- | ---: | ---: |
| [`ubuntu-22.04-x86_64/`](ubuntu-22.04-x86_64/) | `ubuntu-22.04` | `AuthenticAMD` — `AMD EPYC 9V74 80-Core Processor` | `libzstd=1.4.8` (no MT → `status=skipped_no_mt`), `libbrotli=1.0.9`, `liblz4=1.9.3`, `liblzma=5.2.5` | `4m38s` | `12/12` + `80/80` |
| [`ubuntu-24.04-x86_64/`](ubuntu-24.04-x86_64/) | `ubuntu-24.04` | `AuthenticAMD` — `AMD EPYC 9V74 80-Core Processor` | `libzstd=1.5.5`, `libbrotli=1.1.0`, `liblz4=1.9.4`, `liblzma=5.4.5` | `4m40s` | `12/12` + `80/80` |
| [`ubuntu-24.04-arm64/`](ubuntu-24.04-arm64/) | `ubuntu-24.04-arm` | `ARM` — `Neoverse-N2` | `libzstd=1.5.5`, `libbrotli=1.1.0`, `liblz4=1.9.4`, `liblzma=5.4.5` | `4m51s` | `12/12` + `80/80` |

*(Note: both x86-64 runners landed on `AMD EPYC 9V74` during run `50684747489`. Intel Xeon Platinum 8573C remains archived from `f188785` under `evidence/phase7/cross_arch/`.)*

## Cross-Arch Determinism & Summary

- **Bit-exact determinism:** **310/310** `v7:*` file×codec pairs produce identical `out_bytes` across all three runners (`0` mismatches).
- **CLI fresh-process SHA-256 verification:** **276/276 PASS** (`92/92` per runner).
- **Suite status:** `holdout-v1` is permanently reclassified as **dev/validation** (historical Phase 5 holdout).

| Suite (Raw B) | Codec | Out B (exact all 3) | Enc MB/s (22.04 / 24.04 / ARM) | Dec MB/s (22.04 / 24.04 / ARM) | Wins vs baseline |
| --- | --- | ---: | ---: | ---: | --- |
| `tables_ctrl` (3,938,825) | `v7:auto` | **40,148 (98.11×)** | **640.29 / 640.83 / 610.04** | **1,472.07 / 1,455.54 / 1,354.71** | `6/6` s+e, `3/6` j all 3 |
| `tables_ctrl` | `zstd:3` | 696,866 / 686,122 / 686,122 | 401.73 / 409.86 / 355.52 | 1,171.15 / 1,212.13 / 1,206.71 | — |
| `nontable` (6,381,581) | `v7:auto` | **2,937,269 (2.17×)** | 240.92 / 236.57 / 183.28 | 758.92 / 782.61 / 919.34 | `7–8/8` s, `3–4/8` s+e, **`1/8` j (ARM64)** vs `z3` |
| `holdout-v1` (29,194,632) | `v7:auto` ST | **8,325,023 (3.51×)** | 130.94 / 130.01 / 125.19 | 488.14 / 491.03 / 521.16 | `21–24/40` s, `0/40` s+e/j (`-T4`: `2/40` s+e on 24.04/ARM) |
| `holdout-v1` | `zstd:3` ST | 9,224,502 / 9,201,195 / 9,201,195 | 257.46 / 267.48 / 223.89 | 1,245.61 / 1,313.68 / 1,188.25 | — |
| `holdout-v1` ultra | **`v7:ultra`** | **6,948,354 (4.20×)** | **2.32 / 2.23 / 2.11** | 170.58 / 169.89 / 166.54 | **`-4.25%` vs `br:11` (`16/40` s+e, `1/40` j); `-9.16%` to `-9.48%` vs `z22` (`36/40` s, `3–6/40` s+e, `0/40` j)** |
| `holdout-v1` ultra | `v7:l10` | **6,940,056 (4.21×)** | 1.67 / 1.60 / 1.43 | 87.33 / 85.80 / 72.14 | **`-4.36%` vs `br:11` (`17/40` s, `13–15/40` s+e, `1/40` j)** |
| `holdout-v1` ultra | `v7:l8` | 7,267,552 (4.02×) | 2.79 / 2.70 / 2.53 | 320.22 / 318.95 / 342.92 | `+0.15%` vs `br:11` (`4/40` s+e, `1/40` j) |
| `holdout-v1` ultra | `br:11` | 7,256,566 (4.02×) | 0.68 / 0.67 / 0.68 | 411.77 / 404.51 / 420.39 | `v7:ultra` enc **`3.09–3.43×` faster** all 3 |
| `holdout-v1` ultra | `zstd:22` | 7,675,783 / 7,648,720 / 7,648,720 | 3.78 / 3.19 / 3.02 | 1,293.01 / 1,223.70 / 1,156.18 | `v7:ultra` traded enc speed vs Phase 7 (`3.67–4.22 MB/s`) for deeper `BLK_LZRC` density |

*(Caveat: Ubuntu 22.04 ships `libzstd 1.4.8` without `ZSTD_c_nbWorkers` support, so `holdout_v1_fast_t4.csv` skips `zstd:3` with explicit `status=skipped_no_mt` rather than silently falling back to ST; Ubuntu 24.04 ships `libzstd 1.5.5`, macOS M5 Max runs `libzstd 1.6.0`.)*
