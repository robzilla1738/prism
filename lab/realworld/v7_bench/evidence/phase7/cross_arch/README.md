# Cross-Architecture GitHub CI Scorecards (`bench_v7.yml`)

> **Replication status:** Project-run GitHub Actions CI (`workflow_dispatch`, portable release build without `-C target-cpu=native`), **distinct from independent third-party human replication**.

- **Commit:** `f1887858704b064530bf2b8b42859fccca46eb40` (parent `effd22504ea24395fd0f2a46c6545df6563ce480`, on `phase7-checkpoint` `bcc4d333689d449174c665d2c75ecf624c4c30b2`)
- **Workflow runs:**
  - `Verify`: [`50676184098`](https://github.com/robzilla1738/prism/actions/runs/50676184098) — **PASS** (`arm64-codec` `2m5s`, `conformance` `6m19s`)
  - `Cross-Arch Benchmark (PZS v7)`: [`50676185142`](https://github.com/robzilla1738/prism/actions/runs/50676185142) — **PASS** (all 3 runners)
  - Earlier `bench_v7.yml` runs caught and resolved 3 real bugs: `50673298486` (`reproduce_anywhere.sh` missing `--manifest`, fixed in `effd225`) and `50675057800` (`records.rs` `CopyPrev -> Raw` double-advance on `usgs_eq_2025_01.csv` stdin `--v7` + `inmem_bench.rs` `libzstd 1.4.8` no-MT panic, both fixed in `f188785`).

## Runner Matrix (`rustc 1.100.1`, `zstd_cli v1.6.0`, 4 vCPU, ~16 GiB RAM)

| Directory | Runner | Vendor & Model | Native Libraries | Duration | CLI SHA-256 |
| --- | --- | --- | --- | ---: | ---: |
| [`ubuntu-22.04-x86_64/`](ubuntu-22.04-x86_64/) | `ubuntu-22.04` | `GenuineIntel` — `INTEL(R) XEON(R) PLATINUM 8573C` | `libzstd=1.4.8` (no MT → `status=skipped_no_mt`), `libbrotli=1.0.9`, `liblz4=1.9.3`, `liblzma=5.2.5` | `4m24s` | `12/12` + `80/80` |
| [`ubuntu-24.04-x86_64/`](ubuntu-24.04-x86_64/) | `ubuntu-24.04` | `AuthenticAMD` — `AMD EPYC 9V74 80-Core Processor` | `libzstd=1.5.5`, `libbrotli=1.1.0`, `liblz4=1.9.4`, `liblzma=5.4.5` | `4m11s` | `12/12` + `80/80` |
| [`ubuntu-24.04-arm64/`](ubuntu-24.04-arm64/) | `ubuntu-24.04-arm` | `ARM` — `Neoverse-N2` | `libzstd=1.5.5`, `libbrotli=1.1.0`, `liblz4=1.9.4`, `liblzma=5.4.5` | `4m5s` | `12/12` + `80/80` |

## Cross-Arch Determinism & Summary

- **Bit-exact determinism:** **310/310** `v7:*` file×codec pairs produce identical `out_bytes` across Intel Xeon 8573C, AMD EPYC 9V74, and ARM Neoverse-N2.
- **CLI fresh-process SHA-256 verification:** **276/276 PASS** (`92/92` per runner, including `usgs_eq_2025_01.csv` stdin `--v7`).

| Suite (Raw B) | Codec | Out B (exact all 3) | Enc MB/s (I / A / ARM) | Dec MB/s (I / A / ARM) | Wins vs baseline |
| --- | --- | ---: | ---: | ---: | --- |
| `tables_ctrl` (3,938,825) | `v7:auto` | **40,148 (98.11×)** | **603.9 / 628.0 / 609.4** | **1,218.1 / 1,418.2 / 1,280.0** | `6/6` s+e all 3; j `5/6` I, `3/6` A/ARM |
| `tables_ctrl` | `zstd:3` | 696,866 / 686,122 / 686,122 | 351.4 / 411.3 / 364.8 | 962.4 / 1,226.7 / 1,212.2 | — |
| `nontable` (6,381,581) | `v7:auto` | **2,899,658 (2.20×)** | 180.5 / 209.6 / 166.7 | 460.3 / 563.7 / 588.9 | `7–8/8` s, `2–3/8` s+e, `0/8` j vs `z3` |
| `holdout-v1` (29,194,632) | `v7:auto` ST | **8,319,023 (3.51×)** | 103.2 / 121.4 / 116.5 | 411.2 / 455.8 / 482.0 | `19–22/40` s, `0/40` s+e/j (`-T4`: `2/40` s+e A/ARM) |
| `holdout-v1` | `zstd:3` ST | 9,224,502 / 9,201,195 / 9,201,195 | 229.4 / 267.4 / 223.8 | 1,069.6 / 1,326.8 / 1,198.1 | — |
| `holdout-v1` ultra | **`v7:ultra`** | **6,992,027 (4.18×)** | **3.67 / 4.19 / 4.22** | 129.2 / 160.6 / 162.7 | **`-3.65%` vs `br:11` (`14/40` s+e, `1/40` j); `-8.59%` to `-8.91%` vs `z22` (`31–32/40` s, `27–28/40` s+e, `0/40` j)** |
| `holdout-v1` ultra | `v7:l10` | **6,975,361 (4.19×)** | 3.54 / 4.09 / 4.01 | 63.0 / 77.1 / 64.1 | `-3.88%` vs `br:11` (`15/40` s+e, `1/40` j) |
| `holdout-v1` ultra | `br:11` | 7,256,566 (4.02×) | 0.57 / 0.68 / 0.69 | 300.5 / 387.4 / 406.2 | `v7:ultra` enc **`6.1–6.4×` faster** all 3 |
| `holdout-v1` ultra | `zstd:22` | 7,675,783 / 7,648,720 / 7,648,720 | 3.22 / 3.55 / 3.15 | 1,052.2 / 1,254.8 / 1,154.6 | `v7:ultra` enc faster than `z19` & `z22` all 3 |

*(Caveat: Ubuntu 22.04 ships `libzstd 1.4.8` without `ZSTD_c_nbWorkers` support, so `holdout_v1_fast_t4.csv` skips `zstd:3` with explicit `status=skipped_no_mt` rather than silently falling back to ST; Ubuntu 24.04 ships `libzstd 1.5.5`, macOS M5 Max runs `libzstd 1.6.0`.)*
