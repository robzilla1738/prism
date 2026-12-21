# Phase 10 Cross-Architecture GitHub CI Scorecards (`bench_v7.yml`)

> **Replication status:** Project-run GitHub Actions CI (`workflow_dispatch`, portable release build without `-C target-cpu=native`), **distinct from independent third-party human replication**.

- **Frozen Commit:** `cf63f4a2230190a03e6f65ac9cc511fd78bee1a9` (annotated tag `phase10-checkpoint` → `142df1224ba688c05f50be9936f4d35d6921b8ea`)
- **Workflow Runs:**
  - `Verify`: [`50697467966`](https://github.com/robzilla1738/prism/actions/runs/50697467966) — **PASS** (`arm64-codec` `2m46s`, `conformance` `7m20s`)
  - `Cross-Arch Benchmark (PZS v7)`: [`50697467895`](https://github.com/robzilla1738/prism/actions/runs/50697467895) — **PASS** (all 3 runners)
- **Previous Cross-Arch Archives:** Phase 7.2 (`f188785`, [`../../phase7/cross_arch/README.md`](../../phase7/cross_arch/README.md)), Phase 8 (`b1837e7`, [`../../phase8/cross_arch/README.md`](../../phase8/cross_arch/README.md)), and Phase 9 (`8928447`, [`../../phase9/cross_arch/README.md`](../../phase9/cross_arch/README.md)).

## Runner Matrix (`rustc 1.100.1`, `zstd_cli v1.6.0`, 4 vCPU, ~16 GiB RAM)

| Directory | Runner | Vendor & Model | Native Libraries | Duration | CLI SHA-256 |
| --- | --- | --- | --- | ---: | ---: |
| [`bench-v7-ubuntu-22.04-x86_64/`](bench-v7-ubuntu-22.04-x86_64/) | `ubuntu-22.04` | `AuthenticAMD` — `AMD EPYC 7763 64-Core Processor` | `libzstd=1.4.8` (no MT → `status=skipped_no_mt`), `libbrotli=1.0.9`, `liblz4=1.9.3`, `liblzma=5.2.5` | `4m55s` | `12/12` + `80/80` |
| [`bench-v7-ubuntu-24.04-x86_64/`](bench-v7-ubuntu-24.04-x86_64/) | `ubuntu-24.04` | `AuthenticAMD` — `AMD EPYC 9V74 80-Core Processor` | `libzstd=1.5.5`, `libbrotli=1.1.0`, `liblz4=1.9.4`, `liblzma=5.4.5` | `4m31s` | `12/12` + `80/80` |
| [`bench-v7-ubuntu-24.04-arm64/`](bench-v7-ubuntu-24.04-arm64/) | `ubuntu-24.04-arm` | `ARM` — `Neoverse-V3` | `libzstd=1.5.5`, `libbrotli=1.1.0`, `liblz4=1.9.4`, `liblzma=5.4.5` | `3m49s` | `12/12` + `80/80` |

## Cross-Arch Determinism & Summary

- **Bit-exact determinism:** **310/310** `v7:*` file×codec pairs produce identical `out_bytes` across AMD EPYC 7763, AMD EPYC 9V74, and ARM Neoverse-V3 (`0` mismatches, `0` failures).
- **CLI fresh-process SHA-256 verification:** **276/276 PASS** (`92/92` per runner).
- **Suite status:** `holdout-v1` is permanently reclassified as **dev/validation** (historical Phase 5 holdout).

| Suite (Raw B) | Codec | Out B (exact all 3) | Enc MB/s (7763 / 9V74 / V3) | Dec MB/s (7763 / 9V74 / V3) | Wins vs baseline |
| --- | --- | ---: | ---: | ---: | --- |
| `tables_ctrl` (3,938,825) | `v7:auto` | **40,148 (98.11×)** | **480 / 646 / 799** | **1,132 / 1,444 / 1,714** | `6/6` s+e; **`3/6` j** all 3 |
| `tables_ctrl` | `zstd:3` | 696,866 / 686,122 / 686,122 | 304 / 411 / 495 | 929 / 1,219 / 1,415 | — |
| `nontable` (6,381,581) | `v7:auto` | **2,924,131 (2.18×)** | 200 / 241 / 339 | 812 / 925 / **1,198** | **`8/8` s all 3**, **`2/8` j (Neoverse-V3)** vs `z3` |
| `holdout-v1` (29,194,632) | `v7:auto` ST | **8,334,062 (3.50×)** | 129 / 159 / 207 | 411 / 514 / 686 | **`+0.76%` vs P9 `8,270,817 B`**; **`4/40` j (Neoverse-V3)** ST & `-T4`, `1/40` (9V74) |
| `holdout-v1` | `zstd:3` ST | 9,224,502 / 9,201,195 / 9,201,195 | 204 / 266 / 351 | 955 / 1,401 / 1,494 | — |
| `holdout-v1` ultra | **`v7:ultra`** | **6,939,169 (4.21×)** | **2 / 3 / 3** | 142 / 149 / 207 | **`-4.37%` vs `br:11` (`17/40` s+e, `1/40` j all 3); `-9.28%` to `-9.60%` vs `z22` (`36/40` s)** |
| `holdout-v1` ultra | `v7:l10` | **6,913,061 (4.22×)** | 2 / 2 / 3 | 70 / 82 / 80 | **`-4.73%` vs `br:11` (`1/40` j all 3)** |
| `holdout-v1` ultra | `v7:l8` | 7,267,552 (4.02×) | 2 / 2 / 3 | 246 / 318 / **426** | **`+0.15%` vs `br:11` (`1/40` j all 3)** |
| `holdout-v1` ultra | `br:11` | 7,256,566 (4.02×) | 1 / 1 / 1 | 349 / 407 / 436 | `v7:ultra` enc faster all 3 |
| `holdout-v1` ultra | `zstd:22` | 7,675,783 / 7,648,720 / 7,648,720 | 3 / 3 / 3 | 1,046 / 1,190 / 1,407 | — |

*(Caveat: Ubuntu 22.04 ships `libzstd 1.4.8` without `ZSTD_c_nbWorkers` support, so `holdout_v1_fast_t4.csv` skips `zstd:3` with explicit `status=skipped_no_mt` rather than silently falling back to ST; Ubuntu 24.04 ships `libzstd 1.5.5`, macOS M5 Max runs `libzstd 1.6.0`.)*
