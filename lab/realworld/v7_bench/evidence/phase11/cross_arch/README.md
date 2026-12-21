# Phase 11 Cross-Architecture GitHub CI Scorecards (`bench_v7.yml`)

> **Replication status:** Project-run GitHub Actions CI (`workflow_dispatch`, portable release build without `-C target-cpu=native`), **distinct from independent third-party human replication**.

- **Frozen Commit:** `ede8292afe00640a0d5d41f3f89a7da794f53b1f` (annotated tag `phase11-checkpoint` → `2bbf7f489c7b5d670dbc290322313aecae50840b`)
- **Workflow Runs:**
  - `Verify`: [`50704244084`](https://github.com/robzilla1738/prism/actions/runs/50704244084) — **PASS** (`arm64-codec` `2m32s`, `conformance` `7m27s`)
  - `Cross-Arch Benchmark (PZS v7)`: [`50704244020`](https://github.com/robzilla1738/prism/actions/runs/50704244020) — **PASS** (all 3 runners)
- **Previous Cross-Arch Archives:** Phase 7.2 (`f188785`, [`../../phase7/cross_arch/README.md`](../../phase7/cross_arch/README.md)), Phase 8 (`b1837e7`, [`../../phase8/cross_arch/README.md`](../../phase8/cross_arch/README.md)), Phase 9 (`8928447`, [`../../phase9/cross_arch/README.md`](../../phase9/cross_arch/README.md)), and Phase 10 (`cf63f4a`, [`../../phase10/cross_arch/README.md`](../../phase10/cross_arch/README.md)).

## Runner Matrix (`workflow_dispatch` on `phase11-checkpoint`, 4 vCPU, ~16 GiB RAM)

| Directory | Runner | Vendor & Model | Native Libraries | Duration | CLI SHA-256 |
| --- | --- | --- | --- | ---: | ---: |
| [`bench-v7-ubuntu-22.04-x86_64/`](bench-v7-ubuntu-22.04-x86_64/) | `ubuntu-22.04` | `AuthenticAMD` — `AMD EPYC 9V45 96-Core Processor` *(7th cumulative CPU gen)* | `libzstd=1.4.8` (no MT → `status=skipped_no_mt`) | `4m04s` | `12/12` + `80/80` |
| [`bench-v7-ubuntu-24.04-x86_64/`](bench-v7-ubuntu-24.04-x86_64/) | `ubuntu-24.04` | `Intel` — `Intel(R) Xeon(R) 6975P-C` | `libzstd=1.5.5` | `5m06s` | `12/12` + `80/80` |
| [`bench-v7-ubuntu-24.04-arm64/`](bench-v7-ubuntu-24.04-arm64/) | `ubuntu-24.04-arm` | `ARM` — `Neoverse-N2` | `libzstd=1.5.5` | `5m17s` | `12/12` + `80/80` |

## Cross-Arch Determinism & Summary

- **Bit-exact determinism:** **310/310** `v7:*` file×codec pairs produce strictly identical `out_bytes` across `AMD EPYC 9V45`, `Intel Xeon 6975P-C`, and `ARM Neoverse-N2` (`0` mismatches, `0` bad roundtrips).
- **CLI fresh-process SHA-256 verification:** **276/276 PASS** (`92/92` per runner).
- **Suite status:** `holdout-v1` is permanently reclassified as **dev/validation** (historical Phase 5 holdout).
- **`holdout-v1` highlights (`arm64 Neoverse-N2`, exact `out_bytes` on all 3 runners):**
  - `holdout_v1_fast_t1`: `v7:auto` **`8,323,587 B`** (`-9.54%` vs `zstd:3 9,201,195 B`, `-10,475 B` vs P10 `8,334,062 B`, `1/40` joint).
  - `holdout_v1_ultra` (`br:11 = 7,256,566 B`, `zstd:22 = 7,648,720 B`): `v7:ultra` **`6,721,431 B`** (`-7.37%` vs `br:11`, `-217,738 B` vs P10 `6,939,169 B`!), `v7:l10` **`6,688,376 B`** (`-7.83%`), `v7:l8` **`7,267,552 B`** (`+0.15%`).

*Cumulative project-run CI CPU generations verified across Phases 7–11 (7 total): `AMD EPYC 7763`, `AMD EPYC 9V74`, `AMD EPYC 9V45`, `Intel Xeon Platinum 8573C`, `Intel Xeon 6975P-C`, `ARM Neoverse-N2`, and `ARM Neoverse-V3` (+ local Apple M5 Max).*
