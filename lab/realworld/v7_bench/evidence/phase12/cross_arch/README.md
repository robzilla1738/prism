# Phase 12 Cross-Architecture GitHub CI Scorecards (`bench_v7.yml`)

> **Replication status:** Project-run GitHub Actions CI (`workflow_dispatch`, portable release build without `-C target-cpu=native`), **distinct from independent third-party human replication**.

- **Frozen Commit:** `497a83dc0274843a4b0628bcd50a4070b47cb009` (annotated tag `phase12-checkpoint` → `dfb78230686d572c5828a51e610e58dd3ba21b2e`)
- **Workflow Runs:**
  - `Verify`: [`50710971901`](https://github.com/robzilla1738/prism/actions/runs/50710971901) — **PASS** (`arm64-codec` `2m33s`, `conformance` `8m39s`)
  - `Cross-Arch Benchmark (PZS v7)`: [`50712410950`](https://github.com/robzilla1738/prism/actions/runs/50712410950) — **PASS** (all 3 runners; note initial dispatch `50710971380` wedged `queued` with 0 jobs on GitHub Actions)
- **Previous Cross-Arch Archives:** Phase 7.2 (`f188785`, [`../../phase7/cross_arch/README.md`](../../phase7/cross_arch/README.md)), Phase 8 (`b1837e7`, [`../../phase8/cross_arch/README.md`](../../phase8/cross_arch/README.md)), Phase 9 (`8928447`, [`../../phase9/cross_arch/README.md`](../../phase9/cross_arch/README.md)), Phase 10 (`cf63f4a`, [`../../phase10/cross_arch/README.md`](../../phase10/cross_arch/README.md)), and Phase 11 (`ede8292`, [`../../phase11/cross_arch/README.md`](../../phase11/cross_arch/README.md)).

## Runner Matrix (`workflow_dispatch` on `phase12-checkpoint`, 4 vCPU, ~16 GiB RAM)

| Directory | Runner | Vendor & Model | Native Libraries | Duration | CLI SHA-256 |
| --- | --- | --- | --- | ---: | ---: |
| [`bench-v7-ubuntu-22.04-x86_64/`](bench-v7-ubuntu-22.04-x86_64/) | `ubuntu-22.04` | `AuthenticAMD` — `AMD EPYC 9V74 80-Core Processor` | `libzstd=1.4.8` (no MT → `status=skipped_no_mt`) | `4m39s` | `12/12` + `80/80` |
| [`bench-v7-ubuntu-24.04-x86_64/`](bench-v7-ubuntu-24.04-x86_64/) | `ubuntu-24.04` | `AuthenticAMD` — `AMD EPYC 9V74 80-Core Processor` | `libzstd=1.5.5` | `5m13s` | `12/12` + `80/80` |
| [`bench-v7-ubuntu-24.04-arm64/`](bench-v7-ubuntu-24.04-arm64/) | `ubuntu-24.04-arm` | `ARM` — `Neoverse-N2` | `libzstd=1.5.5` | `5m01s` | `12/12` + `80/80` |

## Cross-Arch Determinism & Summary

- **Bit-exact determinism:** **310/310** `v7:*` file×codec pairs produce strictly identical `out_bytes` across `AMD EPYC 9V74` (`ubuntu-22.04`, `ubuntu-24.04`) and `ARM Neoverse-N2` (`0` mismatches, `0` bad roundtrips).
- **CLI fresh-process SHA-256 verification:** **276/276 PASS** (`92/92` per runner).
- **Suite status:** `holdout-v1` is permanently reclassified as **dev/validation** (historical Phase 5 holdout).
- **`holdout_v1` highlights (`arm64 Neoverse-N2`, exact `out_bytes` on all 3 runners):**
  - `holdout_v1_fast_t1`: `v7:auto` **`8,323,587 B`** (`-9.54%` vs `zstd:3 9,201,195 B`, `2/40` joint on Neoverse-N2).
  - `holdout_v1_ultra` (`br:11 = 7,256,566 B`, `zstd:22 = 7,648,720 B`): `v7:ultra` **`6,722,904 B`** (`-7.35%` vs `br:11`, `1/40` joint), `v7:l10` **`6,689,770 B`** (`-7.81%`, `1/40`), `v7:l8` **`7,269,452 B`** (`+0.18%`, `1/40`).

*Cumulative project-run CI CPU generations verified across Phases 7–12 (7 total): `AMD EPYC 7763`, `AMD EPYC 9V74`, `AMD EPYC 9V45`, `Intel Xeon Platinum 8573C`, `Intel Xeon 6975P-C`, `ARM Neoverse-N2`, and `ARM Neoverse-V3` (+ local Apple M5 Max).*
