# Prism Breakthrough Assessment

Breakthrough ratings strictly follow the evidence criteria in [`docs/MOONSHOT.md`](MOONSHOT.md) §14. **Never award Prism a level it has not earned.**

## Current Rating: **Level 1 — Competitive**

Prism has **earned Level 1** on verified evidence across macOS ARM64 (`ede8292`, `phase11-checkpoint`) and **seven distinct Linux server CPU generations** in project-run GitHub CI (AMD EPYC 7763, AMD EPYC 9V74, **AMD EPYC 9V45**, Intel Xeon Platinum 8573C, Intel Xeon 6975P-C, ARM Neoverse-N2, and ARM Neoverse-V3). Prism is **approaching Level 2, but has NOT yet earned it unconditionally**.

### What Supports Level 1 Today

- **Cross-arch determinism & integrity:** `310/310` strict `out_bytes` `v7:*` file×codec pairs bit-exact identical across all runners in Phase 7.2 (`f188785`), Phase 8 (`b1837e7`), Phase 9 (`8928447`), Phase 10 (`cf63f4a`), and Phase 11 (`ede8292`, [`phase11/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase11/cross_arch/README.md)); `276/276` fresh-process CLI SHA-256 passes.
- **Sealed 50/50 one-shot `holdout-v6` (`ede8292`, `234` unseen files, `5.251 GiB`, `22` cats, `50.1%` ML / `49.9%` ex-ML, `103` fresh providers, `2,206/2,206` `0` fail, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md)):**
  - `v7:auto` vs `zstd:3`: **`-13.70%` bytes (`-401.1 MB`, eq `-4.94%`, `p50=-0.14%`), enc `840.35 > 553.75 MB/s` (`+51.8%`), dec `2,755.42 > 1,800.69 MB/s` (`+53.0%`), `132/234` sm, `15/234` j (`6` ML + `9` non-ML)**; wins **ALL 3 aggregate axes** excl. largest (`-11.46%`, `+27.2%` e, `+45.0%` d) and excl. ANY of **`21/22` categories**.
  - `v7:auto` vs `lzfse:1`: ALL **`-14.76%` (`5.02×` e, `+69.8%` d, `57` j)**; **excl. `ml_tensors` (`2.620 GiB`) wins all 3 axes (`-8.78%`, `3.19×` e, `+5.7%` d, `51` j)**.
  - **`ml_tensors` (`6` unseen HF models, `2.631 GiB`):** **`6/6` sm, `6/6` strict joint, `-18.00%` (`1,315.7/3,597.2` vs `446.0/1,477.9 MB/s`)**.
  - **Dense `<= 8 MiB` (`182` files, `br:11` dec normal `496.05 MB/s`):** `v7:l8` **`971.65 > 496.05 MB/s` dec (`+95.9%`)**; **`v7:ultra` `-0.77%` (`-0.83%` ex-audio — first unseen holdout beating `br:11` ex-audio!, `-2.69%` vs `z22`)**; **`v7:l10` `-1.24%` (`-1.32%` ex-audio, `-3.15%` vs `z22`)**.
- **Prism Search v2 (`prism search` CLI, official uncontended dev, [`PRISM-SEARCH.md`](PRISM-SEARCH.md)):** `PSFM\x01` v2 (`18.71 MB`) **`-13.51%` < `zstd:3`, `7.51×` < `SQLite FTS5`, `4.14%` pure ovh, `exact_rare 3.62 ms` (`3.25×` `rg`), `locate+snippets 19.14 ms` (`8.26×`)**; `TableV2` **`-30.44%` < `Parquet zstd`** (`53,940`-row join parity); 15-commit `UnifiedFmIndex` **`4.18 ms` (`58.4×` `git grep`, `436.2×` `checkout+rg`, `chunks_decompressed=0`)**; **`PVAE`-encrypted `.prism/search/`**.
- **Revision storage (`prism-vault` vs `git gc` vs `restic 0.20.0`, 15 real commits, `128.15 MiB` logical, dev):** **all 3 modern modes beat both `.git/` & `restic`**: `--ultra` **`-23.9%` vs `.git/` (`-53.6%` vs `restic`)**; `--v7 PVAE` **`-2.49%` vs `.git/` (`+0.033%` enc ovh, `24.5×` `--changed/FullFsync` vs `restic`)**; 600-file cold `--changed` **`16.84 ms` / `13.56 ms` deferred** (non-durable until `flush()`); `PrismDrive` hot read median **`+4.4%`**.
- *(Historical `holdout-v5` `cf63f4a` remains archived under [`phase10/holdout_v5/scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md).)*

### Why Level 2 Is NOT Yet Earned

| Level | Requirement | Current Status |
| --- | --- | --- |
| **Level 1 — Competitive** | Meaningful advantages on selected workloads | **EARNED** (see evidence above) |
| **Level 2 — General-purpose breakthrough** | Simultaneous size + encode + decode victories across diverse unseen workloads without narrow-category dependence (`>= 90%` strict joint target) | **NOT EARNED** (`holdout-v6`: `15/234` strict joint; excl. `ml_tensors` (`228`, `2.620 GiB`) trails `zstd:3` on speed (`616.6 < 731.1` e `-15.7%`, `2,231.1 < 2,306.7` d `-3.3%`); `<= 4 MiB` trails `-44.6%` e / `-52.9%` d; **`pdfjs_issue19517.pdf` `153.6 s` `L8+` encode bug**; `v7:ultra` ST dec `392.9 < 496.1`; `gt4m` `ru_maxrss 5.124 GB`) |
| **Level 3 — Independently validated** | Unrelated researchers reproducing on independent data & hardware | **NOT EARNED** (`bench_v7.yml` is project-run GitHub CI only) |
| **Level 4 — Production breakthrough** | Measurable savings in deployed applications | **NOT EARNED** |
| **Level 5 — Platform breakthrough** | Transparent continuously compressed dedup workspace | **NOT EARNED** (pure-Rust `PrismDrive` prototype only; no OS kernel mount) |
| **Level 6 — Industry standard** | Widespread adoption, frozen spec, external contributions | **NOT EARNED** |

*(Phase 12 targets — documented in `docs/RESEARCH-JOURNAL.md` `EXP-010` — address these exact `holdout-v6` gaps on a future freshly sealed `holdout-v7`.)*
