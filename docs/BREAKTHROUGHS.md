# Prism Breakthrough Assessment

> **Scope:** Rates the **`PZS\x07` single-stream codec** (plus separate Vault/Search dev benchmarks) — **not** `.pzm` folder-archive scores. [`docs/MOONSHOT.md`](MOONSHOT.md) is preserved as a superseded historical directive; see [`docs/RESEARCH-INDEX.md`](RESEARCH-INDEX.md).

Breakthrough ratings strictly follow the evidence criteria in [`docs/MOONSHOT.md`](MOONSHOT.md) §14. **Never award Prism a level it has not earned.**

## Current Rating: **Level 1 — Competitive**

Prism has **earned Level 1** on verified evidence across macOS ARM64 (`497a83d`, `phase12-checkpoint`) and **seven distinct Linux server CPU generations** in project-run GitHub CI (AMD EPYC 7763, AMD EPYC 9V74, AMD EPYC 9V45, Intel Xeon Platinum 8573C, Intel Xeon 6975P-C, ARM Neoverse-N2, and ARM Neoverse-V3). Prism is **approaching Level 2, but has NOT yet earned it unconditionally**.

### What Supports Level 1 Today

- **Cross-arch determinism & integrity:** `310/310` strict `out_bytes` `v7:*` file×codec pairs bit-exact identical across all runners in Phase 7.2 (`f188785`), Phase 8 (`b1837e7`), Phase 9 (`8928447`), Phase 10 (`cf63f4a`), Phase 11 (`ede8292`), and Phase 12 (`497a83d`, [`phase12/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase12/cross_arch/README.md)); `276/276` fresh-process CLI SHA-256 passes.
- **Sealed 51/49 one-shot `holdout-v7` (`497a83d`, `233` unseen files, `5.258 GiB`, `22` cats, `51.0%` ML / `49.0%` ex-ML, `113` providers, `2,155/2,155` `0` fail, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase12/holdout_v7/scorecard.md)):**
  - `v7:auto` vs `zstd:3`: **`-10.40%` bytes (`-355.4 MB`, `p50=-1.30%`, eq `+47.72%*` / `-6.93%` ex-`raster_raw`), enc `906.94 > 718.71 MB/s` (`+26.2%`), dec `2,823.06 > 1,823.00 MB/s` (`+54.9%`), `154/233` (`66.1%`) sm, `25` j (`7` ML + `18` non-ML)**; wins **ALL 3 aggregate axes** excl. largest (`-8.62%`, `+6.6%` e, `+49.3%` d, `24` j) and excl. ANY of **`21/22` categories**.
  - `v7:auto` ex-`ml_tensors` (`226`, `2.575 GiB`): **`-6.74%` (`-61.3 MB`, `p50=-1.15%`, `147/226` sm, `18` j)**, `597.98/722.49 (-17.2%)` e, **`2,192.46/2,223.58 (-1.4%)` d**. vs `lzfse:1`: ALL `-11.77%` (`4.49×` e, `+75.4%` d, `63` j); ex-ML `-10.92%` (`3.02×` e, `-4.3%` d).
  - **`ml_tensors` (`7` unseen HF models, `2.683 GiB`):** **`7/7` sm, `7/7` strict joint, `-11.73%` (`1,798.7/3,899.2` vs `715.1/1,554.3 MB/s`)**.
  - **Dense `<= 8 MiB` (`176` files, `BUG-008` absent, max enc `5.78 s`):** **`v7:l8` vs `br:11` — FIRST unseen holdout winning ALL 3 axes!** (`-4.73%` ALL / **`-0.13%` ex-audio**, **`3.46×` / `3.09×` e**, **`+22.9%` / `+30.8%` d**, `19/12` j); **`v7:ultra` `-6.78%` / `-2.49%` ex-audio (`3.17×` e)**; `v7:l10` `-7.17%` / `-2.94%` ex-audio; `v7:ultra` vs `zstd:22` **`-10.17%` (`143/176` sm) / `-4.75%` ex-audio**.
- **Prism Search v3 (`prism search` CLI, official uncontended dev, [`PRISM-SEARCH.md`](PRISM-SEARCH.md)):** `PSFM\x01` v2 (`18.71 MB`) **`-13.51%` < `zstd:3`, `7.51×` < `SQLite FTS5`, `4.14%` pure ovh, `exact_rare 3.65 ms` (`3.15×` `rg`), `locate+snippets 19.04 ms` (`8.31×`)**; **`TableV2` (`hash_join_agg`, `53,940`-row parity) beats `PyArrow/Parquet zstd` on ALL 3 axes (`294,201 B -30.44%`, `1.44×` build, `2.300 ms = 1.78×`, join `0.303 ms`)**; 15-commit `UnifiedFmIndex` **`4.19 ms` (`57.0×` `git grep`, `chunks_decompressed=0`)**; **`sync_changed_at` `50 µs` med** (`flush=4.203 ms`).
- **Revision storage (`prism-vault` Phase 12B.2 vs `git gc` vs `restic 0.20.0`, 15 real commits, `159.42 MiB` logical, dev):** **all 3 modern modes beat both `.git/` & `restic`**: `--ultra` (`PV7P\x02` lazy) **`-19.3%` vs `.git/` (`-52.6%` vs `restic`, `sel_restore 48.7 ms` = `15.8×` `restic`)**; `--v7 PVAE` **`-2.22%` vs `.git/` (`+0.025%` enc ovh, `23.9×` `--changed/FullFsync` vs `restic`)**; 600-file cold `--changed` `16.90 ms` / `15.83 ms` `SyncData` / `12.14 ms` deferred (non-durable until `flush()`); `PrismDrive` hot read median **`-2.9%`**.
- *(Historical `holdout-v6` `ede8292` and `holdout-v5` `cf63f4a` remain archived under [`phase11/holdout_v6/scorecard.md`](../lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md) and [`phase10/holdout_v5/scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md).)*

### Why Level 2 Is NOT Yet Earned

| Level | Requirement | Current Status |
| --- | --- | --- |
| **Level 1 — Competitive** | Meaningful advantages on selected workloads | **EARNED** (see evidence above) |
| **Level 2 — General-purpose breakthrough** | Simultaneous size + encode + decode victories across diverse unseen workloads without narrow-category dependence (`>= 90%` strict joint target) | **NOT EARNED** (`holdout-v7`: `25/233` strict joint; **`BUG-009` `piston_utc{32,24,16}.tga` `+6,064%/+4,634%/+1,994%`** pushing ALL eq to `+47.72%` vs `-6.93%` ex-`raster_raw`; **`BUG-010` `pydub_test-192khz-24bit.wav` `+33.91%`**; **`ghost_world-states.json` `+52.76%` ultra**; excl. `ml_tensors` trails `zstd:3` on speed (`-17.2%` e, `-1.4%` d); `<= 4 MiB` trails `-25.2%` e / `-21.8%` d; `v7:ultra` ST dec `304.4 < 701.7`; `gt4m` `ru_maxrss 7.609 GB`) |
| **Level 3 — Independently validated** | Unrelated researchers reproducing on independent data & hardware | **NOT EARNED** (`bench_v7.yml` is project-run GitHub CI only) |
| **Level 4 — Production breakthrough** | Measurable savings in deployed applications | **NOT EARNED** |
| **Level 5 — Platform breakthrough** | Transparent continuously compressed dedup workspace | **NOT EARNED** (pure-Rust `PrismDrive` prototype only; no OS kernel mount) |
| **Level 6 — Industry standard** | Widespread adoption, frozen spec, external contributions | **NOT EARNED** |

*(Phase 13 targets — documented in `docs/RESEARCH-JOURNAL.md` `EXP-011` — address these exact `holdout-v7` gaps on a future freshly sealed `holdout-v8`.)*
