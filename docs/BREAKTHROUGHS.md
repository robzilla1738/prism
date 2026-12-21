# Prism Breakthrough Assessment

Breakthrough ratings strictly follow the evidence criteria in [`docs/MOONSHOT.md`](MOONSHOT.md) §14. **Never award Prism a level it has not earned.**

## Current Rating: **Level 1 — Competitive**

Prism has **earned Level 1** on verified evidence across macOS ARM64 (`cf63f4a`, `phase10-checkpoint`) and six distinct Linux server CPU generations in project-run GitHub CI (AMD EPYC 7763, AMD EPYC 9V74, Intel Xeon Platinum 8573C, Intel Xeon 6975P-C, ARM Neoverse-N2, and ARM Neoverse-V3). Prism is **approaching Level 2, but has NOT yet earned it unconditionally**.

### What Supports Level 1 Today

- **Cross-arch determinism & integrity:** `310/310` `v7:*` file×codec pairs bit-exact identical across all runners in Phase 7.2 (`f188785`), Phase 8 (`b1837e7`), Phase 9 (`8928447`), and Phase 10 (`cf63f4a`, [`phase10/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase10/cross_arch/README.md)); `276/276` fresh-process CLI SHA-256 passes.
- **Sealed one-shot `holdout-v5` (`cf63f4a`, `230` unseen files, `5.363 GiB`, `22` cats, `2.197 GiB` ex-ML, `2,067/2,067` `0` fail, glass-quiet `{2.97}→{3.04}`, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md)):**
  - `v7:auto` vs `zstd:3`: **`-9.22%` bytes (eq `-5.33%`), enc `893.79 > 847.93 MB/s` (`+5.4%`)**, dec `1,872.75 < 1,933.42 MB/s` (`-3.1%`), `105/230` sm, **`14/230` j (`8/14` non-ML!)**; **excl. largest (`hf_mxbai`) wins all 3 aggregate axes** (`-9.55%`, `875.44 > 811.19` enc, `1,999.50 > 1,957.60` dec). Every single-category exclusion stays `-3.36%` to `-10.13%` byte-weighted (`-3.67%` to `-6.05%` eq-cat).
  - `v7:auto` beat `lzfse:1` on **all 3 aggregate axes**: **`-10.33%` (eq `-7.37%`, `p50=-0.70%`), `4.03×` enc, `+24.9%` dec, `50/230` j** (`<= 4 MiB` vs `zlib:6`: `-6.70%`, `6.02×` enc, `1,114.6 > 1,107.0` dec, `29` j).
  - **`ml_tensors` (`8` unseen HF models, `3.399 GB`):** **`8/8` sm, `6/8` strict joint wins, `-11.04%` (`-323.9 MB`), `1,289.5 / 1,707.7` vs `888.8 / 1,621.9 MB/s`**.
  - **Dense `<= 8 MiB` (`166` files):** `v7:l8` **`686.64 > 509.53 MB/s` dec (`+34.8%`)**, `3.38×` enc; `v7:ultra` **`-1.26%`** vs `br:11` (`14` j, **`9/14` non-audio**, `-7.36%` vs `z22`); **`v7:l10` `-1.51%` (`-0.13%` ex-`audio_pcm` WIN!, `-7.60%` vs `z22`)**.
- **Prism Search (`crates/prism-search`, official uncontended dev, [`PRISM-SEARCH.md`](PRISM-SEARCH.md)):** `PSFM\x01` (`18.71 MB`) **`-17.47%` < `zstd:3`**, **`7.87×` < `SQLite FTS5`**, `exact_rare` **`4.82 ms` (`2.09×` vs `rg`)**; `TableV2` **`-30.44%` < `Parquet zstd`**, **`1.87 vs 2.09 ms`**; 15-commit `UnifiedFmIndex` **`7.75 ms` (`31.0×` vs `git grep`, `239.6×` vs `git checkout+rg`, `chunks_decompressed=0`, `bytes_decompressed=144 B`)**.
- **Revision storage (`prism-vault` `PVM3+WAL` + `PVAE` + `DeferredFlush`, 15 real commits, `106.2 MB` logical, dev):** **all 3 modern modes beat total `.git/`** (`--ultra` **`-18.9%`**, `32.6 ms` = `2.55×` vs Git; `--v7 PVAE` **`+0.041%`**); 600-file latency **`12.74 ms` in-proc full-walk / `7.92 ms` warm `FullFsync` / `1.34 ms` min `DeferredFlush`** (non-durable until `flush()`).
- *(Historical `holdout-v4` `8928447` remains archived under [`phase9/holdout_v4/scorecard.md`](../lab/realworld/v7_bench/evidence/phase9/holdout_v4/scorecard.md).)*

### Why Level 2 Is NOT Yet Earned

| Level | Requirement | Current Status |
| --- | --- | --- |
| **Level 1 — Competitive** | Meaningful advantages on selected workloads | **EARNED** (see evidence above) |
| **Level 2 — General-purpose breakthrough** | Simultaneous size + encode + decode victories across diverse unseen workloads without narrow-category dependence (`>= 90%` strict joint target) | **NOT EARNED** (`holdout-v5`: `v7:auto` **`14/230` strict joint**, `ALL230` decode trails `zstd:3` `-3.1%` (`1,872.8 < 1,933.4`); excl. `ml_tensors` (`222`, `2.197 GiB`), `v7:auto` trails `zstd:3` on speed (`619.8 < 795.2` enc, `2,175.8 < 2,673.3` dec, `8/222` j, `p50=+0.09%`); `foundry_v111.tar.gz +5.68 MB`; `hf_mxbai` `6.02 GB` RSS; dense `v7:ultra` ex-audio `+0.16%` @ `262.4` vs `509.5 MB/s` dec) |
| **Level 3 — Independently validated** | Unrelated researchers reproducing on independent data & hardware | **NOT EARNED** (`bench_v7.yml` is project-run GitHub CI only) |
| **Level 4 — Production breakthrough** | Measurable savings in deployed applications | **NOT EARNED** |
| **Level 5 — Platform breakthrough** | Transparent continuously compressed dedup workspace | **NOT EARNED** (pure-Rust `PrismDrive` prototype only; no OS kernel mount) |
| **Level 6 — Industry standard** | Widespread adoption, frozen spec, external contributions | **NOT EARNED** |

*(Phase 11 targets — documented in `docs/RESEARCH-JOURNAL.md` `EXP-009` — address these exact `holdout-v5` gaps on a future freshly sealed `holdout-v6`.)*
