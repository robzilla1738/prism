# Prism Breakthrough Assessment

Breakthrough ratings strictly follow the evidence criteria in [`docs/MOONSHOT.md`](MOONSHOT.md) §14. **Never award Prism a level it has not earned.**

## Current Rating: **Level 1 — Competitive**

Prism has **earned Level 1** on verified evidence across macOS ARM64 (`8928447`, `phase9-checkpoint`) and four distinct Linux server CPU generations in project-run GitHub CI (Intel Xeon Platinum 8573C, Intel Xeon 6975P-C, AMD EPYC 9V74, ARM Neoverse-N2). Prism is **approaching Level 2, but has NOT yet earned it unconditionally**.

### What Supports Level 1 Today

- **Cross-arch determinism & integrity:** `310/310` `v7:*` file×codec pairs bit-exact identical across all runners in Phase 7.2 (`f188785`), Phase 8 (`b1837e7`), and Phase 9 (`8928447`, [`phase9/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase9/cross_arch/README.md)); `276/276` fresh-process CLI SHA-256 passes.
- **Sealed one-shot `holdout-v4` (`8928447`, `227` unseen files, `4.187 GiB`, `22` cats, `2,267/2,267` `0` fail, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase9/holdout_v4/scorecard.md)):**
  - `v7:auto` beat `zstd:3` on **all 3 aggregate axes**: **`-12.30%` bytes (eq `-4.92%`), enc `1,042.45 > 733.97 MB/s` (`+42.0%`), dec `2,029.34 > 1,748.50 MB/s` (`+16.1%`)** (`96/227` sm, `12/227` j; still wins all 3 axes excl. largest `hf_qwen25_05b`). Byte-weighted & eq-cat size beat `zstd:3` excluding **any** single category (`-2.69%` to `-12.94%`).
  - `v7:auto` beat `lzfse:1` on **all 3 aggregate axes**: **`-13.33%`, `5.63×` enc, `1.64×` dec, `47/227` j** (`<= 4 MiB` vs `zlib:6`: `-3.17%`, `7.97×` enc, `27` j).
  - **`ml_tensors` (`10` unseen HF models, `3.09 GB`):** **`10/10` sm, `9/10` strict joint wins, `-14.03%` (`-351.1 MB`), `1,398.9 / 1,911.3` vs `700.9 / 1,502.5 MB/s`** (`Qwen2.5-0.5B -14.37%` j, `RoBERTa-base -27.77%` j).
  - **Dense `<= 8 MiB` (`194` files):** `v7:l8` **`669.50 > 456.54 MB/s` dec (`+46.6%`)**, `3.36×` enc; `v7:ultra` `-0.53%` vs `br:11` (`-5.34%` vs `zstd:22`, `107/194` sm); `v7:l10` `-0.65%`; unseen category wins `multilingual_utf8 -5.69% (19/20)`, `bin_wasm -3.60% (5/6)`, `web_json -7.02%`, `scientific_med_ind -6.94%`, `geojson_gis -2.94%`.
- **Parallel MT decode (`silesia.raw`, 211.94 MB dev, `phase9-checkpoint`):** `-T8 --mt-dec` reached **`6,776.85 MB/s` (`3.50×` vs `zstd:3 -T8`)** at **`66,032,635 B` (`-0.27% < z3`)**; ST `64,237,410 B` (`-2.85%`, `499.45 / 2,466.52 MB/s`).
- **Revision storage (`prism-vault` `PVM3+WAL` + `PVAE`, 15 real commits, `83.8 MB` logical, dev):** `--ultra` = **`2,488,551 B` (`-16.5%` vs total `.git/`, `-24.8%` vs git packs)**; `--v7 PVAE` RFC 8439 encrypted overhead **`+0.047%` (`+1,413 B`)**; 600-file latency **`14.24 ms` in-proc full-walk / `7.67–9.12 ms` warm `VaultSession` / `17.09 ms` cold CLI `--changed`**.

### Why Level 2 Is NOT Yet Earned

| Level | Requirement | Current Status |
| --- | --- | --- |
| **Level 1 — Competitive** | Meaningful advantages on selected workloads | **EARNED** (see evidence above) |
| **Level 2 — General-purpose breakthrough** | Simultaneous size + encode + decode victories across diverse unseen workloads without narrow-category dependence (`>= 90%` strict joint target) | **NOT EARNED** (`holdout-v4`: `v7:auto` **`12/227` strict joint**; excl. `ml_tensors` (`217` files), `v7:auto` trails `zstd:3` on **both** encode `668.79 < 818.52` and decode `2,347.29 < 2,728.04 MB/s` with `3/217` j and `p50 = +0.26%`; `difft_x64_archive.tar.gz +670 KB / +7.07%`; dense `v7:ultra` flips **`+0.30%`** ex-`audio_pcm` at `190.3` vs `456.5 MB/s` dec) |
| **Level 3 — Independently validated** | Unrelated researchers reproducing on independent data & hardware | **NOT EARNED** (`bench_v7.yml` is project-run GitHub CI only) |
| **Level 4 — Production breakthrough** | Measurable savings in deployed applications | **NOT EARNED** |
| **Level 5 — Platform breakthrough** | Transparent continuously compressed dedup workspace | **NOT EARNED** (pure-Rust `PrismDrive` prototype only; no OS kernel mount) |
| **Level 6 — Industry standard** | Widespread adoption, frozen spec, external contributions | **NOT EARNED** |

*(Phase 10 targets — documented in `docs/RESEARCH-JOURNAL.md` `EXP-008` — address these exact `holdout-v4` gaps on a future freshly sealed `holdout-v5`.)*
