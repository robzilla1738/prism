# Prism Breakthrough Assessment

Breakthrough ratings strictly follow the evidence criteria in [`docs/MOONSHOT.md`](MOONSHOT.md) §14. **Never award Prism a level it has not earned.**

## Current Rating: **Level 1 — Competitive**

Prism has **earned Level 1** on verified evidence across macOS ARM64 (`bcc4d33`), Linux x86-64 (Intel Xeon Platinum 8573C, AMD EPYC 9V74), and Linux ARM64 (Neoverse-N2) (`f188785`). Prism has **not yet earned Level 2**.

### What Supports Level 1 Today

- **Cross-arch determinism & integrity:** `310/310` `v7:*` file×codec pairs bit-exact identical across Intel, AMD, and ARM; `276/276` fresh-process CLI SHA-256 passes ([`cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase7/cross_arch/README.md)).
- **Structured & domain compression (`holdout-v2`, `bcc4d33`, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase7/holdout_v2/scorecard.md)):**
  - `audio_pcm` (`8` files): `8/8` strict joint wins vs `brotli-11` (`-11.7%`), `8/8` size+enc vs `zstd-3` (`-23.0%`).
  - `bin_arm64` (`3` files `<= 8 MiB`): `3/3` strict joint wins vs `brotli-11` (`-4.4%`); `5/5` smaller than `zstd-3` (`-6.9%`).
  - `tables_csv_tsv`: `-17.1%` vs `zstd-3` (`8` passing), `-30.5%` ultra vs `brotli-11` (`6` files `<= 8 MiB`).
  - `prose`: `8/8` smaller than `brotli-11` (`-10.6%`).
  - `raster_raw`: `5/9` smaller / `4/9` joint vs `brotli-11` (`-8.7%`); `7/9` smaller than `zstd-3` (`-16.9%`).
- **Aggregate ultra Pareto point (`holdout-v2`, `99` files `<= 8 MiB`):**
  - `v7:l8` beat `brotli-11` on **all three aggregate axes** (`43.50 MB` vs `44.37 MB`, `-1.97%`; `3.64` vs `0.85 MB/s` enc; `625.23` vs `413.14 MB/s` dec).
  - `v7:ultra` beat `brotli-11` by `-3.09%` (`5.56×` faster encode) and `zstd-22` by `-9.05%` (`73/99` smaller, `54/99` size+enc).
- **Parallel MT decode (`silesia.raw`, 211.94 MB dev corpus, `phase7-checkpoint`):** `-T8` `decompress_mt` = `65,138,821 B` (`-1.07 MB` vs `zstd:3 -T8`) @ `2,278.56 / 5,748.90 MB/s` (`3.23×` faster decode than `zstd:3 -T8` `1,780.01 MB/s`).
- **Revision storage (`prism-vault`, 15 real commits, `51.02 MB` logical, dev repo):** `--ultra` solid `PV7P\x01` packs = `1,342,938 B` (`-18.7%` vs `git gc` `1,651,139 B`); `--v7` + stat-cache restores `7.3×` faster than `tar+zstd -3` (`15/15` verified).

### Why Level 2 Is NOT Yet Earned

| Level | Requirement | Current Status |
| --- | --- | --- |
| **Level 1 — Competitive** | Meaningful advantages on selected workloads | **EARNED** (see evidence above) |
| **Level 2 — General-purpose breakthrough** | Simultaneous size + encode + decode victories across diverse unseen workloads without narrow-category dependence (`>= 90%` strict joint target) | **NOT EARNED** (`v7:auto` `0/124` strict joint vs `zstd-3` on `holdout-v2`; `v7:l8` `21/99` size / `15/99` joint vs `brotli-11`, flipping from `-1.97%` to **`+0.82%`** without `audio_pcm`) |
| **Level 3 — Independently validated** | Unrelated researchers reproducing on independent data & hardware | **NOT EARNED** (`bench_v7.yml` is project-run GitHub CI only) |
| **Level 4 — Production breakthrough** | Measurable savings in deployed applications | **NOT EARNED** |
| **Level 5 — Platform breakthrough** | Transparent continuously compressed dedup workspace | **NOT EARNED** (Prism Drive in Phase 8 design/prototype) |
| **Level 6 — Industry standard** | Widespread adoption, frozen spec, external contributions | **NOT EARNED** |

*(Phase 8 targets the Level 2 gap via fast L3 `LzFast`/domain decoders, calibrated speed-aware routing, self-contained phrase/grammar + UTF-8 plane transforms, `bwt_cm` v5 MLP decode, and `< 1%` streaming parity — evaluated after freeze on strictly sealed `holdout-v3`.)*
