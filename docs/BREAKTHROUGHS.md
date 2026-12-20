# Prism Breakthrough Assessment

Breakthrough ratings strictly follow the evidence criteria in [`docs/MOONSHOT.md`](MOONSHOT.md) §14. **Never award Prism a level it has not earned.**

## Current Rating: **Level 1 — Competitive**

Prism has **earned Level 1** on verified evidence across macOS ARM64 (`b1837e7`, `phase8-checkpoint`) and Linux x86-64 / ARM64 project-run GitHub CI (`f188785` Intel Xeon Platinum 8573C / AMD EPYC 9V74 / ARM Neoverse-N2; `b1837e7` AMD EPYC 9V74 / ARM Neoverse-N2). Prism has **not yet earned Level 2**.

### What Supports Level 1 Today

- **Cross-arch determinism & integrity:** `310/310` `v7:*` file×codec pairs bit-exact identical across all runners in both Phase 7.2 (`f188785`, [`phase7/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase7/cross_arch/README.md)) and Phase 8 (`b1837e7`, [`phase8/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase8/cross_arch/README.md)); `276/276` fresh-process CLI SHA-256 passes.
- **Sealed one-shot `holdout-v3` (`b1837e7`, `207` unseen files, `2.547 GiB`, `21` cats, `0` failures, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md)):**
  - `v7:auto` vs `zstd:3`: **`-8.81%` (`-142.5 MB`, eq-cat `-7.55%`), faster aggregate encode (`592.71 > 589.32 MB/s`)**, near-tie decode (`1,704.2` vs `1,706.7 MB/s`), and **`16/207` unseen strict joint wins** (up from `0/40` on `holdout-v1` and `0/124` on `holdout-v2`: `6` `ml_tensors`, `6` `audio_pcm`, `3` `raster_raw`, `1` `prose` `kjv_bible.txt`). Excl. `ml_tensors` (`197`): `-1.70%` (`10` j); excl. `audio_pcm` (`193`): `-8.78%` (`10` j).
  - `v7:auto` vs `lzfse:1`: **`-9.82%`, `3.58×` enc, `+17.3%` dec, `37/207` strict joint wins**.
  - **All `10/10` unseen HF `safetensors` (`ml_tensors`):** **`-13.61%` (`-131.4 MB`), `796.2 > 620.0 MB/s` enc, `6/10` strict joint wins**.
  - **Dense `<= 8 MiB` (`165` files):** `v7:l10` **`-4.62%` vs `br:11` (`-3.04%` ex-`audio_pcm`, `61/165` sm, `18` j)**; `v7:ultra` **`-1.68%` (`-5.79%` ex-`geojson_gis`, `-6.62%` vs `zstd:22`, `115/165` sm)**; `v7:l8` `-1.48%` (`780.9 > 597.2 MB/s` dec, `17` j).
- **Parallel MT decode (`silesia.raw`, 211.94 MB dev corpus, `phase8-checkpoint`):** `-T8 --mt-dec` reached **`6,556.7 MB/s` (`3.40×` vs `zstd:3 -T8`)** at `66,560,226 B` (`+0.53%` vs `z3 -T8`); ST `64,858,842 B` (`-1.91%`, `2,331.7 MB/s` dec).
- **Revision storage (`prism-vault` `PVM3+WAL`, 15 real commits, `66.40 MB` logical, dev repo):** `--ultra` = **`1,764,133 B` total physical (`-11.2%` vs total `.git/` `1,985,869 B`, ALL metadata charged; packs `-19.2%`)**; `--v7` `1-file edit = 32.7 ms` (`2.0×` vs `git`), `restore = 275.5 ms` (`9.5×` vs `tar+zstd -3`, `15/15` verified).

### Why Level 2 Is NOT Yet Earned

| Level | Requirement | Current Status |
| --- | --- | --- |
| **Level 1 — Competitive** | Meaningful advantages on selected workloads | **EARNED** (see evidence above) |
| **Level 2 — General-purpose breakthrough** | Simultaneous size + encode + decode victories across diverse unseen workloads without narrow-category dependence (`>= 90%` strict joint target) | **NOT EARNED** (`holdout-v3`: `v7:auto` **`16/207` strict joint** vs `zstd:3` with `fastapi_src.tar +1.72 MB / +11.34%`, `scipy_test_44k_i32_le.wav +346.1%`, `pfm +298.1%`, `tiktoken_bg.wasm +8.79%`; dense `v7:l8` flips **`+0.26%`** and `v7:ultra` **`+0.05%`** ex-`audio_pcm`, with `geojson_gis +13.73%`, `source_code +8.21%`, `web_css_js_min +7.98%` / `tailwind_2219.min.css +36.3%` at `L9` vs `-4.5%` at `L10`) |
| **Level 3 — Independently validated** | Unrelated researchers reproducing on independent data & hardware | **NOT EARNED** (`bench_v7.yml` is project-run GitHub CI only) |
| **Level 4 — Production breakthrough** | Measurable savings in deployed applications | **NOT EARNED** |
| **Level 5 — Platform breakthrough** | Transparent continuously compressed dedup workspace | **NOT EARNED** (pure-Rust `PrismDrive` prototype only; no OS kernel mount) |
| **Level 6 — Industry standard** | Widespread adoption, frozen spec, external contributions | **NOT EARNED** |

*(Phase 9 priorities — derived from `holdout-v3` and documented in `docs/RESEARCH-JOURNAL.md` `EXP-007` — focus on closing those exact Level 2 blockers on a future freshly sealed `holdout-v4`.)*
