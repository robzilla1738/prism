# Prism Archive `RC2` (`b338510`) — Executive Decision Record

- **Prepared by:** `arch-verifier` (Independent Adversarial Verifier)
- **Date (UTC):** `2026-12-21`
- **Evaluated Binary:** `RC2 b338510` (`target/release/prism`, SHA-256 `3954400aac08...`)

## Plain-English Answers to Robert's Questions

### 1. Did we achieve *"smaller than all four (`7-Zip`, `ZPAQ`, `PAQ8PX`, `cmix`) AND faster to extract than tuned `7-Zip`"* on the same archive?
- **No — not generally.** On the two disjoint sealed `30`-unit unseen panels (`panel_a`, `panel_b`, `8–24 KiB` files):
  - **Simultaneous win rate vs `B = min(all four)` AND `T < T7`:** **`0/30` (`0.0%`)** on `panel_a`, **`0/30` (`0.0%`)** on `panel_b`, and **`0/3` (`0.0%`)** on the seeded `cmix -c` spot-check.
  - `PAQ8PX -8` (zero external dict!) beat `Prism RC2` by **`-49.47%`** (`panel_a`) and **`-48.18%`** (`panel_b`), and `cmix -c` beat `Prism RC2` by **`-43.62%`** on the `3`-unit spot-check.
- **Where Prism DID simultaneously beat all tested fast/strong rivals (real wins!):**
  - `starter_hard_single_file/blob.bin` (`2.49 MB` HOG `f64`): **`1,803,736 B`** (**`-2.15%` below `PAQ8PX -8`**, `-4.12%` below `ZPAQ -m5`, `-9.96%` below `7zz-fb273`) at **`28.2 ms` (`0.536× T7`, `1.87×` faster than `7zz-fb273`)**.
  - `dev_all4_10fam/03_csv_table.csv` (`16 KiB`): `1,726 B` (`CVN3`, `-7 B` below `PAQ8PX -8`, `-52.27%` vs `7zz`, `10.3 ms`).
  - `dev_all4_10fam/09_audio_pcm.wav` (`16 KiB`): `8,655 B` (`FlacLpc6`, `-71 B` below `PAQ8PX -8`, `-17.20%` vs `7zz`, `10.8 ms`).
  - `starter_already_compressed` (`26.79 MB`): **`19,450,174 B`** (**`-288,890 B` below `precomp+cjxl+7zz-fb273`**, `-22.27%` vs `7zz`, `-21.98%` vs `ZPAQ -m5`), though `3.51×` slower to unpack than `7zz` (contended).

### 2. Does *"~12% smaller than max-compression 7-Zip while extracting >2× as fast"* hold on unseen everyday desktop folders?
- **No — not on pure code/doc open-source repos yet.**
  - On our curated `dev_desktop_perf/large_folder` (`75.5 MB`, `103` mixed media/CSV/binary/code files): **`+12.40%` smaller** than `7zz-fb273`, **`cat p95 = 50.16 ms` (`30/30` exact)**, `0.402× T7` (`566.7 MB/s`) in RC1 and `0.912× T7` (`242.9 MB/s`) under heavier RC2 daemon load.
  - On **`6` genuinely unseen everyday open-source repos (`42.1 MB`, `1,958` files: `bstr`, `preact`, `rich`, `re2`, `commons-lang`, `OpenAPI-Specification`)**: **`+2.67%` total vs `7zz-fb273`** (winning only `2/6` — losing `-1.84%` to `-7.74%` on `4/6`!), **`-1.87%` behind `ZPAQ -m5` (`1/6` wins)**, and **`10.34×` slower to unpack than `7zz-fb273` (`7.42s` vs `0.72s`; `28.4×` slower on `308`-file `preact`)**.
  - **Root cause:** Pure code/doc repos lack WAVs/HOG-`f64`/nested-PDFs/numeric-CSVs, and creating/stamping hundreds of small files triggers severe unpack overhead relative to `7zz` under macOS background daemons.

### 3. What is our genuine, verified **invention-only** byte savings?
- **Sole `SURVIVES_PRELIMINARY_REVIEW` narrow novelty claim:** `A14` / `C03 v3` (cross-stream pooled DEFLATE `θ*` clustering + persistent state-conditioned residual coding; zero `RadixZip` overlap).
- **Exact pinned `RC2` denominator on `already_compressed` (`--max-ram 8`):** **`106,903 B` (`0.55%` of `19.45 MB` complete archive)** vs `--ablate no-c03` (`19,557,077 B`), and `193,143 B` (`0.98%`) vs `--ablate no-c03-tree` (`19,643,317 B`).
- **Pure-document `>= 100 KB` collections (`#301`/`#302`):** `-0.56%` to `-1.06%` of full files vs `indep_v3` (`-0.88%` to `-2.23%` deflate-only) — **below `G7`'s `>= 5.0%` full-archive bar** (though total `C03`+peeling beats raw DEFLATE/`xz` by `-15%` to `-40%`!).

### 4. What are our worst honest losses?
- Sealed vs `PAQ8PX -8`: `vorbis_comment_c.c` (`4,499` vs `1,491 B`, `+201.7%`), `emoji_data_iamcal.json` (`+114.5%`), `noaa_ch4_monthly.csv` (`+92.4%`).
- Sealed vs `7zz_tuned`: `fonttools_ttf.ttf` (`8,270` vs `7,072 B`, `+16.9%`).
- Unseen repos vs `7zz_tuned`: `commons-lang` (`-7.74%`), `re2` (`-6.68%`); unpack `preact` (`28.4×` slower).
- Dev worst-loss repro (`repro_worst_loss.py`): `public_worst_loss_code.js` (`+94.0%` vs `PAQ8PX -8`), `03_mixed_folder` (`+53.6%`), `02_code_file.js` (`+41.8%`).

### 5. What about safety, fidelity, patents, and `unsafe` Rust?
- **Safety & Mac Fidelity (`RC2 b338510`):** **`55/55` adversarial PASS**, **`12/15` Mac fidelity `SUPPORTED_EXACT`** (`08_acls` honest drop + `--strict-mac-meta` `rc=1`; `14` collision rejected; `15` FIFO pack failed), `16 MiB` sparse → `153 B` `.pzm` / `4 KiB` alloc, `5/5` backward compat, `P0 G1` `duckdb_arm64` bug caught on `RC1` and **fixed on `RC2`**.
- **Patent Awareness (NOT legal FTO):** **`US 8,010,510 B1`** (`RadixZip`, Google Inc., nominal ~`2028`) applies to progressive zero-permutation column sorting in `a06_a12.rs`, `ccst.rs`, `ccst_vl.rs`, `page_ccst.rs`, and `cvna_v3.rs` — **mandatory counsel review before commercial shipping**. Does NOT affect `c03_replay.rs`, `CVN3` (zero sort), `wav_flac.rs`, `PzsV7`, `pdf_peel.rs`, or `mac_meta.rs`.
- **`unsafe` audit (`#306`):** `8/11` workspace crates strictly `#![forbid(unsafe_code)]`; pre-existing `unsafe` syntax in `prism-lzx` legacy/v7 core, thin `extern "C"` in `prism-ffi`, and no forbid attribute in `prism-wasm`.

### 6. What stays `OPEN` & what is the single highest-value next falsification test?
- **Open items:** (1) Uncontended (`loadavg1 <= 4.0`) timing pass once background macOS and endpoint-security daemons settle; (2) full `60/60` `cmix -c` run (`3/60` spot-checked, ~`4–7h` remaining via `run_sealed_eval.py`); (3) legal counsel review of `US 8,010,510 B1` prior to shipping `A06`/`CVNA v3`; (4) `A14` static `tANS` replay speed benchmark on `already_compressed`.
- **Single highest-leverage next engineering test:** **Profile & fix the `10.34×` small-file unpack slowdown on `unseen_02_js_preact` (`308` files: `2,159 ms` vs `7zz 76 ms`) + `unseen_03_py_rich` (`550` files: `3,077 ms` vs `332 ms`)**, AND test a **cross-file solid cluster merger for `1–10 MiB` code repos** (closing the `-1.8%` to `-7.7%` gap vs `7zz-fb273` on `bstr`/`preact`/`re2`/`commons-lang`/`openapi` without hurting `cat`!).
