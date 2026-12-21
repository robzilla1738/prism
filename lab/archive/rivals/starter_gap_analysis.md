# Prism Archive — Starter Trio Per-File & Category Byte-Gap Analysis

**Status:** Phase 1 byte-gap decomposition (`2026-12-21`, `HF_HUB_OFFLINE=1`, zero model weights; **sizes only**, not locked wall-time benchmarks).  
**Raw Data:** [`starter_gap_analysis.json`](./starter_gap_analysis.json)  
**Corpus:** `starter_v1` (`ordinary_folder` `25,028,232 B`, `hard_single_file/blob.bin` `2,490,992 B`, `already_compressed` `26,794,249 B`).

---

## 1. Executive Summary (Where the Biggest Bytes Actually Live)

1. **`ordinary_folder` (`25,028,232 B`) — `zpaq -m5` (`4,074,805 B`) beats `7zz-fb273` (`4,871,417 B`) by `-796,612 B` (`-16.35%`) and `prism pack dense` (`5,398,100 B`) by `-1,323,295 B` (`-24.51%`):**
   - **51.8% of `zpaq`'s entire lead over `7zz` is just 5 CSV files (`data_csv`: `-412,111 B` marginal!)** — led by `seaborn_diamonds.csv` (`-165.8 KB`), `usgs_eq_2025_01.csv` (`-136.6 KB`), and `world_cities.csv` (`-96.0 KB`).
   - Next biggest gaps: **`data_json` (`-118,938 B`, `14.9%`)**, **`code_js` (`-83,265 B`, `10.5%`)**, **`db_sqlite` (`-42,014 B`, `5.3%`)**, **`docs_html_md_css` (`-36,733 B`, `4.6%`)**, **`img_bmp` (`-25,325 B`, `3.2%`)**.
   - **Massive hidden Prism superpower already in repo:** On `audio_wav` (`2.40 MB`, 4 files), existing disconnected **`prism compress --v7 -l 22` hits `1,541,849 B`** — beating `flac -8` (`1,557,362 B`, **`-15.5 KB`**), `zpaq -m5` (`1,630,043 B`, **`-88.2 KB`**), `7zz-fb273` (`1,637,523 B`, **`-95.7 KB`**), and `prism pack dense` (`1,687,204 B`, **`-145.4 KB`**)!
   - **Biggest `PZS v7` blind spot:** `db_sqlite` (`chinook_sqlite.sqlite` `1.01 MB`): `v7` hits `293,185 B` — **`+77.3 KB` worse than `7zz` (`215,993 B`)** and **`+124.8 KB` worse than `zpaq -m5` (`168,396 B`)**!
   - **Why `zpaq -m5` crushes `7zz` on CSV/JSON/JS/SQLite:** strong context mixing (`CM`) captures column-conditional / character-transition / B-tree structural statistics across rows without needing fixed-byte LZ matches. Notably, `C09-VL` (variable-length CCST) or columnar + CM/BWT directly attacks the **`1.07 MB` CSV + `333 KB` JSON + `192 KB` SQLite** remaining floor!

2. **`already_compressed` (`26,794,249 B`) — Whole-folder `prism pack dense` (`23,360,861 B`) beats `7zz-fb273` (`25,023,207 B`) by `-1.66 MB`, yet trails `precomp+cjxl+7zz-fb273` (`19,739,064 B`) by `+3.62 MB` (`+18.35%`)!**
   - **Solid-clustering regression discovered:** Sum of per-file `prism pack dense` = **`22,783,784 B`** — **`-577,077 B` SMALLER than whole-folder `prism pack dense` (`23,360,861 B`)!**
   - **53.0% of the per-file oracle gap (`+1,514,434 B`) is `gz_and_tgz`** — specifically **`gum_linux_x86_64.tar.gz` (`5.14 MB`) was NOT peeled at all** (`5,136,424 B` vs `precomp+7zz 4,024,808 B`, **`+1,111,616 B`**!), plus `dive_linux_amd64.tar.gz` (`+397,308 B`).
   - **29.4% (`+841,309 B`) is `pdf`** (`nist_fips_186_5.pdf` `+350 KB`, `census_p60_282.pdf` `+166 KB`, `nist_fips_197.pdf` `+152 KB`, `pdfminer_nlp2004slides.pdf` `+94 KB`) — matching `#186` and `#203` (`C03` 10-preset miss rate `25.3%` vs `preflate` reconstruction!).
   - **8.2% (`+234,935 B`) is `png`** — `textured_surface.png` (`pzm 766,552` vs lossless WebP inside `preflate-rs` **`620,072`, `-146 KB`!**) + `gradient_wave.png` (`pzm 297,163` vs `pc7 209,343`, `-88 KB` — note lossless WebP *expanded* `gradient_wave.png` to `331 KB`, proving format-adaptive selection matters!).
   - **7.2% (`+205,278 B`) is `office_ooxml`** — `closedxml_drawing_px.xlsx` (`+100 KB`), `closedxml_autofilter.xlsx` (`+76 KB`), while `prism_dense` already beats `precomp+7zz` on `closedxml_print_titles.xlsx` (`208,702` vs `254,842`) and `exceljs_test-issue-880.xlsx` (`144,232` vs `151,655`)!
   - **`control_csprng.bin` (`2,097,152 B`):** `pzm` `+356 B` (`0.017%`), `7zz` `+279 B`, `zpaq` `+356 B` — clean zero-bloat behavior.

3. **`preflate-rs+7zz` Anomaly (`25.01 MB` vs `preflate-rs-zstd22` `21.33 MB`) — ROOT CAUSE CONFIRMED:**
   - Upstream `microsoft/preflate-rs 0.8.0` (`container/src/container_write.rs:194,212`) **always wraps every non-JPEG block inside a persistent `zstd` encoder** — it has no raw/uncompressed container mode.
   - In `bench_harness.py`, `preflate-rs+7zz-256m` passed `zstd_level = 1` expecting `7zz` to compress the reconstructed plaintext. Because zstd-1 output is already entropy-coded, `7zz` could not match across it — and `zstd_level = 1` expanded `dive_linux_amd64.tar.gz` above raw!
   - Empirical verification (all byte-exact):

| File | Raw | `pfl` (zstd=1) | `pfl1 + 7zz-fb273` | `pfl` (zstd=22) | `pfl22 + 7zz-fb273` | `precomp -cn + 7zz-fb273` |
|---|---:|---:|---:|---:|---:|---:|
| `closedxml_drawing_px.xlsx` | `981,840` | `910,796` | `898,652` | `875,527` | `874,543` | **`767,362`** |
| `nist_fips_197.pdf` | `1,184,436` | `632,122` | `629,957` | `492,560` | `492,716` | **`426,422`** |
| `dive_linux_amd64.tar.gz` | `4,026,656` | `4,366,023` | `4,306,215` | `3,397,170` | `3,397,463` | **`3,191,171`** |

---

## 2. `ordinary_folder` Leave-One-Category-Out Marginal Contributions (`25,028,232 B`)

Full solid totals: `7zz-256m-fb273-mqs` = **`4,871,417 B`** | `zpaq -m5` = **`4,074,805 B`** | `prism pack dense` = **`5,398,100 B`**

| Category | Files | Raw Bytes | Marginal `7zz` | Marginal `zpaq-m5` | `Δ(zpaq - 7zz)` | Marginal `prism_dense` | `Δ(pzm - 7zz)` | Per-file `PZS v7` Sum | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `data_csv` | 5 | `7,600,692` | `1,479,337` | **`1,067,226`** | **`-412,111`** | `1,637,654` | `+158,317` | `1,220,929` | **51.8% of zpaq lead** (`v7` closes `-261 KB` alone!) |
| `data_json` | 5 | `5,771,831` | `451,740` | **`332,802`** | **`-118,938`** | `483,656` | `+31,916` | `406,566` | `vega_movies`, `vega_us_10m`, `k8s_swagger` |
| `code_js` | 5 | `1,619,055` | `428,841` | **`345,576`** | **`-83,265`** | `461,182` | `+32,341` | `433,024` | `echarts.min.js` alone `-54.3 KB` |
| `db_sqlite` | 2 | `1,351,680` | `234,508` | **`192,494`** | **`-42,014`** | `313,172` | `+78,664` | `311,979` | `v7` **loses** `+77.3 KB` to `7zz` on `chinook.sqlite`! |
| `docs_html_md_css` | 9 | `3,272,428` | `164,534` | **`127,801`** | `-36,733` | `187,002` | `+22,468` | `174,399` | HTML/CSS/MD prose |
| `img_bmp` | 4 | `934,502` | `195,958` | **`170,633`** | `-25,325` | `276,843` | `+80,885` | `166,443` | `v7` beats `7zz` by `-29.5 KB`! |
| `code_ts` | 3 | `355,593` | `63,819` | `48,173` | `-15,646` | `64,845` | `+1,026` | `63,440` | TypeScript source |
| `code_go` | 3 | `278,464` | `63,453` | `49,267` | `-14,186` | `68,875` | `+5,422` | `68,694` | Go source |
| `code_c` | 3 | `239,422` | `50,452` | `38,473` | `-11,979` | `51,353` | `+901` | `50,285` | C source |
| `logs` | 4 | `779,753` | `29,244` | `19,802` | `-9,442` | `35,143` | `+5,899` | `32,644` | Structured logs |
| `code_rust` | 5 | `271,236` | `36,616` | `27,713` | `-8,903` | `40,271` | `+3,655` | `39,202` | Rust source |
| `audio_wav` | 4 | `2,403,656` | `1,636,737` | `1,629,103` | `-7,634` | `1,778,004` | `+141,267` | **`1,541,849`** | **`v7` beats `flac -8` (`1,557,362`) & `zpaq` (`-88 KB`)!** |
| `code_python` | 3 | `128,054` | `28,989` | `21,905` | `-7,084` | `29,437` | `+448` | `30,841` | Python source |
| `vec_svg` | 3 | `16,854` | `2,956` | `1,875` | `-1,081` | `2,702` | `-254` | `2,427` | Small XML vectors |
| `font_ttf` | 1 | `5,012` | `1,254` | `1,381` | `+127` | `2,349` | `+1,095` | `1,994` | Tiny SFNT font |
| **Sum marginals** | **59** | **`25,028,232`** | **`4,868,438`** | **`4,074,224`** | **`-794,214`** | **`5,432,488`** | **`+564,050`** | — | Matches full solid within `0.06%` (`zpaq`/`7zz`) |

---

## 3. `already_compressed` Per-File Category Breakdown (`26,794,249 B`)

| Category | Files | Raw Bytes | Per-file `7zz` | Per-file `prism_dense` | `preflate-rs` (`z=22`) | `precomp+7zz-fb273` | `cjxl` (JPEG) | Oracle `spec` | `Δ(pzm - spec)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gz_and_tgz` | 3 | `9,217,632` | `9,131,108` | `8,779,877` | `7,743,585` | **`7,265,443`** | `7,265,443` | `7,265,443` | **`+1,514,434`** |
| `pdf` | 6 | `9,391,784` | `8,245,426` | `6,992,468` | `6,724,767` | `6,169,115` | `6,169,115` | **`6,151,159`** | **`+841,309`** |
| `png` | 5 | `1,178,767` | `1,166,235` | `1,147,531` | `1,012,526` | `1,049,512` | `1,049,512` | **`912,596`** | **`+234,935`** |
| `office_ooxml` | 7 | `2,454,698` | `2,121,262` | `1,734,615` | `1,702,951` | `1,589,156` | `1,589,156` | **`1,529,337`** | **`+205,278`** |
| `zips_epub_jar` | 3 | `815,367` | `686,985` | `615,204` | `622,505` | **`576,053`** | `576,053` | `576,053` | `+39,151` |
| `jpeg` | 5 | `1,638,849` | `1,633,417` | `1,416,581` | `1,427,193` | `1,397,505` | `1,397,098` | **`1,392,885`** | `+23,696` |
| `control_csprng` | 1 | `2,097,152` | `2,097,431` | `2,097,508` | `2,097,152` | `2,097,431` | `2,097,431` | `2,097,152` | `+356` |
| **Sum** | **30** | **`26,794,249`** | **`25,081,864`** | **`22,783,784`** | **`21,330,679`** | **`20,144,215`** | **`20,143,808`** | **`19,924,625`** | **`+2,859,159`** |

*(Whole-folder solid `precomp+cjxl+7zz-fb273` = **`19,739,064 B`** — another `~185 KB` below the per-file oracle due to cross-file solid matching across reconstructed streams, especially XML/PDF/tar payloads!)*

---

## 4. `hard_single_file/blob.bin` Specialist Frontier (`2,490,992 B` `<f8` HOG array)

Byte-plane entropies (LSB → MSB of `<f8`): `[7.490, 7.490, 7.488, 7.489, 7.489, 7.488, 6.714, 0.577]` (`40,778` exact `0.0` = `13.1%`, `270,308` unique out of `311,364`). Zero-conditioned theoretical estimate: `~1.83–1.86 MB`.

| Method | Full `2,490,992 B` | `blob.bin[:4096]` (`4,096 B`) | Notes |
|---|---:|---:|---|
| `raw` | `2,490,992 B` | `4,096 B` | `H = 7.065 bpb` |
| `prism pack dense` | `2,039,455 B` | — | Unaware of `<f8` planes |
| `7zz-fb273` | `2,003,309 B` | `3,754 B` | From `#192` / 4K probe |
| `tar+xz-9e` | `2,000,184 B` | `3,696 B` | From `#183` / 4K probe |
| `prism compress --v7` | `1,941,411 B` | — | `<f8` plane transpose (`#186`/`#192`) |
| `zpaq -m5` | `1,881,289 B` | `4,526 B` | Header overhead hurts 4K only |
| `C09` (blind CCST, `#203`) | `1,835,185 B` (`7zz`) | — | Beats `zpaq -m5` by `-46.1 KB` |
| `C09+delta1` (blind, `#203`) | **`1,790,315 B`** (`7zz`) | — | Beats `zpaq -m5` by **`-91.0 KB` (`-4.84%`)** |
| `cmix v21` (`-c`/`-n`) | `TIMEOUT_BUDGET` (~8.9 h proj.) | `3,434 B` (`74.16s`) | Measured `77.9 B/s` on M5 Max (no AVX2) |
| `paq8px -5` | **`1,846,065 B`** (`0.7411`, `618.2s` enc / `498.9s` dec, exact) | **`3,381 B`** | Beats `zpaq -m5` by `-35.2 KB`; still **`+55.8 KB` behind `C09+delta1+7zz`** |
| `paq8px -8` | **`1,843,343 B`** (`0.7400`, `413.2s` enc / `457.7s` dec, exact) | — | Beats `zpaq -m5` by `-37.9 KB`; **`C09+delta1+7zz` beats it by `-53,028 B` (`-2.88%`)!** (Even plain `C09+7zz` beats it by `-8,158 B`!) |

---

## 5. Top Actionable Engineering & Research Targets

1. **Wire `prism-lzx::v7` into `prism pack` + fix `db_sqlite` (`-126 KB`!) & `whole-folder` `already_compressed` regression (`-577 KB`!)** — wiring `v7` alone immediately beats `flac -8` on `audio_wav`, matches `zpaq` on `img_bmp`, and drops `data_csv` by `-261 KB` vs `7zz`!
2. **Fix `gum_linux_x86_64.tar.gz` peeling (`-1.11 MB`!) + `dive.tar.gz` (`-397 KB`!) + PDF/OOXML `preflate`-class reconstruction (`-1.05 MB`!) + adaptive PNG lossless WebP vs raw/filter (`-235 KB`!)** — closes **`~2.8 MB` of the `+3.62 MB` `already_compressed` gap**!
3. **Research Frontier (Invention Batch 2 targets):**
   - **CSV (`1.07 MB` left even after `zpaq -m5`!) + JSON (`333 KB`) + SQLite (`192 KB`) + JS (`346 KB`)**: `C09-VL` / schema-free columnar + cross-column predictive coding + modern context mixing / BWT-CM!
   - **Audio (`1.54 MB` on `2.40 MB` WAV)** — `PZS v7` already beats `flac -8` (`1.56 MB`), leaving room for higher-order LPC/context mixing only if justified.
   - **Hard single file (`blob.bin`)**: `C09+delta1` (`1,790,315 B`) already broke through the naive zero-conditioned `1.83 MB` estimate by `-40 KB` via spatial correlation inside identical-exponent/zero tie groups!
