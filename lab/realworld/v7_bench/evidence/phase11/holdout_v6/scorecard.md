# Sealed `holdout-v6` One-Shot Scorecard (`phase11-checkpoint` `ede8292`)

> **Provenance & anti-leakage:** Single-shot, uncontended evaluation of frozen **`phase11-checkpoint`** (commit `ede8292afe00640a0d5d41f3f89a7da794f53b1f`, annotated tag object `2bbf7f489c7b5d670dbc290322313aecae50840b`) compiled strictly via `git archive phase11-checkpoint`. **`holdout-v6`** (`234` real files, `5,638,452,953 B` = **`5.251 GiB`**, **`50.1%` ML / `49.9%` ex-ML**, `22` categories, `203` `source_group`s, `103` fresh providers, `dup_urls=0`, `0` collisions vs all 10 prior manifests + 8 local dirs) had **zero Prism runs prior to this eval**. After this one-shot run, `holdout-v6` is frozen proof and should be reclassified as `dev-retrospective` before Phase 12 tuning.

## Honest Verdict (`docs/MOONSHOT.md` §14)

- **Classification: `Level 1 — Competitive` (strongest unseen holdout yet; NOT yet `Level 2` unconditionally).**
- **What cleared decisively on unseen 50/50 data:**
  - **`ALL 234` (`v7:auto` vs `zstd:3`) crushes all 3 aggregate axes:** **`-13.70%` (`-401.1 MB`, eq-weight `-4.94%`, `p50=-0.14%`), `+51.8%` enc, `+53.0%` dec**, `132/234` (`56.4%`) smaller, `15` strict joint (`6` ML + `9` non-ML), worst **`+65.68%`**.
  - **Robustness:** Wins ALL 3 aggregate axes excluding largest file (`-11.46%`, `+27.2%` e, `+45.0%` d), excluding `audio_pcm`, and excluding ANY of **`21/22` categories**.
  - **`excl. ml_tensors` (`228` unseen files, `2.620 GiB` = `49.9%`) vs `lzfse:1`:** beats `lzfse:1` on ALL 3 axes (`-8.78%`, `3.19×` enc, `+5.7%` dec, `51` j).
  - **`v7:ultra` & `v7:l10` vs `br:11` (`182` unseen files `<= 8 MiB`):** **FIRST unseen holdout where `v7:ultra` beats `br:11` *even excluding `audio_pcm`*** (`-0.77%` ALL / **`-0.83%` ex-audio**; `v7:l10` `-1.24%` ALL / **`-1.32%` ex-audio**).
- **What still blocks `Level 2`:**
  1. **`excl. ml_tensors` (`2.620 GiB`) vs `zstd:3`:** wins size strongly (`-5.73%`, eq `-4.57%`, `126/228` smaller), trails enc **`-15.7%`** (`616.6` vs `731.1 MB/s`) and narrowly trails dec **`-3.3%`** (`2,231.1` vs `2,306.7 MB/s`).
  2. **`<= 4 MiB` (`171` files) vs `zstd:3`:** `-6.24%` (eq `-4.07%`), trails enc `-44.6%` / dec `-52.9%`.
  3. **Dense `L8+` pathological encode bug caught by unseen data:** **`pdfjs_issue19517.pdf` (`6.26 MiB`)** took **`153.6 s` (`0.04 MB/s`)** in `v7:ultra` (`153.3 s` in `v7:l8`) vs `1.44 ms` in `v7:auto` and `1.92 s` in `br:11` — **`86.0%` of the entire `182`-file `v7:ultra` runtime**! Also `v7:ultra` ST dec trails `br:11` (`392.9` vs `496.1 MB/s`, `-20.8%`).
  4. **Multi-file sequential peak RSS:** `fast_h6_gt4m` `ru_maxrss` = **`5.124 GB`** (`v7` peak `5.033 GB`, improved from P10 `6.016 GB` and P11B.1 `6.624 GB`, still high across multi-file sequential `malloc` pool retention).
  5. **Weak categories (`v7:auto` vs `zstd:3`):** `bin_wasm` (`0/4` sm, `+1.66%`), `raster_raw` (`+0.81%`), `scientific_med_ind` (`+2.24%`), `multilingual_utf8` (`+0.62%`), `web_css_js_min` (`+0.27%`).

## Environment & Integrity
- **Host:** Apple M5 Max (`18` cores, `128 GiB` RAM, macOS `27.2.1`), `rustc 1.100.0`, `libzstd 1.6.0` (MT), `libbrotli 1.2.1`, `liblz4 1.11.1`, `liblzma 5.8.5`, `zlib 1.2.12`, `bzip2 1.0.8`, macOS `libcompression` (`LZFSE`).
- **Load & Contention:** `load_before={ 3.13 3.36 3.93 }` → `load_after={ 3.55 3.57 3.67 }`, `active_rustc_cargo=0` before & after.
- **BW Probes (`--bw-probe-mb 64`, `rss_floor ≈ 136.8–137.1 MB`):**
  - `fast_h6_le4m` (`171`, `3r+1w`): ST `40,674.1 MB/s` *(disclosed brief probe jitter)*, peak RSS `192 MB`.
  - `fast_h6_gt4m` (`63`, `1r+0w`): ST `62,801.7 MB/s`, peak RSS **`5.124 GB`** (`v7` peak `5.033 GB`; `hf_nlptown_mbert` `669.5M` → `3.477 GB` / `lzfse:1` `4.104 GB`, `argocd` → `4.745 GB`, `k9s_amd64` `zstd:3` → `5.124 GB`).
  - `ultra_holdout_v6` (`182`, `1r+0w`): ST `71,940.8 MB/s`, peak RSS `605 MB`. **`br:11` decode normal (`496.05 MB/s`, `265.94 ms` total).**
  - `csprng_control` (`4 MiB`, `5r+1w`): ST `62,289.2 MB/s`, peak RSS `192 MB`.
- **Integrity:** **`2,206/2,206` `roundtrip_ok=true`, `0` failures** (`fast=1,107`, `ultra=1,092`, `csprng=7`).

## 1. FAST Mode Summary (`234` unseen files, `5,638,452,953 B`)

| Slice / Pair | n | Raw B | Out B vs Base | Size % (Eq-wt %) | Enc MB/s (vs Base) | Dec MB/s (vs Base) | sm | j | p10 / p50 / p90 / Worst |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **ALL vs `zstd:3`** | 234 | `5,638,452,953` | `2,526,669,589` vs `2,927,764,824` | **`-13.70%`** (`-4.94%`) | **`840.35`** / `553.75` (`+51.8%`) | **`2,755.42`** / `1,800.69` (`+53.0%`) | 132 | 15 | `-14.74% / -0.14% / +1.87% / +65.68%` |
| excl. largest (`hf_t5_base`) | 233 | `4,746,806,563` | `2,229,024,424` vs `2,517,596,584` | **`-11.46%`** (`-4.84%`) | **`807.17`** / `634.69` (`+27.2%`) | **`2,723.46`** / `1,878.23` (`+45.0%`) | 131 | 14 | `-14.52% / -0.13% / +1.87% / +65.68%` |
| **excl. `ml_tensors` (`49.9%`)** | 228 | `2,813,260,300` | `966,716,671` vs `1,025,471,405` | **`-5.73%`** (`-4.57%`) | `616.63` / `731.06` (`-15.7%`) | `2,231.08` / `2,306.70` (`-3.3%`) | 126 | 9 | `-14.10% / -0.11% / +1.90% / +65.68%` |
| excl. `audio_pcm` | 223 | `5,634,891,278` | `2,523,693,100` vs `2,924,708,070` | **`-13.71%`** (`-4.90%`) | **`840.37`** / `553.60` (`+51.8%`) | **`2,756.20`** / `1,800.82` (`+53.1%`) | 127 | 13 | `-14.52% / -0.15% / +1.93% / +65.68%` |
| `ml_tensors` (`50.1%`) | 6 | `2,825,192,653` | `1,559,952,918` vs `1,902,293,419` | **`-18.00%`** (`-18.85%`) | **`1,315.67`** / `446.03` (`+195.0%`) | **`3,597.24`** / `1,477.87` (`+143.4%`) | 6 | **6** | `-27.66% / -18.82% / -10.08% / -10.06%` |
| `<= 4 MiB` vs `zstd:3` | 171 | `66,360,585` | `27,350,053` vs `29,169,726` | `-6.24%` (`-4.07%`) | `404.61` / `730.54` (`-44.6%`) | `1,159.45` / `2,462.35` (`-52.9%`) | 75 | 8 | `-15.56% / +0.10% / +2.15% / +65.68%` |
| `<= 4 MiB` vs `zlib:6` | 171 | `66,360,585` | `27,350,053` vs `29,032,514` | `-5.80%` (`-2.02%`) | **`404.61`** / `62.12` (`+551.3%`) | `1,159.45` / `1,283.25` (`-9.6%`) | 63 | 38 | `-22.55% / +1.40% / +9.67% / +46.83%` |
| `> 4 MiB` vs `zstd:3` | 63 | `5,572,092,368` | `2,499,319,536` vs `2,898,595,098` | **`-13.77%`** (`-7.27%`) | **`851.27`** / `552.16` (`+54.2%`) | **`2,801.34`** / `1,794.95` (`+56.1%`) | 57 | 7 | `-14.52% / -4.61% / -0.01% / +1.63%` |
| **ALL vs `lzfse:1`** | 234 | `5,638,452,953` | `2,526,669,589` vs `2,964,079,834` | **`-14.76%`** (`-5.42%`) | **`840.35`** / `167.35` (`+402.2%`) | **`2,755.42`** / `1,623.06` (`+69.8%`) | 140 | 57 | `-21.47% / -0.81% / +4.54% / +95.79%` |
| excl. `ml_tensors` vs `lzfse:1` | 228 | `2,813,260,300` | `966,716,671` vs `1,059,796,132` | **`-8.78%`** (`-5.07%`) | **`616.63`** / `193.51` (`+218.7%`) | **`2,231.08`** / `2,110.21` (`+5.7%`) | 134 | 51 | `-19.05% / -0.72% / +4.61% / +95.79%` |
| **ALL vs `lz4:1`** | 234 | `5,638,452,953` | `2,526,669,589` vs `3,804,472,397` | **`-33.59%`** (`-31.79%`) | `840.35` / `1,280.21` (`-34.4%`) | `2,755.42` / `8,105.67` (`-66.0%`) | 228 | 0 | `-53.10% / -32.61% / -2.46% / +6.59%` |

- **Leave-one-category-out:** Wins **ALL 3 aggregate axes** excluding ANY of `21/22` categories (only excl. `ml_tensors` loses enc/dec: `-5.73%`, `-15.7%` e, `-3.3%` d).
- **`ml_tensors` (`6/6` strict joint!):** `hf_bart_base` (`-27.89%`, `989.1/298.9` e, `3,090.9/1,370.4` d), `hf_colbert_v2` (`-10.10%`, `2,148.2/1,119.1` e, `5,145.8/1,538.6` d), `hf_nlptown_mbert` (`-10.28%`, `2,151.7/1,067.3` e, `5,033.1/1,545.8` d), `hf_t5_base` (`-27.43%`, `1,075.8/329.8` e, `2,939.0/1,476.2` d), `hf_t5_small` (`-27.36%`, `1,074.0/335.1` e, `3,101.3/1,455.8` d), `hf_yolos_tiny` (`-10.06%`, `1,844.9/1,108.1` e, `4,883.6/1,578.2` d). *(Note: `zstd:3` ran `299–335 MB/s` enc on the 3 `BF16`/mixed T5+BART models; Prism beat `zstd:3` by `2.9–3.3×` enc and `2.0–2.3×` dec on those.)*

### Per-Category FAST (`v7:auto` vs `zstd:3`)

| Category | n | Raw B | Size % (Eq %) | Enc MB/s (`v7`/`z3`) | Dec MB/s (`v7`/`z3`) | sm/n | j | Worst % |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| `archives_tar` | 6 | `240,650,240` | `-0.96%` (`-1.03%`) | `562.2`/`597.8` (`-6.0%`) | `2,308.6`/`2,387.9` (`-3.3%`) | 6/6 | 0 | `-0.72%` |
| `audio_pcm` | 11 | `3,561,675` | `-2.63%` (`-5.73%`) | `809.3`/`976.4` (`-17.1%`) | `1,900.9`/`1,619.8` (`+17.4%`) | 5/11 | 2 | `+0.88%` |
| `bin_arm64` | 15 | `1,063,781,994` | `-10.01%` (`-11.30%`) | `603.5`/`698.8` (`-13.6%`) | `2,246.8`/`2,153.9` (`+4.3%`) | 15/15 | 0 | `-4.87%` |
| `bin_wasm` | 4 | `9,736,328` | `+1.66%` (`+1.60%`) | `460.8`/`500.1` (`-7.9%`) | `1,961.4`/`1,575.3` (`+24.5%`) | 0/4 | 0 | `+2.11%` |
| `bin_x86_64` | 15 | `1,167,830,218` | `-5.20%` (`-5.77%`) | `583.7`/`709.4` (`-17.7%`) | `2,080.0`/`2,079.6` (`+0.0%`) | 15/15 | 0 | `-2.19%` |
| `databases` | 6 | `61,548,544` | `-4.85%` (`-2.89%`) | `1,667.6`/`1,750.9` (`-4.8%`) | `4,850.9`/`4,935.5` (`-1.7%`) | 6/6 | 1 | `-0.62%` |
| `docs_compressed` | 17 | `55,582,827` | `-0.08%` (`+3.34%`) | `1,274.4`/`1,130.1` (`+12.8%`) | `6,146.4`/`11,938.7` (`-48.5%`) | 8/17 | 0 | `+65.68%` |
| `financial_ts` | 5 | `13,282,959` | `-56.66%` (`-46.89%`) | `260.1`/`436.7` (`-40.4%`) | `691.3`/`1,623.4` (`-57.4%`) | 5/5 | 0 | `-27.46%` |
| `geojson_gis` | 10 | `8,648,252` | `-1.07%` (`-1.66%`) | `679.8`/`739.7` (`-8.1%`) | `2,774.3`/`2,436.2` (`+13.9%`) | 6/10 | 2 | `+2.86%` |
| `incompressible` | 5 | `146,103,188` | `-0.01%` (`-0.02%`) | `1,700.3`/`2,102.5` (`-19.1%`) | `4,942.8`/`18,095.5` (`-72.7%`) | 3/5 | 0 | `+0.03%` |
| `logs_jsonl` | 9 | `2,691,703` | `-0.76%` (`+0.07%`) | `754.1`/`952.4` (`-20.8%`) | `2,699.5`/`2,842.3` (`-5.0%`) | 5/9 | 0 | `+2.42%` |
| `ml_tensors` | 6 | `2,825,192,653` | `-18.00%` (`-18.85%`) | `1,315.7`/`446.0` (`+195.0%`) | `3,597.2`/`1,477.9` (`+143.4%`) | 6/6 | 6 | `-10.06%` |
| `multilingual_utf8` | 17 | `429,819` | `+0.62%` (`+0.62%`) | `286.7`/`609.2` (`-52.9%`) | `1,223.5`/`1,696.2` (`-27.9%`) | 1/17 | 0 | `+1.05%` |
| `numeric_arrays` | 4 | `706,768` | `-5.33%` (`-4.43%`) | `475.3`/`418.9` (`+13.5%`) | `1,676.0`/`1,503.1` (`+11.5%`) | 4/4 | 3 | `-0.31%` |
| `prose` | 6 | `1,283,597` | `-0.52%` (`+1.57%`) | `509.8`/`577.7` (`-11.7%`) | `2,209.3`/`2,254.3` (`-2.0%`) | 1/6 | 0 | `+3.23%` |
| `raster_raw` | 15 | `9,332,972` | `+0.81%` (`+2.20%`) | `521.0`/`778.6` (`-33.1%`) | `2,365.4`/`2,909.9` (`-18.7%`) | 5/15 | 0 | `+13.85%` |
| `scientific_med_ind` | 14 | `2,225,616` | `+2.24%` (`-2.23%`) | `191.7`/`631.5` (`-69.6%`) | `1,071.3`/`1,679.6` (`-36.2%`) | 8/14 | 0 | `+22.25%` |
| `source_code` | 15 | `3,882,884` | `-0.27%` (`-0.01%`) | `561.5`/`626.4` (`-10.4%`) | `2,455.5`/`2,170.8` (`+13.1%`) | 6/15 | 1 | `+1.01%` |
| `tables_csv_tsv` | 13 | `13,401,389` | `-35.17%` (`-41.29%`) | `223.9`/`644.8` (`-65.3%`) | `470.2`/`1,987.0` (`-76.3%`) | 13/13 | 0 | `-10.92%` |
| `web_css_js_min` | 25 | `2,195,014` | `+0.27%` (`+1.24%`) | `443.1`/`514.0` (`-13.8%`) | `1,641.9`/`1,628.6` (`+0.8%`) | 3/25 | 0 | `+7.31%` |
| `web_html` | 6 | `3,883,211` | `-1.43%` (`-1.09%`) | `1,320.1`/`1,573.7` (`-16.1%`) | `4,332.5`/`4,406.7` (`-1.7%`) | 5/6 | 0 | `+0.31%` |
| `web_json` | 10 | `2,501,102` | `-1.71%` (`-0.34%`) | `1,308.2`/`1,721.7` (`-24.0%`) | `4,055.6`/`4,723.5` (`-14.1%`) | 6/10 | 0 | `+4.73%` |

### Worst-10 FAST by % and by Bytes (`v7:auto` vs `zstd:3`)
- **By %:** `pqjava_nocolidx.parquet` `+65.68%` (`10,870` vs `6,561`), `sunpy_go15.fits` `+22.25%` (`210,599` vs `172,265`), `torchvision_masks.tiff` `+13.85%` (`1,315` vs `1,155`), `ol_de_bw.tif` `+10.48%` (`33,561` vs `30,377`), `ol_ch_bw.tif` `+7.60%` (`724,131` vs `672,963`), `mitt_301.umd.js` `+7.31%` (`323` vs `301`), `df_q02_plan.json` `+4.73%` (`2,965` vs `2,831`), `bigjs_622.min.js` `+3.33%` (`3,414` vs `3,304`), `svelte_readme.md` `+3.23%` (`991` vs `960`), `ol_rivers.geojson` `+2.86%` (`16,138` vs `15,689`).
- **By bytes:** `ol_ch_bw.tif` `+51,168 B` (`+7.60%`), `ruff_web.wasm` `+47,267 B` (`+1.63%`), `sunpy_go15.fits` `+38,334 B` (`+22.25%`), `pdflib_copy_pages.pdf` `+38,008 B` (`+0.79%`), `rclone_v176_linux_amd64.zip` `+10,897 B` (`+0.03%`), `pdfjs_issue19517.pdf` `+10,680 B` (`+0.37%`), `mdn_rnb_lofi_loop.wav` `+9,869 B` (`+0.40%`), `pdflib_linearized.pdf` `+9,030 B` (`+0.25%`), `pdfjs_issue3188.pdf` `+7,887 B` (`+0.10%`), `trivy_v077_linux_arm64.tar.gz` `+5,813 B` (`+0.01%`).
- **Best-10 by %:** `dspl_country_sex_age.csv` `-73.00%`, `dspl_country_sex.csv` `-68.56%`, `dspl_country_age.csv` `-66.98%`, `dspl_metroAreasUnemploymentMonthly.csv` `-65.40%`, `dspl_statesUnemploymentMonthly.csv` `-64.72%`, `dspl_country_total.csv` `-64.24%`, `dspl_country_group_sex_age.csv` `-55.20%`, `dspl_retail_sales_business.csv` `-42.25%`, `dspl_totalUnemploymentMonthly_BySex_ByAge.csv` `-40.16%`, `dspl_met_d3dens.csv` `-39.49%`.

## 2. DENSE Mode Summary (`182` unseen files `<= 8 MiB`, `131,918,575 B`)

| Pair & Slice | n | Out B vs Base | Size % (Eq %) | Enc MB/s | Dec MB/s | sm | j | Worst % |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `v7:l8` vs `br:11` ALL | 182 | `58,571,455` vs `58,435,557` | `+0.23%` (`+10.38%`) | `0.71` vs `1.08` | **`971.65`** vs `496.05` (`+95.9%`) | 20 | 5 | `+73.71%` |
| `v7:l8` vs `br:11` ex-audio | 171 | `55,641,387` vs `55,527,245` | `+0.21%` (`+10.91%`) | `0.70` vs `1.09` | **`993.25`** vs `524.69` (`+89.3%`) | 18 | 3 | `+73.71%` |
| **`v7:ultra` vs `br:11` ALL** | 182 | `57,987,601` vs `58,435,557` | **`-0.77%`** (`+4.62%`) | `0.74` vs `1.08` | `392.92` vs `496.05` (`-20.8%`) | 46 | 5 | `+73.71%` |
| **`v7:ultra` vs `br:11` ex-audio** | 171 | `55,066,360` vs `55,527,245` | **`-0.83%`** (`+4.89%`) | `0.72` vs `1.09` | `398.86` vs `524.69` (`-24.0%`) | 43 | 3 | `+73.71%` |
| **`v7:l10` vs `br:11` ALL** | 182 | `57,712,676` vs `58,435,557` | **`-1.24%`** (`+3.84%`) | `0.73` vs `1.08` | `285.60` vs `496.05` (`-42.4%`) | 53 | 5 | `+73.71%` |
| **`v7:l10` vs `br:11` ex-audio** | 171 | `54,791,549` vs `55,527,245` | **`-1.32%`** (`+4.07%`) | `0.72` vs `1.09` | `286.57` vs `524.69` (`-45.4%`) | 50 | 3 | `+73.71%` |
| **`v7:ultra` vs `zstd:22` ALL** | 182 | `57,987,601` vs `59,588,987` | **`-2.69%`** (`-3.26%`) | `0.74` vs `6.37` | `392.92` vs `3,015.01` (`-87.0%`) | 113 | 0 | `+47.80%` |
| `v7:ultra` vs `zstd:22` ex-audio | 171 | `55,066,360` vs `56,559,729` | **`-2.64%`** (`-3.09%`) | `0.72` vs `6.25` | `398.86` vs `3,114.66` (`-87.2%`) | 107 | 0 | `+47.80%` |
| `v7:ultra` vs `zstd:19` ALL | 182 | `57,987,601` vs `59,608,229` | **`-2.72%`** (`-3.45%`) | `0.74` vs `8.66` | `392.92` vs `2,967.77` (`-86.8%`) | 114 | 0 | `+47.80%` |
| `v7:l10` vs `zstd:22` ALL | 182 | `57,712,676` vs `59,588,987` | **`-3.15%`** (`-3.98%`) | `0.73` vs `6.37` | `285.60` vs `3,015.01` (`-90.5%`) | 125 | 0 | `+47.80%` |

> **Critical Phase 12 Bug Caught (`pdfjs_issue19517.pdf`):** In the raw `182`-file totals above, **one single `6.26 MiB` PDF (`pdfjs_issue19517.pdf`)** took `153,302.5 ms` in `v7:l8`, `153,608.5 ms` in `v7:ultra` (`86.0%` of the entire `178,600.5 ms` suite!), and `~153.3 s` in `v7:l10` (vs `1.44 ms` in `v7:auto` and `1,916.3 ms` in `br:11`). Diagnostic strictly excluding that one file (`181` files, NOT substituted for the headline total): `v7:l8` `3.95 MB/s` (`31.8 s`), **`v7:ultra` `5.03 MB/s` (`25.0 s`, `4.80×` faster than `br:11` `120.0 s` / `1.05 MB/s`)**, `v7:l10` `4.73 MB/s` (`26.6 s`, `4.51×`), `zstd:22` `6.10 MB/s` (`20.6 s`).

- **Worst-10 `v7:ultra` vs `br:11`:** `mitt_301.umd.js` `+73.71%` (`436` vs `251`), `pqjava_nocolidx.parquet` `+67.85%` (`7,476` vs `4,454`), `h5py_vlen_utc.h5` `+51.19%` (`24,434` vs `16,161`), `ol_de_bw.tif` `+48.91%` (`29,196` vs `19,606`), `sunpy_go15.fits` `+39.35%` (`153,580` vs `110,214`), `svelte_readme.md` `+37.50%`, `smol_toml_131.js` `+34.37%`, `pilotfish_steps.jsonl` `+32.65%`, `nuxt_readme.md` `+28.80%`, `ol_meteorite_landings.csv` `+27.52%` (`+81,408 B`).

## 3. Separate `4 MiB` CSPRNG Control (`seed=20261298`, `5r+1w`)

| Codec | Out B | Overhead | Enc MB/s (% ST BW) | Dec MB/s (% ST BW) | OK |
| :--- | ---: | ---: | ---: | ---: | :-: |
| `v7:auto` | `4,194,322` | `+18 B` | `14,179.9` (`22.76%`) | **`48,984.6`** (`78.64%`) | true |
| `v7:l8` | `4,194,322` | `+18 B` | `13,078.3` (`21.00%`) | `44,462.7` (`71.38%`) | true |
| `v7:ultra` | `4,194,322` | `+18 B` | `14,018.0` (`22.50%`) | `47,215.1` (`75.80%`) | true |
| `zstd:3` | `4,194,410` | `+106 B` | `8,177.4` (`13.13%`) | `72,108.0` (`115.76%`) | true |
| `br:11` | `4,194,313` | `+9 B` | `3.1` (`0.01%`) | `35,544.9` (`57.06%`) | true |
| `lz4:1` | `4,194,571` | `+267 B` | `6,145.1` (`9.87%`) | `71,646.1` (`115.02%`) | true |
| `lzfse:1` | `4,235,899` | `+41,595 B` | `321.4` (`0.52%`) | `1,214.8` (`1.95%`) | true |

## 4. Top Phase 12 Targets Exposed by Unseen `holdout-v6`
1. **`pdfjs_issue19517.pdf` `L8+` `153.6 s` blowup** (urgent O(N²) latency DoS fix — also check `libsql_fuzzdata5.db` `l8=5.9 s` and `ol_ufo_sighting.csv` `u=1.7 s`).
2. **Ex-ML speed gap vs `zstd:3` (`-15.7%` enc, `-3.3%` dec):** `tables_csv_tsv` (`-65.3%` e / `-76.3%` d), `financial_ts` (`-40.4%` e / `-57.4%` d), `scientific_med_ind` (`-69.6%` e / `-36.2%` d), `multilingual_utf8` (`-52.9%` e / `-27.9%` d), and `<= 4 MiB` overhead (`-44.6%` e / `-52.9%` d).
3. **`bin_wasm` (`0/4` smaller, `+1.66%`), `raster_raw` (`ol_ch_bw.tif +51 KB`, `ol_de_bw.tif +10.5%`), `sunpy_go15.fits` (`+38 KB / +22.25%`), `pqjava_nocolidx.parquet` (`+65.68%`), `ruff_web.wasm` (`+47 KB`).**
4. **Dense `v7:ultra` ST decode (`392.9` vs `496.1 MB/s`, `-20.8%`)** and **`fast_h6_gt4m` multi-file `ru_maxrss` (`5.124 GB`)**.
