# `holdout-v1` One-Shot Independent Unseen Evaluation (`phase5-checkpoint`)

- **Frozen binary:** `target/w-holdout/inmem_bench_p5` compiled from `git archive phase5-checkpoint crates/prism-lzx/src` (`92ee1ece792773fb4bf190d9db40bcf612d28966`, tag `phase5-checkpoint`), completely isolated from Phase 6 edits.
- **Manifest:** [`lab/realworld/holdout-v1/manifest.tsv`](../../../../holdout-v1/manifest.tsv) — **40 real files, 12 categories, 36 `source_group`s, 28 providers, `29,194,632 B` total**, permissive/PD licenses only, **0 SHA-256 collisions** across all 58 dev files (`production`, `speed`, `nontable`, `web_dev`, `web_hold`, `dev_extra`, `silesia.raw`).
- **Failed fetch logged honestly (not substituted):** `vega_flights_20k.csv` (`HTTP 404`).
- **Raw data:** [`fast_holdout_v1.csv`](fast_holdout_v1.csv) (`3r+1w`), [`ultra_holdout_v1.csv`](ultra_holdout_v1.csv) (`1r+0w`); raw downloaded bytes kept out of git in `target/holdout-v1-data/`.
- **Integrity:** **640/640 codec×file runs byte-exact roundtrip PASS** (`0` failures, `0` crashes, `0` timeouts; CRC32C charged on all `v7:*` frames, zero hints, zero static dicts).
- **Environment & timing caveat:** Apple M5 Max (`arm64`), `rustc 1.100.0`, `libzstd 1.6.0`, `libbrotli 1.2.1`, `liblz4 1.11.1`, `liblzma 5.8.5`. Host load during run: `12.58 -> 15.52` (`active_rustc_or_cargo: 0`, concurrent Phase 6 workers active on host). **Byte sizes and size ratios are 100% deterministic; throughput figures carry shared-host timing variance.**
- **Anti-leakage rule:** **SEALED** — Phase 6 workers must not inspect or tune on `holdout-v1`. If any file informs a future change, that file and its `source_group` must be relabeled `dev` before claiming generalization on `holdout-v2`.

## Grand Totals (All 40 vs Ex-Largest `rg_arm64_macos` = `4,375,216 B`)

| Suite / Codec | Total B (40) | Ratio | Ex-Largest B (39) | Enc MB/s | Dec MB/s |
|---|---:|---:|---:|---:|---:|
| `v7:auto` (L3) | **8,338,157** | **3.50×** | **6,910,900** | 192.72 | 775.09 |
| `v7:l6` | **8,230,545** | **3.55×** | **6,830,199** | 146.66 | 731.29 |
| `zstd:3` | 9,166,084 | 3.19× | 7,614,389 | 439.33 | 1,710.79 |
| `br:5` | 8,344,533 | 3.50× | 6,956,304 | 82.65 | 640.25 |
| `lzx:3` | 9,180,681 | 3.18× | 7,656,268 | 319.24 | 1,721.77 |
| **`v7:ultra` (L9)** | **6,978,999** | **4.18×** | **5,841,733** | **6.97** | 104.63 |
| `v7:l8` | 7,275,528 | 4.01× | 6,130,791 | 5.39 | 496.41 |
| `br:11` | 7,256,566 | 4.02× | 6,083,943 | 0.88 | 493.63 |
| `zstd:19` | 7,629,552 | 3.83× | 6,329,452 | 4.87 | 1,576.71 |
| `zstd:22` | 7,629,213 | 3.83× | 6,329,181 | 4.48 | 1,571.09 |
| `lzx:22` | 7,592,347 | 3.85× | 6,349,510 | 2.76 | 1,321.90 |

## Per-File Win Counts (40 Unseen Files)

| Comparison | Smaller | Size + Enc | Strict Joint (s+e+d) | `10×(s+e)` |
|---|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 9/40 | 0/40 | **0/40** | 0/40 |
| `v7:l6` vs `zstd:3` | 14/40 | 0/40 | 0/40 | 0/40 |
| `v7:l8` vs `br:11` | 4/40 | 4/40 | 1/40 | 0/40 |
| **`v7:ultra` vs `br:11`** | **12/40** | **12/40** | **1/40** | 0/40 |
| `v7:l8` vs `zstd:22` / `zstd:19` | 8/40 | 4/40 | 0/40 | 0/40 |
| **`v7:ultra` vs `zstd:22` / `zstd:19`** | **30/40** | **26/40** | 0/40 | 0/40 |

## Per-Category Breakdown

| Category (n, raw B) | `v7:auto` vs `zstd:3` B (%) | `v7:ultra` vs `br:11` B (%) | `v7:ultra` vs `zstd:22` B | `v7:ultra` sm vs `br:11` | `v7:ultra` enc / dec (MB/s) |
|---|---:|---:|---:|---:|---:|
| `bin_arm64` (1, 4,375,216) | 1,427,257 / 1,551,695 (-8.0%) | **1,137,266 / 1,172,623 (-3.0%)** | 1,300,032 (-12.5%) | **1/1 (JOINT)** | 2.1 / 504.6 |
| `bin_wasm` (2, 843,681) | 409,281 / 405,827 (+0.9%) | 352,874 / 338,377 (+4.3%) | 353,763 (-0.3%) | 0/2 | 2.7 / 391.4 |
| `bin_x86_64` (1, 2,319,424) | 902,769 / 924,803 (-2.4%) | 755,622 / 751,316 (+0.6%) | 788,805 (-4.2%) | 0/1 | 2.5 / 371.3 |
| `docs_compressed` (1, 1,184,436) | 1,091,229 / 1,062,685 (+2.7%) | 1,038,054 / 1,026,351 (+1.1%) | 1,036,299 (+0.2%) | 0/1 | 6.2 / 1,738.7 |
| `logs_jsonl` (3, 675,572) | 81,094 / 79,949 (+1.4%) | 61,055 / 57,985 (+5.3%) | 61,301 (-0.4%) | 0/3 | 12.0 / 111.8 |
| `multilingual_utf8` (3, 3,082,256) | 1,123,685 / 1,114,628 (+0.8%) | **795,144 / 899,391 (-11.6%)** | 913,306 (-12.9%) | **3/3** | 16.1 / 37.3 |
| `prose` (3, 1,899,511) | 733,795 / 728,961 (+0.7%) | **540,262 / 603,212 (-10.4%)** | 621,867 (-13.1%) | **3/3** | 15.3 / 35.2 |
| `source_code` (5, 705,103) | 179,553 / 177,065 (+1.4%) | 140,749 / 138,121 (+1.9%) | 147,902 (-4.8%) | 0/5 | 19.6 / 42.3 |
| `tables_csv_tsv` (5, 8,510,828) | **1,541,819 / 2,281,179 (-32.4%)** | **1,512,816 / 1,635,710 (-7.5%)** | 1,724,029 (-12.2%) | **3/5** | 58.8 / 292.2 |
| `web_css_js_min` (9, 932,764) | 283,438 / 279,430 (+1.4%) | 241,146 / 227,598 (+6.0%) | 242,315 (-0.5%) | 1/9 | 17.0 / 37.7 |
| `web_html` (3, 2,270,795) | 133,058 / 132,132 (+0.7%) | 107,833 / 100,501 (+7.3%) | 110,924 (-2.8%) | 0/3 | 79.0 / 185.9 |
| `web_json` (4, 2,395,046) | 431,179 / 427,730 (+0.8%) | **296,178 / 305,381 (-3.0%)** | 328,670 (-9.9%) | 1/4 | 25.3 / 66.9 |

## What Generalized vs Strongest Unseen Counterexamples

**Generalized strongly (out-of-distribution):**
- Grand-total size: `v7:ultra` beats `br:11` (`-3.83%`, `-3.98%` ex-largest) at **7.9× faster encode**, and beats `zstd:22`/`zstd:19` (`-8.52%`, `30/40` smaller, `26/40` s+e). `v7:auto` beats `zstd:3` on total bytes (`-9.03%`, `-9.24%` ex-largest).
- Prose (`3/3`, `-6.2%` to `-11.0%`), Latin-script multilingual UTF-8 FR/DE/ES (`3/3`, `-7.1%` to `-12.3%`), unseen ARM64 binary `rg_arm64_macos` (**strict joint win vs `br:11`**), unseen JSON `vega_movies.json` (`-20.7%` vs `br:11`), and 3/5 unseen non-NOAA CSVs (`seaborn_diamonds.csv` `-36.4%`, `seaborn_taxis.csv` `-28.6%`, `vega_seattle_weather.csv` `-53.2%` vs `br:11`).

**Strongest unseen counterexamples (where dev wins did NOT transfer):**
1. **`v7:auto` vs `zstd:3`: `0/40` joint wins, `0/40` size+encode wins (`9/40` smaller).** Dev's `13/47` realworld joint wins were all NOAA/EA weather/tide CSVs.
2. **Small minified JS/CSS (`web_css_js_min`, `1/9` beat `br:11`, agg `+6.0%`):** contrast with dev's `12/14` web wins — `d3.min.js` (`+10.9%`), `prettier_standalone.mjs` (`+7.9%`), `marked.min.js` (`+7.8%`), `alpine_cdn.min.js` (`+7.2%`) still favor `br:11`'s static dictionary.
3. **Unseen USGS earthquake CSVs (`usgs_eq_2024_06.csv` `+8.5%`, `usgs_eq_2025_01.csv` `+7.4%` vs `br:11`, `+2.4%`/`+0.9%` vs `zstd:22`):** `table_v2` still beat `zstd:3` by `-17.7%`/`-18.4%`, but trailed `br:11`/`zstd:22`.
4. **Other categories trailing `br:11` on size:** `web_html` (`0/3`, `revealjs_demo.html +23.8%`, `sqlite_lang_select.html +12.5%`), `logs_jsonl` (`0/3`, `loghub_linux_2k.log +14.4%`), `bin_wasm` (`0/2`, agg `+4.3%`), `source_code` (`0/5`, agg `+1.9%`), `docs_compressed` (`nist_fips_197.pdf +1.1%`).
5. **`v7:ultra` decode speed:** `104.63 MB/s` aggregate vs `br:11` `493.63 MB/s` (`35–42 MB/s` on prose/multilingual/source/minified web vs `455–626 MB/s`).
6. **`10×(s+e)` wins:** `0/40` on `holdout-v1` (all `11/56` dev `10×` hits were NOAA `predictions` + UK EA `rain-*`).

## Coverage Gaps for `holdout-v2`

Not yet included in `holdout-v1`: raw PGM/PPM/BMP (`raster_raw`), uncompressed PCM `.wav` (`audio_pcm`), real scientific binary float/int arrays (`numeric_arrays`), non-Latin scripts (CJK/Cyrillic/Arabic/Devanagari), and a remote incompressible control.
