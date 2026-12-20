# Phase 8B.1 Clean Uncontended Dev & `dev-retrospective` Scorecard

> **Anti-leakage notice:** `holdout-v2` informed Phase 8 engineering and is **formally reclassified as `dev-retrospective` (development/validation)** — NEVER cite these numbers as "unseen holdout". Sealed **`holdout-v3`** (`207` files, `2.547 GiB`, `21` categories) remains **strictly untouched** until `phase8-checkpoint` is committed and tagged.

## Environment & Hardware Ceiling

- **Source state:** `42b1bf8e99be7b849398242bee5f1d9c53244415` + audited Phase 8A working tree (`#271`, uncommitted)
- **Host:** Apple M5 Max (`arm64`, `18` cores, `128 GiB` RAM, macOS `27.2.1`)
- **Load average:** `{ 5.34 6.64 7.84 }` → `{ 5.38 5.67 6.81 }` (`active_rustc_cargo: 0`, all other workers parked silent; note `pgrep -c` printed usage on BSD macOS)
- **64 MiB DRAM ceiling (`inmem_bench --bw-probe-mb 64`):**
  - ST: `memcpy` **`67,921.1 MB/s`**, write **`133,174.7 MB/s`** (`rss_floor=136.8 MB`)
  - MT(8): `memcpy` **`112,520.0 MB/s`**, write **`201,679.5 MB/s`**
- **Libraries:** `libzstd 1.6.0` (MT), `libbrotli 1.2.1`, `liblz4 1.11.1`, `liblzma 5.8.5`, `zlib 1.2.12`, `bzip2 1.0.8`, macOS `libcompression` (`LZFSE`).
- **Integrity:** **`0` failures** across every suite and codec (`owid_co2_data.csv` and `owid_energy_data.csv` both `roundtrip_ok=true`).

## 1. Dev 57 / RW 47 Fast & `silesia.raw` (`P7 → P8A`)

| Suite / Pair | Files | Cand B | Base B | Byte-Wtd Δ% | Eq-Cat Δ% | Enc MB/s (C/B) | Dec MB/s (C/B) | sm / se / joint / 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_all57` `v7:auto` vs `zstd:3` | 57 | 83,484,457 | 95,830,631 | -12.88% | -35.87% | 493.9 / 634.4 | 2,202.0 / 2,221.6 | 52 / 24 / **22** / 0 |
| `dev_rw47` `v7:auto` vs `zstd:3` | 47 | 71,025,421 | 75,887,463 | -6.41% | -31.25% | 481.2 / 628.7 | 2,206.1 / 2,239.0 | 42 / 19 / **18** / 0 |
| `dev_all57` `v7:auto` vs `lzfse:1` | 57 | 83,484,457 | 98,233,799 | -15.01% | -35.92% | 493.9 / 197.2 | 2,202.0 / 2,503.9 | 50 / 44 / 19 / 5 |
| `dev_all57` `v7:auto` vs `zlib:6` | 57 | 83,484,457 | 97,542,111 | -14.41% | -34.34% | 493.9 / 63.7 | 2,202.0 / 1,491.8 | 47 / 47 / 31 / 11 |
| `silesia.raw` ST `v7:auto` | 1 | 64,858,842 | `z3`: 66,123,601 | **-1.91%** | — | 470.3 / 522.0 | **2,331.7** / 1,939.3 | `3.4%` ST BW (vs `lzfse` 67.6M @ 171/2,266) |
| `silesia.raw` `-T8 --mt-dec` | 1 | 66,560,226 | `z3`: 66,209,343 | +0.53% | — | 2,584.2 / 2,765.8 | **6,556.7** / 1,928.2 | **`3.40×` dec vs `z3` (`5.8%` MT8 BW)** |

## 2. Dev 56 / RW 46 Dense (`P8A`)

| Suite / Pair | Files | Cand B | Base B | Byte-Wtd Δ% | Eq-Cat Δ% | Enc MB/s | Dec MB/s | sm / se / joint / 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_all56` `v7:l8` vs `br:11` | 56 | 16,887,599 | 22,845,370 | -26.08% | -30.07% | 14.22 / 0.95 | **1,256.2 / 909.4** | 40 / 40 / **27** / 11 |
| `dev_all56` `v7:ultra` vs `br:11` | 56 | 16,706,914 | 22,845,370 | -26.87% | -31.90% | 10.97 / 0.95 | 721.1 / 909.4 | 51 / 49 / **27** / 11 |
| `dev_all56` `v7:l10` vs `br:11` | 56 | 16,650,071 | 22,845,370 | -27.12% | -32.21% | 8.60 / 0.95 | 597.8 / 909.4 | **52** / 50 / **27** / 11 |
| `dev_all56` `v7:ultra` vs `zstd:22` | 56 | 16,706,914 | 24,675,834 | -32.29% | -35.48% | 10.97 / 4.13 | 721.1 / 2,785.1 | **56/56** / 38 / 16 / 11 |

## 3. Reclassified `holdout-v2` (`dev-retrospective` — NOT Unseen!)

### Fast `124/124` (`0` failures; `P7 → P8A`)

- **`v7:auto` vs `zstd:3`:** `775,040,318` vs `820,104,159` (**`-5.49%`**, eq-cat **`-5.37%`**; vs P7 `-1.04%` / `-3.63%`), `610.9 / 2,094.6 MB/s` (`3.1%` ST BW) vs `z3` `777.3 / 2,641.0` (`3.9%` BW).
  - Wins: **`59/124` sm, `17` ef, `45` df, `15` s+e, `19` s+d, `7/124` strict joint** (`P7`: `0/124`!). All 7 strict joint wins are `audio_pcm` (`mssnsd_noise_babble3.wav` missed by `1.25 MB/s` enc!).
  - Size Δ p10/p50/p90/worst: `-17.96% / +0.08% / +2.13% / +13.61%` (`P7` worst: `+30.81%`).
  - `owid_co2_data.csv`: **`2,362,812 B`** (`-49.0%` vs `z3 4,632,400`, `75.7/358.1 MB/s`, **`ok=true`**).
  - `owid_energy_data.csv`: **`1,628,007 B`** (`-40.5%` vs `z3 2,740,962`, `66.1/339.4 MB/s`, **`ok=true`**).
  - `cifar10_batch_1.bin`: **`23,835,638 B`** (`-5.09 MB` vs `z3 28,921,971`, **`734.8/1,609.9 MB/s`** vs `z3 532.9/1,917.5`).
  - `incompressible`: **`42.6 / 41.7 GB/s`** (`62.8% / 61.4%` ST BW; `12.7×` enc vs `z3 3.36 GB/s`).
  - `raster_raw`: **`1,824.4 MB/s` dec** (was `447.6`, **`4.08×`**!), `-16.04%` size vs `z3`.
  - `bin_x86_64`: `1,543.3 MB/s` dec (was `978.8`, **`+57.7%`**); `bin_arm64`: `1,731.3 MB/s` dec (was `1,456.3`).
  - `logs_jsonl`: `372.7 MB/s` enc (was `185.7`, **`2.0×`**).

### Dense `99/99 <= 8 MiB` (`WITH` and `WITHOUT audio_pcm`)

| Pair | All 99 Byte-Wtd Δ% / Eq-Cat | All 99 sm / se / joint | **EXCL `audio_pcm` (91) Δ% / Eq-Cat** | **EXCL `audio_pcm` sm / se / joint** | EXCL `tables` (93) Eq-Cat | Enc / Dec MB/s (99) |
|---|---:|---:|---:|---:|---:|---:|
| `v7:l8` vs `br:11` | -1.98% / +0.52% | 21 / 21 / 15 | **`+0.79% / +1.40%`** | `13/91 / 13 / 7` | +2.76% | 3.98 / **710.6** (`br` 0.92 / 444.4) |
| **`v7:ultra` vs `br:11`** | **`-3.65% / -4.36%`** | **44 / 44 / 16** | **`-1.34% / -3.84%`** | **`36/91 / 36 / 8`** | **-2.46%** | **3.84** / 336.4 |
| **`v7:l10` vs `br:11`** | **`-3.73% / -4.69%`** | **46 / 44 / 16** | **`-1.45% / -4.19%`** | **`38/91 / 36 / 8`** | **-2.82%** | **2.86** / 206.2 |
| `v7:ultra` vs `zstd:22` | **`-9.57% / -10.64%`** | **87 / 25 / 0** | — | — | — | 3.84 / 336.4 (`z22` 7.54 / 1,793.0) |

- **Big flips (`v7:ultra` vs `br:11`):** `multilingual_utf8` `+2.4% → -10.93%` (`7/8` WIN), `web_json` `+4.5% → -12.38%`, `logs_jsonl` `+10.9% → +3.27%`, `web_css_js_min` `+6.9% → +2.32%`, `web_html` `+8.6% → +6.02%`, `prose` **`-11.65%` (`8/8` WIN)**, worst % regression **`+63.91% → +24.39%`**.
- **Anomalies / gaps to flag before freeze:**
  1. `v7:l8` vs `br:11` still flips positive (`+0.79%`, `13/91` sm) without `audio_pcm` (kept on `LzDense` in `#269`).
  2. `bin_wasm` at `v7:ultra` only moved `+8.1% → +7.21%` vs `br:11` (`harfbuzz_hb.wasm`: `130,662` vs `br:11 123,318`, `yoga.wasm`: `25,593` vs `24,024`, `onig.wasm`: `115,971` vs `106,586`; `#258` measured `MODE_WASM_V2` against raw `z3/z22/br11` backends, not `LzDense` vs `br:11`).
  3. `v7:auto` vs `zstd:3` still has `7/124` joint wins (all `audio_pcm`); `tables_csv_tsv` (`87/365` vs `407/1,621`), `logs_jsonl` (`373` vs `1,075` enc), `go_1_23_4_src.tar` (`+769 KB`, `+3.06%`).
  4. `v7:ultra` `br:11` dec gap persists (`336.4` vs `444.4 MB/s`, prose/JS/multilingual `105–153 MB/s`).

## Raw Artifacts

All CSVs, MD summaries, and Section 7 JSONs live in this directory (`lab/realworld/v7_bench/evidence/phase8/dev_val/`).
