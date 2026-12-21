# Prism Archive — Phase 1.5 Generalization, `RadixZip`/`PBWT` Killer Controls & Full `C03` Scale Report

- **Author:** `arch-inventor`
- **Date (UTC):** `2026-12-21`
- **Pre-Code Extension Timestamp:** [c09_extensions.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/c09_extensions.md) (`2026-12-21T15:40:27Z`)
- **Offline / Safety:** `HF_HUB_OFFLINE=1`; zero model weights; zero `.archive-rivals/` source reads; zero `crates/` edits; 100% SHA-256 bit-exact inverse verified on every accepted output.
- **Patent / Originality Attribution (`#199`, `#201`):** Core progressive column-by-column stable-sort inversion with zero permutation bits is **`KILLED_BY_PRIOR_ART`** by **RadixZip** (Vo & Manku, *VLDB 2007*; **`US 8,010,510 B1`**, nominal term ~`2028` — **flag for counsel before any commercial shipping!**) and **PBWT** (Durbin, *Bioinformatics 2014*). Prism does **NOT** claim core zero-perm-bit progressive stable column sort as original. Only the **narrow delta** (*blind stride `B` / delimiter inference + greedy conditional-entropy column schedule `σ` + sparse non-adjacent `parents(j) ⊆ {σ[0..j-1]}`*) is tested below.

---

## 1. Mandatory `RadixZip` / `PBWT` Killer Control (`C09` Narrow Delta Audit)

Data: [results_c09_vs_pbwt.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_c09_vs_pbwt.json) (exact `O(M*B)` incremental `RadixZip`/`PBWT` in both forward `0..B-1` and reverse `B-1..0`, with smaller `18+tail` B headers vs `C09`'s `66+` B headers; single fixed `xz -9e` backend).

| Fixture (`raw_bytes`) | `B` | `raw xz-9e` | `tr xz-9e` | `PBWT_fwd` | `PBWT_rev` | `PBWT_rev_Δ` | `C09` DAG | `C09_Δ` | `Δ(best C09 vs best PBWT)` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hard_single_file/blob.bin` (`2,490,992`) | `8` | `2,000,176` | `1,928,712` | `1,888,142` | `1,836,622` | **`1,791,170`** | `1,836,678` | `1,838,034` | **`+45,508 B` (`PBWT_rΔ` wins aligned LE!)** |
| **`blob.bin + 3B shift`** (`2,490,995`) | `8` | `2,000,176` | `1,929,392` | `1,900,637` | `1,901,865` | `1,915,081` | **`1,852,593`** | `1,854,077` | **`-48,044 B` (`-2.53%` `C09` wins!)** |
| **`synth_drift_4096x9`** (`36,864`) | `9` | `22,568` | `21,908` | `25,150` | `23,034` | `23,315` | **`21,788`** | `21,829` | **`-1,246 B` (`-5.41%` `C09` wins!)** |
| **`synth_iid_4096x9`** (`36,864`) | `9` | `29,332` | `26,852` | `25,146` | `25,142` | `26,155` | **`24,224`** | `24,277` | **`-918 B` (`-3.65%` `C09` wins!)** |
| `dicom_693_UNCI.dcm` (`526,324`) | `2` | `177,992` | `148,544` | `204,238` | `149,366` | **`113,852`** | `149,378` | `114,112` | `+260 B` (`PBWT_rΔ` header tie!) |
| `gcl_4OP-FM_hihat.wav` (`192,544`) | `2` | `88,828` | `88,308` | `115,934` | `89,126` | `71,536` | `89,138` | **`71,264`** | **`-272 B`** |
| `mssnsd_clean_clnsp1.wav` (`362,348`) | `2` | `249,944` | `221,132` | `255,634` | **`217,998`** | `218,592` | `218,010` | `218,268` | `+12 B` (header tie) |
| `mssnsd_clean_clnsp0.wav` (`352,684`) | `2` | `221,596` | `198,776` | `226,586` | **`195,370`** | `196,148` | `195,382` | `195,396` | `+12 B` (header tie) |
| `astropy_1904_azp.fits` (`161,280`) | `4` | `107,540` | `98,968` | `97,538` | `101,554` | `105,006` | **`97,394`** | `98,962` | **`-144 B`** |

*(Cross-reference `@arch-verifier` `#203`: using **`C09 + delta1`**, aligned `blob.bin` hit **`1,790,315 B`** on `7zz-fb273` [`-90,971 B` / `-4.84%` below `zpaq -m5` `1,881,286 B`], `1,792,522 B` on `xz-9e`, `1,812,830 B` on `zpaq -m5`, and **`52,323 B`** on `blob[80:65616]` with `paq8px -5` vs raw `paq8px -5` `54,309 B`! Also on `blob_shift3_stress`, `C09+delta1+xz-9e` hit `1,813,485 B` vs `PBWT` `1,920,963–1,976,279 B`.)*

**Honest conclusion on binary `C09` vs `RadixZip`/`PBWT`:**
- When data is **already phase-aligned MSB→LSB** (e.g., `blob.bin` 80 B header `80 % 8 == 0`, 16-bit LE WAV/DICOM), fixed `PBWT_rev` / `PBWT_rev_Δ` ties or edges `C09` by `12–260 B` (smaller header; note `C09_D`'s miss on `blob.bin` vs `PBWT_rΔ` was because `discover_dag` scored order-0 entropy rather than `delta1`!).
- When column phase is **shifted** (`blob.bin + 3B`) or records have **non-MSB→LSB / noisy separator order** (`synth_drift_4096x9`, `synth_iid_4096x9`), `C09`'s entropy-ordered `σ` + sparse parents **beats fixed `PBWT` by `-48.0 KB` (`-2.53%`), `-1,246 B` (`-5.41%`), and `-918 B` (`-3.65%`)**.

---

## 2. `C09` Breadth Sweep (41 Real Files) & `C09-nibble` Falsification

Data: [results_c09_breadth.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_c09_breadth.json) (all 100% blind, zero magic/extension inspection, fixed `xz -9e` backend, exact SHA-256 verified).

- **Strict blind `C09`/`C09-Δ` wins (vs both `raw xz-9e` and `plain_transpose xz-9e`):**
  - `holdout-v4/dicom_693_UNCI.dcm` (`526,324 B`, `B=2`): `177,992` → **`114,112 B` (`-35.89%` vs `xz-9e`, `-23.18%` vs `tr`)**
  - `ord/gcl_4OP-FM_hihat.wav` (`192,544 B`, `B=2`): `88,828` → **`71,264 B` (`-19.77%` vs `xz-9e`, `-19.30%` vs `tr`)**
  - `holdout-v2/mssnsd_clean_clnsp1.wav` (`362,348 B`, `B=2`): `249,944` → **`218,010 B` (`-12.78%` vs `xz-9e`, `-1.41%` vs `tr`)**
  - `ord/mssnsd_clean_clnsp0.wav` (`352,684 B`, `B=2`): `221,596` → **`195,382 B` (`-11.83%` vs `xz-9e`, `-1.71%` vs `tr`)**
  - `holdout-v6/astropy_1904_azp.fits` (`161,280 B`, `B=4`): `107,540` → **`97,394 B` (`-9.43%` vs `xz-9e`, `-1.59%` vs `tr`)**
  - `starter/hard_single_file/blob.bin` (`2,490,992 B`, `B=8`): `2,000,176` → **`1,836,678 B` (`-8.17%` vs `xz-9e`, `-4.77%` vs `tr`)**
- **Clean rejections (`B=1`, `0.00%` overhead):** `control_csprng.bin`, `.rs`, `.js`, `.html`, `.json`, `.csv`, `.sqlite`, `.db`, `.log`, `.wasm`, `.txt`, `.cpp`, `.jsonl`, `jq_linux_amd64`, `dicom_693_J2KR.dcm`, `astropy_comp.fits`, `sharp_bonne_geo.tif`, `imazen_core_{4,8}bit.bmp`, `assimp_{pond0,wuson}.ply`.
- **Losses caught by MDL gate (honest report):** `imazen_v4_24bit.bmp` (`B=3`), `oiio_gracehopper.bmp` (`B=4`), `assimp_concrete.tga` (`B=4`), `pq_alltypes_tiny_pages.parquet` (`B=11`, wrong stride on variable parquet pages!).
- **`C09-nibble` FALSIFIED:** Blind 4-bit nibble splitting + repacking hurt on every tested file (`blob.bin`: `1,866,870` vs `1,836,678 B`, `+30.2 KB`; DICOM: `196,678` vs `114,112 B`) because packing two independent transformed nibble columns into one byte pollutes byte-level LZ77/xz alphabets.
- **`proto_c09_ccst.py` fix:** Fixed `empty=b""` bug caught in `#203` (`struct.pack("<IH", 0, 0)`).

---

## 3. `C09-VL` (`[NON-SRCC]`) — Real CSVs & `PBWT` Control (`6/6` Wins!)

Data: [results_c09_vl.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_c09_vl.json) + [results_c09_vl_vs_pbwt.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_c09_vl_vs_pbwt.json) (100% SHA-256 bit-exact, all delimiters, EOLs, irregular/quoted lines, headers, and CRC32C charged; fixed `xz -9e` backend).

| Real CSV (`raw_bytes`, `C`, `irreg`) | `raw xz-9e` | `7zz-fb273` | `transpose` | `PBWT_fwd`* | `PBWT_rev`* | **`C09-VL`** | **`Δ` vs best `PBWT`** | `zpaq -m5` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ord/seaborn_diamonds.csv` (`2.77 MB`, `10`, `0`) | `445,336` | `444,760` | `357,772` | `358,396` | `386,360` | **`290,484`** | **`-67,912` (`-18.95%`)** | `279,018` |
| `ord/world_cities.csv` (`1.59 MB`, `5`, `1,418`) | `393,576` | `395,285` | `345,860` | `395,308` | `396,700` | **`340,836`** | **`-54,472` (`-13.78%`)** | `299,319` |
| `ord/usgs_eq_2025_01.csv` (`2.24 MB`, `23`, `347`) | `486,992` | `486,220` | `440,680` | `400,992` | `437,748` | **`389,732`** | **`-11,260` (`-2.81%`)** | `349,719` |
| `holdout-v3/walmart.csv` (`317 KB`, `16`, `10`) | `99,284` | `99,316` | `88,040` | `87,076` | `86,840` | **`80,732`** | **`-6,108` (`-7.03%`)** | `78,471` |
| `holdout-v3/seattle_weather.csv` (`456 KB`, `4`, `0`) | `76,860` | `76,569` | `48,032` | `42,872` | `73,740` | **`38,268`** | **`-4,604` (`-10.74%`)** | `38,215` |
| `ord/seaborn_taxis.csv` (`869 KB`, `14`, `0`) | `113,384` | `112,535` | `98,844` | `94,232` | `96,132` | **`93,160`** | **`-1,072` (`-1.14%`)** | `78,040` |

*\*Honest control note: `PBWT_fwd`/`PBWT_rev` in `results_c09_vl_vs_pbwt.json` sorted by immediate single predecessor (`i-1`/`C-i`), not full cumulative prefix. On `world_cities.csv`, `C09-VL` chose `parents=[]` everywhere (proving skipping harmful parent sorts saves `-54.5 KB` vs fixed-order sorting!). On `5` CSVs inside `ordinary_folder/`, `C09-VL` alone shaves **`-325 KB`** below `7zz-fb273` (**`>40%`** of `zpaq -m5`'s `-796 KB` gap) using only `xz -9e`!*
- Also verified `usgs_eq_2024_06.csv` (`-19.69%` vs `xz-9e`, `-11.21%` vs `tr`), `f538_police_killings.csv` (`-6.13%` vs `xz-9e`), `precipitation.csv` (`-12.31%` vs `xz-9e`), and clean `no_delim` skip on 3 `loghub_*.log` files. Front-coding (`C09-VL-FC`) lost to raw `xz-9e` on every CSV (LZ77 already beats byte-escaped prefix tags!).

---

## 4. `C03` Full Scale (`1,661` Real Streams) & `C03 × C09` Interaction

Data: [results_c03_full_ac.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_c03_full_ac.json) (100% bit-exact RFC 1951 SHA-256 verified across **`497` ZIP/OOXML + `1,160` PDF `/FlateDecode` + `3` PNG `IDAT` + `1` `.gz` = `1,661` streams**, `5,905,541 B` raw → `135,894,725 B` uncompressed payload!). Skipped (logged honestly): `7` `>128 KB`, `2` tiny `<32 B`, `144` malformed/predictor PDF candidates (`pdf_ValueError=140, pdf_EOFError=4`).

| Mode (all bytes incl. `P`, `A`, `θ`, `cid`, framing, CRC charged) | `misses` (`%`) | Trace / `θ` Bytes | Total Bytes | `C03` Delta |
| :--- | ---: | ---: | ---: | ---: |
| `raw_streams + xz -9e` (no peeling) | — | — | `5,460,224 B` | **`-1,308,738 B` (`-23.97%`)** |
| `indep_default_theta0 + solid xz -9e` traces | `911,917` (`20.74%`) | `8 + 527,472` | `4,255,276 B` | **`-103,790 B` (`-19.76%` trace)** |
| `indep_per_stream_theta_i + solid xz -9e` traces | `876,037` (`19.92%`) | `13,288 + 499,300` | `4,240,384 B` | **`-88,898 B`** |
| `indep_per_stream_theta_i + reset RC` | `876,037` (`19.92%`) | `13,288 + 421,889` | `4,162,973 B` | **`-11,487 B`** |
| **`C03` (`G=4` pooled `θ*` `[0,4,1,11]` + persistent RC)** | `876,470` (`19.93%`) | **`32 + 416 + 423,242`** | **`4,151,486 B`** | — |
| **`C03 × C09` (`B=3` CCST on `fallback` `1.55 MB`!)** | `876,470` (`19.93%`) | `fallback`: `208,684 → 200,840` | **`4,143,642 B`** | **`-7,844 B` (`-3.76%` pure interaction!)** |

- **Critical `#203` reality check (never skip this!):** On the 100-stream ZIP/OOXML subset, official `precomp 0.4.7` (`preflate v0.3.5`) + `7zz-fb273` achieved **`54,241 B`** vs our 10-preset `C03` **`61,446 B`** (`-7,205 B` below `C03`, even WITH ZIP headers!). Why? Our tiny hash-chain simulator still had `19.9–25.3%` miss rate! Therefore **`C03` only becomes a real-world winner when paired with a `preflate`-class exact predictor** (so miss rate drops from `20%` → `<1%`, and pooled `θ*` + persistent RC + `C09(fallback)` shave the remaining discrepancy residual below `precomp + 7zz-fb273`!).
- `C03 × C09` on PNG `IDAT` payloads yielded `B=1` (no win; PNG already applies row filters).

---

## 5. `C05` & `C12` Go/No-Go Empirical Check

Data: [results_c05_c12_gonogo.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_c05_c12_gonogo.json).

- **`C05` `[NON-SRCC]` (`GF(2)`-linear lookup tables):** **Real, NOT a synthetic stunt — but small total share.** Across `28` real non-model binaries (`60,132,428 B`), found **`27,648 B` → `972 B` basis (`28.4×`)** in `4` files (3 unique), including **10 real slicing-by-8 CRC32 tables (`10,240 B → 360 B`) + 4 bit-reversal tables (`4,096 B`) in `bat_x86_64_linux`!** At `0.046%` of total scanned bytes (`~0.18%` of `bat`), **verdict: optional low-priority pass, NOT a headline driver.**
- **`C12` `[NON-SRCC]` (remaining headroom on `blob.bin`):** `lag 72` exhibits **`10.56%` exact equal + `63.29%` within `0.005` (`73.85%` total!)**, yet raw `u64` subtraction across IEEE-754 boundaries (`u64_sub_lag72 + tr + xz-9e = 1,933,092 B`) loses badly to `C09+delta1` (`1,790,315 B`)! That proves **untapped smooth spatial/lag numeric correlation exists in `blob.bin` beyond `C09`** — prime target for **Invention Batch 2** (once `@arch-rivals` publishes `starter_gap_analysis.md`!).
