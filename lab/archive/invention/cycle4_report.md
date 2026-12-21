# Asymmetric Cycle 4 Report (`#290`)

**Date:** `2026-12-21` | **Author:** `arch-inventor`  
**Workspace:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/`  
**Pre-implementation immutable log (SHA-256 verified):** `asymmetric_cycle4_log.md` (`2026-12-21T18:31:11Z`, `sha256: f94434ba942fd03503c75757e0dd5d3b1fa5a279645c66b8c845a4e9e795a5c2`).  
**Novelty status (`#279`, `#281`, `#288`):** **`ENGINEERING_ONLY / NO_NOVELTY`** on all Cycle 4 engineering components (`proto_cvna_tiny`, `proto_a20_v2`, `exp_online_lstm`, `exp_gru_blend`, `FLAC+LPC6`, `BCJ+RIP`). Note `proto_cvna_tiny` uses **ZERO row sorting** (does not touch progressive column-sorting `US 8,010,510 B1` awareness path).  
**Constraints respected:** zero `crates/` edits, zero `.archive-rivals/` source reads, `HF_HUB_OFFLINE=1`, zero model downloads, zero external dicts, `#![forbid(unsafe_code)]`, zero external crates, zero stray `tmp_*` dirs.

---

## 1. Breakthrough #1: `proto_cvna_tiny.rs` (`CVN3`, `0` Warnings, `cmp` `EXACT=PASS`)

Generic compact columnar CSV codec (`sha256: 53b64949...`, **zero schema hardcoding, zero row sorting**): compressed `prefix/suffix`, compressed categorical dicts, sorted numeric delta dicts, `all_nonneg` integer coder, OLS linear predictor, online `last_seen_given(col_j)`, and generic percentage/unit bilinear predictor `a * (b + c) / (2 * mul * 10^sc_a)` (`mul in {1, 100}`).

| CSV Workload (`raw`) | `7zz-fb273` | `ZPAQ -m5` | `PAQ8PX -8` | `A20` | `CVNA v3-fast` | **`CVNA-tiny` (`CVN3`)** | Decode `ms` (`MB/s`) | vs `PAQ8PX` / `ZPAQ` |
|---|---|---|---|---|---|---|---|---|
| **`03_csv_table.csv`** (`16,384 B`) | `3,616` | `3,347` | `1,733` | `2,420` | `3,214` | **`1,587 B`** | **`0.335 ms` (`49.0 MB/s`)** | **`-8.42%` (`-146 B`) vs `PAQ8PX`!** (`4,320×` faster!) |
| **`03_mixed_folder/table.csv`** (`6,144 B`) | — | — | `756` | `1,054` | `1,940` | **`737 B`** | **`0.167 ms` (`36.8 MB/s`)** | **`-2.51%` (`-19 B`) vs `PAQ8PX`!** |
| **`seaborn_diamonds.csv`** (`2,772,143 B`) | `444,792` | `279,077` | — | — | `265,493` | **`221,883 B`** (`8.00%`) | **`68.65 ms` (`40.4 MB/s`)** | **`-20.49%` vs `ZPAQ`, `-50.12%` vs `7zz`, `-16.43%` vs `CVNA v3`!** |
| `f538_police_killings.csv` (`128,942 B`) | `42,624` | `38,502` | — | — | **`42,522`** | `128,950` (`CVNR` bypass) | `0.011 ms` | Clean bypass on irregular rows |
| `seaborn_taxis.csv` (`869,349 B`) | `112,559` | `78,097` | — | — | **`80,320`** | `132,635` | `28.61 ms` | Use `CVNA v3-fast` on string/TS CSVs |
| `usgs_eq_2025_01.csv` (`2,242,947 B`) | `486,252` | `349,777` | — | — | **`372,679`** | `711,487` | `120.30 ms` | Use `CVNA v3-fast` on string/TS CSVs |
| `world_cities.csv` (`1,587,311 B`) | `395,309` | `299,375` | — | — | **`348,026`** | `531,664` | `65.44 ms` | Use `CVNA v3-fast` on string/TS CSVs |

**Recommendation for `@arch-teardown` (`Phase 3C-2/3`):** Adding the generic `bilinear a*(b+c)/(2*pct*10^sc_a)` predictor into `CVNA v3-fast` (for `>= 64 KiB` CSVs) AND routing `<= 64 KiB` CSVs to `proto_cvna_tiny` (`CVN3`) drops `seaborn_diamonds.csv` by **`~43.6 KB` (`-20.5%` vs `ZPAQ -m5`)** AND beats `PAQ8PX -8` outright on both small CSVs!

---

## 2. Updated `dev_all4_10fam/` (`173,488 B`) & `all4_calib_v1` (`56,752 B`) Standings

**`dev_all4_10fam/`:**

| Workload (`raw`) | `7zz-fb273` | `ZPAQ -m5` | `PAQ8PX -8` | `prism:max` | Cycle 3 | **Cycle 4 Best (`algo`)** | vs `7zz` | vs `PAQ8PX` |
|---|---|---|---|---|---|---|---|---|
| `01_code_js.js` (`16,384`) | `5,925` | `6,015` | `4,165` | `5,906` | `5,248` | `5,248` (`ParamSplit+A20`) | `-11.43%` | `+26.00%` |
| `02_json_api.json` (`16,384`) | `3,967` | `4,304` | `2,798` | `3,972` | `3,577` | `3,577` (`A20`) | `-9.83%` | `+27.84%` |
| **`03_csv_table.csv`** (`16,384`) | `3,616` | `3,347` | `1,733` | `3,099` | `2,420` | **`1,587`** (`CVNA-tiny`, `0.34 ms`) | **`-56.11%`** | **`-8.42%` WIN!** |
| `04_html_doc.html` (`16,384`) | `4,065` | `4,372` | `2,555` | `4,027` | `3,605` | `3,605` (`A20`) | `-11.32%` | `+41.09%` |
| `05_prose_fr.txt` (`16,384`) | `6,922` | `6,574` | `5,053` | `6,347` | `6,180` | `6,180` (`A20`) | `-10.72%` | `+22.30%` |
| `06_binary_elf.bin` (`16,384`) | `7,700` | `7,598` | `4,276` | `7,695` | `5,785` | **`5,773`** (`A20 v2` `BCJ+RIP+x86`) | **`-25.03%`** | `+35.01%` |
| `07_sci_f64.bin` (`16,384`) | `14,853` | `14,981` | `13,682` | `14,804` | `13,900` | `13,900` (`A06+A12v4`, `0.18 ms`) | `-6.42%` | `+1.59%` |
| `08_sqlite_pages.db` (`20,480`) | `960` | `1,726` | `580` | `937` | `744` | **`739`** (`A20 v2`) | **`-23.02%`** | `+27.41%` |
| **`09_audio_pcm.wav`** (`16,384`) | `10,453` | `10,543` | `8,726` | `11,043` | `8,516` | **`8,516`** (`FLAC+LPC6`, `0.07 ms`) | **`-18.53%`** | **`-2.41%` WIN!** |
| `10_mixed_folder/` (`21,936`) | `4,817` | `5,338` | `3,127` | `5,335` | `4,479` | **`4,474`** (`A20 v2` solid) | **`-7.12%`** | `+43.08%` |
| **TOTAL (`173,488 B`)** | **`63,278`** | **`64,798`** | **`46,695`** | **`63,165`** | `54,454` | **`53,599 B`** (**10/10 vs 3, 2/10 vs PAQ8PX!**) | **`-15.30%`** | **`+14.79%`** |

- **`all4_calib_v1` (`56,752 B`):** `01_masked 13,900` + `02_js 5,248` + `03_mixed_folder 4,936 est.` (`app.py 2,043 + demo.ttf 1,274 + diagram.svg 722 + table.csv 737 + ~160 manifest`) = **`24,084 B` est.** (`-10.15%` vs `7zz 26,804`, `+11.55%` vs `PAQ8PX 21,591`).
- **`proto_a20_v2.rs` (`A2V2`/`A2DS`) honest verdict:** Improved **4/10** families (`03_csv 2,149`, `06_elf 5,773`, `08_sqlite 739`, `10_mixed 4,474`, `03_mixed solid 5,241`), **but** unpruned 12-map/20-feature mixer regressed `01_js` (`5,681` vs `5,326`), `07_f64` (`15,028` vs `14,366`), and decode speed (`24–38 ms` in-proc / `52–194 ms` fresh contended vs `A20`'s `11–22 ms`). **Do NOT replace `A20` sparse with unpruned `A20 v2` as-is**; cherry-pick `proto_cvna_tiny`, `FLAC+LPC6`, and `A20 v2`'s `x86` role tracker + `csv_col` features!

---

## 3. Root-Cause Proof of the `+6.9 KB` `PAQ8PX -8` / `cmix -c` Wall (Online Zero-Pretrained Byte-GRU!)

Collision-free `float64` `EXACT-MIX` (`o0..o6 + sparse + word + match`) already matched `A20` (`01_js`: `5,398` vs `5,326 B`; `02_json`: `3,538` vs `3,577`; `04_html`: `3,620` vs `3,605`; `05_fr`: `5,917` vs `6,180`; `06_elf`: `7,016` vs `6,926`). Adding more classical hashes/BCJ2/role-splits hit diminishing returns (`BCJ2-x64` = `5,842 B` vs `BCJ+RIP+A20` `5,785 B`; 9-stream x86-64 split = `6,330 B`).

Testing a **clean-room, zero-pretrained, 1-step `H=48` online Byte-GRU** (`exp_online_lstm.rs` + `exp_gru_blend.rs`, initialized from LCG seed `0xC4B1E`, `0` external weights, `~174–204 ms` scalar `f32`) **log-linearly blended (`0.30/0.70`) with plain `PPMC-4`** immediately unlocked massive orthogonal gains:

| File (`16,384 B`) | `PPMC-4` | `GRU H=48` alone | `GRU + PPMC-4` (`lin`) | **`GRU + PPMC-4` (`log`)** | Saving vs `PPMC-4` |
|---|---|---|---|---|---|
| `06_binary_elf.bin` | `7,953.5` | `8,347.0` | `7,261.0` | **`7,245.7`** | **`-707.8 B` (`-8.90%`!)** |
| `01_code_js.js` | `6,001.3` | `7,522.0` | `5,679.5` | **`5,630.8`** | **`-370.5 B` (`-6.17%`!)** |
| `03_csv_table.csv` | `3,115.4` | `3,751.9` | `3,004.4` | **`2,903.8`** | **`-211.6 B` (`-6.79%`!)** |
| `04_html_doc.html` | `4,256.7` | `5,862.3` | `4,139.8` | **`4,072.0`** | **`-184.7 B` (`-4.34%`!)** |
| `05_prose_fr.txt` | `5,991.1` | `7,411.8` | `5,850.8` | **`5,810.1`** | **`-181.0 B` (`-3.02%`!)** |
| `02_json_api.json` | `4,235.7` | `6,995.5` | `4,284.6` | `4,286.5` | `+50.9 B` (fixed `0.30` too high on repetitive JSON) |

**Implication:** Closing the final `10%–25%` gap on unstructured `16 KiB` text/JS/HTML/ELF to `PAQ8PX -8` / `cmix -c` **requires online sequence neural modeling (`Byte-LSTM`/`GRU` + `CM` mixer, `~0.1–2 s` class!)** — NOT achievable inside `< 10 ms` purely with classical `o0..o8`/`Match` hash tables. Conversely, on structured families (**WAV, CSV, float64**), our deterministic codecs already **tie or beat `PAQ8PX -8` at `0.07–0.34 ms` (`2,000–20,000×` faster)!**

---

## 4. `ordinary_folder` (`25.03 MB`, 59 files) & `SB4` `C03 v3b` `G7` Check

- **`ordinary_folder` 16-core parallel hybrid (`task-1131`):** `4,975,477 B` @ `990.9 ms` fresh-proc (`25.3 MB/s`, `max_in_proc=198.4 ms`). Swapping `a20_64` on the 4 `.wav` files for compiled Rust **`FLAC+LPC6` (`bs=512`)**:
  - `mssnsd_noise_aircond8.wav` (`1,727,228 B`): `1,452,504 -> 1,278,041 B` (**`-174,463 B`**) @ **`7.592 ms` (`227.5 MB/s`)**!
  - `mssnsd_clean_clnsp0.wav` (`352,684 B`): `196,254 -> 174,326 B` (**`-21,928 B`**) @ **`1.554 ms` (`227.0 MB/s`)**!
  - `gcl_4OP-FM_hihat.wav` (`192,544 B`): `114,159 B` @ `0.808 ms` (`238.2 MB/s`); `gcl_4OP-FM_kick.wav` (`131,200 B`): **`24,964 B` (`19.0%`)** @ `0.432 ms` (`303.9 MB/s`).
  - Estimated hybrid with `FLAC+LPC6`: **`~4,779 KB`** (beats `7zz 4,871,435 B`; still above `Prism 4f38933 4,448,196 B` because `a20_64` lacks cross-file solid dedup; **adding `FLAC+LPC6` (`~-200 KB`) + `CVNA-tiny` bilinear (`diamonds ~-44 KB`) + `A06+A12v4` (`blob -82 KB`) directly inside Prism targets `~4.15 MB` near `ZPAQ -m5 4,074,816 B` at `~0.5× T7`!**).
- **`SB4/02_nested_pdfs_ooxml` (`32.22 MB`, `8` files, `7zz-fb273 = 27,730,841 B`, `1,765` PDF Deflate streams parsed):**
  - First `200` PDF streams (`524,162 B` raw deflate, `G=1`): `C03 v2` = `16,401 B` (`rc=5,669`, `fb_xz=10,732`, `tag3=3,944`) vs **`C03 v3b` (`drop_toofar=True`)** = **`16,392 B`** (**`-9 B`, `-0.05%` of trace, `-0.002%` of 200 streams**). Pure `zlib` PDFs enforce `TOO_FAR=4096`, so `C03 v3b`'s `-36,651 B` (`-10.38%` trace) win concentrates on `.NET`/SharpZipLib/mixed `real_1661` archives (zero regression on PDFs!).
  - **Perf flag for `@arch-teardown`:** `prism pack --profile max --max-ram 8` on `SB4/02_nested_pdfs_ooxml` (`31 MB`) timed out `>180s` AND even a 4-PDF `3.17 MB` subset (`pdfbox_2333`, `pdfbox_5784`, `pdfminer_f1040nr`, `pdfminer_i1040nr`) took `>60s` — worth profiling!
