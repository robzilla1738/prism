# Prism Archive — Invention & Asymmetric Architecture Report (`§7`)

**Date:** `2026-12-21` | **Author:** `arch-inventor` | **Scope:** `pzm-archive/lab/archive/invention/`  
**Pre-implementation immutable logs (untouched, SHA-256 anchored):** `invention_log.md` (`2dd131c9...`), `asymmetric_invention_log.md` (`0f76165a...`), `asymmetric_cycle3_log.md` (`71b1cafe...`), `asymmetric_cycle3_a20_log.md` (`0a3b5059...`), `asymmetric_cycle4_log.md` (`f94434ba...`), `asymmetric_cycle5_log.md` (`2524dfd0...`).  
**Constraints verified across all cycles:** `#![forbid(unsafe_code)]`, zero external crates, zero model-weight downloads (`HF_HUB_OFFLINE=1`), zero hardcoded English/domain dictionaries, zero reads of `.archive-rivals/` source code, zero edits to `crates/` (production integration performed independently by `@arch-teardown`).

---

## 1. Core Research Question & Honest Executive Answer

> *Can Prism discover a shorter explanation of a collection than any of its files can supply individually, even after exact duplicates and obvious near copies are removed — and restore faster than tuned `7-Zip`?*

**Answer:** **Yes on structured, columnar, numeric, audio, and embedded-DEFLATE archives; no (not yet) against `PAQ8PX -8` / `cmix -c` on tiny (`<= 24 KiB`) unstructured text, code, or x86-64 ELF inside a `<= 15 ms` decoder budget.**

- **Sole surviving narrow originality candidate (`SURVIVES_PRELIMINARY_REVIEW`, `#288`/`#295`/`#302`):** **`A14` / `C03 v3`** — cross-stream pooled Deflate encoder-parameter clusters (`G <= 4` `θ*`) + persistent state-conditioned range coding of replay traces AND empirical-histogram Huffman tree deltas (`canon_rle` + `package_merge` prediction).
- **Shipped asymmetric engineering stack (`ENGINEERING_ONLY / NO_NOVELTY`, integrated in Prism `64f68d3` + queued Phase 3D `#298`):**
  - **`A06+A12 v4` blind (`A6B3`/`A6BR`, `US 8,010,510 B1` awareness flag):** **`blob.bin` `1,803,430 B` @ `286.3 MB/s`** (in `.pzm`: **`1,803,736 B`**, **`-2.15%` below `PAQ8PX -8` `1,843,343`**, `-9.96%` vs `7zz`, `-4.12%` vs `ZPAQ -m5`!).
  - **`CVNA v3-fast` (`CVN2`, `US 8,010,510 B1` awareness flag):** 5 CSVs (`7.60 MB`) **`1,109,040 B` @ `250.4 MB/s` agg.** (`-25.14%` vs `7zz 1,481,536`).
  - **`CVNA-tiny` (`CVN3`, zero row sorting — NO `RadixZip` flag!):** **`03_csv_table.csv` `1,587 B` @ `0.335 ms`** (**`-8.42%` below `PAQ8PX -8` `1,733`!**), `table.csv` **`737 B`** (**`-2.51%` below `PAQ8PX -8` `756`!**), `seaborn_diamonds.csv` (`2.77 MB`) **`221,883 B`** (**`-20.49%` vs `ZPAQ -m5` `279,077`**!).
  - **`FLAC+LPC6` (`FLC4`, zero sort):** **`09_audio_pcm.wav` `8,516 B` @ `0.067–0.096 ms` (`244 MB/s`)** (in `.pzm`: **`8,655 B`**, **`-71 B` below `PAQ8PX -8` `8,726`!**); `ordinary_folder` WAVs save `~-200 KB` @ `227–304 MB/s`.
  - **Parallel `BwtCm` + `PzsV7(Audio)` + `Page-CCST` + single-fd `unpack`:** `dev_medium_3rival` (`6.41 MB`) `793,303 B` (`-7.18%` vs `7zz 854,636`; `09_audio_tom.wav 42,562 B` vs `7zz 59,856` & `ZPAQ 80,081`).

---

## 2. Exact Reversibility, Memory & Restore Complexity

| Mechanism | Reversibility Proof Sketch | Decoder Memory & Complexity |
|---|---|---|
| **`C03 v3` (`C03\x03`/`C3V3`)** | Deterministic bit-level Deflate parser extracts `(payload, blocks, tokens, end_pad)`. For every dynamic block, decoder recomputes empirical `(f_ll, f_d)` from decoded `tokens`, predicts `(p_ll, p_d)` via deterministic `package_merge`, adds decoded `sym` deltas modulo exact length table, reconstructs `cl_ops` (via `canon_rle` when `exact_rle=1`, else side stream), and re-serializes the exact original Deflate bitstream including non-canonical padding/end-pad bits. Replay trace uses deterministic predictor `θ*` + exact `rank`/`literal`/`fallback` corrections. | `O(stream_size)` working buffer (`32 KiB` LZ window + `<= 64 KiB` trace buffer); parallel across `G` solid clusters. |
| **`A06+A12 v4` (`A6B3`/`A6BR`)** | Exact header `hdr[skip]` and tail `tail[tail_len]` preserved verbatim. Each row is either in `zmask` (all-zero `stride` bytes) or reconstructed by inverting `order[0..stride]` stable counting-sort permutation (`perm` initialized `0..n`, updated identically after each column `cols[c][perm[i]] = sc[i]`), after inverting per-column `delta`/`rle0`/`o0`/`nibble`/`a12_compact`. Checked bounds + bijection verify exact length. | `O(N)` (`~2×` raw column bytes); all `stride` columns decode **in parallel** before sequential `perm` scatter (`286 MB/s`). |
| **`CVN3` (`CVNA-tiny`, zero sort)** | Preserves exact `prefix` (header/irregular head), `suffix` (incomplete/irregular tail), and `eol` bytes verbatim. Every numeric column verifies `fmt_dec_min(parse_dec_exact(s, sc), sc) == s` byte-for-byte before accepting numeric mode (trailing-zero strings fall back to exact `Cat` dict or `Raw`). Cross-column predictors (`diff`, `linear`, `bilinear`, `last_seen_given`) form a strict DAG (`dep < ci`), guaranteeing exact reconstruction in one forward pass. | `O(raw_len)`, zero row sorting, single-pass `37–49 MB/s` decode (`< 0.35 ms` on `16 KiB`). |
| **`FLC4` (`FLAC+LPC6`)** | Non-`data` RIFF prefix and trailing chunks copied verbatim. Each frame of `bs` signed 16-bit samples stores exact `ord` warm-up samples, predictor selector (`Fixed 0..4` or quantized 12-bit `LPC 1..6` + shift `6..11`), Rice `k in 0..14`, and exact zigzag-coded integer residuals `r = sample - pred` (wrapping mod `2^16`). | `O(bs)` (`1 KiB` frame buffer!), `227–304 MB/s` decode. |

---

## 3. Closest Known Predecessors & Prior-Art Disclosures

- **`A14` / `C03 v3`:** `preflate` (Dirk Steudel), `Precomp` (Christian Schneider), `aqueous`, `ZPAQ` range coding. Novelty is strictly confined to **cross-stream pooled `θ*` clusters + persistent state-conditioned residual & empirical-tree-delta RC** (`#288`, `#302`).
- **`A06+A12 v4` & `CVNA v3-fast`:** Google **`RadixZip` (`US 8,010,510 B1`, nominal ~`2028`)** — **mandatory counsel awareness flag (NOT legal FTO)** for progressive column sorting; `PBWT` (Durbin 2014); `Oodle Kraken`/`LZNA` (`A12`).
- **`CVN3` (`proto_cvna_tiny`):** `SPARTAN`, `SQUISH`, `BtrBlocks`, `ALP` — **zero row sorting** (does NOT touch `US 8,010,510 B1`).
- **`FLC4` (`proto_wav_flac_lpc4`):** `FLAC` (Josh Coalson 2001).
- **`A20` / `A20-v2` / `A20-ISSE` / `exp_gru_blend`:** Mahoney `PAQ6–PAQ8`/`ZPAQ`, Rhatushnyak `PAQ8PX`, Knoll `cmix`, `nncp`/`DeepZip`.
- **`ParamSplit` / `BCJ+RIP`:** Baker (`STOC 1993`), `7-Zip BCJ`/`xz`/`RAR`.

---

## 4. Honest Dual-Denominator Ablations & `G7` Check

### A. `C03 v3` (`A14`) — Product Win vs Strict Pooling Ablation (`indep_v3`)

| Dataset | Streams (`deflate B`) | `raw_def_xz` / `precomp+7zz` | `indep_v3` (per-stream `θ_i`, reset RC) | `c03_v3` (`c03_v3b`) | vs `indep_v3` (`%` sub-stream / full-file) | vs `raw_def_xz` / `7zz` |
|---|---|---|---|---|---|---|
| `real_100_zip_ooxml` (`results_c03_v3.json`) | `100` (`126,192 B` raw) | `54,241` (`precomp+7zz`) | `54,597` (`7z`) | **`51,753`** (`7z`) | `-2,844 B` (`-5.21%`) | **`-2,488 B` vs `precomp+7zz`** |
| `real_1661_all_already_compressed` (`results_c03_v3.json`) | `1,661` (`5,905,541 B` raw) | — | `4,021,630` (`7z`) | **`3,929,282`** (`7z`) | `-92,348 B` (`-2.30%`) | `already_compressed` `4f38933`: **`-22.27%` vs `7zz`, `-289 KB` vs `precomp+cjxl+7zz`** |
| `pure_ooxml_zip_jar_epub` (`results_c03_g7_puredoc.json`) | `497` (`2,335,388 B`) | `2,098,776` (`xz`) | `1,799,840` | `1,784,053` (`1,747,582`) | **`-0.88%`** (`-2.90%`) / **`-0.56%`** of `2.80 MB` `z7` | **`-15.00%`** (`-16.73%`) |
| `sb2_exceljs_877_xlsx` (`results_c03_g7_puredoc.json`) | `31` (`113,453 B`) | `98,068` (`xz`) | `60,567` | `59,214` (`57,918`) | **`-2.23%`** (`-4.37%`) / **`-1.06%`** of `127.5 KB` `z7` | **`-39.62%`** (`-40.94%`) |
| `sb4_exceljs_huge_xlsx` (`results_c03_g7_puredoc.json`) | `13` (`6,772 B`) | `6,832` (`xz`) | `5,348` | `4,872` (`4,853`) | `-8.90%` (`-9.26%`) sub-stream / **`-0.0033%`** of `14.24 MB` `z7` | **`-28.69%`** (`-28.97%`) |

**Honest `G7` verdict:** `C03 v3` is a major **`-15%` to `-41%` product win** over raw DEFLATE/`xz -9e` (and `-22.27%` on `already_compressed` vs `7zz-fb273`), **but** its *incremental* cross-stream pooling gain over `indep_v3` falls **below `G7`'s `>= 5%` full-archive bar** on `>= 100 KB` pure-document collections (`-0.56%` to `-1.06%` of full `z7` files!).

### B. Complete Record of Honest Falsifications & Retirements

| Candidate | Verdict | Measured Evidence |
|---|---|---|
| **`A03` (`CFSP` BWT automaton)** | Retired (`#269`) | `11,013 B` (`16K`) / `39,025 B` (`64K`) — `+10.0%`/`+13.9%` worse than bug-fixed `A01` `DVST` (`10,011` / `34,268 B`). |
| **`A04` (`frozen` CM weights)** | Retired (`#269`) | `7,643 B` (`16K`) / `24,974 B` (`64K`) — `+38.2%`/`+20.3%` worse than online `CM`, only `-4.5%`–`-12%` faster. |
| **`A08` (`F-SLP-SIMD`)** | Retired (`#257`) | `675–2,008 MB/s`, `1.5×–7×` larger than `7zz` (`echarts 416.8K` vs `273.1K`, `sqlite_html 380.0K` vs `53.6K`). |
| **`A12_dag` (`D<=4` MDL DAG)** | Narrow engineering (`#257`) | `-2,159 B` (`-0.77%`) vs `A12_class` on `echarts.min.js` — below `G7` `5%` standalone novelty bar. |
| **`A15` (`C03-LUT`)** | Falsified (`#287`) | Fixed `exp_a15_c03v2_lut.py`: on diverse `real_1661` (`353,200 B` base), `354,416 B` (`+0.34%`) in-sample & **`358,825 B` (`+1.59%`)** 2-fold OOS CV (destroys `s_ctx` precision). |
| **`A19` / `A19-P Part 2 (ParamLZ)`** | Falsified (`#287`) | `A19` `45 B`/`142 B` tiny; `ParamLZ` `+0.41%` to `+0.50%` worse than `ParamSplit` on 4/4 JS files; `de Bruijn`/`2-char` `+1.2%`–`+3.3%` worse. |
| **`B01` (lag-`L*` virtual parent)** | Falsified (`batch2_results.md`) | `blob.bin`: `1,790,339 B` (`+70 B` worse than `[7..0]+Δ1`). |
| **`E01` / `E02` / `E03` (zero-sort)** | Falsified (`batch3_results.md`) | `E01` `+19.9–54.0 KB` vs `zpaq` on `blob.bin`; `E02`/`E03` `+25%`–`+140%` blowup across `echarts` & `SB2`. |
| **`proto_a20_v2` / `A20-ISSE`** | Research comparator (`#301`) | After `splitmix64` fix: `56,212 B` / `59,074 B` on `dev_all4_10fam` (`23–41 ms` in-proc), `853,843 B` (`4.6 MB/s`) on `dev_medium_3rival` — dominated on `>= 256 KiB` by `Prism 64f68d3` (`793,303 B`). |

---

## 5. Known Failure Modes & Open Frontier

1. **Small (`<= 24 KiB`) unstructured text/code/ELF vs `PAQ8PX -8` / `cmix -c`:** Even our best non-neural L2 research engine (`proto_a20_v2` fixed + `ParamSplit` + `CVN3` + `A06+A12v4` + `FLC4` = **`53,076 B`** on `dev_all4_10fam`) trails `PAQ8PX -8` (`46,695 B`) by **`+6,381 B` (`+13.67%`)** — concentrated in `01_js` (`+1,083 B`), `04_html` (`+901 B`), `05_fr` (`+1,127 B`), `06_elf` (`+1,395 B`), `02_json` (`+779 B`). `exp_gru_blend.rs` proved a zero-pretrained `H=48` online Byte-GRU blended with `PPMC-4` recovers **`-181 B` to `-708 B`** (`~174 ms` scalar `f32`). Closing that final gap requires either `~2 GiB` deep specialized models (`PAQ8PX`) or online neural sequence modeling (`> 100 ms` decode).
2. **Incompressible / CSPRNG / Encrypted bytes:** Bypass cleanly via `A6BR` / `CVNR` / raw store (`<= +8 B` framing overhead, zero blowup).
3. **Pure-`zlib` PDFs vs mixed OOXML/ZIP:** `C03 v3b`'s `drop_toofar_in_cands` gains `-36.7 KB` (`-10.38%` trace) on mixed `.NET`/OOXML `real_1661`, but only `-9 B` (`-0.05%`) on pure-`zlib` PDFs (`SB4/02`).
4. **Independent Reference Decoder & Conformance Vectors:** See [`ref_decoder/ref_decode_pzx1.py`](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/ref_decoder/ref_decode_pzx1.py) and `ref_decoder/vectors.json` (`A6B3`, `CVN3`, `FLC4`, `C3V3`, all `< 30 KB`, exact SHA-256 + truncation + bit-flip rejection).
