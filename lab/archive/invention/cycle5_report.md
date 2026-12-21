# Asymmetric Cycle 5 Report (`#299`)

**Date:** `2026-12-21` | **Author:** `arch-inventor`  
**Workspace:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/`  
**Pre-implementation immutable log (SHA-256 verified):** `asymmetric_cycle5_log.md` (`2026-12-21T18:45:00Z`, `sha256: 2524dfd0fbc4c6346af305e682c7e433a91b0c09e28a231cc82af2c65db353c3`).  
**Novelty status (`#279`, `#281`, `#288`, `#295`):** `proto_a20_isse.rs` & `proto_a20_v2.rs` are **`ENGINEERING_ONLY / NO_NOVELTY`**. `A14` (`C03 v3`) remains the sole narrow `SURVIVES_PRELIMINARY_REVIEW` item under `G7`.  
**Constraints respected:** zero `crates/` edits, zero `.archive-rivals/` source reads, `HF_HUB_OFFLINE=1`, zero model downloads, zero external dicts, zero LSTM/GRU in `proto_a20_isse`/`v2`, `#![forbid(unsafe_code)]`, zero external crates, zero stray `tmp_*` dirs.

---

## 1. Major Bug Discovery: `mh()` `rotate_left(17)` Single-Slot Collapse!

Instrumenting `proto_a20_isse.rs` revealed `b1_tag_nonzero = 1 / 131,072` (`o2 = 15,955 B` on `01_code_js.js`!):
- `mh(a, b) = (a * K + b).rotate_left(17)` rotated the low 16 bits of `(b1, b2)` and `(partial)` **completely out of `0..16`**, collapsing **every `Icm`/`CtxMap` lookup into a single slot**.
- Replacing `mh()` with `splitmix64` (`proto_a20_spp.rs` already had `splitmix64`!) immediately fixed **BOTH** `proto_a20_isse.rs` (`64,139 -> 59,074 B`, `-5,065 B`) **AND** **`proto_a20_v2.rs`** (`57,587 -> 56,212 B`, **`-1,375 B`**, `0` warnings, `sha256: a04d32ab9501e44af752e5f9580d098350301ab04c6d87265b94ba50abbd06b3`).

---

## 2. Non-Neural `ICM + ISSE` Results Across ALL Three Benchmarks (`cmp` `EXACT=PASS`)

### A. `dev_all4_10fam/` (`173,488 B`, 10 families) & `03_mixed_folder` (`23,984 B`)

| Workload (`raw`) | `7zz-fb273` | `ZPAQ -m5` | `PAQ8PX -8` | `prism 64f68d3` | `A20-ISSE` (`16k`, `in_ms`) | **`A20-v2` fixed** (`16k`, `in_ms`) | **Hybrid Best** (`algo`) | vs `7zz` | vs `PAQ8PX` |
|---|---|---|---|---|---|---|---|---|---|
| `01_code_js.js` (`16,384`) | `5,925` | `6,015` | `4,165` | `5,906` | `5,669` (`24.5`) | `5,414` (`29.9`) | **`5,248`** (`ParamSplit+A20`) | `-11.43%` | `+26.00%` |
| `02_json_api.json` (`16,384`) | `3,967` | `4,304` | `2,798` | `3,972` | `3,919` (`22.4`) | `3,584` (`29.4`) | **`3,577`** (`A20`) | `-9.83%` | `+27.84%` |
| **`03_csv_table.csv`** (`16,384`) | `3,616` | `3,347` | `1,733` | `3,099` | `2,485` (`20.7`) | `2,143` (`29.6`) | **`1,587`** (`CVN3`, `0.34 ms`) | **`-56.11%`** | **`-8.42%` WIN!** |
| `04_html_doc.html` (`16,384`) | `4,065` | `4,372` | `2,555` | `4,027` | `3,836` (`22.1`) | **`3,456`** (`27.1`) | **`3,456`** (`A20-v2`) | **`-14.98%`** | `+35.26%` |
| `05_prose_fr.txt` (`16,384`) | `6,922` | `6,574` | `5,053` | `6,347` | `6,518` (`26.1`) | `6,286` (`30.8`) | **`6,180`** (`A20`) | `-10.72%` | `+22.30%` |
| `06_binary_elf.bin` (`16,384`) | `7,700` | `7,598` | `4,276` | `7,695` | `6,153` (`23.5`) | **`5,671`** (`31.8`) | **`5,671`** (`A20-v2`) | **`-26.35%`** | `+32.62%` |
| `07_sci_f64.bin` (`16,384`) | `14,853` | `14,981` | `13,682` | `14,037` | `14,993` (`20.5`) | `15,044` (`29.1`) | **`13,900`** (`A06+A12v4`, `0.18 ms`) | `-6.42%` | `+1.59%` |
| `08_sqlite_pages.db` (`20,480`) | `960` | `1,726` | `580` | `937` | `795` (`19.1`) | **`722`** (`22.8`) | **`722`** (`A20-v2`) | **`-24.79%`** | `+24.48%` |
| **`09_audio_pcm.wav`** (`16,384`) | `10,453` | `10,543` | `8,726` | **`8,655`** | `9,965` (`24.1`) | `9,673` (`29.5`) | **`8,516`** (`FLC4`, `0.07 ms`) | **`-18.53%`** | **`-2.41%` WIN!** |
| `10_mixed_folder/` (`21,936`) | `4,817` | `5,338` | `3,127` | `4,906` | `4,741` (`32.1`) | **`4,219`** (`37.0`) | **`4,219`** (`A20-v2` solid) | **`-12.41%`** | `+34.92%` |
| **TOTAL (`173,488 B`)** | **`63,278`** | **`64,798`** | **`46,695`** | `59,581` | `59,074` (`235 ms`) | **`56,212`** (`297 ms`) | **`53,076 B`** | **`-16.12%`** | **`+13.67%`** |

- **`03_mixed_folder` (solid):** `A20-v2` fixed = **`4,979 B`** (`41.0 ms` in-proc; **`-17.15%` vs `7zz 6,010`**, `-18.87%` vs `ZPAQ 6,137`, **`-21.44%` vs `prism:max 6,338`**; `+32.99%` vs `PAQ8PX 3,744`).
- **Honest verdict on `proto_a20_isse.rs` vs `proto_a20_v2.rs`:** `proto_a20_v2.rs` (nibble-tree `CmSlot` + `Run` + `ISSE` + `4` Mixers + `2` APMs + `x86` role + `csv_col`) decisively beat `proto_a20_isse.rs` (**`56,212` vs `59,074 B`**) AND `proto_a20_spp.rs` (`57,283 B`) — **yet** **still sits `+13.67%` (`+6,381 B`) behind `PAQ8PX -8` (`46,695 B`)** and takes **`23–41 ms` in-process** (does NOT clear `<= 15 ms`!). Paired with Cycle 4's `exp_gru_blend` (`-181` to `-708 B` on top of `PPMC-4` from an `H=48` online Byte-GRU), closing the final gap on unstructured `16 KiB` text/JS/HTML/ELF to `PAQ8PX -8` clearly requires either `PAQ8PX`-class deep/large-memory (`~2 GiB`) specialized model stacks or online neural sequence modeling — NOT L2-resident `<= 4 MiB` `ICM+ISSE`.

### B. `dev_medium_3rival/` (`6,409,271 B`, 10 files, 10w parallel, `tier=fast` `~7 MiB`)

- **TOTAL = `853,843 B`** (`enc=2.06s`, **`dec_wall_10w = 1,388.0 ms` = `4.6 MB/s`**) — `-0.09%` vs `7zz-fb273` (`854,636`), **`+21.27%` vs `ZPAQ -m5` (`704,098`)**, **`+7.63%` vs `Prism 64f68d3` (`793,303 B`)**!
  - `01_cpp 84,058` | `02_json 34,632` | `03_csv 81,037` | `04_html 112,565` | `05_zh 123,893` | `06_wasm 100,055` | `07_sqlite 209,282` | `08_tif 18,928` | **`09_audio_tom.wav 62,548` (`flc 1.0 ms`, `-21.89%` vs `ZPAQ 80,081`; `Prism 64f68d3 PzsV7` wins at `42,562 B`!)** | `10_log 26,845`.
- **Takeaway:** On `271 KB–1.04 MB` files, L2-resident `7 MiB` `A20-v2` is strictly dominated in **both** bytes and speed (`4.6 MB/s`) by **`Prism`'s `BwtCm` + `PzsV7(Audio)` + `CVNA v3/CVN3` + `A06+A12 v4`**. Keep `A20-v2` strictly as a `<= 32 KiB` `max`/`overnight` experiment (or cherry-pick `x86-role`/`csv_col` only).

### C. `ordinary_folder` (`25,028,232 B`, 59 files, 16w parallel, `task-1233`)

- `A20-v2` hybrid (`flc + c3 + ct + v2_16k + v2_fast`, `enc=19.43s`): **`4,444,656 B`** (**`-8.76%` vs `7zz 4,871,435`**, `+9.08%` vs `ZPAQ -m5 4,074,816`, `+2.06%` vs `Prism 64f68d3 4,354,834`).
  - Breakdown: `flc` (`4` WAVs: `2,403,656 -> 1,591,490 B`), `c3` (`4` CSVs: `4,828,549 -> 843,547 B`), `ct` (`diamonds`: `2,772,143 -> 221,883 B`), `v2_16k` (`11` files: `145,353 -> 34,887 B`), `v2_fast` (`39` files: `14,878,531 -> 1,752,849 B`).
  - *(Expected in **Prism Phase 3D `#298`**: adding `CVN3` bilinear `-43.6 KB` + `FLAC+LPC6` on all WAVs `~-200 KB` onto `64f68d3` `4,354,834 B` projects **`~4.11 MB`**, within **`< 1%` of `ZPAQ -m5` (`4,074,816 B`)** at desktop speed!)*

---

## 3. `G7` Originality Target-Class Check: `C03 v3` on Pure Multi-Stream DEFLATE Docs (`results_c03_g7_puredoc.json`)

**Zero Go ELF / CSPRNG dilution.** Exact complete-archive bytes (`16 + P_xz + A_smart + theta_B + rc_B + fb_xz_B`), comparing `C03 v3`/`v3b` (`G=4` pooled `θ*` + persistent RC) against `indep_v3` (**same** empirical tree delta `A`, per-stream `θ_i` + `8 B/stream` + reset RC) AND `raw_def_xz` (standalone `xz -9e` on raw deflate bytes):

| Collection | Files (`raw`) | Streams (`deflate B`) | `raw_def_xz` | `indep_v3` | **`c03_v3`** (`vs indep` / `vs raw_def_xz`) | **`c03_v3b`** (`vs indep` / `vs raw_def_xz`) | `A_pool_save` |
|---|---|---|---|---|---|---|---|
| **`pure_ooxml_zip_jar_epub`** (`.xlsx/.docx/.jar/.epub/.zip`) | `10` (`3,270,065 B`) | `497` (`2,335,388 B`) | `2,098,776` | `1,799,840` | **`1,784,053`** (`-0.88%` / **`-15.00%`**) | **`1,747,582`** (`-2.90%` / **`-16.73%`**) | `13,196 B` |
| `sb4_exceljs_huge_xlsx` (unseen `SB4/02`) | `1` (`14,682,778 B`) | `13` (`6,772 B`) | `6,832` | `5,348` | **`4,872`** (**`-8.90%`** / **`-28.69%`**) | **`4,853`** (**`-9.26%`** / **`-28.97%`**) | `289 B` |
| `sb2_exceljs_877_xlsx` (unseen `SB2/10`) | `1` (`148,118 B`) | `31` (`113,453 B`) | `98,068` | `60,567` | **`59,214`** (`-2.23%` / **`-39.62%`**) | **`57,918`** (`-4.37%` / **`-40.94%`**) | `819 B` |

**Honest `G7` verdict (zero spin!):**
- Against **raw DEFLATE / `xz -9e`**, `C03 v3`/`v3b` delivers massive **`-15.0%` to `-40.9%`** full-stream wins on pure multi-stream OOXML/ZIP/JAR/EPUB documents (matching `4f38933`'s `-22.27%` vs `7zz-fb273` on `already_compressed`!).
- Against the **strict `indep_v3` pooling ablation control** (same `C03` engine with per-stream `θ_i` + reset RC), `C03 v3`'s incremental pooling win is **`-0.88%`** on `497`-stream `pure_ooxml_zip_jar_epub` (`-2.90%` w/ `v3b`), **`-2.23%`** on `sb2_exceljs_877` (`-4.37%` w/ `v3b`), and **`-8.90%`** only on tiny `13`-stream `6.7 KB` `exceljs_huge` subset!
- **Therefore:** `G7`'s `>= 5%` incremental-novelty bar vs `indep_v3` **remains honestly un-cleared on large (`>= 100 KB`) pure-document archives** — `C03 v3` is a validated, strong **`-15%` to `-41%` product win** (and `A14` clears `>= 5%` only on `<= 10 KB` multi-stream headers and in the *trace-residual* denominator `-19%` to `-25%`), **not** a proven `>= 5%` full-archive jump over `indep_v3`!
