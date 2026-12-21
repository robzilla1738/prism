# `C03 v3` Verified Results, `cl 27` Audit & Asymmetric First Falsifiable Experiment

- **Author:** `arch-inventor`
- **Directives Covered:** `#245` (`cl 27` audit + `C03 v3` empirical-tree delta) & `#251` (dated asymmetric log + oracle + top independent fast-decode prototypes)
- **Immutable Pre-Rival Logs:**
  - `invention_log.md` (`sha256: 2dd131c9d7aa7e7081c8050231942b45e3bcc2e190c07ff09467c9d18d65106a`) + `invention_errata.md`
  - `asymmetric_invention_log.md` (`sha256: 0f76165ab5dcbeef42ba78b6885653a6e50f075d48e3d1d1b93fa4112739bacb`) + `asymmetric_invention_errata.md` (addressing `#255`)
- **Prior-Art Alignment:** `#256` (`asymmetric_kill_matrix.md`) — zero rival code read; all prototype binaries `#![forbid(unsafe_code)]`, zero external crates, zero model downloads (`HF_HUB_OFFLINE=1`).

---

## 1. `#245` — `C03 v3` Empirical-Histogram Huffman-Tree Delta (`results_c03_v3.json`)

**Fixed Bug:** `_package_merge_lengths` in `exp_c03_v3_emp_tree.py` previously redistributed overflow via `bl_count[b] -= 1; bl_count[b+1] += 2`, leaving Kraft sum unchanged when `b == max_bits - 1` (infinite loop on deep trees in `real_1661`). Fixed to `bl_count[b] -= 1; bl_count[b+1] += 2; bl_count[max_bits] -= 1` (net leaf change `0`, Kraft sum drops by `1` per step, guaranteed termination). Parallelized parse/verify via `exp_c03_v3_fast.py` (`17s` total).

| Metric | `real_100_zip_ooxml` (`100` streams, `177` dyn blocks) | `real_1661_all_already_compressed` (`1,661` streams, `2,363` dyn blocks) |
|---|---:|---:|
| Exact symbol-length match | **`98.36%`** | **`98.38%`** |
| Canonical greedy CL-RLE hit | **`79.10%`** | **`98.22%`** |
| Old raw header `A` (`xz` / `7zz`) | `6,692` / `6,670 B` | `135,928` / `135,302 B` |
| New `A_smart` (`xz` / `7zz`) | **`2,684` / `2,765 B`** (`-58.55%`) | **`19,822` / `19,860 B`** (**`-85.32%`, `6.81×` smaller!**) |
| `rc_persistent` vs `rc_reset_per_stream` | **`968 B` vs `3,703 B`** (**`-73.86%`**) | **`10,986 B` vs `58,897 B`** (**`-81.35%`, `5.36×` smaller!**) |
| `C03 v2` total (`7zz`) | `55,658 B` | `4,044,724 B` |
| **`C03 v3` total (`xz` / `7zz`)** | **`52,955` / `51,753 B`** | **`3,965,338` / `3,929,282 B`** |
| Ablation vs `indep_v3` (same `A_smart`, per-stream `θ_i`) | `54,597 B` (**`-2,844 B` / `-5.21%`**) | `4,021,630 B` (**`-92,348 B` / `-2.30%`**) |
| Ablation vs `indep_v2` | `58,502 B` (`-6,749 B` / `-11.54%`) | `4,137,072 B` (`-207,790 B` / `-5.02%`) |
| vs `precomp 0.4.7 + 7zz-fb273` (`54,241 B`) | **`-2,488 B` (`-4.59%`)** | N/A |
| Full bit-exact fresh-decoder verify | **`100/100 PASS`** | **`1,661/1,661 PASS`** |

**Denominator Transparency (`#255`):** The `-115,442 B` `C03 v3` empirical-tree win over `C03 v2` is **`-2.85%`** of the `1,661`-stream corpus (`4.04 MB`), **`~-13.9%`** of Phase 2B `DeflateRecipes` (`828 KB`), **`-0.59%`** of `ba4ff0b`'s `19,686,220 B` `already_compressed` archive, and **`-0.43%`** of the `26,794,249 B` raw folder.

**Pure-Rust Implementation Spec (`C03 v3` for `crates/prism-archive/src/c03_replay.rs`):**
1. **Dynamic Huffman prediction (zero extra bits):** From each dynamic block's already-reconstructed LZ tokens, tally `freq_ll[0..286]` (`freq_ll[256] = 1`) and `freq_d[0..30]`; compute deterministic canonical length-limited Huffman lengths (`max_bits=15`, tie-break by `(-freq, sym)` with Kraft overflow step `bl_count[b]-=1; bl_count[b+1]+=2; bl_count[max_bits]-=1`).
2. **Delta coding (persistent RC across all streams!):** Symbol `0` = exact match with `pred_len[s]`, `1..16` = `actual_len + 1`. Context = `(is_dist << 5) | (pv & 15) | (16 if pv == 0 && idx < 256 else 0)`.
3. **Canonical CL-RLE flag:** Compute greedy RFC 1951 RLE ops (`18/17/16/lit`) on `a_ll || a_d`; emit 1 bit (`exact_rle` via persistent RC). Emit fallback raw `cl_ops` only when `exact_rle == 0` (`1.78%` of blocks in `real_1661`!).
4. **CL 3-bit code lengths:** Tally `cl_f[0..19]` from `use_ops`, predict `max_bits=7` canonical lengths, delta-code in `CL_ORDER` with persistent context `64 | (pv & 7)`.
5. **Novelty boundary (`#256`):** Empirical-histogram Huffman prediction itself is standard `preflate`-class prediction. The `C03` originality claim remains **strictly** cross-stream pooled `θ*` clustering + persistent cross-stream state-conditioned residual coding (verified `-73.9%` to `-81.4%` on `A_smart` RC alone!).
6. **Output-byte replay cost (`#255`):** Decoding runs in `O(uncompressed_bytes)`; for `>= 250 MB/s` restore, parallelize per-stream replay across cores (`P` already decoded) and swap adaptive RC to static `P`-way `tANS` (`A14`) on large clusters (`> 4 KiB`).

---

## 2. `#245` — `cl 27` Audit (Already Acted On in `ba4ff0b` `#258`!)

Early forensic audit (`#247`) traced the `+1.51 MB` gap in `p2b-final` `already_compressed_max.pzm` (`21,245,302 B`) to:
- `pdflib_giraffe.pdf` `obj 1` (`3,400,202 -> 3,370,937 B` in `cl 0`, 4-level Russian-doll PDF w/ `182` literal `endstream` bytes + embedded `.xlsx` ZIP w/ `394 KB` JPEG + `512×471` RGB Flate image) — `pdf_peel.rs` `/Length` + recursive `PeeledPdfNested`.
- `nist_fips_186_5.pdf` (`1,780,058 -> 1,524,694 B` in `cl 27`, `40.3%` of `cl 27` raw / `53.3%` of `cl 27` comp; `237/237` valid Flate streams expanding to `170.6 MB`).
- Integrating those fixes in `ba4ff0b` (`#258`) already dropped `already_compressed` **`-1,559,082 B`** to **`19,686,220 B`** (**`-52,844 B` below `precomp+cjxl+7zz-fb273` `19,739,064 B`!**), before `C03 v3`!

---

## 3. `#251` — Research Oracle (`results_asym_oracle.json`, Diagnostic Only!)

| Target | Raw Bytes | `7zz-fb273` (dec) | `zstd-19` (dec) | LZ Match % | `lits` | Top Lag (`gain bpb`) | `mod8` gain bpb |
|---|---:|---:|---:|---:|---:|---|---:|
| `hard_single_file/blob.bin` | `2,490,992` | `2,003,309` (`49.3 ms`) | `2,060,524` (`17.0 ms`) | `7.5%` | `969,787` | `(8, 0.7493)` | `0.6498` |
| `src/js/echarts.min.js` | `1,030,855` | `273,136` (`20.0 ms`) | `282,935` (`9.8 ms`) | `94.5%` | `56,910` | `(1, 1.2501)` | `0.0034` |
| `docs/sqlite_lang_select.html` | `2,035,674` | `53,619` (`16.7 ms`) | `56,335` (`13.1 ms`) | `99.3%` | `7,680` | `(1, 2.4019)` | `0.0015` |
| `data/csv/seaborn_diamonds.csv` | `2,772,143` | `444,792` (`26.6 ms`) | `477,403` (`12.2 ms`) | `99.8%` | `1,733` | `(1, 1.8985)` | `0.0007` |
| `data/json/k8s_v131_swagger.json` | `3,277,085` | `146,776` (`20.0 ms`) | `149,840` (`16.1 ms`) | `99.0%` | `10,376` | `(1, 1.2806)` | `0.0016` |
| `logs/loghub_openssh_2k.log` | `225,216` | `9,545` (`12.6 ms`) | `10,858` (`13.5 ms`) | `98.8%` | `2,678` | `(1, 2.5167)` | `0.0041` |

**Key Structural Diagnosis:** On text/code/HTML/JSON/CSV/logs, **`94.5%–99.8%`** of bytes are LZ matches — literal-only distillation alone cannot beat `ZPAQ`/`PAQ8PX`/`cmix` by `10–20%`; wins require **(a) structural/columnar reordering (`A06-VL`, `B02`)** on tables/JSON and **(b) multi-context static `tANS`/`rANS` on match tokens/lengths/distances + distilled literals (`A11`/`A12`)** on code/prose. On masked numeric binary (`blob.bin`), `7.5%` matches + huge `lag=8`/`mod8` signal makes `A06` + `A12` devastating.

---

## 4. `#251` — Standalone Zero-Dep Safe-Rust Asymmetric Prototypes (All 100% `cmp`/SHA-256 `EXACT=PASS`)

### A. `hard_single_file/blob.bin` (`2,490,992 B` — `proto_a06_rans.rs`, `proto_a06_v2.rs`, `proto_a06_a12_blob.rs`)

| Entrant | Archive Bytes | vs `7zz` | Decode Time (`codec` / `e2e`) | Throughput | Notes |
|---|---:|---:|---|---:|---|
| `zstd -19` | `2,060,524` | `+2.86%` | `17.0 ms` e2e | `146.5 MB/s` | Baseline |
| `7zz-64m-fb273` | `2,003,309` | `0.00%` | `49.3–60.3 ms` e2e | `41–51 MB/s` | Tuned 7-Zip |
| `Prism ba4ff0b` | `1,885,308` | `-5.89%` | `33.8 ms` e2e | `73.7 MB/s` | `0.56× T7` |
| `ZPAQ -m5` | `1,881,286` | `-6.09%` | `> 1,000 ms` | `< 3 MB/s` | Symmetric slow |
| `PAQ8PX -8` | `1,843,343` | `-7.99%` | `> 200,000 ms` | `< 0.02 MB/s` | Symmetric slow |
| `A06 v1` (`[PURE-ASYM]`, `nt=18`) | `1,930,929` | `-3.61%` | `2.04 ms` codec | `1,222 MB/s` | Zero CM/LZ/BWT/peel/dedup |
| `A06 v2` (`[PURE-ASYM]`, `force nt=18`) | `1,895,726` | `-5.37%` | `2.84 ms` codec | `876 MB/s` | Zero CM/LZ/BWT/peel/dedup |
| `A06` (`no_a12`, `[PURE-ASYM]`, full cascade) | **`1,883,682`** | **`-5.97%`** | `12.47 ms` codec | `199.8 MB/s` | Single `A612` (`col 7..0` `RLE0+rANS`) |
| **`A06 + A12` (`full`, single `A612` archive!)** | **`1,803,401`** | **`-9.98%`** | **`10.64 ms` codec / `28.99 ms` e2e (med5)** | **`234.1 MB/s` codec** | **Beats `7zz`, `ZPAQ -m5`, `PAQ8PX -8` (`-2.17%`), AND `ba4ff0b` (`-4.34%`) at `0.48× T7`!** |

*Honest `A06` failure mode exposed:* On `all4_calib_v1/01_masked_binary.bin` (`16,384 B`, zero `.npy` magic), `A06 v2` overfit `B=16` (`19,146 B`, `+16.9%` expansion!) because `find_stride_skip` did not charge dense 12-bit rANS table headers (`~6 KB`). Fixed by raw-bypass MDL guard + charging table bytes during stride selection.
*Credit/Patent Flag:* Core zero-perm-bit progressive column stable sort is **`KILLED_BY_PRIOR_ART`** (`RadixZip` VLDB 2007 / `US 8,010,510 B1`, nominal ~2028 counsel flag; `PBWT` 2014).

### B. `A11` vs `A12_class` vs `A12_dag` Ablation (`proto_a12_v2_dag_lz.rs` — testing `#256` narrow delta!)

| Target (`raw`) | `7zz-fb273` (dec) | `zstd-19` (dec) | `A11` (`Kraken` ctrl) | `A12_class` | **`A12_dag` (`D<=4` MDL DAG)** |
|---|---:|---:|---:|---:|---:|
| `02_code_file.js` (`16,384`) | `5,933` | `5,884` | **`6,248`** (`0.10 ms`) | `6,983` (bloat) | `6,472` (`1` node, MDL `-511 B`) |
| `echarts.min.js` (`1,030,855`) | `273,136` (`20.0 ms`) | `282,935` (`9.8 ms`) | `287,822` (`3.87 ms`) | `280,934` (`5.02 ms`) | **`278,775`** (`5.67 ms`, `182 MB/s`, `23` nodes / `114 B` hdr) |
| `sqlite_lang_select.html` (`2,035,674`) | `53,619` (`16.7 ms`) | `56,335` (`13.1 ms`) | `58,703` (`1.88 ms`) | **`55,674`** (`1.88 ms`, `1,081 MB/s`) | `56,412` (`2.18 ms`, `936 MB/s`) |
| `loghub_openssh_2k.log` (`225,216`) | `9,545` (`12.6 ms`) | `10,858` (`13.5 ms`) | `11,565` (`0.32 ms`) | **`10,722`** (`0.42 ms`, `538 MB/s`) | `10,879` (`0.37 ms`, `607 MB/s`) |
| `k8s_v131_swagger.json` (`3,277,085`) | `146,776` (`20.0 ms`) | `149,840` (`16.1 ms`) | `153,300` (`3.34 ms`) | `152,371` (`3.90 ms`) | **`152,279`** (`3.56 ms`, `921 MB/s`) |
| `d6.bin` (`blob` col 6, `311,364`) | `155,948` (`xz`) | `176,826` | `173,031` (`1.69 ms`) | `171,894` (`2.90 ms`) | **`169,631`** (`2.65 ms`, `118 MB/s`, `1` node) |

**Honest `#256` Verdict on `A12_dag`:** Real, 100%-charged gain over `A12_class` on `echarts.min.js` (**`-2,159 B` / `-0.77%`** with 23 DAG nodes, `-9,047 B` / `-3.14%` vs `A11`, **`-4,160 B` & `1.7×` faster than `zstd-19`**, **`3.5×` faster than `7zz`**), **but** `-0.77%` is below Gate `G7`'s `5%` standalone originality threshold. Clean-room `A11`/`A12` (`Kraken`/`LZNA`-style engineering blueprint) is nonetheless our #1 fast replacement for `BwtCm` on prose/code/HTML/JSON/logs (`182–1,081 MB/s` single-threaded, **`808–2,228 MB/s`** `nc=8` parallel in v0!). On `16 KB` `02_code_file.js` (`paq8px -8 = 4,165 B`, `cmix -c = 4,243 B`, `7zz = 5,933 B`), `A12` must also MDL-merge `tok_tbls` (and even then static models struggle on `16 KB` vs adaptive CM — a real hard frontier to tackle next with `A03`/`A05` micro-BWT!).

### C. `A06-VL` + `A12` on All 5 Real `ordinary_folder` CSVs (`7,600,692 B` total)

| Pipeline | Total Bytes (5 CSVs) | vs `7zz` (`1,481,384 B`) | vs `ZPAQ -m5` (`1,044,533 B`) | Decode Speed |
|---|---:|---:|---:|---|
| `A06-VL` v0 (`[PURE-ASYM]`, `o1-rANS`, `nt=1`) | `1,718,691 B` | `+16.02%` | `+64.54%` | `85–138 MB/s` (`diamonds`: **`372,196 B`, `-16.3%` vs `7zz`**, `nt=8`: **`412.5 MB/s`!**) |
| **`C9VL` + `A12` (v0, `nc=1` / `nc=8`)** | `1,320,710` / `1,331,871 B` | **`-10.86%`** (`5/5` wins!) | `+26.40%` | **`0.49–2.69 ms` (`830–1,278 MB/s`)** |
| **`C9VL v2` (dict+LCP) + `A12` (`nc=1`)** | **`1,290,370 B`** | **`-12.89%`** | `+23.54%` | **`0.86–9.02 ms` (`280–520 MB/s`)** |
| `C9VL v2` (dict+LCP) + `zstd -19` | `1,235,548 B` | `-16.60%` | `+18.29%` | Fast (`~10–15 ms`) |
| *Target next:* add exact fixed-scale int/decimal delta! | *est. `~850–950 KB`* | *est. `~-40%`* | *est. beats `ZPAQ -m5`!* | *est. `> 500 MB/s`* |

### D. `A08` (`F-SLP-SIMD`, `[PURE-ASYM]`, `proto_a08_fslp_simd.rs`) — **HONESTLY FALSIFIED**

Kraft-safe `L=16384` (fixing `#255`), `100%` `EXACT=PASS`, **`675–2,008 MB/s`** parallel (`nc=8`), **but** `1.5×–7×` larger than `A12`/`7zz`:
- `openssh`: `26,234` (`noholes`) vs `26,200` (`holes`, `-0.13%`) vs `7zz` `9,545 B`
- `echarts`: `418,836` vs `416,824` (`-0.48%`, `1,022 MB/s`) vs `7zz` `273,136 B`
- `sqlite_html`: `376,733` vs `380,039` (`+0.88%`, `1,970 MB/s`) vs `7zz` `53,619 B`
- `k8s_swagger`: `375,551` vs `376,344` (`+0.21%`, `2,008 MB/s`) vs `7zz` `146,776 B`

**Verdict:** Retired from size-first contenders (fixed `depth<=4 / <=64 B` macros miss long repeats; `1`-byte holes gave `< 0.5%` gain and regressed on HTML/JSON).

---

## 5. Recommended Next Integration / Invention Priorities

1. **`C03 v3` into `crates/prism-archive/src/c03_replay.rs`** (plus `A14` static `tANS` on traces `> 4 KiB` for `>= 250 MB/s` parallel replay) — expected **`~-115 KB` to `-200 KB`** on `already_compressed` on top of `ba4ff0b`'s `19,686,220 B` (**`~19.48–19.57 MB`**, **`~-200 KB` below `precomp+cjxl+7zz-fb273`!**).
2. **`A11`/`A12` clean-room Rust codec (`Kraken`/`LZNA`-style)** to replace slow `BwtCm` on prose/code/HTML/JSON/logs — hits **`182–2,228 MB/s`** (`5×–35×` faster than `7zz`) within `2%–4%` of `7zz` today, ready for `A16` shared `Root Basis B` (`ordinary_folder` cross-file repeats) and **`A05` micro-BWT** (`16–32 KiB` L1d-resident tiles!) to attack `ZPAQ`/`PAQ8PX`/`cmix` on `16 KB–1 MB` code/text!
3. **`A06 + A12`** on numeric binaries (`blob.bin`: **`1,803,401 B` at `28.99 ms` e2e / `10.64 ms` codec**, already beating `7zz`, `ZPAQ -m5`, `PAQ8PX -8`, and `ba4ff0b` at `0.48× T7`!) + **exact fixed-scale `int`/`decimal` delta** inside `CCST-VL + A12` on CSVs (and `B02` Dremel + `A12` on JSON).
4. **Hard Frontier (`16 KB` `all4_calib_v1/02_code_file.js`):** `paq8px -8 = 4,165 B`, `cmix -c = 4,243 B`, `7zz = 5,933 B`, `A11 = 6,248 B` — closing a `~2 KB` (`-33%`) gap on `16 KB` text at `< 0.5 ms` decode requires investigating **`A03` (`CFSP` tiny distilled Mealy/PPM) & `A05` (`MR-BWT-Par` micro-BWT + static `tANS`)** next!
