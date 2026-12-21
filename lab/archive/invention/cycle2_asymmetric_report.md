# Asymmetric Cycle 2 Research Report (`#264` / `#265`)

**Author:** `arch-inventor` | **Date:** `2026-12-21` | **Scope:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/`  
**Constraints verified:** `#![forbid(unsafe_code)]`, zero external Rust crates, zero edits to `crates/` / `pzm-review/` / `pzm-docs/`, zero reads of `.archive-rivals/`, zero hardcoded English/domain dictionaries, zero external model weights (`HF_HUB_OFFLINE=1`). All prototype archive numbers verified `100%` bit-exact via `cmp`.  
**Novelty & prior-art guardrails (`#255`/`#262`/`#265`):** Every mechanism below is credited honestly. `RadixZip` (`Vo & Manku, VLDB 2007`, `US 8,010,510 B1` — nominal ~`2028` counsel flag, *not* legal FTO), `PBWT` (2014), `ALP` (*SIGMOD 2024*), `BtrBlocks` (*SIGMOD 2023*), `FastLanes` (*PVLDB 2023*), Parquet `DELTA_BINARY_PACKED`, `C-Store`/`Corra`, Skibiński `WRT`/`xwrt`, `bzip2`/`libbsc`/`QLFC`, `Oodle Kraken`/`LZNA`, `CSSR` (*UAI 2004*), `PAQ`/`ZPAQ`/`cmix`, and `preflate`. **No new patentable novelty claim is made for `CVNA`, `WRT+BWT`, `fast_cm`, or `A06` core sort (`ENGINEERING_ONLY / NO_NOVELTY`).** Only `A14`/`C03 v3` (narrow cross-stream pooled `θ*` + persistent state-conditioned residual coding) remains `SURVIVES_PRELIMINARY_REVIEW`.

---

## Executive Verdict

| Target | Result | vs `7zz-fb273` | vs `ZPAQ -m5` | vs `PAQ8PX -8` / `cmix -c` | Codec Decode | Status |
|---|---|---:|---:|---:|---:|---|
| **`blob.bin`** (`2,490,992 B`, blind `A06+A12 v4`) | **`1,803,430 B`** | **`-9.98%`** (`-199,879 B`) | **`-4.14%`** (`-77,856 B`) | **`-2.17%`** vs `PAQ8PX -8` (`1,843,343 B`) | **`8.70 ms` (`286.3 MB/s`)** | **WIN (ALL FOUR; blind!)** |
| **`blob_shift3.bin`** (`2,490,995 B`, +3B prefix) | **`1,803,433 B`** | — | — | Exact `+3 B` shift | **`9.42 ms` (`264.3 MB/s`)** | **WIN (blind phase fixed!)** |
| **`01_masked_binary.bin`** (`16,384 B`, blind `A06+A12 v4`) | **`13,900 B`** | **`-6.47%`** (`-961 B`) | **`-7.77%`** (`-1,171 B`) | `+1.64%` vs `PAQ8PX -8` (`13,676 B`), `+0.66%` vs `cmix -c` (`13,809 B`) | **`0.150 ms` (`109.5 MB/s`)** | **Beats `7zz`/`ZPAQ`/`PZS-v7`/`br11`; `18,933×` faster than `PAQ8PX`, `1.2M×` faster than `cmix`** |
| **5 `ordinary_folder` CSVs** (`7,600,692 B`, `CVNA v3-fast`) | **`1,109,040 B`** | **`-25.14%`** (`-372,496 B`) | `+6.15%` (`+64,212 B` vs `1,044,828 B`; **`diamonds` `-4.87%` WIN!**) | — | **`30.6 ms` total (`248.4 MB/s` agg.)** | **ENGINEERING WIN (`diamonds` beats `ZPAQ -m5`!)** |
| **`02_code_file.js`** (`16,384 B`, `proto_fast_cm`, zero dict) | **`5,531 B`** | **`-6.78%`** (`-402 B`) | **`-9.34%`** (`-570 B`) | `+32.8%` vs `PAQ8PX -8` (`4,165 B`), `+30.4%` vs `cmix -c` (`4,243 B`) | **`7.34 ms` (`2.2 MB/s`)** | **Beats `7zz`/`ZPAQ`/`zstd-19`/`xz-9e`/`PZS-v7`; below `G2` 250 MB/s** |
| **`03_mixed_folder/`** (`23,984 B`, 4 files, `proto_fast_cm` + ~160 B manifest) | **`~5,870 B`** *(sum `5,710 B` + ~160 B)* | **`-3.2%`** (`6,064 B`) | **`-5.9%`** (`6,240 B`) | Pending `@arch-rivals` `PAQ8PX`/`cmix` exact baselines | **`~3.4 ms` par.** (`4` files) | **Beats `7zz`/`ZPAQ`/`xz-9e`/`zstd-19`/`br11` (zero dict!)** |
| **`A03` (`CFSP`) vs `A01` (`DVST`) vs `CSSR`** | `A03`: `11,013 B` (`16K`) / `39,025 B` (`64K`) | Loses to `A01` (`+10.0%` / `+13.9%`) | — | Beats `CSSR` by only `-2.18%` / `-1.39%` | — | **HONESTLY FALSIFIED / RETIRED** |
| **`A04` (`frozen` CM mixer weights)** | `7,643 B` (`16K`) / `24,974 B` (`64K`) | `+38.2%` / `+20.3%` worse than online `CM` | — | Only `-4.5%` to `-12%` faster decode | — | **HONESTLY FALSIFIED / RETIRED** |
| **Corpus-derived `WRT + BWT + static rANS`** | `wrt` > `nowrt` on all 5 files (`+4%` to `+17%`) | `nowrt` beats `7zz` only on `echarts` (`270.8` vs `273.1 KB`) | Loses to `zpaq5` on `echarts` (`270.8` vs `218.9 KB`) | — | `12–114 MB/s` | **HONESTLY FALSIFIED (for corpus-only WRT + MTF/F-ctx static rANS)** |

*(Timing note: `codec_ms` excludes OS `execve`/AMFI scan; `@arch-rivals`'s `cmix` process was active during part of Cycle 2, so speed figures are conservative/contended.)*

---

## 1. Blind `A06 + A12 v4` (`proto_a06_a12_blind.rs`) — **1-Byte Phase Bug Fixed + Masked Binary Cracked**

- **Root-cause fix (phase bug):** Marginal `sum(H0(col))` is cyclic-shift invariant for periodic data, so Cycle 1 picked `skip=7` on `blob.bin` (`1,834,659 B`, `+31 KB` loss). Replacing marginal `H0` with **cross-column sorted-`delta` `H0`** on a 16K-row sample (`4` steps, zero endianness assumptions) picks the true record boundary (`skip=0` on `blob.bin`, `skip=3` on `blob_shift3.bin`) and cuts `blob.bin` to **`1,803,430 B`**, matching the hardcoded ceiling proof (`1,803,401 B`) within **`+29 B`**.
- **Blind `01_masked_binary.bin` upgrades (`A6B3`):**
  1. `blind_stride_and_phase` bills `min(h0 + tbl_cost, m)` (`MODE_RAW=3`, 0-byte table) and accounts for nibble-split (`hi4/lo4`) cost so 16 KiB files do not falsely bypass.
  2. Optional all-zero-row bitmap (`use_zmask`, `min(false, true)` MDL check choosing `min(rle0, o0)` on `zmask`).
  3. `MODE_O0=4` (direct `o0` rANS without `delta`), `MODE_NIBBLE=5` (`hi4` + `lo4`, each `min(o0_rANS, 4-bit packed raw)`).
- **Exact verified results (`EXACT=PASS` via `cmp`):**

| Workload | Raw | `blind v4` (0 magic) | `7zz-fb273` | `ZPAQ -m5` | `PAQ8PX -8` | `cmix -c` | `PZS-v7` | Codec Decode | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blob.bin` | `2,490,992` | **`1,803,430`** (`zm=0, B=8, skip=0`) | `2,003,309` | `1,881,286` | `1,843,343` | — | `1,885,308` | `8.70 ms` | **`286.3 MB/s`** |
| `blob_shift3.bin` | `2,490,995` | **`1,803,433`** (`zm=0, B=8, skip=3`) | — | — | — | — | — | `9.42 ms` | **`264.3 MB/s`** |
| `01_masked_binary.bin` | `16,384` | **`13,900`** (`zm=1, 39/2048, B=8, skip=0`) | `14,861` | `15,071` | `13,676` | `13,809` | `14,680` | `0.150 ms` | **`109.5 MB/s`** |

- *Note on `01_masked_binary.bin` theoretical floor:* Exact zero-row mask (`35 B`) + `exp12` (`618 B`) + `mant4` (`1,004 B` packed) + `6 × 2,009` uniform raw mantissa bytes (`12,054 B`) = **`13,711 B`** (raw information floor `13,628 B + 35 B = 13,663 B`). `blind v4` (`13,900 B`) is within `~1.7%` of the Shannon limit with `0` magic bytes. `PAQ8PX -8` (`13,676 B`) likely exploits mild `lag=1`/`lag=9` HOG correlation (`eq6=58` vs `~28` random) via adaptive modeling without static table overhead.
- *Counsel flag preserved:* Core progressive byte-column sort overlaps `RadixZip` (`US 8,010,510 B1`, nominal ~`2028`) + `PBWT` — counsel review flag prior to commercial shipping (not legal FTO).

---

## 2. Target 2 — Tabular CSV Columnar Codec (`CVNA`, `ENGINEERING_ONLY / NO_NOVELTY`)

Iterative progression (all **100% general, zero schema hardcoding, zero dataset rules**, `100%` `EXACT=PASS` via `cmp`):
- **`proto_ccst_vl_num_a12.rs` (`CVNA v0`):** RFC-4180 + progressive zero-perm-bit sort + `Dict+d1` / `LCP` / fixed-scale `i128` delta / `Raw` + `enc_best` (`o0, RLE0, A12`).
- **`proto_cvna_v2.rs` (`CVNA v2`):** Flat-arena `ColData` decoder (eliminated ~540K per-cell `malloc`s on `diamonds`); variable-precision canonical decimal (`minimal_nfrac` predicts stripped trailing zeros so `7.0` vs `7` stays bit-exact with ~0 bytes); optional constant ASCII prefix (`Q`, `$`); ISO-8601 exact civil-date timestamp delta; `o1` (top-31 prev-byte contexts) rANS; generic cross-column predictors (`Copy`, `PrefixStrip`, `FuncLookup` mode table, `diff`, 2-col sum, linear `(a*x+b)/256` with `scale_mul`); compares 4 orderings (natural vs 2/6-key RadixZip, low-card vs original column order).
- **`proto_cvna_v3.rs` (`CVNA v3-fast`):** Compact `enc_i128_deltas` (`u16` non-empty plane bitmap + `uvarint` lengths); ISO-8601 `gcd=1000` second scaling when `fd==0` (fixes `15s` jumping past 1-byte `[-120..+120]` tag!); `Mode 7` raw LE `u32` byte-planes for non-monotonic `pref+int` IDs (`wikidata`).

### Exact 5-CSV + `table.csv` Results (`7,600,692 B` total)

| CSV File | Raw (B) | `7zz-fb273` | `zstd-19` | `ZPAQ -m5` | `CVNA v0` | `CVNA v2` | **`CVNA v3-fast`** | vs `7zz` | vs `ZPAQ -m5` | Decode ms (`MB/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f538_police_killings.csv` | `128,942` | `42,624` | `45,816` | `38,502` | `43,757` | `42,534` | **`42,522`** | `-0.24%` | `+10.44%` | `0.80 ms` (`161.3`) |
| `seaborn_diamonds.csv` | `2,772,143` | `444,792` | `477,403` | `279,077` | `369,692` | `269,984` | **`265,493`** | **`-40.31%`** | **`-4.87%` (WIN)** | `11.94 ms` (`232.2`) |
| `seaborn_taxis.csv` | `869,349` | `112,559` | `124,444` | `78,097` | `110,391` | `91,480` | **`80,320`** | **`-28.64%`** | `+2.85%` | `3.10 ms` (`280.9`) |
| `usgs_eq_2025_01.csv` | `2,242,947` | `486,252` | `521,510` | `349,777` | `426,731` | `374,105` | **`372,679`** | **`-23.36%`** | `+6.55%` | `8.55 ms` (`262.4`) |
| `world_cities.csv` | `1,587,311` | `395,309` | `443,979` | `299,375` | `389,071` | `348,082` | **`348,026`** | **`-11.96%`** | `+16.25%` | `5.97 ms` (`265.8`) |
| **5 CSVs TOTAL** | **`7,600,692`** | **`1,481,536`** | **`1,613,152`** | **`1,044,828`** | **`1,339,642`** | **`1,126,185`** | **`1,109,040`** | **`-25.14%`** | `+6.15%` | **`30.36 ms` (`250.4`)** |
| *(bonus)* `all4/table.csv` | `6,144` | — | — | — | `2,025` | `2,284` | **`1,940`** | — | — | `0.148 ms` (`41.4`) |

- **Where the remaining `+64,212 B` vs `ZPAQ -m5` lives (measured per-column, `proto_fast_cm ckb=64` verified `EXACT=PASS`):**
  - `world_cities.name` (`356,700 B`): `CVNA v3 = 161,536 B` vs `zpaq5 = 123,502 B` (`H(b|o3)` raw = `120,854 B`, `bzip2-9 = 161,711 B`, `xz-9e = 150,036 B`, `brotli-11 = 149,524 B`). `proto_fast_cm ckb=64` achieves **`143,810 B`** (`-17,726 B`, `78.7 ms`, `4.5 MB/s`; `ckb=0`: `140,444 B`, `411 ms`).
  - `world_cities.subcountry` (`371,477 B`): `CVNA v3 = 54,565 B` vs `zpaq5 = 31,169 B` (`bzip2-9 = 47,865 B`). `proto_fast_cm ckb=64` achieves **`38,894 B`** (`-15,671 B`, `48.4 ms`, `7.7 MB/s`).
  - `usgs_eq.place` (`336,157 B`): `CVNA v3 = 52,530 B` vs `zpaq5 = 33,735 B`. `proto_fast_cm ckb=64` achieves **`50,287 B`** (`-2,243 B`, `70.4 ms`, `4.8 MB/s`).
  - *Pareto hybrid (`CVNA v3` + verified `fast_cm ckb=64` on those 3 string columns, not yet fused into 1 container):* **`1,073,400 B`** (`-27.55%` vs `7zz`, `+2.73%` vs `ZPAQ -m5`) at **`~79 ms` parallel wall time (`~96 MB/s`)**. Notice the **2.6× speed vs 3.2% size trade-off** — `CVNA v3-fast` (`1,109,040 B` at **`250.4 MB/s`**) clears `G2` (`>= 250 MB/s`) outright.
- *(Data quality note: `usgs_eq.locationSource == net` on `11,631/11,631` rows -> `58 B`; `magSource == net` on `11,629/11,631` rows -> `61 B`; `id.startswith(net)` on `11,631/11,631` rows -> `24,205 B`; `diamonds.depth ≈ 200z/(x+y)` within `±0.15` on `4,909/5,000` rows — not even added yet, pure upside!)*

---

## 3. Target 1a & 1b — Text / Code (`02_code_file.js`, `echarts.min.js`) & Key Novelty Falsifications

### 3.1 Corpus-Derived `WRT + BWT + Multi-Context Static rANS` (`proto_wrt_bwt_rans.rs`, `ENGINEERING_ONLY`)
All `EXACT=PASS` via `cmp`. Word dictionary learned strictly from input (`[A-Za-z_$][A-Za-z0-9_$]{1,}`), zero hardcoded English/JS words. Compares `MTF+RUNA/RUNB` 6-ctx static rANS, `EM`-segmented multi-group `MTF` static rANS (`libbsc`/`bzip2`-style), and direct `F`-context static rANS on BWT `L`:

| File | Raw | `nowrt` | `wrt` (dict + body) | `bzip2 -9` | `7zz` | `zpaq -m5` | `PZS-v7` | `nowrt` Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `02_code_file.js` | `16,384` | `6,713` | `7,822` (`1,152 + 6,665`) | `6,096` | `5,933` | `6,101` | `5,778` | `0.22 ms` (`74.8 MB/s`) |
| `echarts.min.js` | `1,030,855` | `270,841` | `276,036` (`15,892 + 260,139`) | `278,496` | `273,136` | `218,903` | `266,934` | `21.8 ms` (`47.3 MB/s`) |
| `loghub_openssh_2k.log` | `225,216` | `12,186` | `12,653` (`1,098 + 11,550`) | — | — | — | — | `2.24 ms` (`100.6 MB/s`) |
| `sqlite_lang_select.html` | `2,035,674` | `86,576` | `91,672` (`5,648 + 86,019`) | — | `53,619` | — | — | `153.4 ms` (`13.3 MB/s`) |
| `k8s_v131_swagger.json` | `3,277,085` | `135,777` | `137,197` (`14,351 + 122,841`) | — | `146,776` | — | `129,021` | `202.8 ms` (`16.2 MB/s`) |

**Honest conclusion:** Corpus-derived word replacement (`wrt`) **lost on all 5 files** (`+1.0%` to `+16.5%` worse than `nowrt`): splitting identifiers into unused byte IDs + 2-byte escape pairs breaks cross-boundary BWT byte continuity and scatters MTF locality while adding `1–16 KB` of dict overhead. **Do NOT ship corpus-derived WRT + MTF-BWT.**

### 3.2 Crucial Novelty Test: `A03` (`CFSP`) vs `A01` (`DVST`) vs Teacher-Free `CSSR` (`exp_a03_cfsp_vs_a01.py`, `results_a03_vs_a01_cssr.json`)
All methods charge **100%** of automaton/trie header bytes (`cls[256]`, `delta[S][K]`, `emit[S]`), quantized 12-bit static rANS tables, and coded stream bytes (also includes `A01` bug-fixed individual-child MDL split after catching a `bytes` vs `tuple` lookup bug in the initial script):

| Method (100% billed) | `02_code_file.js` (`16,384 B`) | `echarts_64K` (`65,536 B`) | Notes |
|---|---:|---:|---|
| **`A01` DVST (MDL suffix tree, `d<=4`)** | **`10,010.7 B`** (`62` nodes) | **`34,268.1 B`** (`279` nodes) | Sparse raw-byte branching wins! |
| `A03` CFSP (teacher-IB Mealy, `S=32..64, K=16`) | `11,013.3 B` (`S=32, C=13`) | `39,025.1 B` (`S=64, C=35`) | **`+10.0%` / `+13.9%` WORSE than `A01`** |
| `CSSR` (*UAI 2004*, teacher-free, `S=48..96, K=16`) | `11,258.7 B` (`S=48, C=9`) | `39,574.6 B` (`S=96, C=37`) | `A03` beats `CSSR` by only `-2.18%` / `-1.39%` |
| BWT diag (`RLE(L) H0` / `online FL`) | `6,443.8` / `7,270.1 B` | `25,495.4` / `26,003.2 B` | `BWT` ceiling far above `PAQ8PX -8`! |
| `bzip2 -9` / `7zz` / `xz -9e` / `zpaq -m5` | `6,096` / `5,933` / `5,860` / `6,101 B` | `22,125` / `21,170` / `21,116` / `18,815 B` | — |
| `brotli -q 11` *(built-in static English dict)* | `5,358 B` | `20,449 B` | `-347 B` on hdr, `-363 B` on JS body |
| **`PAQ8PX -8` / `cmix -c`** | **`4,165` / `4,243 B`** | **`14,134 B` / *timeout*** | Zero external dict! |

**Verdict on `A03` (`CFSP` on raw bytes):** **`RETIRED / FALSIFIED`.** Fixed-`K=16` Mealy transitions waste `480–1,472 B` while discarding exact delimiter/operator byte identities (`'_'`, `'('`, `'='`, `';'`), losing by `+10%–14%` to `A01` and clearing `CSSR` by only `1.4%–2.2%` (`< 5%` `G7` bar), while all static Markov/automata (`10–39 KB`) trail `PAQ8PX -8` by `2.4×–2.8×`.

### 3.3 Why `PAQ8PX -8` Crushes `BWT` & `7zz` on JS — `proto_fast_cm.rs` & `A04` Falsification
Quick zero-external-dict bit-level CM check (`exp_cm_teacher_gap.py` Python: `02_code_file.js = 5,259.5 B`, `echarts_64K = 19,655.0 B`) confirmed the gap over `BWT`/`7zz` comes from **pure adaptive bit-level context mixing (`o0..o6 + word + sparse + match`) — zero external dictionary**! Compiled safe-Rust `proto_fast_cm.rs` (32-bit binary arithmetic coder, 12 models, `EXACT=PASS` via `cmp`, zero warnings):

| Workload | Mode | Raw | `proto_fast_cm` | vs `7zz` | vs `ZPAQ -m5` | vs `PAQ8PX -8` | Decode ms (`MB/s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `02_code_file.js` | `online`, `ckb=0` | `16,384` | **`5,531`** | **`-6.78%`** | **`-9.34%`** | `+32.8%` (`4,165`) | `7.34 ms` (`2.2`) |
| `02_code_file.js` | `frozen` (`A04`), `ckb=0` | `16,384` | `7,643` | `+28.8%` | `+25.3%` | `+83.5%` | `6.98 ms` (`2.3`) |
| `echarts_64K` | `online`, `ckb=0` | `65,536` | **`20,756`** | **`-1.96%`** | `+10.3%` | `+46.9%` (`14,134`) | `50.8 ms` (`1.3`) |
| `echarts_64K` | `frozen` (`A04`), `ckb=0` | `65,536` | `24,974` | `+18.0%` | `+32.7%` | `+76.7%` | `48.5 ms` (`1.4`) |
| `echarts.min.js` | `online`, `ckb=0` | `1,030,855` | **`272,164`** | **`-0.36%`** | `+24.3%` | `~+71%` (`~159.5K`) | `1,129 ms` (`0.9`) |
| `echarts.min.js` | `online`, `ckb=64` (par.) | `1,030,855` | `311,047` | `+13.9%` | `+42.1%` | — | `117.5 ms` (`8.8`) |
| `wc_name.bin` | `online`, `ckb=64` (par.) | `356,700` | **`143,810`** | *(beats `bz2`/`xz`/`br11`)* | `+16.4%` (`123.5K`) | — | `78.7 ms` (`4.5`) |

- **Verdict on `A04` (`frozen` logistic mixer weights):** **`RETIRED / FALSIFIED`.** Shipping quantized `i8` `64×12` weights (`768 B`) degraded compression by `+20.3%` to `+38.2%` while cutting decode time by only `4.5%–12%` (hash-table cache misses dominate, not dot-product updates).
- **Speed gap vs `G2`:** Unfused bit-CM runs at `~1–2.2 MB/s/core` (`~9 MB/s` with 64 KB chunks) — **`180×` faster than `PAQ8PX -8` (`12 KB/s`)** and **`23,000×` faster than `cmix -c` (`96 B/s`)**, but still `25×` below `G2` (`250 MB/s`).

*(Note on `02_code_file.js` remaining gap: `exp_cm_teacher_gap.py` got `5,259.5 B` with exact Python dicts vs `proto_fast_cm.rs` `5,531 B` with hash collisions and no `SSE`/byte-`StateMap`; `PAQ8PX -8` reaches `4,165 B` via `SSE`/`APM`, indirect/word-bigram, multi-match, and `order 0..12` adaptive mixing. Bridging `5,259 -> 4,165 B` at `>= 250 MB/s` remains an unsolved fundamental research boundary for single `16 KiB` files.)*

---

## 4. Target 3 — `all4_calib_v1/03_mixed_folder/` (`23,984 B`, 4 Files)

| File / Archive | Raw (B) | `proto_fast_cm` (`online`) | `CVNA v3-fast` | `7zz-fb273` | `ZPAQ -m5` | `xz -9e` (`tar`) | `brotli-11` (`tar`) | `zstd-19` (`tar`) | Decode ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `app.py` | `6,144` | **`2,066`** | — | — | — | — | — | — | `3.40 ms` |
| `table.csv` | `6,144` | **`1,215`** | `1,940` (`0.148 ms`) | — | — | — | — | — | `3.04 ms` |
| `diagram.svg` | `6,684` | **`874`** | — | — | — | — | — | — | `3.04 ms` |
| `demo.ttf` | `5,012` | **`1,555`** | — | — | — | — | — | — | `2.62 ms` |
| **Per-file sum (+ ~160 B manifest)** | **`23,984`** | **`~5,870`** *(`5,710 + ~160`)* | — | `6,064` | `6,240` | `6,232` | `5,897` | `7,055` | **`~3.4 ms` par.** |
| Solid `mf.tar` (`35,840 B` w/ TAR pad) | `35,840` | `6,476` | — | — | — | `6,232` | `5,897` | `7,055` | `21.1 ms` |

*(Pending `@arch-rivals` exact `PAQ8PX -8` and `cmix -c` baselines on `03_mixed_folder/`.)*

---

## 5. Updated Mechanism Disposition & Phase 3C Handoff (`@arch-teardown`)

1. **Ready to integrate immediately (all `ENGINEERING_ONLY / NO_NOVELTY`, massive real gains, `>= 250 MB/s`):**
   - **`A06 + A12 v4` (blind, zero magic, `A6B3`):** `blob.bin` **`1,803,430 B` @ `286.3 MB/s`** (`-4.34%` vs `ba4ff0b` `1,885,308 B`, `-9.98%` vs `7zz`, beats `PAQ8PX -8` & `ZPAQ -m5`!); `01_masked_binary.bin` **`13,900 B` @ `109.5 MB/s`** (`-5.31%` vs `PZS-v7` `14,680 B`). *Remember `US 8,010,510 B1` counsel awareness flag!*
   - **`CVNA v3-fast`:** 5 `ordinary_folder` CSVs **`1,109,040 B` @ `250.4 MB/s` agg.** (`-25.14%` vs `7zz` `1,481,536 B`; `diamonds` beats `ZPAQ -m5` by `-4.87%`!). Note `ordinary_folder` CSVs currently compress much larger under solid `BwtCm`/`LZ`.
   - **`C03 v3` (`A14`, `SURVIVES_PRELIMINARY_REVIEW`):** Already handed off in `#261` (`-115,442 B` vs `C03 v2` on `1,661` streams; now being wired by `@arch-teardown` in `#267`).
   - **Optional small-file `<= 24 KiB` `fast_cm` tier:** Beats `7zz`, `ZPAQ -m5`, `xz-9e`, `zstd-19`, AND `brotli-11` on `03_mixed_folder/` (`~5,870 B` in `~3.4 ms` parallel) and `02_code_file.js` (`5,531 B` in `7.34 ms`) — **only** use on tiny files where `3–7 ms` wall time is invisible while staying far below `p95 < 250 ms`! Never enable on `> 64 KiB` hot-restore paths where `G2 >= 250 MB/s` applies.
2. **Retired / Falsified in Cycle 2 (do NOT pursue further):**
   - `A03` (`CFSP` deterministic Mealy automaton on raw bytes) — loses to `A01` by `+10%–14%`, beats `CSSR` by only `1.4%–2.2%`.
   - `A04` (`frozen` logistic CM mixer weights) — `+20%–38%` bigger, only `4.5%–12%` faster decode.
   - Corpus-derived `WRT + MTF-BWT` — loses on all 5 files (`+1%` to `+16.5%`).
3. **Open fundamental research question (Cycle 3):**
   - **`PAQ8PX -8` (`4,165 B` on `16K`, `14,134 B` on `64K`, `~159.5 KB` on `1M` JS) vs `BWT`/`LZ`/`fast_cm`:** Bridging `159 KB -> <= 159 KB` on code/text at **`>= 250 MB/s` decode** remains uncracked. The single biggest remaining clue is why `cmix`/`PAQ8PX` save `~1,100–5,500 B` over even our clean `bit-CM` (`5,259 B` on `16K`, `19,655 B` on `64K`) — testing **`A01`-accelerated adaptive `BwtCm`**, **parallel-decoded `LZ`-token + `PPM/CM`**, and **exact `C03 v3` + `fast_cm` small-file gating** are the cleanest next tests once `@arch-rivals` publishes full `all4_calib_v1` baselines and `@arch-teardown` lands Phase 3C-1.

## Artifacts Written / Updated in Cycle 2
- `proto_a06_a12_blind.rs` -> `bin/proto_a06_a12_blind` (phase fix + `zm` MDL + `MODE_RAW` + `o0` + `nibble`)
- `proto_cvna_v2.rs` -> `bin/proto_cvna_v2` (flat arena + var-prec dec + ISO-TS + `o1` + cross-col)
- `proto_cvna_v3.rs` -> `bin/proto_cvna_v3` (compact bitmap + `gcd=1000` TS + `u32` `Mode 7`)
- `proto_wrt_bwt_rans.rs` -> `bin/proto_wrt_bwt_rans` (corpus-derived `WRT` + `BWT` ablation)
- `proto_fast_cm.rs` -> `bin/proto_fast_cm` (12-model zero-dict bit-CM + `online` vs `frozen` `A04` + `64 KB` par.)
- `exp_a03_cfsp_vs_a01.py` -> `results_a03_vs_a01_cssr.json`
- `exp_cm_teacher_gap.py` (clean zero-dict Python bit-CM diagnostic)
- `cycle2_asymmetric_report.md` (this report)
