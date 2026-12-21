# Phase 3C-2 Safe-Rust Integration Specs (`@arch-teardown` Handoff)

**Date:** `2026-12-21` | **From:** `arch-inventor` | **Status:** Cycle 3 verified prototypes (`#![forbid(unsafe_code)]`, zero external crates, `100%` `cmp` bit-exact round-trip).  
**Scope note:** All prototypes live in `pzm-archive/lab/archive/invention/`. Zero edits have been made to `crates/`.

> [!IMPORTANT]
> **Originality & Legal Counsel Flags (from `#270`, `#279`, `#281`, NOT legal FTO):**
> - **Counsel awareness flag:** **`US 8,010,510 B1`** (`RadixZip`, Google Inc., nominal expiration ~`2028`) covers progressive column sorting in compression; flag for counsel review before shipping either **`A06+A12 v4`** (`A6B3`) or **`CVNA v3-fast`** (`CVN2`).
> - **`ENGINEERING_ONLY / NO_NOVELTY`:** `A20 SPP`, `ParamSplit`, `BCJ+RIP`, `FLAC+LPC6`, `CVNA v3-fast` (engineering implementation of existing concepts).
> - **`A15` (`C03-LUT`): DO NOT INTEGRATE.** Empirically **falsified** on diverse `real_1661` (`+1,216 B` in-sample / `+5,625 B` 2-fold OOS CV worse than `C03 v2`).

---

## Priority 1 — `A06+A12 v4` Blind Column-Sort (`A6B3` / `A6BR`)

- **Reference prototype:** `lab/archive/invention/proto_a06_a12_blind.rs` (`bin/proto_a06_a12_blind`, `sha256: 7c031cb2e39f7429bc9003fa488eca4a8a5dd10c98eb839bbff6e9aab8087460`)
- **Verified results (bit-exact `cmp`):**
  - `blob.bin` (`2,490,992 B`, zero `\x93NUMPY` magic): **`1,803,430 B` @ `8.70 ms` (`286.3 MB/s`)** — beats `7zz` (`2,003,309`, `-9.98%`), `ZPAQ -m5` (`1,881,286`, `-4.14%`), `PAQ8PX -8` (`1,843,343`, `-2.17%`), `Prism ba4ff0b` (`1,885,308`, `-4.34%`).
  - `blob_shift3.bin` (`+3 B` prefix): **`1,803,433 B` @ `9.42 ms` (`264.3 MB/s`)** (`B=8, skip=3`).
  - `01_masked_binary.bin` / `07_sci_f64.bin` (`16,384 B`): **`13,900 B` @ `0.148–0.184 ms` (`89–111 MB/s`)** — beats `7zz` (`14,853–14,861`, `-6.42%`), `ZPAQ -m5` (`14,981–14,987`, `-7.22%`), `prism:max` (`14,804–14,810`, `-6.11%`); within `+0.64%` of `cmix -c` (`13,811 B`) and `+1.59%` of `PAQ8PX -8` (`13,682 B`).
- **Wire format (`A6B3`, little-endian):**
  - Bypass (`A6BR`): `b"A6BR" | raw_len: u32 | raw_bytes[raw_len]` (used automatically when `stride == 1` or `encoded.len() >= data.len()`).
  - Active (`A6B3`):
    1. `b"A6B3"` (4 B) | `raw_len: u32` | `stride: u8` (`{2,3,4,6,8,9,12,16}`) | `skip: u8` (`0..=128`) | `tail_len: u8` | `use_zmask: u8` (`0|1`)
    2. `hdr[skip]` | `tail[tail_len]`
    3. If `use_zmask == 1`: `zmask_len: u32` | `ztype: u8` (`0=rle0, 1=o0`) | `zmask_payload[zmask_len - 1]`
    4. `col_order: [u8; stride]`
    5. `stride` entries of `(mode: u8, payload_len: u32)` where `mode`: `0=delta+rle0`, `1=delta+a12_compact`, `2=a12_compact`, `3=raw`, `4=o0_rans`, `5=nibble_rans`
    6. Concatenated column payloads.
- **Key encoder rules:**
  - Blind `stride` + `skip` phase discovery uses **cross-column sorted-`delta` `H0`** (NOT marginal `H0`, which falsely picks `skip=7` on `blob.bin` at `+31 KB`!).
  - MDL picks `min(use_zmask=false, use_zmask=true)` and `min(rle0, o0)` for the zmask itself.
- **Parallel decode strategy:** Decode all `stride` columns independently via `thread::scope` / Rayon (`modes 0..5`), then invert `perm` sequentially via stable radix scatter (`O(stride × N)`), reinsert `zmask` zero rows, prepend `hdr`, append `tail`.
- **Production hardening bounds (add in `crates/`):**
  - Enforce `raw_len <= max_member_bytes`, `skip <= 128`, `stride` in allowed set, `skip + tail_len <= raw_len`, `(raw_len - skip - tail_len) % stride == 0`, checked arithmetic on all slice offsets `p + ln <= arch.len()`, `order[i] < stride` and bijective (no duplicate columns), and decoded `col.len() == n` / `zmask.len() == n_all`.

---

## Priority 2 — `CVNA v3-fast` Tabular Columnar Codec (`CVN2`)

- **Reference prototype:** `lab/archive/invention/proto_cvna_v3.rs` (`bin/proto_cvna_v3`, `sha256: ca55a8cdc507a413452e064c5b64f419a2f693cd42a51fd4d222babebd1a58a9`)
- **Verified results (bit-exact `cmp`):**
  - 5 CSVs (`7,600,692 B` total): **`1,109,040 B` @ `30.36 ms` (`250.4 MB/s` agg.)** — **`-25.14%` vs `7zz 1,481,536 B`**, `+6.15%` vs `ZPAQ -m5 1,044,828 B`.
    - `seaborn_diamonds.csv` (`2,772,143 B`): **`265,493 B` @ `11.94 ms` (`232.2 MB/s`)** — `-40.31%` vs `7zz`, **`-4.87%` vs `ZPAQ -m5 279,077 B`!**
    - `seaborn_taxis.csv` (`869,349 B`): **`80,320 B` @ `3.10 ms` (`280.9 MB/s`)** — `-28.64%` vs `7zz`.
    - `usgs_eq_2025_01.csv` (`2,242,947 B`): **`372,679 B` @ `8.55 ms` (`262.4 MB/s`)** — `-23.36%` vs `7zz`.
    - `world_cities.csv` (`1,587,311 B`): **`348,026 B` @ `5.97 ms` (`265.8 MB/s`)** — `-11.96%` vs `7zz`.
    - `f538_police_killings.csv` (`128,942 B`): **`42,522 B` @ `0.80 ms` (`161.3 MB/s`)** — `-0.24%` vs `7zz`.
  - Small-file caveat: on `03_csv_table.csv` (`16,384 B`), `CVNA v3-fast` = `3,214 B` @ `0.191 ms` (loses to `A20` `2,420 B` — gate `CVNA` to `>= 64 KiB` or pick `min(CVNA, fallback)`!).
- **Wire format (`CVN2`, little-endian):**
  1. `b"CVN2"` (4 B) | `raw_len: u32` (`u32::MAX` = raw bypass: `arch[8..]`)
  2. `tot_lines: u32` | `m: u32` (regular row count) | `delim: u8` | `ncols: u16` (`<= 250`) | `u_end: u8` (`0=LF, 1=CRLF, 2=none, 0xFF=encoded end_bytes`)
  3. Optional `u_end == 0xFF`: `el: u32` | `enc_best(end_bytes)[el]`
  4. `np: u32` irregular line patches: `(line_idx: u32, len: u32, bytes[len])`
  5. `ncols` column descriptors (`7 B` each): `(orig_col: u8, is_key: u8, mode: u8, payload_len: u32)`
  6. Concatenated column payloads.
- **Parallel decode strategy:**
  - Pre-scan `dec_col_dep_meta(mode, sl)` to identify independent columns (`modes 0, 1, 3, 7` and standalone `2, 4`), decode them **in parallel**, then walk `metas` sequentially to invert `perm` and decode dependent cross-column predictors (`copy/prefix/lookup/diff/2-sum/linear+scale_mul`).
- **Production hardening bounds (add in `crates/`):**
  - Bounds-check `p`, `ncols <= 250`, `orig_col < ncols` bijective, `line_idx < tot_lines`, `patch_bytes` sum `<= raw_len`, reject cyclic or forward column dependencies in `dec_col_mode2/4`, cap `m * ncols` flat arena allocation against bomb archives, and always verify `out.len() == raw_len`.

---

## Priority 3 — Small-File & High-Ratio Tier (`<= 24 KiB` & Domain Pre-Transforms, `ENGINEERING_ONLY`)

| Component | Prototype (`sha256` prefix) | Applies to | Verified Result | Decode Time / Speed | Notes |
|---|---|---|---|---|---|
| **`A20 SPP`** (`sparse`, `K<=10`) | `proto_a20_spp.rs` (`825a1164`) | Any `<= 24 KiB` member (or `ckb=64` striped for `>= 256 KiB` JS/text) | **`dev_all4_10fam` raw = `57,283 B`** (`-9.47%` vs `7zz 63,278`, `-11.60%` vs `ZPAQ 64,798`, **10/10 wins!**); `03_mixed_folder` = `5,093 + ~160 B` (`-12.6%` vs `7zz 6,010`) | `4.8–22.0 ms` in-proc (`10.7–22.0 ms` @ 16 KiB; `75.9 ms` / `13.6 MB/s` `ckb=64` on `1.03 MB` JS) | **Keep gated to `<= 24 KiB` or explicit `max`/`overnight` tier** — single-threaded `ckb=0` is `< 2 MB/s`. Always include `u8 >> 8` fix: `(mb as u32) >> (bit_i + 1)`! |
| **`ParamSplit` (1-char `[a-z]` var split)** | Cycle 3 Python wrapper + `A20` | Minified JS (`skeleton` + `vars`, `+5 B` hdr: `phi` + `sk_len`) | `02_code_file.js` **`5,248 B`** (`-11.55%` vs `7zz 5,933`); `echarts.min.js` **`247,312 B`** `ckb=0` (`-9.45%` vs `7zz 273,136`) / `279,729 B` `ckb=64` | `16.9 ms` (`16 KiB`); `< 1 ms` pre-transform overhead | Gate by byte trial (`sk + vb + 5 < raw`); auto-bypasses prose/HTML/JSON/binary (`0` regression). **Do NOT use `ParamLZ` or `2-char`/`de Bruijn` variants (all worse).** |
| **`BCJ+RIP`** (x86-64 `E8/E9/0F8x` + `48/4C 8B/8D [rip+disp32]`) | Cycle 3 Python wrapper + `A20` | x86-64 ELF/PE executables (`+1 B` flag) | `06_binary_elf.bin` **`5,785 B`** (`-24.87%` vs `7zz 7,700`, `-1,141 B` vs `A20 raw 6,926`) | `18.6 ms` (`16 KiB`); filter itself `> 1 GB/s` | Fixed `±16 MiB` signed range check makes filter strictly bijective without side tables. |
| **`FLAC+LPC6` (`FLC4`, `bs=512`)** | `proto_wav_flac_lpc4.rs` (`a776120f`) | 16-bit mono/stereo PCM WAV (RIFF chunks copied verbatim!) | `09_audio_pcm.wav` **`8,516 B`** (**`-210 B` / `-2.41%` vs `PAQ8PX -8 8,726 B`**, `-18.53%` vs `7zz 10,453 B`!) | **`0.067–0.096 ms` (`171–244 MB/s`!)** | Check `fmt==1`, `ch in {1,2}`, `bps==16`; copy non-`data` RIFF prefix/tail verbatim; bounds-check `doff + dlen + tlen <= raw_len` and `k <= 14`. |

---

## Priority 4 — `C03 v3` Deflate Stream Engine (Existing `#267` / `#284` Track)

- **Do NOT integrate `A15` (`C03-LUT`)** — falsified on `real_1661` (`+1,216 B` in-sample / `+5,625 B` 2-fold OOS CV worse than `C03 v2`).
- **HIGH-ROI FREE WIN — `C03 v3b` (`drop_toofar_in_cands=true`, verified in `results_c03_v3b_toofar.json`):**
  - Keep `TOO_FAR=4096` **only** when choosing `pred_base` (preserving identical lazy/prediction behavior), **NOT** inside the hash-chain candidate collector `find()`.
  - `real_1661` (`1,661` streams, exact baseline `353,200 B`): `tag3` fallbacks drop **`68,837 -> 50,429` (`-18,408` / `-26.74%`)**, `fb_xz` drops **`140,444 -> 101,864 B` (`-38,580 B` / `-27.47%`)**, `rc` `+1,929 B`, **net `353,200 -> 316,549 B` (`-36,651 B` / `-10.38%` of trace; `-0.93%` of `3,929,282 B` `c03_v3`; `-0.188%` of `19,450,174 B` full `already_compressed`!)** at **`0` extra header bytes** and **`0` extra hash-chain steps** (actually faster: `104.7s -> 91.5s`).
  - *(Note: wire-format gate/version bump required when altering `find()` candidate filtering so legacy `C03 v2`/`v3` archives decode verbatim!)*
- **CPU/DoS guard (`#181`):** Keep `max_chain` strictly capped and bounded per stream in Rust so worst-case crafted Deflate archives cannot stall decompression.
