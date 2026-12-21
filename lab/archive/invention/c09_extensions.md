# Timestamped Extensions: `C09-Δ`, `C09-nibble`, and `C09-VL` (`[NON-SRCC]`)

- **Timestamp (UTC, captured via `date -u` before writing any extension code):** `2026-12-21T15:40:27Z`
- **Author:** `arch-inventor`
- **Parent Mechanism:** `C09` (Causal Column-Sort Transform — CCST, `[NON-SRCC]`, `invention_log.md` `sha256: 2dd131c9...`)
- **Zero-SRCC Confirmation:** None of `C09-Δ`, `C09-nibble`, or `C09-VL` use similarity matching, prior-codec recompression, or codec selection. All three use a **single fixed** downstream coder (`xz -9e` for apples-to-apples real-file evaluation, charging every header, table, permutation-free DAG descriptor, delta-mode byte, irregular-line patch, tail, and CRC32C).

## 1. `C09-Δ` — Within-Tie-Group Causal Delta / XOR

After stably sorting rows `0..M-1` by `parents[j]` (ties broken by original row index `r`), consecutive positions `t-1` and `t` sharing the **same parent tuple** `p_key[t] == p_key[t-1]` are the nearest original-order neighbors within that parent class.

For each column `j` in `sigma`, pick `delta_mode[j] ∈ {0: ID, 1: SUB_IN_BUCKET, 2: XOR_IN_BUCKET, 3: SUB_GLOBAL}`:
- `SUB_IN_BUCKET`: `r[t] = (v[t] - v[t-1]) mod 256` if `t > 0 and p_key[t] == p_key[t-1]` else `v[t]`.
- `XOR_IN_BUCKET`: `r[t] = v[t] ^ v[t-1]` if `t > 0 and p_key[t] == p_key[t-1]` else `v[t]`.
- `SUB_GLOBAL`: `r[t] = (v[t] - v[t-1]) mod 256` if `t > 0` else `v[t]`.

**Exact Reversibility:** Since `p_key[t]` depends only on already-decoded `parents[j] ⊆ {sigma[0..j-1]}`, encoder and decoder compute identical `perm` and `p_key[t]`. Strong induction on `t = 0..M-1` inverts every mode exactly in `O(M)` integer time with 0 permutation bits.
**Overhead charged:** `+1 byte` per column (`+B` bytes total).

## 2. `C09-nibble` — Blind Sub-Byte Nibble-Column CCST

Without knowing IEEE-754 floats, UTF-16, or 12-bit packed integers, split every byte `b` into two 4-bit nibbles `(b >> 4, b & 0x0F)`. A `B`-byte record becomes `2B` nibble columns in `{0..15}`. Run the exact same CCST (+ optional `C09-Δ` mod 16!) column ordering and stable counting sort (`16` buckets — even faster than `256`!). Re-pack adjacent transformed nibble columns into bytes (2 nibbles/byte) before the single fixed entropy coder.

**Prediction:** On files where natural field boundaries sit on 4-bit boundaries (e.g., IEEE-754 `<f8` byte 6 = `[4b exp_lo | 4b mant_hi]`, 12-bit DICOM/FITS pixels, 4-bit packed flags), `C09-nibble` separates low-entropy exponent/tag nibbles from noisy mantissa nibbles automatically, beating byte-level `C09` (and `zpaq -m5`) with zero format parsing.
**Overhead charged:** `1 B` granularity flag + `2B` `sigma` + `4B` `parents` + `2B` `delta_modes` + `tail` + `CRC32C`.

## 3. `C09-VL` — Variable-Length Record CCST (Delimited Text / Structured Logs)

Given a line-oriented delimited file (CSV, TSV, or structured delimiter-separated text), split into lines preserving exact newline sequence (CRLF/LF). Infer the dominant delimiter `sep` and uniform column count `C` purely by mode frequency across a sample (zero format-specific schema knowledge).
- Partition lines into: (a) **regular rows** (`M` rows splitting cleanly into exactly `C` fields without unescaped delimiter ambiguity), and (b) **irregular lines** (header/footer/blank/quoted-mismatch/malformed lines stored verbatim as `(line_idx, raw_line_bytes)` patch entries!).
- Choose causal column order `sigma = (c_0, ..., c_{C-1})` and up to 2 parent columns `parents[j] ⊆ {sigma[0..j-1]}` minimizing post-sort run-equality / compressibility.
- Emit `cols[c_0]` in original row order (one field per line, using an explicit escape-free length-prefixed framing or `\x00`/`\n` with lossless escaping). For `j >= 1`, stably sort row indices `0..M-1` by `tuple(cols[p][r] for p in parents[j])` (ties broken by original row index `r`), and emit `cols[c_j]` in that sorted order (**0 permutation bits**!).

**Exact Reversibility:** Decoder reads `cols[c_0]`, recomputes identical stable sort `perm` from already-decoded `parents[j]`, unpermutes `cols[c_j]` back to original row index `r`, joins regular rows with `sep` + exact recorded `nl`, and splices `irregular_lines` back at their exact original line indices — **100% SHA-256 bit-exact**, including quotes, trailing spaces, CRLF, and malformed rows!
**Crucial Control:** Plain column transposition (`parents = []`, identical framing + irregular patch + `xz -9e`) isolates the **pure causal stable-sort win** from columnar transposition alone.

## 4. `C05` & `C12` Go/No-Go Plan

- **`C05` `[NON-SRCC]`:** Scan real non-model binaries (`.wasm`, Mach-O/ELF executables, `.db`, `.sqlite`, `.bmp`, `.tif`, `.ttf`) in `ordinary_folder/` + `holdout-v1..v7-data/` for exact `GF(2)`-linear lookup tables (`y[i] = c_0 ⊕ ⨁_{(i>>b)&1} B[b]`, `w ∈ {1,2,4,8}`, `count ∈ {16, 32, 64, 128, 256}`). Measure real byte prevalence honestly before deciding go/no-go.
- **`C12` `[NON-SRCC]`:** Measure remaining byte-lag / linear-residual headroom on `hard_single_file/blob.bin` *after* `C09-nibble-Δ` + `xz -9e` (plus 1-shot specialist check) to establish whether a `<384 B` probability-DAG synthesizer has meaningful untapped headroom on real data or should be deferred/retired.

## 5. `C03` Full-Scale & `C03 × C09` Interaction Plan

- Scale `proto_c03` from 100 ZIP/OOXML streams to **ALL** valid RFC 1951 DEFLATE streams across `starter_v1/already_compressed/` (ZIP, OOXML, `.gz`, PNG `IDAT`, and PDF `/FlateDecode` streams!), expanding simulator presets to match `.NET`/SharpZipLib/`libdeflate`/`zlib` variants (still strictly `max_chain <= 64` DoS cap!).
- Test **`C03 × C09`** interaction: apply `C09` / `C09-Δ` directly to `C03`'s decoded `fallback` `(len_resid, dist_lo, dist_hi)` 3-byte records (`B=3`), `block_hdr_A`, and structured `payload_P` streams (e.g., PNG scanlines!) to test whether combining them yields strictly more savings than either alone!
