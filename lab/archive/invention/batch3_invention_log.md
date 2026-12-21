# Prism Archive — Invention Batch 3 Log (`E01`–`E03`, Zero `RadixZip` Overlap)

- **Timestamp (UTC, captured via `date -u` before coding Batch 3):** `2026-12-21T16:12:06Z`
- **Author:** `arch-inventor`
- **Strict Non-`RadixZip` Constraint (`#219`):** ZERO column sorting, ZERO row permutation, ZERO similarity matching, ZERO prior-codec recompression, ZERO codec selection inside `E01`–`E03`! Every candidate targets where `prism pack --profile max` (`#215`) still trails `zpaq -m5` (`ordinary_folder` `4.67 MB` vs `4.07 MB`; `hard_single_file` `1.94 MB` vs `1.88 MB` / `paq8px -8` `1.84 MB`).
- **Honest Prior-Exposure Disclosure:** Builds openly on standard concepts (IEEE-754 order-preserving uint64 mapping, causal AR/LMS linear prediction, context-conditioned arithmetic coding, lexical-class stream demultiplexing / `zpaq`/BSC/Prepack-style text filters, dictionary/MTF coding). No claim of clean-room ignorance or worldwide priority; originality claims remain subject to `@arch-prior-art` & `@arch-verifier`.

## `E01` `[NON-SRCC]` — Order-Preserving IEEE-754 Bijection + Scale-Context-Conditioned Multi-Lag Predictor (Target A: Hard Numeric Arrays, ZERO Column Sort!)

- **Mechanism:**
  1. Blindly test aligned fixed-width (`w ∈ {2, 4, 8}`) word streams (zero `.npy`/`.fits`/`.dcm` header parsing!). For `w=8` float-like MSB distribution, apply the exact bijective involution `f2o(u) = ~u if (u>>63) else (u ^ (1<<63))` mapping signed IEEE-754 floats monotonically to `u64` (preserving `-0.0` vs `+0.0` and NaNs bit-exactly!).
  2. Discover top 1–2 periodic spatial lags `(L_1, L_2)` via blind autocorrelation (e.g., `L=1` on audio/DICOM, `L=72` on `blob.bin`).
  3. **NO row sorting, NO column sorting!** Instead, maintain original order and apply a **causal sign-magnitude / XOR-with-scale-context residual** conditioned on already-decoded `(prev_MSB, |x[i-1] - x[i-L_1]|)` using a deterministic integer range/arithmetic coder — OR a compact **zero-skip + exponent-bucketed residual stream** keeping original row order intact inside every bucket!
- **Exact Reversibility:** `f2o` is its own involution; causal integer predictor `x̂[i]` uses strictly `< i` decoded values; `r[i] = x[i] - x̂[i] (mod 2^{8w})` inverts identically in `O(N)`.
- **Key Measurement vs Rivals:** `blob.bin` (`2,490,992 B`): `zpaq -m5` `1,881,286 B`, `paq8px -8` `1,843,343 B`, `C09+delta1+7zz-fb273` `1,790,315 B`. Does zero-sort `E01` beat `zpaq -m5` / `paq8px -8` / `C09+delta1`? Also test `.wav`, `.dcm`, `.fits`.

## `E02` `[NON-SRCC]` — Reversible Lexical-Class Demultiplexing + Token-Boundary Context Coding (`LCS-Demux`, Target B: JS/JSON/Code/SB2!)

- **Mechanism:** In minified JS (`echarts.min.js`, `-54.3 KB` `zpaq` gap!), JSON (`-118.9 KB` gap!), and multi-file source code (`TS/Go/C/Rust/Py`), short identifiers, numeric literals, whitespace, and punctuation alternate every 2–5 bytes, disrupting homogeneous LZ literal statistics and wasting context warmup.
  1. Partition raw bytes in a single deterministic linear pass into **6 lexical classes** (no language parser, no AST!): `0=IDENT [a-zA-Z_$]`, `1=DIGIT [0-9]`, `2=WS [ \t\r\n]`, `3=DELIM [{}[]().,:;=<>+-*/%&|!^~?'"\\]`, `4=CTRL/HIGH`, `5=OTHER`.
  2. Emit: (a) a compact **transition skeleton** recording `(class_id, run_len_bucket)` (or `run_len` per class switch — notice adjacent classes strictly differ, so `5` symbols per switch instead of `6`!), and (b) **separate homogeneous payload streams** `stream[0..5]` (all identifiers concatenated with boundaries, all digits concatenated, all punctuation concatenated, all whitespace concatenated!).
  3. **Variant `E02-MTF`:** Replace repeated `IDENT` tokens (`len >= 2`) inside `stream[0]` with compact byte-aligned MTF/frequency-rank IDs (charging dictionary verbatim + exact boundary stream!), keeping 100% byte-exact bijection!
- **Exact Reversibility:** Deterministic concatenation pops `run_len` bytes from `stream[class_id]` for each `(class_id, run_len)` entry in the skeleton. Zero lost bytes, zero escaping!
- **Falsification Test:** Test strictly (charging skeleton + streams + dict + CRC32C) on `echarts.min.js`, `d3.min.js`, `k8s_v131_swagger.json`, `serde_json_de.rs`, `curl_http.c`, AND a full duplicate-controlled **`dev_corpus_v1/SB2`** code/JSON folder against `xz -9e`, `7zz-fb273`, **`PZS v7` (`BwtCm`)**, and **`zpaq -m5`**!

## `E03` `[NON-SRCC]` — Context-Split Byte-Stream Demux by Previous-Byte Class (`Markov-Demux`, Target B: Generic Single/Multi-File!)

- **Mechanism:** Unlike `RadixZip`/`PBWT` (fixed-width rows) and unlike `E02` (multi-byte runs), **`Markov-Demux`** splits *any* arbitrary byte sequence `x_0, ..., x_{N-1}` into **`K` sub-streams (`K ∈ {2, 4, 8, 16}`)** using a **strictly causal hash/class `c(x_{t-1})`** of the *previous* byte (e.g., `c = class(x_{t-1}) ∈ {ALPHA, DIGIT, WS, PUNCT, HIGH, ZERO}` — learned directly from `x`'s own 1-byte transition clustering via k-means/min-conditional-entropy partition of `0..255` into `K` buckets!).
  - Emit **`K` separate sub-streams** `S_0..S_{K-1}` (NO skeleton, NO run-lengths, **ZERO permutation bits!!** Just a **`256`-entry bucket-map table (`128 B` for `K=16`!) + `K` lengths**!).
  - **WAIT — check exact reversibility!!**
    Since `x_0` is stored once (`1 B`), the decoder looks up `b = map[x_0]`, **pops `x_1` from sub-stream `S_b`**, looks up `b' = map[x_1]`, **pops `x_2` from `S_{b'}`**, and repeats for `t = 1..N-1`! **100% bijective, ZERO extra bytes beyond the `128 B` map table, `O(N)` decode, ZERO row/column sorting (`0%` `RadixZip` overlap!)!**
  - **Why this could help LZ/7zz/xz/BWT:** In `echarts.min.js` / `JSON` / `SQLite` / `blob.bin`, `S[PUNCT]` holds only bytes *immediately following punctuation* (identifiers/quotes/newlines!), `S[DIGIT]` holds only bytes *following digits* (more digits/dots/commas!), `S[ALPHA]` holds only bytes *following letters*! Wait: BWT *already* groups by `x_{t-1}` — so `Markov-Demux` mainly tests whether **grouped conditional-alphabet demux beats `xz-9e`/`7zz-fb273` and ties/beats `BwtCm`/`zpaq -m5`** (and notice: if `BwtCm` already beats it, we report that honestly!).
