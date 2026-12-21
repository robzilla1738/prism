# Prism Archive — Timestamped Pre-Rival Invention Log (`C01`–`C14`)

- **Log Timestamp (UTC, captured via `date -u` before writing):** `2026-12-21T15:10:06Z`
- **Author:** `arch-inventor` (Lead Compression Theorist & Inventor, Prism Archive research track)
- **Workspace:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/invention_log.md`
- **Pre-Rival Isolation Disclosure:** No source code inside `.archive-rivals/`, no rival binary internals, and no `pzm-archive/crates/` implementation files were read before writing and timestamping this log. Only the Phase 1 assignment brief (`#176`) and the directory listing of `pzm-archive/` and `pzm-archive/lab/archive/` were viewed.
- **Offline / No-Weights Constraint:** `HF_HUB_OFFLINE=1`. Zero pretrained model weights, zero external dictionaries, zero downloads.

## Honest Disclosure of Prior General Textbook & Literature Exposure

This log does **not** claim clean-room ignorance of standard data-compression, information-theory, or computer-science literature. Known general concepts prior to writing include:

- Classical entropy & universal coding: Shannon entropy, Huffman, arithmetic/range coding, rANS/tANS, Krichevsky–Trofimov (KT) estimators, Context-Tree Weighting (CTW), Minimum Description Length (MDL / Rissanen two-part coding), Solomonoff induction / Kolmogorov complexity.
- Dictionary, sorting, and grammar methods: LZ77/LZ78/LZW, LZMA/LZMA2, BWT + MTF/RLE, Sequitur, Re-Pair, Relative Lempel–Ziv (RLZ), RLBWT/r-index, xdelta/vcdiff, content-defined chunking (CDC), solid archiving, Migratory Compression (Lin et al., USENIX FAST '14).
- Context mixing & learned predictors: PPM, PAQ/PAQ8PX, ZPAQ/ZPAQL, cmix (incl. LSTM mixer), nncp, ts_zip, logistic/SSE mixing.
- Format-aware / recompression systems: preflate, Precomp, XTool, Dropbox Lepton, packJPG, JPEG XL (`cjxl --lossless_jpeg=1`), Brunsli, zopfli, OpenZL, Parquet/DuckDB columnar encoding, BTRBlocks, log-template mining (Drain/LogGrep).
- Optimization & algebra: Branch-and-bound / ILP / submodular facility location / Steiner trees, Lehmer permutation codes, finite-group orbits/stabilizers, GF(2) linear algebra, CRC polynomials, modular recurrences, BCJ/delta/MED/Paeth filters.

Every candidate below is intentionally stated in **plain, generic operational terminology** so equivalence to prior art cannot hide behind coined names. Novelty claims are hypotheses to be attacked by `arch-prior-art` and `arch-verifier`, not assertions of worldwide priority.

## Core Research Question

> *Can Prism discover a shorter explanation of a collection than any of its files can supply individually, even after exact duplicates and obvious near copies are removed?*

## Summary Index (`C01`–`C14`)

| ID | Track | Short Name (Generic Mechanism) | Category Tag | Primary Failure Mode Attacked |
|---|---|---|---|---|
| `C01` | Track 1 — Across unlike formats | Invertible Latent-Relation Factorization (unit/order/dialect views + sparse residuals) | Cross-format | Same table rendered in different formats, units, row orders, decimal rounding |
| `C02` | Track 1 — Across unlike formats | Cross-Radix / Cross-Encoding Value-Equivalence Hypergraph | Cross-format | Same scalar atom rendered in decimal, commas, hex, LE/BE binary, base64, dates |
| `C03` | Track 2 — Inside existing compression | Cross-Stream Encoder-Simulator Parameter Inference + State-Conditioned Decision Residuals | Recompression | Multiple embedded compressed streams with unrelated payloads from the same encoder build |
| `C04` | Track 2 — Inside existing compression | Reversed-Order Histogram-Prior Recompression (`code(T)` then `code(P\|T)`) | Recompression | Warmup / non-stationarity regret across embedded compressed blocks |
| `C05` | Track 3 — Reversible computations | Bounded Straight-Line Modular & `GF(2)` Recurrence Program Synthesis | **`[NON-SRCC]`** | Unique algebraic/lookup/CRC/ramp tables with zero repeated substrings |
| `C06` | Track 3 — Reversible computations | Slotted-Template Straight-Line Grammar with Homogeneous Slot Transposition | **`[NON-SRCC]`** | Repeating record templates broken by variable-length/unique payload holes |
| `C07` | Track 4 — Hard single files | Piecewise MDL Segmentation + Bit-Phase Period & Causal 2-Parent Lag-DAG Decorrelation | **`[NON-SRCC]`** | Non-byte-aligned packed fields, unknown record strides, non-adjacent column dependencies |
| `C08` | Track 4 — Hard single files | Zero-Prior Deterministic-Integer Online Low-Rank Bilinear Context Predictor | **`[NON-SRCC]`** | Cold hash-table buckets on unseen context combinations with shared subspace structure |
| `C09` | Track 4 — Hard single files | Causal Column-Sort Transform (CCST — Entropy-Ordered Reversible Row-Sort Chain) | **`[NON-SRCC]`** | BWT failure when adjacent bytes are noisy while non-adjacent columns predict cleanly |
| `C10` | Track 5 — Whole-archive global | Exact Coupled Representation-Hypergraph Solver (ILP/B&B) w/ Depth & Amplification Bounds | Global optimizer | Greedy/local decisions blocking shared-model supermodular savings |
| `C11` | Track 5 — Whole-archive global | Amplification-Bounded Steiner-Root Spanning Forest (Synthetic Roots for Random Access) | Global optimizer | Solid vs non-solid trade-off when a shared file is too large to serve as a direct root |
| `C12` | Track 6 — First principles | MDL Two-Part Causal Probability-DAG Program Synthesis (Fixed Integer Range Decoder) | **`[NON-SRCC]`** | Fixed hardwired conditioning graphs suffering `Ω(N)` structural regret |
| `C13` | Track 6 — First principles | Coupled Payload-plus-Index Sub-Element Permutation Optimization | Global ordering | Sub-optimal sequence order or ignored coupling between item order and metadata order |
| `C14` | Track 6 — First principles | Exact Finite-Group Orbit–Stabilizer Decomposition (With Optional Sparse Residuals) | Symmetry quotient | Regions masked by XOR, additive shift, endian swap, bit/byte rotation, or case-flip |

**Mandatory Non-SRCC Count Check:** **6 candidates (`C05`, `C06`, `C07`, `C08`, `C09`, `C12`)** have **nothing** to do with similarity matching, recompression, or codec selection (requirement: ≥ 3). Each operates cleanly on a single byte sequence or disconnected regions using one fixed downstream entropy coder.

---

## Global Cost-Accounting Convention

Throughout this log, all code lengths `L(·)` are **exact serialized bytes** (or bits converted via `ceil(bits / 8)` per self-delimited frame), charging:
- `H_frame`: magic/tag, version, flags, payload length, alignment padding to byte boundary.
- `M_params`: every table, codebook, AST, parameter vector, column permutation, lag offset, seed, rounding rule, and header.
- `R_resid`: every residual byte, tie-break bit, exception position, typo patch, and format quirk byte.
- `C_chk`: per-stream or per-block integrity checksum (e.g., 4-byte CRC32C or 8-byte XXH64/SipHash; note archive-level SHA-256/BLAKE3 already required for verification).

A candidate **strictly rejects** activation unless:
`H_frame + M_params + L_coded(transformed_payload) + L_coded(R_resid) + C_chk < L_control(raw_input)`.

All arithmetic inside reversible transforms and probability predictors is **deterministic integer-only** (no IEEE-754 platform/libm rounding drift across x86_64 and arm64).

---

## Track 1 — Across Unlike Formats

### `C01` — Invertible Latent-Relation Factorization (Unit/Order/Dialect Views + Sparse Residuals)

- **Problem & Concrete Mechanism:**
  A collection contains tables rendered across unrelated container/text formats (CSV, JSON array of objects, SQLite table rows, HTML `<table>`, spreadsheet sheet XML, Markdown table) representing the same underlying rows after unit conversion (e.g., meters ↔ feet, °C ↔ °F, currency rounding), row reordering, column subsetting/renaming, date-format rewriting, and quoting/whitespace dialect quirks. Standard byte dedup, LZ77, solid 7z, and Migratory Compression see completely disjoint bytes.
  `C01` parses *view candidates* into typed canonical rows using exact arbitrary-precision decimal tuples `(sign, int_mantissa, exp10)` (never lossy binary floats), matches columns by exact rational affine/linear relation tests `y ≈ round_mode(x * p/q + b, scale)`, reconciles a single **latent relation** `R` (schema + canonical rows), and reconstructs each file `f_k` by emitting: (1) column projection + exact integer-rational unit map + rounding mode, (2) row permutation relative to either `R` order or a named sort key of `R` (Lehmer code or inversion exceptions), (3) surface formatting template (header literals, delimiter, quote policy, line ending, decimal precision, date template, trailing newline), and (4) an exact sparse byte-level diff `f_k ⊕ Render(R, view_k)` encoding every spelling quirk, whitespace anomaly, or rounding mismatch byte-for-byte.

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Let `R` be a finite sequence of `m` tuples over `c` canonical columns. For each file `f_k`:
  1. `π_k : {1..m_k} → {1..m}` is an injection (with optional literal extra rows appended at positions marked by a length-`m_k` bitvector `extra_k` if `f_k` has rows absent from `R`).
  2. For each mapped column `j`, `g_{k,j}(v) = format(round_M((p_{k,j} · v + b_{k,j}) / q_{k,j}, s_{k,j}), dialect_{k,j})` is a **total deterministic integer-arithmetic function** (exact big-int rational multiply/divide, explicit rounding mode `M ∈ {half_even, half_up, trunc, floor, ceil}`).
  3. Rendering produces a deterministic byte sequence `ŷ_k = Render(R, π_k, extra_k, g_k, template_k)`.
  4. The patch `δ_k = Patch(ŷ_k, f_k)` stores exact edit ops `(op_gap, del_len, ins_bytes)` (or XOR on equal-length spans).
  *Reversibility:* Because `Render` is pure and integer-deterministic, the decoder computes `ŷ_k` identically on every CPU and applies `δ_k` to recover `f_k` byte-for-byte, including malformed CSV quotes, `1.005` rounding quirks, CRLF mix, or non-ASCII spellings. *Negative control:* When two CSV/JSON files share column names but have independent row values, `δ_k` contains nearly all bytes of `f_k`, so `C01` fails the MDL check and emits raw files.

- **Pseudocode:**
  ```text
  ENCODE(files):
    views = [extract_tabular_view(f) for f in files]  # exact decimal/string atoms, never floats
    clusters = match_columns_and_rows_by_exact_rational_or_hash_join(views)
    for cluster C in clusters:
      R = choose_canonical_relation(C)  # pick highest-precision view + union extra cols
      total_cost = frame + cost_encode_relation(R)
      for view v in C:
        map_k = fit_exact_rational_affine_and_rounding(R, v)
        perm_k = encode_perm_vs_sortkey(R, v)
        tmpl_k = infer_surface_template(v)
        yhat_k = render_deterministic(R, map_k, perm_k, tmpl_k)
        delta_k = sparse_byte_patch(yhat_k, v.raw_bytes)
        total_cost += cost(map_k, perm_k, tmpl_k, delta_k)
      if total_cost < sum(baseline_cost(v.raw_bytes) for v in C):
        emit_factorized(R, views_meta, deltas)
      else:
        reject cluster (emit baseline)

  DECODE(blob):
    R = decode_relation(blob)
    for each view k:
      yhat_k = render_deterministic(R, map_k, perm_k, tmpl_k)
      f_k = apply_sparse_patch(yhat_k, delta_k)
  ```

- **Minimal Toy Example (Meaningfully Different From Byte-Level LZ/Solid/Migratory):**
  50 rows `(id, length_m)` in CSV (`"1001,10.00\n"`, ~550 B) and the same 50 rows in reversed order as JSON with feet rounded to 2 dp (`{"len_ft": 32.81, "id": 1001},\n`, ~1,450 B; exact factor `feet = meters * 1250/381`).
  - Solid LZ / Migratory: finds tiny fragments (`"1001"` matches, `0` matches on `"10.00"` vs `"32.81"`). Total compressed (after gzip/zstd/lzma-style modeling): ~`430 B` CSV + `480 B` JSON ≈ **`910 B`** (cannot eliminate the 50 numeric lengths or IDs jointly because values differ as strings).
  - `C01`: stores `R` (50 pairs `(id, m_cents)`: delta-coded IDs ~12 B + lengths ~100 B = 112 B) + CSV template/sort-order (~22 B) + JSON template + reversed-order bit (1 bit!) + rational `(1250, 381, 0, scale=2, half_up)` (~10 B) + sparse patch for any rounding residual (~0–8 B) + frame/checksum (~24 B) ≈ **`176 B`** (saving ~730 B while preserving byte-for-byte JSON spaces and rounding!).

- **Full Serialized Byte-Cost Bound:**
  `L(C01) ≤ 12 (frame/header) + L(R_schema + R_rows) + Σ_k [ 4 (view_hdr) + |c_k|·8 (col_map + p,q,b,scale,mode varints) + L(perm_k) + L(tmpl_k) + L(delta_k) + 4 (CRC32C) ]`.
  Worst-case permutation cost if completely random and uncorrelated with any sort key: `ceil(log2(m!)/8)` bytes (bounded via Lehmer/entropy code). Overhead if rejected: `0 B` (plus 1 flag bit inside container).

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* Construct (a) 200-row CSV (meters) + shuffled JSON (feet, 2 dp) + SQLite dump (cm) + 1 deliberate typo & rounding anomaly; and (b) 200-row CSV + 200-row *unrelated* JSON with identical headers. Assert `C01` beats `7zz -mx=9 -ms=on` by ≥30% on (a) with 100% byte-exact restore, and strictly declines activation (0 regression) on (b).
  - *Failure mode:* Decimal rounding loss + messy hand-edited text causes `L(R) + L(delta_k)` to exceed independent compression whenever values were computed by opaque business formulas (non-affine, e.g., tax brackets) or when row counts are small (`m < 15`) so template/rational headers dominate. Also vulnerable to parser brittleness on malformed HTML/PDF tables.

---

### `C02` — Cross-Radix / Cross-Encoding Value-Equivalence Hypergraph

- **Problem & Concrete Mechanism:**
  Even without shared tables, heterogeneous files (logs, HTML, JSON, PDF objects, SQLite pages, binaries) repeat the *same scalar value* across incompatible encodings: ASCII decimal (`"123456"`), comma-grouped decimal (`"123,456"`), lowercase/uppercase hex (`"0x0001e240"`, `"1E240"`), little-endian/big-endian binary integers (`40 e2 01 00` / `00 01 e2 40`), 3-byte base64 (`"AeJA"` for `0x01e240`), or ISO/US dates (epoch seconds!). Substring/grammar coders (Re-Pair, LZ77) see zero match across encodings.
  `C02` scans raw bytes with fast deterministic recognizers producing candidate **typed span interpretations** `(file_id, offset, byte_len, value_key, fmt_tag, style_residual)`, where `fmt_tag` identifies a tiny bijective encoding family (`u24_be`, `u32_le`, `dec_plain`, `dec_comma`, `hex_lower`, `hex_upper`, `b64_3b`, `epoch_iso_date`, etc.) and `style_residual` captures padding/width/case/prefix bits so `decode_atom(value_key, fmt_tag, style_residual)` reproduces the **exact original byte span**. Build a bipartite graph between distinct `value_key`s and non-overlapping spans; greedily select an independent set of spans sharing a `value_key` occurring `≥ 2` times strictly when coding `(canonical_value_table, ref_id_stream, fmt_tag_stream, style_residual_stream, remaining_skeleton_with_placeholders)` saves bytes over coding the raw bytes directly.

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Let `S = {σ_1, ..., σ_r}` be pairwise disjoint byte spans inside the concatenated byte stream `X`. Replace each span `σ_i` with a placeholder marker (or store `(gap_len, value_id, fmt_tag, style_bits)` out-of-band alongside `skeleton = X \ S`). For each `σ_i`, the chosen `fmt_tag` defines a total injective formatter `F_{fmt}` from `(value_key, style_bits)` to exact bytes with `F_{fmt_i}(v_{id_i}, s_i) == X[σ_i.start : σ_i.end]`.
  *Proof of exactness:* Verify equality `F_{fmt_i}(v_{id_i}, s_i) == raw_span` at encode time; any span failing exact equality is excluded. Decoder interleaves `skeleton` gaps with `F_{fmt_i}(v_{id_i}, s_i)`, reconstructing `X` bit-for-bit.

- **Pseudocode:**
  ```text
  ENCODE(X):
    candidates = scan_atoms(X)  # dec, comma-dec, hex, LE/BE u32/u64, b64-3B/4B, dates
    groups = group_by(candidates, key=lambda c: c.canonical_bigint)
    chosen = []
    for val, occs in groups:
      if len(occs) < 2: continue
      # Remove overlaps greedily by marginal bit savings
      gain = sum(est_raw_bits(o) - est_ref_bits(val, o.fmt, o.style) for o in occs) - est_table_bits(val)
      if gain > threshold:
        chosen.extend(occs)
    chosen = resolve_conflicts_weighted_interval_scheduling(chosen)
    skeleton, refs = factor_out_spans(X, chosen)
    if total_cost(skeleton, value_table, refs) < baseline_cost(X):
      emit(value_table, refs, skeleton)
    else:
      emit_raw(X)
  ```

- **Minimal Toy Example:**
  The 24-bit integer `123456` appears 4 times in 4 formats: `"123,456"` (7 B), `"0x1e240"` (7 B), `b"\x40\xe2\x01\x00"` (LE u32, 4 B), and `"AeJA"` (base64 of 3-byte BE `0x01e240`, 4 B). Total raw span bytes = `22 B` with zero shared 2-byte substrings across all 4 representations!
  - LZ77 / Re-Pair: `0 B` saved across occurrences.
  - `C02` (assuming a table of 100 such repeated values so `id` costs ~7 bits): `canonical_val` `123456` = ~17 bits (shared once, 4.25 bits/occ); per occurrence: `fmt_tag` (~3 bits) + `style_bits` (0–2 bits for prefix/width) + `id` (~7 bits) ≈ 11 bits (`1.4 B`) vs average `4–7 B` raw! On a log/SQLite/binary-index pair sharing 1,000 IDs/timestamps across ASCII, hex, and LE binary, ~`3–5 KB` collapses to `~1.8 KB` (net gain after gap coding & header).

- **Full Serialized Byte-Cost Bound:**
  `L(C02) ≤ 10 (frame) + L(value_table_sorted_delta) + L(gap_lengths) + L(ref_ids) + L(fmt_tags) + L(style_bits) + L(skeleton) + 4 (CRC32C)`.
  Notice **gap_lengths** are the silent killer: every replaced span costs ~`log2(mean_gap)` bits just to locate it! `C02` MUST include `log2(mean_gap)` per occurrence in its encode-time gain gate.

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* Paired synthetic log (ASCII decimal timestamps/IDs + commas) and binary index (LE u32 of the exact same IDs + hex dump + base64 tags), plus negative control of random independent IDs in the same formats.
  - *Failure mode:* On general real folders, *accidental* collisions (e.g., 4 arbitrary bytes interpreted as a `u32` that happens to match a decimal number elsewhere) inflate `gap_lengths` and false-positive table entries, losing bytes unless `value_key` entropy ≥ gap + ref overhead (e.g., `≥ 20` bits or verified across structured bursts).

---

## Track 2 — Inside Existing Compression

### `C03` — Cross-Stream Encoder-Simulator Parameter Inference + State-Conditioned Decision Residuals

- **Problem & Concrete Mechanism:**
  Real folders contain dozens to thousands of embedded compressed streams (PNG `IDAT`, PDF `/FlateDecode`, DOCX/XLSX/JAR/EPUB ZIP members, `.gz`) whose **uncompressed payloads are completely unrelated**. Existing recompressors (`preflate`, `Precomp`) decode each stream `i` independently into `(payload_i, decision_trace_i)`. Even solid-compressing the concatenated `decision_trace_i` files yields poor savings when payloads differ, because the *raw sequence of match lengths/distances/block boundaries* depends on the payload and doesn't repeat verbatim across files!
  However, those decisions were generated by a **deterministic prior encoder algorithm `E_θ`** (e.g., zlib 1.2.13 level 6 with `hash_bits=15`, `max_lazy=16`, `good_length=8`, `nice_length=128`, `max_chain=128`, specific `deflate_slow` tie-break rule, Zopfli variant, miniz, libdeflate, or PNG filter heuristic).
  `C03` jointly infers **one shared parameter vector `θ*`** (plus optional tiny cluster assignment `c_i ∈ {1..G}` if 2–3 distinct tools produced the folder!) across ALL decoded `(payload_i, actual_decisions_i)` pairs, **re-runs the deterministic simulator `E_{θ*}(payload_i)`** during both encode and decode, and entropy-codes **ONLY the sparse discrepancy/correction stream `r_i`** conditioned on **simulator internal state** `s_t` (e.g., `is_tie`, `chain_depth_bucket`, `lazy_margin`, `dist_bucket`, `block_fill_ratio`, `match_len_diff`). When payloads are unrelated, the raw decision traces are chaotic — yet conditioned on `E_{θ*}` internal state, `r_i` collapses to near-zero bits!

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  For each embedded stream `i = 1..K`, assume a lossless parser splits raw compressed stream `z_i` bijectively into `(P_i, D_i, A_i)` where `P_i` is the uncompressed payload, `D_i` is the sequence of valid DEFLATE/codec encoder decisions (block splits, Huffman tree tie-breaks, LZ `(lit | (len, dist))` parse), and `A_i` is low-level framing/alignment/unused-padding bits.
  Given shared parameter vector `θ*` (selected from a finite parameterized simulator space `Θ`, e.g., `(encoder_family, window_bits, hash_bits, good_len, max_lazy, nice_len, max_chain, strategy, block_rule, huff_rule, tie_break_flags)`), define a deterministic causal function `Sim(θ*, P_i, past_D_i) → (d̂_t, s_t)` predicting the `t`-th encoder decision `d_t` and emitting finite local state `s_t`.
  Encode `r_t = EncodeRank(d_t | d̂_t, s_t)` (1 bit = `0` if `d_t == d̂_t`, else explicit correction relative to simulator's ranked candidate list!).
  *Reversibility:* Both encoder and decoder reconstruct `P_i` first (solidly compressed across the archive!). Given `θ*` (stored once) and `P_i`, the decoder runs `Sim(θ*, P_i, past_D_i)` step-by-step in exact lockstep, decodes `r_t` using the shared adaptive context model indexed by `(c_i, s_t)`, recovers exact `d_t = DecodeRank(r_t | d̂_t, s_t)`, feeds `d_t` back into `Sim` (teacher forcing!), and rebuilds the bit-exact original stream `z_i` from `(P_i, D_i, A_i)`.
  **Crucial difference from independent `preflate` + solid coding of decision traces:** `preflate` encodes each stream's trace using one built-in fixed predictor (or small per-stream config), and solid-LZ of traces can only match identical trace substrings across streams. `C03` shares **inferred encoder physics `θ*`** AND **adaptive discrepancy context tables `P(r_t | s_t)`** across streams with zero overlapping payload content!

- **Pseudocode:**
  ```text
  ENCODE(streams z_1..z_K):
    parts = [bijective_parse_stream(z_i) for i in 1..K]  # (P_i, D_i, A_i)
    # Infer G <= 4 parameter clusters via coordinate search minimizing total residual bits
    clusters, thetas = fit_encoder_clusters(parts, max_G=4)
    model_bits = sum(cost_theta(th) for th in thetas)
    resid_bits = []
    for i, (P_i, D_i, A_i) in enumerate(parts):
      c = clusters[i]
      # Reset simulator on P_i; teacher-force actual decisions D_i
      for t, d_t in enumerate(D_i):
        dhat_t, s_t = Sim(thetas[c], P_i, D_i[:t])
        resid_bits.append(ctx_arith_encode(rank(d_t, dhat_t), ctx=(c, s_t)))
    total = frame + L_solid(P_1..P_K) + model_bits + L(clusters) + L(resid_bits) + L(A_1..A_K) + chks
    if total < baseline_raw(z_1..z_K) and total < baseline_indep_preflate_solid(parts):
      emit_C03(...)
    else:
      fallback

  DECODE(blob):
    thetas, clusters = decode_header(blob)
    P_1..P_K = decode_solid_payloads(blob)
    for i in 1..K:
      D_i = []
      while not stream_end(i):
        dhat_t, s_t = Sim(thetas[clusters[i]], P_i, D_i)
        r_t = ctx_arith_decode(ctx=(clusters[i], s_t))
        D_i.append(unrank(r_t, dhat_t))
      z_i = bijective_reconstruct(P_i, D_i, A_i)
  ```

- **Minimal Toy Example:**
  20 DEFLATE streams of 32 KB each with **20 completely independent random-English/code payloads**, all compressed with a *non-default* encoder setting (say `zlib` `memLevel=6`, `strategy=FILTERED`, or `max_chain=19` — something a single hardcoded default `preflate` mispredicts 8% of the time).
  - Raw compressed streams: `20 × 12 KB = 240 KB`.
  - Independent `preflate` (default predictor) + solid-LZ on decision traces: payloads recompress down to e.g. `170 KB`, **but** 8% mismatch on ~5,000 decisions/stream = ~`400` mismatches/stream × `~1.5 B` = `12 KB` residual (plus no cross-stream repetition in decision traces so solid-LZ saves almost nothing!).
  - `C03`: spends **~12 bytes** once for `θ*` (`max_chain=19, memLevel=6, strategy=FILTERED`) + 1 cluster tag bit per stream (`3 B`), dropping simulator mismatch from `8%` → **`~0.1%`** (`~150 B` total residual instead of `12 KB` — saving `~11.8 KB`!). Even better, if a quirky proprietary encoder differs in *one* systematic tie-break rule (e.g. "always prefer shorter distance on equal length"), the shared adaptive discrepancy context `P(r_t | is_tie=1, dist_cmp)` learns that bias across the first 100 ties and predicts the remaining 9,900 ties across *unrelated* payloads at ~`0.05` bits/tie!

- **Full Serialized Byte-Cost Bound:**
  `L(C03) ≤ 12 (frame) + G·16 (θ vectors) + ceil(K·log2(G)/8) (cluster IDs) + L_solid(P_1..P_K) + L_ctx(resid_stream) + L(A_1..A_K: zlib header/flag/adler/align bits per stream) + 4·K (optional per-stream CRC32C or single archive CRC)`.
  Hard constraint: if `G·16 + L(resid) + L(A) ≥ L(raw) - L_solid(P)`, reject `C03` (fall back to raw or plain `preflate`).

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* Compress 20 unrelated text/JSON/XML payloads with (a) stock `zlib -6`, (b) `zlib -9`, (c) `libdeflate`/Python `zlib` w/ custom `wbits=13, memLevel=5`, and (d) `Zopfli` (or deterministic modified-match-selector). Measure total bytes of: raw, independent `preflate` + solid-compressed traces, and `C03` (charging `θ*`, `A_i`, headers, residuals).
  - *Failure mode:* If `preflate` already hits ~99.95% match rate on standard `zlib -6`/`-9` streams (or if the embedded streams were created by `Zopfli` using globally optimal DP parsing rather than a fast greedy/lazy hash chain!), a small `θ` family may not beat independent `preflate` + solid trace coding by more than noise, or `Sim` encode/decode latency explodes if hash chains must be replayed on gigabyte streams.

---

### `C04` — Reversed-Order Histogram-Prior Recompression (`code(T)` then `code(P | T)`)

- **Problem & Concrete Mechanism:**
  Standard recompressors decompose a block-compressed stream `(P, T)` (where `P` is the uncompressed payload split into non-stationary blocks `P_1..P_B`, and `T_b` is the dynamic-Huffman code-length table / PNG row-filter vector / JPEG quant-table metadata for block `b`) in forward order: first code `P`, then code `T | P`.
  By Shannon's chain rule, *true* entropies are equal: `H(P) + H(T|P) == H(T) + H(P|T)`. However, for **finite-horizon adaptive entropy coders** (rANS/range/LZMA) facing concatenated heterogeneous blocks (say block 1 = ASCII JSON, block 2 = UTF-16 table, block 3 = binary float header), forward order forces the adaptive coder of `P` to suffer **change-point warmup regret** on every block boundary — *even though the original encoder ALREADY computed and stored a quantized empirical histogram `T_b` of block `b`!*
  `C04` reverses the conditioning order on block-structured streams: **(1) encode `(block_len_b, T_b)` first** (delta-coded from `T_{b-1}` if similar!), **(2) convert `T_b` deterministically into an initial Dirichlet prior** `init_counts[s] = α · 2^{-L_b[s]}` for the adaptive entropy coder of `P_b`, and **(3) encode `P_b` starting warm from `T_b`'s prior** (with *no* extra lookahead search!), plus the tiny exact tie-break residual restoring original `T_b` verbatim (which is already decoded in step 1 — zero residual for `T_b`!).

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Let `P = P_1 || ... || P_B`, where `T_b = (L_b[0..255], block_len_b)` are the dynamic Huffman literal bit-lengths emitted by the original compressor (available for free when peeling DEFLATE).
  - Forward model codelength: `L_fwd = L_adapt(P) + L(T | P)` (where `T | P` is still non-zero because length-limiting, optimal vs greedy coding, and tie-breaks leave `H(T|P) > 0`!).
  - Reversed model codelength: `L_rev = L(T) + L_adapt(P | init=α·2^{-L_b})`.
  Notice `T_b` acts as a **zero-search lookahead summary** costing `~50–100 B` per block, which strictly wins whenever block `b` has length `|P_b|` large enough that warmup KL divergence regret `D_KL(emp_b || global_model) · W_warmup` exceeds `L(T_b) - L(T_b | P_b)`!
  *Reversibility:* Step 1 decodes exact `(block_len_b, T_b)` (literally identical to original stream's tree header!). Step 2 initializes the integer prior identically in encode & decode. Step 3 decodes exact `P_b` (length `block_len_b`). Zero loss of `T_b` — `T_b` is guaranteed bit-exact!

- **Pseudocode:**
  ```text
  ENCODE(blocks (P_b, T_b)):
    for b in 1..B:
      t_bytes = arith_encode(T_b, ctx=prev_T)
      prior = int_prior_from_huff_lengths(T_b, alpha_shift=3)  # strictly integer 1 << (15 - L)
      p_bytes = arith_encode_adaptive(P_b, init_counts=prior)
      cost_rev = len(t_bytes) + len(p_bytes)
      cost_fwd = len(arith_encode_adaptive(P_b, init_counts=running)) + len(encode_T_given_P(T_b, P_b))
      emit_flag(use_rev = cost_rev < cost_fwd)  # 1 bit per block
      emit(rev_or_fwd_payload)

  DECODE():
    for b in 1..B:
      if read_flag():
        T_b = arith_decode(ctx=prev_T)
        prior = int_prior_from_huff_lengths(T_b, alpha_shift=3)
        P_b = arith_decode_adaptive(block_len_b, init_counts=prior)
      else:
        ... # forward branch
  ```

- **Minimal Toy Example:**
  Two concatenated 2 KB DEFLATE blocks: block 1 is pure lowercase hex (`0-9a-f`, 16 symbols, 4 bits/sym); block 2 suddenly shifts to uppercase ASCII prose (`A-Z `, 27 symbols, disjoint alphabet!).
  - Forward adaptive order-0 coder entering block 2 sees 27 completely unseen symbols with tiny counts -> pays ~`4–6` bits of warmup penalty across the first ~100 bytes (`~+200 B` warmup regret relative to stationary block-2 entropy) AND still has to pay non-zero `L(T_2 | P_2)` for tree tie-breaks.
  - `C04`: reads `T_2` (~`30 B` compactly encoded over 256-entry sparse length vector), immediately initializes counts concentrated strictly on `A-Z ` (`~4.75 bits/sym` from byte 0!), saving `~170 B` net on the regime transition!

- **Full Serialized Byte-Cost Bound:**
  `L(C04) ≤ 10 (frame) + ceil(B/8) (per-block mode bits) + Σ_b [ L(block_len_b) + L(T_b) + L(P_b | prior(T_b)) ] + 4 (CRC32C)`.
  Strict condition: only enable `C04` on blocks where `L(T_b) - L(T_b | P_b) < Regret_warmup(P_b)`.

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* Take a real PDF/DOCX/mixed tarball with multi-block DEFLATE streams containing sudden alphabet shifts (e.g., ASCII → binary image → UTF-16). Compare forward (`preflate` + fixed adaptive coder) vs `C04` (same adaptive coder, `prior(T_b)` warm-start).
  - *Failure mode:* If a **strong** downstream coder (e.g., order-3+ LZMA/CM with rapid adaptive forgetting/reset) already adapts within 20–30 bytes, warmup regret is only `~10–25 B` per block — **smaller** than `L(T_b) ≈ 40–100 B`! Also, `T_b` only captures order-0 literal frequencies, so it doesn't warm-start higher-order contexts (and can't help if the original block was LZ-compressed instead of stored literals unless `T_b` indexes the LZ literal/length alphabet directly!).

---

## Track 3 — Discover Reversible Computations

### `C05` — `[NON-SRCC]` Bounded Straight-Line Modular & `GF(2)` Recurrence Program Synthesis

> **Explicit Non-SRCC Label:** **`[NON-SRCC]`** — Has **ZERO** similarity matching, **ZERO** recompression of prior codecs, and **ZERO** codec selection. Operates directly on raw byte intervals using one fixed downstream entropy coder for residuals.

- **Problem & Concrete Mechanism:**
  Real binaries, scientific assets, and containers contain disconnected computed tables and parametric arrays whose entries are **all distinct** (zero repeats for LZ77/grammar/Re-Pair!): CRC lookup tables, twiddle/gamma/sine tables, arithmetic/quadratic index tables, linear congruential / LFSR sequences, Gray-code tables, bit-reversal tables, pointer offset progressions.
  `C05` searches a **strictly bounded, total, acyclic, sandboxed deterministic DSL** (zero arbitrary code execution, zero input-program execution, guaranteed `O(n)` decode time and `O(1)` memory, 100% integer-only!) over candidate byte-slice interpretations `(width w ∈ {1,2,4,8}, endian ∈ {LE,BE}, start, count)`:
  1. **Modular Polynomial / Linear Recurrence (`MOD_REC`):**
     `y[i] = (Σ_{j=1..d} a_j · y[i-j] + Σ_{k=0..p} b_k · i^k) mod M`, for `d ≤ 3`, `p ≤ 2`, `M ∈ {2^{8w}, prime_or_supplied}`. Covers constants, ramps, quadratic curves, Fibonacci-like/LCG sequences, wraparound counters!
  2. **`GF(2)`-Linear Basis Map (`GF2_LIN`):**
     `y[i] = c_0 ⊕ ⨁_{b : (i >> b) & 1} B[b]`, for `count ≤ 2^k`, `k ≤ 10`. **Covers ANY CRC8/16/32/64 table, ANY bit-reversal table, ANY Gray-code table, ANY parity/Hamming/Morton-Z-order table** with just `k` basis integers! (Zero hardcoded "CRC32" rule!)
  3. **Bit-Shift / Affine-Quantized Recurrence (`SHIFT_REC`):**
     `y[i] = ((a · y[i-1] + b) >> s) mod 2^{8w}` (e.g., fixed-point exponential decay, gamma approximation).
  To guarantee exactness, compute exact residual `r[i] = y[i] - ŷ[i] (mod 2^{8w})` (or `y[i] ⊕ ŷ[i]` for `GF2_LIN`) and entropy-code `r` with a **single fixed** entropy coder (e.g. rANS/range). Fit parameters via **exact linear algebra** (Gaussian elimination over `Z/2^{8w}Z` or `GF(2)` on the first `d+p+2` samples — `O(1)` microseconds, NO brute-force explosion!), verify against the whole slice, and accept ONLY if `cost(prog_header + params + L(r)) < cost_baseline(raw_slice)`.

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Because every rule `ŷ[i] = P_θ(i, y[0..i-1])` depends strictly causally on index `i` and *already-reconstructed* true values `y[0..i-1]` (or basis constants `B[b]`), and residual recombination `y[i] = ŷ[i] ⊕ r[i]` (or `(ŷ[i] + r[i]) mod 2^{8w}`) is an involution/group operation on `{0, ..., 2^{8w}-1}`:
  - Encode: `r[i] = y[i] ⊖ P_θ(i, y[0..i-1])`.
  - Decode: `y[i] = P_θ(i, y[0..i-1]) ⊕ r[i]`.
  *Termination & safety:* Program AST is a fixed-opcode flat tuple with `0` loops, `0` branches, `0` indirect memory accesses, bounded `count ≤ segment_len`, strictly integer arithmetic (zero FP drift). *Exactness holds identically for arbitrary non-zero residuals `r`!* (So approximate tables like quantized `sin`/`gamma` curves compress cleanly via sparse low-variance residual `r`!)

- **Pseudocode:**
  ```text
  ENCODE(X, fixed_coder):
    candidate_slices = find_aligned_numeric_runs(X, widths=[1,2,4,8], endians=[LE,BE])
    accepted = []
    for (off, cnt, w, E) in candidate_slices:
      y = read_ints(X, off, cnt, w, E)
      best = None
      for rule in [solve_GF2_basis(y), solve_mod_poly(y, d<=3, p<=2), solve_shift_rec(y)]:
        # Exact linear solve over GF(2) or Z/2^{8w}Z on small prefix + optional least-L1 refit
        if rule is None: continue
        r = [sub_op(y[i], eval_rule(rule, i, y)) for i in range(cnt)]
        cost = cost_rule_hdr(rule) + len(fixed_coder(r)) + cost_pos(off, cnt)
        if best is None or cost < best.cost:
          best = (cost, rule, r)
      if best and best.cost + margin < len(fixed_coder(X[off : off+cnt*w])):
        accepted.append((off, cnt, w, E, best))
    return pack_non_overlapping(X, accepted, fixed_coder)

  DECODE(blob, fixed_coder):
    X = decode_uncovered_bytes(blob, fixed_coder)
    for (off, cnt, w, E, rule, r_enc) in blob.programs:
      r = fixed_coder.decode(r_enc)
      y = []
      for i in range(cnt):
        yhat = eval_rule(rule, i, y)
        y.append(add_op(yhat, r[i]))
      write_ints(X, off, y, w, E)
    return X
  ```

- **Minimal Toy Example:**
  A standard 256-entry IEEE CRC-32 lookup table (`1,024` bytes, all 256 `u32` values unique; `0` repeated 4-byte substrings!).
  - LZ77 / Re-Pair / BWT / standard order-k CM: barely compresses (`~900–1,024 B`, because bytes behave pseudorandomly).
  - `C05` (`GF2_LIN`, `w=4`, `cnt=256`, `k=8`): checks `y[i] == c_0 ⊕ ⨁_{(i>>b)&1} B[b]`. Exact match with **0 residual bytes**! Cost: `header + pos` (~`8 B`) + `c_0` (`4 B`, actually `0`!) + `8` basis `u32`s (`32 B`) + `1 B` zero-residual flag = **`~45 B`** (saving **`~950 B`**, 22× smaller, with zero CRC32-specific opcode in the decoder!).

- **Full Serialized Byte-Cost Bound:**
  `L(C05) ≤ 10 (frame) + Σ_j [ 6 (off, cnt varints) + 1 (opcode/w/E) + L(params: ≤ 40 B for GF2 k≤8, ≤ 24 B for MOD_REC d≤3,p≤2) + 1 (zero_resid_flag) + L_fixed(r_j) ] + L_fixed(uncovered_X) + 4 (CRC32C)`.
  CPU safety bound: fixed cap on tested slices per MB; decode is strictly `O(N)`.

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* Pack a raw binary containing (a) a CRC-32 table (1,024 B), (b) a 256-entry `u16` quadratic/gamma curve (512 B), (c) a 512-entry `u32` LCG table (2,048 B), and (d) 4 KB CSPRNG noise control. Verify `C05` finds (a), (b), (c) automatically (no format tag, no filename!) and emits 0 programs on (d), with exact bit-for-bit decode.
  - *Failure mode:* False-positive detection on small slices (`cnt < 16`) if discovery cost isn't strictly penalized; high-entropy *non-linear* tables (AES S-box, SHA-256 round constants `K[0..63]` derived from cube roots of primes) evade `GF2_LIN` and `MOD_REC` completely — and if `r` isn't zero or low-variance, `C05` adds zero win. Also note: on *real* non-synthetic folders, how many bytes live in algebraic lookup tables? Might be `<0.1%`! Measure honestly!

---

### `C06` — `[NON-SRCC]` Slotted-Template Straight-Line Grammar with Homogeneous Slot Transposition

> **Explicit Non-SRCC Label:** **`[NON-SRCC]`** — Has **ZERO** similarity matching between files, **ZERO** recompression of prior codecs, and **ZERO** codec selection. Discovers parameterized syntactic structure directly on an arbitrary raw byte sequence using one fixed entropy coder.

- **Problem & Concrete Mechanism:**
  Standard grammar coders (Re-Pair, Sequitur) emit rules `A → BC` strictly for contiguous identical substrings. Whenever a repeating pattern carries *variable payload holes* — e.g., `"user_id=94812&ts=1734791002\n"`, `"<item id=\"a91f\">382</item>"`, or binary TLV/log/bytecode records with fixed literal anchors separated by unique numbers/tokens — Re-Pair cannot unify the occurrences, LZ77 breaks the match at every varying hole and re-pays literal/offset-switch overhead, and BWT mixes holes from unrelated positions of the template.
  `C06` discovers a **bounded straight-line slotted-template DAG** directly from raw bytes (zero format parser, zero hardcoded delimiter!):
  - Find frequent anchor substrings (literal chunks `w_0, w_1, ..., w_r`) that repeatedly co-occur in sequence separated by short bounded variable gaps `x_1, ..., x_r`.
  - Factor each matched invocation into: (a) a **skeleton stream** (rule IDs + literal bytes outside rules), and (b) **one transposed homogeneous column stream `S_{rule, j}` per slot `(rule_id, slot_j)`** (storing `(len(x_j), bytes(x_j))` — or fixed width if constant!).
  - Each `S_{rule, j}` is fed separately into the single fixed entropy coder (so timestamps stay strictly with timestamps, hex IDs with hex IDs, integers with integers, allowing delta/order-1 coding without contamination from adjacent literal anchors or other slots!).
  - **Strict safety & termination:** Rules form an acyclic DAG (`max_depth ≤ 8`); decoder expands deterministically via bounded stack in `O(N)` time and `O(N)` output memory.

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  A slotted rule `R` of arity `r` is the tuple `(w_0, w_1, ..., w_r, fixed_len[1..r])`, where `w_j ∈ Σ*` are literal byte strings (`|w_j| ≥ 1` for interior anchors, preventing ambiguous empty-match explosions).
  An invocation `R(x_1, ..., x_r)` expands deterministically to `w_0 || x_1 || w_1 || ... || x_r || w_r`.
  Let `skeleton ∈ (Σ ∪ {RuleRef(R)})*` be escaped unambiguously (e.g., byte-stream + out-of-band binary rule-invocation offset/tag stream so **zero** byte escaping overhead hits literal payloads!).
  *Exact reversibility:* Encoder records the exact byte slice `x_j` between verified occurrences of `w_{j-1}` and `w_j`. Decoder scans `skeleton`: on literal span `u`, emit `u`; on `RuleRef(R)`, pop the next `x_j` from slot stream `S_{R, j}` (length read from fixed width or `S_{R, j}` length sub-stream) and emit `w_0 || x_1 || ... || x_r || w_r`. Bijection is trivial and total (even on arbitrary binary bytes containing `0x00` or anchor substrings inside holes, because encoder records exact `(x_j)` boundaries!).

- **Pseudocode:**
  ```text
  ENCODE(X, fixed_coder):
    anchors = frequent_substrings(X, min_len=2, min_freq=8)
    # Build bigram/chain graph of anchors separated by short bounded gaps (0..64 B)
    rules = mine_slotted_chains(X, anchors, max_arity=8)
    # Greedily accept rule only if MDL gain > 0:
    #   gain = saved_anchor_bytes + entropy_reduction_from_transposed_slots
    #          - cost_rule_def - cost_skeleton_refs - cost_slot_lengths
    skeleton, slots, accepted_rules = apply_rules_non_overlapping(X, rules)
    # Optional 1-pass recursion on skeleton itself (DAG depth <= 8)
    if total_cost(accepted_rules, skeleton, slots, fixed_coder) < len(fixed_coder(X)):
      emit_C06(...)
    else:
      emit_raw(X)

  DECODE(blob, fixed_coder):
    rules, skel, slots = decode_streams(blob, fixed_coder)
    out = bytearray()
    for token in skel:
      if token is Literal(b): out += b
      else: # RuleRef(R)
        for j in 0..R.arity-1:
          out += R.w[j]
          out += slots[(R.id, j)].pop_next()
        out += R.w[R.arity]
    return bytes(out)
  ```

- **Minimal Toy Example:**
  200 lines of `set k_<i> = <rand_8hex>;\n` where `<i>` is `000..199` and `<rand_8hex>` is 8 random hex chars (`200 × 22 = 4,400 B`).
  - Re-Pair / plain grammar: can collapse `"set k_"`, `" = "`, `";\n"` individually, **still** emitting 5 tokens per line (`rule_id` interleaved with digits and hex chars — destroying column homogeneity!).
  - LZ77: match breaks at every `<i>` and every `<rand_8hex>`; pays 3× `(lit_flag, match_len, match_dist)` per line!
  - `C06`: discovers single rule `R(x_1, x_2) = "set k_" || x_1 || " = " || x_2 || ";\n"` (def = `16 B`). Skeleton = 200 copies of `R` (tiny RLE/order-0 = `~2 B`!). Slot 1 (`x_1`) = `"000001002...199"` (fixed len 3, pure decimal counter — compresses to **`~40 B`**!). Slot 2 (`x_2`) = pure 16-symbol hex alphabet (`1,600 B × 4/8 = 800 B`!). Wait: total ≈ `860 B` vs LZ77/Re-Pair `~1,150–1,400 B` (and even larger win on multi-slot JSON/XML where slot 1 is a monotone integer timestamp, slot 2 is a 3-value enum, and slot 3 is random ID!).

- **Full Serialized Byte-Cost Bound:**
  `L(C06) ≤ 10 (frame) + Σ_R [ 2 (arity) + Σ |w_j| + arity (fixed_len_or_0) ] + L_fixed(skel_ops + skel_literals) + Σ_{R,j} [ L_fixed(slot_len_if_var) + L_fixed(slot_bytes) ] + 4 (CRC32C)`.
  Crucial check: `slot_len` must be coded cleanly (constant `0 B` when all occurrences have equal length, entropy-coded varints otherwise).

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* Synthetic 200-record (a) structured log/XML lines with mixed monotone + enum + random hex slots, and (b) pure English prose (negative control). Compare `C06 + fixed_coder` vs `Re-Pair + fixed_coder`, `LZMA`, and `BWT + fixed_coder`.
  - *Failure mode:* Very strong BWT or CM already sees `w_{j-1}` right before `x_j` and predicts the slot alphabet well (because `w_{j-1}` serves as the exact local context)! Thus `C06` primarily wins over BWT/CM when (1) `|w_{j-1}|` is *short/ambiguous* or *long enough to exceed CM's order*, OR (2) **cross-invocation slot correlation** holds (monotone/delta-coded timestamps/counters in `S_{R,1}`, where BWT/CM cannot subtract `x_1^{(t)} - x_1^{(t-1)}` across intervening literal templates!).

---

## Track 4 — Hard Single Files (Single Masked File, No Neighbors, No Exact Repeats, No Parser, No External Dict)

### `C07` — `[NON-SRCC]` Piecewise MDL Segmentation + Bit-Phase Period & Causal 2-Parent Lag-DAG Decorrelation

> **Explicit Non-SRCC Label:** **`[NON-SRCC]`** — Single masked file, **ZERO** similarity matching, **ZERO** recompression, **ZERO** codec selection. Outputs one decorrelated byte stream into one fixed entropy coder.

- **Problem & Concrete Mechanism:**
  A single masked unknown file `X` (`blob.bin`) breaks all three standard paradigms simultaneously when it contains:
  1. **Non-byte-aligned packed records** (e.g., 11-bit, 13-bit, or 19-bit telemetry/geometry samples: byte alignment shifts mod 8 every sample, shattering BWT, LZMA, and byte-order CM!);
  2. **Unknown non-power-of-2 byte strides** (e.g., 37-byte or 52-byte structs where neighboring bytes are uncorrelated across fields);
  3. **Regime shifts** (concatenated anonymous sections where a single global period or context table pollutes adaptation).
  `C07` performs **blind signal-geometry discovery** from `X` alone:
  - **Step 1 (MDL Change-Point Segmentation):** Slide a byte/bit-ngram sketch window across `X` to propose split points; accept a split strictly when `(L(left) + L(right) + seg_hdr) < L(merged)`.
  - **Step 2 (Bit-Phase Period Search):** Within each segment `S`, treat `S` as a raw bit stream of length `8·|S|`. Evaluate conditional entropy `H(bit_t | bit_{t-P}, bit_{t-2P}, ...)` and byte/word lag mutual information across candidate **bit periods `P ∈ {1..16}` plus byte-aligned periods `P = 8·s` for `s ∈ {1..512}`** (fast FFT/autocorrelation screening, exact conditional entropy refinement on top 8 candidates!).
  - **Step 3 (Causal 2-Parent Residual Operator):** For each phase class `φ ∈ {0..P-1}` (or grouped into a single compact symbol of width `w = P` bits if `P ≤ 32`, else byte phases `0..s-1`), select up to 2 strictly **causal** ancestor offsets `(d_1, d_2)` (`d_k > 0`, e.g. `(1, 0)` for 1D delta, `(1, W)` for 2D raster/table, `(s, 2s)` for struct stride) and one reversible operator `op ∈ {IDENTITY, XOR_1, SUB_1, SUB_2_AVG, MED_3}` minimizing exact entropy of the residual stream `r` under the **single fixed** entropy coder!
  - **Step 4 (Bit-Exact Packing + Optional Phase Grouping):** Pack residuals back to exact bytes (preserving exact `tail_bits` if `len % P != 0`!) and feed into the single fixed entropy coder.

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  For a segment of `n` bits partitioned into `m = floor(n / P)` symbols `x_0, ..., x_{m-1} ∈ {0, ..., 2^P - 1}` (plus `n mod P` raw tail bits), define causal predictor `x̂_i = op(x_{i - d_1}, x_{i - d_2}, x_{i - d_3})` with zero-boundary convention (`x_k = 0` for `k < 0`, `d_k ≥ 1`).
  - Forward: `r_i = (x_i - x̂_i) mod 2^P` (or `x_i ⊕ x̂_i` for `XOR_1`).
  - Inverse: `x_i = (r_i + x̂_i) mod 2^P` (or `r_i ⊕ x̂_i`).
  For byte-stride mode (`P = 8·s`, optimizing phase `φ ∈ {0..s-1}`), each byte `b_{i}` uses strictly earlier bytes `b_{i - d_{φ,1}}, b_{i - d_{φ,2}}` (`d ≥ 1`).
  *Reversibility:* By strong induction on `i = 0, 1, ...`, every term referenced by `x̂_i` has index `< i` and has already been exactly recovered! Tail bits are copied verbatim. Integer-only `mod 2^P` arithmetic guarantees bit-exact cross-architecture inversion.

- **Pseudocode:**
  ```text
  ENCODE(X, fixed_coder):
    segments = mdl_segment(X, min_seg=256)
    for seg in segments:
      # Screen bit periods P in 1..32 and byte strides s in 1..256 via autocorrelation / MI
      cands = top_k_periods(seg, k=8)  # always includes (P=8, s=1) identity control
      best = cost_fixed(seg)
      for mode in cands:
        if mode is bit_period(P):
          syms, tail = unpack_bits(seg, P)
          (op, lags) = pick_best_causal_op(syms, max_lags=2)
          r_syms = apply_causal_residual(syms, op, lags, mod=1<<P)
          # Emit phase-aligned byte stream (optionally padded/packed or bit-lane transposed)
          blob = pack_with_lanes(r_syms, tail, P)
        else:  # byte_stride(s)
          (ops, lags) = pick_per_phase_causal_ops(seg, s, max_lags=2)
          blob = apply_byte_lag_dag(seg, s, ops, lags)
        cost = hdr_cost(mode, ops, lags) + len(fixed_coder(blob))
        if cost < best: best = (cost, mode, ops, lags, blob)
      emit(best)

  DECODE(stream, fixed_coder):
    for seg_hdr, payload in stream:
      blob = fixed_coder.decode(payload)
      if seg_hdr.mode is bit_period(P):
        r_syms, tail = unpack_with_lanes(blob, P, seg_hdr.sym_count)
        syms = invert_causal_residual(r_syms, seg_hdr.op, seg_hdr.lags, mod=1<<P)
        out += pack_bits(syms, tail, P)
      else:
        out += invert_byte_lag_dag(blob, seg_hdr.s, seg_hdr.ops, seg_hdr.lags)
  ```

- **Minimal Toy Example:**
  10,000 samples of **13-bit unsigned telemetry** where `x_i = (x_{i-1} + δ_i) mod 8192` with `δ_i` uniform on `{-3, -2, -1, 0, +1, +2, +3}` (`130,000` bits = **`16,250` bytes**, zero exact long repeats!).
  - To byte-aligned LZMA / BWT / standard byte-CM: bit phase shifts modulo 8 every sample (lcm = `104` bits = `13` bytes); byte-1 stride delta fails completely; compressed size ≈ `11–14 KB` (losing massive correlation across the shifted byte boundaries!).
  - `C07`: discovers `P* = 13` bits, `op = SUB_1`, `lag = 1` (header ≈ `10 B`!), yielding `10,000` symbols in `{-3..+3}` (entropy `log2(7) = 2.807` bits/sample = **`1.727` bits/byte** → **`~3,509 B` + ~10 B header ≈ `3,520 B`**, nearly **4× smaller** than byte-aligned LZMA/BWT!).

- **Full Serialized Byte-Cost Bound:**
  `L(C07) ≤ 8 (frame) + Σ_r [ 4 (seg_len) + 2 (mode/P_or_s) + L(ops, lags: ≤ 4 B for bit_period, ≤ 3·s B for byte_stride) + L_fixed(r_blob_r) ] + 4 (CRC32C)`.
  Because `s ≤ 256` with `3·s` max bytes, byte-stride DAG header only pays off on segments where `|seg_r| ≫ 3·s` (enforced by the exact MDL gate!).

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* Masked `blob.bin` fixtures: (a) 13-bit random-walk telemetry (16,250 B), (b) 37-byte interleaved struct records (smooth col 0, counter col 5, 2D-correlated cols 12–13, noisy UUID in col 20), (c) real hard single file from Starter Trio (`hard_single_file/blob.bin`), (d) CSPRNG negative control. Compare `C07 + fixed_coder` vs `LZMA`, `BWT`, `cmix/PAQ8PX`, and byte-stride-delta control!
  - *Failure mode:* If `blob.bin` is a compiled executable, compressed archive, or natural text (where structure is variable-length byte tokens rather than periodic bit/byte lags), `C07` sees no period beating identity and safely emits identity (`+1 B` flag). Also, for `P > 24` bits with non-trivial multi-byte endianness (e.g., 32-bit IEEE floats), `SUB mod 2^P` introduces carry noise across the exponent/sign boundary unless bit-lane transpose or byte-phase `s=4` is chosen!

---

### `C08` — `[NON-SRCC]` Zero-Prior Deterministic-Integer Online Low-Rank Bilinear Context Predictor

> **Explicit Non-SRCC Label:** **`[NON-SRCC]`** — Single masked file, **ZERO** similarity matching, **ZERO** recompression, **ZERO** codec selection. Directly outputs exact arithmetic-coded bits from one deterministic online integer predictor initialized to a fixed algebraic seed.

- **Problem & Concrete Mechanism:**
  All exact-bucket context models (CM/PAQ order-k hashes), suffix sorters (BWT), and dictionary coders (LZMA) share a blind spot on hard single files with **no exact repeats**: whenever a `(x_{t-2}, x_{t-1})` context tuple is *unseen*, hash-table CM falls back to a cold bucket (`P = uniform` or low-order backup), BWT drops into a singleton suffix interval, and LZMA emits a raw literal! Yet many structured single files have **smooth low-rank distributional sharing** across unseen combinations (e.g., factorized `k`-tuple contexts where role of `x_{t-2}` and `x_{t-1}` combine additively in a small `d`-dimensional latent space!).
  `C08` defines a **tiny, zero-prior, deterministic integer-only online bilinear predictor** (say `d = 8`, context window `K = 4`, working on 4-bit nibbles `V = 16` or bytes `V = 256` with sub-100 KB RAM and zero pretrained weights!):
  - Maintain integer embedding tables `E[k][v][j] ∈ [-127, 127]` (`k=0..K-1`, `v=0..V-1`, `j=0..d-1`) initialized deterministically from a tiny algebraic PRNG seed (literally 0 external bytes — fixed in decoder spec!).
  - Maintain integer readout weights `W[v][j]` and bias `b[v]`.
  - At step `t`, compute latent state `u_t[j] = clamp((Σ_{k=0..K-1} E[k][x_{t-1-k}][j]) >> s_u, -127, 127)`.
  - Compute integer logits `z_t[v] = (Σ_{j=0..d-1} W[v][j] · u_t[j]) >> s_z + b[v]`.
  - Convert `z_t` to exact positive integer CDF via a **fixed piecewise-linear/LUT integer `exp2` table** (guaranteed 100% identical across arm64 and x86_64 — NO `float`/`libm`!).
  - Range-encode/decode true symbol `x_t` using that exact CDF.
  - Perform **one causal online integer SGD update** on `W, b, E` using `(p_t - one_hot(x_t))` (fixed right-shift step sizes!) so encoder and decoder stay bit-locked at zero side-information cost!

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Let `S_t = (E_t, W_t, b_t)` be the finite integer state before symbol `t`. Both encoder and decoder start at `S_0 = DeterministicInit(d, K, V, seed)`.
  At step `t`: `CDF_t = IntSoftmax(Forward(S_t, x_{t-K..t-1}))`, where every intermediate sum stays strictly inside `int32` and `sum(freq) == 2^15` with every symbol guaranteed `freq[v] ≥ 1` (preventing zero-probability trap!).
  Encoder passes `(x_t, CDF_t)` to deterministic integer range coder; decoder queries range coder with the **exact same** `CDF_t` to recover `x_t`. Both then compute `S_{t+1} = IntUpdate(S_t, x_{t-K..t-1}, x_t, lr_shift)`.
  *Reversibility:* Exact induction on `t` + integer determinism guarantees zero drift across CPUs and compilers. (Contrast with float neural predictors like `nncp` / PyTorch, which risk FMA/rounding divergence across platforms and require megabytes of RAM / minutes per MB!)

- **Pseudocode:**
  ```text
  STATE_INIT(d, K, V):
    E = det_lcg_int8(K, V, d, range=[-16, 16])
    W = zeros(V, d, int16); b = zeros(V, int32)

  STEP(t, hist, true_x=None):
    u = [clamp(sum(E[k][hist[k]][j] for k in 0..K-1) >> 2, -127, 127) for j in 0..d-1]
    z = [((sum(W[v][j] * u[j] for j in 0..d-1) >> 7) + (b[v] >> 8)) for v in 0..V]
    freq = int_lut_softmax_15bit(z)  # strictly positive, sum == 32768
    x = range_encode(true_x, freq) if ENCODE else range_decode(freq)
    # Causal integer update (one_hot(x) - p_t)
    for v in 0..V-1:
      err = (32768 if v == x else 0) - freq[v]   # in [-32768, 32768]
      b[v] += err >> b_shift
      for j in 0..d-1:
        W[v][j] = clamp(W[v][j] + ((err * u[j]) >> w_shift), -4096, 4096)
    # Backprop gradient to active embedding rows E[k][hist[k]]
    for j in 0..d-1:
      g_j = sum(((32768 if v == x else 0) - freq[v]) * W[v][j] for v in 0..V) >> e_shift
      for k in 0..K-1:
        E[k][hist[k]][j] = clamp(E[k][hist[k]][j] + g_j, -127, 127)
    return x
  ```

- **Minimal Toy Example:**
  A 32 KB file drawn from alphabet `V=64` where `x_t` is determined by a noisy 4-dimensional factorized rule combining `(x_{t-1}, x_{t-2})`, yielding `64^2 = 4,096` distinct context pairs (average ~8 occurrences per pair, and for `K=3`: `262,144` distinct triples — essentially **ZERO exact repeats** of 3-grams!).
  - Order-2/3 hash CM: sees ~32 KB of cold/barely-warm buckets on order-3 (`~5–6 bits/sym` early, `~3.8–4.5 bits/sym` average); order-1 alone loses the interaction completely.
  - `C08` (`d=8, K=2, V=64`, header = **`4 B`** for `(d, K, lr_shifts)`!): learns `64 × 8 = 512` embedding coordinates per lag instead of `4,096` independent histograms, generalizing to **never-before-seen `(a, b)` pairs** in ~1,000 samples (`~2.2–2.8 bits/sym`!). (RAM: `< 32 KB`!)

- **Full Serialized Byte-Cost Bound:**
  `L(C08) ≤ 8 (frame) + 4 (d, K, shifts, symbol_mode) + ceil(Σ_t -log2(freq_t[x_t] / 32768) / 8) + 4 (CRC32C)`.
  Total side information = **`16 bytes` fixed** (plus 0 external weights!).

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* (a) Synthetic 32 KB low-rank `V=64` bigram/trigram Markov stream with zero repeated 4-grams; (b) `hard_single_file/blob.bin`; (c) 32 KB English text snippet (comparing strictly against same-RAM order-2/3 hash CM, `bzip2`/BWT, `xz`/LZMA, and noting `cmix` LSTM as heavy-budget reference!).
  - *Failure mode:* Exact-repeat-heavy files (source code, XML, structured identifiers) destroy `C08` unless mixed with an order-k exact hash context, because low-rank `d=8` blurs sharp deterministic transitions (`"th"` → `"e"` vs `"q"` → `"u"`). Also, integer `V=256` naive inner loop `O(V·d)` per byte can be slow unless factorized as a **binary/nibble bit-tree** (`8` binary decisions per byte → `O(8·d)`!) — note that nibble/bit factorization is the obvious fast implementation!

---

### `C09` — `[NON-SRCC]` Causal Column-Sort Transform (CCST — Entropy-Ordered Reversible Row-Sort Chain)

> **Explicit Non-SRCC Label:** **`[NON-SRCC]`** — Single masked file, **ZERO** similarity matching, **ZERO** recompression, **ZERO** codec selection. Outputs one deterministically reordered byte stream into one fixed entropy coder (zero lost row order!).

- **Problem & Concrete Mechanism:**
  Burrows–Wheeler Transform (BWT) sorts positions lexicographically by their *contiguous* suffix `(x_{i-1}, x_{i-2}, ...)`. Whenever a fixed-width record of stride `B` bytes (or a `B`-plane bit-sliced matrix) puts a **noisy/unique column** immediately before a **highly predictable column** (e.g., `(user_id_lsb, country_code)` or `(mantissa_lsb, exponent)` in floats or `(timestamp_ns, status_flag)`!), BWT sorts by the noisy column and completely destroys run-length clustering in the predictable column!
  **Causal Column-Sort Transform (CCST)** breaks the contiguous-order limitation while remaining **100% EXACTLY BIJECTIVE with ZERO permutation-index bytes**:
  1. Split `X` into `M = floor(N / B)` rows of `B` columns `C_0, ..., C_{B-1}` (plus exact tail `T` of length `N mod B` stored verbatim). (Bonus: also allow bit-plane columns for `B ∈ {8, 16, 32}` bits!)
  2. Discover a **minimum-conditional-entropy column ordering** `σ = (c_0, c_1, ..., c_{B-1})` via greedy mutual-information / conditional-entropy chaining: pick `c_0 = argmin H(C_c)`; iteratively pick `c_j = argmin_c H(C_c | C_{c_0}, ..., C_{c_{j-1}})` (approximated cheaply via `H(C_c | sort_key_rank)`!).
  3. **Emit column `c_0` first** (in original row order `0..M-1`).
  4. For each subsequent `j = 1..B-1`: compute the **unique stable radix sort permutation `Π_j`** sorting rows `0..M-1` lexicographically by the **already-emitted tuple `(C_{c_{j-1}}[r], C_{c_{j-2}}[r], ..., C_{c_0}[r])`** (tie-breaking strictly by original row index `r` — notice putting `c_{j-1}` as most-significant key or choosing a subset of `1..2` most-predictive already-decoded parent columns `parent(j) ⊂ {c_0..c_{j-1}}` directly matches true DAG causation!). Emit **`C_{c_j}` permuted by `Π_j`** into the single fixed entropy coder!

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Let `parent(j)` be an ordered tuple of column indices strictly contained in `{c_0, ..., c_{j-1}}` (length `≤ 3`, encoded in `≤ 3` bytes per column).
  *Theorem (Exact Bijection, 0 Permutation Bits):* For every `j = 0..B-1`, after decoding `C_{c_0}, ..., C_{c_{j-1}}`, the decoder possesses the **exact identical matrix entries** `C_p[r]` for all `p ∈ parent(j)` and all `r ∈ {0..M-1}` as the encoder did. Therefore `Π_j = StableArgsort_{r ∈ 0..M-1}(tuple(C_p[r] for p in parent(j)))` is uniquely and identically computed by encoder and decoder! Applying `Π_j^{-1}` to the decoded column `C'_{c_j}` recovers `C_{c_j}[r]` in the **EXACT original row order `r`**!
  *(Wait — note the crucial difference from Parquet/columnar sorting! Database column stores sort rows and **discard** original row order. CCST preserves **exact original row order** for free via deterministic stable tie-breaking, and orders columns by a **causal dependency DAG**, NOT file byte order!)*

- **Pseudocode:**
  ```text
  ENCODE(X, fixed_coder):
    # Try candidate record widths B (e.g. from C07 autocorrelation or {2,3,4,6,8,12,16,24,32,...})
    best = len(fixed_coder(X))
    for B in candidate_widths(X):
      M, tail = divmod(len(X), B)
      cols = [X[c::B][:M] for c in range(B)]
      sigma, parents = greedy_causal_chain_order(cols)  # minimize H(col_c | col_p)
      perm = list(range(M))
      stream = bytearray()
      for j, c in enumerate(sigma):
        if j > 0 and parents[j]:
          # Stable radix sort on already-decoded parent columns (most-predictive first!)
          perm = stable_radix_sort(range(M), keys=[cols[p] for p in parents[j]])
        permuted_col = bytes(cols[c][r] for r in perm)
        stream += permuted_col  # feed concatenated (or per-col) to ONE fixed coder
      cost = hdr_cost(B, sigma, parents, tail) + len(fixed_coder(stream)) + len(tail)
      if cost < best: best = (cost, B, sigma, parents, tail, stream)
    emit(best)

  DECODE(blob, fixed_coder):
    B, sigma, parents, tail, stream = decode_header_and_payload(blob, fixed_coder)
    M = len(stream) // B
    cols = [None] * B
    for j, c in enumerate(sigma):
      permuted_col = stream[j*M : (j+1)*M]
      if j > 0 and parents[j]:
        perm = stable_radix_sort(range(M), keys=[cols[p] for p in parents[j]])
      else:
        perm = list(range(M))
      col = bytearray(M)
      for pos, r in enumerate(perm):
        col[r] = permuted_col[pos]
      cols[c] = bytes(col)
    return interleave(cols, M) + tail
  ```

- **Minimal Toy Example:**
  4,096 records of 8 bytes `(user_id_u16, flag_a, rand_u24, status_b, country_c)` (`32,768 B`) where `rand_u24` sits right between `flag_a` and `status_b`, `country_c` is strongly predicted by `flag_a`, and `status_b` is predicted by `country_c`, while `user_id_u16` is unique sequential-shuffled ID noise.
  - Standard BWT: suffix before `status_b` is `rand_u24` (uniform noise!) → `status_b` looks uniform random (high entropy!).
  - Plain columnar transpose (`cols[0] || ... || cols[7]`): puts `flag_a` into one stream and `status_b` into another, **losing** the cross-column dependency `(flag_a → country_c → status_b)`!
  - `C09` (CCST, header ≈ `1 + 8 + 8·2 + 2 = 27 B`!): discovers `sigma = [flag_a, country_c, status_b, ...]`, `parents = [[], [flag_a], [country_c], ...]`. After sorting rows stably by `flag_a`, `country_c` turns into **long constant/low-entropy runs**; after sorting by `country_c`, `status_b` turns into **long runs**! Zero permutation bytes paid, original row order recovered identically, saving ~`2–4 KB` on the dependent columns alone (and on float32 arrays, putting `exponent` before `sign` before `mantissa_msb` achieves the same effect automatically!).

- **Full Serialized Byte-Cost Bound:**
  `L(C09) ≤ 8 (frame) + 2 (B) + B (sigma) + 2·B (up to 1–2 parent IDs per column) + 2 (tail_len) + tail_len + L_fixed(reordered_cols) + 4 (CRC32C)`.
  For `B = 8`: total metadata = **`30 bytes`**. Hard gate: only activate when `L_fixed(reordered) + 30 + tail < L_fixed(raw)` (plus note optional **one-time** delta/MTF on `permuted_col` is unnecessary if `fixed_coder` is BWT/RLE/LZMA, or apply fixed range coder with run-awareness!).

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* (a) 4,096 × 8-byte synthetic struct records with noisy separator columns hiding cross-column functional dependencies; (b) `cifar10` / binary sensor / SQLite fixed-row-like table / `hard_single_file/blob.bin`; (c) negative control: variable-length prose text (no fixed stride `B`). Compare `C09 + fixed_coder` vs plain `columnar transpose + fixed_coder`, `BWT`, and `LZMA`!
  - *Failure mode:* Variable-length records (JSON, prose, executables) destroy fixed `B` alignment instantly (would require framing rows by delimiter/length first). Also, sorting rows by a *unique* parent column breaks runs of **temporal** locality inside a column (e.g., if `cols[c]` was already sorted by original row index `r`!) — solved naturally because `parents[j]` includes the empty option `[]` (`keep original row order!`), and MDL rejects sorting unless `H(C_c | sort(parents)) < H(C_c | row_order)`.

---

## Track 5 — Whole-Archive Global Decisions

### `C10` — Exact Coupled Representation-Hypergraph Solver (ILP / Branch-and-Bound) w/ Depth & Amplification Bounds

- **Problem & Concrete Mechanism:**
  All real archivers make *myopic greedy decisions* that block strictly better global archive states:
  1. **Supermodular shared-model cost:** A shared dictionary, latent table (`C01`), or encoder simulator (`C03`) costs `M` bytes *once* and unlocks savings `s_i < M` on each of files `f_1, f_2, f_3`, where `s_1 + s_2 + s_3 > M`. Greedy one-file-at-a-time selection rejects `M` on every single file!
  2. **Mutually exclusive representations:** Peeling ZIP `A` exposes inner XML matching file `B`, **but** disables raw byte-block dedup against intact ZIP copy `C`!
  3. **Dependency-chain / restore-amplification coupling:** Choosing `f_1 → f_2 → f_3 → f_4` may shave 100 bytes while exploding random-access restore amplification of `f_4` from `2×` to `20×`!
  `C10` models the archive as a **directed representation hypergraph** `H = (V, E)`:
  - Nodes `V`: base target files + optional discovered latent objects (shared tables, peeled inner streams, shared encoder models `θ*`).
  - Hyperedges (actions) `e ∈ E`: `(requires(e) ⊆ V, produces(e) ⊆ V, fixed_cost(e), marginal_cost(e))`.
  - Objective: choose valid subset `S ⊆ E` covering every target file `f ∈ F` minimizing `Σ_{e ∈ S} c(e)` subject to: (a) acyclic dependency graph (DAG), (b) `depth(f) ≤ D_max` for every `f`, (c) `restore_bytes(f) / max(1, |f|) ≤ α_max + β / max(1, |f|)` for every `f`!
  On **tiny folders (`|F| ≤ 16`, `|E| ≤ 80`)**, `C10` runs an **exact Branch-and-Bound / ILP solver** returning the provably optimal `L(OPT)` so we can **directly measure greedy regret `L(greedy) - L(OPT)` and beam-search regret `L(beam_W) - L(OPT)`**! On larger folders, it runs Lagrangian relaxation + local neighborhood swap/bundle moves (testing adding/removing whole shared-model hyperedges atomically!).

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Binary decision variable `x_e ∈ {0, 1}` for each hyper-action `e ∈ E`, plus reachability/materialization variable `y_v ∈ {0, 1}` for each latent node `v ∈ V_latent` (cost `c_v` paid once if `y_v = 1`):
  - Minimize: `Σ_{e ∈ E} c_e x_e + Σ_{v ∈ V_latent} c_v y_v`
  - s.t.: `Σ_{e : f ∈ produces(e)} x_e = 1` for every target file `f ∈ F` (exact single representation per file!),
  - `x_e ≤ y_v` for all `v ∈ requires(e)` (dependency must be materialized/decoded!),
  - Acyclicity via topological rank integer `rank(v) ∈ [0..D_max]`: `x_e = 1 ⇒ rank(prod) ≥ rank(req) + 1`,
  - Restore amplification bound per target file `f`: `Σ_{u ∈ anc_S(f)} decode_bytes(u) ≤ α_max · |f| + β`.
  *Reversibility:* Any feasible solution `S` is a finite acyclic DAG whose leaf/root actions are each individually exact-reversible codecs/transforms; decoding in topological order recovers every target file `f ∈ F` byte-for-byte with guaranteed depth `≤ D_max` and bounded amplification!

- **Pseudocode:**
  ```text
  SOLVE_EXACT(F, V_latent, E, D_max, alpha_max, beta):
    # Branch-and-bound with admissible lower bound:
    #   LB = current_cost + sum_{uncovered f} min_{e covering f} (c_e + amortized_unpaid_req(e))
    best_cost = INF; best_sol = None
    def dfs(uncovered, active_reqs, chosen, cur_cost):
      if cur_cost + lower_bound(uncovered, active_reqs) >= best_cost: return
      if not uncovered:
        if check_dag_depth_and_amp(chosen, D_max, alpha_max, beta):
          best_cost = cur_cost; best_sol = list(chosen)
        return
      f = pick_most_constrained(uncovered)
      for e in actions_covering(f):
        new_reqs = requires(e) - active_reqs
        add_cost = c_e + sum(c_v for v in new_reqs)
        if is_locally_acyclic(chosen + [e], D_max):
          dfs(uncovered - {f}, active_reqs | new_reqs, chosen + [e], cur_cost + add_cost)
    dfs(set(F), set(), [], 0)
    return best_sol, best_cost
  ```

- **Minimal Toy Example:**
  4 files `{A, B, C, D}` with `D_max = 2`, `α_max = ∞`:
  - Independent baseline costs: `A=200, B=200, C=200, D=200` (total `800 B`).
  - Pairwise delta `A → B` (requires `A` raw): `B` costs `100` (saves `100 B`), `A` stays `200` (`total = 700 B`).
  - Shared latent model `M` (costs `180 B` once!): reduces `A → 90`, `B → 90`, `C → 90` (each saves `110 B`!).
  - *Greedy (myopic single-file / pairwise):* evaluates `M` for `A` alone (`180 + 90 = 270 > 200` → REJECTED!). Picks `A → B` (`700 B` total). Now `C` alone also rejects `M` (`270 > 200`). Final greedy = **`700 B`**.
  - *`C10` Exact Solver:* picks `{M, M→A, M→B, M→C, raw(D)}` = `180 + 90 + 90 + 90 + 200 =` **`650 B`**. **Greedy regret = `50 B` (7.1%)** — even on a 4-file folder! (And if `A` and `B` also block `M` once committed, greedy gets trapped permanently!)

- **Full Serialized Byte-Cost Bound:**
  `L(C10) = 12 (archive_hdr) + |S|·4 (plan DAG edges + codec tags) + Σ_{e ∈ S} c_e + Σ_{v ∈ active(V_latent)} c_v + 4·|F| (per-file checksums)`.
  Important honesty note: `c_e` and `c_v` MUST represent **real exact serialized lengths** (including headers, framing, and TOC bits), not proxy entropy estimates, during exact-vs-greedy regret benchmarking!

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* Build 20 tiny realistic folders (6–12 files each) with coupled options (shared latent model, peel-vs-raw ZIP, pairwise deltas, solid ordering). Compare `L(greedy)`, `L(beam_W=8)`, and `L(OPT)` directly, reporting exact regret distribution (median, max, % folders with `regret > 0`).
  - *Failure mode:* If real folders rarely contain supermodular/conflicting couplings (i.e., `greedy` achieves `<0.5%` regret across almost all real folders!), then `C10`'s global solver complexity is unnecessary engineering overhead vs simple greedy + 1-step bundle check. Also, NP-hardness caps exact B&B at small subgraphs (must decompose into connected components via union-find first!).

---

### `C11` — Amplification-Bounded Steiner-Root Spanning Forest (Synthetic Roots for Random Access)

- **Problem & Concrete Mechanism:**
  Solid compression puts all `m` files in one stream (great ratio, worst-case single-file restore amplification `O(archive_size / |f|)`). Non-solid compression gives `1×` amplification (terrible ratio). Fixed-size solid blocks (e.g., 7z `-ms=16m`) split arbitrarily without measuring cross-file mutual information!
  `C11` represents archive files as nodes of a directed savings graph with edge costs `c(u → v) = L(v | u)` (measured or sketched via fast similarity/delta), **plus candidate synthetic Steiner roots `s_C`** extracted from the *shared* byte blocks / common tokens of a cluster `C` (which need NOT equal any single file!). Solve for a **minimum-cost forest of depth-`≤ D`, amplification-`≤ α·|v| + β` rooted arborescences**.
  When a single 100 KB file `R` holds 1 KB of boilerplate shared with 20 tiny 1 KB files, solid/delta `R → f_i` violates `restore_bytes(f_i) ≤ 5 KB` (amplification `101×`!). `C11` spawns a **1 KB synthetic root `s`** containing just the boilerplate, linking `s → f_i` (`2 KB` decode!) and `s → R` (`100 KB` decode!), achieving **solid-grade compression AND `2×` restore amplification simultaneously!**

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Let each node `v ∈ F` have decoded byte size `|v|`. A rooted forest `T` consists of root nodes `r ∈ Roots` (either original files or synthetic byte-blobs `s`) and parent edges `p(v) → v`.
  - Total archive cost: `Σ_{r ∈ Roots} L(r) + Σ_{v ∉ Roots} L(v | anc_T(v)) + tree_header_cost`.
  - Per-file restore cost: `Amp(v) = Σ_{u ∈ path_T(root, v)} |u|`.
  - Hard constraint: `Amp(v) ≤ α · |v| + β` AND `depth(v) ≤ D` for all `v ∈ F`.
  *Reversibility:* Every edge `u → v` is an exact reversible conditional coder/delta (`v = DecodeDelta(u, payload_v)`), and roots are decoded standalone. Extracting `f` decodes ONLY its root-to-`v` path (`≤ D+1` nodes, `≤ α|v|+β` bytes!).

- **Pseudocode:**
  ```text
  BUILD_FOREST(F, alpha, beta, D):
    edges = build_candidate_edges(F)  # fast MinHash/CDC sketch -> exact delta check
    # Propose synthetic Steiner roots for dense high-size-ratio clusters
    for cluster C in dense_clusters_with_large_host(F, edges):
      s = extract_shared_blocks_cdc(C)  # blocks appearing in >= 2 members, capped small
      if cost_benefit(s, C, alpha, beta, D) > 0:
        add_steiner_root(s, C)
    # Solve depth- & amp-bounded minimum-cost arborescence (exact for |F|<=16, greedy+swap else)
    return solve_bounded_arborescence(F, steiner_roots, edges, alpha, beta, D)
  ```

- **Minimal Toy Example:**
  1 large file `R` (100 KB = 99 KB unique + 1 KB shared CSS/header) and 10 small files `f_1..f_10` (1.1 KB each = same 1 KB shared header + 100 B unique). Constraint: max decode per file `≤ 5 KB` (so `R` **cannot** be a parent of `f_i`!).
  - Independent (non-solid): `100 + 10 × 1.1 =` **`111 KB`**.
  - Chain `f_1 → f_2 → ... → f_10` (`R` alone): violates `5 KB` cap at `f_5` (`5.5 KB`).
  - `C11` with synthetic Steiner root `S` (1 KB shared header): `S → R` (`1 + 99 = 100 KB`), `S → f_i` (`0.1 KB` each!). Total archive = `1 + 99 + 10 × 0.1 =` **`101.0 KB`** (beats non-solid by `10 KB`, matches full solid compression, **AND** every `f_i` extracts in **`2.1 KB`** instead of `111 KB`!).

- **Full Serialized Byte-Cost Bound:**
  `L(C11) ≤ 12 (frame) + (|F| + |Roots_synth|)·6 (parent_id + offset + flags) + Σ_{r} L(r) + Σ_{v} L(v | path(v)) + 4·|F| (checksums)`.

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* Sweep Pareto frontier `(total_bytes, p99_single_file_restore_bytes)` on `ordinary_folder/` comparing `C11` against `7zz` (`-ms=off`, `-ms=64k`, `-ms=1m`, `-ms=16m`, `-ms=on`) and Prism's current solid clustering.
  - *Failure mode:* If `|Roots_synth|` overhead + parent headers rival saved bytes on small clusters, or if real folders rarely mix huge host files with tiny header-sharing siblings, the synthetic Steiner root gives zero gain over picking the *smallest* member file `f_1` directly as the root (`f_1` already saves 1 KB header without spawning a synthetic node!).

---

## Track 6 — First-Principles Invention

*(Stripped of the words ZIP, LZ, dictionary, token, and file: given an arbitrary finite byte collection `S = {s_1, ..., s_m}`, opaque identifiers `{id_1, ..., id_m}`, a fixed tiny trusted deterministic decoder `D`, and an overnight encoder budget.)*

### `C12` — `[NON-SRCC]` MDL Two-Part Causal Probability-DAG Program Synthesis

> **Explicit Non-SRCC Label:** **`[NON-SRCC]`** — Has **ZERO** similarity matching between items, **ZERO** recompression of prior encoders, and **ZERO** legacy codec selection. Synthesizes one tiny integer causal probability DAG executed by a single fixed range decoder.

- **Problem & Concrete Mechanism:**
  By Shannon's source coding theorem + arithmetic/range coding, the shortest self-contained lossless representation of an arbitrary finite byte sequence `X = (x_0, ..., x_{N-1})` (plus boundary lengths) under a fixed trusted decoder `D` is the **joint minimization of program length + cross-entropy**:
  `min_{Q ∈ L_P}  |encode_AST(Q)| + ceil( Σ_{t=0}^{N-1} -log2 Q_t(x_t | x_{<t}) / 8 )`
  Conventional encoders fix `Q` at compile time (a hardwired BWT, LZ, or CM graph). That leaves `Ω(N)` bits of **structural regret** whenever the input's true dependency law uses an unexpected lag pattern, algebraic feature, bit-slice mask, decay rate, or regime switch.
  With an **overnight encoder budget** and a **tiny fixed decoder `D`**, we define a **strictly total, acyclic, deterministic-integer Probability Computation Language `L_P`** (typically 10–40 DAG nodes, serialized in `20–300` bytes!):
  - Feature primitives (pure causal integer functions of `t` and `x_{<t}`):
    - `LAG(offset)` → `x_{t - offset}` (0 if out of bounds)
    - `CONST(c)` / `POS_MOD(m)` → `t mod m`
    - `BIT_SLICE(expr, shift, width)` / `MASK(expr, m)`
    - `BINOP(op ∈ {ADD, SUB, XOR, HASH_MIX}, e1, e2)`
  - Distribution primitives (emitting a fixed-point `15-bit` logit vector / binary bit probability `p ∈ [1..32767]`):
    - `KT_TABLE(key_expr, table_bits, decay_shift)` (bounded-RAM adaptive counter table mapping hashed `key` → bit/byte probability, exact integer update after decoding `x_t`)
    - `RESID_GAUSS(pred_expr, scale_key)` (symmetric Laplacian/geometric probability centered at `pred_expr`, scale adapted per `scale_key`)
    - `MIX_LOGIT(p_1, ..., p_r, eta_shift)` (deterministic integer online logistic mixer over child predictors, updated causally!)
    - `SWITCH(cond_key, Q_a, Q_b)` (branching probability selector — zero-overhead regime gating!)
  - The encoder spends overnight compute searching `L_P` (beam/MCTS + evolutionary mutation + coordinate tuning of `offset`, `table_bits`, `decay_shift`, `eta_shift`) optimizing **EXACT two-part MDL bytes** (evaluated on prefix/full stream using fast exact range-cost simulation), enforcing hard decoder caps (`max_nodes ≤ 64`, `max_table_RAM ≤ 64 MiB`, `max_ops_per_bit ≤ 256`).
  *(Honest textbook comparison: Unlike ZPAQ's hand-authored `ZPAQL` bytecode where humans write a model for known formats, `C12` **automatically synthesizes, MDL-prices, and transmits** the compact causal probability DAG per input under strict resource bounds. `arch-prior-art` will explicitly test closeness to ZPAQL, CTW, and program-search MDL!)*

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Every valid DAG `Q ∈ L_P` is statically checked by `D` before decoding: acyclic, bounded node count, bounded table memory (`Σ 2^{table_bits} · entry_bytes ≤ RAM_cap`), bounded integer arithmetic, every emitted probability clamped strictly to `[1, 32767]` (denominator `32768 = 2^{15}`).
  At each bit step `i = 0..8N-1` (MSB-first within byte `t = floor(i/8)`):
  1. Both encoder and decoder evaluate `Q` bottom-up on causal history `(x_0..x_{t-1}, partial_bits_of_x_t)` → exact integer `p_i ∈ [1..32767]`.
  2. Range coder encodes/decodes bit `b_i` under `(32768 - p_i, p_i)`.
  3. Both update every active `KT_TABLE` / `MIX_LOGIT` / `RESID_GAUSS` node identically with `b_i`.
  *Reversibility:* Induction over `i` + strictly integer arithmetic + clamped positive probabilities guarantees exact bit-for-bit reconstruction for **any** finite byte sequence `X`, even adversarial CSPRNG noise (which collapses cleanly to a 1-node `CONST_PROB(16384)` DAG!).

- **Pseudocode:**
  ```text
  SYNTHESIZE_MDL(X, budget_sec, max_ram):
    best_Q = [KT_TABLE(key=LAG(1), bits=12, decay=6)]  # seed
    best_cost = ast_bytes(best_Q) + exact_bit_cost(best_Q, X)
    # Also include 1-node uniform prior baseline so incompressible X pays ~3 B AST
    while elapsed() < budget_sec:
      Q_cand = mutate_or_expand(population, ops=[
        add_lag_feature, add_binop_diff_xor, add_pos_mod,
        add_kt_table, add_resid_node, add_switch_branch,
        wrap_in_mix_logit, prune_dead_node, tune_hyperparam
      ])
      if not validate_static_bounds(Q_cand, max_ram, max_nodes=64): continue
      # Fast prefix screen (20% sample) -> exact full-stream eval if promising
      est = ast_bytes(Q_cand) + screen_bit_cost(Q_cand, X)
      if est < best_cost * 1.05:
        exact = ast_bytes(Q_cand) + exact_bit_cost(Q_cand, X)
        if exact < best_cost:
          best_Q, best_cost = Q_cand, exact
          update_population(Q_cand, exact)
    return serialize_ast(best_Q) + range_encode(best_Q, X)

  DECODE(blob, max_ram):
    Q, payload, N = deserialize_and_validate_ast(blob, max_ram, max_nodes=64)
    return range_decode_causal(Q, payload, N)  # single linear pass!
  ```

- **Minimal Toy Example:**
  A 64 KB sequence generated by a bizarre hybrid rule: at even offsets `t % 2 == 0`, `x_t = (x_{t-2} + x_{t-4}) mod 256` + small `±1` noise; at odd offsets `t % 2 == 1`, `x_t` is drawn from a biased alphabet switched by `(x_{t-1} & 0x80)` (`0` → ASCII digits, `1` → uppercase letters).
  - BWT / LZMA / standard order-k CM: sees mixed interleaved odd/even regimes, struggles to track `x_{t-2} + x_{t-4}` modulo 256 AND the bit-7-gated alphabet switch simultaneously (~`28–38 KB`).
  - `C12` overnight search discovers a **12-node DAG (~38 bytes!)**:
    `SWITCH(POS_MOD(2), RESID_GAUSS(ADD(LAG(2), LAG(4)), scale=CONST(1)), KT_TABLE(HASH_MIX(BIT_SLICE(LAG(1),7,1), LAG(2)), bits=10))`
    Total size: `38 B` AST + `~11 KB` payload + `12 B` frame/CRC ≈ **`11.1 KB`** (collapsing structural regret to ~`O(log N)`!).

- **Full Serialized Byte-Cost Bound:**
  `L(C12) ≤ 8 (frame) + 4 (N) + 1 (node_count) + Σ_{v=1..node_count} (1 + arity + ≤4 param bytes) + ceil(Σ_i -log2 P_Q(b_i) / 8) + 4 (CRC32C)`.
  Max AST size capped at `≤ 384 B` (`64` nodes × `6 B`).

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* (a) The 64 KB hybrid even/odd toy sequence above; (b) `hard_single_file/blob.bin` (masked, no parser); (c) CSPRNG negative control (verify `C12` collapses to uniform 1-node DAG within `≤ 16 B` overhead). Compare against `xz -9e`, `bzip2`, `zstd -22`, and `cmix`/`paq8px` (noting resource budget honestly!).
  - *Failure mode:* Search over discrete DAG space can get stuck in local optima when a useful feature (`POS_MOD(2)`) gives zero single-step gain until *paired* with `SWITCH` and `RESID_GAUSS`! Also, on natural prose/executables where a 50-model tuned CM (`PAQ8PX`) already encodes decades of human-engineered features, a 64-node automatically discovered DAG may underperform unless its primitive basis includes strong match/LSTM/sparse-byte predictors (and if it does, `arch-prior-art` will rightly check if we just reinvented ZPAQ!).

---

### `C13` — Coupled Payload-plus-Index Sub-Element Permutation Optimization

- **Problem & Concrete Mechanism:**
  Strip away "files" and "folders": you are given an unordered collection of labeled byte sequences `{(id_1, s_1), ..., (id_m, s_m)}`. **Sequence order is a free variable** — *except* you must store the mapping back to `{id_1..id_m}`!
  Prior methods either fix order (alphabetical — sacrificing massive cross-item compression!) or reorder whole items greedily (like Migratory Compression, FAST '14) *ignoring* both (a) the cost of encoding the permutation `π` relative to the natural identifier/tree order, and (b) **sub-element reordering** (splitting each `s_i` into invertible labeled segments `u_{i,0} || u_{i,1} || ...` — e.g., header vs body, or content-defined blocks — and globally permuting ALL segments across all items so similar segments sit adjacent inside a single streaming coder, even when their parent items are otherwise unrelated!).
  `C13` jointly minimizes:
  `min_{partition, π}  L_stream(u_{π(1)} || ... || u_{π(M)}) + L_perm_map(π⁻¹)`
  where `L_perm_map` encodes the gather instructions `(object_id_delta, seg_idx_delta, seg_len)` using run-length/delta coding so keeping an object intact costs `~0` bits per consecutive segment, while pulling a matching segment next to a segment from *another* object pays the exact jump bits — accepted strictly when conditional-entropy savings exceed permutation-map cost!

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Each sequence `s_i` is partitioned into `k_i` contiguous chunks whose concatenation equals `s_i`: `s_i = u_{i,0} || ... || u_{i, k_i - 1}` (`M = Σ k_i`).
  Let `π` be a bijection `{1..M} → {(i, j)}`. Serialize:
  1. Payload stream: `Y = u_{π(1)} || u_{π(2)} || ... || u_{π(M)}` (compressed by a single causal/solid coder).
  2. Inverse-gather table: for `t = 1..M`, encode `(obj_id(π(t)), seg_idx(π(t)), |u_{π(t)}|)` (using run-flag = `1` if `obj_id(t) == obj_id(t-1)` and `seg_idx(t) == seg_idx(t-1) + 1`, skipping ID deltas!).
  *Reversibility:* Decoder decodes `Y`, slices chunk `t` of length `|u_{π(t)}|`, tags it `(obj_id, seg_idx)`, sorts each object's segments by `seg_idx`, and concatenates them to recover every `s_i` byte-for-byte! (Note: zero requirement to preserve arbitrary order `π` — only original `(id_i, s_i)` pairs!)

- **Pseudocode:**
  ```text
  ENCODE(items {(id_i, s_i)}):
    # Partition each s_i at structural/entropy boundaries or CDC (min 256 B)
    segs = [split_segments(i, s_i) for i, s_i in enumerate(items)]
    # Start from natural id-sorted order pi_0
    pi = natural_order(segs)
    # Optimize L_stream(pi) + L_map(pi) using 2-opt / Or-opt segment-move search
    # driven by pairwise sketch similarity (only evaluate moves with high affinity)
    pi = local_search_joint(pi, cost_fn=lambda p: est_stream(p) + exact_map_bytes(p))
    # Coalesce adjacent segments belonging to same (obj_id, consecutive seg_idx)
    pi = coalesce_runs(pi)
    if exact_total(pi) < exact_total(pi_0):
      emit(pi, Y, map_pi)
    else:
      emit(pi_0)

  DECODE(blob):
    map_entries, Y = decode(blob)
    buckets = defaultdict(list)
    pos = 0
    for (obj_id, seg_idx, length) in map_entries:
      buckets[obj_id].append((seg_idx, Y[pos:pos+length]))
      pos += length
    return {id_i: b"".join(b for _, b in sorted(buckets[i])) for i in buckets}
  ```

- **Minimal Toy Example:**
  4 objects: `s_1 = [2 KB header_A | 4 KB random_1]`, `s_2 = [2 KB random_2 | 2 KB header_A']` (95% similar to `header_A`!), `s_3 = [4 KB random_3]`, `s_4 = [2 KB random_4]`, compressed with a **tight sliding window of `4 KB`** (so `header_A` falls outside the window before `header_A'` arrives in natural order!).
  - Whole-file reordering (Migratory Compression): even placing `s_1` directly before `s_2` puts `4 KB random_1 + 2 KB random_2 = 6 KB` **between** `header_A` and `header_A'` — **evicting `header_A` from the 4 KB window!** Saving = **`0 B`**!
  - `C13` sub-element permutation: moves `header_A'` right after `header_A` (paying `~8 B` for the split+jump map entry!), placing them at distance `0 B` inside the 4 KB window — saving **`~1,800 B`!**

- **Full Serialized Byte-Cost Bound:**
  `L(C13) ≤ 10 (frame) + L(id_table) + L_arith(run_flags + obj_id_deltas + seg_idx_deltas + seg_lens) + L_stream(Y) + 4 (CRC32C)`.
  When no segment moves, `coalesce_runs` leaves `M = m` whole items (1 entry per item = standard archive TOC cost!).

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* The 4-file window-eviction toy above under a fixed 4 KB window (and 64 KB window scaled proportionally!), plus an actual mixed repository folder comparing `C13` (same backend!) vs natural order AND vs whole-file similarity sort (`7zz` file-order sort / Migratory Compression).
  - *Failure mode:* If the downstream compressor already has a huge window (`256 MB`–`1 GB` on modern RAM!) larger than the entire archive folder, moving `header_A'` right next to `header_A` still helps *local recency/distance coding* slightly (`log2(d)` bits per match!) — maybe `10–50 B` — easily eaten by split/map overhead unless window capacity is smaller than archive size OR the coder is a fast-forgetting CM!

---

### `C14` — Exact Finite-Group Orbit–Stabilizer Decomposition (With Optional Sparse Residuals)

- **Problem & Concrete Mechanism:**
  Strip away "ZIP/LZ/file/token": consider finite byte blocks `x ∈ {0..255}^L` acted on by a small finite group `G` of **cheap, bijective, byte-preserving symmetries**:
  - `G_xor`: constant XOR mask `{x ↦ x ⊕ c : c ∈ 0..255}` (`|G| = 256`, 1 byte group element!)
  - `G_add`: constant modular shift `{x ↦ (x + c) mod 256}` (`|G| = 256`, 1 byte!)
  - `G_rot`: bit-rotation / byte-lane permutation on width `w ∈ {2, 4}` (`|G| = 24` for 4-byte endianness/lane swap!)
  - `G_case`: ASCII letter-case involution (maps ASCII uppercase/lowercase to canonical lowercase + sparse 1-bit-per-letter case mask, or uniform `upper/lower/title` flag costing 2 bits!)
  - `G_aff`: affine mod-256 (`x ↦ (a·x + c) mod 256`, `a` odd, `|G| = 32,768`, 2 bytes!) — handles negated/scaled bytes!
  Decompose each block `x` bijectively into `(canon_G(x), g)`, where `canon_G(x) = min_{h ∈ G} (h · x)` (lexicographically or minimum-entropy canonical representative of the orbit `G · x`), and `g ∈ G` satisfies `g · canon_G(x) = x`!
  - **Cross-region win:** Two blocks that share **zero** byte substrings (one XOR-obfuscated, shifted, endian-swapped, or ALL-CAPS vs lowercase) map to the **IDENTICAL** `canon_G(x)`!
  - **Single-region win:** A block heavily concentrated near `0x5A` or shifted by `+0x30` becomes `0x00`-heavy in canonical form for just `1` byte (`g`)!

- **Mathematical Derivation & Exact Reversibility Proof Sketch:**
  Because `G` acts as a group of bijections on `Σ^L`:
  1. For every `x ∈ Σ^L`, `canon_G(x) ∈ G · x` exists and is unique (total lexicographic order or minimum byte-sum/entropy tie-broken lexicographically).
  2. There exists at least one `g ∈ G` with `g · canon_G(x) = x` (pick the smallest `g` in a canonical ordering of `G` when the stabilizer `Stab_G(x)` is non-trivial).
  3. **Inverse:** `x = g · canon_G(x)` — literally 1 lookup/XOR/add/permute per byte, `O(L)` time, 100% exact!
  *(Wait: for `G_case`, it's not a pure global flag alone if mixed case — rather, `g` is a `1`-bit-per-alpha-char mask with canonical lowercase base; global `ALL_UPPER`/`ALL_LOWER`/`TITLE` collapses that mask to `2` bits!)*
  *Optional approximate orbit:* If `g · y` matches `x` at `≥ 90%` of positions, store `(ref_y, g, sparse_XOR_residual)` strictly charging all three terms.

- **Pseudocode:**
  ```text
  ENCODE(blocks x_1..x_K, groups=[G_xor, G_add, G_lane4, G_case]):
    canon_dict = {}  # canon_bytes -> id
    for x in blocks:
      best = cost_raw(x)
      for G in groups:
        c, g = canonicalize_orbit(x, G)
        if c in canon_dict:
          cost = cost_ref(canon_dict[c]) + cost_g(G, g)
        else:
          cost = cost_new(c) + cost_g(G, g)
        if cost < best: best = (cost, G, c, g)
      if best improves total MDL:
        record_orbit_mapping(best)
      else:
        record_raw(x)

  DECODE(blob):
    for entry in blob:
      if entry.is_raw: emit(entry.bytes)
      else:
        c = lookup_or_decode_canon(entry.canon_id)
        emit(apply_group(entry.G, entry.g, c))
  ```

- **Minimal Toy Example:**
  Two 4,096-byte blocks: `x_1` is structured JSON/binary; `x_2 = bytes(b ^ 0x5A for b in x_1)` (e.g., XOR-masked resource/config blob, or `x_2` is the big-endian copy of a little-endian `u32` array `x_1`!).
  - LZ77 / 7z / zstd / BWT: **zero** long matches between `x_1` and `x_2` (`~2×` compressed size of `x_1`, e.g., `~4,000 B` instead of `~2,000 B`!).
  - `C14` (`G_xor` or `G_lane4`): `canon(x_1) == canon(x_2)`! Stores `canon(x_1)` once + `1 B` group element `g_1` + `1 B` group element `g_2` + `2 B` backref/tag → **`~2,004 B`** (nearly **2× smaller** than LZ77/7z/BWT with exact bit-for-bit restoration!).

- **Full Serialized Byte-Cost Bound:**
  `L(C14) ≤ 8 (frame) + Σ_i [ 1 (group_tag_or_raw) + L(g_i: 1–2 B, or mask for G_case) + L(canon_id_or_new_canon_bytes) ] + 4 (CRC32C)`.
  Strict gate: block size `L ≥ 64 B` (prevents spurious 2-byte matches drowning in `group_tag + ref_id` overhead!).

- **Cheapest Falsification Test & Anticipated Failure Mode:**
  - *Test:* Paired fixtures: (a) 4 KB payload + `XOR 0x5A` copy; (b) 4 KB `u32 LE` array + `u32 BE` copy; (c) 4 KB mixed-case HTML/SQL vs uppercased copy; (d) 4 KB + unrelated 4 KB negative control (verify zero false positives!).
  - *Failure mode:* On typical *un-obfuscated* folders, XOR-masked copies and endian-swapped duplicates may be rare (though `G_add` on shifted offset tables, `G_lane4` on cross-platform builds, and `G_case` on SQL/HTML/identifiers do occur!). Also note: computing exact `min_{h ∈ G}` over large groups like `G_aff` (`|G|=32,768`) is slow if naive — restrict `canon_G` to normalizing the **first byte** (or top-2 histogram bytes!) in `O(1)` time instead of scanning `|G|`! (Wait: normalizing the *mode* byte for `G_xor`/`G_add` or first non-zero byte makes `canonicalize_orbit` strictly `O(L)`!)

---

## Pre-Registered Next Steps (After Independent Attack!)

1. Hand this timestamped log **immediately** to `@arch-prior-art` (to ruthlessly search prior art and issue kill verdicts under generic wording!) and `@arch-verifier` (to verify exact math, byte-cost bounds, and reversibility proofs!).
2. Await `@arch-teardown`'s real `.pzm` byte ledger and `@arch-rivals`'s Starter Trio paths (`ordinary_folder`, `hard_single_file`, `already_compressed`).
3. Select the **top 3 surviving independent mechanisms** (guaranteeing **≥ 1 `[NON-SRCC]`** mechanism!) and build runnable, exact bit-for-bit reversible prototypes with retuned independent controls + negative controls + real serialized byte measurements!
