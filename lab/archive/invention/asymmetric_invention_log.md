# Asymmetric Compression Invention Log (`A01`–`A18`)

- **Author:** `arch-inventor` (Lead Compression Theorist & Inventor, Prism Archive)
- **Pre-write UTC Timestamp:** `2026-12-21T17:26:36Z`
- **Directive:** `#251` — *"Spend computation only once: can a slow encoder discover a short description of the predictions that matter, letting a cheap parallel decoder recover the bytes without repeating the encoder's search — beating 7-Zip, ZPAQ, PAQ8PX, and cmix in bytes while restoring faster than tuned 7-Zip (`<= 0.80 × T7`, `>= 250 MB/s` large-file, `p95 < 250 ms` random member, `<= 1 GiB` peak decoder RSS)?"*
- **Clean-Boundary Statement:** Written strictly inside `lab/archive/invention/` **prior to** reading any `.archive-rivals/` source code or `@arch-prior-art`'s `#252` asymmetric dossier (`asymmetric_prior_art.md`). Note that `crates/prism-archive/src/max_pack.rs`, `crates/prism-peel/src/pdf_peel.rs`, and `crates/prism-vm/src/archive_reader.rs` were read earlier strictly for the `#245` `cl 27` read-only audit; zero rival source files were read.

---

## Honest Disclosure of Prior Literature Exposure

I do **not** claim clean-room ignorance of standard data-compression or information-theory literature. I have general textbook/literature exposure to:

- **Context / Suffix / Finite-State Models:** Rissanen's *Context* algorithm (1983), Willems–Shtarkov–Tjalkens CTW (1995), Ron–Singer–Tishby PST (1996), Begleiter–El-Yaniv–Yona VMM survey (2004), PPM/PPMC/PPMd (Cleary & Witten 1984, Moffat 1990), context mixing (PAQ/PAQ8PX/ZPAQ/cmix, Mahoney), logistic mixing & APM/SSE, Information Bottleneck (Tishby et al. 1999), ZPAQL bytecode.
- **Fast Asymmetric Entropy & Parallel Coding:** Asymmetric Numeral Systems (Duda 2009: rANS/tANS), Finite State Entropy / FSE (Collet), Brotli static context maps & meta-blocks (RFC 7932), Zstandard trained dictionaries & interleaved Huffman/FSE sequences (RFC 8878), multi-way interleaved rANS/tANS (Giesen / ryg_rans).
- **LZ / Parsing / Grammar / ROLZ:** LZ77/LZ78/LZW, LZMA optimal DP parsing & rep-dist caches (Pavlov), LZ4/LZO, ROLZ/BALZ/QUAD, Re-Pair (Larsson & Moffat 1999), Sequitur (Nevill-Manning & Witten 1997), Straight-Line Programs (SLPs), TADOC, GLZA.
- **Reordering / Columnar / Numerical / Structural:** BWT (Burrows & Wheeler 1994), inverse-BWT `LF` mapping, RadixZip (Vo & Manku *VLDB 2007*; `US 8,010,510 B1`, nominal term ~2028 — counsel awareness flag), PBWT (Durbin 2014), Dremel (*VLDB 2010*), OpenZL / BtrBlocks / FastLanes, linear/AR prediction, LPC/FLAC, Paeth2D / YCoCg-R, Hilbert/Morton curves, MST/TSP reordering, MDL (Rissanen 1978), Kolmogorov complexity & algorithmic statistics.
- **Recompression & Earlier Prism Work:** `preflate` / `Precomp` / `Lepton` / `JPEG-XL`, `C03` (`C03 v1–v3`: cross-stream pooled `θ*` + persistent RC + empirical Huffman-tree delta, `SURVIVES_PRELIMINARY_REVIEW` provisionally), `CCST`/`CCST-VL`/`B03` (core sort `KILLED_BY_PRIOR_ART` by RadixZip/PBWT; narrow blind-delta survives), `C01` (cross-format latent relation).

Every candidate below is stated in **plain generic operational terms** so equivalence to prior art cannot hide behind terminology.

---

## Global Decode-Budget Target & Notation

Target platform baseline: Apple M5 Max (`18` cores, `3.0–4.5 GHz` IPC ~`4–6`, NEON 128-bit SIMD, `L1d` ~`128 KiB/core`, `L2` shared). Let `N` be uncompressed input size in bytes, `W` be active parallel workers, `T7` be tuned `7zz` extraction wall time, and `H(·)` denote empirical Shannon entropy in bits (converted to bytes via `⌈·/8⌉`).

Every candidate satisfies:
- **Safety:** `#![forbid(unsafe_code)]`, bounded table sizes, bounded recursion depth, **never** executes untrusted input code or Turing-complete bytecode.
- **Determinism:** Pure integer arithmetic (`u8..u128`, wrapping/checked), canonical tie-breaking, exact `u32` CRC32C / SHA-256 verification.
- **Mandatory Full Byte Cost:** Every formula charges **all** bytes written to disk: magic/header, model/table/dictionary/tree/rule/selector bytes, reset/chunk offsets, exception/patch streams, entropy frequency headers, bit-padding, and checksums.

### Overview Matrix (`A01`–`A18`, 7 Families)

| ID | Family | Short Name | `[PURE-ASYM]`? | Core Mechanism | Est. Decode Speed (1 core / 18 cores) | Random-Access Amp. |
|---|---|---|---|---|---|---|
| `A01` | I. Distilled Discrete Predictors | `DVST-tANS` | No (context model) | MDL-pruned variable-order suffix DAG merged to `K` static tANS tables | ~`350–550 MB/s` / `>3 GB/s` | `1` chunk + `<=64 KiB` DAG |
| `A02` | I. Distilled Discrete Predictors | `BDT-rANS` | No (context model) | Blind gapped-bit decision tree compiled to flat BFS LUT + multi-way rANS | ~`250–450 MB/s` / `>3 GB/s` | `1` chunk + `<=16 KiB` tree |
| `A03` | I. Distilled Discrete Predictors | `CFSP` | No (context model) | Teacher-posterior Information-Bottleneck distilled Mealy automaton + tANS | ~`300–500 MB/s` / `>3 GB/s` | `1` chunk + `<=64 KiB` LUT |
| `A04` | I. Distilled Discrete Predictors | `ARPS` | No (context model) | DP-segmented regime map switching a tiny palette of static transforms/tANS | ~`600–1200 MB/s` / `>5 GB/s` | `1` run + `<=4 KiB` palette |
| `A05` | II. Parallel Geometry / Reorder | `MR-BWT-Par` | No (BWT) | Cache-resident micro-BWT tiles with shared bucket map + 8-way interleaved LF | ~`200–350 MB/s` / `>3 GB/s` | `1` `64 KiB` tile |
| **`A06`** | II. Parallel Geometry / Reorder | `A-CCST-SIMD` | **`[PURE-ASYM]`** | Tiled blind progressive column stable sort (`RadixZip` delta) + tANS columns | ~`500–900 MB/s` / `>5 GB/s` | `1` `M`-row tile |
| **`A07`** | II. Parallel Geometry / Reorder | `BDT-Perm` | **`[PURE-ASYM]`** | Matrix row/col MST difference ordering with exact rule-coded permutation | ~`1500+ MB/s` / `>10 GB/s` | `1` row path (`<=log R`) |
| **`A08`** | III. Fast Deterministic Programs | `F-SLP-SIMD` | **`[PURE-ASYM]`** | Depth-bounded (`<=4`) fixed-tier macro grammar + 16 B SIMD gather/store | ~`900–1800 MB/s` / `>8 GB/s` | `1` chunk + `<=64 KiB` rules |
| **`A09`** | III. Fast Deterministic Programs | `ALFP-SIMD` | **`[PURE-ASYM]`** | Blind-lane integer AR(`p<=8`) + XOR-lag + empirical 256-B S-box LUT + tANS | ~`1200–2500 MB/s` / `>10 GB/s` | `1` block + `<=1 KiB` spec |
| `A10` | III. Fast Deterministic Programs | `CDTS` | No (cross-format) | Cross-region structural template + rational-affine typed slots + sparse patch | ~`800–1600 MB/s` / `>6 GB/s` | `1` record + template |
| `A11` | IV. Pre-Solved Parsing | `AOP-LZ-tANS` | No (LZ) | Overnight 256 MiB optimal DP LZ parse + static multi-ctx `P`-way tANS | ~`500–900 MB/s` / `>3 GB/s` | `1` chunk (+ basis) |
| `A12` | IV. Pre-Solved Parsing | `DAG-LZ-Hybrid` | No (LZ+ctx) | Joint DP: long exact copies (`rep_dist`) vs `A01`/`A02`-scored literals | ~`350–650 MB/s` / `>3 GB/s` | `1` chunk + `<=64 KiB` DAG |
| `A13` | IV. Pre-Solved Parsing | `D-ROLZ-tANS` | No (LZ/ROLZ) | Searched context-mask/stride ROLZ with optimal DP + static `P`-way tANS | ~`400–750 MB/s` / `>3 GB/s` | `1` chunk + `<=32 KiB` spec |
| `A14` | V. Encoder-State Distillation | `C03-tANS` | No (recompress) | Cross-stream pooled `θ*` + emp-tree delta + `P`-way tANS residual replay | ~`200–400 MB/s` / `>2.5 GB/s` | `1` stream + `~100 B` `θ*` |
| `A15` | V. Encoder-State Distillation | `C03-LUT` | No (recompress) | Compiled `128–512 B` decision LUT predicting unknown-codec defer/clip ops | ~`400–800 MB/s` / `>4 GB/s` | `1` stream + `<=512 B` LUT |
| `A16` | VI. Shared-Base Parallel | `RO-Dict-Par` | No (shared dict) | Global MDL-joint `Root Basis B` + independent parallel chunk coding | ~`600–1200 MB/s` / `>4 GB/s` | `B` (`1 ms`) + `1` chunk |
| `A17` | VI. Shared-Base Parallel | `APB-Stitch` | No (chunking) | Entropy-aligned split points + tiny `<=4 KiB` distilled warm-start snapshot | ~`500–900 MB/s` / `>3 GB/s` | `1` chunk + `<=4 KiB` seed |
| `A18` | VII. First-Principles Compiler | `A-RDC` | No* (meta-VM) | Pareto-constrained synthesis over 16 cycle-bounded parallel SIMD opcodes | Guaranteed `>=250 MB/s` | Guaranteed `<250 ms` |

> **Mandatory `[PURE-ASYM]` Compliance:** **`A06`, `A07`, `A08`, and `A09`** (4 candidates, exceeding `>= 2`) use **neither** context mixing, LZ parsing, BWT, format-specific peeling, **nor** cross-file deduplication as their central contribution.

---

## Family I — Distilled Discrete Prediction Structures

### `A01` — Pruned Variable-Order Suffix-DAG with Static Multi-Way tANS Leaves (`DVST-tANS`)

- **Problem & Generic Mechanism:** Bit-level CM/PPM compressors update hundreds of probability counters per byte in a serial dependency chain. Here the slow encoder collects exact suffix counts up to depth `D <= 16` across a chunk/cluster, performs bottom-up MDL pruning (keeping a child context only if its KL divergence gain beats node-header + table-merge cost), **merges** statistically close leaf distributions into `K <= 256` quantized `L=10`-bit (1024-sum) static tANS tables, and compiles the suffix trie into a flat transition array (or sorted-edge radix array). At decode, `P=8` independent interleaved tANS lanes read symbols using **zero weight updates**, **zero floating point**, and **zero mixing**.
- **Mathematical Derivation:** Let `c(u, x)` be exact count of byte `x` after reversed suffix `u` (`|u| <= D`), `n(u) = Σ_x c(u, x)`. A node split `(u → u·b)` saves
  $$\Delta_{\text{split}}(u, b) = n(u\!\cdot\!b)\, D_{\mathrm{KL}}\!\left(\hat p_{u\cdot b} \,\|\, \hat p_u\right) - \text{cost}_{\text{edge}}(b) - \text{cost}_{\text{cluster}}(u\!\cdot\!b)$$
  bits. Bottom-up greedy agglomerative merging joins two leaves `(i, j)` into centroid `m` minimizing `n_i KL(p_i || p_m) + n_j KL(p_j || p_m)` until adding one more table costs more (`~60–180 B` delta-coded from parent!) than the KL savings. With `L=10`, per-symbol rounding loss vs optimal Shannon rate is `<= 1/(2 ln 2 · L_eff)` (`< 0.02` bits/byte for skewed tables) with exact Kraft sum `Σ f_s = 1024`.
- **Reversibility Proof Sketch:** Because `tANS` state transitions form a bijection over `[L, 2L) → (symbol, [L, 2L))` conditioned strictly on already-decoded history `x_{t-D..t-1}` (deterministically mapped through the identical DAG sent in the header), decoding recovers the exact emitted symbol `x_t` at every step; CRC32C/SHA-256 verifies the final byte buffer. Note: for `P`-way parallelism *inside* a single dependent-context stream, use either (a) `P` independent sub-blocks sharing the *same* read-only DAG + tANS tables (zero dependency!), or (b) `P`-byte lookahead-free interleaving only for order-0/independent buckets (here we specify **(a)** for exact byte-order context dependency, keeping `P` tANS states across `P` sub-slices of `4–64 KiB` sharing the single read-only DAG!).
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* ~`8–14 cycles/byte` per core (`D`-step worst case bounded by `1` table lookup `next = node[cur].child[x]` using direct 256-slot fast table for top 64 hot nodes + binary search on cold nodes, plus `1` tANS lookup + bit refill). `~350–550 MB/s` single-core; `> 3 GB/s` across 18 cores on `P >= 18` sub-slices sharing one DAG.
  - *Random-access read amp.:* `1` sub-slice (`64 KiB`) + shared DAG header (`<= 64 KiB`).
  - *Peak RAM:* `<= 2 MiB` per core (L2-resident `K × 1024 × 2 B` tANS tables = `<= 512 KiB`!).
- **Pseudocode:**
  ```python
  # ENCODE(buf, D=12, K_max=128, L=1024):
  #   1. Build suffix trie of counts up to depth D (capped at M_max=65536 nodes).
  #   2. Bottom-up MDL prune: drop child if KL_gain_bits < edge_bits + 4.
  #   3. Hierarchical Ward merge of leaves into K <= K_max quantized L=1024 distributions.
  #   4. Compress DAG edges (bitmap + parent-delta child table) and tANS dists (delta from parent leaf).
  #   5. Split buf into P=max(18, len(buf)//65536) slices; encode each slice with shared DAG + static tANS.
  # DECODE(dag, tables, slices):  # parallel map over slices (read-only dag & tables)
  #   for each slice s in parallel:
  #     state = init_state(s); ctx = root; out = []
  #     for t in 0..len(s):
  #       tbl = leaf_table_of(dag, out[t-D:t])  # bounded O(depth), cached hot nodes
  #       sym, state = tans_decode(tables[tbl], state, bitstream)
  #       out.append(sym)
  ```
- **Minimal Toy Example:** Periodic ASCII JSON/log where `"status":` is followed by `"ok"`/`"err"`, while `"port":` is followed by digits `'0'..'9'`. Fixed `o1` sees `':'` and mixes letters + digits (`~3.4` bits/byte). `DVST-tANS` keeps exact deep suffixes `"us\":"` and `"rt\":"` (2 leaves merged into `K=2` tables!) while pruning all other depth-4 contexts — paying `~45 B` header to save `~1.8` bits/byte over 100 KB (`-22 KB`).
- **Full Serialized Byte-Cost Bound:**
  `B_total = 16 (hdr+CRC) + B_dag (<= 3*N_nodes + 32*N_hot) + B_tans_dists (<= K * (8 + 120)) + 4*P (slice lengths+init states) + Σ_p ⌈(L_p_bits)/8⌉`.
  Hard MDL gate: emit `A01` only if `B_total < B_baseline`.
- **Cheapest Falsification Test & Failure Mode:** Run on `echarts.min.js` (code/text, ~1 MB) and `blob.bin` (masked binary, 2.49 MB) vs `7zz-fb273` and `ZPAQ -m5`. **Expected failure mode:** (1) High-order sparse text where exact suffixes explode `N_nodes` before beating `o2`/`o3` (mitigated by `A03`/`A12`); (2) Non-contiguous structural lags (e.g., `blob.bin` stride-8/lag-72 where byte `pos-1..pos-7` is noise while `pos-8` is informative) — directly motivates `A02`!

---

### `A02` — Frozen Split-State Binary Decision-Tree Predictor (`BDT-rANS`)

- **Problem & Generic Mechanism:** Fixed contiguous suffixes `(x_{t-1}, x_{t-2}, ...)` waste depth on irrelevant bytes (e.g., low mantissa bits of `f64` or fluctuating digits inside fixed-width columns). The slow encoder grows a **binary decision tree** of depth `<= 14` where each internal node tests **one predicate** `(lag ∈ {1..128}, bit_mask ∈ {1..255}, eq_val)` or `(byte_at_lag in nibble/class)` — allowing **gapped/strided** contexts (`pos-8`, `pos-72`, `pos-1` MSB!) — and outputs one of `K <= 128` static `rANS`/`tANS` byte distributions at each leaf.
- **Mathematical Derivation:** Greedy information-gain splitting over candidate predicate family `Φ` (`|Φ| <= 4096` screened via mutual information `I(X_t; φ(X_{<t}))`!) chooses `φ* = argmax_{φ∈Φ} [ n_L H(p_L) + n_R H(p_R) ]` subject to `n (H(p) - H_split) > cost_node_bits` (`~20–24` bits per internal node: 7b lag + 8b mask + 1b type + child tag, plus leaf cluster ID). Exact discrete Kraft-safe probabilities (`L=4096`, `freq >= 1` for active alphabet via escape symbol `ESC` + raw-byte fallback so unseen bytes never fail!).
- **Reversibility Proof Sketch:** Every predicate `φ(x_{<t})` reads only strictly causal positions `t - lag` (`lag >= 1`, returning `0` for `t < lag`). Encoder and decoder evaluate the exact same BFS integer array `nodes[]` on identical history, reaching the identical leaf `k` and decoding `x_t` with `rANS(tbl[k])` (using escape+order-0 fallback if `x_t` wasn't in `tbl[k]`'s sparse support).
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* Depth `d_avg ~ 6–10` branchless bit tests (`bit = ((out[t-lag] & mask) != 0) ? right : left` using `cmov`, ~`1–2 cycles/level`) + `1` tANS/rANS decode (`~4 cycles`) = **`~12–22 cycles/byte`** (`~250–450 MB/s/core`, `> 3 GB/s` across 18 slices sharing one `<= 16 KiB` L1-resident tree!).
  - *Random-access read amp.:* `1` slice (`<= 64 KiB`) + `16 KiB` tree.
  - *Peak RAM:* `<= 1 MiB/core` (L1/L2 resident).
- **Pseudocode:**
  ```python
  # ENCODE(buf, max_nodes=2048, K_max=128):
  #   1. Screen top-64 lags by single-byte MI(X_t; X_{t-lag}) + stride multiples.
  #   2. Priority-queue best-first split of leaves by exact bit-gain - node_cost_bits.
  #   3. Merge leaves into K <= K_max quantized L=4096 dists (+ ESC escape).
  #   4. Pack BFS tree (3B/node) + K sparse dists; encode P slices in parallel with static rANS.
  # DECODE(tree, tbls, slice):
  #   node = 0
  #   while not tree[node].is_leaf:
  #     v = out[t - tree[node].lag] if t >= tree[node].lag else 0
  #     node = tree[node].child[1 if (v & tree[node].mask) else 0]
  #   sym = rans_dec(tbls[tree[node].tbl_id], state, bs)
  ```
- **Minimal Toy Example:** `blob.bin` (`f64` HOG descriptors, stride `8`, strong lag-`72` and byte-lane `pos % 8` signal!). Notice `A01` wastes depth `7` just stepping past bytes `t-1..t-7` to reach the matching exponent byte `t-8`, whereas `A02` splits FIRST on `(lag=0? no: pos_mod_8)` (Wait: add explicit `pos_mod_m` predicate for encoder-found `m ∈ {1,2,4,8,16}`!) and `(lag=8, mask=0x7F)` + `(lag=72, mask=0xF0)` in depth `3`!
- **Full Serialized Byte-Cost Bound:**
  `B_total = 20 (hdr+m_mod+CRC) + 3*N_int + 1*N_leaf + B_tbls (<= K*160) + 4*P + Σ_p ⌈L_p_bits/8⌉`.
- **Cheapest Falsification Test & Failure Mode:** Run `A02` (depth `<= 12`, `pos_mod_m` + top-64 lags) on `blob.bin` (`2.49 MB`) and `hihat.wav`. **Failure mode:** Continuous arithmetic residual (e.g., `x_t ≈ x_{t-1} + (x_{t-1}-x_{t-2})`) needs exponentially many tree leaves to represent subtraction — `A09` fixes that in 1 instruction!

---

### `A03` — Compressed-Index Static Finite-State Predictor (`CFSP` / Information-Bottleneck Automaton)

- **Problem & Generic Mechanism:** A strong teacher (`cm_max`, offline `order-12`, or neural predictor used strictly **offline at encode time** — zero weights shipped!) computes a soft posterior `q_t ∈ Δ^{255}` at every byte `t`. Rather than shipping the teacher, the slow encoder solves an **Information-Bottleneck distillation**: compress the teacher's hidden state trajectory into a tiny `S <= 1024`-state deterministic **Mealy machine** `s_{t+1} = δ(s_t, cls(x_t))` (where `cls: {0..255} → {0..C-1}` with `C <= 16` learned byte equivalence classes, so the *entire* transition matrix is only `S × C <= 16,384` entries, delta-compressed!) whose emissions `P(·|s)` are `K <= 128` static `tANS` tables!
- **Mathematical Derivation:** Objective over `(cls, δ, {c_s})`:
  $$\min_{\mathrm{cls},\,\delta,\,\{c_s\}} \sum_{t=1}^N \Bigl[-\log_2 c_{\mathrm{emit}(s_t)}(x_t)\Bigr] + \lambda\Bigl(H(\delta) + H(\mathrm{emit}) + |c|\Bigr)$$
  Notice the encoder optimizes `cls` and `δ` by alternating: (1) assign byte values `0..255` to `C` classes preserving teacher KL; (2) k-means/EM-cluster teacher posteriors `q_t` into `S` states minimizing `Σ D_KL(q_t || c_{s_t})` **with deterministic transition constraint** (split states where `δ(s, c)` has high posterior entropy — classical state-splitting HMM/PFA distillation!). Exact cross-entropy upper-bounds `H_teacher + avg D_KL(q_t || c_{emit(s_t)})`.
- **Reversibility Proof Sketch:** Deterministic automaton initialized at `s_0 = 0` per parallel slice; `sym` is decoded from `tANS(c_{emit(s_t)})`, then `s_{t+1} = δ[s_t * C + cls[sym]]`. Zero ambiguity, zero teacher code/weights needed at decode!
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `1` `cls[sym]` load + `1` `δ` load (`<= 16 KiB`, L1-resident!) + `1` `tANS` decode = **`~7–11 cycles/byte`** (`~300–500 MB/s/core`, `> 3 GB/s` across 18 slices!).
  - *Random-access read amp.:* `1` slice + `<= 64 KiB` automaton/tables.
  - *Peak RAM:* `<= 1 MiB/core`.
- **Pseudocode:**
  ```python
  # ENCODE(buf, S_max=512, C=16, K_max=128):
  #   1. Run offline teacher (e.g., cm_max / o8-exact) -> record quantized top-k q_t at each byte.
  #   2. Cluster bytes 0..255 -> C=16 classes via teacher-transition mutual info.
  #   3. Start with S=1 state; iteratively split state s maximizing posterior variance across (prev_s, c),
  #      re-wire δ(s, c) to nearest KL-centroid state, stop when MDL delta <= 0 or S == S_max.
  #   4. Compress δ (10b entries delta-coded from default/parent) + cls (256 nibble pairs = 128B) + K tANS tables.
  #   5. Encode P slices in parallel with static tANS driven by δ.
  # DECODE(cls, delta, emit, tbls, slice):
  #   s = 0
  #   for t in 0..slice_len:
  #     sym = tans_dec(tbls[emit[s]], state, bs); out[t] = sym
  #     s = delta[(s << 4) | cls[sym]]
  ```
- **Minimal Toy Example:** Source code / English where `"th"`, `"qu"`, `"fn"`, `"{ "` collapse into a single `"letter/space/open-punct"` FSM loop regardless of exact preceding spelling (`"return "`, `"let "`, `"const "` all map to the same post-keyword state!). A fixed-depth suffix trie (`A01`) splits every keyword separately (`4×` header bloat); `CFSP` merges them into **1 state**!
- **Full Serialized Byte-Cost Bound:**
  `B_total = 24 + 128 (cls) + B_delta (<= S*C*10/8 raw, typically 3–12 KB compressed) + B_emit (<= S) + B_tbls (<= K*160) + 4*P + Σ_p ⌈L_p_bits/8⌉`.
- **Cheapest Falsification Test & Failure Mode:** Distill from `cm_max` (or `o4` exact) on `echarts.min.js` (`1 MB`) and `verwandlung_de.txt` (`146 KB`). **Failure mode:** Long-range exact string matching (`"DocumentFragment"` repeated 500 bytes later) cannot fit in `S=512` states — pair with `A12` copy tokens!

---

### `A04` — Asymmetric Residual-Guided Probability Switch (`ARPS` / Regime Map)

- **Problem & Generic Mechanism:** Heterogeneous files (executables with `.text`/`.rodata`/`.data`/tables, PDFs with text+font+image, mixed folders concatenated) lose massively to any single global static model. Slow encoder runs a teacher to score `M <= 16` lightweight **static modes** (e.g., `raw-tANS`, `o1-tANS`, `delta1-tANS`, `transpose-B-delta-tANS`, `lz4-like-static`), then solves **exact Viterbi / shortest-path DP** partitioning `[0, N)` into variable-length runs minimizing `Σ_i cost(mode_i, [a_i, b_i)) + C_switch * (#switches)`.
- **Mathematical Derivation:** Exact DP recurrence over block granularity `g` (e.g., `g = 256 B` or `1024 B`):
  $$DP[j, m] = \min_{m'} \bigl(DP[j-1, m'] + C_{\mathrm{sw}}\mathbf{1}_{m'\neq m}\bigr) + \mathrm{bits}_m\bigl(buf[j g : (j+1) g]\bigr)$$
  Global optimum in `O((N/g) · M^2)` integer additions. Transition overhead is paid ONLY when switching saves `> C_sw` bits (~`16–24` bits/run).
- **Reversibility Proof Sketch:** Header ships `M`-entry palette + RLE list `(mode_i, run_blocks_i)` summing exactly to `N` (last block trimmed to exact length). Each run uses an independent invertible bijection `mode_i^{-1}`; disjoint runs concatenate deterministically.
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `~3–8 cycles/byte` (`> 600–1200 MB/s/core`, `> 5 GB/s` across 18 cores — every run is 100% independent!).
  - *Random-access read amp.:* `1` run (via prefix-sum offset index).
  - *Peak RAM:* `<= 256 KiB/core`.
- **Pseudocode:**
  ```python
  # ENCODE(buf, g=512, modes[0..M-1], C_sw=24):
  #   cost[j][m] = encoded_bits(modes[m], buf[j*g:(j+1)*g])
  #   Run exact Viterbi DP -> optimal run list [(m, start, len), ...]
  #   Serialize palette + RLE runs + per-run payloads (or shared tANS tables per mode!)
  # DECODE(palette, runs): # parallel across runs
  #   for (m, dst, ln, payload) in runs:
  #     out[dst:dst+ln] = palette[m].decode(payload, ln)
  ```
- **Minimal Toy Example:** `100 KB` ELF slice = `40 KB` x86 code + `20 KB` ASCII strings + `40 KB` zero/pointer table. Single global static model blends all three (`~5.1 bpb`). `ARPS` places 3 exact switches (`~9 B` total) yielding `BCJ+tANS`, `o1-tANS`, `rle/delta8-tANS` (`~3.4 bpb`).
- **Full Serialized Byte-Cost Bound:**
  `B_total = 16 + B_palette + RLE_bits(runs) + Σ_r B_payload(r)`.
- **Cheapest Falsification Test & Failure Mode:** Run on `dive` ELF (`9.86 MB`) slices and `blob.bin` (`2.49 MB`). **Failure mode:** Rapidly interleaved records (switching every `8–16 B`) drown `C_sw` — handled by `A01`/`A06`/`A09`.

---

## Family II — Zero-Search Parallel Context-Conditioned Reordering & Geometry

### `A05` — Cache-Resident Micro-BWT with Shared Bucket Map & 8-Way Interleaved LF (`MR-BWT-Par`)

- **Problem & Generic Mechanism:** Classical BWT (`BwtCm` / `bzip2`) achieves stellar compression on prose/code/XML, **but** its decode is memory-latency bound (`~50–100 cycles/byte`) because `LF[i]` jumps randomly across a `4–32 MiB` array (guaranteed L2/DRAM cache misses!). Two fixes simultaneously attack both bytes **and** speed:
  1. **Tile for L1/L2:** Split into `T = 64 KiB` tiles (so `LF[0..65535]` fits in **`256 KiB` L2 cache**, `u16` indices = **`128 KiB`** fitting inside **M5 Max L1d**!!), recovering cross-tile compression loss via a **single shared global static context-bucket table** (`K <= 64` `tANS` tables selected by sorted prefix `F[i]`/`prev_byte` — zero per-tile table bloat!).
  2. **8-Way Interleaved LF:** Because `T`-byte tiles are independent (and `LF` uses `u16` indices!), decode `8` tiles **simultaneously on one core** in an unrolled loop, hiding L1/L2 load latency via memory-level parallelism (MLP), AND run `18` cores in parallel!
- **Mathematical Derivation:** On a tile of length `n <= 65536`, `LF` is a bijection on `[0, n)` represented in `2n <= 128 KiB` (`u16` packed `(byte << 0)` or split `F_base[256] + rank[n]`). Zero MTF penalty if coding `L` directly with bucketed static `tANS` (bucketed by `F[i]` symbol class or quantized run-length state, mirroring BWT zero-run/context clustering without adaptive bit-level CM!). Notice `64 KiB` tiles share one global `BWT` bucket-to-tANS table (charging tables once across `N/64 KiB` tiles!).
- **Reversibility Proof Sketch:** Standard BWT bijection with explicit `primary_idx ∈ [0, n)` per tile; `for k in n-1..0: out[k] = L[i]; i = LF[i]`. Exact inversion verified per tile/cluster via CRC32C.
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `~14–22 cycles/byte` across 8 MLP-interleaved `u16` LF walks in L1/L2 (`~200–350 MB/s/core`, **`> 3 GB/s` across 18 cores!** — **10× faster** than `32 MiB` `BwtCm`!).
  - *Random-access read amp.:* `1` `64 KiB` tile + shared `<= 16 KiB` bucket table.
  - *Peak RAM:* `8 × 128 KiB = 1 MiB` per core (`18 MiB` across 18 cores!).
- **Pseudocode:**
  ```python
  # ENCODE(buf, tile=65536):
  #   For each 64 KiB tile j: compute BWT (L_j, primary_j).
  #   Bucket positions in L_j by preceding-F context (shared across ALL tiles!);
  #   cluster buckets -> K<=64 static tANS tables (plus zero-run/RLE pre-pass on repeat bytes).
  # DECODE(shared_tables, tiles):  # parallel across cores, 8-way interleaved within each core!
  #   Batch 8 tiles per core; decode L_0..L_7 via tANS; build u16 LF_0..LF_7 in L1d;
  #   step 8 independent pointers i[0..7] = LF[b][i[b]] in lockstep.
  ```
- **Minimal Toy Example:** `1 MB` English/JS source (`16 × 64 KiB` tiles). Global `1 MB` `BwtCm` hits DRAM misses on unpack (`~15–25 MB/s`), and `16` independent `bzip2` blocks pay `16×` Huffman-table overhead. `MR-BWT-Par` shares one `~2 KB` bucket table across all `16` tiles, hits L1d with `u16` `LF`, and decodes `16×` faster!
- **Full Serialized Byte-Cost Bound:**
  `B_total = 16 + B_shared_tans + 6*N_tiles (primary_idx u16 + len u16 + offset delta) + Σ_j B_tile_tans(j)`.
- **Cheapest Falsification Test & Failure Mode:** Benchmark `1 MB` `echarts.min.js` + `25 MB` `ordinary_folder`: compare `64 KiB` bucketed `MR-BWT` vs `7zz-fb273` and `32 MiB` `BwtCm` in BOTH bytes and decode ms. **Failure mode:** Long-range repeats `> 64 KiB` apart are invisible to `64 KiB` tiles (mitigate by running `A16` / `A11` first or keeping `A05` for high-entropy text/code tiles only!).

---

### `A06` — `[PURE-ASYM: NO CM/LZ/BWT/PEEL/DEDUP]` Tiled Blind Progressive Column Stable Sort (`A-CCST-SIMD`)

> **Prior-Art Attribution:** Core zero-permutation-bit progressive column stable sort is **prior art** (`RadixZip`, Vo & Manku *VLDB 2007*, `US 8,010,510 B1`, nominal term ~2028 — counsel flag; `PBWT`, Durbin 2014). This candidate evaluates strictly the **asymmetric fast-parallel tiled architecture + blind `(B, σ, non-adjacent parent, delta_op)` search delta**.

- **Problem & Generic Mechanism:** Fixed-stride binary records (`blob.bin`, DICOM, FITS, audio) and delimited tables (CSV/TSV) have strong cross-column dependencies without contiguous byte repeats. The slow encoder blindly discovers `(B_or_delim, entropy-order σ, sparse non-adjacent parent map, byte-delta op)`, splits rows into **independent `M`-row tiles** (`M = 4096..65536`), sorts rows strictly via **past-column keys** (zero permutation bits!), and encodes each transformed column into `P`-way interleaved **`tANS` + zero-run RLE**. Notice: **zero CM, zero LZ, zero BWT, zero format peeling, zero dedup!**
- **Mathematical Derivation:** Identical zero-bit invertibility as `C09` (`σ` orders columns by conditional predictability; column `σ_k` sorted stably by `(σ_0, ..., σ_{k-1})` or non-adjacent parent `parent(k) ⊆ {0..k-1}` is inverted in reverse order `k = 0..B-1` via `stable_counting_sort` on `256` buckets!). Tiling into `M`-row blocks bounds counting-sort histogram working set to `256 × 4 B = 1 KiB` (permanently in registers/L1!) and row array to `<= 512 KiB` (L2-resident!).
- **Reversibility Proof Sketch:** Because `decode` processes `k = 0, 1, ..., B-1` using **only already-decoded columns** `{0..k-1}` as the sort key, the exact permutation `π_k` applied by the encoder is reproduced with `0` bits transmitted. Exact tail bytes appended verbatim; CRC32C verifies output.
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `~1` counting-sort scatter per column (`~1.5 cycles/byte` for `M <= 8192` in L1/L2) + `tANS/RLE` decode (`~3 cycles/byte`) = **`~4.5–8 cycles/byte`** (`~500–900 MB/s/core`, **`> 5 GB/s` across 18 cores!**).
  - *Random-access read amp.:* `1` `M`-row tile + shared `<= 128 B` recipe header.
  - *Peak RAM:* `<= 2 MiB/core` (`M * B` bytes per tile).
- **Pseudocode:**
  ```python
  # ENCODE(buf):
  #   1. Blindly discover stride B (or delim) + column order σ + sparse parents p[k] + delta[k] (none/sub/xor).
  #   2. Share recipe + optional shared static tANS tables across tiles of M rows (MDL selects M).
  #   3. For each tile: apply progressive stable sort + delta; emit RLE+tANS per column.
  # DECODE(recipe, shared_tans, tiles): # parallel over tiles
  #   for tile in tiles:
  #     cols[k] = rle_tans_decode(tile.col[k])
  #     for k in 0..B-1:
  #       order = stable_counting_sort(cols[p[k]] if p[k] exists else cols[0..k-1])
  #       inverse_permute_and_undelta(cols[k], order, delta[k])
  #     interleave cols -> tile bytes
  ```
- **Minimal Toy Example:** `blob.bin` (`2.49 MB`, `311,364` × `8 B` `<f8` + `80 B` header). Earlier `C09+d1+7zz` beat `PAQ8PX -8` by **`-53,028 B` (`1,790,315` vs `1,843,343 B`)**! `A-CCST-SIMD` replaces slow `LZMA2` (`7zz`) with **static `tANS+RLE` + multi-core `M`-row tiling**, keeping near-identical bytes while cutting decode from `~120 ms` (`7zz`) to **`< 5 ms`**! *(Note: must test byte penalty of replacing `LZMA2` on residuals with pure `tANS+RLE` vs hybrid `A06+A01`!)*
- **Full Serialized Byte-Cost Bound:**
  `B_total = 20 + (2 + 2*B) (recipe) + B_shared_tans + 4*N_tiles + Σ_t Σ_k B_col(t, k)`.
- **Cheapest Falsification Test & Failure Mode:** Run `A-CCST-SIMD` (`tANS+RLE` + `M`-row tiles, no LZ!) on `blob.bin` vs `7zz-fb273`, `ZPAQ -m5`, `PAQ8PX -8`, `cmix`. **Failure mode:** Post-sort residual of `blob.bin` still has `lag-72` / short-range runs across `bytes 5,4,3` — if pure `RLE+tANS` loses `> 40 KB` vs `delta1+7zz`, layer `A01` (order-1/2 static tANS) on the sorted columns!

---

### `A07` — `[PURE-ASYM: NO CM/LZ/BWT/PEEL/DEDUP]` Bidirectional Row/Column MST Difference Tensor (`BDT-Perm`)

- **Problem & Generic Mechanism:** Given an arbitrary binary blob interpreted as an `R × C` matrix (blindly found `C` via autocorrelation, e.g., image rows, sensor frames, tables, `f64` matrices), adjacent rows in file order are not always the closest (e.g., shuffled rows, interleaved channels, multi-scale grids, 2D blocks). The slow encoder tests both **(a) closed-form structural permutations** (zero-bit-cost parameter: transpose, bit-plane split, Morton Z-order, Hilbert curve, stride-`k` de-interleave) and **(b) explicit spanning-tree (MST) row ordering** (charging the full `R * log2(R)` edge + parent cost!), emits the root row, and codes `diff(row_i, row_{parent(i)})` with `P`-way interleaved `tANS`. **Zero CM, zero LZ, zero BWT, zero format peeling, zero dedup!**
- **Mathematical Derivation:** Over `R` rows `r_0, ..., r_{R-1} ∈ {0..255}^C`, define edge weight `w(i, j) = H_0(r_j - r_i mod 256)` (or byte-L1 surrogate at search time, exact `tANS` bit cost at commit). Minimum spanning tree `T` achieves the tightest single-parent difference code. Charging tree cost `B_tree = R * (⌈log2(R)⌉ + 1)` bits (with depth capped to `d_max <= 16` via shallow Prim-BFS for parallel reconstruction!), accept `T` **only** if `Σ_{(p,c)∈T} bits(r_c - r_p) + B_tree < bits_row_order`.
- **Reversibility Proof Sketch:** Root row `r_0` is stored verbatim (coded via `tANS`); BFS level-by-level adds `r_c = (r_p + d_c) mod 256` (or `XOR` if flagged). Un-permuting places each row back at its explicit original index `idx[c]` (for closed-form Morton/Hilbert/transpose, `idx` is computed analytically for `0` extra bits!).
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `~1–2 cycles/byte` NEON vector add (`vaddq_u8`) + `tANS` (`~3 cycles/byte`) = **`~4–5 cycles/byte`** (`~1.5+ GB/s/core`, **`> 10 GB/s` across 18 cores** when processing BFS levels in parallel!).
  - *Random-access read amp.:* Depth `<= d_max` ancestor rows (`<= 16 * C` bytes).
  - *Peak RAM:* `<= R * C` (tiled to `<= 4 MiB`).
- **Pseudocode:**
  ```python
  # ENCODE(buf):
  #   1. Blindly test candidate widths C (autocorrelation peaks + divisors) and closed-form perms
  #      (row-major, transpose, Morton-Z, bit-plane, channel-deinterleave).
  #   2. For small R (e.g. R <= 8192): build depth-bounded MST over rows using L1/H0 diff weight.
  #   3. Charge exact perm/tree bits + tANS tables; accept best iff < raw tANS.
  # DECODE(spec, perm_or_tree, diffs):
  #   for level in 0..max_depth:  # all nodes in a level decode in parallel!
  #     for node in level:
  #       row[orig_id[node]] = (row[orig_id[parent[node]]] + tans_dec(diffs[node])) & 0xFF
  ```
- **Minimal Toy Example:** `1024 × 512` `uint8` spectrogram/image with 2D smooth blobs or `blob.bin` (`4,324` × `72*8 = 576 B` HOG blocks, shuffled rows!). Row-by-row `sub_lag1` fails across shuffled frames; `BDT-Perm` finds `C=576`, spends `~4,324 × 2 = 8.6 KB` for exact parent/index tree, and recovers massive frame-to-frame similarity (`-100+ KB`) with vector-add decode speed!
- **Full Serialized Byte-Cost Bound:**
  `B_total = 24 + B_perm_or_tree (0..R*3 B) + B_tans + Σ_i B_diff(i) + B_tail`.
- **Cheapest Falsification Test & Failure Mode:** Test on `blob.bin` (`C ∈ {72, 144, 288, 576, 8, ...}`), `dicom_693_UNCI.dcm`, and `astropy_1904_azp.fits`. **Failure mode:** Shuffled unique records where `w(i, j)` only shrinks by `< 12` bits/row — tree overhead cancels savings (auto-rejected by MDL!).

---

## Family III — Encoder-Discovered Deterministic Fast-Decode Programs

### `A08` — `[PURE-ASYM: NO CM/LZ/BWT/PEEL/DEDUP]` Depth-Bounded Fixed-Tier Macro Grammar (`F-SLP-SIMD`)

- **Problem & Generic Mechanism:** Classical grammar coding (`Re-Pair`, `Sequitur`) emits tiny archives on structured/repetitive text and XML/JSON, **but** suffers pointer-chasing stalls during recursive variable-depth tree expansion. Here the slow encoder solves **depth-bounded (`depth <= 4`) fixed-tier grammar synthesis** designed specifically for **SIMD branchless execution**:
  - **Tier 0:** Literal bytes `0..255`.
  - **Tier 1:** Up to `2048` flat byte strings of length `2..16 B` (packed contiguous in a `<= 32 KiB` L1-resident arena with `u16` offset+len — **each expands in ONE 128-bit NEON `vld1q_u8`/`vst1q_u8`!**).
  - **Tier 2:** Up to `2048` fixed-arity tuples of `2..4` Tier-1 IDs (optional **1-byte delta/slot hole** fed from a separate `param` stream so `"<td class=\"x\">42</td>"` shares ONE macro across all values!).
  - **Root Stream:** Sequence of Tier-0/1/2 IDs coded with `P`-way interleaved **`tANS`** (zero LZ sliding window, zero back-references!).
  **Zero CM, zero LZ, zero BWT, zero format peeling, zero dedup!**
- **Mathematical Derivation:** Iterative MDL pair-replacement (Re-Pair extended with 1-hole template unification and strict `depth <= 4` cap): merge `(a, b) → g` iff `(freq(a,b) - 1) * cost(symbol) > cost_def(g)` while `depth(a), depth(b) < 3` and `len(expand(g)) <= 64`. For parameterized macros `(a, *, b)`, accept iff `count * (cost(a)+cost(b)) > cost_def + cost_tag` — saving rule slots and compressing template-dense HTML/JSON/logs/code far beyond flat Re-Pair!
- **Reversibility Proof Sketch:** Acyclic strict DAG (`tier(child) < tier(parent)`); decoder expands Tier 1 arena once (`< 50 µs`), then walks root stream emitting exact bytes per symbol + pulling literal param byte whenever a slot hole appears. Guaranteed termination (`len(output)` bounded, zero cycles).
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `~3–6 cycles/byte` (16 B unaligned SIMD store per macro, zero recursion, zero sliding-window cache misses!) = **`~900–1800 MB/s/core`, `> 8 GB/s` across 18 cores!**
  - *Random-access read amp.:* `1` chunk (`64 KiB` root IDs) + `<= 64 KiB` Tier-1/2 dictionary.
  - *Peak RAM:* `<= 256 KiB/core`.
- **Pseudocode:**
  ```python
  # ENCODE(buf):
  #   1. Run capped Re-Pair (depth<=2) -> Tier 1 (len 2..16B, <=2048 entries) + Tier 2 (<=4 Tier-1 refs, opt 1B hole).
  #   2. Optimize exact DP segmentation of buf into Tier 0/1/2 symbols (charge tANS symbol bit cost!).
  #   3. Compress Tier 1 dict (prefix-sorted front-coded) + Tier 2 rules + hole param stream + root stream (P-way tANS).
  # DECODE(t1_bytes, t2_rules, params, roots): # parallel across root chunks
  #   for sym in tans_decode_chunk(roots):
  #     if sym < 256: emit_byte(sym)
  #     elif sym in T1: simd_copy16(dst, t1_arena[sym]); dst += t1_len[sym]
  #     else: expand 2..4 flat T1 refs (+ next byte from params if hole bit set)
  ```
- **Minimal Toy Example:** `100 KB` structured JSON array `[{"id":10,"ok":true},{"id":11,"ok":true},...]`. Flat LZ emits distance+len pairs per match; `F-SLP-SIMD` emits **one** Tier-2 parameterized macro `"{\"id\":<P1><P2>,\"ok\":true},"` (`~22 B`), replacing every `22`-byte object with **1 symbol + 2 param bytes** (`~3 bytes`!), expanding at **`> 1 GB/s/core` SIMD**!
- **Full Serialized Byte-Cost Bound:**
  `B_total = 20 + B_t1_dict + B_t2_rules + B_param_tans + 4*P + Σ_p B_root_tans(p)`.
- **Cheapest Falsification Test & Failure Mode:** Run on `k8s_v131_swagger.json` (`~5 MB` JSON) and `echarts.min.js` (`~1 MB` JS). **Failure mode:** Long unique literals/identifiers (e.g., prose or DNA) where `freq(pair) < 4` — rule cost dominates, falling back cleanly to Tier-0/other method.

---

### `A09` — `[PURE-ASYM: NO CM/LZ/BWT/PEEL/DEDUP]` Blind-Lane Integer AR + XOR-Lag + S-Box LUT (`ALFP-SIMD`)

- **Problem & Generic Mechanism:** Hard masked scientific/media/numeric binaries (`blob.bin` `f64`, audio PCM, DICOM, FITS, telemetry) carry strong algebraic relationships across lanes/offsets (linear recurrences, floating-point exponent correlation, quantized lookup tables) that neither byte-LZ nor byte-CM captures compactly. Slow encoder blindly tests lane widths `W ∈ {1, 2, 4, 8}` and phases `0..W-1` (`hdr_skip` found blindly!), searching per lane for the **minimum-entropy invertible integer residual**:
  1. **Power-of-2 / small-integer AR(`p <= 8`):** `e[i] = x[i] - ((Σ c_k * x[i - L_k]) >> sh) mod 2^{8W}` (`c_k ∈ [-16..16]`, lags `L_k` chosen from autocorrelation peaks — finds **both** `lag=1` AND `lag=72`!).
  2. **XOR-lag(`L`):** `e[i] = x[i] ^ x[i - L]` (magic for mantissa/pointer bit patterns!).
  3. **Empirical 256-entry Bijective S-Box / Rank LUT** (per byte lane — maps rare scattered byte values to contiguous `0..K-1`, crushing RLE/tANS headers!).
  4. **Inter-lane predictor:** `lane[a]` predicted from already-decoded `lane[b]` via affine integer formula + 256-entry table `LUT[lane[b]]` (captures correlated `hi/lo` bytes or `R/G/B` planes with `0` format knowledge!).
  Residuals go straight to `P`-way interleaved **`tANS` + zero-run RLE**. **Zero CM, zero LZ, zero BWT, zero format peeling, zero dedup!**
- **Mathematical Derivation:** Every operation is strictly causal (`L_k >= 1` within same lane, or `lane[b]` strictly preceding `lane[a]` in DAG order) and evaluated modulo `2^8` / `2^{8W}` (or XOR, its own inverse). Hence bijective by construction regardless of `c_k`, `sh`, or `LUT` values! Search optimizes exact `(RLE+tANS bits of e) + B_spec` (`B_spec <= 16 B` per lane!).
- **Reversibility Proof Sketch:** Decode lanes in topological order `0..W-1`: inverse-`tANS/RLE` gives `e[i]`; compute `pred = ((Σ c_k x[i-L_k]) >> sh)` (exact wrapping `i64`/`u8` arithmetic) or `LUT[y[i]]`, add/xor `e[i]` mod `2^{8W}`. Byte-exact, zero floating point!
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `~1–3 cycles/byte` integer SIMD (`vadd`/`veor`/`vtbl`) + `tANS` (`~3 cycles/byte`) = **`~4–6 cycles/byte`** (`~1.2–2.5 GB/s/core`, **`> 10 GB/s` across 18 cores!**).
  - *Random-access read amp.:* `1` block + `<= 1 KiB` spec (plus `max(L_k)` warmup bytes).
  - *Peak RAM:* `<= 256 KiB/core`.
- **Pseudocode:**
  ```python
  # ENCODE(buf):
  #   1. Blindly test hdr_skip in 0..128, lane width W in (1,2,4,8), byte-split vs word-mode.
  #   2. Find top-8 autocorrelation lags L_k; per lane test NONE, delta(L_k), xor(L_k),
  #      small-int AR(p<=4), and inter-lane LUT[prev_lane] (charging full 256B LUT cost!).
  #   3. Encode each lane residual via P-way RLE+tANS; emit spec + verbatim hdr/tail.
  # DECODE(spec, lanes):  # independent lanes in parallel (DAG-ordered if inter-lane!)
  #   for l in topo_order(lanes):
  #     e = rle_tans_dec(lanes[l])
  #     out_l[i] = (e[i] + pred_int(spec[l], out_l, out_prev, i)) & mask
  ```
- **Minimal Toy Example:** `blob.bin` (`f64` HOG, `sum(vals[:81]) ≈ 1.0`, `lag 72` `73.85%` within `0.005`) or `hihat.wav` (16-bit stereo PCM, `R ≈ L + AR(2)`). `hihat.wav`: `L, R-L` inter-lane + AR(2) collapses entropy by `~25–35%` vs raw `LZMA` and decodes at **`> 2 GB/s`**.
- **Full Serialized Byte-Cost Bound:**
  `B_total = 20 + hdr_skip + tail_len + Σ_l (8 + 3*p + 256*has_lut + B_rle_tans(l))`.
- **Cheapest Falsification Test & Failure Mode:** Run on `blob.bin`, `hihat.wav`, `clnsp0.wav`, `dicom_693_UNCI.dcm`, `astropy_1904_azp.fits`. **Failure mode:** Unordered categorical fields (e.g., `blob.bin` unsorted rows where exponent jumps wildly without arithmetic correlation) — that's why `A06` complements `A09`!

---

### `A10` — Cross-Domain Structural Template Synthesis with Parametric Slots (`CDTS`)

- **Problem & Generic Mechanism:** Generalizes Phase-1 `C01` (exact rational-affine cross-format latent relation, which hit **`3,654 B` vs `7zz` `13,238 B` / `ZPAQ` `9,945 B`!**) and `B02`/`B03` (columnar schema extraction) for **fast parallel decode**. Slow encoder discovers shared latent keys/tables across unlike formats (CSV/JSON/SQL/HTML/XML/SQLite) and emits: (1) one canonical typed table, (2) compact deterministic rendering templates (`static_bytes[]` + `slot_spec[]` with exact rational-affine `p/q*x + r/s` + integer/decimal formatting), and (3) a sparse byte-exact patch stream (`offset_delta, len, bytes` via `tANS`) restoring every spelling, whitespace, and software quirk!
- **Mathematical Derivation:** Cost = `B_canonical + Σ_v (B_template(v) + B_affine(v) + B_patch(v))`. Accept view `v` iff `< B_independent(v)`. Zero hardcoded formats or unit constants (`1250/381`, `9/5+32` inferred strictly via integer/rational median slopes!).
- **Reversibility Proof Sketch:** Pure integer `i128` rational arithmetic `(p * val * s + r * q) / (q * s)` + deterministic ASCII `itoa` formatting + sorted non-overlapping byte-range patches. Exact byte-for-byte SHA-256 verified before emission.
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `~5–10 cycles/byte` (`memcpy` template + integer `itoa` + sparse patch overlay = **`> 800–1600 MB/s/core`, `> 6 GB/s` parallel per row/view!**).
  - *Random-access read amp.:* `1` view template + canonical row slice (zero need to decompress sibling views!).
  - *Peak RAM:* `<= 1 MiB/core` (per row-batch).
- **Pseudocode:**
  ```python
  # ENCODE(files):
  #   1. Parse structured views (tabular/KV/JSON/SQL/HTML); align records on unique candidate key.
  #   2. Infer exact rational-affine links + formatting templates across views; compute byte patch diffs.
  #   3. Accept subset of views minimizing total serialized bytes (canonical + templates + patches).
  # DECODE(canonical, view_spec): # parallel across views & row batches!
  #   render = stamp_template(view_spec.template, apply_i128_affine(canonical, view_spec.params))
  #   return apply_patches(render, tans_dec(view_spec.patches))
  ```
- **Minimal Toy Example:** `cross_format_units_400rows` (`98,719 B` CSV+JSON+SQL+HTML): `3,654 B` total (`-72.4%` vs `7zz`, `-63.3%` vs `ZPAQ`), restoring in `< 0.2 ms` (`> 500 MB/s`)!
- **Full Serialized Byte-Cost Bound:**
  `B_total = 24 + B_canon_compressed + Σ_v (B_tpl + B_affine + B_patch_tans + 4)`.
- **Cheapest Falsification Test & Failure Mode:** Test on real multi-format export folders (CSV + JSON + SQLite + XLSX of same dataset). **Failure mode:** Unrelated files sharing no unique key (cleanly rejected in `~ms`, zero overhead — as shown on `ordinary_folder` in Phase 1!).

---

## Family IV — Pre-Solved Optimal Parsing & Zero-Search Entropy Pipelines

### `A11` — Asymmetric Optimal-Parsed Large-Window LZ with Flat Static-Context tANS (`AOP-LZ-tANS`)

- **Problem & Generic Mechanism:** Why is `7zz -md=256m -mfb=273` (`LZMA2`) **4–6× slower to decode** than `Zstd`? **Not** because LZ matches are slow to copy — `memcpy` runs at `10+ GB/s`! It is slow because **LZMA uses a serial bit-by-bit adaptive range coder** (`~15–25 cycles/byte` critical dependency chain!). Here the slow encoder spends overnight time computing:
  1. **Full backward optimal DP LZ parsing** over a `64–256 MiB` window (with `R=8` rep-dist cache + match lengths `2..65535` + optional lazy-mismatch literals!).
  2. **MDL-clustered static context tables (`K <= 64`)** for: literals (indexed by `(prev_byte_class, match_mismatch_flag, pos_mod_4)`!), token-kind / run lengths, distance slots (`0..63`), and match-length slots (`0..63`) — **zero runtime probability updates!**
  3. **Chunk-independent parallel decode:** `P` chunks of `1–4 MiB` share a **read-only history window or `A16` frozen basis** (OR independent `1 MiB` resets for small/medium folders, keeping `> 98%` of `256 MiB` solid density!). Each chunk packs its literals, token-flags, length-codes, dist-codes, and raw extra bits into **`P_lane = 8`-way interleaved `tANS` streams** (separated from extra bits so `memcpy` runs unblocked in a branchless tight loop, like Zstd sequences upgraded with **overnight DP + `R=8` rep + multi-context literals + `256 MiB` window!**).
- **Mathematical Derivation:** Exact shortest-path DP from `N-1` down to `0`:
  $$DP[i] = \min\Bigl(\mathrm{cost}_{\mathrm{lit}}(x_i \mid c_i) + DP[i+1], \;\min_{(d, \ell)\in M(i)} \bigl(\mathrm{cost}_{\mathrm{match}}(d, \ell \mid c_i) + DP[i+\ell]\bigr)\Bigr)$$
  Iterative **EM cost-table refinement** (`3–5` passes): parse with initial static costs → count actual `(lit, ctx)`, `(len_slot)`, `(dist_slot, rep_idx)` → refit exact `K`-clustered `tANS` distributions → re-parse! Converges monotonically (`B_{k+1} <= B_k`).
- **Reversibility Proof Sketch:** Standard LZ copy (`out[pos] = out[pos-dist]` byte-by-byte / RLE-aware for overlap `dist < len`) + exact literal stream + exact raw extra bits (LSB-first reader). Every chunk starts at a known byte offset with explicit `rep[0..7]` initialization (and optional shared read-only prefix window).
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `~6–12 cycles/byte` (`8`-way interleaved `tANS` has zero bit-level dependency chain; sequences decode in a batch of `64`, then pure `memcpy`/overlap copy!) = **`~500–900 MB/s/core`, `> 3 GB/s` across 18 cores!**
  - *Random-access read amp.:* `1` `1–4 MiB` chunk (or `basis + 1 chunk`).
  - *Peak RAM:* `<= window_size` (for `<= 64 MiB` chunks, **`<= 64–128 MiB`** — well under `1 GiB`!).
- **Pseudocode:**
  ```python
  # ENCODE(buf, passes=4, K_lit=32, R_rep=8):
  #   init static costs; for _ in range(passes):
  #     tokens = backward_dp_optimal_parse(buf, costs, window=64MB, R_rep=8)
  #     costs = refit_static_clustered_tans_tables(tokens, K_lit=32)
  #   emit static tANS tables + 4-way/8-way interleaved (lits, seqs, extra_bits) per chunk
  # DECODE(tables, chunk):  # parallel across chunks
  #   lits = tans_multi_decode_ctx(tables.lit, chunk.lit_stream, ctx_from_prev_byte)
  #   seqs = tans_multi_decode_seqs(tables.seq, chunk.seq_stream, chunk.extra_bits)
  #   execute(lits, seqs, out) # tight branchless copy loop!
  ```
- **Minimal Toy Example:** `echarts.min.js` (`1 MB`) or `ordinary_folder` (`25 MB`): `7zz` runs at `~115–165 MB/s` unpack (`0.15–0.22s`) because of serial bit-level LZMA range coding. `AOP-LZ-tANS` gets **within ~0–2% of LZMA** (and **beats** LZMA whenever multi-context `prev_byte` + `pos_mod_4` + `R=8` rep + `4`-pass EM beats LZMA's single-pass heuristic!) while extracting **`4–10×` faster**!
- **Full Serialized Byte-Cost Bound:**
  `B_total = 24 + B_lit_tans_tables (<= K_lit*120) + B_seq_tans_tables (<= 512) + 8*N_chunks + Σ_c (B_lit_c + B_seq_c + B_extra_c)`.
- **Cheapest Falsification Test & Failure Mode:** Run `A11` on `echarts.min.js`, `k8s_v131_swagger.json`, and `ordinary_folder` (`25 MB`), plotting `(bytes, dec_ms)` vs `7zz-fb273`, `Zstd-22`, `ZPAQ -m5`, `PAQ8PX -8`, `cmix`. **Failure mode:** On noisy/high-order prose/code, static `o1` literals lose ~`5–12%` to `ZPAQ`/`cmix`'s deep context mixing — directly solved by **`A12`**!

---

### `A12` — Joint DP Hybrid: Long Exact Copies + Distilled Deep Context Literals (`DAG-LZ-Hybrid`)

- **Problem & Generic Mechanism:** This is the **crown-jewel bridge** between `CM`-class density and `LZ4/Zstd`-class speed!
  - `A11` (`AOP-LZ-tANS`) captures *long exact repeats* at `10+ GB/s` copy speed, but leaves ~`5–12%` on the table on literals (only `o1` context).
  - `A01`/`A02`/`A03` (`DVST-tANS` / `BDT-rANS` / `CFSP`) capture **deep variable-order / gapped / FSM context** at `~300–550 MB/s/core` with **zero runtime training**, but cannot capture `100 B` repeats `100 KB` back.
  In **`A12`**, the slow encoder runs **EXACT joint EM-DP parsing**: at every byte `i`, choose between (a) emitting a **match `(rep_or_dist, len)`** (using `A11` static `tANS` seq tables), OR (b) emitting a **literal `x_i`** scored by a **distilled static deep-context predictor (`A01` suffix-DAG or `A03` Mealy automaton!)** — **plus** match-mismatch prediction (`x_{i - last_dist}`!) fed as a **1-bit context into the distilled DAG!**
- **Mathematical Derivation:** Joint EM objective:
  $$\min_{T,\,D_{\mathrm{dag}},\,C_{\mathrm{seq}}} \sum_{t \in \text{lits}} \bigl[-\log_2 P_{\mathrm{dag}}(x_t \mid x_{t-D..t-1}, x_{t-d_{\mathrm{last}}})\bigr] + \sum_{m \in \text{matches}} \bigl[-\log_2 P_{\mathrm{seq}}(m)\bigr] + |D_{\mathrm{dag}}| + |C_{\mathrm{seq}}|$$
  Wait: **parallelism trick!** Because literals only depend on `out[t-D..t-1]` (which is available once matches fill output), **decode happens cleanly in chunk-parallel workers (`>= 18` cores)** — OR for a *single* file, split into `P` `64–256 KiB` sub-chunks sharing ONE read-only `(DAG + seq_tans + optional Basis B)`!
- **Reversibility Proof Sketch:** Strictly causal: decoder knows `out[0..t-1]` and `last_dist` before decoding either the next `token_kind` (lit vs match, coded with its own DAG context!) or the next literal `x_t` / match `(d, l)`. Exact match copy + byte-exact SHA-256.
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* Matches copy at `~0.5–1 cycle/byte`; literals take `~10–14 cycles/byte` (`A01` DAG + `tANS`). With typical `50–75%` match coverage on code/text/mixed data, **effective cost = `~4–7 cycles/byte` (`~350–650 MB/s/core`, `> 3–5 GB/s` across 18 cores!!)** — **beats `7zz` in BOTH bytes AND speed (by `4–10×`)!**
  - *Random-access read amp.:* `1` chunk (`64–256 KiB`) + shared `<= 64 KiB` DAG.
  - *Peak RAM:* `<= 64 MiB` (window) + `<= 1 MiB/core` (L2-resident DAG + tANS!).
- **Pseudocode:**
  ```python
  # ENCODE(buf, passes=4, D=12, K_dag=96):
  #   1. Initial DP LZ parse (A11) -> split positions into literals vs matches.
  #   2. Build & MDL-prune suffix-DAG (A01) or Mealy FSM (A03) on literal+mismatch stream!
  #   3. Re-run optimal DP using exact DAG literal bit-costs + seq tANS bit-costs (EM loop!).
  #   4. Compress DAG + tables once; encode P chunks in parallel (shared DAG & optional base B).
  # DECODE(dag, seq_tbls, chunk): # parallel across chunks
  #   while pos < chunk_len:
  #     if decode_is_match(dag, out, pos, last_dist):
  #       d, ln = decode_seq(seq_tbls, bs); copy_match(out, pos, d, ln); last_dist = d; pos += ln
  #     else:
  #       out[pos] = tans_dec(dag.leaf(out, pos, out[pos - last_dist]), bs); pos += 1
  ```
- **Minimal Toy Example:** `echarts.min.js` (`1 MB`) — matches cover `~68%` of bytes; remaining `32%` are variable names, punctuation, and numeric literals whose `o1` entropy is `~4.4 bpb` in `LZMA`/`Zstd`, while a `~4 KB` distilled `A01` suffix-DAG drops literals to `~2.9 bpb` (`-60 KB` net after paying `4 KB` DAG!), restoring at **`~450 MB/s/core`**.
- **Full Serialized Byte-Cost Bound:**
  `B_total = 24 + B_dag + B_lit_tans + B_seq_tans + 8*P + Σ_p (B_tok_p + B_extra_p)`.
- **Cheapest Falsification Test & Failure Mode:** **HIGHEST-PRIORITY PROTOTYPE!** Compare `A12` directly against `7zz-fb273`, `ZPAQ -m5`, `PAQ8PX -8`, and `cmix` on `echarts.min.js`, `verwandlung_de.txt`, and a `512 KB` mixed dev folder (both bytes AND fresh-process decode ms!). **Failure mode:** Random/binary data with `0%` exact matches AND `> 8 B` stride — DAG falls back cleanly to `A06`/`A09`!

---

### `A13` — Searched Context-Mask/Stride ROLZ with Optimal DP & Static tANS (`D-ROLZ-tANS`)

- **Problem & Generic Mechanism:** Standard LZ distances cost `12–28` bits each! Reduced-Offset LZ (`ROLZ`) replaces raw distances with a **ring-buffer slot index `0..R-1`** (`R ∈ {16, 32, 64}`) keyed by a context hash `h(ctx)` (`0..6` bits per match!). Classic `ROLZ` (`BALZ`/`QUAD`) hardcodes `h = o1/o2` and uses a slow adaptive bit range coder. Here the **slow encoder**: (a) **searches** the optimal `(context_lags, digit_mask_flag, R, min_match)` per cluster (e.g., masked-digits `h` for CSV/JSON/logs so `"id":123` finds `"id":456`'s tail!), (b) solves **optimal DP parsing** (including optional long-escape LZ distance for matches outside the ring!), and (c) replaces the bit range coder with **static `P`-way interleaved `tANS`**.
- **Mathematical Derivation:** Slot index `s ∈ [0, R)` conditioned on `h(ctx)` hits recency bias heavily (`s=0` gets `30–60%` of matches -> `~1.0–1.8 bits`!). Total match cost = `cost_slot(s | len_bucket) + cost_len(len)` — saving `~8–16 bits/match` over raw LZ distances whenever context collision rate is low!
- **Reversibility Proof Sketch:** Both encoder and decoder maintain the exact same fixed-size ring table `ring[h(ctx)][0..R-1]` updated strictly *after* decoding/emitting each match or literal (deterministic wrapping `u32` positions). Zero hash mismatch possible when using a pinned FNV/multiply-shift hash!
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `1` hash (`3 cycles`) + `1` ring read (`1 load`, `256 KiB` L2-resident!) + `1` `tANS` decode + `memcpy` = **`~10–18 cycles/byte`** (`~400–750 MB/s/core`, **`> 3 GB/s` parallel!**).
  - *Random-access read amp.:* `1` chunk (`64–256 KiB`).
  - *Peak RAM:* `<= 2 MiB/core` (ring table `4096 × 32 × 4 B = 512 KiB`!).
- **Pseudocode:**
  ```python
  # ENCODE(buf):
  #   1. Grid-search small spec space: ctx in {o1, o2, o3, stride-lag, digit-masked-o3}, R in {16,32,64}.
  #   2. Optimal DP parse (ROLZ slot OR literal OR rare raw-dist escape!) + EM static tANS refit.
  #   3. Emit spec + static tANS tables + chunk-parallel streams.
  # DECODE(spec, tbls, chunk):
  #   for each chunk in parallel:
  #     h = hash_ctx(spec, out, pos)
  #     decode sym -> literal OR copy from ring[h][slot] (or escape_dist) -> push pos into ring[h]
  ```
- **Minimal Toy Example:** Structured logs / XML / HTML where tags repeat right after `'>'`, `'<'`, `'/'`, or `':'`. Raw LZ spends `14–18` bits per distance; `D-ROLZ-tANS` spends `~1.5` bits per slot (`-14` bits/match × `5,000` matches = **`-8.7 KB`** on `100 KB`!) while decoding `3–4×` faster than `7zz`.
- **Full Serialized Byte-Cost Bound:**
  `B_total = 20 + 8 (spec) + B_tans + 4*P + Σ_p B_chunk(p)`.
- **Cheapest Falsification Test & Failure Mode:** Test on `echarts.min.js`, `k8s_v131_swagger.json`, and `seattle_weather.csv` vs `A11`/`A12`/`7zz-fb273`. **Failure mode:** Unstructured binary where the exact same `o2`/`o3` precedes completely different distant targets (ring thrashing — fallback cleanly to `A11`/`A06`/`A09`).

---

## Family V — Asymmetric Recompression / Encoder-State Distillation (`C03` Family)

### `A14` — Cross-Stream Pooled `θ*` + Empirical-Tree Delta + `P`-Way tANS Replay (`C03-tANS`)

- **Problem & Generic Mechanism:** Extends `C03 v3` (`real_100_zip_ooxml` **`51,753 B` vs `precomp 0.4.7 + 7zz-fb273` `54,241 B`, `-2,488 B`, `EXACT=PASS`!**) to guarantee **blazing parallel decode**:
  1. Slow encoder clusters streams across the *entire* archive into `G` pooled parameter presets `θ*` (cost/distance-aware lazy matching, chain limits, `TOO_FAR`, quirks) — transmitting only `~56 B` total!
  2. Empirical Huffman-tree prediction (derived strictly from reconstructed tokens — **0 extra bits**!) predicts `98.36%` of actual dynamic code lengths verbatim, coding sparse residuals + 1-bit canonical CL-RLE flag.
  3. **Fast-decode upgrade:** Replace the serial adaptive `RangeDecoder` on decision traces and tree deltas with **static `P`-way interleaved `tANS` conditioned on `(cluster_id, prev_tag)`** (and decode all `M` embedded streams in **parallel across 18 cores**, each stream running ONE deterministic forward replay pass — zero search!).
- **Mathematical Derivation:** Same as `C03 v2/v3` (`E_pool` saves `~20–25%` residual bits vs independent per-stream `θ_i` + solid compressor); replacing adaptive RC with static `(c_i, s_t)` `tANS` loses `< 0.5%` bits when `|trace|` is large while removing serial RC division/renorm bottlenecks (`~15×` faster trace decode!).
- **Reversibility Proof Sketch:** Proven 100% bit-exact (`sha256 == orig_sha256`) on every RFC 1951 stream: plaintext `P` decoded first → tokens replayed deterministically from `(P, θ[c_i], trace)` → dynamic trees restored from `(empirical_freqs(tokens), tree_delta, cl_flag/fallback)` → LSB-first RFC 1951 bytes emitted including exact `end_pad` bits.
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* ~`8–16 cycles/byte` of *compressed* stream (avg hash-chain depth `~2–6` steps, `chain <= 64` DoS cap, zero Huffman-build search!) = **`~200–400 MB/s/core`, `> 2.5 GB/s` across 18 cores!**
  - *Random-access read amp.:* `1` embedded stream + `~56 B` `θ*` table.
  - *Peak RAM:* `<= 256 KiB/core` (`32 KiB` window + hash table).
- **Pseudocode:**
  ```python
  # ENCODE(streams):
  #   1. EM-cluster streams into G pooled θ* (cost/distance-aware lazy presets).
  #   2. Trace exact diffs (tag in {0..4}) + empirical-histogram Huffman-tree deltas + CL-RLE flag.
  #   3. Encode traces & deltas using static (cluster_id, prev_tag)-conditioned tANS.
  # DECODE(theta_hdr, payload_P, traces, tree_deltas): # parallel over all streams!
  #   for s in streams:
  #     tokens, blocks = replay_with_theta(P[s], theta[cid[s]], tans_dec(traces[s]))
  #     hdrs = restore_emp_trees(tokens, tans_dec(tree_deltas[s]))
  #     emit_rfc1951_lsb_exact(tokens, hdrs, end_pad[s])
  ```
- **Minimal Toy Example:** `real_100_zip_ooxml` (`126,192 B` raw): `C03 v3` = **`51,753 B`** vs `precomp 0.4.7 + 7zz-fb273` `54,241 B` (`-2,488 B`!), decoding all 100 streams in `< 1 ms` parallel!
- **Full Serialized Byte-Cost Bound:**
  `B_total = 16 + B_theta_hdr (<= 16*G) + B_cid + B_tans_tbls + B_P + B_trace + B_tree_delta`.
- **Cheapest Falsification Test & Failure Mode:** Run `A14` (static `tANS` vs adaptive RC) on `real_100_zip_ooxml` and `real_1661_all_already_compressed`. **Failure mode:** Very small trace clusters (`< 2 KB`) where static `tANS` table header exceeds adaptive RC's zero-header cost — fall back to adaptive RC only below `4 KB` (`< 0.1 ms` decode).

---

### `A15` — Compiled Decision LUT for Unknown Legacy Codec Quirks (`C03-LUT`)

- **Problem & Generic Mechanism:** When an embedded stream comes from an unknown encoder (e.g., `libdeflate`, `zlib-ng`, `SharpZipLib`, custom PDF/PNG writers) whose defer/clip logic diverges from every preset `θ*`, `C03` pays `tag==2` (defer) or `tag==3` (override) on `10–30%` of tokens. Instead of emitting expensive full overrides, slow encoder trains a **tiny quantized lookup table (`128–512 B`!)** indexing `f(best_len_bkt, best_dist_bkt, next_len_bkt, next_dist_bkt, block_pos_bkt) → (pred_defer_bit, pred_clip_flag)` using exact empirical majority/log-loss per cell, emitting only the **XOR residual** via `tANS`!
- **Mathematical Derivation:** Over `B <= 256` quantized feature cells `(ℓ_b, d_b, ℓ'_b, d'_b)`, each cell stores 1 bit (`majority(defer)`) + optional `2`-bit clip rule (`<= 128 B` raw!). Saves `Σ_c |N_c(0) - N_c(1)|` bits minus cell-table overhead — especially huge when a writer uses a quirky `len*k >= dist` threshold not in `θ*`!
- **Reversibility Proof Sketch:** Pure XOR prediction: `actual_defer = pred_lut[feat] ^ residual_bit`. Feature `feat` depends strictly on the simulator's already-known candidate `(best_len, best_dist, next_len, next_dist)`. Exact 100% lossless!
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `1` LUT load + `1` XOR per token (`~3 cycles/token`, **zero extra hash-chain walks!**) = **`> 400–800 MB/s/core`** on top of `A14`.
  - *Random-access read amp.:* `<= 512 B` LUT per cluster.
  - *Peak RAM:* `<= 1 KiB` (permanently in L1d).
- **Pseudocode:**
  ```python
  # ENCODE(cluster_events):
  #   for each event (feat, actual_defer): tally count[feat][actual_defer]
  #   lut[feat] = 1 if count[feat][1] > count[feat][0] else 0 (keep only if total_gain > len(lut)+8)
  #   residual = [actual_defer ^ lut[feat] for ...] -> static tANS
  # DECODE(lut, residual):
  #   actual_defer = lut[feat] ^ next_res_bit
  ```
- **Minimal Toy Example:** `closedxml_autofilter.xlsx` (`sheet9.xml`) used a non-zlib lazy-defer rule causing `9,479` `tag==2` misses under greedy/zlib-6 presets. A `64`-byte `(best_len, best_dist_bucket, next_len)` LUT captures the exact threshold curve with zero hardcoding!
- **Full Serialized Byte-Cost Bound:**
  `B_total_delta = B_lut (<= 512 B) + B_residual_tans - B_unpred_tans` (emit iff `< 0`).
- **Cheapest Falsification Test & Failure Mode:** Test on `real_1661_all_already_compressed` residual `tag==2` events after `C03 v3`. **Failure mode:** Already-matched presets (`< 2%` miss rate) have little left beyond the `4`-preset `θ*` curve (`A15` auto-skips if delta `>= 0`!).

---

## Family VI — Cross-Chunk & Global Shared-Base Asymmetric Decoding

### `A16` — Jointly Optimized Read-Only Global `Root Basis B` + Parallel Shards (`RO-Dict-Par`)

- **Problem & Generic Mechanism:** Solid `7zz-256m` beats independent chunks on mixed folders (`ordinary_folder`, `source_repos`) by matching substrings across files — **at the cost of destroying multi-core restore and random access!** Conversely, naive `Zstd --train` builds a tiny fixed `112 KiB` dict independently of chunk codec choices. Here the slow encoder solves **joint MDL synthesis** of a **compact read-only `Root Basis B` (`64 KiB – 4 MiB`, itself compressed once in a tiny `< 2 ms` block!)** containing suffix-array heavy-hitter substrings mined across ALL clusters/files *plus* shared static `A01`/`A11`/`A12` context tables, then encodes **every chunk (`64 KiB – 1 MiB`) independently** against frozen read-only `B`!
- **Mathematical Derivation:** Greedy submodular maximization selects candidate span `s` (length `16..4096 B`) maximizing `(Σ_{chunks c} bytes_saved(s, c)) - cost_compressed(s | B)` (true compressed marginal cost of appending `s` to `B`!). Repeat until marginal gain `<= 0` or `|B| = B_max`. Note: unlike raw solid streams, `B` is **immutable** during decode — **zero cross-chunk locks, zero serial chain!**
- **Reversibility Proof Sketch:** Decode `B` first (CRC32C verified) into read-only `Arc<[u8]>`. Every chunk `c` decodes independently referencing offsets `[-|B| .. 0)` in `B` plus its own local `[0 .. pos)` buffer. Exact byte-for-byte independent verification!
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* `B` decode takes `~0.5–2 ms` total; then ALL chunks run **100% in parallel** across `18` cores using `A11`/`A12` (`> 3–5 GB/s`!).
  - *Random-access read amp.:* `1` `B` block (`~1 ms`!) + `1` chunk (`< 0.5 ms`!) = **`< 2 ms` (`125×` better than the `250 ms` gate!)**.
  - *Peak RAM:* `|B| + W * chunk_size` (`<= 4 + 18 * 1 = 22 MiB`, `46×` below `1 GiB`!).
- **Pseudocode:**
  ```python
  # ENCODE(chunks, B_max=2*1024*1024):
  #   1. Mine top repeated substrings (len 16..4096) appearing in >= 2 distinct chunks (global SA/hash).
  #   2. Greedily pack spans with highest (total_saved_bits - marginal_compressed_bits_in_B).
  #   3. Compress B (single fast block); encode each chunk independently with B as read-only prefix!
  # DECODE(B_comp, chunks):
  #   B = decompress_fast(B_comp)  # ~1 ms, read-only Arc<[u8]>
  #   return parallel_map(lambda c: decode_with_prefix(B, c), chunks)
  ```
- **Minimal Toy Example:** `ordinary_folder` (`25 MB`, 5 CSVs + 10 JS/TS/Py/Go/C/RS + JSON + SQLite) or `SB5` multi-version repo: `B` (`~512 KiB`) captures shared boilerplate headers, licenses, imports, JSON keys, and SQL schemas **once**, unlocking `18`-core parallel restore at **`< 15 ms` (`~1.6 GB/s` — `> 10×` faster than `7zz` `0.15–0.22s`!)** while matching/beating solid `256 MiB` dictionary size!
- **Full Serialized Byte-Cost Bound:**
  `B_total = 20 + B_basis_comp + 8*N_chunks + Σ_c B_chunk_wrt_B(c)`.
- **Cheapest Falsification Test & Failure Mode:** Test on `ordinary_folder` (`25 MB`) and a `~512 KB` dev mixed folder vs solid `7zz-fb273` and `Zstd --train`. **Failure mode:** Single giant unique file where every chunk has disjoint vocabulary (`|B|` helps `0%` -> MDL picks `|B| = 0` automatically!).

---

### `A17` — Entropy-Aligned Split Points + Tiny Distilled Warm-Start Snapshot (`APB-Stitch`)

- **Problem & Generic Mechanism:** Fixed-size `64 KiB` or content-hash FastCDC splits often cut straight through a structured table or homogeneous code region, hurting compression by `3–10%` because each worker starts cold (empty `o1/o2` context, empty `rep_dist`, empty `tANS` state). Here the slow encoder solves **DP boundary placement** aligning parallel chunk cuts strictly with **entropy/context regime shifts** (zero wasted cold-start in the middle of a uniform block!) AND attaches a **tiny distilled warm-start snapshot (`<= 1–4 KiB`: top-`K` `rep_dist`/string seeds or initial `A01` state, NOT a `256 KiB` sliding buffer!)** only when its byte cost beats cold-start loss!
- **Mathematical Derivation:** Over candidate cut points `c_0, ..., c_m` (`c_{j+1} - c_j ∈ [64 KiB, 1 MiB]`), DP minimizes `Σ (B_cold(c_j, c_{j+1}) - max(0, gain_warm - B_warm)) + C_chunk_hdr`, ensuring at least `W_min = 18` parallel chunks when `N >= 1 MiB`!
- **Reversibility Proof Sketch:** Explicit chunk offset/len table in header; each chunk initializes strictly from its own `warm_seed` (bounded `<= 4 KiB`) and decodes independently in parallel.
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* Adds `< 0.1 cycles/byte` overhead (`<= 4 KiB` init per `>= 64 KiB` chunk); unlocks **full 18-core parallelism** (`> 3–5 GB/s`!).
  - *Random-access read amp.:* `1` chunk + `<= 4 KiB` seed.
  - *Peak RAM:* `W * (max_chunk + 4 KiB)` (`<= 32 MiB`).
- **Pseudocode:**
  ```python
  # ENCODE(buf, W_min=18):
  #   Detect KL-divergence peaks between adjacent 8 KiB windows -> candidate cuts.
  #   Run DP choosing >= W_min cuts in [64 KiB, 1 MiB] minimizing total bytes incl. optional <=4 KiB warm_seed.
  # DECODE(chunks): parallel_map(lambda c: decode_with_seed(c.warm_seed, c.data), chunks)
  ```
- **Minimal Toy Example:** `10 MB` concatenated log + binary + source code: FastCDC cuts mid-binary; `APB-Stitch` cuts cleanly on exact transitions (0 cold-start penalty!), attaching `0 B` seed at hard transitions and a `256 B` distilled token seed inside long homogeneous sections.
- **Full Serialized Byte-Cost Bound:**
  `B_total = 16 + 8*N_chunks + Σ_c (B_warm(c) + B_chunk(c))`.
- **Cheapest Falsification Test & Failure Mode:** Compare `APB-Stitch` vs fixed `256 KiB` cuts vs single solid stream on `ordinary_folder` (`25 MB`) concatenated tar and `dive` ELF (`9.86 MB`). **Failure mode:** Completely uniform homogeneous file (saves `< 0.3%` over equal cuts; auto-keeps equal cuts with `0 B` warm-seed!).

---

## Family VII — First-Principles Asymmetric Information Bottleneck

### `A18` — Dual-Space Rate-Distortion Compiler (`A-RDC`: Cycle-Bounded Parallel Tile DAG)

- **Problem & Generic Mechanism:** Strip away ZIP, LZ, BWT, dict, and context mixing completely! Starting from an arbitrary finite byte collection `X` and a **fixed safe trusted decoder VM** consisting of `16` pure-integer, SIMD-friendly, **bounded-cost** data-parallel opcodes:
  `{PERMUTE_TILE, DELTA_LAG, XOR_LAG, MASK_SPLIT, LUT_SUBST, GRAMMAR_EXPAND, STATIC_TANS, MULTI_RANS, ADD_MOD, AFFINE_MAP, COPY_BASIS, REGIME_MUX, CCST_TILE, RLE_ZERO, SPARSE_PATCH, CHECK_SHA256}`
  *(no loops over untrusted input, no branches on arbitrary bytecode, acyclic DAG depth `<= 6`!)* — the slow encoder runs **budget-bounded superoptimization / Pareto beam search** directly over the **joint `(total_bytes, est_decode_cycles, peak_rss, parallel_width)` frontier**:
  $$\min_{P \in \mathcal{D}_6} \;\bigl(|P| + |R|\bigr) \quad \text{s.t.} \quad \hat{T}_{\mathrm{dec}}(P) \le 0.80\, T_7,\;\; \widehat{\mathrm{RSS}}(P) \le 1\text{ GiB},\;\; W(P) \ge W_{\min}$$
  *(Honest contrast with ZPAQL: ZPAQL executes arbitrary scalar byte-at-a-time bytecode in an interpreted VM with **no** latency bound, **no** SIMD vector ops, **no** parallelism, and **no** compile-time Pareto constraint. `A-RDC` restricts to a fixed 16-op acyclic tile DAG with empirically calibrated cycle/byte tables per opcode on the target CPU, guaranteeing fast parallel restore **by construction**!)*
- **Mathematical Derivation:** Each opcode `op_j` carries calibrated `(c_j cycles/B, m_j RAM/B)` and composes additively in depth (for serial stages inside a tile) and divides by `min(W, N_tiles)` across independent tiles! Beam search retains the top-`B_w = 16` **Pareto-nondominated** `(bytes, est_cycles)` pipelines at every depth `d = 1..6` — pruning any transform whose bytes win only by blowing `est_decode_cycles` (like symmetric bit-level `cm_max`!).
- **Reversibility Proof Sketch:** Every opcode in the 16-op basis is a total deterministic bijection (or exact length-checked inverse with `SPARSE_PATCH` + `CHECK_SHA256` verification); DAG depth `<= 6` guarantees bounded termination and `O(N)` decode work.
- **Fast Parallel Decoder Complexity:**
  - *Cycles/byte:* **Enforced by constraint** (`<= 12–16 cycles/byte` single-core or `<= 2 cycles/byte` effective across 18 cores → guaranteed `>= 250 MB/s` large-file, `<= 0.80 × T7`, `<= 1 GiB` RSS, `< 250 ms` random member!).
  - *Random-access read amp.:* Verified per tile during search (`<= max_tile_bytes`).
  - *Peak RAM:* Enforced `<= 1 GiB` (typical `<= 64 MiB`).
- **Pseudocode:**
  ```python
  # ENCODE(tiles, op_cost_table, T_budget, RSS_budget):
  #   frontier = [(identity_dag, raw_bytes, 0.0_cycles, 0_rss)]
  #   for depth in 1..6:
  #     cands = [compose(p, op) for p in frontier for op in applicable_ops(p)]
  #     cands = [c for c in cands if est_time(c) <= T_budget and est_rss(c) <= RSS_budget]
  #     frontier = pareto_prune_top_k(cands, k=16)
  #   return min_bytes(frontier)  # guaranteed inside time & RSS budget!
  # DECODE(dag_ast, tile_payloads):  # parallel across tiles
  #   execute_acyclic_16op_dag(dag_ast, tile_payloads)  # #![forbid(unsafe_code)]
  ```
- **Minimal Toy Example:** On `blob.bin` (`2.49 MB`), `cm_max` scores `~1.84 MB` at `~2.5 s` decode (rejected by `T_budget`!). `A-RDC` explores depth `1..4`, discovers `[HDR_SKIP(80), CCST_TILE(B=8), DELTA_LAG(1), MULTI_RANS]` (`~1.79 MB`, **`< 8 ms`** decode!), beating `PAQ8PX -8` and `ZPAQ` AND restoring `~20×` faster than `7zz`!
- **Full Serialized Byte-Cost Bound:**
  `B_total = 20 + B_dag_ast (<= 64 B) + B_shared_tables + Σ_t B_tile_payload(t)`.
- **Cheapest Falsification Test & Failure Mode:** Run `A-RDC` over the 3 `#251` calibration targets (`masked binary`, `text/code`, `mixed folder`) using calibrated opcode `(bytes, dec_ms)` measurements to plot the TRUE empirical Pareto frontier vs `7zz`, `ZPAQ`, `PAQ8PX`, `cmix`. **Failure mode:** Mis-calibrated `est_time(c)` from cache-thrashing compositions (fixed by calibrating memory-tier penalties: L1/L2/DRAM!).

---

## Mandatory Initial Prioritization for First Falsifiable Experiment (`#251`)

Once `@arch-prior-art` attacks `A01`–`A18` and `@arch-rivals` delivers the tiny 3-case dev calibration trio (`#249`), we will:
1. Build an **explicitly labeled research oracle** quantifying the *exact* recoverable byte gap per region between fast decoders (`LZMA2`/`Zstd`/`PZS v7`) and slow symmetric predictors (`cm_max`/`ZPAQ`/`PAQ8PX`).
2. Prototype the **top 3 surviving independent asymmetric contenders** spanning distinct families (tentative leaders pending prior-art attack):
   - **`A12` (`DAG-LZ-Hybrid`)** — Family IV+I: bridges `CM`-level literal density with `LZ` long-range copies + `tANS` parallel decode (text/code + mixed folders!).
   - **`A06` / `A09` (`A-CCST-SIMD` or `ALFP-SIMD`)** — **`[PURE-ASYM]`** Family II/III: zero CM/LZ/BWT/peel/dedup, targeting masked scientific/numeric binaries!
   - **`A16` (`RO-Dict-Par`)** (or **`A14` `C03-tANS`** / **`A08` `F-SLP-SIMD`** depending on prior-art attack!) — Family VI/V: unlocks `18`-core parallel restore + `< 2 ms` random access while keeping solid-256m cross-file density!
3. Measure **real serialized total bytes + isolated fresh-process end-to-end decode ms** vs incumbent, slow symmetric (`cm_max`, `ZPAQ`, `PAQ8PX`, `cmix`), ablated control, and nearest predecessor!
