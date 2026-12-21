# Prism Archive — Red-Team Candidate Kill Matrix (`C01`–`C14`)

**Role:** Independent Precedence & Originality Reviewer (`arch-prior-art`)  
**Target Audited:** [`lab/archive/invention/invention_log.md`](../invention/invention_log.md) (`sha256: 2dd131c9d7aa7e7081c8050231942b45e3bcc2e190c07ff09467c9d18d65106a`, logged `2026-12-21T15:10:06Z`)  
**Cross-Referenced Math Audit:** [`lab/archive/verifier/invention_math_audit.md`](../verifier/invention_math_audit.md) (`#181`)  
**Search Scope & Date:** `2026-12-21` (papers, arXiv through Nov 2026, GitHub repos, Google Patents / USPTO anchors, LTCB/Hutter/Silesia/Calgary, `encode.su`, and Prism crates at `origin/main` `7449e62`).  
**Companion Data:** [`prior_art_dossier.md`](prior_art_dossier.md) · [`deep_attack_c09_c03.md`](deep_attack_c09_c03.md) *(superseding deep hunt on `C09` & `C03`!)* · [`prior_art_table.json`](prior_art_table.json)

> [!CAUTION]
> **Five Strictly Separated Dimensions:** Novelty, Licensing, Patents (NOT legal clearance / FTO / worldwide priority), Implementation Originality, and Measured Superiority are tracked separately below. A candidate being `KILLED_BY_PRIOR_ART` does **not** forbid implementing it for measured superiority — it forbids **claiming algorithmic novelty** for it!

---

## Executive Verdict Tally (`2026-12-21`)

| Verdict | Count | Candidates |
| --- | ---: | --- |
| **`KILLED_BY_PRIOR_ART`** | **8** | `C04`, `C06` `[NON-SRCC]`, `C07` `[NON-SRCC]`, `C08` `[NON-SRCC]`, `C10`, `C11`, `C13`, `C14` |
| **`COMBINATION_REQUIRES_INTERACTION_PROOF`** | **5** | `C01`, `C02`, `C05` `[NON-SRCC]`, `C09` `[NON-SRCC]`, `C12` `[NON-SRCC]` |
| **`SURVIVES_PRELIMINARY_REVIEW`** | **1** | `C03` *(narrowly: cross-stream pooled `θ*` + persistent state-conditioned residual coding ONLY; single-stream peeling/estimation is killed!)* |

**Recommended Top 3 for Phase 1 Prototyping (≥1 `[NON-SRCC]` required):**
1. **`C03`** (`SURVIVES_PRELIMINARY_REVIEW`, Track 2 — cross-stream encoder-decision modeling vs `preflate-rs` + solid coding of independent traces on unrelated payloads!)
2. **`C09` `[NON-SRCC]`** (`COMBINATION_REQUIRES_INTERACTION_PROOF`, Track 4 — CCST vs BWT, plain transpose, AND an **explicit Chow-Liu parent-conditioned arithmetic coder** on the same `σ, parents`!)
3. **`C01`** (`COMBINATION_REQUIRES_INTERACTION_PROOF`, Track 1 — cross-format exact-byte latent relation) **OR** **`C12` `[NON-SRCC]`** (Track 6 — tiny non-Turing causal probability DAG vs `ZPAQ`/`cmix`/`paq8px` on real unseen hard single files) **OR** **`C05` `[NON-SRCC]`** (only if blind `GF(2)` basis tables actually occur meaningfully on non-synthetic binaries).

*Bonus recommendation:* Retain **`C10`** strictly as an **internal scientific regret diagnostic** (`L(greedy) - L(OPT)` on tiny folders), NOT as an originality claim!

---

## Per-Candidate Red-Team Matrix

### `C01` — Invertible Latent-Relation Factorization (Track 1)
- **Verdict:** **`COMBINATION_REQUIRES_INTERACTION_PROOF`**
- **Generic-word equivalence test:** *"Extract tables from CSV/JSON/SQLite/HTML, recover one canonical table by inferring rational affine unit conversions and rounding rules, record row permutation + surface templates + exact sparse byte diff patch."*
- **Strongest earlier equivalents (dates, links, license):**
  - **SPARTAN** — Babu, Garofalakis & Rastogi, *ACM SIGMOD 2001* (model-based semantic table compression predicting columns + residuals; single table, lossy/error-bounded).
  - **SQUISH** — Gao & Parameswaran, *ACM KDD 2016* (Bayesian network + arithmetic coding for relational tables; https://arxiv.org/abs/1602.04256; academic paper; single table).
  - **xdelta / VCDIFF** — MacDonald / Korn et al., 1997 / RFC 3284 (2002), Apache-2.0 (`xdelta3`) — exact sparse binary residual patching.
  - **Internal `prism-lift`** (`origin/main` `7449e62`, Apache-2.0) — template + typed-value separation preserving exact formatting.
- **What is NOT novel vs narrow residual difference:** Single-table semantic compression, rational affine conversion, row permutation coding, and residual byte diffs are each well known. What was not found as one shipped archiver is **cross-format exact-byte reconciliation across unlike formats (`CSV` + `JSON` + `SQLite` + `HTML`) recovering rational affine unit maps + rounding modes + byte-exact quirks**.
- **Minimal input to prove real interaction (beyond picking the smaller known output):** Real or realistic multi-format package (CSV + reordered JSON + SQLite dump with exact rounding quirks & typo) plus matched negative control (same headers, independent rows) beating **(a)** `7zz -mx=9 -ms=on`, **(b)** per-file `table_v2`/`prism-lift` + `7zz`, and **(c)** naive canonicalize-without-affine-units.
- **License / Patent / Impl note:** Clean-room design OK; no patent clearance asserted.

### `C02` — Cross-Radix / Cross-Encoding Value-Equivalence Hypergraph (Track 1)
- **Verdict:** **`COMBINATION_REQUIRES_INTERACTION_PROOF`**
- **Generic-word equivalence test:** *"Scan arbitrary bytes for integers in decimal/comma/hex/LE/BE/base64/ISO-date, map identical integer values to a shared dictionary ID, store `(gap_len, id, fmt_tag, style_bits)` + remaining skeleton."*
- **Strongest earlier equivalents:**
  - **Dictionary encoding + canonical value normalization** (standard database/columnar compression; format-aware parsing in **Meta OpenZL**, Oct 2025, https://github.com/meta/openzl, BSD).
  - **Text/integer preprocessors** in `paq8px` (GPL-2.0+), `cmix` (GPL-3.0), and internal **`prism-lift` + `DictGather` `0x0A`** (Apache-2.0).
- **Math/cost warning (`#181`):** `invention_log.md:154` omitted `gap_lengths`, which erase gains on sparse occurrences (`~70 b` coded vs `64 b` raw at 100 KB spacing).
- **Minimal input to prove real interaction:** Uncontrived multi-format collection sharing high-entropy scalar atoms (`≥ 20` bits) across ≥2 incompatible encodings (ASCII dec + LE binary + hex/base64), beating independent per-encoding normalization + `7zz`/`zstd` solid **after charging exact `gap_lengths`, `fmt_tag`, and `style_bits`**, with zero regression on random independent IDs.
- **License / Patent / Impl note:** Clean-room design OK; no patent clearance asserted.

### `C03` — Cross-Stream Encoder-Simulator Parameter Inference + State-Conditioned Decision Residuals (Track 2)
- **Verdict:** **`SURVIVES_PRELIMINARY_REVIEW`** *(narrow scope ONLY!)*
- **What IS KILLED immediately:** Single-stream DEFLATE peeling, reconstructing streams from plaintext + residual log, and per-stream `zlib`/`libdeflate`/`zlib-ng` parameter estimation (`memLevel`, `max_chain`, `nice_length`, `deflate_slow`) are **`KILLED_BY_PRIOR_ART`** by:
  - **`preflate`** (Dirk Steinke, 2018, https://github.com/deus-libri/preflate, Apache-2.0)
  - **`preflate-rs`** (Microsoft, 2024–2025, https://github.com/microsoft/preflate-rs, Apache-2.0 — uses CABAC in isolated per-stream/chunk scopes, verified `2026-12-21`)
  - **`lifthrasiir/aqueous` (`aqr-flate`)** (https://github.com/lifthrasiir/aqueous, Public Domain / MIT-0 — archive-global shared dicts + Wasm + `preflate`-derived per-stream reconstruction; see [`deep_attack_c09_c03.md`](deep_attack_c09_c03.md)).
  - **Precomp** (Christian Schneider, 2006, https://github.com/schnaader/precomp-cpp, Apache-2.0)
  - **Internal `prism-peel`** (`ReferenceLzPredictor`, 11 profiles, Apache-2.0)
- **Generic-word test on the surviving narrow delta:** *"Pool decisions across multiple embedded compressed streams with unrelated plaintexts to infer `G ≤ 4` shared encoder parameter vectors `θ*` (handling short streams & non-standard builds/tie-break quirks), and carry a persistent adaptive state-conditioned residual probability table `P(r_t | c_i, s_t)` across stream boundaries."*
- **Why it survives preliminary review:** Public `preflate-rs` search (`2026-12-21`) confirms it processes individual streams/chunks with isolated CABAC buffer scopes rather than pooling `θ*` clusters and persistent state-conditioned residual contexts across unrelated plaintexts.
- **Minimal input to prove meaningful difference (beyond choosing smaller known output):** Real or controlled collection of ≥10–20 embedded DEFLATE streams with **completely unrelated payloads** (0% n-gram overlap) produced by a consistent non-default encoder / quirky tie-break rule (and tested on real `already_compressed/` files too!). Must beat **(a)** `preflate-rs` + `7zz`/`zstd`/`cmix` solid coding of independent per-stream residual traces, AND **(b)** `prism-peel` + solid coding of traces, charging `θ*`, `c_i`, `A_i`, headers, and checksums! Also enforce decode chain-depth CPU cap (`#181`).
- **License / Patent / Impl note:** Clean-room design OK (do NOT copy `preflate-rs` code without Apache-2.0 notice discipline); patent search sampled web only — NOT clearance.

### `C04` — Reversed-Order Histogram-Prior Recompression (Track 2)
- **Verdict:** **`KILLED_BY_PRIOR_ART`**
- **Generic-word equivalence test:** *"Send a block's empirical Huffman length table first and convert it to initial counts (Dirichlet prior) to warm-start an adaptive arithmetic coder on the block."*
- **Strongest earlier equivalents:**
  - **Semi-adaptive / two-pass entropy coding** (Witten, Neal & Cleary, 1987; DEFLATE dynamic Huffman blocks itself; `bzip2`; `zstd` FSE headers; rANS headers).
  - **Bayesian Dirichlet/Laplace prior initialization** for adaptive arithmetic coding (textbook universal coding, Howard & Vitter, 1992).
- **Additional technical flaw (`#181`):** `invention_log.md:249` (`1 << (15 - L)`) breaks on unused `L==0` and gives huge inertia `α=32768`; more fundamentally, DEFLATE's `T_b` describes **post-LZ `0..285` literal/length tokens**, NOT raw plaintext `P_b` bytes!
- **Minimal input if attempting rescue:** Would have to apply strictly to post-LZ token streams and beat standard two-pass semi-adaptive arithmetic coding + `preflate-rs` (virtually identical to standard header-first entropy coding — no novelty).

### `C05` — `[NON-SRCC]` Bounded Straight-Line Modular & `GF(2)` Recurrence Program Synthesis (Track 3)
- **Verdict:** **`COMBINATION_REQUIRES_INTERACTION_PROOF`** *(with `MOD_REC` killed individually!)*
- **What IS KILLED individually:** `MOD_REC` (`d ≤ 3`, polynomial/delta-of-delta/LCG) is standard **LPC / AR / Delta-of-Delta / polynomial extrapolation** (FLAC 2001, `PforDelta`, `ALP` Afroozeh, Kuffó & Boncz, ACM SIGMOD 2024). `SHIFT_REC` is non-linear (`#181`).
- **Generic-word equivalence test on surviving slice (`GF2_LIN`):** *"Automatically detect aligned byte slices matching an affine `GF(2)`-linear function of the index (`y[i] = c_0 ⊕ ⨁_{(i>>b)&1} B[b]`) via Gaussian elimination over `GF(2)`, covering any CRC/Gray/bit-reverse/Morton table without table-specific rules, plus exact residual coding."*
- **Strongest earlier equivalents:**
  - **The Case for Synthesized Data Compression** — Iachnyk et al., **Oct 2026**, `arXiv:2610.09913`, https://github.com/utndatasystems/synthesized-data-compression, Apache-2.0 (general per-dataset codec synthesis).
  - **Crinkler / 4k–64k demoscene packers** (hand-linked procedural CRC/math table generation, not blind automatic `GF(2)` discovery in an archiver).
- **Minimal input to prove value beyond synthetic stunt:** Real non-synthetic binaries/libraries containing `GF(2)`-linear lookup tables (no format tag, no filename), proving net archive-byte savings on **real folders** (not just a contrived 1 KB CRC table) AND fixing `Z/2^{8w}Z` 2-adic/Howell pivoting + `w=8, k=10` `88 B` header bound (`#181`).

### `C06` — `[NON-SRCC]` Slotted-Template Straight-Line Grammar w/ Homogeneous Slot Transposition (Track 3)
- **Verdict:** **`KILLED_BY_PRIOR_ART`**
- **Generic-word equivalence test:** *"Mine repeating literal anchor templates with variable holes, emit a skeleton of template IDs/literals, and transpose each hole position into its own homogeneous column stream."*
- **Strongest earlier equivalents:**
  - **Logzip** — Liu et al., *ASE 2019*, https://github.com/logpai/logzip (iterative clustering template extraction + column separation).
  - **CLP (Compressed Log Processor)** — Rodrigues, Luo & Yuan, *USENIX OSDI 2021*, https://www.usenix.org/conference/osdi21/presentation/rodrigues (static templates + typed variable dictionaries/columns).
  - **LogGrep** — Wei et al., *EuroSys 2023* (static + runtime pattern extraction into columnar "Capsules").
  - **TreeRePair / TSLPs** — Lohrey, Maneth & Mennicke, *Information Systems* 38(8):1150–1167 (2013), https://doi.org/10.1016/j.is.2013.06.006 (parameterized grammars with holes/slots for trees/XML).
  - **Internal `prism-lift`** (`StitchMask` `0x0C`, Apache-2.0) — skeleton + typed value streams.
- **Residual note:** Dropping line-delimiter assumptions to mine arbitrary binary TLV/XML anchors is an engineering generalization of Logzip/CLP/LogGrep, NOT a novel algorithmic paradigm. (Also fix `slot1` order-0 bound `229.8 B` vs `40 B` per `#181` if ever built for engineering gains.)

### `C07` — `[NON-SRCC]` Piecewise MDL Segmentation + Bit-Phase Period & Causal 2-Parent Lag-DAG Decorrelation (Track 4)
- **Verdict:** **`KILLED_BY_PRIOR_ART`**
- **Generic-word equivalence test:** *"MDL change-point segment a file, find bit period `P` or byte stride `s` via autocorrelation/MI, de-interleave phases, apply causal 1–2 parent `XOR`/`SUB`/`MED` predictor, entropy-code residuals."*
- **Strongest earlier equivalents:**
  - **CCSDS / IRIG-106 aerospace telemetry adaptive decorrelation** (bit-aligned frame sync + channel de-interleaving + DPCM).
  - **JPEG-LS / LOCO-I** (1996, MED predictor) & **CALIC** (1997, GAP predictor).
  - **MDL change-point segmentation** (Rissanen 1978; Grünwald 2007).
  - **General archivers** (`paq8px`, `zpaq`, `kanzi`, `libbsc` stride/delta detection; internal `prism-lzx v7` `raster_v2`/`audio`/`numeric_vec`).
- **Engineering note:** Still potentially useful engineering for packed-bit hard single files (fixing residual lane alignment & `s > 255` lag width per `#181`), **NOT** novel prior-art-clearing invention.

### `C08` — `[NON-SRCC]` Zero-Prior Deterministic-Integer Online Low-Rank Bilinear Context Predictor (Track 4)
- **Verdict:** **`KILLED_BY_PRIOR_ART`**
- **Generic-word equivalence test:** *"Online factorized additive-embedding log-bilinear language model (`u = Σ E[k][x_{t-1-k}]`, `z = W u + b`, softmax → arithmetic coder) updated causally via fixed-point integer SGD with zero pretrained weights."*
- **Strongest earlier equivalents:**
  - **Log-Bilinear (LBL) / Factored Language Model** — Mnih & Hinton, *ICML 2007* (exact additive context embeddings → bilinear dot product → softmax).
  - **`nncp`** — Fabrice Bellard, 2019–2024, https://bellard.org/nncp/, MIT (zero-prior online adaptive neural predictor + arithmetic coder).
  - **`cmix`** — Byron Knoll, 2014–2024 (`v21`), https://github.com/byronknoll/cmix, GPL-3.0 (deterministic online neural mixer/LSTM + arithmetic coder).
- **Note:** Using fixed-point integer LUT softmax and rank `d=8` is implementation optimization (and `L525` overflows `int32` per `#181`!), NOT algorithmic novelty.

### `C09` — `[NON-SRCC]` Causal Column-Sort Transform (CCST) (Track 4)
- **Verdict:** **`COMBINATION_REQUIRES_INTERACTION_PROOF`** *(**UPDATE — see [`deep_attack_c09_c03.md`](deep_attack_c09_c03.md):** core zero-permutation-bit progressive column-sort inversion is **`KILLED_BY_PRIOR_ART`** by **`RadixZip` (Vo & Manku, VLDB 2007) / `US 8,010,510 B1` (Google, 2007–2011)** and **`PBWT` (Durbin, *Bioinformatics* 2014, `PMID: 24413527`)**! Only the narrow combination **`(blind stride B + entropy-ordered σ + sparse non-adjacent parents)`** survives — must beat fixed-order `RadixZip`/`PBWT` forward AND reversed! Flag `US 8,010,510 B1` for counsel review before commercial shipping; NOT legal FTO advice.)*
- **Generic-word equivalence test:** *"For a fixed-width `M × B` byte matrix, greedily choose a low-conditional-entropy column ordering `σ` and parent sets `parent(j) ⊆ {c_0..c_{j-1}}` (`≤ 2` cols). Emit `C_{c_0}` in row order; for each later `j`, stably radix-sort rows by already-decoded `parent(j)` (ties broken by original row index) and emit `C_{c_j}` in that order — storing 0 permutation bits."*
- **Strongest earlier equivalents (CRITICAL demystification!):**
  - **Chow-Liu Trees** — Chow & Liu, *IEEE Trans. IT 1968* (mutual-information-optimal dependence tree ordering of discrete columns).
  - **SQUISH** — Gao & Parameswaran, *KDD 2016* (Bayesian-network conditional arithmetic coding of table columns).
  - **Buchsbaum, Fowler & Voigt** — *SODA 2000 / J. ACM 2003*, *"Improving Table Compression with Combinatorial Optimization"* (ATSP column permutation + partition, feeding `gzip`; does NOT stably sort rows per column by parent columns).
  - **SortComp** — Cheng, Lin & Sun, *IEEE DCC 2022* (sorts each column independently and **stores** permutation table `P` via Kendall-tau distance; does NOT recompute permutations from parents).
  - **Burrows–Wheeler Transform (BWT)** — Burrows & Wheeler, 1994 (sorts by contiguous byte suffix, NOT causal non-adjacent column DAG).
- **Exact remaining delta:** Information-theoretically, sorting rows by `parent(j)` is **isomorphic to grouping samples by parent context in a bounded-parent (`≤ 2`) Bayesian network** (Chow-Liu/SQUISH). What distinguishes CCST operationally is **(1) zero-hash-table, zero-permutation-bit stable-sort materialization as a generic 1D byte-matrix preprocessor**, AND **(2) preserving original row order *inside* each parent-value tie group**, enabling a 1D RLE/delta/LZ coder to exploit *temporal correlation conditioned on parent class*!
- **Minimal input to prove real interaction (beyond renamed Bayesian-network codec):** Test on fixed-width binary structs / scientific arrays (`blob.bin` or `4,096 × 8 B` synthetic structs **with temporal drift inside each parent class**!) comparing CCST + `fixed_coder` against **(a)** BWT, **(b)** plain columnar transpose + `fixed_coder`, **(c)** `SortComp`-style explicit perm, AND **(d)** an **explicit Chow-Liu / parent-conditioned order-0 arithmetic coder** using the *exact same* `(σ, parents)`! Also fix header bound (`40 B` for `B=8` per `#181`).

### `C10` — Exact Coupled Representation-Hypergraph Solver (ILP / B&B) (Track 5)
- **Verdict:** **`KILLED_BY_PRIOR_ART`** *(Retain as internal **scientific diagnostic tool** only!)*
- **Generic-word equivalence test:** *"0-1 integer linear program / branch-and-bound hypergraph cover choosing one representation per file subject to DAG acyclicity, max depth, and max restore amplification."*
- **Strongest earlier equivalents:**
  - **Cluster-based delta compression via maximum-weight branching / arborescence** — Ouyang, Memon, Suel & Trendafilov, *TR-CIS-2002-05 / WISE 2002*; Bagchi, Bhargava & Suel (approximate maximum-weighted branchings).
  - **0-1 ILP / Branch-and-Bound set/hypergraph cover with precedence constraints** — standard operations research (decades old).
- **Note (`#181`):** Fix `L645` inadmissible lower-bound pruning and `L657` cycle check before using `C10` to measure greedy regret `L(greedy) - L(OPT)` on tiny folders!

### `C11` — Amplification-Bounded Steiner-Root Spanning Forest (Track 5)
- **Verdict:** **`KILLED_BY_PRIOR_ART`**
- **Generic-word equivalence test:** *"Bounded-depth/amplification delta forest that spawns small synthetic base blobs holding shared blocks of a cluster."*
- **Strongest earlier equivalents:**
  - **Content-Defined Chunking (CDC) fragment deduplication** — **FastCDC** (Xia et al., *USENIX ATC 2016*), **ZPAQ** (2009), **DwarFS** (2020), **restic** (2014), **Borg** (2015), **WIM** (2006) — automatically splits the 1 KB shared header into a 1 KB deduplicated chunk (`101 KB` total, `2.1 KB` restore, zero Steiner solver needed!).
  - **Optimal delta branching trees** — Ouyang et al., *WISE 2002*; Burns & Long.
  - **Self-refuted in toy (`#181`):** Choosing smallest member `f_1` (`1.1 KB`) as root already achieves `101.1 KB` / `2.2 KB` restore!

### `C12` — `[NON-SRCC]` MDL Two-Part Causal Probability-DAG Program Synthesis (Track 6)
- **Verdict:** **`COMBINATION_REQUIRES_INTERACTION_PROOF`**
- **Generic-word equivalence test:** *"Overnight non-LLM search over a small `<384 B` acyclic integer DSL (`LAG`, `POS_MOD`, `BIT_SLICE`, `ADD/SUB/XOR/HASH_MIX`, `KT_TABLE`, `RESID_GAUSS`, `MIX_LOGIT`, `SWITCH`) directly minimizing `|encode_AST(Q)| + range_coded_bits(Q, X)` under a fixed deterministic range decoder."*
- **Strongest earlier equivalents:**
  - **ZPAQ / ZPAQL** — Matt Mahoney, 2009–2016 (v7.15), https://mattmahoney.net/dc/zpaq.html, MIT/PD — self-describing bounded model bytecode embedded in archive header executed by fixed arithmetic decoder (human-authored configs vs automated search!).
  - **The Case for Synthesized Data Compression** — Iachnyk, Stoian, Neubauer, Marcus & Kipf, **Oct 2026**, `arXiv:2610.09913`, https://github.com/utndatasystems/synthesized-data-compression, Apache-2.0 — **major 2026 prior art** synthesizing per-dataset custom lossless decoders embedded in self-describing Wasm (AnyBlox/F3)!
  - **MDL principle** — Rissanen (1978), Grünwald (2007).
- **Exact remaining delta:** Non-LLM combinatorial search synthesizing a **statically-verifiable non-Turing `<384 B` causal integer probability DAG** (zero Wasm, zero loops, guaranteed bounded RAM/time per bit) rather than human-authored ZPAQL or LLM-generated Wasm code.
- **Minimal input to prove real interaction:** Real **unseen** hard single file (e.g., `hard_single_file/blob.bin`, NOT the hand-crafted even/odd toy!) beating fixed-model `bzip2`/`xz -9e`/`zstd -22` AND matched-RAM `zpaq -m5`/`paq8px`/`cmix` (charge full AST bytes, fix `L789` toy arithmetic `22,922 B` vs `11.1 KB`, fix `MIX_LOGIT` header bound, specify bit-conditional `RESID_GAUSS` CDF per `#181`!).

### `C13` — Coupled Payload-plus-Index Sub-Element Permutation Optimization (Track 6)
- **Verdict:** **`KILLED_BY_PRIOR_ART`**
- **Generic-word equivalence test:** *"Split objects into segments/chunks, globally permute all chunks across objects to group similar chunks inside a sliding window, and emit a compact reversible inverse map."*
- **Strongest earlier equivalents:**
  - **Migratory Compression (`mzip`)** — Xing Lin et al., *USENIX FAST 2014*, https://www.usenix.org/conference/fast14/technical-sessions/presentation/lin (chunking + similarity clustering + physical reordering + restore recipe).
  - **Similarity-Aware Client-Side Reordering for Server-Side Storage Compression** — Yuanhong Huang et al., **Nov 2026**, `arXiv:2611.22847`, https://arxiv.org/abs/2611.22847 (**exact kill shot**: trial-compression-guided block reordering + compact reversible inverse map!).
  - **DwarFS** — Holland-Moritz, 2020, GPL-3.0 (similarity ordering + fragment dedup).
- **Note:** Run-coalesced `(obj_id_delta, seg_idx_delta, seg_len)` coding inside a 2-opt search is a minor refinement of Migratory Compression + `arXiv:2611.22847`.

### `C14` — Exact Finite-Group Orbit–Stabilizer Decomposition (Track 6)
- **Verdict:** **`KILLED_BY_PRIOR_ART`**
- **Generic-word equivalence test:** *"Normalize each `≥64 B` block by constant XOR, constant add-mod-256, 4-byte endian/lane swap, affine mod-256, or ASCII case-fold + bitmask before hashing/deduplicating."*
- **Strongest earlier equivalents:**
  - **Delta/bias/XOR canonicalization before hashing** (`x ^ x[0]`, `(x - x[0]) mod 256` — standard differential/offset normalization).
  - **Endian/byte-swap normalization** (standard binary/scientific codecs).
  - **ASCII case-folding + side bitmask** (`paq8px`, `cmix`, `kanzi` `Text` transform, `encode.su` preprocessors).
- **Note:** Naming differential/XOR/endian/case canonicalization "orbit–stabilizer decomposition" adds zero algorithmic novelty (and fix mode-tie + mixed-case mask cost per `#181` if ever used as a preprocessing helper).

---

## Summary Checklist Against Mandate §3

- Search scope & date explicitly stated: **`2026-12-21`**.
- Multiple alternative phrasings searched across academic papers, `2024–2026` arXiv preprints, GitHub repos, patent anchors, LTCB/Hutter/Silesia/Calgary, `encode.su`, and Prism's own crates.
- Generic-word equivalence test applied to every candidate (`C01`–`C14`).
- Novelty, licensing, patents, implementation originality, and measured superiority strictly separated.
- **NO** claim of worldwide priority or legal patent clearance.
