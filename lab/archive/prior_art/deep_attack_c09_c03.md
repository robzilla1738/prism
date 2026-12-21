# Deep Red-Team Precedence Attack: `C09` (CCST) & `C03` (Cross-Stream DEFLATE Simulator)

**Role:** Independent Precedence & Originality Reviewer (`arch-prior-art`)  
**Search Date:** `2026-12-21`  
**Context:** Targeted follow-up attack (`#197`) triggered by `@arch-inventor`'s Phase 1 prototype wins (`#195`: `C09` hitting `1,836,586 B` on `hard_single_file/blob.bin`, `-44,703 B` below `zpaq -m5`; `C03` hitting `61,446 B` on 100 real ZIP/OOXML streams, `-2,930 B` below per-stream `θᵢ` + solid `xz -9e` and `-1,314 B` below per-stream `θᵢ` + reset RC).  
**Companion Data:** [`prior_art_dossier.md`](prior_art_dossier.md) · [`candidate_kill_matrix.md`](candidate_kill_matrix.md) · [`prior_art_table.json`](prior_art_table.json)

> [!CAUTION]
> **Five Strictly Separated Dimensions:** Novelty, Licensing, Patents (**awareness only — NOT legal FTO or patent clearance**), Implementation Originality, and Measured Superiority remain strictly separated. Finding strong prior art does **not** kill engineering value; it narrows or kills the **originality claim**.

---

## Executive Verdicts (`2026-12-21`)

| Candidate | Core Mechanism Verdict | Narrow Delta Verdict | Mandatory New Killer Control |
| --- | --- | --- | --- |
| **`C09` (CCST — `[NON-SRCC]`)** | **`KILLED_BY_PRIOR_ART`** *(progressive column-by-column stable-sort inversion w/ zero permutation bits)* | **`COMBINATION_REQUIRES_INTERACTION_PROOF`** *(blind stride `B` + entropy-ordered schedule `σ` + sparse non-adjacent `parents(s_j)` + optional within-tie-group delta)* | **Fixed-order `RadixZip`/`PBWT` (`σ=(0,1,…,B-1)`, full reverse-prefix stable radix sort)** + `xz-9e` (and `RLE+O0`) on `blob.bin` (`<f8`!) & noisy-separator struct! |
| **`C03` (Cross-stream DEFLATE sim)** | **`KILLED_BY_PRIOR_ART`** *(single-stream DEFLATE peeling, param estimation, residual coding)* | **`SURVIVES_PRELIMINARY_REVIEW`** *(cross-stream pooled `θ*` clusters + persistent cross-stream state-conditioned residual probabilities across unrelated plaintexts)* | **`preflate-rs 0.8.0` + solid `xz-9e`/`7zz-fb273`** AND **`lifthrasiir/aqueous` (`aqr-flate`)** if comparable, charging all `θ*`, `c_i`, `A_i`, headers, and CRCs! |

---

## 1. Deep Precedence Attack on `C09` (Causal Column-Sort Transform — `[NON-SRCC]`)

### 1.1 Search Phrasings Executed (`2026-12-21`)
1. `"progressive" "column sort" OR "stable sort" lossless compression "zero permutation" OR "without permutation" OR "no permutation"`
2. `"causal" "stable sort" OR "conditional permutation" transform lossless data compression BWT OR table OR byte`
3. `"radix sort" "byte plane" OR "column" "transform" lossless compression "reversible" OR "invertible" encode.su OR github OR paper`
4. `"invertible" "row reordering" OR "record sorting" compression "already decoded" OR "previously decoded" column "reconstruct"`
5. `"BWT" "fixed-width" OR "record" "column" "permute" OR "reorder" "multi-dimensional" "M-BWT" OR "extended BWT" OR "eBWT" Mantaci`
6. `"BtrBlocks" OR "FastLanes" OR "OpenZL" OR "Parquet" OR "DuckDB" "sort" column "without storing" permutation "lossless"`
7. `"SortComp" "conditional" OR "parent" OR "recursive" OR "hierarchical" sort table compression DCC 2022–2026`
8. `patent "stable sort" OR "sorting rows" "decoded column" OR "prior column" "lossless compression" table record USPTO`
9. Follow-ups: `RadixZip` (Vo & Manku, VLDB 2007), `US 8,010,510 B1`, `PBWT` (Durbin, Bioinformatics 2014), `One Ruler` (`arXiv:2606.23767`).

### 1.2 Three Major Precedents Found (2 NEW Major Hits!)

| Precedent (Authors, Date, Link) | Mechanism | Exact Overlap with `C09` | What It Does **NOT** Do | License / Patent Status |
| --- | --- | --- | --- | --- |
| **`RadixZip: Linear-Time Compression of Token Streams`** — Binh Vo & Gurmeet Singh Manku (Google Inc.), **VLDB 2007**, pp. 1162–1172 (https://research.google/pubs/radixzip-linear-time-compression-of-token-streams/) & **`US 8,010,510 B1`** (*"Method and system for tokenized stream compression"*, provisional `2007-07-03`, filed `2008-07-02`, issued **`2011-08-30`**, https://patents.google.com/patent/US8010510B1/en) | Arranges $n$ tokens into an $n \times c$ matrix of columns and rows; outputs the **first column without reordering**; **reorders each subsequent column using a stable sort determined by the previous column(s)** (resolving ties via earlier columns), feeding MTF/RLE/Huffman. Reversal processes the first column un-reordered and iteratively reorders subsequent columns from prior-column sort orders! | **Direct hit on the core inversion trick:** *"emit column 0 in original row order, then stably sort each subsequent column by prior column sort order — zero stored $O(n)$ permutation matrix!"* | Operates on **fixed sequential token-position column order `(0, 1, …, c-1)`** using **adjacent/prefix columns** (not blind stride discovery `B`, not conditional-entropy column permutation `σ`, not sparse non-adjacent `parents(s_j) ⊆ {s_0..s_{j-1}}`). | Paper: academic; **Patent `US 8,010,510 B1`: Google Inc. — awareness only, NOT legal clearance/FTO!** (20 yrs from `2008-07-02` would nominally fall in 2028, subject to PTA/maintenance/terminal disclaimers — **consult IP counsel before shipping any derivative in a product!**) |
| **`PBWT` (Positional Burrows-Wheeler Transform)** — Richard Durbin, ***Bioinformatics* 30(9):1266–1272** (Epub `2014-01-09`, issue `2014-05-01`, `DOI: 10.1093/bioinformatics/btu014`, `PMID: 24413527`, `PMC3998136`, https://github.com/richarddurbin/pbwt) | Processes an $M \times N$ aligned matrix column-by-column ($k = 0..N-1$); maintains positional prefix array $a_k$ sorting rows by reversed prefixes $0..k-1$ via **stable radix/counting partition** on column $k-1$; emits RLE-compressed column $k$ in order $a_k$. **Zero stored permutation array**; exact bijection preserving original row order inside allele tie groups! | **Direct hit on progressive stable-radix-sort matrix compression with zero permutation bits + within-tie-group original-row-order preservation!** | Fixed positional column order `(0, 1, …, N-1)` and **all** prior columns (contiguous reverse-prefix sort — designed for aligned bi-allelic haplotypes, NOT blind byte-stride discovery, NOT entropy-ordered `σ`, NOT sparse non-adjacent `parents(s_j)`). | Academic paper; `pbwt` MIT/open repo (verify exact upstream LICENSE before any code touch). |
| **Chow-Liu Trees (1968)** + **`SQUISH` (Gao & Parameswaran, KDD 2016, `arXiv:1602.04256`)** + **Buchsbaum, Fowler & Voigt (SODA 2000 / J. ACM 2003)** + **`SortComp` (Cheng, Lin & Sun, IEEE DCC 2022)** | Chow-Liu/SQUISH: mutual-information / BN parent-column ordering & conditional coding. Buchsbaum: ATSP column permutation before `gzip`. `SortComp`: sorts each column independently + stores explicit permutation table `P`. | Information-theoretic factorization `∏ P(C_{σ_j} | C_{parents(j)})` and entropy-guided column ordering. | None combine non-adjacent `parents(s_j)` with decoder-recomputed stable row sorting (no hash table, no stored `P`). | Academic publications. |
| *Secondary conceptual echo:* **"One Ruler"** (`arXiv:2606.23767`, June 2026) | Parameter-free MDL causal-direction score `sc(key, val) = |bz2(Δ(val[argsort(key)]))|` (stable `argsort` by one key column, delta, compress). | Exact phrasing echo: **stable sort by key column → delta → 1D compressor**! | Pairwise scoring metric for causal direction on 2 columns, NOT a full multi-column invertible archiver transform. | Academic preprint. |

*(No exact hit was found in our `2026-12-21` public search combining **all four** of: (1) blind stride discovery `B`, (2) entropy-ordered column schedule `σ`, (3) sparse non-adjacent `parents(s_j) ⊆ {s_0..s_{j-1}}`, AND (4) progressive zero-permutation-bit stable-sort inversion. However, **`US 8,010,510 B1`**, **`RadixZip`**, and **`PBWT`** directly kill the broader claim of inventing progressive zero-permutation-bit column sorting!)*

### 1.3 Sharp Distinction & Minimal Test Required (`C09` vs `RadixZip`/`PBWT`!)

On `hard_single_file/blob.bin` (`<f8` IEEE-754 little-endian `float64`, `B=8`):
- In **little-endian `<f8`**, byte `7` holds sign + exponent MSB, byte `6` holds exponent LSB + mantissa top bits, and bytes `0..5` are lower mantissa noise!
- **`RadixZip`/`PBWT` (fixed order `0, 1, …, 7`, full reverse-prefix sort)** starts on byte `0` (**pure mantissa noise!**) and breaks every subsequent column's runs by noisy lower mantissa bytes — we predict it will **FAIL** catastrophically on `<f8` (`blob.bin`) AND on any struct where a noisy column precedes or separates correlated columns!
- **Wait — what about `PBWT`-reversed (order `7, 6, …, 0`, still contiguous full-prefix)?** That helps `<f8` (where `MSB→LSB` happens to be reversed!), **so test `PBWT`-forward AND `PBWT`-reversed AND `C09` (`σ, sparse parents`)!** That isolates whether `C09`'s **entropy-ordered `σ` + sparse non-adjacent `parents(s_j)`** is genuinely doing work that neither forward nor reversed `RadixZip`/`PBWT` can match!
- **Note on `C09-Δ` (within-tie-group delta/XOR):** Remember `One Ruler` (`arXiv:2606.23767`) uses `Δ(val[argsort(key)])`, and `PBWT` uses RLE/diff coding. Adding within-tie-group delta is a natural engineering extension, **NOT** a separate novelty claim.
- **Patent warning:** Flag `US 8,010,510 B1` (Google Inc., filed `2008-07-02`, issued `2011-08-30`) for formal legal review **if** any productized `C09` ships commercially — this dossier explicitly provides **no** legal advice or FTO opinion.

---

## 2. Deep Precedence Attack on `C03` (Cross-Stream Pooled DEFLATE Simulator + Persistent State-Conditioned Residuals)

### 2.1 Search Phrasings Executed (`2026-12-21`)
1. `"rezip" OR "PackARC" OR "XTool" OR "precomp" "deflate" "shared" OR "cross-stream" OR "pooled" OR "batch" parameter OR residual model`
2. `"preflate" "multiple" OR "collection" OR "solid" OR "archive" "predictor" "context" OR "CABAC" "encode.su" OR patent`
3. `patent "deflate" "recompression" "multiple streams" OR "shared parameters" OR "encoder parameters" "correction" OR "residual" USPTO`
4. `"preflate-rs" "CABAC" OR "shared context" "multiple streams" OR "Batch" github issue PR`
5. `"aqueous" "lifthrasiir" deflate archive format recipe reconstruction shared dictionary`
6. `"encode.su" "preflate" OR "precomp" "cross" OR "multiple files" OR "shared" "CABAC" OR "parameters"`

### 2.2 Complete Precedent Map for `C03`

| Precedent (Authors, Date, Link) | Mechanism | Overlap with `C03` | Does It Do Cross-Stream Pooled `θ*` + Persistent State-Conditioned Residual RC? | License / Patent Status |
| --- | --- | --- | --- | --- |
| **`preflate`** (Dirk Steinke, 2018, https://github.com/deus-libri/preflate) | Per-stream DEFLATE parser, zlib parameter estimator, reference predictor replay, and arithmetic-coded correction diffs. | **Kills single-stream peeling, param inference, & residual replay.** | **No** (per-stream isolated estimation/coding). | Apache-2.0 |
| **`preflate-rs`** (Microsoft / Kristof Roomp et al., 2024–2025, https://github.com/microsoft/preflate-rs) | Rust production port adding `libdeflate`/`zlib-ng` models + CABAC (`cabac_codec.rs` / `statistical_codec.rs`). | **Kills single-stream multi-encoder estimation & CABAC residual coding.** | **No** — processes streams/chunks in isolated buffer scopes without cross-stream global CABAC context persistence (confirmed `2026-12-21`). | Apache-2.0 |
| **`lifthrasiir/aqueous` (`aqr-flate`)** (rolling `v0.0.YYYYMMDD` releases, https://github.com/lifthrasiir/aqueous) | Lossless-recompression archive using embedded Wasm formulas, **archive-level shared dictionaries/resources**, and `aqr-flate` (crediting Dirk Steinke's `preflate`; parsers/models for zlib, zopfli, ECT, Brotli, libdeflate). | **MAJOR NEW SYSTEM!** Combines archive-global shared dictionaries/Wasm + `preflate`-style DEFLATE reconstruction in one archiver! | Public docs show global Wasm modules & shared dictionaries + `preflate`-derived per-stream encoder estimation; **no** public doc found of cross-stream pooled `θ*` clustering + persistent state-conditioned residual probability tables across unrelated payloads. | **Public Domain / MIT-0** |
| **`Precomp`** (Christian Schneider, 2006+, `v0.4.7`, https://github.com/schnaader/precomp-cpp), **`XTool`** (Razor12911, 2017+), **`PackARC`**, **`rezip`** (Git/Zip-Ada) | Container stream discovery + `preflate`/`reflate`/`packJPG` precompression + external solid archiver (`7z`/`FreeArc`). | Kills recursive container peeling + external solid compression of plaintexts. | **No** pooled `θ*` cluster inference or persistent state-conditioned discrepancy RC across unrelated plaintexts. | Precomp: Apache-2.0; others vary |
| **Patent Anchors** (`US 7,502,514 B2` — **corrected assignee: Smith Micro Software, Inc.**, Gringeler & Lovato, filed `2005-01-04`, issued `2009-03-10`; `US 8,717,204` — Realtime Data LLC) | `US 7,502,514`: partial decompression of already-compressed files + context re-coding. `US 8,717,204`: broad multi-encoder / optional shared-parameter encoding claims. | Broad conceptual patent anchors on recompression and shared encoder parameters. | Neither specifically claims pooled DEFLATE simulator `θ*` clustering + persistent state-conditioned discrepancy coding across unrelated payloads. | Awareness only — **NOT legal clearance / FTO!** |

### 2.3 Verdict & Remaining Attack Surface on `C03`

- **Verdict:** **`SURVIVES_PRELIMINARY_REVIEW`** *(strictly narrow scope: **cross-stream pooled `θ*` cluster inference (`G ≤ 4`) + persistent cross-stream state-conditioned discrepancy coding `P(r_t | c_i, s_t)` across unrelated plaintexts** — NOT DEFLATE peeling, NOT single-stream param estimation, NOT container recursion, NOT archive-global shared dictionaries!)*
- **Critical comparison note:** `@arch-verifier` (`#196`) is testing `C03` directly against **`preflate-rs 0.8.0` + solid `xz-9e` / `7zz-fb273`** on the exact 100 real ZIP/OOXML streams. That comparison is decisive:
  - Remember `preflate-rs` already uses **CABAC** and models `zlib`, `libdeflate`, and `zlib-ng` per stream.
  - If `C03` wins mostly because `@arch-inventor`'s prototype compared against a weak `θ₀` or a simple solid coder instead of `preflate-rs 0.8.0`, then the real-world gain of *cross-stream pooling* shrinks to the delta between `C03` and `preflate-rs 0.8.0 + solid`! Measure that delta cleanly — and also include **`lifthrasiir/aqueous`** as a conceptual/empirical rival if future phases build it!

---

## 3. Corrections Recorded vs Earlier Files (`2026-12-21`)

1. **`US 7,502,514 B2` verified details:** Inventors Yaakov Gringeler & Darryl Lovato; assignee **Smith Micro Software, Inc.** (Aliso Viejo, CA); issued **`2009-03-10`** (filed `2005-01-04`, provisional `2004-11-15`). (No conflation with Realtime Data LLC, which is a separate assignee on `US 8,717,204`.)
2. **`C09` verdict split cleanly:** Generic zero-permutation-bit progressive column sorting is **downgraded to `KILLED_BY_PRIOR_ART`** (`RadixZip` / `US 8,010,510 B1` + `PBWT` 2014); ONLY the **`(blind stride B + entropy-ordered σ + sparse non-adjacent parents)`** combination remains `COMBINATION_REQUIRES_INTERACTION_PROOF`, pending the **`RadixZip`/`PBWT` forward & reversed control test**!
3. **`lifthrasiir/aqueous` (`aqr-flate`, PD/MIT-0)** added to the dossier and JSON table as a major comparable lossless-recompression archiver!

---

## 4. Batch 2 Precedence Addendum (`B01`–`B04`, `#213`, `2026-12-21`)

- **Measured superiority vs novelty reminder:** Breaking `zpaq -m5` across 4 real `starter_v1` formats (`B04a` CSV `-157.0 KB / -15.03%`, `B03` SQLite `-7.7 KB / -4.60%`, `B02` JSON `-5.2 KB / -4.75%`, `C09+Δ` `blob.bin` `-91.0 KB / -4.84%`) is **strong empirical superiority** — do NOT overstate novelty beyond the exact delta:
  - **`B04a` (`C09-VL` CSV):** Core zero-perm progressive column stable sort = `RadixZip` (VLDB 2007) / **`US 8,010,510 B1`** *(counsel flag — nominal ~2028!)* / `PBWT` (2014). Narrow delta **`COMBINATION_REQUIRES_INTERACTION_PROOF`**: entropy-ordered `σ` + sparse non-adjacent `parents` + irregular-line exact restoration (**already beating best `PBWT` `fwd`/`rev` `6/6` CSVs by `-1.1 KB` to `-67.9 KB` in `#209`!**).
  - **`B03` (`Page-CCST` SQLite leaf-page columnarizer):** Schema-free byte-exact B-tree leaf columnar extraction + sparse-parent column sort. Precedence: standard SQLite leaf-page binary format + `C09`/`RadixZip`/`PBWT` + columnar DB transforms. **Verdict: `COMBINATION_REQUIRES_INTERACTION_PROOF`** (exact byte-identical SQLite reconstruction + `-7.7 KB` below `zpaq -m5` and `-132.5 KB` below `PZS v7` on `chinook_sqlite.sqlite`; still needs `PBWT`-order SQLite leaf control!).
  - **`B02` (`JSON-CCST`):** JSON shredding = **Dremel** (Melnik et al., *VLDB 2010*, logical/structural lossless, *not* byte-exact whitespace) + `C09-VL` + patch. **Verdict: `COMBINATION_REQUIRES_INTERACTION_PROOF`** *(still pending full decode round-trip verifier per `#213` note; test against `plain col` + `PBWT` + `zpaq`!)*.
  - **`B01`:** Falsified (`+70 B`).
  - **`B04b` (`C03` `skip_ins=258` diagnosis):** Pure engineering step toward `preflate`-class predictor underneath `C03`'s surviving cross-stream pooled `θ*` + persistent RC + `C09(fallback)`.

---

## 5. Final Batch 3 Release-Gate Audit (`#232`, `2026-12-21`)

- **`C03 v2` (Cross-stream pooled `θ*` + persistent state-conditioned RC — ZERO `RadixZip` overlap):**
  - **Scope guardrail:** Distance/cost-aware lazy matching (`len==cur && dist*2<cur_dist`) is standard LZ/DEFLATE encoder-modeling prior art (NOT novel!). **Originality credit applies STRICTLY to cross-stream pooled `θ*` clustering + persistent state-conditioned residual coding across unrelated plaintexts.**
  - **Status:** **`SURVIVES_PRELIMINARY_REVIEW`** — clears §6 `>= 5%` residual ablation bar by `4×–5×` across 3 real corpora (`-23.75%` `real_100_zip_ooxml`, `-20.70%` `real_1661_all_ac`, `-21.64%` fresh `sb4_02_nested_pdfs_ooxml`, `-24.7%` pure RC vs reset RC). *Release-gate requirement:* standalone `v2` decoder verification + real `--ablate no-c03` check in Rust `--profile max`.
- **`B03` (`Page-CCST` SQLite leaf-page columnarizer):** **Narrow delta empirically passes `PBWT` control** (`chinook_sqlite.sqlite`: `ccst 160,698` vs `none 161,767`, `pbwt_fwd 163,109`, `pbwt_rev 164,154` — both `PBWT` directions hurt vs `none`!). Still carries `US 8,010,510 B1` (~2028) counsel flag on core zero-perm column sorting.
- **`B02` (`JSON-CCST`):** **`C09` novelty claim RETRACTED** (`none 104,775` vs `ccst 104,774` — 100% of `-5.2 KB` gain vs `zpaq -m5` came from Dremel-style JSON columnarization, Melnik et al. VLDB 2010!).
- **`C09-VL` CSV & shifted `C09` binary:** Narrow `(B, σ, sparse parents)` delta empirically clears `PBWT` `fwd`/`rev` (`6/6` CSVs; `-48.0 KB` on `+3 B`-shifted `blob.bin`). Core zero-perm column sort remains **`KILLED_BY_PRIOR_ART`** (`RadixZip`/`US 8,010,510 B1`/`PBWT`).
- **`E01`, `E02`, `E03`, `B01`:** Honestly falsified — no originality claim carried forward.


