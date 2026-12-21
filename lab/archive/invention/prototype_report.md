# Prism Archive — Phase 1 Invention & Prototype Report

- **Author:** `arch-inventor`
- **Date (UTC):** `2026-12-21`
- **Offline / Zero Model Weights:** `HF_HUB_OFFLINE=1` everywhere; zero `.archive-rivals/` source files read; zero edits to `crates/`.
- **Immutable Pre-Rival Log:** [invention_log.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/invention_log.md) (`2026-12-21T15:10:06Z`, `sha256: 2dd131c9d7aa7e7081c8050231942b45e3bcc2e190c07ff09467c9d18d65106a`)
- **Math/Bound Errata (fixing `#181`):** [invention_errata.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/invention_errata.md)
- **Red-Team Prior-Art Audit (`#184`):** [candidate_kill_matrix.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/prior_art/candidate_kill_matrix.md)
- **Phase 1 Locked Baseline (`#192`):** [phase1_baseline_scorecard.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/verifier/phase1_baseline_scorecard.md)

## 1. Funnel Summary: 14 Candidates → Prior-Art Attack → Top 3 Prototyped

| Verdict (`arch-prior-art`, `2026-12-21`) | Count | Candidates |
| :--- | ---: | :--- |
| **`SURVIVES_PRELIMINARY_REVIEW`** | **1** | **`C03`** *(narrowly: cross-stream pooled `θ*` clusters + persistent state-conditioned residual probabilities across unrelated plaintexts; single-stream peeling/estimation killed by `preflate`/`preflate-rs`/`Precomp`)* |
| **`COMBINATION_REQUIRES_INTERACTION_PROOF`** | **5** | **`C01`**, `C02`, `C05` `[NON-SRCC]` *(GF(2)-linear only)*, **`C09` `[NON-SRCC]`**, `C12` `[NON-SRCC]` |
| **`KILLED_BY_PRIOR_ART`** | **8** | `C04`, `C06` `[NON-SRCC]`, `C07` `[NON-SRCC]`, `C08` `[NON-SRCC]`, `C10` *(keep only as greedy-regret diagnostic)*, `C11`, `C13`, `C14` |

**Mandatory Non-SRCC Check:** 6 of 14 candidates (`C05`, `C06`, `C07`, `C08`, `C09`, `C12`) have nothing to do with similarity matching, recompression, or codec selection.

**Selected Top 3 Prototypes (100% bit-exact reversible, zero skipped bytes, all `#181` audit fixes applied):**
1. **`C03`** (Track 2, `SURVIVES_PRELIMINARY_REVIEW`) — [proto_c03_cross_stream_deflate.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/proto_c03_cross_stream_deflate.py) → [results_c03.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_c03.json)
2. **`C09` `[NON-SRCC]`** (Track 4, `COMBINATION_REQUIRES_INTERACTION_PROOF`) — [proto_c09_ccst.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/proto_c09_ccst.py) → [results_c09.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_c09.json)
3. **`C01`** (Track 1, `COMBINATION_REQUIRES_INTERACTION_PROOF`) — [proto_c01_latent_relation.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/proto_c01_latent_relation.py) → [results_c01.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_c01.json)

---

## 2. Exact Serialized Byte Results (Every Header, Table, Residual, Framing & CRC Charged)

### Prototype 1 — `C03`: Cross-Stream Encoder-Simulator Clustering + Persistent State-Conditioned Residual Coding

- **Real RFC 1951 round-trip:** Built a pure-Python bit-exact LSB-first DEFLATE parser & reserializer (handling stored/fixed/dynamic blocks, exact CL-RLE ops, quirky `len=258` codes, trailing pad bits, and hard decode CPU cap `max_chain <= 64`). Extracted **`100/100`** real ZIP/OOXML streams from `starter_v1/already_compressed/` (`skipped={}`). **100% SHA-256 bit-exact decode** on both suites!
- **All bytes charged identically across peeling modes:** `frame (16 B) + payload_P (xz -9e, incl. per-stream u32 lens) + block_hdr_A (xz -9e, exact dynamic CL-RLE + pad bits) + theta_bytes + cluster_id_bytes + trace_bytes`.

| Suite (streams, raw bytes) | Raw + `xz -9e` | Default `θ₀` + solid `xz -9e` traces | Best per-stream `θᵢ` + reset RC | Best per-stream `θᵢ` + solid `xz -9e` traces | **`C03` Pooled `θ*` + Persistent RC** | Exact? |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`synth_20_unrelated_2quirky`** (`20`, `50,177 B`) | `48,704 B` | `39,388 B` (`48.6%` miss, `10,424 B` trace) | `29,518 B` (`160 B` `θ` + `402 B` trace) | `29,332 B` (`160 B` `θ` + `216 B` trace) | **`29,153 B`** (`G=2`, `16+3 B` `θ/cid`, `178 B` trace) | **PASS** |
| **`real_already_compressed_ooxml`** (`100`, `126,192 B`) | `95,176 B` | `63,064 B` (`25.3%` miss, `15,156 B` trace) | `62,760 B` (`800 B` `θ` + `14,060 B` trace) | `64,376 B` (`800 B` `θ` + `15,676 B` trace) | **`61,446 B`** (`G=1`, `8 B` `θ`, **`13,538 B` trace**) | **PASS** |

- **Honest interaction analysis:**
  - On `synth_20_unrelated_2quirky` (0% payload overlap, 2 interleaved hidden quirky encoders `θ[2]` and `θ[3]`), `C03` recovered the **exact** `G=2`, `chosen_theta_ids=[2, 3]`, and `[0,1,0,1,...]` assignment with `0.000%` miss rate (`-10,235 B` vs default `θ₀`; `-365 B` vs reset RC; `-179 B` vs best-per-stream `θᵢ` + solid `xz -9e`, of which `141 B` is pooled `θ*` saving and `38 B` is smaller trace).
  - On **REAL** `already_compressed/` (`100` ZIP/OOXML streams, `25.3%` miss rate!), `C03` beat **every** independent control even at `G=1`: **`-1,618 B`** vs default `θ₀` + solid `xz -9e` (`-10.7%` smaller trace: `13,538 B` vs `15,156 B`), **`-1,314 B`** vs per-stream `θᵢ` + reset RC (`-522 B` pure persistent-state trace win + `792 B` pooled `θ*`), **`-2,930 B`** vs per-stream `θᵢ` + solid `xz -9e`, and **`-33,730 B` (`-35.4%`)** vs unpeeled `raw + xz -9e`!
  - **Key engineering insight for `prism-peel` (`#186`):** Real `already_compressed_dense` still spends **`1.01 MB`** on `ReplayResiduals` (`2.86 MB` raw). Expanding our 10-preset prototype simulator to include `.NET`/SharpZipLib/`libdeflate`/`zlib` `memLevel` & hash presets + persistent state-conditioned residual coding directly attacks that `1.01 MB` gap!

---

### Prototype 2 — `C09` `[NON-SRCC]`: Causal Column-Sort Transform (CCST)

- **Zero similarity matching, zero recompression, zero codec selection, zero filename/extension/`.npy` header parsing.** Blind stride discovery + exact 0-permutation-bit stable-sort row-reordering chain preserving original row order inside every parent-value tie group. Header fixes from `#181` applied (`0xFFFF` sentinel; full `MAGIC+VER+MODE+B+tail_len+sigma+parents+tail+payload_len+CRC32C` = `66 B` on `blob.bin`).
- **Two backend views reported honestly (never mixing backends!):**
  - Primary self-contained fixed backend: **`RLE + static canonical byte Huffman`** (`c09_total_bytes`, fully serialized).
  - Secondary fixed-backend diagnostic: **single fixed `xz -9e`** applied identically to raw vs transpose vs CCST (note: add `~70 B` for CCST metadata+CRC when comparing `diag_ccst_xz9e` against rivals!).
- **Exact killer control from `@arch-prior-art`:** Explicit Chow-Liu parent-conditioned order-0 coder using the **exact same `(σ, parents)`** (`KT` gives the true valid prefix-free universal code length; `ideal` is empirical lower bound and overfits sparse 2-parent buckets — flagged!).

| Fixture (raw B) | Discovered `B` | `raw` `RLE+O0` | `transpose` `RLE+O0` | `Chow-Liu KT` (same DAG) | **`C09` `RLE+O0`** | `raw` `xz -9e` | `transpose` `xz -9e` | **`C09` + `xz -9e` (+hdr)** | Exact? |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`ccst_drift_synth_4096x9`** (`36,864 B`) | `9` ✓ | `32,602 B` | `22,709 B` | `24,022 B` *(ideal `14,586`)* | **`22,417 B`** | `22,568 B` | `21,896 B` | **`21,780 B`** (`21,708+72`) | **PASS** |
| **`ccst_iid_synth_4096x9`** (`36,864 B`, shuffled) | `9` ✓ | `32,556 B` | `30,796 B` | `24,022 B` *(ideal `14,576`)* | `29,994 B` | `29,332 B` | `26,840 B` | **`24,232 B`** (`24,160+72`) | **PASS** |
| **`hard_single_file/blob.bin`** (`2,490,992 B`, **blind!**) | **`8` ✓** | `2,090,244 B` | `2,050,129 B` | `1,901,947 B` *(ideal `1,872,738`)* | `1,959,889 B` | `2,000,176 B` | `1,928,700 B` | **`1,836,586 B`** (`1,836,520+66`) | **PASS** |
| **`blob.bin` + 3B shift stress** (`2,490,995 B`, **blind!**) | **`8` ✓** | `2,090,247 B` | `2,050,134 B` | `1,910,251 B` *(overfit ideal `1,305,474`)* | `1,977,339 B` | `2,000,176 B` | `1,929,380 B` | **`1,852,761 B`** (`1,852,692+69`) | **PASS** |
| **`blob.bin[80:]` ablation** (`2,490,912 B`, forced `B=8`) | `8` | `2,090,168 B` | `2,050,050 B` | `1,918,486 B` *(ideal `1,859,402`)* | `1,959,752 B` | `2,000,796 B` | `1,927,456 B` | **`1,836,726 B`** (`1,836,660+66`) | **PASS** |
| **`neg_control_rust_source`** (`86,180 B`) | `1` *(rej)* | `49,342 B` | — | — | `49,360 B` *(+18 B hdr)* | `12,768 B` | — | — | **PASS** |

- **HEADLINE RESULT (100% blind on Starter Trio `hard_single_file/blob.bin`, `2,490,992 B`):**
  - **`C09` (CCST, `66 B` metadata, zero `.npy` parsing!) + `xz -9e` = `1,836,586 B` (`73.73%`)**:
    - **`-44,703 B` (`-2.38%`) BELOW `zpaq -m5`** (`1,881,289 B`, `75.52%`, best single rival in `#192` scorecard!)
    - **`-36,152 B` BELOW `Chow-Liu` empirical-ideal order-0** (`1,872,738 B`) and **`-65,361 B` BELOW `Chow-Liu KT`** (`1,901,947 B`)!
    - **`-104,825 B` (`-5.40%`) BELOW `ctrl-prism-compress-v7-l3`** (`1,941,411 B`, which uses `.npy` magic!)
    - **`-163,590 B` (`-8.18%`) BELOW `tar + xz -9e`** (`2,000,176 B`) and **`-166,723 B` (`-8.32%`) BELOW `7zz-256m-fb273`** (`2,003,309 B`)!
    - **`-92,114 B` (`-4.78%`) BELOW plain byte `transpose + xz -9e`** (`1,928,700 B`)!
  - **Even with a 3-byte misalignment prefix (`b"\x01\x02\x03" + blob.bin`)**, `C09` blindly rediscovered `B=8` and hit **`1,852,761 B` (`-28,528 B` below `zpaq -m5`!)**.
  - **Honest scientific falsification check (`drift` vs `iid`):**
    - With **temporal drift** inside parent classes, `C09 RLE+O0` (`22,417 B`) **beat** `Chow-Liu KT` (`24,022 B`) by `-1,605 B` (`-6.68%`)!
    - Without drift (**shuffled i.i.d. rows**), `C09 RLE+O0` (`29,994 B`) **lost** to `Chow-Liu KT` (`24,022 B`) by `+5,972 B`, proving honestly that CCST's operational edge over Chow-Liu order-0 comes strictly from **preserving original row order inside parent tie groups** (feeding a 1D run/LZ/context coder like `RLE` or `xz -9e`, where `C09 + xz -9e` hit `24,232 B` even on shuffled rows — `-5,100 B` vs `raw xz -9e` and `-2,608 B` vs `transpose xz -9e`!).
  - **Note on fixture naming:** `make_synth_drift` produces 9-byte structs (`<HB + 3B + <BBB = 9 B`); function labels in `results_c09.json` still read `4096x8` from initial stub — `c09_B=9` verified exact!
  - **SortComp comparison:** Independent per-column sort lower bound (`log2(M!)/8 × B`) is `5,258,006 B` on `blob.bin` (2.1× expansion!) and `51,535 B` on the `36,864 B` synthetic fixture, confirming 0-permutation-bit parent-sorted materialization dominates explicit permutation coding.

---

### Prototype 3 — `C01`: Invertible Latent-Relation Factorization (Track 1)

- **Core mechanism:** Exact arbitrary-precision `Decimal` parsing (zero binary floats!) across CSV, JSON array, SQLite `INSERT` SQL dump, and HTML `<table>`; exact rational affine unit conversion (`Fraction(p, q)*x + b`) + explicit rounding mode (`HALF_EVEN`/`HALF_UP`/`DOWN`/`FLOOR`/`CEILING`); row permutation (`identity`/`reversed`/delta); `extra_k` row bitvector; dialect templates; exact sparse byte-edit patch preserving every typo, spacing quirk, CRLF, and extra row; per-file CRC32C. **Zero hardcoded unit constants!**

| Fixture (4 files, raw B) | `C01` Accepted? | `7zz-64m-fb273` solid | `per-file xz -9e` | `solid raw xz -9e` | **`C01` total (exact)** | Exact? |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **`cross_format_units_400rows`** (`98,719 B`) | **YES** (`4/4` views) | `13,238 B` | `13,844 B` | `13,716 B` | **`3,654 B`** *(uncomp patch `235 B`)* | **PASS** |
| **`cross_format_neg_control_400rows`** (`98,705 B`) | **NO** (`no_shared_relation`) | `13,178 B` | `13,796 B` | `13,464 B` | `13,494 B` *(fallback raw)* | **PASS** |
| **`ordinary_folder_csv_json_probe`** (`9,304,310 B`, 7 real files) | **NO** (`no_unique_key`) | — | — | — | `1,630,910 B` *(fallback raw)* | **PASS** |

- **Exact discovered relations on `cross_format_units_400rows` (zero hardcoded unit tables!):**
  - `metrics.json`: `len_ft = meters * 1250/381` (`scale=2`, `399/400` exact — typo `999.99` preserved byte-exact via sparse patch!), `temp_f = temp_c * 9/5 + 32` (`scale=1`, `400/400` exact!), reversed row order (`1 B` flag!), extra space quirk preserved byte-exact!
  - `records.sql`: `len_cm = meters * 100/1` (`scale=0`, `400/400` exact!), sorted by `(site, id)`.
  - `report.html`: `TempF = temp_c * 9/5 + 32` (`400/400` exact!), `LengthIn = meters * 32874/835` (`362/400` exact; remaining 38 rows covered in the `235 B` sparse patch — note improving exact-rational rounding tie-break finds `5000/127`!), extra `TOTAL` row preserved via `extra_k` bitvector!
- **Result:** **`3,654 B` vs `13,238 B` tuned solid `7zz` (`-9,584 B`, `-72.40%`, `3.62×` smaller!)** with **zero false positives** on the identical-header negative control!
- **Honest scope caveat:** Real `starter_v1/ordinary_folder/` contains 7 unrelated public datasets (diamonds, taxis, earthquakes, cities, police killings, movies, SPDX licenses) and yielded **0** cross-format table clusters (`no_unique_key`). Thus `C01` is high-impact on real business/reporting/export bundles (CSV+XLSX+JSON+SQL+HTML of the same dataset) and zero-cost/zero-regression when absent.

---

## 3. Recommended Next Steps (Phase 2 Integration Path)

1. **`C09` `[NON-SRCC]` (Immediate huge win on real binary/array/struct files!):** Wire blind CCST (with exact safe header + MDL gate + fast Rust counting sort) as a generic `prism-lzx`/archive preprocessor — **already beats `zpaq -m5` on `hard_single_file/blob.bin` by `-44.7 KB` (`-2.38%`) completely blind!** Next test across ALL `dev_corpus_v1/` single files (incl. `cmix`/`paq8px` comparison once `arch-rivals` delivers specialist frontier!).
2. **`C03` (Immediate win attacking `1.01 MB` `ReplayResiduals` on `already_compressed/`!):** Expand the simulator library beyond 10 presets (matching `.NET`/SharpZipLib/`libdeflate`/`zlib` `memLevel` & hash rules) + persistent `(cluster_c, s_t)` adaptive residual coder inside `prism-peel`, and verify on ALL `1,891` embedded DEFLATE streams in `already_compressed/` (ZIP/OOXML + PDF Flate + `.gz` + PNG `IDAT`) vs `precomp + 7zz-256m` (`19,848,949 B`)!
3. **`C01` (Domain-defining cross-format research win):** Harden parsers (CSV dialects, XLSX XML sheets, SQLite binary tables, malformed HTML), refine `5000/127` rational search, and benchmark on uncontrived multi-format export bundles (plus negative controls).
4. **Deferred survivors (for Phase 2/3):** `C05` `[NON-SRCC]` (`GF(2)`-linear table scan — audit real frequency in binaries first), `C12` `[NON-SRCC]` (compact `<384 B` probability-DAG search vs `zpaq`/`cmix`), and `C10` (strictly as internal greedy-vs-OPT regret diagnostic on tiny folders).
