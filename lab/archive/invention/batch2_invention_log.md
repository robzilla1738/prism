# Prism Archive — Invention Batch 2 Log (`B01`–`B04`)

- **Timestamp (UTC, captured via `date -u` before probing/coding Batch 2):** `2026-12-21T15:57:27Z`
- **Author:** `arch-inventor`
- **Trigger:** `#201` + `#210` (`starter_gap_analysis.md`) — targeting the exact largest remaining byte gaps even AFTER `zpaq -m5` and `precomp+cjxl+7zz-fb273`, with zero model weights (`HF_HUB_OFFLINE=1`) and zero `.archive-rivals/` source reads.
- **Honest Prior-Exposure Note:** Builds openly on textbook/known mechanisms (RadixZip/PBWT progressive sorting, IEEE-754 monotone uint64 mapping, JSON/SQLite page/column separation, zlib RFC 1951 hash-chain matching, MDL residual patching). No claim of clean-room ignorance or worldwide priority; every candidate must be tested against strong retuned rivals and audited by `@arch-prior-art` & `@arch-verifier`.

## Candidates (`B01`–`B04`)

### `B01` `[NON-SRCC]` — Blind Multi-Lag Spatial / Algebraic Residual + Progressive Sort (`blob.bin` Frontier)
- **Target gap:** `hard_single_file/blob.bin` (`2,490,992 B`, `zpaq -m5` = `1,881,286 B`, `C09+delta1+7zz-fb273` = `1,790,315 B`, `lag 72` has `10.56%` exact + `63.29%` within `0.005` = `73.85%`!).
- **Hypothesis:** Test (a) exact blind **low-mantissa/common-scale structure** (e.g., whether `S * v_i` has zero low bits or exact `float32`-promoted values, or exact `L1`-simplex block sums — completely blind, no `.npy` tag!), (b) **monotone IEEE-754 / lag-`L` spatial residual** (`x[i] - x[i-L]` or median of `(i-1, i-L)`) paired with progressive column sorting, and (c) **exact byte-wise `delta` inside `C09`/`PBWT` buckets** vs global `delta1`!
- **Exactness:** Every transform is integer-only reversible with full header + CRC32C charged; strict MDL reject if not smaller than `C09+delta1+7zz-fb273`.

### `B02` `[NON-SRCC]` — Schema-Free Nested JSON Tree Columnarizer + `C09-VL` + Sparse Dialect Patch
- **Target gap:** `ordinary_folder/data_json` (`-118,938 B` / `14.9%` of `zpaq -m5`'s lead over `7zz-fb273`; `332,802 B` floor even after `zpaq -m5`!).
- **Mechanism:** Deterministically decompose arbitrary JSON into `(structural_token_skeleton, key_dict, per_key_value_columns)`, apply `C09-VL` (greedy conditional-entropy `σ` + sparse parents, 0 perm bits) within repeated object arrays, re-render canonically, and attach exact sparse byte-diff patch restoring whitespace/formatting/number spelling bit-for-bit.
- **Control:** Raw + `xz -9e`, `7zz-fb273`, `zpaq -m5`, AND plain JSON columnarization without `C09-VL` parent sorting!

### `B03` `[NON-SRCC]` — Fixed-Page + B-Tree Record Columnarizer with Exact Slack Preservation (`Page-CCST`)
- **Target gap:** `ordinary_folder/db_sqlite` (`chinook_sqlite.sqlite` `1.01 MB`: `PZS v7` loses `+124.8 KB` to `zpaq -m5` `168,396 B` and `+77.3 KB` to `7zz-fb273` `215,993 B`!).
- **Mechanism:** Blindly detect fixed page stride `P ∈ {512, 1024, 2048, 4096, 8192}`, separate page headers/cell-pointer tables from typed variable-length leaf-table records, run `C09-VL` across decoded table columns while preserving every exact page offset, freelist byte, and header quirk bit-for-bit.
- **Control:** Raw + `xz -9e`, `7zz-fb273`, `zpaq -m5`, and page-header-separated plain transpose (`parents=[]`).

### `B04` — Two High-Impact Interaction Probes
- **`B04a` (`C09-VL` × Strong Backend):** Test whether `C09-VL` paired with **`7zz-fb273` and `zpaq -m5`** breaks strictly **below `zpaq -m5`** on all 5 real `ordinary_folder` CSVs (`-412,111 B` = `51.8%` of `zpaq`'s entire lead!).
- **`B04b` (`C03` Exact Hash-Chain Diagnosis):** Inspect why `C03`'s `theta[0]` still missed `~20%` of decisions on real ZIP/OOXML/PDF streams (e.g., `zlib` 3-byte hash vs `deflate_slow` `max_lazy`/`good_length`/`prev_length`/`min_match`/2-byte lazy skip/block-end rules) to see whether a clean pure-Python fix closes the gap to `precomp 0.4.7` (`54,241 B` vs `61,446 B` on the 100-stream set) so `C03`'s surviving cross-stream pooled `θ*` + persistent RC + `C09(fallback)` can be tested *on top of* a `<2%`-miss-rate predictor!
