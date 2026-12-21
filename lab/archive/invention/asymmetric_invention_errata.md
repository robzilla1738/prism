# Asymmetric Invention Log Errata (Addressing `#255` Verification Audit)

- **Immutable Parent:** `asymmetric_invention_log.md` (`sha256: 0f76165ab5dcbeef42ba78b6885653a6e50f075d48e3d1d1b93fa4112739bacb` — preserved untouched)
- **Audit Reference:** `@arch-verifier` `#255` (`lab/archive/verifier/asymmetric_math_audit.md`)
- **Timestamp:** `2026-12-21T17:30Z`

All corrections below supersede the corresponding numeric estimates/bit-counts in `asymmetric_invention_log.md`:

1. **`A01` (`DVST-tANS`):**
   - Corrected hot-node cost: a direct 256-slot `u16` child table costs **`512 B/node`** (not `32 B/node` — `16×` correction!). Only store direct 256-slot LUTs on `N_hot <= 16` root-adjacent nodes (`<= 8 KiB`), or compact `C <= 16` byte-class tables (`32 B/node`), and binary-search / linear-scan small cold nodes.
   - Corrected dense `L=1024` table header cost: **`~150–220 B`** for dense 256-symbol distributions (up to `320 B` at raw 10-bit packing; `385 B` at 12-bit dense), not `<= 128 B`.
   - Corrected decode cycle estimate: dependent trie walk of depth `D` incurs **`~20–50+ cycles/byte`** serial unless capped at `D <= 4` or `1`-step byte-class FSM (`A03`).

2. **`A02` (`BDT-rANS`):**
   - Explicitly charge `pos_mod_m` selector (`+1 B` header).
   - Corrected internal node size: `7b lag + 8b mask + 1b type + 12b child = 28 bits` → **`4 B/node`** (not `3 B/node`).
   - Corrected serial decode latency: depth `6–10` dependent tree walk = **`~24–40 cycles/byte`** single-lane (parallelism comes from `P >= 18` independent sub-slices, not intra-slice depth).

3. **`A03` (`CFSP`):**
   - Corrected worst-case header cost for `(S=512, C=16, K=128)`: `512 × 16 × 10b ≈ 10.2 KB` (`δ`) + `512 B` (`emit`) + `~128 × 160 B ≈ 20.5 KB` (tables) ≈ **`~31 KB` total**. Break-even requires MDL shrinkage (e.g., `S <= 128, C <= 8, K <= 32` → `~3–6 KB`!) on `< 1 MB` files.
   - Corrected serial critical path: `>= 16–20 cycles/byte` single-lane due to `s_{t+1} = δ(s_t, cls[sym])` loop-carried dependency.

4. **`A05` (`MR-BWT-Par`):**
   - **Overflow fix:** `tile = 65536` overflows `u16`; store **`len - 1` as `u16`** (representing `1..=65536`) or use `u32`.
   - **Cache-tier fix:** `8 × (L 64 KiB + LF 128 KiB) = 1.5 MiB/core` — that is **L2-resident**, NOT L1d-resident (`12×` over M5 Max `128 KiB` L1d!). Use `16–32 KiB` tiles if targeting L1d residency, or state L2 latency accurately.

5. **`A06` (`A-CCST-SIMD`):**
   - Empirical test **replaces** the unverified `~1.79 MB` claim: initial standalone Rust prototype `proto_a06_rans.rs` (`A6S1`, zero CM/LZ/BWT/peel/dedup) hit **`1,928,314 B` at `13.69 ms` single-core (`182 MB/s`)** on `blob.bin` (`-75 KB` vs `7zz` `2,003,309 B` at `49.3 ms`). Exact gap to `ZPAQ`/`PAQ8PX` (`1.84–1.88 MB`) and `C09+d1+7zz` (`1.79 MB`) is now being measured directly!
   - Specify incremental `order_k` refinement in decode so multi-column sorting stays strictly `O(B * M)`.

6. **`A07` (`BDT-Perm`):**
   - Corrected per-row tree cost: `parent + orig_id` = `2 × ⌈log2(R)⌉` bits → **`26 bits/row` (`3.25 B/row`)** at `R = 4,324`, **`32 bits/row` (`4 B/row`)** at `R = 65,536` (not `14 bits/row`).

7. **`A08` (`F-SLP-SIMD`):**
   - **Kraft impossibility fix:** `256 + 2048 + 2048 = 4,352` active symbols **cannot** all receive `freq >= 1` inside `L = 4096`. Either raise table scale to **`L >= 16384` (14-bit)** or cap total active dictionary (`|T1| + |T2| <= 1792`, total `<= 2048`).

8. **`A09` (`ALFP-SIMD`):**
   - `AR(p)` with `lag = 1` has a loop-carried serial dependency; **only `lag >= SIMD_lanes / elem_bytes`** vectorizes directly. Accumulate in `i32`/`i64` (wrapping) to prevent `i8`/`i16` overflow.
   - **Correction on S-box LUT:** A standalone bijective 256-B substitution saves **0 bits** for order-0 coding/RLE-of-identical-bytes while costing `256 B`! Retain S-box/LUT **strictly** as either (a) pre-map before arithmetic `sub`/`AR` (e.g., rank-ordering sparse values so differences shrink) or (b) conditional `LUT[prev_lane]` inter-lane predictor.

9. **`A10` (`CDTS`):**
   - All `i128` rational-affine arithmetic must use `checked_mul` and Euclidean division (`div_euclid`/`rem_euclid`), falling back cleanly to literal patch on overflow.

10. **`A11` / `A12` (`AOP-LZ-tANS`, `DAG-LZ-Hybrid`):**
    - `1–4 MiB` chunks retaining `> 98%` of `256 MiB` solid density is **unproven** without `A16` shared basis `B` — treat as an empirical hypothesis to measure on `SB5` / `ordinary_folder`.
    - Explicit boundary sentinel for `pos < last_dist`: treat `prev_dist_byte = 0` (and `last_dist = 0` initially disables mismatch context bit).

11. **`A14` (`C03-tANS`):**
    - Replay decode CPU cost scales with **uncompressed output bytes** (e.g., `10:1` ratio = `10×` replay work per compressed byte — must measure against *output* `MB/s`, not archive `MB/s`!).
    - Always report **both** sub-stream `%` gain AND **full-corpus `%` gain** per Gate `G7`.

12. **`A16` / `A18` (`RO-Dict-Par`, `A-RDC`):**
    - Drop formal submodularity claim for `A16` (compressed marginal cost `cost(s | B)` is not strictly submodular).
    - Treat `A18`'s `est_time(c)` strictly as an **encoder pruning heuristic** — actual compliance with `<= 0.80 × T7`, `>= 250 MB/s`, `p95 < 250 ms`, `<= 1 GiB` RSS is proven solely by end-to-end fresh-process measurement (`independent_recompute.py`).
