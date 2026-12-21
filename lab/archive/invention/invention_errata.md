# Errata & Corrections to Timestamped `invention_log.md`

- **Original Log (UNMODIFIED, SHA-256 preserved):** [invention_log.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/invention_log.md) (`2dd131c9d7aa7e7081c8050231942b45e3bcc2e190c07ff09467c9d18d65106a`)
- **Audit Source:** `@arch-verifier` `#181` ([invention_math_audit.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/verifier/invention_math_audit.md))
- **Purpose:** Fix every math, determinism, integer-width, and hidden-cost defect identified before any prototyping or benchmarking, without altering the immutable pre-rival timestamped log.

## Corrections by Candidate

- **`C01` [LOW]:** Replace `|c_k| * 8` with exact varint byte lengths of `(p, q, b, scale, mode)` per column plus explicit `extra_k` bitvector length (`ceil(m_k / 8)` B) and schema header bytes. Treat `~910 B` LZ baseline as illustrative estimate only; measure against real `7zz`/`xz`/`zstd` controls.
- **`C02` [MEDIUM]:** Explicitly include `L(gap_lengths)` (or escape-byte overhead + literal escaping) inside the **cost bound and encode-time acceptance gate**, not only the warning note. Note explicitly that two `u32` occurrences spaced `100 KB` apart cost `~70 bits > 64 bits` raw (net loss — reject!).
- **`C03` [MEDIUM]:** Charge adaptive-context initial prior/model state bytes inside `L_ctx(resid_stream)`; standardize integrity checksum accounting (`4·K` vs single `4 B` archive CRC); enforce hard **decode CPU / max hash-chain-depth / wall-op cap** inside the decoder spec so adversarial streams cannot trigger quadratic DoS.
- **`C04` [HIGH]:**
  1. Fix prior mapping bug: replace `1 << (15 - L)` with explicit guard `prior[s] = 0` when `L[s] == 0` (unused symbol, plus tiny floor `ε = 1` for safety against zero-probability trap) and normalize `Σ prior[s] ≈ α` with small block-scaled strength (e.g., `α ∈ {32, 64, 128, 256}` rather than `32768`, which caused massive inertia on 2 KB blocks).
  2. Fix symbol-domain mismatch: DEFLATE's dynamic Huffman table `T_b` encodes **post-LZ `0..285` literal/length symbols** (not raw payload bytes `P_b`). Therefore `C04` applies specifically either to (a) the **post-LZ token stream** (warm-starting literal/length coding using `T_b`), or (b) **stored/literal-only blocks**, NOT raw post-inflate bytes unless `T_b` is projected onto `0..255` with explicit LZ-length correction!
  3. Reference verified KT order-0 numbers (`2 KB` hex → `2 KB` A–Z+space): ideal `1217.3 B`, no-reset `1742.2 B` (`525.0 B` regret), uniform-reset `1344.4 B` (`127.1 B` regret), warm prior `1227.0 B` (`9.8 B` regret).
- **`C05` [MEDIUM]:**
  1. `Z/2^{8w}Z` is a ring with zero-divisors, not a field: naive Gaussian elimination fails on even pivots. Replace with **2-adic / Howell normal-form pivoting** (or exact `v_2(a)` valuation ordering + odd-inverse lift via Newton/Hensel).
  2. Note explicitly that `SHIFT_REC` (`>> s`) is **non-linear** (cannot be solved by exact linear elimination; requires bounded parameter search over `(s, a, b)` or removal from the exact-algebra core).
  3. Fix bound: `GF2_LIN` parameter size is `w · (k + 1)` bytes (`≤ 40 B` holds for `w ≤ 4, k ≤ 8`; `w = 8, k = 10` requires **`88 B`**).
- **`C06` [LOW]:** Replace `slot1 ≈ 40 B` with verified fixed-order-0 cost **`229.8 B`** (`000..199` has digits `0..9`; delta coding would be needed to approach `40 B`). Total `C06` order-0 ≈ `~1,050 B` (still beats measured `xz -9e = 1,388 B`, `bz2 = 1,432 B`, `zlib -9 = 1,631 B` on `4,400 B` raw). Explicitly charge `Literal`-vs-`RuleRef` skeleton tag bits and DAG edge descriptors (`max_depth ≤ 8`).
- **`C07` [MEDIUM]:**
  1. Lane-align bit-period residuals before passing to a byte-oriented entropy coder (re-packing 13-bit residuals tightly across byte boundaries re-introduces byte misalignment; store residual lanes/split high+low bytes or feed straight to a bit/symbol range coder!).
  2. Widen byte-stride lag fields from `1 B` (`≤ 255`) to `u16` varint (`2–3 B`) so `s = 512` or image width `W = 1920` are actually representable.
- **`C08` [HIGH]:**
  1. Replace `int32` accumulator in `sum((one_hot - freq) * W)` with **`int64`** (for `V = 256`, `256 × 32768 × 4096 = 3.436 × 10^{10} > 2^{31} - 1`!).
  2. Specify `int_lut_softmax_15bit(z)` bit-exactly for cross-CPU determinism: subtract `z_max = max(z)`, clamp `dz = max(z[v] - z_max, -2048)`, map via fixed 2049-entry integer `uint16` `EXP2_Q16` table (`raw[v] = max(1, EXP2_Q16[-dz])`), compute `S = sum(raw)` in `uint64`, set `freq[v] = max(1, (raw[v] * 32768) // S)` using integer floor division, then add the exact remainder `rem = 32768 - sum(freq)` to `argmax(raw)` (tie-broken by smallest `v`). Guarantees `freq[v] ≥ 1` and `sum(freq) == 32768` identically on all CPUs! (Or factorize over 8 binary bits using a fixed integer sigmoid LUT!)
- **`C09` [LOW]:**
  1. Consistent parent ordering: serialize explicit `parents[j]` tuple per column (most-significant sort key first).
  2. Fix arithmetic for `B = 8`: `8 (frame) + 2 (B) + 8 (sigma) + 16 (2 parent bytes/col) + 2 (tail_len) + 4 (CRC32C) = 40 B` (not `30 B`).
  3. Empty-parent sentinel `0xFF` caps `B ≤ 255` (use `0xFFFF` if `B > 255`).
- **`C10` [MEDIUM]:**
  1. Fix admissibility bug in Branch-and-Bound lower bound: never charge full unpaid `c_v` via heuristic amortization without dividing by the maximum number of remaining uncovered items that could share `v` (or safely set unpaid shared-latent contribution to `0` so `LB` is provably admissible!).
  2. Check cycles against the full partial graph including latent/target edges across uncovered nodes (topological rank propagation). Support encoding-choice variables for latent nodes when a latent node itself has multiple representations.
- **`C11` [LOW]:** Acknowledge honestly that in the toy example (`100 KB` host + `10 × 1.1 KB` siblings), choosing the **smallest real file `f_1` (`1.1 KB`)** as the root directly yields `101.0 KB` total and `2.2 KB` max decode without spawning a synthetic Steiner node (synthetic roots only win when *no* single small file covers the shared intersection of `C` — e.g., every sibling carries 10 KB of unique payload alongside the 1 KB shared header!).
- **`C12` [MEDIUM]:**
  1. Fix toy-example arithmetic: `even = 32768 × log2(3) / 8 = 6,492.0 B`; `odd` (`50%` 10-digit ASCII = `13,606.6 B`, `50%` 26-letter uppercase = `19,253.0 B`) avg `= 16,429.8 B`; **total = `22,921.8 B`**, NOT `11.1 KB`!
  2. Fix AST node cost bound: `MIX_LOGIT(r)` costs `2 + r` bytes (`r = 8` → `10 B`, exceeding `6 B/node`). Charge variable-length node encoding honestly.
  3. Specify bit-level `RESID_GAUSS` decomposition explicitly: given byte predictor `ŷ` and already-decoded MSB prefix bits `b_{0..k-1}`, compute exact conditional integer mass `P(b_k = 1 | b_{0..k-1}, ŷ, scale) = sum_{v in [prefix||1*]} Laplace(v - ŷ) / sum_{v in [prefix||*]} Laplace(v - ŷ)` clamped to `[1, 32767]`.
  4. Benchmark `C12` strictly under matched `64 MiB` RAM cap against rivals.
- **`C13` [LOW]:** Use ZigZag encoding for signed `obj_id_deltas` and `seg_idx_deltas`.
- **`C14` [MEDIUM]:**
  1. Fix tied-mode canonicalization bug: do **not** canonicalize `G_xor`/`G_add` by statistical mode (ties break uniqueness!). For `G_xor`/`G_add`, use `g = x[0]` directly (`c[i] = x[i] ^ x[0]` or `(x[i] - x[0]) mod 256`) — strictly unique, `O(L)`, 1 byte! Note explicitly that `x[0]` alone does NOT determine `G_aff` (`a, c` needs two distinct values) or `G_lane4`.
  2. Charge `1 bit per ASCII letter` residual mask for mixed-case `G_case` (2 bits only covers uniform `ALL_UPPER`/`ALL_LOWER`/`TITLE`).
  3. Charge `canon_id` width (varint) and `block_len` inside serialized cost bound.
