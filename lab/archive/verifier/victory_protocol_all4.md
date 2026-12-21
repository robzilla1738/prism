# Prism Archive — All-Four Victory Protocol (`prism-all4-victory-protocol-v1`)

- **Owner:** `arch-verifier` (sole seal holder, `BENCHMARK LOCK` owner, veto authority)
- **Frozen Date (UTC):** `2026-12-21T17:26:08Z`
- **Status:** **PRE-REGISTERED BEFORE BLIND DATA** (`HF_HUB_OFFLINE=1`, zero AI model weights, zero blind panel downloads until code freeze + `@arch-rivals` runtime curve)
- **Machine-Readable Contract:** [victory_protocol_all4.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/verifier/victory_protocol_all4.json) (SHA-256 frozen in `victory_protocol_all4.sha256`)
- **Preserved Untouched:** [sealed_corpus_spec.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/verifier/sealed_corpus_spec.md) and [resource_budgets.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/rivals/resource_budgets.json)

> **Mandate:** *"Smaller than all four (`7-Zip`, `ZPAQ`, `PAQ8PX`, `cmix`), faster to open (than tuned `7-Zip`)"* — achieved by the **EXACT SAME Prism archive artifact** (same SHA-256 for size and speed). Symmetric bit-level CM (e.g. `cm_max.rs`) is strictly an engineering comparator, NOT the shipping fast-restore profile and NOT an originality claim.

---

## 1. Entrants, Tracks & Charged Bytes

- **Primary Four Rivals (`R`):**
  1. `7zz_tuned`: tuned solid LZMA2 (`7zz -mx=9 -md=256m -ms=on -myx=9 -mfb=273`, ext-sorted/tuned solid ordering; exact pinned CLI in tools manifest).
  2. `zpaq_m5`: `zpaq -m5`, fresh archive per input.
  3. `paq8px_8`: `paq8px -8`, external dictionary disabled by default.
  4. `cmix_v21`: `cmix v21`, verified round-trip (any external dictionary/sidecar charged if ever used).
- **Speed Reference (reported separately, does not replace `7zz_tuned` in `B`):** `7zz_fast` (fast-extraction 7-Zip configuration).
- **Prism Headline:** `prism_auto` — **one fixed automatic profile** across every unit in a panel. No per-file cherry-picking. Any best-of-prespecified-settings sweep is reported separately as diagnostic only.
- **Tracks (never blended):**
  - **Codec Track:** identical raw single file OR byte-identical deterministic canonical TAR stream (verified identical input SHA-256 across every entrant).
  - **Desktop Track:** (a) portable tree manifest track (paths, types, lengths, SHA-256, empty dirs, modes, `mtime_sec`, symlinks); (b) stricter macOS APFS fidelity side-track (xattrs, resource forks, Finder tags, ACLs, hardlinks, sparse files, `.app`, NFD/NFC, case collisions).
- **Charged Bytes:** sum of exact logical `st_size` bytes across ALL output files needed to reconstruct the input (archive, sidecars, dictionaries, headers, tables, CRCs, manifests). `allocated_bytes` logged separately.

---

## 2. Panel Design & Coverage / Censoring Rules

1. **Two Disjoint Blind All-Four Panels (`panel_a`, `panel_b`):**
   - Disjoint from each other and from `starter_v1`, `dev_corpus_v1`, `holdout-v1..v7-data`, and `pzm-archive` under all 6 exclusion gates in `sealed_corpus_spec.md` Section 1.
   - Each panel contains **`>= 30` independent `source_id` units** across **`>= 10` distinct format/content families**.
   - Per-unit byte cap: finalized **before** panel fetch from `@arch-rivals`'s dev runtime curve (`16 KB–1 MB` slices; provisional hard ceiling `<= 4,000,000 B` matching `resource_budgets.json` `cmix_v21` cap) so all four rivals finish cleanly within budget.
   - **Single-reveal rule:** any post-reveal code edit or retune invalidates the revealed panel(s) and requires minting new disjoint panel(s).
2. **Separate Desktop Performance Panel (`desktop_perf_panel`):**
   - Local large files (`>= 64 MiB` target, outside `cmix`/`paq8px` budget) for sequential restore throughput, separate multi-file trees for small-file throughput, and frozen begin/mid/end member seeds (`>= 30` random small-member queries) plus peak decoder RSS.
3. **Coverage & Censoring (Hard Rejection):**
   - Headline All-Four panels require **100% completion** of `7zz_tuned`, `zpaq_m5`, `paq8px_8`, `cmix_v21`, and `prism_auto` on every scored unit.
   - **5 hard-rejection gates** (enforced by both `all_four_scorer.py` and independent `independent_recompute.py`):
     1. Missing tool row (`TIMEOUT`, `OOM`, `OPEN_UNAVAILABLE`, `ERROR`, omitted).
     2. Unverified restoration (`exact != True`).
     3. Mismatched or mixed input manifest hashes.
     4. Mismatched Prism artifact SHA-256 between size and speed rows.
     5. Mismatched resource tier, track, or thread policy.
   - Separate overflow/overnight scoreboards may log `EXCEEDED_BUDGET` in a dedicated coverage table; never impute and never count timeouts/unavailables as Prism wins.

---

## 3. Pre-Registered Victory Gates (G1–G7)

For each panel `D ∈ {panel_a, panel_b}`, let `P_i = bytes(prism_auto, i)`, `R_{r,i} = bytes(r, i)`, and `B_i = min_{r ∈ R} R_{r,i}`. Let `T_i` and `T7_i` be median paired fresh-process **end-to-end** restore wall seconds for `prism_auto` (exact same `artifact_sha256`) and `7zz_tuned`.

| Gate | Requirement | Scope |
|:---|:---|:---|
| **G1 Exactness & Safety (VETO)** | `100%` fresh-process restore exactness (bytes SHA-256, paths, types, lengths, promised metadata). `0` silent corruption, `0` promised metadata drops, `0` CRITICAL adversarial findings. | Every archive & track |
| **G2 Consistently Smaller** | Strict `P_i < B_i` (**ties are NOT wins**) on **`>= 70%`** of units. Beat every individual rival `r ∈ R` AND `B` on aggregate total, workload median savings, and equal-category mean savings. `L1SO > 0%` and `L1CO > 0%` vs `B`. | Each of `panel_a` & `panel_b` independently |
| **G3 Material Size Gain** | Aggregate `S_total = 100*(1 - ΣP/ΣR)`: **`>= 20%`** vs `7zz_tuned`, **`>= 10%`** vs `zpaq_m5`, **`>= 5%`** vs `B`, `> 0%` vs `paq8px_8` & `cmix_v21`, with cluster-bootstrap CI lower bound `> 0%`. | Each of `panel_a` & `panel_b` independently |
| **G4 Faster Extraction** | Complete end-to-end fresh-process wall time (independent SHA-256 verify timed separately as `verify_wall_s`; `codec_dec_s` diagnostic only): **`ΣT / ΣT7 <= 0.80`**, paired **`median(T7/T) >= 1.25×`**, **`p95(T/T7) <= 1.10`** (linear interpolation). Single-thread and parallel reported separately. Also report vs `7zz_fast` and all rivals. Contended runs (`loadavg1 > 4.0`) cannot pass final quiet-host gate. | Each of `panel_a` & `panel_b` independently |
| **G5 Simultaneous Win** | **`>= 60%`** of units satisfy `P_i < B_i AND T_i < T7_i` on the **exact same `artifact_sha256`**. Stricter `P_i < B_i AND T_i < min(all 4 T)` counted and reported separately. | Each of `panel_a` & `panel_b` independently |
| **G6 Desktop Use** | Large-file local sequential restore **`>= 250 MB/s`** (report both decimal `MB/s` and `MiB/s`; small-file trees reported separately). Random small-member extraction across begin/mid/end frozen seeds **`p95 < 250 ms`**. Peak decoder RSS **`<= 1 GiB` (`1,073,741,824 B`)**. Encode wall time and RSS logged alongside. | `desktop_perf_panel` (and RSS/random-member on all desktop archives) |
| **G7 Original Contribution** | Declared mechanism `M` removed and remaining system **retuned** worsens total bytes on preregistered unseen target class `U_M` by **`>= 5.0%`** at equal restore cost (`ΣT_with <= 1.05 * ΣT_without`), beats retuned prior-art control `C_M`, AND reports **full-corpus** effect (bytes and `%` of complete archive, never sub-stream denominator only). Prior-art verdict must NOT be `KILLED_BY_PRIOR_ART` (patent awareness flagged separately). | Target unseen class `U_M` + full corpus |

---

## 4. Statistical, Timing & Contention Protocol

- **Cluster Bootstrap:** `B_boot = 10,000`, `seed = 20261221`, resampling unique `source_id` clusters with replacement (all units sharing a `source_id` move together to avoid pseudo-replication).
- **Multiple Comparisons:**
  - Across panels: **intersection-union test** — BOTH `panel_a` and `panel_b` must independently pass G1–G5.
  - Within each panel across 5 superiority contrasts (`7zz_tuned`, `zpaq_m5`, `paq8px_8`, `cmix_v21`, `B`): **Holm-Bonferroni** at family-wise `alpha = 0.05`. Publish both nominal `95%` percentile CIs `[q_0.025, q_0.975]` and conservative Bonferroni simultaneous `99%` CIs `[q_0.005, q_0.995]`.
- **Randomized Paired Fresh-Process Timing:**
  - Minimum **`5` randomized `AB`/`BA` pairs** per `(workload, prism_auto, 7zz_tuned)` for headline gates, deterministically seeded (`seed = 20261221`).
  - Automatically escalate to **`10` randomized pairs** if any aggregate/median/p95 ratio lands within `±10%` of its gate threshold (`[0.72, 0.88]`, `[1.125, 1.375]`, or `[0.99, 1.21]`).
  - Explicitly record cache regime (warm vs cold); never mix warm and cold timings in one ratio.
  - Measure per-child peak RSS on macOS via `/usr/bin/time -l` (`maximum resident set size`, bytes) rather than cumulative `RUSAGE_CHILDREN`.
- **Host Lock & Contention:** Sole `BENCHMARK LOCK` held by `arch-verifier`. Log `loadavg` before/after every run. Any run with `loadavg1 > 4.0` is flagged `CONTENDED` (deterministic byte counts remain valid; timings are provisional only and cannot clear quiet-host G4/G6 gates).
- **Independent Second-Harness Cross-Check:** `independent_recompute.py` must agree with `all_four_scorer.py` within `0 B` / `0` counts / exact hashes / `1e-4` pct-ratio / `1e-3 s` wall time; any larger discrepancy hard-fails!

---

## 5. Earlier-Facts Audit Appendix (Baseline Reality Check, Verified 2026-12-21)

Verified directly from [phase1_baseline.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/verifier/phase1_baseline.json) and `target/teardown-p2b*/`:

1. **`already_compressed` carries almost all Starter Trio wins:**
   - Phase 2B (`p2b-final`: `ordinary_folder` `4,447,989 B`, `hard_single_file` `1,885,308 B`, `already_compressed` `21,245,302 B`, total `27,578,599 B`):
     - vs `7zz-solid-256m-extsort-fb273` (`31,897,951 B`): `-4,319,352 B` (`+13.54%`); `already_compressed` alone is `3,777,905 B` = **`87.46%`** of total win.
     - vs `zpaq -m5` (`30,884,725 B` in `phase1_baseline.json`): `-3,306,126 B` (`+10.70%`); `already_compressed` alone is `3,683,318 B` = **`111.41%`** of total win.
   - **Excluding `already_compressed` (`ordinary_folder` + `hard_single_file` = `6,333,297 B`):**
     - vs `7zz-fb273` (`6,874,744 B`): `-541,447 B` (**`+7.88%`**, far short of `>= 20%`).
     - vs `zpaq -m5` (`5,956,105 B`): **`+377,192 B` (`-6.33%` WORSE than `zpaq -m5`)**.
   - *(Note: `phase1_baseline.json` `zpaq-m5` 3-folder sum is `30,884,725 B` vs `30,884,722 B` quoted in `#246`, a `3 B` difference confirming why independent recomputation from raw artifacts is mandatory.)*
2. **`C03` denominator check (`p2b-v2`, `#239`):**
   - `C03 v2` delta: `21,421,510 − 21,347,638 = 73,872 B` = **`0.346%`** (`~0.35%`) of the complete `already_compressed` archive (`21,347,638 B`) and **`0.267%`** of the 3-folder total (`27,680,935 B`), compared to `8.46%` of the `DeflateRecipes` sub-stream (`873,191 B`).
   - `C03 v1` delta (`p2b`): `21,560,250 − 21,496,997 = 63,253 B` = **`0.294%`** of `already_compressed` (`21,496,997 B`).
   - `no-c03` was not rerun on `p2b-final` (`21,245,302 B`).
3. **Extraction speed deficit today (`phase1_baseline.json` & `phase2a_max.json`, contended host):**
   - `7zz-fb273` restore: `0.216s` (`ordinary_folder`) + `0.074s` (`hard_single_file`) + `0.217s` (`already_compressed`) = `0.507s`.
   - `prism-pack-dense` (Phase 1): `6.303s` + `0.037s` + `2.655s` = `8.995s` (**`17.7×` slower** than `7zz-fb273`).
   - `prism --profile max` (Phase 2A): `3.406s` + `0.032s` + `2.05s` = `~5.49s` (**`~10.8×` slower** than `7zz-fb273`).
