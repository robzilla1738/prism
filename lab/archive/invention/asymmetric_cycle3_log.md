# Asymmetric Cycle 3 Pre-Implementation Invention Log (`#271`)

**Timestamp (UTC, before coding any Cycle 3 contender):** `2026-12-21T18:11:11Z`  
**Author:** `arch-inventor` | **Scope:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/`  
**Zero rival source reads:** `.archive-rivals/` source code has NOT been read. All prior-art disclosures below reflect standard textbook/published literature.

## Honest Prior-Art Disclosure
- **Parameterized pattern matching & canonical variable renaming:** Baker (*STOC 1993*, parameterized suffix trees); de Bruijn indices (1972) for lambda-calculus alpha-equivalence; compiler/AST normalization and source-code minifier/de-minifier tokenization; `p-strings` / symbolic-identifier canonicalization in code compression.
- **Approximate / gapped / multi-edit LZ copy:** `bsdiff`/`bspatch` (Percival 2003), `vcdiff`/`xdelta3` (RFC 3284), `rsync` rolling delta, `LZ77` with mismatch/edit tokens (e.g., `LZ4`/custom delta coders, `Zstandard` dictionary/patch).
- **Adaptive context mixing & striped parallel decoding:** `PAQ`/`ZPAQ` (Mahoney), `cmix` (Knoll), `PPM*`/Cleary-Teahan (1997), `PPMd` (Shkarin), `BSC`/`bzip2` block-parallel BWT, `zstd` `--rsyncable`/chunked frames, `pigz`/`pixz` parallel blocks, dictionary warm-start (`zstd` `ZDICT` / pre-trained prefix).
- **Deflate match-deferral / preflate:** `preflate` (Dirk Steudel), `C03 v3` (`A14`, narrow pooled `θ*` + persistent state-conditioned residual coding).

---

## Diagnostic Evidence Triggering Cycle 3 (`02_code_file.js` `16,384 B`, `echarts_64K` `65,536 B`)
- `02_code_file.js` `2 KiB` slices (`xz -9e` / `brotli-11`):
  - `[0..2048]` (Apache+MIT header): `1,156 / 809 B`
  - `[2048..4096]` (minified JS): `1,068 / 823 B`
  - `[4096..6144]` (glyph-width literal table `"007LLmW..."` + JS): `1,140 / 939 B`
  - `[6144..8192]`, `[8192..10240]`, `[12288..14336]`, `[14336..16384]`: `848–916 / 679–735 B`
  - `[10240..12288]`: `1,068 / 877 B`
- **Key diagnostic #1 (`A19` generic multi-edit copy probe, `max_edits=3`):**
  - `02_code_file.js`: `13` near-hits (`565 B` covered, `52` edits, est. net save **`45.3 B`**) — *tiny!*
  - `echarts_64K`: `78` near-hits (`2,808 B` covered, `312` edits, est. net save **`141.9 B`**) — *tiny!*
- **Key diagnostic #2 (`A19-P` parameterized local-symbol probe, Baker 1993 style):**
  - `02_code_file.js`: `w=6` tokens `raw_rep=1,943` vs `canon_rep=2,875` (**`+932` extra matches, `8,158` gross chars**); `w=20` tokens `340` vs `473` (**`+133` extra matches, `4,376` gross chars!**).
  - `echarts_64K`: `w=6` tokens `9,157` vs `14,729` (**`+5,572` extra matches, `43,185` gross chars**); `w=20` tokens `1,296` vs `2,248` (**`+952` extra matches, `23,375` gross chars = `35.7%` of file!**).

---

## Cycle 3 Contenders

### `A19` — Window-Anchored Multi-Edit Copy-Patch LZ (Generic, Any Byte Stream)
- **Mechanism:** Slow encoder searches `(dist, len, [(pos_k, byte_k)])` for `k <= 3` byte mismatches inside a copy when net bit cost (copy token + `k` edit offsets + `k` edit literals) < optimal exact-LZ split. Decoder executes `memcpy` + `k` byte writes (`> 500 MB/s`, zero search).
- **Reversibility:** Exact: copy writes `dst[i..i+len]`, sparse patch loop overwrites `dst[i+pos_k] = byte_k`.
- **Full byte cost:** Charged 100% (tag + dist + len + edit count + delta-positions + edit bytes).
- **Falsification bar (`G7`):** Must beat `A12` (`Oodle`-class) AND `7zz` by `>= 5%` on `02_code_file.js` / `echarts.min.js` / `k8s_swagger.json` / `03_mixed_folder` to justify keeping; otherwise **RETIRE** (diagnostic already predicts tiny `~0.3%` gain for generic byte mismatches!).

### `A19-P` — Reversible Parameterized Symbol-Slot Split / Copy (`ParamSplit` + `ParamLZ`)
- **Mechanism (two variants, 100% lossless, zero language-specific keyword dicts):**
  1. **`ParamSplit` (ultra-fast `> 500 MB/s` reversible pre-transform, stream-agnostic):** Identify an alphabet `A` of isolated single-byte identifier symbols (e.g., `c` in `a..z` surrounded by non-alphanumeric bytes — or discovered dynamically from the file's own high-substitution single-byte slots!). Replace every occurrence of `c` in the main stream with a single unused canonical placeholder byte `φ` (escaping literal `φ` if all 256 bytes appear), producing:
     - **`skeleton` stream** (all alpha-equivalent templates collapse into exact LZ77/BWT/CM matches: `function(@,@){return @[@]=@[@]}`!)
     - **`vars` stream** (sequence of exact original bytes `t, e, t, e, ...`, coded either raw/o1/A12 OR via **last-seen MTF / `dist`-since-last-occurrence**, which collapses repeated variable names inside a scope into `0, 1, 2`!).
     - **Variant `ParamLZ` (stronger):** Inside an LZ copy match between `skeleton[pos..]` and `skeleton[cp..]`, bind each distinct placeholder position in the source match to its actual destination symbol via a tiny **alpha-rename map** (`src_var -> dst_var`, emitting ONLY new destination bindings not already implied by the match's source variable repetition pattern! e.g. `t,e,t,e` copying `a,b,a,b` pays **2** bindings, NOT 4!).
  2. **Reversibility:** Exact: decode `skeleton` and `vars` (or apply rename map during copy), replace each `φ` in order with its exact byte.
  3. **Prior-art check:** Explicitly credits Baker (*STOC 1993*) parameterized matching + de Bruijn indices + canonicalization transforms (`p-strings`). **Test question for `@arch-prior-art`:** Does reversible `ParamLZ` with *match-local bijection-binding coding* inside `A12` optimal-parse DP + static rANS clear a novelty bar, or is it `ENGINEERING_ONLY` combination?
  4. **Cheapest falsification test:** Run `ParamSplit` + `ParamLZ` on `02_code_file.js` (`16 KiB`), `echarts.min.js` (`1 MB`), `d3.min.js`, `k8s_v131_swagger.json`, `app.py`, and negative controls (`sqlite.html`, `blob.bin`). Must beat `nowrt`/`A12`/`7zz` by `>= 5%` with `>= 250 MB/s` decode (and charge 100% of `skeleton` + `vars` + headers!).

### `A17-Striped` — 16-Core Striped Adaptive Byte/Bit Model with Tiny Warm-Start Context Seed
- **Mechanism:** Split `>= 64 KiB` text/code/JSON/CSV files into `16` independent stripes (`64–256 KiB` each), prepending a tiny corpus-derived warm-start context seed (`<= 2–4 KiB`, compressed once and shared by all 16 stripes to prime `o0..o4`/word/PPM tables before decoding stripe bytes — zero external dict, zero model weights!). Decode all 16 stripes in parallel on Apple M5 Max (`18` cores).
- **Hypothesis & envelope math:** At `16` cores, `15–20 MB/s/core` yields `240–320 MB/s` aggregate (`<= 0.80× T7`). Compare **with seed** vs **without seed** (exact net bytes charging seed 100%!) AND measure **upgraded `fast_cm` v2** (adding byte-level `StateMap`/Run/Indirect/Multi-match + `SSE` + `o0..o8` + `camelCase`/bracket contexts) vs `PAQ8PX -8` (`4,165 B` `16K`, `14,134 B` `64K`, `~159.5K` `1M`).
- **Falsification bar:** Measure honest **Pareto `(bytes, wall_ms, MB/s, peak_RSS)`**. Retire if seed hurts total bytes or upgraded `fast_cm` v2 stays `< 10 MB/s/core` (`< 160 MB/s` @ 16 cores).

### `A15` (`C03-LUT`) — Encoder-Synthesized Match-Deferral LUT on Top of `C03 v3` + Static `tANS`
- **Mechanism:** On top of `C03 v3` (`real_100_zip_ooxml`: `51,753 B` vs `precomp+7zz-fb273 = 54,241 B`; `real_1661`: `3,929,282 B` vs `C03 v2 = 4,044,724 B`), inspect the exact **residual mispredicted encoder decisions** (lazy match deferral, tie-break, distance-choice) across real Deflate streams! Train a compact `128–512 B` deterministic lookup table (`LUT`) mapping `(match_len_bucket, prev_len_bucket, dist_bucket, next_match_delta_bucket)` -> `defer_bias` (charged 100% in the archive header!). Decoder performs 1 array lookup per decision (zero search).
- **Falsification bar (`G7`):** Test on `real_100_zip_ooxml` AND `real_1661_all_already_compressed`. Must widen `C03 v3`'s win over `indep_v3` / `precomp+7zz` AND preserve/improve decode speed (paired with exact sub-stream AND full-`19.69 MB` `already_compressed` denominators!).

### Anticipated Failure Modes
- `A19` generic byte-mismatch copy: likely `< 1%` net gain (edit overhead eats match extension).
- `A19-P` `ParamSplit`: `vars` stream may erase part of `skeleton`'s gain unless `vars` uses **match-local binding** (`ParamLZ`!) or `o1`/MTF relative-variable encoding; also negative control on English prose (`a`/`I`) and binary blobs must cleanly bypass (`0` regression).
- `A17-Striped`: `2–4 KiB` warm-start seed may cost more on `64–256 KiB` than it saves across 16 stripes unless stripes share high-order structure (`echarts.min.js`, `ordinary_folder`).
- `A15` `C03-LUT`: `C03 v3` may already capture `> 95%` of zlib/Deflate encoder determinism if remaining residual is mostly tied hash-chain collisions rather than predictable lazy-deferral rules.
