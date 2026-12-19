# Prism Moonshot Roadmap — Status

> Store what changed. Recover exactly what was issued.
>
> This document records the moonshot plan and — honestly — which parts exist,
> which were measured and deferred, and which remain open. Claims below link to
> the code/tests that back them. Nothing here is marketing copy: items are
> marked **Done**, **Measured/deferred**, or **Open**.

Baseline: this tree started as the uploaded Prism PZM v1.0.0 reference
implementation (zero-dependency safe Rust + JS decoder). v1.1.0 (this tree)
keeps the frozen v1 wire format compatible (see `SPEC.md` §5) while landing
the performance, correctness, and trust work below. The interactive strategy
canvas from planning is summarized by the phases here.

For the state of the Apache-2.0 developer preview and the steps that still
require maintainer approval before it goes public, see
[Releasing Prism](docs/RELEASING.md). The general compression and Vault tracks
both remain active product goals.

## Scoreboard (redefine “10×” before chasing it)

| Metric | v1.0.0 baseline | v1.1.0 measured | Notes |
|---|---|---|---|
| Level-9 pack, repeated-pattern corpus | 13.6 s (pathological) | **0.073 s** | DP-parser LCP cache (`prism-vm/src/lz.rs`); ~186× on this corpus, identical bytes |
| Level-9 pack, 8.5 MiB corpus (worker bench) | 47.4 s | **0.52 s** | Same fix; pack SHA-256 identical before/after |
| Demo showcase pack L9 | 0.146 s / 39,619 B | 0.128 s / 39,635 B | +16 B = real mtimes in index (W3) |
| Demo pack time (peel side) | 83.6 ms | **58.6 ms** | Predictor/table reuse (`prism-peel`), byte-identical |
| Lab bench total wall (2.38 MB corpora) | 22.1 s | **7.1 s** | `lab/bench.py`, stdlib baselines, seed-pinned |
| Test suite | 7 tests (several silently skipping) | **183 Rust + 48 JS + 147 matrix + C99/Python** | Zero warnings, 0 skipped fixtures (1 ignored vector-gen helper) |
| Mutation robustness | Unmeasured | **914 archive + 50k ISA + 6k lift + 24k peel: 0 panics, 0 silent-wrong** | `tests/adversarial.rs`, `prism-isa`, `lift_roundtrip.rs`, `peel_adversarial.rs` |
| Cross-decoder agreement | JS untested vs Rust matrix | **12/12 cells, 147/147 checks (Rust↔JS↔WASM)** | `web/test_matrix.mjs`, `web/MATRIX.md` |
| Vault incremental (1-byte edit, 10 MiB) | Whole-file (10.5 MiB) | **81,072 B delta (0.77%, 1 new / 134 reused)** | `prism-vault` FastCDC + canonical `PVCR\x01` |
| Decompression throughput (in-memory VM) | ~12.7 MiB/s reported (wild corpus) | **554 MiB/s prose L9, 1.67–2.06 GiB/s source L6/L9** | Pure safe-Rust VM; wild-corpus container replay still slower |

The checked-in benchmark (`lab/REPORT.md`, commit `6d75008`, 3.78 MiB across
11 corpora) reports a size win against the best detected non-Prism baseline
on the weighted geometric mean across all three families
(`single_file_codec` **0.9745**, `container_structured` **0.4813**,
`history_retention` **0.8478**; standalone archives, not Vault vs. Restic/Borg).
Prism still trails the best detected encoder on `text_prose` (+2.35%) and
`source_like` (+8.53%), nearly ties `random_binary`
(+0.04%), and encodes slower than gzip/Deflate on compressible corpora.
Publish-the-losses is policy, not a footnote.

## Phase status

### 00 — Prism Lab (measurement) — **Done**
- Reproducible stdlib benchmark harness (`lab/bench.py`, <60 s, <50 MB corpus,
  no downloads, no network).
- Never-skip conformance fixtures derived from the [synthetic v1.0 demo archive](samples/README.md)
  (`crates/prism-archive/tests/lab_conformance.rs`): SOF0+SOF2 JPEG pair,
  FlateDecode PDF, stored-ZIP cross-container dedup, corruption must-fail.
- Seeded mutation/adversarial suite + Python fuzz harness (see above).

### 01 — Prism Velocity (speed) — **Done for v1 semantics**
- Reader: no per-read index clone, reused predictor scratch, O(1) path map,
  streaming extraction (`extract_file_to_writer*`).
- VM: DP LCP cache, slice-chunk match lengths, rANS early-abort-to-raw,
  compile-time Huffman tables, O(1) length/distance symbol encoding,
  JPEG replay emit batching — all exact-output (pack SHA-256 verified).
- Peel: predictor/table reuse, early-abort profile probes, parser hardening.
- Remaining known cost: predictor-guided DEFLATE/JPEG *replay* during decode
  (see Token Tape below) and pure-JS decode speed. Hardware SIMD remains
  future work; the portable safe-Rust oracle is the reference.

### 02 — Prism Intelligence (encoder routing) — **Done (per-file)**
- Per-file Never-Bloat: measured peel-cost estimator (real encoded frame
  lengths over dedup misses) decides peel-vs-store per container file before
  interning; archive-level all-Raw rebuild kept only as a last-resort net
  when the finished archive actually expands past total raw input.
- Learned/ML routing: **not** adopted — deterministic estimator won on
  evidence; revisit only with held-out data beating it (measure first).

### 03 — Prism Live (partial access) — **Done for DirectChunks; honest fallback elsewhere**
- `read_file_range` (pread semantics) decodes only overlapping clusters for
  `DirectChunks`; HTTP server serves true 206 partials with
  `X-Prism-Range: partial`, falls back explicitly (`full-reconstruction`)
  for stateful formulas, correct suffix/open-ended/416/HEAD handling.
- WebDAV depth/PROPFIND correctness; WASM `prism_read_range`.
- **Open:** checkpointed partial reads for DEFLATE/JPEG/PDF streams
  (needs v2 replay design), virtual-filesystem mounts (FUSE/Explorer/Finder).

### 04 — Prism Vault (persistent revisions) — **v2 canonical chunking done; CLI wired**
- `crates/prism-vault` + `prism vault` CLI (12 subcommands): deterministic
  FastCDC (`fastcdc-gear-v1`) + bit-exact post-peel canonical chunking
  (`PVCR\x01` recipes) for PDF/ZIP/Office/TAR/gz/zlib/PNG/JPEG, Never-Bloat
  fallback, immutable Prism-compressed packs, `PRISM_VAULT_MANIFEST_V2` (+
  v1 read/restore compat), rebuildable `index/chunks.idx` (`rebuild-index`),
  durable legal-hold pins (`pins.manifest`), mark-and-sweep GC with
  dry-run/quarantine, atomic publish, staged symlink-safe restore,
  `verify`, and offline-verified `.pzm` `export`.
- Measured: 1-byte edit on 10 MiB file → **81,072 B delta (0.77%, 1 new /
  134 reused)**; +37 B insert on 4 MiB → **98.1% chunk reuse**; reframed
  `.docx` → **571 B (0.38% of v1 pack)**; 4-revision 22.27 MiB history:
  whole-file `22.87 MB` → raw CDC `7.51 MB` → canonical CDC **`6.50 MB`**.
- **Open (future):** encryption at rest, multi-writer locking, pack
  compaction, external `JpegDctHint` forwarding for lone JPEG grids,
  remote sync.

### 05 — Prism Trust — **Hardened; independent audit & v2 envelope open**
- Crypto pinned to RFC 8439 / PBKDF2 / RFC 4231 vectors; verifier bugs fixed
  (non-canonical varints, length-overflow panics, u32 truncation, per-opcode
  param/arity/domain checks).
- **C-1 fixed:** OS-random AEAD salt, fail-closed (`SECURITY.md`).
- **M-2 fixed:** `PZM_INDEX_FRAME_ID` (`0xFFFF_FFFF`) reserved & enforced in
  both `prism-isa` and `prism-archive`.
- Resource bounds (`DecodeLimits`, `ResourceLimits`), checked arithmetic
  across `prism-isa`, `prism-vm` (`stitch.rs`, `archive_reader.rs`),
  `prism-lift`, `prism-peel`, `prism-archive`, `prism-wasm`, and JS decoder.
- Metadata preservation profiles (mode/mtime/empty dirs/symlinks) behind
  flag `0x04`, default no-overwrite unpack with case/Unicode collision checks.
- **Open:** independent professional crypto/format audit; PBKDF2/Argon2id
  agility via the drafted v2 authenticated envelope (`docs/V2-SPEC.md`).

### 06 — Construction-industry pilot — **Open (needs your data)**
- The decisive experiment remains a blinded, multi-organization project
  history (issue sets → addenda → closeout) vs. a tuned deduplicating backup
  (Borg/Restic-class) at equal retention. Entry criteria and buyer tasks are
  defined in the planning canvas; no savings are claimed without it.
- Domain roadmap stands: PDF resources → OpenXML members → IFC/STEP token
  streams. Proprietary formats stay opaque until documented + licensed
  fixtures exist.

### 07 — Prism as a standard — **In progress**
- Done: `docs/SPEC-APPENDIX.md` gap list + Independent Implementer Checklist,
  normative draft `docs/V2-SPEC.md`, machine-generated
  `docs/conformance-vectors.json` (self-verified against `prism-isa`),
  `prism-ffi` C ABI (`include/prism.h`, C99 smoke test, Python `ctypes`),
  offline `web/extractor.html` + `web/prism_sdk.mjs`, and 3-leg differential
  matrix (`147/147` checks, `web/MATRIX.md`).
- **Open:** unaffiliated third-party decoder written from the spec alone;
  second writer; formal standards venue.

## Research verdicts (measured, not vibes)

- **DEFLATE token tape** (`docs/TOKEN-TAPE.md`): replay is 10–35× faster
  than predictor search, but tape size ranges from 1.6% to 100.1% of
  plaintext (vs. a 265 B v1 recipe on the demo fixture). Verdict:
  **candidate for a future major version’s Live profile only**, as a new
  opcode (old readers clamp unknown profile ids and would silently
  mis-decode — profile reuse is unsafe). Not shipped in v1.1.0.
- **Representation-graph / near-duplicate delta / heat-aware placement /
  ML routing**: designed with explicit stop rules (planning canvas);
  none adopted yet — each must beat the shipped baseline by its stated
  margin on held-out data first.

## Explicitly not done (no nerfs, no vapor)

- No PBKDF2 iteration raise in v1 (would break v1.0 archives silently —
  specified in `docs/V2-SPEC.md`).
- No SIMD/GPU paths (portable safe-Rust oracle first; acceleration must be
  exact-output and separately dispatched).
- No Vault encryption-at-rest, multi-writer locking, FUSE mounts, cloud sync,
  external `zstd`/`7z`/backup benchmarks (tools not installed on runner),
  construction pilot results, or “industry standard” claim — until the
  gates above pass.
- The original README wild-corpus benchmark tables are retained in git
  history for the v1.0.0 tag; they were **not reproducible from shipped
  materials** and are superseded by `lab/` numbers.
