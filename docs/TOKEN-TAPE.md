# Token Tape — v2 candidate design note

Status: research prototype (`crates/prism-vm/examples/token_tape_bench.rs`),
measured 2026-12-18 on the Wave-3 VM. **Not wired into the pack path; no
format change.** This note records the design and the measured evidence for
a future decision.

## Recommendation (up front)

**Adopt only as a new Live/streaming opcode (`TokenTapeDeflate`, proposed
`0x15`); reject as a replacement for predictive replay in the archival
profile.** The tape decoder is 10–35× faster and needs no LZ search state,
but on real streams where a predictor profile reproduces the original
encoder's tokens, the v1 residual recipe is up to ~60× smaller than an
explicit tape. The tape only becomes size-competitive when it is itself
entropy-coded by the outer VM layers, and even then it cannot beat the
predictive recipe on predictor-friendly streams. Its wins are latency,
bounded deterministic work, memory, and JS parity — exactly what a Live
profile optimizes for.

## Background: v1 predictive replay

`Opcode::ReplayDeflate` (`0x11`) re-emits a container's DEFLATE stream from
the canonical plaintext plus a compact recipe. The recipe does **not**
store tokens. Instead the decoder re-runs a `ReferenceLzPredictor`
(11 profiles, hash-chain search with lazy evaluation) and the recipe stores
only the *residuals* where the real tokens differ from the prediction
(tags 0–4 plus "pending hits" runs of exact predictions). The encoder
(`prism-peel`) traces the original stream's tokens, picks the profile with
the best hit rate (often ≥97%, with an early exit), and emits residuals.

Consequences:

- **Size**: excellent when the predictor matches the original encoder —
  the demo gzip fixture's whole recipe is **265 bytes** for 65 536 bytes
  of plaintext.
- **Decode cost**: every token requires a hash-chain search (`predict`,
  plus a second `best_match_at` for the lazy check), hash insertions on
  `advance`, and a 320 KiB predictor scratch
  (`head` 128 KiB + `prev` 128 KiB + `head_gen` 64 KiB, plus overhead).
  Measured production replay of that gzip fixture: **1.54 ms / 64 KiB
  (≈42 MB/s)**.
- **Worst case**: adversarial or encoder-mismatched streams degrade
  gracefully (residuals grow), but decode work stays proportional to
  chain walks per token.

## Prototype measured

`token_tape_bench` captures tokens by walking the predictor once at
encode time (profile 3), serializes them as a tape, and times four paths
(median of 11, same machine):

- **A** predictor-search-only replay (re-walk + verify tokens)
- **B** tape decode + apply tokens to the output buffer
- **C** tape decode + fixed-Huffman DEFLATE emit (what a tape decoder emits)
- **D** predictor search + the same fixed-Huffman emit

Correctness: tape-apply output equals the plaintext (asserted in the
bench), and path C's emitted bytes were inflated externally
(`zlib.decompress(..., wbits=-15)`) back to the exact plaintext.

| Fixture | Plain | Tokens | Tape | A search | B apply | C tape+huff | D search+huff |
|---|---:|---:|---:|---:|---:|---:|---:|
| synthetic text 256 KiB | 262 144 | 19 092 | 74 378 (28.4%) | 16.79 ms | 0.29 ms | 0.47 ms | 17.16 ms |
| synthetic periodic 300 KiB | 300 036 | 1 225 | 4 729 (1.6%) | 0.58 ms | 0.04 ms | 0.02 ms | 0.60 ms |
| synthetic random 256 KiB (worst) | 262 144 | 262 020 | 262 400 (100.1%) | 6.91 ms | 0.01 ms | 0.74 ms | 7.99 ms |
| demo gzip plaintext (jsonl) | 65 536 | 4 833 | 16 001 (24.4%) | 1.31 ms | 0.04 ms | 0.06 ms | 1.35 ms |
| demo PDF Flate stream | 1 111 | 255 | 592 (53.3%) | 0.02 ms | 0.002 ms | 0.002 ms | 0.02 ms |

Reference points on the same machine:

- v1 production predictor replay (search + dynamic/fixed Huffman emit as
  recorded): **1.54 ms** for the demo gzip fixture; recipe **265 B**.
- Tape path C for the same fixture: **0.06 ms** (≈25× faster than
  production replay), tape **16 001 B** raw (≈60× the recipe).
- Worst case is honest: incompressible input makes the tape 100.1% of
  plaintext (all-literal runs are stored verbatim). An encoder must never
  choose tape there (see selection rule below). Even so, tape *decode*
  stays fast (path B is a memcpy); it is the size that fails.

Note the tape sizes above are **raw, pre-entropy-coding**. In a real
opcode the tape would be an input stream that the surrounding DAG can
entropy-code (e.g. via `Rans4x8`/`ContextRans` like every other stream).
Token varints and literal-run bytes entropy-code well, so the on-disk
tape would land much closer to the original DEFLATE size — but the v1
recipe would still usually win, because it never stores the ~97% of
tokens the predictor already knows.

## Proposed byte layout (v2 candidate, opcode `0x15`)

Format 1.2 assigned `0x14` to `DctAdaptive`, so the next free opcode is
`0x15`. Working name:
`TokenTapeDeflate`. Inputs mirror `ReplayDeflate`'s needs:

- `inputs[0]` = tape stream (possibly itself the output of a rANS node)
- `params` = `[envelope]` where envelope reuses the v1 container envelope
  numbering (`1`=raw, `2`=zlib, `3`=gzip, `4`=PNG IDAT split, `5`=JPEG
  10-stream is *not* applicable) so header/trailer handling is shared.

Tape body (the prototype format, tightened):

```
varint  plain_len          # must equal node out_len (checked)
varint  token_count
record*                     # exactly token_count tokens consumed
  0x00 litrun: varint(count>=1) byte[count]
  0x01 match:  varint(len-3) varint(dist-1)
```

Deviations from the prototype that a production format should make:

1. **Bound the fields**: `3 <= len <= 258` (split longer matches at encode
   time — DEFLATE's own limit, keeps emit trivial), `1 <= dist <= 32768`,
   `dist <= current output position`, litrun bytes within the tape.
   Violations are `CorruptStream`, never wraps.
2. **Drop `token_count` or keep it as a bound**: it is redundant given
   `plain_len` accounting (literals add `count`, matches add `len`), but
   keeping it lets a decoder pre-bound work and reject early. Keep.
3. **Block structure is the encoder's choice**: the prototype emits one
   fixed-Huffman block. A production decoder may instead emit the
   original block structure if the tape also records per-block Huffman
   tables — but that is a different, larger format ("tape+" below).
   For the Live profile, fixed-Huffman emit is enough: the goal is a
   valid re-emitted stream at bounded latency, not bit-exactness with
   the source encoder (any valid DEFLATE/zlib/gzip bytes are accepted by
   inflaters; checksums are recomputed from the plaintext as in v1).

Alternative considered — **"tape+"**: tape records grouped by original
DEFLATE block, with each block's Huffman lengths copied verbatim, so the
decoder re-emits the *bit-exact* original stream. This preserves
byte-exactness for consumers that hash the container file itself, at the
cost of storing dynamic-table descriptions. Not recommended for Live;
the archival profile already gets bit-exactness via predictive replay.

## Decoder resource bounds

A tape decoder's work is linear and data-independent in the ways that
matter for a zero-trust verifier:

- **Time**: O(tokens + plain_len). Each record is O(1) varint parsing plus
  a memcpy / `copy_within` of at most 258 bytes. No search, no backtracking,
  no chain-depth parameter.
- **Memory**: O(1) beyond the output buffer. Records are consumed
  streaming; tokens are never materialized. (Path B in the bench
  materializes nothing either — it applies records in place.)
  Contrast predictive replay: 320 KiB of predictor tables per concurrent
  stream, allocated even for tiny inputs.
- **Input bound**: worst-case tape expansion ratio is bounded by
  construction: a match record is at most 6 bytes
  (tag + 3-byte len varint is impossible since len ≤ 258 ⇒ 2 bytes;
  dist ≤ 32768 ⇒ ≤3 bytes) for ≥3 output bytes, and litruns are
  1:1 + O(log) overhead. A verifier can bound
  `tape_len <= plain_len + 2 * token_count + 2 * varint_len(plain_len)`
  and reject longer tapes before decoding. Archive frame bounds already
  cap the tape slice itself.
- **Determinism**: decode time does not depend on match quality, hash
  collisions, or profile choice. This is the property a Live/streaming
  profile wants; predictive replay decode time varies ~30× with content
  (0.02–17 ms across the fixtures above at similar sizes).

## JS parity cost

- **Tape decoder in JS**: ~100 lines — varint reader, two record kinds,
  `output.copyWithin`/typed-array sets. No tables, no search. Runs at
  memcpy speed.
- **Predictive replay in JS**: requires porting
  `ReferenceLzPredictor` (hash chains, lazy matching, 11 profiles) plus
  the residual-tag state machine ("pending hits" bookkeeping). That is
  the single most expensive opcode to keep at parity in the JS decoder,
  and the easiest to get subtly wrong (tie-breaking in chain walks).
  In Wasm the Rust code is reused, so parity cost is a JS-only concern —
  but it is precisely the JS decoder that a tape opcode makes cheap.

## Why this must be a new opcode, not a new profile

`ReplayDeflate` recipes begin with envelope + a **profile id byte**, and
old readers clamp unknown profile ids:
`PREDICTOR_PROFILES[(profile_id as usize).min(PREDICTOR_PROFILES.len() - 1)]`
(in both `ReferenceLzPredictor::new` and `reset`). A future "profile 11 =
tape" would therefore **silently decode with profile 10** in every
already-shipped reader: no error, wrong bytes out (or a corrupt-stream
error far from the cause). Silent wrong-output is the worst failure mode
for a zero-trust format.

By contrast, unknown **opcodes** hard-reject: `DagRecipe` decoding maps
the opcode byte through `Opcode::from_u8` and returns
`IsaError::UnknownOpcode` on no match, before any execution. A tape
opcode (`0x15`) is therefore safe to deploy ahead of reader support:
old binaries refuse the archive loudly instead of mis-decoding it.
Rule: **never allocate profile ids ≥ 11; tape is opcode-level.**

## Encoder selection rule (when tape wins)

The encoder has all three options at pack time and should measure, not
guess. Recommended policy:

1. **Incompressible / stored** (`tape_len ≥ plain_len`, or the stream is
   stored-block DEFLATE): direct/stored represents it best; neither tape
   nor predictive replay should be chosen. (Prototype worst case:
   random data, tape = 100.1% of plaintext.)
2. **Archival profile, predictor-friendly stream** (hit rate high,
   recipe small): predictive replay. This is the common case for
   re-emitting third-party gzip/PDF/PNG streams — the demo gzip recipe
   is 265 B vs a 16 001 B raw tape.
3. **Live/streaming profile, or low predictor hit rate, or a hard
   decode-latency/memory bound**: tape. Also choose tape when the
   encoder's own parser found tokens no profile reproduces (residual
   recipe would approach tape size anyway, while decode stays slow).
4. Always compare the *entropy-coded* tape size (after the DAG's normal
   rANS layer) against the recipe size; pick tape only if it is smaller
   **or** the profile mandates bounded decode. Never pick tape on raw
   size alone in the archival profile.

A tape encoder does not need the predictor at all: any LZ77 parser
(the lift/FieldLz machinery already in the tree) can emit tokens
directly. The prototype's predictor walk is just the cheapest correct
parser already available in `prism-vm`.

## Open questions before any adoption

- Entropy-coded tape sizing: measure the tape through the actual
  `FieldLz`+`ContextRans` subgraph used for other streams; the raw
  numbers above overstate tape cost. If entropy-coded tape lands within
  ~1.2× of the recipe on predictor-friendly streams, the Live-only
  restriction could be revisited.
- Matches longer than 258: splitting at encode time adds ≤1 record per
  258 bytes; confirm no pathological interaction with litrun grouping.
- Envelope parity: tape emit currently always uses fixed Huffman; for
  large archival-grade streams dynamic Huffman would shrink the
  re-emitted container — but container size is the *archive's* problem
  only insofar as consumers re-inflate it; the tape itself is what the
  archive stores.
- Interaction with `ReplayDeflate` envelope 4 (PNG IDAT re-splitting)
  and envelope 5 (JPEG): tape applies to envelopes 1–3 as proposed;
  PNG/JPEG containers keep their current paths.

## Evidence pointers

- Prototype: `crates/prism-vm/examples/token_tape_bench.rs`
  (`cargo run --release --example token_tape_bench -p prism-vm`).
- Predictor: `crates/prism-vm/src/deflate_replay.rs`
  (`ReferenceLzPredictor`, `PREDICTOR_PROFILES`, profile clamping).
- Current recipe generation (for comparison): `prism-peel`
  `encode_raw_deflate_recipe` / `select_best_predictor_profile`.
- JPEG/DCT replay performance work that motivated bounded-decode
  interest: see the Wave-3 commit (`jpeg_replay.rs` emit batching).
