# Token Tape — v2 candidate design note

The [research benchmark](../crates/prism-vm/examples/token_tape_bench.rs)
tests an alternative way to replay DEFLATE tokens. The [v2 archive draft](V2-SPEC.md)
reserves opcode `0x15` for this proposal. The [v1 archive](../SPEC.md)
uses `ReplayDeflate` (`0x11`). Neither the archive writer nor the
[standalone stream presets](STREAMS.md) emit `TokenTapeDeflate`.

## Recommendation from the December 18, 2026 experiment

Consider token tape for a future Live profile. Retain predictive replay
for archives. On the demo gzip fixture, the prototype emitted fixed-Huffman
bytes in 0.06 ms versus 1.35 ms for predictor search with the same emitter.
The raw tape cost 16,001 bytes versus 265 bytes for the archive recipe.
The measurements below cover replay on the Wave-3 VM. They do not measure
end-to-end compression, JavaScript performance or the final archive size.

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
The experiment did not measure how much that step would shrink the tape.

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
- **Decode work.** Explicit tokens remove predictor searches. Token count
  and output length still affect runtime.

## JavaScript implementation

The [JavaScript decoder](../web/pzm_decoder.js) implements predictive
replay with `RefLzPredictor` and residual tags. A tape decoder would
instead read explicit records and replay the recorded literals and matches.
The prototype benchmark covers Rust only.

## Compatibility with existing profiles

`ReferenceLzPredictor::new` and `reset` clamp out-of-range profile IDs
to the final entry of `PREDICTOR_PROFILES`. A reader with 11 profiles
would interpret profile 11 as profile 10. By contrast, `Opcode::from_u8`
rejects unknown opcodes during recipe decoding. This is why the draft
assigns a separate opcode to token tape.

## Proposed encoder selection

Compare the total bytes required for direct storage, predictive replay
and an entropy-coded tape, including all headers and replay metadata.
Include only candidates that reconstruct the original compressed bytes
exactly. For a Live profile, measure decode latency and memory alongside
size. The Rust benchmark uses the predictor to obtain tokens and emits
fixed-Huffman blocks. Its round trip to plaintext alone cannot establish
that it reproduces an arbitrary input DEFLATE stream byte for byte.

## Open questions before any adoption

- Measure the tape after `FieldLz` and `ContextRans` and compare the
  resulting frame with predictive replay on the same inputs.
- Check how splitting matches longer than 258 affects literal runs.
- Test byte-exact reproduction of block boundaries, dynamic Huffman
  tables and padding against independently encoded streams.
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
