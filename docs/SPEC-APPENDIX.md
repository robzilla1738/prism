# Prism v1.0 Specification Appendix — Implementability Gaps & v1.1 Proposals

This appendix records gaps in the original v1.0 specification and proposals
made before format 1.2. References to “today” describe that review.
Use [the archive specification](../SPEC.md) for the implemented layout and
[the conformance vectors](conformance-vectors.json) for byte examples.

**The proposed header in §4 was never adopted.** Implemented archives use
`PZM\x01`. Flag `0x04` carries extended filesystem metadata (§5.2 of the
specification). Flag `0x08` selects Argon2id (§6.3). The
[v2 archive draft](V2-SPEC.md) separately proposes `PZM\x02`.
[Standalone streams](STREAMS.md) have their own magic and version numbers.

## 1. Gap list: byte-level details missing from SPEC.md

`SPEC.md` describes the container layout and names each opcode's role, params and
inputs, but a clean-room implementer cannot interoperate from it today. The missing
items below are ordered by "blocks any implementation" → "blocks a specific codec".

### 1.1 Container / crypto framing (blocks encrypted-archive implementation)

1. **Salt generation is unspecified.** SPEC says only "16-byte PBKDF2 salt". It never
   states the salt must be random/unpredictable. The reference packer derives it
   deterministically from path metadata (`crates/prism-archive/src/lib.rs:2103`,
   `:1567-1573`, `:887`) — finding **C-1** in `SECURITY.md`. Errata must mandate a
   fresh OS-CSPRNG salt per archive (or a `HKDF`-style derivation from a random
   master seed), stored at offset 8..24.
2. **Iteration count agility: absent.** SPEC fixes 32,768 iterations in prose but the
   format stores no count; readers hardcode the constant at three sites
   (`prism-archive/src/lib.rs:890`, `:1671`; `prism-vm/src/archive_reader.rs:981`).
   See §4 for the proposed v1.1 envelope. Implementers must treat the count as part
   of the format, not a tunable.
3. **Nonce derivation is unspecified.** The actual nonce is
   `"PZM1" || u32_le(frame_id) || u32_le(!frame_id)` (`frame_nonce` in
   `crates/prism-isa/src/crypto.rs`), cluster ids are assigned sequentially from 0
   in pack order (`prism-archive/src/lib.rs:943-944`), and the index uses
   `frame_id = 0xFFFF_FFFF`. SPEC mentions the index id but not the derivation, the
   sequential assignment, or the reservation rule (a cluster must never receive
   `0xFFFF_FFFF`; see SECURITY.md M-2).
4. **AAD values are unspecified.** Cluster frames use AAD `b"PZM1-CLUSTER"`, the index
   `b"PZM1-INDEX"` (constant byte strings, no archive/header binding) —
   `prism-archive/src/lib.rs:1037`, `:1506` and readers. An implementer cannot decrypt
   without reverse-engineering these.
5. **AEAD wire order** — `[ciphertext][16-byte tag]`, ChaCha20 counter starting at 1
   (counter 0 block = Poly1305 one-time key), AAD/ciphertext zero-padded to 16-byte
   multiples, lengths as `u64_le` — is standard RFC 8439 §2.8 but SPEC never states
   tag placement or padding. State it normatively.
6. **What the footer CRC covers** is unstated: `idx_crc32` is CRC32-IEEE of the
   on-disk (AEAD-sealed when encrypted) index frame, and each cluster descriptor's
   `frame_crc32` is likewise over the on-disk frame including the 16-byte tag
   (`prism-archive/src/lib.rs:1051`, `:1516`). `compressed_len` is the on-disk length
   including tag. State both.
7. **Parity stripe semantics** are under-specified: magic `PZMPAR01` (8 bytes) +
   `plen: u32_le` + `plen` bytes, located immediately after the last cluster frame
   and immediately before the index frame, computed as the XOR of all on-disk
   (ciphertext when encrypted) cluster frames zero-padded to the maximum frame
   length (`prism-archive/src/lib.rs:1042-1049`, `:1485-1491`). SPEC's table already
   implies most of this; healing order (heal bytes, *then* AEAD-verify) should be
   stated, as should behaviour when `plen` disagrees with the derived location
   (readers silently ignore a malformed stripe — `prism-vm/src/archive_reader.rs:1033-1055`).

### 1.2 DAG recipe encoding (partially specified; verifier rules were not)

8. **Varint canonicality and overflow rules** were unspecified and (pre-fix)
   unenforced. As of this audit `prism-isa` requires minimal-length LEB128 fitting
   `u64`, rejects >10-byte/overflowing encodings, and rejects values that overflow
   the declared field width (`u32` fields) instead of truncating. SPEC should adopt
   this text explicitly; note it makes some previously-decodable (non-canonical)
   byte strings invalid — acceptable because the reference encoder never emits them.
9. **Per-opcode param lengths and input arities as *validity* rules** were only
   implied by the table. `DagRecipe::verify` now enforces: zero-param opcodes
   (`Identity`, `Rans4x8`, `RleZero`, `BcjX86`, `BcjArm64`, `DictGather`,
   `SplitJoin`, `StitchMask`, `ReplayDeflate`) must have empty params; `Transpose`/
   `Delta` exactly 2 param bytes; `FloatPlane`/`ZigZag`/`XorPrev`/`Bitpack`/
   `YCoCgR`/`ContextRans` exactly 1; `Paeth2D` exactly 6; `DctSpatial` exactly 4;
   `FieldLz` param length determined by mode (0→0 bytes/4 inputs, 1→1 byte/5 inputs,
   2→2 bytes/5 inputs, other modes invalid); fixed arities 1/2/5/7 for the remaining
   opcodes; `SplitJoin` 1..=8 inputs. SPEC's table should be promoted to normative
   validity constraints matching this list.
10. **Param *value* domains** are stated in places (`bits: 1|2|4`, `width: 4|8`,
    `channels: 3|4`, `stride: 1..=64`) but the reference VM decoders do not uniformly
    enforce them (several silently pass through on out-of-domain values, e.g.
    `transpose_decode` with stride ≤ 1, `zigzag_buf_decode` with an unknown word
    size — `crates/prism-vm/src/transforms.rs`). SPEC must say, per opcode, whether
    an out-of-domain value is a decode error. Until then, third-party encoders must
    only emit in-domain values and decoders should error rather than passthrough.
11. **Working-set accounting**: SPEC says "total sum of node output buffers ≤
    128 MiB" — clarify this is the sum of `out_len` over *all* nodes (not peak live
    buffers), checked with overflowing-safe arithmetic, and that verification also
    requires every `Node(i)` reference to satisfy `i < current_index` and every
    `RawSlice` to lie within the frame payload (payload = bytes after the encoded
    recipe within the frame).

### 1.3 Opcode execution semantics (blocks codec implementation)

For each item, SPEC gives a one-line description; the normative bit/byte layout lives
only in `crates/prism-vm/src/*.rs`. At minimum SPEC needs, per opcode:

12. **`Identity` (0x00)** — trivial; but state that input length must equal `out_len`.
13. **`Rans4x8` (0x01)** — the 4-way interleaved format: mode discrimination bytes
    (Empty/Const/Raw/rANS4), frequency-table serialization and quantization to
    `SCALE = 4096`, initial/final state encoding (`L = 2^23`, byte order of the four
    states), renormalization thresholds, and symbol order. None is in SPEC.
14. **`FieldLz` (0x02)** — per-stream layouts (literals/tokens/extras/offsets,
    distance slots and extra-bits streams), token bit packing, slot→distance table,
    match-length/literal-run encoding, and the mode-2 true-context literal packing
    (`pack_truectx_lz_literals`). This is the largest single gap.
15. **`Transpose` (0x03)** — plane order formula and tail passthrough rule (only
    `input.len() / stride` full rows are transposed); stride is `u16_le` in params.
16. **`FloatPlane` (0x04)** — plane order for width 4 (exponent / sign-bits / mantissa
    high-mid-low / tail) and width 8, bit order within sign bytes, exact-size
    requirements. Derivable only from `float_plane_decode`.
17. **`Delta` (0x05) / `ZigZag` (0x06) / `XorPrev` (0x07)** — lane endianness
    (`u16/u32/u64` little-endian), stride semantics (`stride` counts *elements* for
    Delta, *bytes* for XorPrev — an easy trap), and behaviour on trailing partial
    lanes (passthrough, currently implicit).
18. **`RleZero` (0x08)** — escape/run encoding: which byte introduces a run, varint
    run-length bias (`run + 1`), and truncation errors.
19. **`Bitpack` (0x09)** — LSB-first packing order (stated as LSB-first; confirm
    item order within a byte and the expected packed length formula).
20. **`DictGather` (0x0A)** — index stream is unsigned LEB128 (confirm), dictionary
    is raw concatenation of entries with no length table, out-of-range index error.
21. **`SplitJoin` (0x0B)** — concatenation order = input order; total must equal
    `out_len` (executor checks).
22. **`StitchMask` (0x0C)** — the 7-input layout (skeleton, packed tags, int deltas,
    float scales, float deltas, dict ids, dict blob — cf.
    `crates/prism-lift/src/lib.rs:441-462`) plus all 8-context × 16-column predictor
    formulas for integers and scaled decimals, tag bit meanings, and float
    reconstruction. Entirely absent from SPEC.
23. **`Paeth2D` (0x0D)** — Paeth predictor tie-breaking, row/column traversal order,
    filter-byte stream vs residual stream roles, and the `emit_prefix` flag
    (params byte 5) semantics.
24. **`YCoCgR` (0x0E)** — exact modular lifting equations, channel-count handling for
    the alpha channel, behaviour when input length is not a multiple of channels.
25. **`BcjX86` (0x0F) / `BcjArm64` (0x10)** — which byte patterns are converted
    (E8/E9 displacements; ARM64 `0x94`/`0x97` top bytes with the fixed bits checked),
    endianness, and unaligned-tail passthrough.
26. **`ReplayDeflate` (0x11)** — the replay recipe format (magic/field layout for
    DEFLATE/zlib/gzip/PNG/JPEG recipes) is not described at all; this opcode cannot
    be implemented from SPEC. Needs a sub-specification or an explicit
    "reference-implementation-defined (non-interoperable)" marking.
27. **`ContextRans` (0x12)** — active-bucket mask encoding, per-bucket raw/comp length
    varints, context derivation for modes 0 (high nibble of previous byte), 1
    (lexicographic 16-bucket), 2 (signed-magnitude residual buckets), and the sum
    check against `out_len`.
28. **`DctSpatial` (0x13)** — 5-stream layout, MED + Lakhani AC-slope DC predictor
    equations, context indices for EOB/AC coding, zigzag scan order, quantizer
    tables, and `blocks_w`/`blocks_h` (`u16_le`) derivation of expected element
    counts. SPEC hints at predictors but gives no equations or tables.

### 1.4 Directory index & file formulas (blocks any archive reader)

29. **The `ArchiveIndex` binary encoding is not in SPEC.** Field order and types for
    the three tables (clusters / chunks / files) exist only in
    `crates/prism-vm/src/archive_reader.rs:586ff` (`encode`/`decode`) and
    `FileFormula::encode` (`:144ff`): e.g. counts are varints, `FileEntry` stores
    `path` as length-prefixed UTF-8 (exact prefix form), `original_size`/`mtime` as
    varints, `mode` as varint, `sha256` as 32 raw bytes. SPEC §4 lists the tables'
    *contents* only.
30. **Each `FileFormula` variant's field encoding** (tag byte `0x00..=0x07` followed
    by variant-specific varints/raw bytes in a specific order — e.g. `PeeledPng`
    interleaves raw `bpp`/`ycocg` bytes with varints) must be tabulated field by
    field. The semantic reconstruction procedures (PNG filter replay, ZIP entry
    binding, PDF stream splicing, JPEG Huffman/restart replay, tar entry synthesis)
    each need their own subsection; today they are one-liners.
31. **Cluster/chunk invariants**: chunk→cluster assignment, `offset_in_cluster`
    accumulation, dedup identity (SHA-256 of canonical chunk), and the encoder's
    freedom vs reader requirements (readers must not assume pack order beyond the
    tables) should be stated.

### 1.5 Minor items

32. `crates/prism-isa/Cargo.toml` (fixed in this wave) and `crates/prism-vm/Cargo.toml`
    (pending VM crate wave) described an "18-opcode" ISA while both SPEC and the
    enum define 20 opcodes (`0x00..=0x13`).
33. SPEC §1 mentions a `u64_le` parity length in the `prism-isa` doc comment for
    `PZM_FLAG_PARITY` (`[u64_le magic][u32_le max_len]`) while code and SPEC §2 use
    8 magic bytes + `u32_le plen` — align wording.

## 2. Answers an implementer needs today (from the reference code)

For convenience, the load-bearing encodings as implemented (to be promoted into
SPEC errata): varint = unsigned LEB128, minimal form required on decode
(`write_varint`/`read_varint`, `prism-isa/src/lib.rs`); `DagNode` =
`op:u8, out_len:varint, param_len:varint, params, input_count:varint,
inputs[…]`; `InputRef` = `0x00, offset:varint, len:varint` (RawSlice) or
`0x01, idx:u8` (Node); `DagRecipe` = `node_count:varint, nodes[…]`; frame =
`DagRecipe || payload` with the final node's output as the frame payload; header =
`PZM\x01 || flags:u32_le [|| salt:16B]`; footer (28 B) = `idx_offset:u64_le,
idx_comp_len:u64_le, idx_raw_len:u32_le, idx_crc32:u32_le, MZP\x01`, where
`idx_comp_len` counts on-disk (sealed) bytes and `idx_raw_len` the uncompressed
index size.

## 3. Proposed v1.1 errata list

- **E-1 (normative, crypto):** salts MUST be 16 bytes from an OS CSPRNG, fresh per
  archive, fail-closed on entropy failure; deterministic derivation
  (`derive_deterministic_salt`) is test-only. (SECURITY.md C-1)
- **E-2 (normative, framing):** specify `frame_nonce`, sequential cluster ids, the
  `0xFFFF_FFFF` index reservation, AAD strings, tag placement, and CRC coverage
  (§1.1 items 3–6).
- **E-3 (normative, verifier):** adopt canonical-varint/overflow rejection and the
  per-opcode param-length/arity validity rules (§1.2 items 8–9) as v1.0-compatible
  clarifications — reference-encoded archives already comply.
- **E-4 (normative, values):** per-opcode param value domains are decode errors when
  violated; remove silent-passthrough behaviours in VM decoders (coordinator wave 2).
- **E-5 (clarification):** working-set definition (sum of all `out_len`), footer CRC
  coverage, parity location/healing order (§1.1 item 7, §1.2 item 11).
- **E-6 (new sub-specs):** `ArchiveIndex`/`FileFormula` field tables and per-opcode
  execution semantics (§1.3–1.4), or explicitly mark opcodes/formulas
  non-interoperable until specified.
- **E-7 (editorial):** "18-opcode" → "20-opcode" in crate descriptions; parity
  comment alignment (§1.5).

## 4. Historical versioning proposal (superseded)

**Problem.** v1.0 stores no KDF parameters. Raising `PZM_PBKDF2_ITERS` (M-1) breaks
all existing encrypted archives at `AuthFailed`, with no way for a new reader to know
an old count was used. Any future change to KDF, salt length, AAD binding, or nonce
derivation has the same shape.

**Proposal.**

1. The version byte is the `0x01` in the `PZM\x01` magic (and mirror in `MZP\x01`).
   A format change that alters existing bytes' meaning bumps it (`PZM\x02`); purely
   additive changes that old readers can safely ignore may reuse the version only if
   flagged (below).
2. v1.1 encrypted header: `PZM\x02 || flags:u32_le || salt_len:u8 (=16) ||
   iterations:u32_le || salt[salt_len]`. Flags bit `0x04` (`PZM_FLAG_KDF_PARAMS`)
   distinguishes v1.1-with-params from v1.0. Readers: if the flag is set, use the
   stored count **bounded** to a documented range (proposed: `1..=4_000_000`,
   rejecting larger counts as corrupt to prevent attacker-chosen KDF exhaustion via
   a crafted header — note the count is unauthenticated until after derivation, so
   the cap is a security requirement, not a courtesy); if absent (v1.0 archives),
   use the historical 32,768. New writers default to a current recommendation
   (≥600,000 for PBKDF2-HMAC-SHA256, revisitable) and always write the parameter
   block. This keeps every v1.0 archive readable by v1.1+ readers — the property the
   current format lacks.
3. The same minor-version mechanism should carry any future salt-length increase
   (32 bytes recommended) via `salt_len`, and an optional header-binding AAD
   (e.g. AAD = type-string || SHA-256(header)) as a new flag bit, since both change
   derivation inputs.
4. **Reader compatibility matrix** must be published per release: which
   magic/flag combinations each version reads and writes. Writers must not emit
   features old readers cannot parse unless the magic version is bumped.
5. Iteration-count *raising as a constant-only change* is forbidden by this policy:
   the count is either the stored value or the frozen v1.0 historical constant.

## 5. Conformance vector plan

Third-party implementers need golden files, generated from the reference
implementation and cross-checked with at least one independent implementation
(the in-tree JavaScript decoder `web/pzm_decoder.js` once it is brought to parity,
plus any new implementation). Proposed corpus (all deterministic — note E-1 makes
*encrypted* vectors require a fixed test salt injected through a test-only path,
never the production packer):

1. **Primitive vectors** (already in-tree as unit tests): RFC 8439 §2.3.2, §2.5.2,
   A.5 #1; PBKDF2 c ∈ {1, 2, 4096}; RFC 4231 HMAC cases; SHA-256 FIPS vectors;
   CRC32/Adler check values.
2. **DAG-layer goldens:** one minimal frame per opcode (encode→bytes hex), plus
   negative vectors: non-canonical varint, `param_len` overflow, forward reference,
   working-set overflow, each opcode's bad-arity/bad-param-length cases (§1.2).
3. **Container goldens:** empty archive; single empty file; single 1-byte file;
   multi-file with dedup hit; one archive per `FileFormula` variant; ±parity;
   ±encrypted (test-salt). Each with expected `ArchiveIndex` bytes and per-file
   SHA-256 of reconstruction. Include a bit-flipped variant per archive that must
   reject (or heal via parity, where applicable).
4. **Fuzz corpus:** seed corpus of valid `.pzm` files plus structured mutations of
   recipe headers (counts, lengths, tags) run under `cargo fuzz`-style targets for
   `DagRecipe::decode`/`verify` and the readers; assert *no panic* and bounded
   runtime/memory, not specific outputs.
5. **Cross-implementation roundtrip:** files packed by implementation A must unpack
   byte-identically (per-file SHA-256 in the index) under B and vice versa; publish
   the scripts that generate and check the corpus so implementers can reproduce it.

Until items in §1.3–1.4 are specified and container/opcode goldens are added to
`docs/conformance-vectors.json`, Prism v1.0 should be described as
*reference-implementation-defined*: interoperable between the bundled Rust and JS
decoders, not yet independently implementable from `SPEC.md` alone.

## 6. Independent Implementer Checklist

Use this checklist when building or auditing a clean-room `.pzm` decoder against
`docs/conformance-vectors.json` (v1.x) and `docs/V2-SPEC.md` (draft v2):

- [ ] **Varints & ZigZag:** Match every entry in `varint.valid`, reject every entry in
  `varint.invalid` (overlong non-canonical LEB128, >10-byte/u64 overflow, truncated
  continuation), and round-trip `varint.zigzag`.
- [ ] **Container Header v1:** Parse `PZM\x01` + `flags: u32_le` (+ 16-byte salt iff
  `0x01`), matching all `header_v1.valid` entries and rejecting `header_v1.invalid`
  (truncated, bad magic, unknown flag bits outside `0x07` for strict validators).
- [ ] **Integrity Primitives:** Match `integrity.crc32_ieee`, `integrity.adler32`, and
  `integrity.sha256`. Remember `idx_crc32` and `frame_crc32` cover on-disk (sealed) bytes.
- [ ] **Crypto Framing (RFC 8439 / RFC 4231 / RFC 8018):** Match
  `chacha20_block_rfc8439_2_3_2`, `poly1305_rfc8439_2_5_2`, `aead_rfc8439_a5_1`,
  `hmac_sha256_rfc4231`, `pbkdf2_hmac_sha256`, and `prism_framing` (`frame_nonce`,
  `PZM1-CLUSTER`, `PZM1-INDEX`, reserved `index_frame_id = 0xFFFF_FFFF`). Compare
  Poly1305 tags in constant time before decrypting.
- [ ] **DAG Recipe Parsing & Static Verification:** Round-trip all 22 entries in
  `dag_recipes.valid` (covering all 20 opcodes `0x00..=0x13` and `FieldLz` modes 0/1/2),
  reject all 12 entries in `dag_recipes.invalid`, enforce acyclicity (`target < node`),
  per-opcode param value domains, and explicit resource caps matching `DecodeLimits`.
- [ ] **Frame-ID Reservation (M-2):** Never assign `0xFFFF_FFFF` to a cluster frame;
  enforce `validate_cluster_frame_id` in encoders.
- [ ] **Fuzz / No-Panic Discipline:** Mutation-test recipe/header parsers with bounded
  memory/CPU (reference crate runs 50,000 seeded mutations with zero panics).
- [ ] **v2 Readiness (Future Work):** Review `docs/V2-SPEC.md` before implementing any
  v2 envelope, capability negotiation, restart checkpoint, streaming record framing,
  or `TokenTapeDeflate` (`0x15`) support.
