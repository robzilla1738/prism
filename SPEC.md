# Prism Archive Format (`.pzm` v1.0–1.2) — Binary Wire & ISA Specification

**Status:** Frozen v1.0.0 Specification, v1.1.0 errata (§5) and frozen format 1.2 additions (§6)  
**Reference Implementation:** Clean-room safe Rust (`#![forbid(unsafe_code)]`, zero external dependencies) + independent clean-room JavaScript decoder (`web/pzm_decoder.js`)

## 1. Design Goals & Security Model

Prism (`.pzm`) is a self-describing, random-access structural archive format engineered to achieve recompression-grade density without embedding Turing-complete bytecode (such as WebAssembly) inside archives:

1. **Zero Untrusted Code Execution:** Every cluster frame embeds a topologically ordered, loop-free Directed Acyclic Graph (`DagRecipe`) over a 21-opcode vector instruction set (`0x00..=0x13` frozen in format 1.0, plus `0x14` added in format 1.2).
2. **Microsecond Static Verification:** Before allocating or decoding payload bytes, any conforming decoder verifies in `O(|V| + |E|)` (`<= 64` nodes, `<= 8` inputs/node) that all node edges reference strictly preceding nodes (`target < current`), all raw slices lie within frame bounds, and total sum of node output buffers does not exceed `MAX_CLUSTER_WORKING_SET` (`128 MiB`).
3. **Post-Peel Canonical Deduplication:** Known compressed and uncompressed containers (RFC 1951 DEFLATE, `zlib`, `gzip`, `.png`, multi-entry `.zip`/`.docx`/`.xlsx`/`.epub`/`.whl`, multi-entry POSIX `ustar` `.tar`, multi-stream `%PDF-` `/FlateDecode` documents, and Baseline `SOF0` / Extended `SOF1` / Multi-Scan Progressive `SOF2` JPEGs) are unwrapped to canonical raw streams plus compact deterministic bitstream-replay recipes *prior* to Gear-hash Content-Defined Chunking (`FastCDC`). This enables cross-container and cross-transcode deduplication (including `SOF0 <-> SOF2` lossless JPEG transcodes) while guaranteeing bit-exact 256-bit SHA-256 reconstruction and enforcing an exact Never-Bloat Cost Guard.
4. **Micro-Solid Blast Radius & Bounded Streaming:** Canonical chunks are routed by `(StreamClass, File-Group 64-bit Structural SimHash)` into independent `2–4 MiB` clusters. `StreamingPackEngine` bounds encoder memory to at most 8 open stream buckets per worker batch, while `StreamArchiveReader` opens archives via a single `SeekFrom::End(-28)` seek and caches at most 16 decoded clusters (`<= 64 MiB` LRU).
5. **Per-Cluster AEAD Encryption & Self-Healing Parity:** Optional `PZM_FLAG_ENCRYPTED` (`0x01`) derives a 256-bit key via `PBKDF2-HMAC-SHA256` (`32,768` iterations, 16-byte header salt) and seals each cluster frame and the Directory Index independently with RFC 8439 `ChaCha20-Poly1305` AEAD (preserving `O(1)` single-file decrypt & seek). Optional `PZM_FLAG_PARITY` (`0x02`) appends a striped `PZMPAR01` XOR parity recovery record before the Directory Index, enabling automatic self-healing of any single damaged cluster prior to AEAD authentication and DAG execution.

## 2. Outer Container Layout

| Section | Offset | Size | Description |
| :--- | :--- | :--- | :--- |
| **Header** | `0` | `8 B` | Magic `PZM\x01` (`50 5A 4D 01`) + `u32_le` flags (`0x01 = ENCRYPTED`, `0x02 = PARITY`, `0x04 = EXT_FS_METADATA` (§5.2), `0x08 = KDF_ARGON2ID` (§6.3)) |
| **AEAD Salt** | `8` | `0` or `16 B` | Present iff `(flags & 0x01) != 0`: 16-byte KDF salt |
| **Argon2id cost** | `24` | `0` or `12 B` | Present iff `(flags & 0x08) != 0` (format 1.2): `m_kib: u32_le`, `t_cost: u32_le`, `lanes: u32_le` |
| **Cluster Frames** | `8`, `24` or `36` | Variable | Contiguous sequence of independent DAG frames (`Cluster 0 .. N-1`, AEAD-sealed if encrypted) |
| **Parity Stripe** | Optional | `12 + P B` | Present iff `(flags & 0x02) != 0`: Magic `PZMPAR01` + `plen: u32_le` + `plen` XOR parity bytes |
| **Index Frame** | `idx_offset` | `idx_comp_len` | Standard DAG cluster frame encoding `ArchiveIndex` (AEAD-sealed with `frame_id = 0xFFFF_FFFF` if encrypted) |
| **Footer** | `EOF - 28` | `28 B` | `idx_offset: u64_le`, `idx_comp_len: u64_le`, `idx_raw_len: u32_le`, `idx_crc32: u32_le`, Magic `MZP\x01` (`4D 5A 50 01`) |

All variable-length unsigned integers use unsigned **LEB128** (`write_varint` / `read_varint`); signed deltas use **ZigZag** mapping `((v << 1) ^ (v >> 63))`.

## 3. Frozen 20-Opcode Acyclic Vector Dataflow ISA

Each cluster frame consists of `[DagRecipe][FramePayload]`. Every `DagNode` encodes `(op: u8, out_len: varint, param_len: varint, params: [u8], input_count: varint, inputs: [InputRef])`, where `InputRef` is either `0x00 (RawSlice { offset, len })` or `0x01 (Node(preceding_idx))`. The final node's output buffer is the cluster's decoded payload.

| Opcode | Mnemonic | Inputs | Params | Semantics |
| :--- | :--- | :--- | :--- | :--- |
| `0x00` | `Identity` | `1` | — | Zero-copy passthrough (prevents expansion on incompressible slices) |
| `0x01` | `Rans4x8` | `1` | — | 4-way interleaved byte-aligned rANS decoder (`SCALE = 4096`, `L = 2^23`, modes: Empty/Const/Raw/rANS4) |
| `0x02` | `FieldLz` | `4` or `5` | `mode: u8, [ctx: u8]` | Disaggregated LZ77: Mode 0 (4-stream), Mode 1 (5-stream log2 distance slots + LSB extra bits), Mode 2 (True-Output-Context 16-bucket literal reassembly conditioned on `out[pos - 1]` across LZ match boundaries) |
| `0x03` | `Transpose` | `1` | `stride: u16_le` | Inverse fixed-stride byte plane transpose with tail passthrough |
| `0x04` | `FloatPlane` | `1` | `width: u8 (4\|8)` | Bijective IEEE-754 `f32`/`f64` sign, exponent, and mantissa plane reassembly |
| `0x05` | `Delta` | `1` | `word: u8, stride: u8` | Strided wrapping prefix-sum inverse over `1`, `2`, `4`, or `8`-byte little-endian lanes |
| `0x06` | `ZigZag` | `1` | `word: u8` | Unsigned-to-signed ZigZag decode across `1`, `2`, `4`, or `8`-byte lanes |
| `0x07` | `XorPrev` | `1` | `stride: u8` | Strided XOR-delta inverse (`out[i] = out[i - stride] ^ in[i]`) |
| `0x08` | `RleZero` | `1` | — | Zero-run expansion (`0x00, run_varint` -> `run + 1` zero bytes) |
| `0x09` | `Bitpack` | `1` | `bits: u8 (1\|2\|4)` | Sub-byte bitfield unpacking (`8 / bits` items per byte, LSB-first) |
| `0x0A` | `DictGather` | `2` | — | Linear dictionary token gather from `[DictBlob, VarintIndexStream]` |
| `0x0B` | `SplitJoin` | `1..=8` | — | Sequential concatenation of `N` decoded child buffers (including per-component `DctSpatial` sub-trees) |
| `0x0C` | `StitchMask` | `7` | — | 1-pass Skeleton-Value inverse stitcher with 8-context line-prefix x 16-column integer/scaled-decimal predictors |
| `0x0D` | `Paeth2D` | `2` | `bpp: u8, stride: u32_le, prefix: u8` | RFC 2083 2D spatial filter inverse over `[FilterBytes, Residuals]` |
| `0x0E` | `YCoCgR` | `1` | `channels: u8 (3\|4)` | Bijective 8-bit modular YCgCo-R -> RGB(A) color decorrelation inverse |
| `0x0F` | `BcjX86` | `1` | — | Bijective x86-64 `E8`/`E9` CALL/JMP absolute-to-relative displacement inverse |
| `0x10` | `BcjArm64` | `1` | — | Bijective ARM64 `BL` (`0x94000000`) 26-bit PC-relative branch inverse |
| `0x11` | `ReplayDeflate` | `2` | — | Deterministic RFC 1951 / `zlib` / `gzip` / `PNG` / Legacy `JPEG` bitstream re-emitter from `[CanonicalData, ReplayRecipe]` |
| `0x12` | `ContextRans` | `1` | `ctx_mode: u8 (0..=2)` | Order-1 16-context bucketed 4-way rANS (`0 = Hi4`, `1 = Lex16 UTF-8/XML/Code`, `2 = SignedMag16 residuals`) |
| `0x13` | `DctSpatial` | `5` | `bw: u16_le, bh: u16_le` | 2D `8x8` quantized `i16` DCT grid decoder using MED + Lakhani AC-slope DC prediction (`W[0] - (W[1]>>2)`, `N[0] - (N[2]>>2)`), 8-context neighbor-EOB coding, 16-context `(band x neighbor_energy)` interior AC coding, and 4-band nonzero EOB coding |
| `0x14` | `DctAdaptive` | `1` | `bw: u16_le, bh: u16_le, quant[64]: u16_le` (zigzag order, 132 bytes) | Format 1.2. 2D `8x8` quantized `i16` DCT grid decoder: a binary adaptive range coder (LZMA-style, 16-bit probabilities) driven by a context model of per-block nonzero counts, coefficient position, neighbor magnitudes, and Lakhani edge prediction from the dequantized 1-D DCT basis of the north and west neighbors. The coded stream starts with version byte `1`. Readers built before format 1.2 reject it as an unknown opcode. |

## 4. Directory Index & File Reconstruction Formulas

`ArchiveIndex` stores three tables:
1. **Cluster Table:** `(file_offset, compressed_len, uncompressed_len, stream_class, frame_crc32)`
2. **Chunk Table:** `(cluster_id, offset_in_cluster, byte_len)`
3. **File Table:** `(utf8_path, original_size, unix_mode, mtime, sha256[32], FileFormula)`

Supported `FileFormula` variants (`0x00..=0x08`; `0x08` added in format 1.2):
- `0x00 DirectChunks(Vec<ChunkId>)`: Concatenates canonical chunks directly (`Canonical`).
- `0x01 PeeledDeflate { canonical_chunks, recipe_chunk, original_len }`: Reconstructs single-stream raw DEFLATE, `zlib`, or `gzip` bitstreams.
- `0x02 PeeledPng { bpp, stride_bytes, ycocg, filter_chunk, pixel_chunks, recipe_chunk, original_len }`: Reverses modular `YCoCgR`, re-applies original per-row PNG scanline filters, and replays exact `IDAT` chunk boundaries and CRC32s.
- `0x03 PeeledZip { gap_blob_chunk, entries, suffix_offset, suffix_len, original_len }`: Reconstructs multi-entry `.zip` and OpenXML (`.docx`, `.xlsx`, `.pptx`) containers whose inner streams were recursively peeled and deduplicated.
- `0x04 PeeledPdf { gap_blob_chunk, segments, suffix_offset, suffix_len, original_len }`: Reconstructs `%PDF-` documents containing hundreds of internal `/FlateDecode` `stream..endstream` `zlib` objects while pooling raw content, font, and CMap streams globally.
- `0x05 PeeledJpeg { stream_chunks, recipe_chunk, original_len }`: Legacy v0.2 10-band Baseline (`SOF0`) JPEG formula retained for backward compatibility.
- `0x06 PeeledJpegV2 { comp_grid_chunks, recipe_chunk, original_len }`: Reconstructs any 8-bit Baseline (`SOF0`), Extended (`SOF1`), or Multi-Scan Progressive (`SOF2`) JPEG bit-for-bit from canonical 2D `i16` quantized DCT grids (`Opcode::DctSpatial`) plus `magic = 6` multi-scan Huffman/stuffing/restart/EOB-override recipe.
- `0x07 PeeledTar { gap_blob_chunk, entries, suffix_offset, suffix_len, original_len }`: Reconstructs POSIX `ustar` / GNU `.tar` archives whose inner files were recursively peeled and globally deduplicated.
- `0x08 Spliced { base, inserts: [(at, inner, expected_len)], original_len }`: Evaluates `base`, then inserts the output of each `inner` formula at byte `at` of the base output (offsets in base coordinates, non-decreasing; each inner output must be exactly `expected_len` bytes, and the result exactly `original_len`). Used for PDFs whose embedded `/DCTDecode` JPEG images are peeled as JPEGs while the rest of the PDF keeps its `/FlateDecode` peeling. Readers built before format 1.2 reject it as an unknown formula tag.

## 5. v1.1.0 Errata & Extensions (wire-compatible)

The frozen v1.0 wire format above is unchanged: every v1.0.0 archive still
decodes identically, and v1.1.0 archives decode in v1.0.0 readers except for
the gracefully-degrading filesystem-type entries in §5.2. Encoder-only changes
(never-bloat decisions, pack routing, speed) are not wire changes.

### 5.1 AEAD salt generation (security fix, no wire change)

The 16-byte PBKDF2 salt at offset 8 MUST be fresh OS entropy per archive
(v1.1.0 packers read `/dev/urandom`, falling back to `/dev/random`, and fail
closed otherwise). v1.0.0 packers derived the salt deterministically from the
input path/file count, which reuses the PBKDF2 key — and, with sequential
per-frame nonces, the ChaCha20 keystream — across archives packed under the
same passphrase. Readers are unaffected (salt is read verbatim from the
header); see `SECURITY.md` finding C-1. `derive_deterministic_salt` in
`prism-isa` is retained for compatibility/tests only and is deprecated for
production use.

### 5.2 Extended filesystem metadata (header flag `0x04`)

`PZM_FLAG_EXT_FS_METADATA = 0x04` may be set in the header flags word. When
set, `FileEntry.mode` carries full Unix mode bits including file type:
`0o170000` mask, `0o100000` regular, `0o040000` directory, `0o120000`
symlink. Directory entries are zero-length with the path stored without a
trailing slash; symlink entries store the raw link-target bytes as their
content (`DirectChunks`). `mtime` carries seconds since the Unix epoch
(0 = unknown/legacy). v1.0.0 readers test only flag bits `0x01`/`0x02` and
ignore unknown bits (verified against the shipped v1.0.0 reader): they
degrade directories to empty regular files and symlinks to regular files
containing the target text, and cannot be made to write outside the
destination by these entries. Conforming v1.1.0 unpackers recreate
directories (with mode/mtime, applied after contents), regular files
(mode/mtime restored best-effort), and symlinks last; they reject absolute
and `..` paths and refuse symlink traversal in parent components.

### 5.3 Reader API contract (not wire)

`StreamArchiveReader::read_file_range(idx, start, len)` has `pread`
semantics for `DirectChunks` files: the end clamps at EOF, `start > size`
errors, other formulas report `NeedsFullReconstruction`. Partial slices are
integrity-bound by the containing clusters' CRC32/AEAD verification (the v1
wire has no per-chunk digest); whole-file ranges additionally verify the
per-file SHA-256. Filename lookup resolves duplicates to the first entry.

### 5.4 Known open items & companions (`docs/SPEC-APPENDIX.md`, `docs/V2-SPEC.md`)

- **Closed at the `prism-isa` trust boundary (additive, wire-compatible):**
  `PZM_INDEX_FRAME_ID` + `validate_cluster_frame_id` (M-2 guard),
  `DecodeLimits` + `DagRecipe::{decode,verify}_with_limits` (including
  `strict_untrusted()`), `PZM_FLAG_EXT_FS_METADATA` / `PZM_KNOWN_FLAGS` /
  `HeaderV1` / `parse_header_v1` / `validate_flags`, and exhaustive per-opcode
  parameter value-domain checks in `verify_with_limits`.
- **Machine-readable conformance vectors:** `docs/conformance-vectors.json`
  (generated from and asserted equal to `prism-isa` in `cargo test`).
- **Closed in format 1.2 (§6):** memory-hard key derivation (Argon2id), and
  a streaming single-stream format (`.pzs`, §6.4).
- **Still open (v2 scope):** a full KDF/AEAD envelope with HKDF subkeys,
  header-bound AAD, capability negotiation, seekable restart checkpoints,
  metadata fidelity, and reserved Live-profile `TokenTapeDeflate` (now
  `0x15`, since format 1.2 assigned `0x14` to `DctAdaptive`) — specified as a
  normative draft (not yet implemented) in `docs/V2-SPEC.md`. See also
  `docs/TOKEN-TAPE.md`.

## 6. Format 1.2 (frozen)

Format 1.2 keeps the `PZM\x01` magic, the footer and every v1.0/v1.1
encoding. Everything 1.1 wrote, 1.2 reads unchanged. It adds exactly three
things to `.pzm` archives, plus a separate stream format, and freezes them:
their bytes will not change, and later versions add new codes rather than
reinterpret these.

| Addition | Where | What a 1.1 reader does with it |
| :--- | :--- | :--- |
| Opcode `0x14 DctAdaptive` (§3) | cluster DAGs (JPEG grids) | rejects the cluster as `UnknownOpcode(0x14)` |
| `FileFormula` tag `0x08 Spliced` (§4) | index | rejects the index as an unknown formula tag |
| Header flag `0x08 KDF_ARGON2ID` (§6.3) | header | derives the wrong key and reports an authentication failure ("wrong password or tampered archive") |
| `.pzs` stream format (§6.4) | separate files | not an archive; 1.1 has no stream command |

Writers emit these only when they are used: an unencrypted archive with no
JPEGs is byte-for-byte a 1.1-readable archive. Unknown header flag bits
(`flags & ~0x0F`) MUST be rejected.

### 6.1 `DctAdaptive` (`0x14`)

See the §3 table. The node takes one input: a coded stream that starts with
version byte `1`, then a binary range coder stream (32-bit low/range,
16-bit probabilities with shift-5 adaptation, the LZMA bit model). The
normative decoder is `prism-vm/src/dct_adaptive.rs`; its output is the
same `i16` grid layout `DctSpatial` produces (`bw * bh * 64` coefficients,
row-major blocks, zigzag within a block, little-endian).

### 6.2 `Spliced` formula (`0x08`)

See §4. Encoding: `base` formula, `count` varint, then per insert
`at` varint, `inner` formula, `expected_len` varint, then `original_len`
varint. Readers MUST reject inserts whose `at` decreases or lies beyond the
base output, inner outputs of the wrong length, nesting deeper than the
reader's formula depth limit, and a final length other than `original_len`.

### 6.3 Argon2id key derivation (header flag `0x08`)

Valid only with `ENCRYPTED` (`0x01`); a header with `0x08` and without
`0x01` MUST be rejected. The 16-byte salt is followed by
`m_kib`, `t_cost` and `lanes` (`u32_le` each), and cluster frames start at
offset `36`. The 32-byte ChaCha20-Poly1305 key is

```text
key = Argon2id(version 0x13, password, salt, secret = "", ad = "PZM1-KDF",
               m = m_kib, t = t_cost, p = lanes, tag length 32)
```

(RFC 9106). Before allocating anything, readers MUST check
`1 <= lanes <= 16`, `1 <= t_cost <= 16` and `8 * lanes <= m_kib <= 1_048_576`
(1 GiB), and reject the header otherwise. Writers default to
`m_kib = 65_536` (64 MiB), `t_cost = 3`, `lanes = 4` (RFC 9106 §4, second
recommended option). Without flag `0x08` the key stays
`PBKDF2-HMAC-SHA256(password, salt, 32_768 iterations)`. The cost fields
are not authenticated directly, but changing them changes the key, so the
first AEAD check fails. Test vectors: `argon2id_rfc9106_5_3` and
`pzm_argon2id_archive_key` in `docs/conformance-vectors.json`.

### 6.4 `.pzs` stream format

A `.pzs` file compresses one byte stream (like a `.gz` or `.zst` file) for
`prism compress` / `prism decompress` and the `prism_archive::stream` API.
It has no index and no footer, so it can be written to a pipe and decoded
with memory bounded by the block size.

```text
stream  = "PZS" 0x01  flags:u8 (= 0)  block_log:u8 (16..=26)  block*  end
block   = raw_len:varint (1..=2^block_log)  frame_len:varint (<= raw_len + 4096)
          frame[frame_len]  crc32_le(raw block)
end     = 0x00  total_len:varint  crc32_le(all raw bytes)
```

Each `frame` is an ordinary cluster frame (§3) that decodes to exactly
`raw_len` bytes; blocks are independent, so encoders and decoders may work
on several in parallel. Readers MUST reject a nonzero `flags` byte, a
`block_log` outside `16..=26`, varints that are not canonical, blocks that
break the bounds above, CRC mismatches, a `total_len` that differs from the
sum of `raw_len`, and (for whole files) bytes after `end`.
