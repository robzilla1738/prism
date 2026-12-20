# Prism Archive Format (`.pzm` v2.0) — Normative Draft Specification

**Draft for independent review.** The archive reader and writer implement
[formats 1.0–1.2](../SPEC.md) with `PZM\x01` and `MZP\x01`. Readers reject
`PZM\x02`. Requirements below apply only to this proposed archive format.
The [standalone stream codecs](STREAMS.md) and [Vault v2 manifests](../crates/prism-vault/README.md)
use independent version numbers.

Format 1.2 introduced Argon2id parameters. This draft proposes a broader
envelope with header binding, explicit capability negotiation and restart
checkpoints. See the [historical appendix](SPEC-APPENDIX.md),
[Token Tape proposal](TOKEN-TAPE.md), [v1 vectors](conformance-vectors.json)
and [security notes](../SECURITY.md).

---

## 1. Explicit Non-Goals

The following are permanently out of scope for `.pzm` v2:

1. **Zero embedded executable bytecode.** Archives MUST NOT embed Turing-complete
   programs (e.g. WebAssembly, Lua, eBPF, native code). Cluster payloads remain
   strictly acyclic, bounded dataflow DAGs over registered opcodes.
2. **Zero mandatory cloud or network lookup.** Opening, authenticating, verifying,
   and extracting any `.pzm` v2 archive MUST succeed completely offline using
   only the archive bytes, the format specification, and (if encrypted) the
   caller-supplied key or passphrase.
3. **Zero vendor-only dictionaries.** Any dictionary required to decode a cluster
   MUST be stored inside the archive itself or defined in an open, versioned,
   unencumbered registry document referenced by a mandatory feature bit.

---

## 2. Wire Primitives & Canonical Encodings

All multi-byte integers are **little-endian** unless explicitly labeled `_be`.
All variable-length unsigned integers use **canonical unsigned LEB128** fitting
in `u64` (at most 10 bytes; overlong encodings and overflow bits > 63 MUST be
rejected). Signed integers in varint position use ZigZag encoding
`((v << 1) ^ (v >> 63))`.

All hash references use **SHA-256** (FIPS 180-4) unless a future mandatory
feature bit specifies an alternative.

---

## 3. Header, Magic, & Capability Negotiation

Every seekable `.pzm` v2 archive begins with a canonical, self-delimiting header:

| Field | Type | Description |
| :--- | :--- | :--- |
| `magic` | `[u8; 4]` | Exact bytes `PZM\x02` (`50 5A 4D 02`) |
| `header_len` | `u32_le` | Total byte length of this header including `magic` and all TLVs (bounded by `max_header_bytes`) |
| `format_minor` | `u16_le` | Minor revision (`0` for v2.0); informational only — compatibility is governed by feature bits |
| `mandatory_features` | `u64_le` | Bitmask of features required to decode archive structure, crypto, or opcodes |
| `optional_features` | `u64_le` | Bitmask of advisory/metadata features that readers MAY ignore |
| `tlv_records` | `[Tlv]` | Sequence of `(type: u16_le, len: u32_le, value: [u8; len])` ending exactly at `header_len` |

### 3.1 Mandatory vs Optional Feature Bitfield Rules

1. **Mandatory features (`mandatory_features`):** A decoder MUST compute
   `unknown = mandatory_features & !SUPPORTED_MANDATORY_MASK`. If `unknown != 0`,
   the decoder **MUST hard-error** with `UnsupportedFeature` **before**
   performing KDF derivation, cluster decoding, or extraction.
2. **Optional features (`optional_features`):** If an unknown bit is set in
   `optional_features`, the decoder **MUST NOT** reject the archive on that bit
   alone. Unknown optional TLVs MUST be safely skipped using their explicit
   `len: u32_le` prefix (bounded by `header_len`).
3. **Header-canonicality rule:** Trailing bytes after `tlv_records` before
   `header_len`, duplicate singleton TLV types, or a `header_len` exceeding
   `max_header_bytes` MUST be rejected as `FramingError`.

### 3.2 Initial Registered Feature Bits

| Bit | Mask | Class | Meaning |
| :--- | :--- | :--- | :--- |
| `0` | `0x0001` | Mandatory | `FEAT_ENCRYPTED`: Versioned Authenticated Envelope present (TLV `0x0001`) |
| `1` | `0x0002` | Mandatory | `FEAT_PARITY`: Striped XOR parity recovery section present |
| `2` | `0x0004` | Mandatory | `FEAT_EXT_METADATA`: v2 extended metadata table (hard links, sparse extents, ns timestamps, xattr/ACL declarations) |
| `3` | `0x0008` | Mandatory | `FEAT_TOKEN_TAPE`: Cluster DAGs may contain `Opcode::TokenTapeDeflate` (`0x15`, Live profile) |
| `4` | `0x0010` | Mandatory | `FEAT_CHECKPOINTS`: Seekable restart checkpoint table present |
| `5` | `0x0020` | Mandatory | `FEAT_STREAMING`: Non-seekable `PZM2S` record framing (mutually exclusive with top-level seekable footer until stream finalization) |
| `0` | `0x0001` | Optional | `OPT_PROVENANCE`: Non-semantic encoder name/version TLV |
| `1` | `0x0002` | Optional | `OPT_XATTR_DECL`: Archive includes declared extended attributes (applied only on caller opt-in) |
| `2` | `0x0004` | Optional | `OPT_ACL_DECL`: Archive includes declared ACL entries (applied only on caller opt-in) |
| `3` | `0x0008` | Optional | `OPT_CONTENT_HASHES`: Per-chunk SHA-256 digests stored in the checkpoint/chunk table |

All unassigned mandatory bits (`>= 6`) are reserved and MUST cause rejection
by v2.0 decoders.

---

## 4. Versioned Authenticated Envelope (closes M-1 & header-binding gaps)

When `FEAT_ENCRYPTED` is set, the header MUST contain exactly one TLV of type
`0x0001` (`ENVELOPE_PARAMS`):

| Field | Type | Description |
| :--- | :--- | :--- |
| `aead_id` | `u8` | `0x01` = RFC 8439 ChaCha20-Poly1305 (default); `0x02` = reserved (XChaCha20-Poly1305) |
| `kdf_id` | `u8` | `0x01` = Argon2id (recommended primary); `0x02` = PBKDF2-HMAC-SHA256 (legacy / constrained `no_std`) |
| `salt_len` | `u8` | Salt length in bytes (`16..=64`; writers SHOULD emit `32`) |
| `salt` | `[u8; salt_len]` | Fresh CSPRNG bytes generated per archive (fail closed on entropy failure) |
| `kdf_params` | var | Algorithm-specific parameters (below) |

### 4.1 KDF Parameter Layouts & Mandatory Pre-Derivation Bounds

Because `ENVELOPE_PARAMS` is unauthenticated until after key derivation,
decoders **MUST** enforce configured upper bounds **before** executing the KDF
to prevent attacker-chosen CPU/memory denial of service:

- **Argon2id (`kdf_id = 0x01`, RFC 9106):**
  - `version: u8` (MUST be `0x13`)
  - `memory_kib: u32_le` (writer default: `>= 65_536` (64 MiB); decoder default cap: `1_048_576` (1 GiB), strict cap: `262_144` (256 MiB); minimum `8 * parallelism`)
  - `time_cost: u32_le` (writer default: `>= 3`; decoder default cap: `16`, strict cap: `8`; minimum `1`)
  - `parallelism: u8` (writer default: `1..=4`; decoder cap: `16`; minimum `1`)
- **PBKDF2-HMAC-SHA256 (`kdf_id = 0x02`, RFC 8018):**
  - `iterations: u32_le` (writer default: `>= 600_000`; decoder default cap: `4_000_000`, strict cap: `1_000_000`; minimum `1`)
  - Decoders MAY warn or enforce a policy minimum when opening archives for
    high-sensitivity workflows; lowering `iterations` requires explicit user/API
    policy consent.

Writers MUST NOT reuse a salt across archives.

### 4.2 HKDF-SHA256 Domain-Separated Subkeys

From the 32-byte KDF output `master_key`, compute:

```text
header_hash = SHA-256(header_bytes[0..header_len])
prk         = HKDF-Extract(salt = header_hash, IKM = master_key)

cluster_key = HKDF-Expand(prk, info = "PZM2-KEY-CLUSTER",  L = 32)
index_key   = HKDF-Expand(prk, info = "PZM2-KEY-INDEX",    L = 32)
meta_key    = HKDF-Expand(prk, info = "PZM2-KEY-METADATA", L = 32)
mac_key     = HKDF-Expand(prk, info = "PZM2-KEY-OUTERMAC", L = 32)
```

Using distinct subkeys eliminates cross-domain nonce collisions between
cluster frames, the Directory Index, auxiliary metadata frames, and any outer
manifest MAC — even if two sections were both numbered `0`.

### 4.3 Nonce Discipline & Header-Bound AAD

For `aead_id = 0x01` (ChaCha20-Poly1305, 96-bit nonce):

- Each encrypted record carries a monotonically increasing `u64` frame sequence
  number `frame_seq` strictly scoped to its subkey domain (`cluster_key` uses
  `0, 1, 2, ...`; `index_key` uses `0`; `meta_key` uses `0, 1, ...`).
- `nonce = "PZM2" || u64_le(frame_seq)` (12 bytes). Encoders MUST fail before
  wrapping `u64::MAX` or repeating any `frame_seq` under the same subkey.
- Plaintext per frame MUST NOT exceed `2^32 * 64` bytes (256 GiB) — already
  far below `DecodeLimits.max_working_set` (128 MiB default) — preventing
  ChaCha20 32-bit block counter wrap.
- Every AEAD seal/open binds the full canonical header digest, domain tag, and
  frame identity in AAD:

```text
AAD = domain_tag_ascii || 0x00 || header_hash[32] || u64_le(frame_seq)
```

where `domain_tag_ascii` is `"PZM2-CLUSTER"`, `"PZM2-INDEX"`, or `"PZM2-META"`.

Consequences:
1. **No cross-archive splicing:** transplanting a valid cluster frame from
   archive A into archive B changes `header_hash` (and `prk`), causing
   `AuthFailed`.
2. **Downgrade & flag-stripping protection:** flipping `mandatory_features`,
   `optional_features`, `kdf_params`, or `FEAT_PARITY` changes `header_hash`,
   invalidating every AEAD tag in the archive.
3. **Constant-time verification:** decoders MUST verify the 16-byte Poly1305
   tag in constant time before exposing or executing any decrypted byte.

---

## 5. Seekable Block Index, Restart Checkpoints, & Streaming Framing

### 5.1 Seekable Container Layout & Footer

```text
[Header (PZM\x02, header_len bytes)]
[Cluster Frames 0..N-1 (AEAD-sealed with cluster_key if FEAT_ENCRYPTED)]
[Optional Checkpoint Table (if FEAT_CHECKPOINTS)]
[Optional Parity Stripe (PZMPAR02, if FEAT_PARITY)]
[Directory Index Frame (AEAD-sealed with index_key if FEAT_ENCRYPTED)]
[Footer (40 bytes)]
```

The v2 trailer (last 40 bytes) is:

| Field | Type | Description |
| :--- | :--- | :--- |
| `idx_offset` | `u64_le` | Byte offset of Directory Index frame |
| `idx_comp_len` | `u64_le` | On-disk byte length of Directory Index frame (incl. AEAD tag) |
| `idx_raw_len` | `u64_le` | Declared uncompressed index byte length (MUST be `<= max_index_bytes` and checked after decode) |
| `header_hash_prefix` | `[u8; 8]` | First 8 bytes of `SHA-256(header)` (fast mismatch/downgrade check prior to KDF) |
| `idx_crc32` | `u32_le` | CRC32-IEEE over on-disk Index frame bytes |
| `magic_tail` | `[u8; 4]` | Exact bytes `MZP\x02` (`4D 5A 50 02`) |

### 5.2 Restart Checkpoints (Bounded Partial Reads)

When `FEAT_CHECKPOINTS` is set, the checkpoint table maps selected logical
offsets within large `DirectChunks` or `TokenTapeDeflate` files/streams to
independent `(cluster_id, byte_offset_in_cluster, decoded_offset, state_len,
restart_state)` entries:

- Allows `read_file_range(entry, start, len)` to satisfy random-access reads in
  bounded time and memory by seeking to the nearest checkpoint `<= start` and
  decoding at most `checkpoint_interval` bytes (recommended default: 64 KiB –
  256 KiB for Live profile).
- When `OPT_CONTENT_HASHES` is set, each chunk descriptor additionally carries
  `sha256: [u8; 32]` so partial reads verify chunk-level integrity independent
  of reading an entire file.

### 5.3 Non-Seekable Streaming Framing (`FEAT_STREAMING`)

For pipes, stdin/stdout, and object-store multipart uploads where the final
index offset is unknown when writing begins, a v2 stream uses record framing:

```text
[Header (PZM\x02 with FEAT_STREAMING)]
repeat:
  record_magic: [u8; 4] = "PZM2"
  record_kind:  u8      (0x01 = CLUSTER, 0x02 = META, 0x03 = CHECKPOINT,
                         0x04 = PARITY, 0xFE = ABORT, 0xFF = INDEX_END)
  record_len:   u32_le  (bounded by max_frame_bytes)
  record_body:  [u8; record_len]
  record_crc32: u32_le  (over kind || len || body)
```

Decoders reading a `FEAT_STREAMING` archive without an `INDEX_END` record or
encountering `ABORT` MUST treat the stream as incomplete/truncated (`UnexpectedEof`
or `AbortedStream`) and MUST NOT report extraction success.

---

## 6. Reserved Live-Profile Opcode: `TokenTapeDeflate` (`0x15`)

Per `docs/TOKEN-TAPE.md`, `Opcode::TokenTapeDeflate` is reserved strictly as
opcode **`0x15`** — **never** as a `ReplayDeflate` (`0x11`) profile id
(because v1 readers clamp unknown `ReplayDeflate` profile ids to profile 10 and
would silently emit wrong bytes).

- **Scope:** Live/streaming profile only (when `FEAT_TOKEN_TAPE` is set).
  Archival profile continues to use `ReplayDeflate` (`0x11`) for bit-exact
  container reconstruction where predictor hit rates are high.
- **Inputs:** 1 input (`inputs[0]` = token tape stream, optionally produced by
  `Rans4x8` / `ContextRans`).
- **Params:** `[envelope: u8]` where `1` = raw DEFLATE, `2` = zlib, `3` = gzip
  (envelopes 4/5 PNG/JPEG remain on existing paths).
- **Tape body:**
  ```text
  varint plain_len       # MUST equal node out_len
  varint token_count     # MUST be <= plain_len
  record * token_count:
    0x00 litrun: varint(count >= 1) byte[count]
    0x01 match:  varint(len - 3) varint(dist - 1)
  ```
- **Hard validity rules:** `3 <= len <= 258`; `1 <= dist <= 32_768`;
  `dist <= current_output_pos`; running output length MUST equal `plain_len`
  exactly after `token_count` records; no trailing unconsumed bytes in tape.
- **Complexity bound:** `O(token_count + plain_len)` time, `O(1)` scratch
  beyond the output buffer (no LZ hash-chain search).

---

## 7. Metadata & Platform Fidelity Model

When `FEAT_EXT_METADATA` is set, each `FileEntry` explicitly declares:

| Field | Semantics |
| :--- | :--- |
| `entry_kind` | `0` = Regular, `1` = Directory, `2` = Symlink, `3` = HardLink, `4` = SparseRegular |
| `path` | Normalized UTF-8 relative path using `/` separators; no leading `/`, no trailing `/`, no empty/`..`/`.` components, no NUL bytes |
| `size` | Logical byte size (`0` for Directory; raw target length for Symlink; target logical size for HardLink) |
| `posix_mode` | Full permission bits (`0o7777`) + file type bits |
| `dos_attrs` | Optional portable flags (`READONLY`, `HIDDEN`, `EXECUTABLE`) |
| `mtime_sec` / `mtime_nsec` | `i64` seconds + `u32` nanoseconds (`0..1_000_000_000`) since Unix epoch |
| `hardlink_target` | Present iff `entry_kind == HardLink`: index of an earlier `Regular` or `SparseRegular` entry |
| `sparse_extents` | Present iff `entry_kind == SparseRegular`: strictly increasing non-overlapping `(offset, length)` data ranges; gaps materialize as zeros |
| `xattrs` / `acls` | Stored only inside explicitly typed optional TLVs (`OPT_XATTR_DECL` / `OPT_ACL_DECL`) |

### 7.1 Mandatory Extraction Security Rules

1. **Path traversal & injection:** Reject absolute paths, drive prefixes
   (`C:`), backslashes treated as separators on Windows targets, `..`, `.`,
   NUL bytes, and reserved Windows device names (`CON`, `PRN`, `AUX`, `NUL`,
   `COM1..9`, `LPT1..9`) when extracting on Windows or in strict cross-platform mode.
2. **Collision handling:** Detect exact duplicates and case-folded collisions
   (ASCII/Unicode) on case-insensitive filesystems; fail or follow explicit
   caller conflict policy — never silently overwrite an unrelated entry.
3. **Symlink & hard-link safety:** Create parent directories component-wise
   refusing to traverse pre-existing symlinks; unlink pre-existing destination
   symlinks before regular writes; create archive symlinks **last**. Reject
   hard links pointing to directories, forward indices, or out-of-range indices.
   In strict mode, reject symlink targets that escape the extraction root.
4. **Opt-in privileges:** Never restore setuid/setgid bits, ownership
   (`uid`/`gid`), xattrs, or ACLs unless the caller explicitly enables them.
5. **Ordering:** Materialize regular/sparse files and hard links first, create
   symlinks last, and apply directory permissions/`mtime` bottom-up after all
   children are written.

---

## 8. Resource Envelopes (`DecodeLimits`)

Every conforming v2 decoder MUST expose configurable upper bounds checked
**before** allocation or expensive computation:

| Limit | Default Profile | Strict Untrusted Profile |
| :--- | :--- | :--- |
| `max_header_bytes` | `64 KiB` | `16 KiB` |
| `max_working_set` | `128 MiB` | `16 MiB` |
| `max_dag_nodes` | `64` | `64` |
| `max_node_inputs` | `8` | `8` |
| `max_recipe_bytes` | `64 KiB` | `16 KiB` |
| `max_varint_bytes` | `10` | `10` |
| `max_index_bytes` | `64 MiB` | `16 MiB` |
| `max_file_count` | `1,000,000` | `100,000` |
| `max_path_bytes` | `4,096` | `1,024` |
| `max_kdf_memory_kib` | `1,048,576` (1 GiB) | `262,144` (256 MiB) |
| `max_kdf_time_cost` | `16` | `8` |
| `max_pbkdf2_iters` | `4,000,000` | `1,000,000` |
| `max_total_extract_bytes` | caller-supplied | caller-supplied |
| `max_expansion_ratio` | optional | recommended (e.g. `1000x`) |

---

## 9. Error Taxonomy

Conforming v2 implementations MUST map every failure into a deterministic,
non-panicking error category (never silently passing through malformed params):

| Category | Meaning |
| :--- | :--- |
| `FramingError` | Truncated input, bad magic, mismatched header/trailer, malformed TLV |
| `UnsupportedVersion` | Magic version unrecognized (e.g. `PZM\x03`) |
| `UnsupportedFeature` | Unknown bit set in `mandatory_features` |
| `AuthRequired` | `FEAT_ENCRYPTED` set and no passphrase/key provided |
| `AuthFailed` | AEAD tag verification failed (wrong key, tamper, splice, downgrade) |
| `IntegrityError` | CRC32, SHA-256, parity, or index checksum mismatch |
| `ResourceLimitExceeded` | Any `DecodeLimits` bound violated before allocation or KDF |
| `DagInvalid` | Unknown opcode, empty/cyclic DAG, bad arity, bad param len/domain, payload OOB |
| `MetadataSecurityError` | Traversal path, collision, unsafe link target, or invalid sparse extent |
| `AbortedStream` | `FEAT_STREAMING` stream contained `ABORT` or lacked `INDEX_END` |

---

## 10. Migration & Long-Term v1 Compatibility Guarantees

1. **v1 readability preserved indefinitely:** v2 readers MUST retain a strict
   v1.x reader path triggered exclusively by magic `PZM\x01` / `MZP\x01`.
   - Under `PZM\x01`, readers MUST support format 1.2, including
     `DctAdaptive` (`0x14`), `Spliced` (`0x08`) and the header flags in
     [§2](../SPEC.md#2-outer-container-layout). For encrypted archives use
     Argon2id when flag `0x08` is set and legacy PBKDF2 otherwise.
     Preserve `PZM1-CLUSTER` / `PZM1-INDEX` AAD and
     `PZM_INDEX_FRAME_ID = 0xFFFF_FFFF`.
   - Mixed-version magic (`PZM\x01` head with `MZP\x02` tail, or `PZM\x02` head
     with `MZP\x01` tail) MUST be rejected as `FramingError` (downgrade guard).
2. **No silent in-place upgrade of v1 constants:** `PZM_PBKDF2_ITERS` in v1 MUST
   remain `32_768`. The proposed v2 parameter block applies only to `PZM\x02`
   `ENVELOPE_PARAMS`.
3. **Explicit re-pack migration:** Upgrading a v1.x archive to v2 requires
   re-packing (reading canonical contents + metadata and sealing with fresh
   entropy, Argon2id/high-iter PBKDF2, and `PZM\x02` header-bound AAD).
4. **v1.x decoder safety:** v1.x readers seeing `PZM\x02` already fail loudly
   with `InvalidMagic`.

---

## 11. Conformance Requirements

Before `.pzm` v2 leaves draft status:

1. Extend `docs/conformance-vectors.json` with a `prism-conformance-vectors/2`
   suite covering header TLVs, unknown mandatory/optional feature bits,
   Argon2id + PBKDF2 envelopes, HKDF key derivation, header-bound AAD splicing
   rejections, checkpoint partial reads, `FEAT_STREAMING` framing,
   `TokenTapeDeflate` (`0x15`), and metadata security rejections.
2. Achieve byte-identical cross-implementation roundtrips between the Rust
   reference implementation and at least one independent decoder.
3. Complete an independent third-party cryptographic and parser security audit.
