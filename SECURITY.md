# Prism Security Policy

Status: **developer preview (v1.1.0).** Prism's cryptography has been tested against
published test vectors (see "Cryptographic verification" below) and ships a
machine-readable conformance suite (`docs/conformance-vectors.json`) plus a
deterministic in-crate mutation test, but has **not** had an independent
professional security audit. Finding C-1 (deterministic PBKDF2 salt) is **fixed**
in v1.1.0: the packer now draws a fresh 16-byte salt from OS entropy (`/dev/urandom`,
falling back to `/dev/random`, failing closed). Finding M-2 (index frame id
reservation) now has a dedicated `prism-isa` guard (`PZM_INDEX_FRAME_ID` +
`validate_cluster_frame_id`). Finding M-1 (PBKDF2 iteration agility) remains
**open** and requires the `.pzm` v2 authenticated envelope specified in
`docs/V2-SPEC.md`. Archives produced by v1.0.0 under a reused passphrase may
still be exposed to the cross-archive reuse described in C-1 — re-pack them with
v1.1.0+. Existing v1.0 archives remain decryptable (the salt is read
from the header), which is exactly why the fix is wire-compatible. Do not rely
on the preview as the only copy of critical data. Archive encryption applies
to supported `.pzm` operations; **Vault does not encrypt its stored snapshots**.

## Reporting a vulnerability

Use [GitHub private vulnerability reporting](https://github.com/robzilla1738/prism/security/advisories/new)
to contact the maintainer. Do not post suspected vulnerabilities in a public
issue or pull request. If you received a private preview, you can also contact
the maintainer who shared it with you through that private channel.

Include the affected crate and version, the impact you observed, and
instructions to reproduce the issue with non-sensitive data. Please allow
reasonable time for a fix before public disclosure. Do not include real
passphrases or private archives.

## Threat model

Prism decoders are expected to process **untrusted archives**. The format embeds a
loop-free dataflow recipe per cluster rather than executable code; the security goals
are: (a) no arbitrary code execution from archive contents, (b) no panics/aborts on
malformed input at the ISA layer, (c) bounded memory/CPU before decoding, (d) for
encrypted archives, confidentiality and authenticity of cluster/index contents under
the archive passphrase.

| Adversary / input | In scope | Notes |
|---|---|---|
| Malicious `.pzm` archive (crafted header, footer, DAG recipes, varints, lengths) | Yes | Primary threat. `DagRecipe::verify` + `decode` in `prism-isa` are the trust boundary (see guarantees). Container-level length handling in `prism-archive`/`prism-vm` readers is defence-in-depth, not fully audited. |
| Malicious pathnames inside an archive (extraction) | Yes | Reference unpack rejects absolute paths and `..` components, creates parents component-wise refusing symlink traversal, unlinks pre-existing symlink destinations before regular writes, and creates archive symlinks last (`unpack_path_with_passphrase`). A hostile pre-populated destination tree is still outside the model: unpack into a fresh/empty directory. |
| Resource exhaustion (zip-bomb-style lengths, huge node outputs, KDF work) | Yes, bounded | ISA layer caps nodes (64), inputs (8), and summed node output (128 MiB). Reader allocation driven by container/index length fields is only partially bounded; see "Not guaranteed". |
| Offline password guessing against a stolen encrypted archive | Partially | Security rests entirely on passphrase entropy + PBKDF2 iterations, because the salt is stored in plaintext in the header. See findings C-1 and M-1. |
| Malicious packer / compromised encoder machine | No | Whoever can run the packer with the passphrase can produce valid archives. |
| Side channels (timing, cache) against a local co-resident attacker | No | Only the AEAD tag comparison is written constant-time. No side-channel resistance is claimed for the hand-rolled primitives as a whole. |
| Compromised OS entropy source, compromised endpoint revealing the passphrase | No | Out of scope; no key escrow or recovery exists (see "Key loss"). |

## Cryptographic verification performed (prism-isa)

`crates/prism-isa/src/crypto.rs` (plus `Sha256`/`crc32`/`adler32` in
`crates/prism-isa/src/lib.rs`) was audited against published vectors and now carries
them as unit tests (`cargo test --release -p prism-isa`, 25 tests passed, 1 ignored generator helper):

- **ChaCha20 block function** — RFC 8439 §2.3.2 vector (key `00..1f`, counter 1,
  nonce `00000009…4a…`): **pass**.
- **Poly1305** — RFC 8439 §2.5.2 vector plus 0/1/15/16/17-byte edge lengths
  differentially checked against a reference implementation: **pass**. The `r` clamp
  masks and the `2^130 - 5` limb accumulation are correct.
- **ChaCha20-Poly1305 AEAD construction** — RFC 8439 Appendix A.5 vector #1 through the
  new `aead_seal_with_nonce`/`aead_open_with_nonce` entry points (counter-0 block as
  one-time key, counter-1 encryption, AAD/ciphertext zero-padding to 16 bytes,
  `u64_le` length encoding): **pass**. Tag comparison OR-accumulates all 16 bytes
  (constant-time) before rejecting.
- **PBKDF2-HMAC-SHA256** — published `password`/`salt` vectors at c = 1, 2, 4096
  (via the generalized `pbkdf2_hmac_sha256_salt`) and 16-byte-salt vectors c = 1, 2
  through the archive-facing wrapper: **pass**.
- **HMAC-SHA256** — RFC 4231 cases 1 and 6 (including the >64-byte key path): **pass**.
- **SHA-256** — empty/`abc`/56-byte padding-boundary/1,000,000×`a` vectors plus
  split-update streaming equality: **pass**.
- **CRC32 (IEEE) and Adler-32** — standard check values (`123456789`, `Wikipedia`),
  CRC chaining via `crc32_update`: **pass**.

No discrepancy was found in the primitives themselves. **Hand-rolled crypto risk
statement:** passing test vectors proves the constructions match the RFCs on the tested
inputs; it is not a proof of correctness (e.g. Poly1305 limb arithmetic on untested
lengths, compiler-dependent constant-time behaviour, or misuse resistance). "Pure Rust,
`#![forbid(unsafe_code)]`, zero external dependencies" removes dependency risk but
means a small team is maintaining primitives that widely audited libraries (e.g.
RustCrypto) also provide. An independent audit remains necessary before relying on
Prism encryption for high-value data.

## Findings

### C-1 (Critical, FIXED in v1.1.0): deterministic PBKDF2 salt ⇒ cross-archive key/nonce reuse

The packer does not generate a random salt. `prism-archive` derives the salt from a
predictable seed:

- `crates/prism-archive/src/lib.rs:2103` — on the path-packing route,
  `seed_str = format!("{}:{}", input.display(), paths.len())`;
- `crates/prism-archive/src/lib.rs:1567-1573` — on the in-memory route, the seed is the
  first file's path (or `"empty"`);
- `crates/prism-archive/src/lib.rs:887` —
  `salt = derive_deterministic_salt(salt_seed)`, an HMAC under a public hardcoded label
  (`"PZM-v1.0-AEAD-SALT"` in `crypto.rs`). Neither seed contains entropy: input paths and
  file counts are known to anyone who knows what was packed.

Consequences when the **same passphrase** packs the same path/count (or same first-file
path) twice — e.g. re-running a backup, or two machines packing the same tree
structure:

1. Same salt ⇒ same PBKDF2 key (`crates/prism-archive/src/lib.rs:890`).
2. AEAD nonces are a deterministic function of the frame id alone
   (`frame_nonce(frame_id)`, `crates/prism-isa/src/crypto.rs`), and cluster ids are
   assigned sequentially from 0.
3. Therefore identical (key, nonce) pairs recur across archives: ChaCha20 keystream
   reuse (ciphertext XOR leaks plaintext XOR for every reused frame) and Poly1305
   one-time-key reuse (which breaks AEAD authenticity for the reused nonce — forgery
   attacks against reused Poly1305 keys are standard). This is the classic
   nonce-reuse catastrophe for ChaCha20-Poly1305.

**Remediation status (v1.1.0): FIXED.** The packer now generates a fresh 16-byte salt
from OS entropy on every pack (`generate_random_salt` in `prism-archive`, reading
`/dev/urandom` then `/dev/random` via std only, failing closed with an error if no
entropy source is available — never a deterministic fallback). `prism-isa` provides
`generate_salt_from_entropy` (fail-closed, caller-supplied CSPRNG) and
`derive_deterministic_salt` is retained only for compatibility, marked TEST-ONLY and
`#[deprecated]`. The fix is wire-compatible: readers take the salt verbatim from
header bytes 8..24, so v1.0.0 archives still decrypt — but **v1.0.0 archives packed
more than once under the same passphrase remain exposed to the reuse attacks above;
re-pack them with v1.1.0+**. Regression coverage: two packs of identical input under
one passphrase produce different salts/ciphertexts and both verify; a flipped salt
byte fails authentication (see `crates/prism-archive/tests/w3_pack.rs`).

Quantification aid: within one archive under one key, nonces *are* unique per frame id
(cluster ids increment at `crates/prism-archive/src/lib.rs:943-944`; the index frame
uses the reserved id `0xFFFF_FFFF` with a distinct AAD at `lib.rs:1505-1506`). The bug
is cross-archive, driven by key reproduction.

### M-1 (Medium, OPEN — requires `.pzm` v2 envelope): PBKDF2 iteration count is low and not stored (no agility)

`PZM_PBKDF2_ITERS = 32_768` (`crates/prism-isa/src/lib.rs`). Current guidance
(e.g. OWASP, 2024) recommends ≈600,000 iterations for PBKDF2-HMAC-SHA256 — roughly
18× more work. The count is **hardcoded identically at seal and open**
(`prism-archive/src/lib.rs:890` and `:1671`; `prism-vm/src/archive_reader.rs:981`) and
the v1 header stores only the 16-byte salt — there is no iteration-count field. Raising
the constant would silently make every existing archive undecryptable
(`AuthFailed`), so v1.x deliberately does **not** raise it. A full versioned
authenticated envelope (Argon2id primary, PBKDF2-HMAC-SHA256 legacy option,
bounded stored parameters, HKDF domain separation, and header-bound AAD) is
specified as a draft in `docs/V2-SPEC.md` §4 (not yet implemented in v1.x).

### M-2 (Medium, GUARDED in `prism-isa` v1.1.x): reserved index frame id

The index frame is sealed with `frame_id = 0xFFFF_FFFF`
(`crates/prism-archive/src/lib.rs:1506`, readers `…:1702`,
`crates/prism-vm/src/archive_reader.rs:1026`). If an encoder ever assigned cluster id
`0xFFFF_FFFF`, that cluster would share nonce — hence ChaCha20 keystream and Poly1305
one-time key — with the index frame (the differing AAD changes only the tag). Today
cluster ids are sequential `u32`s; reaching `0xFFFF_FFFF` would require ~4 billion
clusters (≈8 PiB at 2 MiB/cluster), so this is not practically reachable. `prism-isa`
now exports both `PZM_INDEX_FRAME_ID: u32 = 0xFFFF_FFFF` (aliased by
`crypto::INDEX_FRAME_ID`) and `validate_cluster_frame_id(frame_id: u32) ->
Result<u32, IsaError>`, which rejects `0xFFFF_FFFF` before sealing. Container
encoders/readers should call `validate_cluster_frame_id` directly as they are
updated in subsequent waves.

### Hardened in `prism-isa` (trust-boundary APIs & verification)

Each item is backed by unit tests in `crates/prism-isa/src/lib.rs`:

- **Non-canonical / overflowing varints rejected.** `read_varint` rejects overlong
  LEB128 (`0` as `[0x80,0x00]`) and bits beyond bit 63 (`CorruptStream`).
- **Panic on crafted `param_len` prevented.** `DagRecipe::decode_with_limits` uses
  `checked_add` and checks `max_recipe_bytes` before allocating/copying `params`.
- **`u32` truncation of length fields rejected.** `out_len`/raw-slice offset/len
  are parsed via `read_varint_u32_bounded`; node/input counts are compared as `u64`
  before casting and capped against remaining buffer bytes on initial allocation.
- **Exhaustive per-opcode param/arity and parameter *value domain* checks.**
  `DagRecipe::verify_with_limits` now enforces exact param lengths, arities, and
  value domains matching `prism-vm` (`Transpose` stride ≥ 1, `Delta` word ∈
  `{1,2,4,8}` and stride ≥ 1, `FloatPlane` width ∈ `{4,8}`, `ZigZag` word ∈
  `{1,2,4,8}`, `XorPrev` stride ∈ `1..=64`, `Bitpack` bits ∈ `{1,2,4}`, `YCoCgR`
  channels ∈ `{3,4}`, `ContextRans` mode ∈ `0..=2`, `Paeth2D` bpp ≥ 1 / stride ≥ 1 /
  emit_prefix ∈ `{0,1}`, `DctSpatial` dims ≥ 1 and checked `bw * bh * 128 == out_len`,
  `FieldLz` mode 0/1/2 consistency and mode-2 `ctx_mode` ∈ `0..=2`, non-empty
  `SplitJoin`).
- **Resource-bounded decoding API (`DecodeLimits`).** `prism-isa` exports
  `DecodeLimits` (`default()` matching 128 MiB / 64 nodes / 8 inputs plus recipe,
  varint, index, file-count, and path caps; plus `strict_untrusted()`),
  `DagRecipe::decode_with_limits`, and `DagRecipe::verify_with_limits`. Existing
  `decode` / `verify` delegate cleanly with zero breaking API change.
- **Explicit v1 header validation helpers.** `prism-isa` exports
  `PZM_FLAG_EXT_FS_METADATA` (`0x04`), `PZM_KNOWN_FLAGS` (`0x07`),
  `PZM_AAD_CLUSTER`, `PZM_AAD_INDEX`, `PZM_PARITY_MAGIC`, `HeaderV1`,
  `validate_flags(u32)`, and `parse_header_v1(&[u8]) -> Result<HeaderV1, IsaError>`.
- **Deterministic mutation fuzzing & conformance vectors.** A seeded 50,000-iteration
  mutation test exercises `DagRecipe::decode_with_limits`, `verify_with_limits`, and
  `parse_header_v1` with zero panics. `docs/conformance-vectors.json` is verified
  byte-for-byte against the live `prism-isa` implementation in `cargo test`.

Already sound before this wave (verified, not changed): the working-set sum used
`checked_add` with a 128 MiB cap; forward/self references are rejected; raw slices are
bounds-checked with checked arithmetic; node/input caps (64/8) are enforced in both
`decode` and `verify`.

## What is guaranteed

At the `prism-isa` layer, for any byte string supplied to `DagRecipe::decode` /
`DagRecipe::verify`:

- Decoding/verification **does not panic** on malformed input (errors are returned);
  every length is bounds-checked before slicing or allocation beyond the input size.
- A verified recipe is acyclic (every `Node(i)` input references a strictly earlier
  node), has ≤ 64 nodes and ≤ 8 inputs per node, references only in-bounds payload
  slices, matches each opcode's param/arity shape, and its summed node output lengths
  do not exceed 128 MiB. Verification is `O(|V| + |E|)` and allocates nothing.
- Varints are canonical LEB128 fitting `u64`; length fields declared `u32` in the
  format cannot wrap.
- For encrypted frames opened through `aead_open_frame`, a wrong passphrase, wrong
  frame id, wrong AAD, truncated input, or any single-bit tamper — including any tag
  byte — is rejected (`AuthFailed`/`UnexpectedEof`), with the tag compared in
  constant time (OR-accumulation over all 16 bytes). Nothing is decrypted before the
  tag verifies.
- The primitives match their RFC test vectors (above).

## What is NOT guaranteed

- **Confidentiality/authenticity across archives under the current packer** — finding
  C-1. Within a single archive under a single randomly-keyed archive, the construction
  is standard RFC 8439.
- **Resistance to offline password guessing beyond 32,768 PBKDF2 iterations** — M-1.
  A weak passphrase is brute-forceable from a stolen archive at GPU speeds; the salt
  being public and (currently) deterministic also permits precomputation per
  path/count seed.
- **No independent audit.** Vector conformance ≠ audit. There has been no third-party
  review of the limb arithmetic, KDF usage, or the wider codec.
- **Container-layer resource bounds.** The 128 MiB cap bounds summed *node outputs*
  in one cluster during DAG verification. It does not by itself bound allocations a
  reader makes from untrusted container/index length fields, total archive size,
  decompression of the index frame, `build_poly_input`'s full-frame copy during AEAD,
  or CPU spent in PBKDF2 with a future attacker-chosen iteration count. Readers should
  additionally bound every length field by the actual file/stream size before
  allocating (the in-memory VM reader does bounds-check the index frame against the
  buffer; streaming-reader allocation paths were out of scope for this audit).
- **Extraction safety beyond `..`/absolute rejection** — symlink following, reserved
  filenames, case-insensitivity, and permission/mtime restoration are the caller's
  concern.
- **Side-channel resistance, memory safety of key material in RAM, forward secrecy.**
  Long-lived passphrases derive long-lived keys; there is no per-file key hierarchy,
  rotation, or forward secrecy. AAD strings (`b"PZM1-CLUSTER"`, `b"PZM1-INDEX"`) bind
  frame *type* but not archive identity, header, salt, or cluster offset — frame
  transplantation between archives is prevented only by the differing keys (which C-1
  undermines for same-seed archives). Binding AAD to a header digest is recommended
  for a future format version.
- **ChaCha20 counter exhaustion.** `chacha20_xor` wraps the 32-bit counter; exceeding
  2³² blocks (≈256 GiB) under one nonce would reuse keystream. Unreachable for
  cluster frames (working-set cap), but direct users of the pub API must not exceed it.

## Key loss consequences

There is **no key recovery, escrow, or master password**. The archive key is derived
solely from the passphrase and the stored salt. Forgetting the passphrase makes
encrypted cluster and index frames permanently unrecoverable — the XOR parity stripe,
where present, is computed over *ciphertext* disk frames and can heal bit-rot before
AEAD verification, but it cannot substitute for the key. Unencrypted archives remain
readable without any passphrase. Store passphrases accordingly, and note that changing
the passphrase requires repacking (a fresh salt is written at pack time).

## Responsible disclosure

Private report to the maintainers first (see top). Coordinated disclosure timeline,
credit, and CVE handling are at maintainer discretion. Fixes that change the wire
format must follow the versioning policy proposed in `docs/SPEC-APPENDIX.md` §4 so
that older archives remain readable.
