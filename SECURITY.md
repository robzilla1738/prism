# Prism Security Policy

**Developer preview.** Prism has no independent professional security audit.
Keep a separate copy of important data. The CLI package version (1.1.0)
and [archive format version](SPEC.md) are separate. The current writer
uses format 1.2 Argon2id for new encrypted `.pzm` archives. The Rust and
JavaScript readers retain PBKDF2 compatibility with earlier archives.
See C-1 and M-1 below for migration considerations.

| Data | Protection and scope |
|---|---|
| Encrypted `.pzm` | ChaCha20-Poly1305 protects cluster and index frames. The header, footer and total file length remain visible. |
| Plain `.pzm` | File hashes check reconstruction. An untrusted archive can supply its own hashes. XOR parity supports recovery from some damage. |
| Single-file streams ([`docs/FORMAT-SPEC.md`](docs/FORMAT-SPEC.md)) | `PZS\x01` includes CRC32 checks; `PZS\x07` (`--v7` / `--ultra`) includes optional CRC32C footer (ON by default, covering decoded plaintext — **not** header `wlog` or advisory flags). Legacy v3–v6 have no content checksum. None provide encryption or authentication. |
| [Vault](crates/prism-vault/README.md) | Optional RFC 8439 ChaCha20-Poly1305 (`PVAE\x01`, `--key-file`, **requires `--v7` or `--ultra`**; `LegacyPzm` rejects encryption). **Encrypted:** `packs/*.pzm`, `manifests/*`, and `.prism/search/{index.pvsi,index.wal,fm_chunks.psfs}` (`PVSE\x01` WAL framing). **Unencrypted on disk even with `--key-file`:** `index/stat_cache.{bin,wal}` (filenames, stats, SHA-256s), `index/chunks.{idx,wal}` (includes relative filenames for single-chunk raw files), `index/sim.idx`, `commit.wal` framing & `index_entries` (`entry_path`), `pins.manifest` (snapshot IDs + `--reason`), `HEAD`, `cdc.conf`, `vault.keymeta`, `PrismDrive` (`hot/` + `meta/`), and `prism vault export` `.pzm` output (`passphrase: None`). |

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

Treat archives and streams as untrusted. Report malformed-input crashes,
incorrect output, unsafe extraction and uncontrolled resource use privately.
The protections differ by reader.

- **Archive recipes.** The [ISA](crates/prism-isa/src/lib.rs) verifies a
  loop-free graph of built-in operations. Its default limits allow 64 nodes,
  eight inputs per node and 128 MiB of summed node output in one recipe.
  These limits cover neither the whole process nor single-file PZS codecs.
- **Container and key derivation costs.** The [archive reader limits](crates/prism-archive/src/limits.rs)
  include default caps of 128 MiB for a compressed index, 256 MiB for its
  declared raw size and 64 GiB for total declared file sizes. Header cost
  parameters are processed before frame authentication. The [Argon2id parser](crates/prism-isa/src/argon2.rs)
  allows up to 1 GiB of memory, 16 passes and 16 lanes. Use process limits
  on memory, CPU and output storage. [Web readers](web/README.md) have
  separate limits.
- **Extraction.** The [reference unpacker](crates/prism-archive/src/lib.rs)
  rejects absolute paths and parent traversal, checks parent components
  for symlinks and writes archived symlinks last. Unpack into a fresh,
  private directory. A hostile destination tree or concurrent modification
  is outside the model. Inspect restored links and permissions before use.
  Filesystems can differ in case, Unicode and reserved name handling.
  `.pzm` v1.0–1.2 stores UTF-8 relative paths, Unix mode/type bits (`0o7777`
  plus file type under flag `0x04`), and whole-second `mtime`; it does not
  store macOS `xattrs`, resource forks, ACLs, `uid`/`gid`, sub-second times,
  BSD flags, hardlinks, or special files.
- **Native code & `unsafe` audit (exact inventory post-Phase 12A).** The `prism-isa`, `prism-vm`, `prism-lift`, `prism-peel`, `prism-archive`, `prism-wasm`, `prism-vault` (incl. `crypto`, `session`, `metadata_v3`, `similarity`, `inspector`, `drive`), `prism-search` (all 9 files `#![forbid(unsafe_code)]`), and `prism-cli` (incl. `search_cmd.rs`) crates contain **zero `unsafe` Rust** (only string literals referencing untrusted archive paths). Inside `crates/prism-lzx/src/v7/`, **14/19 submodules** (`table_v2`, `records`, `bwt_cm`, `grammar`, `text_v2`, `audio`, `raster_v2`, `bcj`, `numeric_vec`, `tensor`, `query`, `col_entropy`, `frame`, `router`, plus `mod.rs`) contain **zero `unsafe` Rust**. All actual `unsafe` occurrences in the repository (counted as `unsafe {` / `fn` / `impl` / `trait` blocks; `lines` for reference where attribute/comment lines differ) are isolated to:
  1. [`crates/prism-ffi/src/lib.rs`](crates/prism-ffi/src/lib.rs) (80 blocks / 93 lines) and [`crates/prism-ffi/src/v7.rs`](crates/prism-ffi/src/v7.rs) (34 blocks / 34 lines): C ABI boundary (`#![deny(unsafe_op_in_unsafe_fn)]`); callers must supply valid pointers, lengths, and lifetimes.
  2. [`crates/prism-lzx/src/`](crates/prism-lzx/src/) legacy PZS v3–v6 hot loops: `enc.rs` (67 blocks / 64 lines), `dec.rs` (26), `huff.rs` (11), `lib.rs` (8), `bits.rs` (1).
  3. [`crates/prism-lzx/src/v7/`](crates/prism-lzx/src/v7/) audited fast paths: `match_finder.rs` (36 — incl. Phase 11A coprime stride `127` skip-index fast path), `checksum.rs` (26 — ARM64 PMULL / x86-64 PCLMUL intrinsics, differentially verified against `crc32c_portable`), `fast.rs` (21 — incl. Phase 10 `huff1_decode` `read_unaligned` guarded by `bp <= (data.len() - 8) * 8`), `entropy.rs` (14), `dense.rs` (8).
- **Passphrases and endpoints.** Offline guessing remains possible against
  stolen encrypted archives. Choose a strong, unique passphrase. Prefer
  `--password-env` to command-line literals visible in process listings.
  A compromised encoder, endpoint, entropy source or local side channel
  is outside the model.

## Cryptographic verification performed (prism-isa)

The [ISA tests](crates/prism-isa/src/lib.rs) and [conformance vectors](docs/conformance-vectors.json)
check specific inputs. Run the following from the repository root.

```sh
cargo test --release --locked --offline -p prism-isa
cargo test --release --locked --offline -p prism-archive --test kdf_compat
```

- **Argon2id** — RFC 9106 §5.3 and the Prism archive key fixture. The
  [compatibility tests](crates/prism-archive/tests/kdf_compat.rs) cover
  legacy PBKDF2 reads, new encrypted archives and altered headers.
- **ChaCha20 block function** — RFC 8439 §2.3.2 vector (key `00..1f`, counter 1,
  nonce `00000009…4a…`): **pass**.
- **Poly1305** — RFC 8439 §2.5.2 vector plus 0/1/15/16/17-byte edge lengths
  differentially checked against a reference implementation: **pass**.
- **ChaCha20-Poly1305 AEAD construction** — RFC 8439 Appendix A.5 vector #1 through the
  `aead_seal_with_nonce`/`aead_open_with_nonce` entry points (counter-0 block as
  one-time key, counter-1 encryption, AAD/ciphertext zero-padding to 16 bytes,
  `u64_le` length encoding): **pass**. Tag comparison OR-accumulates all 16 bytes
  before rejecting.
- **PBKDF2-HMAC-SHA256** — published `password`/`salt` vectors at c = 1, 2, 4096
  (via the generalized `pbkdf2_hmac_sha256_salt`) and 16-byte-salt vectors c = 1, 2
  through the archive-facing wrapper: **pass**.
- **HMAC-SHA256** — RFC 4231 cases 1 and 6 (including the >64-byte key path): **pass**.
- **SHA-256** — empty/`abc`/56-byte padding-boundary/1,000,000×`a` vectors plus
  split-update streaming equality: **pass**.
- **CRC32 (IEEE) and Adler-32** — standard check values (`123456789`, `Wikipedia`),
  CRC chaining via `crc32_update`: **pass**.

The cryptographic implementations are maintained in this repository.
Passing these cases establishes agreement on the tested inputs. It cannot
establish correctness on every input, constant-time execution on all
targets or safety of the complete archive implementation.

## Findings and compatibility history

### C-1 · Critical · Deterministic salt fixed in v1.1.0

The v1.0.0 packer derived the salt from predictable path information.
Repeated archive creation with the same passphrase and seed could reuse
a key and nonce across archives, compromising confidentiality and
authenticity. Repack affected data from a trusted copy using the current
writer. Repacking does not undo exposure of earlier copies.

The [packer](crates/prism-archive/src/lib.rs) now requests a fresh 16-byte
salt for each encrypted archive. `generate_random_salt` tries `/dev/urandom`
and then `/dev/random`, returning an error if both fail. Readers take the salt
from header bytes 8 through 23. See the [packing regression tests](crates/prism-archive/tests/w3_pack.rs).

### M-1 · Medium · Fixed PBKDF2 cost in legacy archives

Encrypted archives without flag `0x08` use PBKDF2-HMAC-SHA256 with 32,768
iterations. The archive contains no configurable PBKDF2 cost. Readers
must retain that value for compatibility. Opening an old archive leaves
its protection unchanged.

[Format 1.2](SPEC.md) addresses key derivation for new encrypted archives
with Argon2id. The writer sets flags `0x01` and `0x08` and records the cost
in the 36-byte header. Its defaults are 64 MiB, three passes and four
lanes. Earlier readers may reject these archives. To migrate, repack with
the current writer and verify the restored files. The broader
[v2 proposal](docs/V2-SPEC.md) for separate subkeys and authentication
of the full header remains a draft.

### M-2 · Medium · Reserved index frame ID guarded

Frame ID `0xFFFF_FFFF` belongs to the index. The archive writer calls
`check_cluster_id_available` before assigning a cluster ID. The ISA also
exposes `PZM_INDEX_FRAME_ID` and `validate_cluster_frame_id` for this rule.

### ISA regression coverage

Each item is backed by unit tests in `crates/prism-isa/src/lib.rs`:

- **Non-canonical / overflowing varints rejected.** `read_varint` rejects overlong
  LEB128 (`0` as `[0x80,0x00]`) and bits beyond bit 63 (`CorruptStream`).
- **Panic on crafted `param_len` prevented.** `DagRecipe::decode_with_limits` uses
  `checked_add` and checks `max_recipe_bytes` before allocating/copying `params`.
- **`u32` truncation of length fields rejected.** `out_len`/raw-slice offset/len
  are parsed via `read_varint_u32_bounded`; node/input counts are compared as `u64`
  before casting and capped against remaining buffer bytes on initial allocation.
- **Opcode parameter and arity checks.**
  `DagRecipe::verify_with_limits` checks parameter lengths, arities and
  value domains matching `prism-vm` (`Transpose` stride ≥ 1, `Delta` word ∈
  `{1,2,4,8}` and stride ≥ 1, `FloatPlane` width ∈ `{4,8}`, `ZigZag` word ∈
  `{1,2,4,8}`, `XorPrev` stride ∈ `1..=64`, `Bitpack` bits ∈ `{1,2,4}`, `YCoCgR`
  channels ∈ `{3,4}`, `ContextRans` mode ∈ `0..=2`, `Paeth2D` bpp ≥ 1 / stride ≥ 1 /
  emit_prefix ∈ `{0,1}`, `DctSpatial` dims ≥ 1 and checked `bw * bh * 128 == out_len`,
  `FieldLz` mode 0/1/2 consistency and mode-2 `ctx_mode` ∈ `0..=2`, non-empty
  `SplitJoin`).
- **Resource-bounded decoding API (`DecodeLimits`).** `prism-isa` exports
  `DecodeLimits` (`default()` matching 128 MiB / 64 nodes / 8 inputs plus recipe,
  varint, index, file-count and path caps, plus `strict_untrusted()`),
  `DagRecipe::decode_with_limits`, and `DagRecipe::verify_with_limits`. Existing
  `decode` and `verify` methods use the default limits.
- **Explicit v1 header validation helpers.** `prism-isa` exports
  `PZM_FLAG_EXT_FS_METADATA` (`0x04`), `PZM_FLAG_KDF_ARGON2ID` (`0x08`),
  `PZM_KNOWN_FLAGS` (`0x0F`),
  `PZM_AAD_CLUSTER`, `PZM_AAD_INDEX`, `PZM_PARITY_MAGIC`, `HeaderV1`,
  `validate_flags(u32)`, and `parse_header_v1(&[u8]) -> Result<HeaderV1, IsaError>`.
- **PZS v7 adversarial & real-data hardening.** [`crates/prism-lzx/tests/v7_adversarial.rs`](crates/prism-lzx/tests/v7_adversarial.rs) runs `#![forbid(unsafe_code)]` bit-flip, full truncation, trailing-byte, varint/length/recursion-bomb (`INNER_BWT_FLAG = 0x80` on non-WASM modes), differential SIMD-vs-portable CRC32C, cross-version v3–v7 isolation, and 50,000-iteration deterministic mutation fuzzing (covering Phase 9 `RIFX`/`FLLR`/periodic `i32` WAV, `MODE_PFM`, OS/2 4-bit BMP, synthetic `safetensors` `PACK_PAL`/`HUFF8`, `DFast2` mixed copy; Phase 10 `SEQ_CMD_SPLIT3 = 5`, `SEQ_CMD_SPLIT = 4`, `lmode = 7` `huff1`, `CHUNK_ZERO_STRIP = 0x80` + illegal padding-bit rejection, `MODE_BMP_IDX = 12`, and `bcj::inverse_in_place` `1/2/4` vs `3/5` rejection; and Phase 11 `MODE_PIX_CACHE = 13`, `COL_NULLABLE = 9` / `COL_SPLIT = 10` + nested-wrapper rejection, `BwtCm v5 | v6` `4 MiB` / `8 MiB` ceiling enforcement, coprime stride `127` cross-block repeat, and 8-bit WAV bailout; and Phase 12 `BUG-008` `4 MiB` period-2 `L8/L9/L10` regression `< 2 s`, `FMT_FITS_BE = 0x8C` + `0`-span/width/overlap/trailing rejections, baseline 8-bit TIFF + compressed/tiled/noisy-SAR rejections, and `min_gain` Raw bypass). Real-data decoder bugs caught by `holdout-v2` (`table_v2` `EqMask` dispatch on `owid_co2_data.csv`, fixed `effd225`) and cross-arch CI (`records` `CopyPrev -> Raw` double-advance on `usgs_eq_2025_01.csv`, fixed `f188785`) are covered by regression tests in [`crates/prism-lzx/tests/v7_structured.rs`](crates/prism-lzx/tests/v7_structured.rs).
- **Prism Vault `PVAE\x01` AEAD & `DeferredFlush` (`crates/prism-vault/src/crypto.rs`, `metadata_v3.rs`).** Reuses `prism_isa::crypto` pure-safe RFC 8439 ChaCha20-Poly1305 with fresh 96-bit `/dev/urandom` nonces (fails closed), full 28-byte header + per-object AAD (`PV-PACK-V1\0||pack_id`, `PV-MAN-V1\0||snapshot_id`), `vault.keymeta` (`PVKM\x01\0\0\0`, reserved zeros, CRC32C, constant-time 32-byte tag check) verified **before** WAL replay, in-memory pack verification + sealing before `commit.wal`, and refusal to attach encryption to an existing non-empty unencrypted vault (`tests/vault_phase9.rs`). On the CLI, `--key-file` expects a raw 32-byte or 64-hex-character key (no passphrase prompt/KDF yet) and **requires `--v7` or `--ultra`** (`LegacyPzm` rejects encryption). **Plaintext metadata remaining on disk even with `--key-file`:** `index/stat_cache.{bin,wal}` (relative filenames, stats, SHA-256s), `index/chunks.{idx,wal}` (chunk SHA-256s, pack IDs, and relative filenames for single-chunk raw files), `index/sim.idx`, `commit.wal` framing & `index_entries` (`entry_path`), `pins.manifest` (snapshot IDs + `--reason` text), `HEAD`, `cdc.conf`, and `vault.keymeta` (salt + tag + CRC32C). `PrismDrive` (`hot/` files and `meta/{state.bin,ops.wal}`) is unencrypted, and `prism vault export` (`Vault::export_pzm`) writes an **unencrypted** `.pzm` archive (`passphrase: None`). `DurabilityMode::DeferredFlush` (`--deferred-flush`) is strictly opt-in and **NOT crash-durable until `VaultSession::flush()` / `Vault::flush()` / `prism vault flush`** executes a single hardware `F_FULLFSYNC` barrier (`FullFsync` remains default). **Prism Vault Search `PVAE\x01` encryption (Phase 11A):** on keyed Vaults, `.prism/search/` artifacts are sealed with RFC 8439 ChaCha20-Poly1305 using domain-separated AADs: `index.pvsi` (`b"PS-VSI-V1\0"`), `index.wal` framed with `PVSE\x01\0\0\0` (`b"PS-VSL-V1\0" || wal_seq_le`), and `fm_chunks.psfs` (`b"PS-FM-V1\0" || chunk_sha256`). Missing/wrong keys or tampered `index.pvsi` / `fm_chunks.psfs` fail loudly with `KeyError` / `Integrity` (auto-rebuild triggers strictly on `CorruptIndex`). Note: in `replay_wal`, an auth failure after `>= 1` valid prior WAL record is treated as a torn trailing record on this derived WAL anchored to Vault `HEAD` (whereas an auth failure on the very first record fails loudly as `KeyError`). `VaultKey` uses constant-time `PartialEq`, redacted `Debug`, and safe-Rust best-effort `Drop` zeroization.
- **Deterministic mutation fuzzing & conformance vectors.** A seeded 50,000-iteration
  mutation test exercises `DagRecipe::decode_with_limits`, `verify_with_limits`, and
  `parse_header_v1` with zero panics. `docs/conformance-vectors.json` is verified
  byte-for-byte against the live `prism-isa` implementation in `cargo test`.
- **Known limitation:** `PZS\x07`'s CRC32C footer covers decoded plaintext bytes only; flipping the header `wlog` byte within `10..=27` (or advisory `DENSE_HINT` flag `0x10`) is not rejected if decoding still yields exact plaintext. Also `cargo-fuzz` / nightly libFuzzer is not installed locally (stable `1.100.0` only).

## Limits of verification

The mutation suite samples malformed inputs. Coverage does not guarantee
panic freedom, memory safety or bounded total work across all readers.
The archive frame tags bind the frame type through `PZM1-CLUSTER` and
`PZM1-INDEX`. They do not authenticate the complete header as associated
data. The implementation offers no forward secrecy, automatic key rotation
or guarantee of key erasure. Direct users of the low-level ChaCha20 API
must respect the 32-bit block counter limit.

## Key loss consequences

There is **no key recovery, escrow, or master password**. The archive key is derived
from the passphrase, salt and applicable key derivation parameters.
Forgetting the passphrase makes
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
