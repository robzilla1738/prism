# Prism Architecture

Prism is a pure-Rust, zero-external-crate (Apache-2.0) **public source preview**. Current primary focus is **Prism Archive (`.pzm`)**; the workspace also contains five complementary modules/research tracks (**Living Weights** MLX/Metal research is **suspended on separate branches** — see [`docs/RESEARCH-INDEX.md`](RESEARCH-INDEX.md)):

| Product | Mission | Primary Crates / Paths |
| --- | --- | --- |
| **Prism Core** | Lossless general-purpose and domain-aware compression (`PZS\x07`, legacy `PZS\x01–v6`, `.pzm` archives) | [`crates/prism-lzx`](../crates/prism-lzx), [`crates/prism-isa`](../crates/prism-isa), [`crates/prism-vm`](../crates/prism-vm), [`crates/prism-lift`](../crates/prism-lift), [`crates/prism-peel`](../crates/prism-peel), [`crates/prism-archive`](../crates/prism-archive) |
| **Prism Vault** | Content-defined chunking, deduplication, snapshots, GC, and crash-safe revision history *(see `docs/VAULT.md`)* | [`crates/prism-vault`](../crates/prism-vault) (`PV7P\x01`/`PV7P\x02`, `PV7I\x01`, `PVM3+WAL`, `PVAE\x01`), [`crates/prism-cli/src/vault_cmd.rs`](../crates/prism-cli/src/vault_cmd.rs) |
| **Prism Drive** | Transparent compressed workspace & storage accounting architecture *(see `docs/PRISM-DRIVE.md`)* | `crates/prism-vault` (`drive.rs`, `inspector.rs` — Phase 8) |
| **Prism Search** | Lossless natively searchable archives & vaults: `PSFM\x01` FM-index, `PSGS\x01` Re-Pair grammar search, compressed-column SQL compute, `PSDC\x01` universal docs, `PSRI\x01` local retrieval, `PVSI\x01`/`PVSL\x01`/`PVSE\x01` Vault search *(see `docs/PRISM-SEARCH.md`)* | [`crates/prism-search`](../crates/prism-search), [`crates/prism-cli/src/search_cmd.rs`](../crates/prism-cli/src/search_cmd.rs) (`prism search` — `#![forbid(unsafe_code)]`, zero external crates) |
| **Prism Research** | Autonomous MDL gap analysis, hypothesis testing, and overfitting-filtered discovery | `lab/prism_research/` (Phase 8) |

Additional ecosystem interfaces: [`crates/prism-cli`](../crates/prism-cli) (`prism` binary), [`crates/prism-ffi`](../crates/prism-ffi) (C ABI), [`crates/prism-wasm`](../crates/prism-wasm) (WebAssembly archive reader), and [`web/`](../web) (JS reference decoder).

## Workspace Dependency Graph (Zero External Crates)

```mermaid
flowchart LR
    isa["prism-isa\n(DAG IR, crypto, limits)"]
    vm["prism-vm\n(pure executor, rANS, LZ, DCT)"]
    lift["prism-lift\n(structured transforms)"]
    peel["prism-peel\n(PDF/ZIP/gzip/JPEG/tar peel)"]
    arch["prism-archive\n(.pzm container + PZS v1)"]
    lzx["prism-lzx\n(PZS v3–v6 + PZS v7 engine)"]
    vault["prism-vault\n(CDC, PV7P, stat-cache)"]
    search["prism-search\n(PSFM, PSGS, compute, PVSI)"]
    cli["prism-cli\n(prism binary)"]
    ffi["prism-ffi\n(C ABI)"]
    wasm["prism-wasm\n(WASM reader)"]

    isa --> vm --> arch
    lift --> arch
    peel --> arch
    arch --> cli
    arch --> ffi
    arch --> wasm
    arch --> vault
    lzx --> vault
    lzx --> search
    vault --> search
    lzx --> cli
    vault --> cli
    search --> cli
```

*Every crate compiles offline with `--locked` and zero crates.io dependencies in `Cargo.lock`.*

## `PZS\x07` Single-Stream Engine (`crates/prism-lzx/src/v7/`)

All 19 modules live behind explicit frame magic `b"PZS\x07"`, leaving legacy `PZS\x01–v6` decoders untouched:

| Layer | Modules | Responsibility | Unsafe Rust? |
| --- | --- | --- | --- |
| Frame & integrity | `frame.rs`, `checksum.rs` | Header/block/segment framing, lazy thread-local `LazyDecoders` pool (`reset_state()` on acquire), `V7Encoder`/`V7Decoder` streaming (rolling `after_barrier`), hardware CRC32C (ARM64 PMULL / x86-64 PCLMUL) + portable scalar fallback | `checksum.rs` only (SIMD intrinsics) |
| Routing | `router.rs`, `mod.rs` | Content-feature extraction (stamped `SPARSE_PROBE_TAB`), automatic zero-hint routing (`L9+` `TableV2` vs `bwt_cm` `14.3%` compete gate), streaming chunk dispatch, multi-thread segment orchestration (`compress_mt` / `decompress_mt`) | None |
| General-purpose LZ | `match_finder.rs`, `fast.rs`, `dense.rs`, `entropy.rs` | 8-bit hash-tagged `DFast2` (`(tag8<<24)\|stamp24`, `DF_MAX_WIN=4 MiB`, capped `step<=16`, coprime stride `127` skip, `p5` check), pooled `FastScratch` + literal-only `min_gain` (`raw_len/128`), bounded `CompactBt4`/`head3` (`bt_limit`/`h3_lim`/`jump_to` fixing BUG-008) + deduped ring `dp_pass` (`L7–L10`) | Audited hot loops only |
| Structured, tensor & query | `table_v2.rs`, `records.rs`, `col_entropy.rs`, `numeric_vec.rs`, `tensor.rs`, `query.rs` | Typed columnar CSV/TSV (`MAX_COLUMNS=255`, split-cell sample pre-check), schema-grouped JSONL/logs (`COL_NULLABLE=9`, `COL_SPLIT=10`, single-pass `try_match_schema_at`), lossless IEEE-754 / `FMT_FITS_BE=0x8C` / `.safetensors` (`PLANE_TANS4F`, branchless `encode_huff8`, `PLANE_PACK_PAL`, `CHUNK_ZERO_STRIP=0x80`, zero-copy `decode_plane_view`, container magic exclusions), zero-full-decomp `query.rs` | None |
| Web, text & dense BWT | `bwt_cm.rs`, `grammar.rs`, `text_v2.rs` | Non-aliasing BWT + LZP + `fin_lane!` 4-way alias `rANS` / branchless `u128` MTF-0 + `BLK_LZRC` (`256 KiB` gate, `L9` `>=65%` bailout, `bwt_cm` v5 \| v6 w/ `8 MiB` `BLK_LZRC` cap), branch-minimal `slot_u64` `repair_inverse`, `MODE_UTF8_CP` + `MODE_REPAIR` grammars, HTML/XML/CSS/JS token pre-transform | None |
| Media & executables | `raster_v2.rs`, `audio.rs`, `bcj.rs` | Lossless PGM/PPM/BMP/PFM/TGA (`MODE_PIX_CACHE=13`, `MODE_BMP_IDX=12`)/baseline uncompressed 8-bit single-IFD TIFF (anti-SAR guard), lossless `RIFF`/`RIFX` WAV PCM (`bytes_per_sample>=2`), ARM64/x86-64/RISC-V BCJ (`inverse_in_place` modes `1/2/4`) + fast-LEB128 `MODE_WASM_V2` (`INNER_BWT_FLAG` at `L9+`) | None |

## Streaming vs File vs Archive Modes

- **`prism compress --v7` / `--ultra`:** File inputs may emit `FrameFlags::SEGMENTED` for parallel `compress_mt` and `decompress_mt` (regular files only); `stdin -> stdout` streams through `V7Encoder` / `V7Decoder` with bounded memory and rolling history.
- **`prism pack` (`.pzm`):** Full archive container with directory entries, metadata, optional Argon2id + ChaCha20-Poly1305 encryption, XOR parity stripes, and DAG recipes (`prism-isa`/`prism-vm`).
- **`prism vault`:** Content-addressed chunk store with `PV7P\x01`/`PV7P\x02` solid packs, `PV7I\x01` chunk index, `PVM3+WAL`, `PVSC\x01`/`PVSC\x02` stat-cache, warm `VaultSession` (`O(changed)` snapshots), optional `DurabilityMode::DeferredFlush` + batched `flush()`, and optional RFC 8439 ChaCha20-Poly1305 `PVAE\x01` encryption for packs/manifests/search sidecars (requires `--v7`/`--ultra`; auxiliary metadata, `PrismDrive` hot tier, and `vault export` `.pzm` output remain unencrypted — see [`docs/VAULT.md`](VAULT.md) and [`SECURITY.md`](../SECURITY.md)).
- **`prism search`:** CLI frontend (`search_cmd.rs`) for `prism-search` (`index`, `count`, `locate`, `vault`, `compute`, `doc`; `PSFM\x01` flat-cached SWAR FM-index, `PSGS\x01` Re-Pair grammar search, zero-materialization `hash_join_agg` + compressed-column compute, `PSDC\x01` document containers, `PSRI\x01` local retrieval, and `PVSI\x01`/`PVSL\x01`/`PVSE\x01` `PVAE`-encrypted deduplicated Vault search w/ `VaultSearchSession::sync_changed_at`; see `docs/PRISM-SEARCH.md`).

## Verification & Safety Isolation

See [`SECURITY.md`](../SECURITY.md) for the exact per-file `unsafe` audit, [`docs/FORMAT-SPEC.md`](FORMAT-SPEC.md) for the wire format, and [`crates/prism-lzx/tests/v7_adversarial.rs`](../crates/prism-lzx/tests/v7_adversarial.rs) for automated bit-flip, truncation, bomb, differential CRC32C, cross-version isolation, and 50k mutation fuzz tests.
