# Prism Architecture

Prism is organized around four complementary open-source (Apache-2.0) products sharing a pure-Rust, zero-external-crate core workspace:

| Product | Mission | Primary Crates / Paths |
| --- | --- | --- |
| **Prism Core** | Lossless general-purpose and domain-aware compression (`PZS\x07`, legacy `PZS\x01–v6`, `.pzm` archives) | [`crates/prism-lzx`](../crates/prism-lzx), [`crates/prism-isa`](../crates/prism-isa), [`crates/prism-vm`](../crates/prism-vm), [`crates/prism-lift`](../crates/prism-lift), [`crates/prism-peel`](../crates/prism-peel), [`crates/prism-archive`](../crates/prism-archive) |
| **Prism Vault** | Content-defined chunking, deduplication, snapshots, GC, and crash-safe revision history *(see `docs/VAULT.md`)* | [`crates/prism-vault`](../crates/prism-vault), [`crates/prism-cli/src/vault_cmd.rs`](../crates/prism-cli/src/vault_cmd.rs) |
| **Prism Drive** | Transparent compressed workspace & storage accounting architecture *(see `docs/PRISM-DRIVE.md`)* | `crates/prism-vault` (`drive.rs`, `inspector.rs` — Phase 8) |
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
    lzx --> cli
    vault --> cli
```

*Every crate compiles offline with `--locked` and zero crates.io dependencies in `Cargo.lock`.*

## `PZS\x07` Single-Stream Engine (`crates/prism-lzx/src/v7/`)

All 19 modules live behind explicit frame magic `b"PZS\x07"`, leaving legacy `PZS\x01–v6` decoders untouched:

| Layer | Modules | Responsibility | Unsafe Rust? |
| --- | --- | --- | --- |
| Frame & integrity | `frame.rs`, `checksum.rs` | Header/block/segment framing, `V7Encoder`/`V7Decoder` streaming (rolling `after_barrier`), hardware CRC32C (ARM64 PMULL / x86-64 PCLMUL) + portable scalar fallback | `checksum.rs` only (SIMD intrinsics) |
| Routing | `router.rs`, `mod.rs` | Content-feature extraction, automatic zero-hint routing, streaming chunk dispatch, multi-thread segment orchestration (`compress_mt` / `decompress_mt`) | None |
| General-purpose LZ | `match_finder.rs`, `fast.rs`, `dense.rs`, `entropy.rs` | 8-bit hash-tagged `DFast2` (`(tag8<<24)\|stamp24`, `DF_MAX_WIN=4 MiB`, capped `step<=16`, sparse `hl`), fast FSE/Huff LZ (`L1–L6`, `nseq==0` guard, paired `emit_lane8!`, `HUFF_FLAG_SEP_AL`, `lmode=6` byte-delta), dense optimal-parse + context-tANS (`L7–L10`) | Audited hot loops only |
| Structured, tensor & query | `table_v2.rs`, `records.rs`, `col_entropy.rs`, `numeric_vec.rs`, `tensor.rs`, `query.rs` | Typed columnar CSV/TSV (`MAX_COLUMNS=255`, L3 16-col lookback), schema-grouped JSONL/logs (all-level `MODE_LOG` bailout), lossless IEEE-754 `bf16`/`fp16`/`fp32`/`fp64`/`.safetensors`/`.npy` (`PLANE_TANS4F`, `PLANE_HUFF8`, `PLANE_PACK_PAL`, `hmd` guard), zero-full-decomp `query.rs` | None |
| Web, text & dense BWT | `bwt_cm.rs`, `grammar.rs`, `text_v2.rs` | Non-aliasing BWT + LZP + 4-way alias `rANS` / branchless `u128` MTF-0 + `BLK_LZRC` (`BT4` + `LzrcPriceCache`, `bwt_cm` v5), self-contained `MODE_UTF8_CP` + `MODE_REPAIR` grammars, HTML/XML/CSS/JS token pre-transform | None |
| Media & executables | `raster_v2.rs`, `audio.rs`, `bcj.rs` | Lossless PGM/PPM/BMP (OS/2 `dib=12`, `BI_BITFIELDS` 32-bit)/PFM (`MODE_PFM=11`, `MODE_FAST_UP`, `MODE_PNM16_FAST`), lossless `RIFF`/`RIFX` WAV PCM (`CH_HDR_RLE_FLAG`, `VER_V4_PFOR`, exact-period bailout), ARM64/x86-64/RISC-V BCJ + `MODE_WASM_V2` (`INNER_BWT_FLAG` at `L9+`) | None |

## Streaming vs File vs Archive Modes

- **`prism compress --v7` / `--ultra`:** File inputs may emit `FrameFlags::SEGMENTED` for parallel `compress_mt` and `decompress_mt` (regular files only); `stdin -> stdout` streams through `V7Encoder` / `V7Decoder` with bounded memory and rolling history.
- **`prism pack` (`.pzm`):** Full archive container with directory entries, metadata, optional Argon2id + ChaCha20-Poly1305 encryption, XOR parity stripes, and DAG recipes (`prism-isa`/`prism-vm`).
- **`prism vault`:** Content-addressed chunk store with `PV7P\x01` solid packs, `PVM3+WAL`, `PVSC\x01` stat-cache, warm `VaultSession` (`O(changed)` snapshots), and optional RFC 8439 ChaCha20-Poly1305 `PVAE\x01` encryption (see `docs/VAULT.md`).

## Verification & Safety Isolation

See [`SECURITY.md`](../SECURITY.md) for the exact per-file `unsafe` audit, [`docs/FORMAT-SPEC.md`](FORMAT-SPEC.md) for the wire format, and [`crates/prism-lzx/tests/v7_adversarial.rs`](../crates/prism-lzx/tests/v7_adversarial.rs) for automated bit-flip, truncation, bomb, differential CRC32C, cross-version isolation, and 50k mutation fuzz tests.
