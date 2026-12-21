# Prism Format Specifications Index & `PZS\x07` Wire Format

This document is the single entry point for all Prism binary formats. Compatibility across software versions is explicit: each format carries its own magic and version byte, and decoders reject unknown versions and reserved flags cleanly.

## Format Family Index

| Format | Magic / Spec | Checksum / Auth | Status |
| --- | --- | --- | --- |
| `.pzm` Archive v1 / v1.2 | [`SPEC.md`](../SPEC.md), [`docs/conformance-vectors.json`](conformance-vectors.json) | SHA-256 per file; optional Argon2id (1.2) / PBKDF2 (legacy) + ChaCha20-Poly1305 | Preview |
| `.pzm` Archive v2 draft | [`docs/V2-SPEC.md`](V2-SPEC.md), [`docs/SPEC-APPENDIX.md`](SPEC-APPENDIX.md) | Separate subkeys + full header AAD | Draft proposal |
| `PZS\x01` default stream | [`docs/STREAMS.md`](STREAMS.md) | CRC32 (IEEE) | Preview |
| `PZS\x03–v6` legacy frames | [`crates/prism-lzx/src/`](../crates/prism-lzx/src) (`lib`, `text`, `table`, `raster`) | None (verify externally) | Experimental / legacy |
| **`PZS\x07` unified stream** | This document + [`crates/prism-lzx/src/v7/frame.rs`](../crates/prism-lzx/src/v7/frame.rs) | Optional CRC32C footer (`HAS_CHECKSUM`, default ON) | Active development (separate from `.pzm`) |
| `PV7P\x01` / `PV7P\x02` / `PV7I\x01` / `PVSC\x01–02` / `PVM3\x01` / `PV3Z\x01` / `PVCJ\x01` / `PVAE\x01` / `PVKM\x01` Vault | [`docs/VAULT.md`](VAULT.md), [`crates/prism-vault/src/v7_pack.rs`](../crates/prism-vault/src/v7_pack.rs), `metadata_v3.rs`, `crypto.rs` | CRC32C + optional RFC 8439 ChaCha20-Poly1305 on packs/manifests (`.prism/search/` sealed separately); auxiliary metadata unencrypted ([`SECURITY.md`](../SECURITY.md)) | Source preview |
| `PSFM\x01` / `PSGS\x01` / `PSDC\x01` / `PSRI\x01` / `PVSI\x01` / `PVSL\x01` / `PVSE\x01` Search | [`docs/PRISM-SEARCH.md`](PRISM-SEARCH.md), [`crates/prism-search/src/`](../crates/prism-search/src) | CRC32C + SHA-256; Vault Search sealed with `PVAE\x01` when Vault is keyed | Source preview |

## `PZS\x07` Frame Layout

Source of truth: [`crates/prism-lzx/src/v7/frame.rs`](../crates/prism-lzx/src/v7/frame.rs). All integers are little-endian; `varint` is canonical unsigned LEB128 (`read_varint` rejects overlong encodings and overflow beyond `u64`).

```text
frame := "PZS\x07"  flags:u8  wlog:u8  [content_size:varint]  payload  [crc32c:u32_le]

Unsegmented payload (flags & SEGMENTED == 0):
  payload := block*                 ; terminates on block with last == 1
  block   := hdr:varint  body[csize]
  hdr     := (csize << 5) | (last << 4) | transform_id

Segmented payload (flags & SEGMENTED != 0):
  payload := seg_count:varint  (seg_raw:varint  seg_csize:varint)*  seg_bytes*
```

*Note: `frame.rs:25` carries a stale comment saying `SEGMENTED` is reserved; it is active and used by `compress_mt` / `decompress_mt` (enforcing `1 <= seg_count <= MAX_SEGMENTS` = `65,536`).*

### Header Fields

- **`magic`:** `b"PZS\x07"` (`50 5A 53 07`).
- **`flags` (`u8`):**
  - `0x01` (`HAS_CONTENT_SIZE`): `content_size:varint` follows `wlog`.
  - `0x02` (`HAS_CHECKSUM`): trailing `crc32c:u32_le` covers all decoded plaintext bytes (Castagnoli polynomial; header `wlog` and advisory `DENSE_HINT` are **not** covered by this CRC).
  - `0x04` (`SEGMENTED`): independent parallel segment table precedes segment payloads.
  - `0x10` (`DENSE_HINT`): advisory encoder hint (ignored by decoders for correctness).
  - Bits `0x08`, `0x20`, `0x40`, `0x80`: reserved, MUST be `0` (decoders reject).
- **`wlog` (`u8`):** LZ sliding window exponent, `MIN_WLOG = 10` (1 KiB) through `MAX_WLOG = 27` (128 MiB). Values outside `10..=27` are rejected.

### `TransformId` (4-bit block tag)

| ID | Variant | Body Encoding | Shared Window? |
| ---: | --- | --- | --- |
| `0` | `Raw` | Uncompressed literal bytes of length `csize` | No |
| `1` | `LzFast` | `raw_len:varint` + fast LZ + FSE/Huffman payload (`HUFF_FLAG_SEP_AL`, `lmode=6` byte-delta, `lmode=7` 1-stream canonical Huffman `huff1`, `SEQ_CMD_SPLIT=4` 16 B nibble / `SEQ_CMD_SPLIT3=5` 12 B 3-bit factored `ll_class × ml_class` tables with `6` = sole 0-bit sentinel) | Yes |
| `2` | `LzDense` | `raw_len:varint` + optimal-parse LZ + context-tANS payload | Yes |
| `3` | `TableV2` | `raw_len:varint` + standalone typed columnar CSV/TSV payload (`MAX_COLUMNS=255`) | No |
| `4` | `Records` | `raw_len:varint` + standalone schema-grouped JSONL/log payload (incl. non-nested `COL_NULLABLE=9` sentinel mask + inner column and `COL_SPLIT=10` alternating digit/non-digit sub-columns `2..=16`) | No |
| `5` | `NumericVec` | `raw_len:varint` + standalone IEEE float/int array / ALP / `FMT_FITS_BE = 0x8C` (2880B FITS HDU verbatim + BE byte-plane split, `n_spans 1..=1024`, non-overlapping `w ∈ {2,4,8}`) / `FMT_TENSOR = 0x90` (`PTN\x01`: `PLANE_TANS4F=3`, `PLANE_HUFF8=4`, `PLANE_PACK_PAL=5`, `CHUNK_ZERO_STRIP=0x80` FP32/FP64 exact-zero bitmask prefix) payload (excludes `SQLite format 3\0`, `PAR1..PAR1`, `II*\0`/`MM\0*`, `\x89HDF\r\n\x1a\n`) | No |
| `6` | `RasterV2` | `raw_len:varint` + standalone PGM/PPM/BMP (incl. OS/2 `dib=12`, `BI_BITFIELDS` 32-bit)/PFM/TGA/baseline uncompressed 8-bit single-IFD TIFF (`MODE_FAST_UP=9`, `MODE_PNM16_FAST=10`, `MODE_PFM=11` `submode=0|1`, `MODE_BMP_IDX=12` 8-bit palette + PackBits zero-RLE + 4× residual guard, `MODE_PIX_CACHE=13` 3/4-ch 64-slot pixel cache + row/left runs; TIFF rejects compressed/tiled/multi-IFD/noisy-SAR) | No |
| `7` | `Audio` | `raw_len:varint` + standalone `RIFF`/`RIFX` PCM WAV (`bytes_per_sample >= 2`; 8-bit PCM bails out; `VER_V4_PFOR=0x40` L3 + LPC dense; `CH_HDR_RLE_FLAG=0x80` header/trailer zero-RLE) | No |
| `8` | `BcjLz` | `mode:u8` (`MODE_WASM_V2=5` at `L6+`; `INNER_BWT_FLAG=0x80` enables non-recursive `bwt_cm` inner stream on `mode==5` at `L9+`) + `meta_len:varint` + `meta` + inner payload | Inner only |
| `9` | `TextV2Lz` | `mode:u8` + `meta_len:varint` + `meta` + inner LZ block (`INNER_BWT_FLAG` rejected) | Inner only |
| `10` | `BwtCm` | `raw_len:varint` + `bwt_cm` **v5 \| v6** payload (`WRAP_UTF8_CP`/`WRAP_REPAIR`, `BLK_LZRC=4` via BT4 + `LzrcPriceCache`, 4-way alias `rANS`/`EMA16`; v6 raises `BLK_LZRC` block cap strictly to `MAX_LZRC_BLOCK_SIZE = 8 MiB` while keeping all v5 blocks and v6 non-LZRC blocks capped at `4 MiB`; rejects v1–v4) | No |
| `15` | `Rle` | `raw_len:varint` + `byte:u8` | No |
| `11..=14` | — | Unknown; decoders reject | — |

### Resource Bounds & Hardening

- `FAST_BLOCK_MAX`: `256 KiB` default streaming fast block ceiling.
- `BLOCK_RAW_MAX`: `16 MiB` maximum decoded bytes per single compressed block.
- `RAW_BLOCK_MAX`: `4 MiB` raw-store streaming block ceiling.
- `DEFAULT_MAX_OUTPUT`: `1 GiB` convenience cap (`decompress_limited` and `V7Decoder::new_limited` accept caller-specified caps).
- `MAX_SEGMENTS`: `65,536` maximum segments per `SEGMENTED` frame.
- Trailing bytes after the end of a frame (or after CRC32C) are rejected by both slice (`decompress`) and streaming (`V7Decoder::ensure_eof`) decoders.
- Wrapper tags (`BcjLz`, `TextV2Lz`) accept only non-recursive inner LZ block types via `decompress_inner_lz`, plus non-recursive `bwt_cm::decompress` strictly when `tid == BcjLz && mode == (0x80 | 5)` with `t_len <= inner_cap`.
- `table_v2` rejects chained `EqMask`/`Map` references (`"chained eq_mask/map reference rejected"`); `records` copies `CopyPrev` from `row_ranges` with monotonic bounds checks (rejecting direct re-dispatch with `"copy_prev dispatch"`) and rejects nested `COL_NULLABLE`/`COL_SPLIT` wrappers (`allow_wrap = false`).
- `bwt_cm` v5 caps every block at `4 MiB`; v6 permits up to `8 MiB` strictly when `kind == BLK_LZRC` (`4 MiB` for `BLK_RAW`/`BLK_RLE`/`BLK_BWT_EMA`/`BLK_BWT_RANS`).

### Compatibility & Determinism Rules

1. Every `PZS\x07` frame is self-contained with zero external dictionaries or side channels.
2. Compressed output bytes are deterministic across CPU architectures (verified bit-exact on **310/310** strict `out_bytes` `v7:*` file×codec pairs across AMD EPYC 9V74 and ARM Neoverse-N2 in `bench_v7.yml` run [`50712410950`](https://github.com/robzilla1738/prism/actions/runs/50712410950) at `phase12-checkpoint`, previously AMD EPYC 9V45 / Intel Xeon 6975P-C / Neoverse-N2 in [`50704244020`](https://github.com/robzilla1738/prism/actions/runs/50704244020) at `phase11-checkpoint`, AMD EPYC 7763 / 9V74 / Neoverse-V3 in [`50697467895`](https://github.com/robzilla1738/prism/actions/runs/50697467895) at `phase10-checkpoint`, and Intel Xeon Platinum 8573C / 6975P-C / Neoverse-N2 in [`50691468399`](https://github.com/robzilla1738/prism/actions/runs/50691468399) at `phase9-checkpoint`).
3. New incompatible wire versions must bump the magic byte or submodule version tag while preserving decode support for previously frozen formats.
4. `PZS\x07` frames provide integrity checking (CRC32C) only — **no encryption or sender authentication**.

## Prism Vault Pack & Index Formats (Phase 12A)

- **`PV7P\x02\0\0\0` (lazy-segment `V7Ultra` solid pack):** Used when `inputs.len() >= 2 && data_len > 256 KiB` under `PackCodec::V7Ultra`. Encodes a `PZS\x07` L3 directory plus 4 semantic-bucket `PZS\x07` L9 segment frames (`deltas`, `docs`, `code+data`, `other`), enabling lazy single-segment extraction (`extract_by_index`) while `verify_all_hashes` validates every segment and SHA-256. Decoders strictly enforce `raw_sum == total_raw_len`, contiguous non-overlapping segment frames with zero trailing bytes, `safe_rel_path`, `seg_idx < seg_count`, contiguous entry packing per segment, and unique paths; `PV7P\x01\0\0\0` stays 100% readable, and `PVAE\x01\0\0\0` wraps the entire pack unchanged.
- **`PV7I\x01\0\0\0` (fast `index/chunks.idx` wrapper):** Wraps `PVCI\x01\0\0\0` as `[PV7I\x01\0\0\0][raw_len:u64 LE][PZS\x07 L3 frame]` (enforcing `raw_len <= MAX_UNWRAPPED_BYTES` and exact decoded length). Readers retain backward compatibility with legacy `PVZ\x01` and raw `PVCI\x01\0\0\0`.
