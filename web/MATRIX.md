# Prism cross-implementation differential matrix (Rust ↔ JS ↔ WASM)

The matrix covers `.pzm` archive readers. Its 12 cells compare the Rust CLI
with the JavaScript decoder at levels 1, 6 and 9, each with four combinations
of encryption and parity. WASM is a separate set of checks on unencrypted
fixtures. It shares the Rust decoder. The JavaScript implementation is
separate. See [contributing](../CONTRIBUTING.md) for the full Linux checks.

[Decoder tests](test_decoder.mjs) also cover format 1.2 `DctAdaptive`,
`Spliced` and Argon2id archives using the CLI and JavaScript. The
[WASM reader](../crates/prism-wasm/src/lib.rs) rejects encrypted archives
and its formula prevalidation accepts tags 0–7, excluding `Spliced` (8).
This suite covers neither [PZS streams](../docs/STREAMS.md) nor Vault.

## How to run

Run from the repository root with Node, Cargo and the WASM target installed.
The explicit paths require both the CLI and WASM binary.

```bash
export CARGO_TARGET_DIR="$PWD/target"
cargo build --release --locked --offline -p prism-cli
cargo build --release --locked --offline -p prism-wasm --target wasm32-unknown-unknown
cargo test --release --locked --offline -p prism-wasm

export PRISM_BIN="$CARGO_TARGET_DIR/release/prism"
export PRISM_WASM="$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/prism_wasm.wasm"
node web/test_decoder.mjs
MATRIX_WASM=1 node web/test_matrix.mjs
```

For a full run check both scripts’ exit status, zero failures in each
`RESULT` line and this matrix summary.

```text
MATRIX_RESULT cells=12 passed=12 failed=0 salt_regression=pass wasm=pass
```

The decoder script can skip CLI coverage if the binary is missing.
The matrix requires a usable CLI and fails on a missing explicit WASM
path. Without an explicit path, WASM can be skipped. `--no-wasm` or
`MATRIX_WASM=0` requests a partial run. Use `--keep` to retain the matrix
fixtures. The [verification script](../lab/verify.sh) checks both binaries
and enables the WASM leg.

## Local verification on 2026-12-20

With Node 26.15.0 on Apple silicon and Rust 1.99.0 for the WASM build,
the decoder suite passed 81 checks and the matrix passed 148, including
12 of 12 Rust/JS cells, the salt regression and the WASM leg. All nine
native `prism-wasm` tests passed. These are correctness checks. Their
runtime and binary size depend on the build and environment.

## Historical Wave 1 results

_Recorded: 2026-12-18 (America/Chicago) · branch `cursor/wave1-decoder-sdk-wasm-250c` · Node v22.24.0 · rustc 1.83.0_
_Harness: `web/test_matrix.mjs` (Node stdlib only) — **147 checks passed, 0 failed**_

### Measured binary & suite summary (2026-12-18)

| Suite / artifact | Result |
|---|---|
| `prism_wasm.wasm` (`wasm32-unknown-unknown`, `--release`) | **222,780 bytes**, **0 imports** |
| WASM exports | `memory`, `prism_prepare_archive`, `prism_result_ptr`, `prism_result_len`, `prism_last_status`, `prism_inspect_loaded`, `prism_extract_file`, `prism_read_range`, `prism_read_range_ex`, `prism_verify_all`, `__data_end`, `__heap_base` |
| `cargo test --release --offline -p prism-wasm` | **9 passed, 0 failed** |
| `node web/test_decoder.mjs` | **48 passed, 0 failed** |
| `node web/test_matrix.mjs` | **147 passed, 0 failed** (`cells=12 passed=12 failed=0 salt_regression=pass wasm=pass`) |

### Rust ↔ JS 12-cell matrix results (2026-12-18)

| level | mode | archive B | Rust verify+inspect+cat | JS (async) all 6 files | wrong-pw | result |
|------:|------|----------:|:-----------------------:|:----------------------:|:--------:|:------:|
| 1 | plain | 25,907 | PASS | PASS (25 ms) | – | PASS |
| 1 | encrypted | 25,987 | PASS | PASS (36 ms) | reject | PASS |
| 1 | parity | 49,563 | PASS | PASS (7 ms) | – | PASS |
| 1 | enc+parity | 49,659 | PASS | PASS (23 ms) | reject | PASS |
| 6 | plain | 12,885 | PASS | PASS (14 ms) | – | PASS |
| 6 | encrypted | 12,965 | PASS | PASS (17 ms) | reject | PASS |
| 6 | parity | 24,611 | PASS | PASS (4 ms) | – | PASS |
| 6 | enc+parity | 24,707 | PASS | PASS (14 ms) | reject | PASS |
| 9 | plain | 12,885 | PASS | PASS (3 ms) | – | PASS |
| 9 | encrypted | 12,965 | PASS | PASS (13 ms) | reject | PASS |
| 9 | parity | 24,611 | PASS | PASS (3 ms) | – | PASS |
| 9 | enc+parity | 24,707 | PASS | PASS (13 ms) | reject | PASS |

### What Wave 1 added to the matrix

1. **Header flag `0x04` (`PZM_FLAG_EXT_FS_METADATA`) across Rust ↔ JS ↔ WASM**:
   empty directory (`kind == "dir"`), symlink (`kind == "symlink"` with decoded
   `symlinkTarget`), executable mode (`0o755`), and `mtime` round-trip and match
   between `prism pack`, `PzmArchiveReader.open`, and WASM `prism_inspect_loaded`.
2. **`readRange` parity with Rust CLI `cat --range`**:
   - `DirectChunks` partial decode (`mode: "partial"`, `fullHashVerified: false`
     for sub-ranges, `true` when covering `[0, size)`).
   - Peeled/stateful fallback (`mode: "full-reconstruction"`, `fullHashVerified: true`).
   - `strict: true` rejection (`RANGE_UNSUPPORTED`).
   - EOF clamping (`start + len > size`, `start == size`) and beyond-EOF rejection.
   - WASM `prism_read_range_ex` tested for `strict=1` (`STATUS_ERR_RANGE_UNSUPPORTED = 4`),
     `strict=0` fallback (`STATUS_OK_FULL_RECONSTRUCTION = 2`), and EOF clamp
     (`STATUS_OK_PARTIAL = 1`, `prism_result_len() == 0`).
3. **Hardening & resource limits**:
   - JS configurable `limits` (`maxFileCount`, `maxPathBytes`, `maxClusterOutBytes`,
     `maxIndexBytes`, `maxNodes`, `maxInputs`, `maxRecipeBytes`, `maxTotalExtractBytes`,
     `maxVarintBytes`) tripping `LIMIT_EXCEEDED`.
   - Canonical minimal LEB128 varint rejection (overlong encodings, >64-bit overflow,
     11-byte encodings, custom `maxVarintBytes`) and acceptance of canonical `u64::MAX`.
   - Per-opcode DAG param length, arity, and domain validation (`Identity`,
     `FloatPlane`, `Bitpack`, `XorPrev`, `YCoCgR`, `Paeth2D`, `FieldLz`, `ContextRans`).
   - `isSafeRelativePath` checks rejecting traversal, absolute paths, backslashes,
     Windows drive prefixes, and NUL bytes.
   - WASM rejects oversized `prism_prepare_archive` (`ptr == 0`, status `5`),
     absurd footer `idx_raw_len` (status `5`), and overflowing `idx_offset` cleanly
     without trapping or panicking.
4. **JS SDK (`web/prism_sdk.mjs`)**:
   `openArchive`, `listEntries`, `extractFile`, `readRange`, `verifyArchive`,
   `verifyAllFiles`, `isSafeRelativePath`, `DEFAULT_LIMITS`, typed `PrismError`
   codes (`LIMIT_EXCEEDED`, `CORRUPT_ARCHIVE`, `BAD_PASSPHRASE`, `RANGE_UNSUPPORTED`,
   `ABORTED`, `UNSAFE_PATH`), and `AbortSignal` cancellation (pre-aborted and mid-loop).
5. **Offline browser extractor (`web/extractor.html`)**:
   Static check verifying local-only `./pzm_decoder.js` and `./prism_sdk.mjs`
   imports, zero external URLs / CDN links, zero `.innerHTML` usage, and valid
   inline module JavaScript syntax (`node --check`).

### Known gaps in Wave 1

- **WASM cannot open encrypted archives** (no passphrase export); encrypted
  conformance is covered by the Rust↔JS 12-cell matrix and `web/test_decoder.mjs`.
- **WASM session is single-archive and single-threaded**; hosts must copy out
  `result_buf` before the next WASM call.
- **Matrix 12-cell fixtures are Canonical-only**; the separate
  [synthetic v1.0 demo archive](../samples/README.md) exercises peeled formulas
  and legacy entries across JS↔WASM.
