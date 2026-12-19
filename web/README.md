# Prism Web Decoder, SDK & Offline Extractor

Zero-dependency JavaScript tooling and standalone WebAssembly decoder notes for
Prism `.pzm` archives in formats 1.0 to 1.2 (with flag `0x04` extended
filesystem metadata, the 1.2 `DctAdaptive` opcode `0x14`, the `Spliced`
formula used for JPEGs inside PDFs, and Argon2id passphrase keys behind header
flag `0x08`).

## Files

| File | Purpose |
|---|---|
| `web/pzm_decoder.js` | Hardened pure-JS universal `.pzm` decoder (classic script + CommonJS). Enforces canonical LEB128 varints, per-opcode DAG validation, configurable resource limits, O(1) path lookup, `readRange`, flag `0x04` metadata, `isSafeRelativePath`, XOR parity self-healing, and ChaCha20-Poly1305 AEAD. |
| `web/prism_sdk.mjs` | Zero-dependency ES module SDK wrapping `pzm_decoder.js` with JSDoc types, typed `PrismError`, and `AbortSignal` cancellation. Works in Node.js (≥ 18) and modern browsers. |
| `web/extractor.html` | Single-file, offline-capable browser archive inspector, verifier, safe previewer, and downloader. Zero external fonts, CDNs, or network requests. |
| `web/test_decoder.mjs` | Differential demo + encrypted/parity/tamper + RFC 8439 vector test suite (48 checks). |
| `web/test_matrix.mjs` | Full Rust ↔ JS ↔ WASM conformance matrix + Wave 1 hardening, range, flag `0x04`, SDK, and extractor static tests (147 checks). |
| `web/MATRIX.md` | Latest measured conformance matrix results and binary stats. |

## Usage

### ES Module SDK (`web/prism_sdk.mjs`)

Node.js:

```js
import {
  openArchive,
  listEntries,
  extractFile,
  readRange,
  verifyAllFiles,
  PrismError,
  DEFAULT_LIMITS,
  isSafeRelativePath,
} from "./web/prism_sdk.mjs";

const archive = await openArchive(bytes, {
  password: "optional-passphrase",
  limits: { ...DEFAULT_LIMITS, maxTotalExtractBytes: 64 * 1024 * 1024 },
});

const entries = listEntries(archive);
const file = extractFile(archive, entries[0].path, { rejectUnsafePath: true });
const slice = readRange(archive, entries[0].path, 0, 128, { strict: false });
const report = verifyAllFiles(archive, {
  onProgress: ({ done, total }) => console.log(`${done}/${total}`),
});
```

Browser (load `pzm_decoder.js` before importing `prism_sdk.mjs`):

```html
<script src="./pzm_decoder.js"></script>
<script type="module">
  import { openArchive, listEntries, extractFile } from "./prism_sdk.mjs";
  const archive = await openArchive(arrayBuffer, { password: "..." });
  console.log(listEntries(archive));
</script>
```

`PrismError` codes: `LIMIT_EXCEEDED`, `CORRUPT_ARCHIVE`, `BAD_PASSPHRASE`,
`RANGE_UNSUPPORTED`, `ABORTED`, `UNSAFE_PATH`.

### Low-level decoder (`web/pzm_decoder.js`)

Backward-compatible APIs:

- `await PzmArchiveReader.open(source, { password, limits })` (also accepts legacy `(source, passphrase)`).
- `new PzmArchiveReader(source, passphraseOrOptions, options)` — synchronous open (pure-JS PBKDF2 for 1.0/1.1 archives, pure-JS Argon2id for 1.2 archives).
- `reader.kdf` — `"argon2id"`, `"pbkdf2"` or `null` (unencrypted).
- `reader.hasExtMetadata` — `true` when header flag `0x04` (`PZM_FLAG_EXT_FS_METADATA`) is set.
- `reader.files` — `[{ index, path, kind, mode, mtime, symlinkTarget, safePath, size, sha256, formula, formulaLabel, touchedClusters, blastBytes }]`.
- `reader.getFileIndex(path)` — O(1) lookup map (`-1` if absent).
- `reader.extractFile(indexOrPath, cold = true)` → `{ bytes, ms, actualSha, verified }`.
- `reader.readRange(indexOrPath, start, len, { strict = false })` → `{ bytes, mode, fullHashVerified }`.
  - `Canonical` (`DirectChunks`): decodes only overlapping clusters (`mode: "partial"`).
  - Stateful / peeled formulas: falls back (`mode: "full-reconstruction"`) or throws `RANGE_UNSUPPORTED` when `strict: true`.
- Exported helpers: `DEFAULT_LIMITS`, `PZM_FLAG_ENCRYPTED`, `PZM_FLAG_PARITY`, `PZM_FLAG_EXT_FS_METADATA`, `isSafeRelativePath`, `sha256Hex`, `readVarintBig`, `decodeDagRecipe`, `verifyDagRecipe`, `pbkdf2HmacSha256`, `chacha20Block`, `poly1305Mac`, `aeadOpenFrame`.

### Offline browser extractor (`web/extractor.html`)

Open `web/extractor.html` via any local static server (e.g. `python3 -m http.server -d web 8765`, required by browsers for ES modules) and drop a `.pzm` file. Everything runs 100% locally in memory:

- Header summary card with version, flags, badges (`Encrypted`, `XOR Parity`, `Ext Metadata (0x04)`, `Healed`), counts, raw/packed size, and ratio.
- Searchable and kind-filterable entry table with mode bits, size, formula, unsafe-path badges, and symlink targets.
- Per-entry **Download** (disabled for dirs/symlinks/unsafe paths), **Verify**, and **Preview** (raster PNG/JPEG/GIF/WebP via `blob:` URL; HTML/SVG/XML/code/text strictly as plain text with zero active markup execution).
- **Verify All** with progress bar and `AbortController` cancellation.

## Security notes

- Authentication (Poly1305) is verified before decryption; wrong passwords fail with `AUTH_FAILED` / `BAD_PASSPHRASE` and never yield unauthenticated plaintext.
- Canonical minimal LEB128 varints are enforced (overlong and >64-bit encodings are rejected).
- `DagRecipe` verification checks `maxNodes`, `maxInputs`, `maxRecipeBytes`, `maxClusterOutBytes`, per-opcode param lengths, arities, and value domains before executing a frame.
- `extractor.html` enforces a restrictive CSP (`connect-src 'none'`), avoids `innerHTML`, and never renders untrusted HTML or SVG as active DOM.
- Prefer `PzmArchiveReader.open()` / `openArchive()` (WebCrypto PBKDF2) in interactive contexts; synchronous pure-JS PBKDF2 blocks the event loop.
- WebCrypto has no Argon2id, so format 1.2 archives derive their key in pure JS on every path. At the default cost (64 MiB, 3 passes, 4 lanes) that takes about 2.5 s in Node 22 on the benchmark machine, against about 0.2 s in the Rust reader, and needs 64 MiB of memory. Run it in a worker in interactive pages.

## Tests

```sh
CARGO_TARGET_DIR=/tmp/w1-target cargo build --release --offline -p prism-cli
CARGO_TARGET_DIR=/tmp/w1-target cargo build --release --offline -p prism-wasm --target wasm32-unknown-unknown
CARGO_TARGET_DIR=/tmp/w1-target cargo test --release --offline -p prism-wasm

PRISM_BIN=/tmp/w1-target/release/prism node web/test_decoder.mjs
PRISM_BIN=/tmp/w1-target/release/prism \
PRISM_WASM=/tmp/w1-target/wasm32-unknown-unknown/release/prism_wasm.wasm \
  node web/test_matrix.mjs
```
