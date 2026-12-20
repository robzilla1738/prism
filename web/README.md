# Prism Web Decoder, SDK & Offline Extractor

The JavaScript SDK reads [Prism archives](../SPEC.md) through format 1.2,
including extended filesystem metadata, `DctAdaptive`, `Spliced` and
Argon2id. The separate [WASM reader](../crates/prism-wasm/src/lib.rs)
supports unencrypted archives with formula tags 0 through 7. It rejects
`Spliced` and has a 256 MiB input limit. These readers do not open
[Prism single-file streams](../docs/STREAMS.md) or Vault repositories.

## Files

| File | Purpose |
|---|---|
| `web/pzm_decoder.js` | Pure-JS `.pzm` decoder (classic script + CommonJS). Enforces canonical LEB128 varints, per-opcode DAG validation, configurable resource limits, O(1) path lookup, `readRange`, flag `0x04` metadata, `isSafeRelativePath`, XOR parity self-healing, and ChaCha20-Poly1305 AEAD. |
| `web/prism_sdk.mjs` | Zero-dependency ES module SDK wrapping `pzm_decoder.js` with JSDoc types, typed `PrismError`, and `AbortSignal` cancellation. Runs in Node.js and modern browsers. |
| `web/extractor.html` | Local browser inspector, verifier, previewer and downloader. Loads the decoder and SDK from the same directory. |
| `web/test_decoder.mjs` | Demo, encryption, parity, tamper, vector and format 1.2 checks. |
| `web/test_matrix.mjs` | Rust/JS comparisons, WASM checks, limits, range reads, metadata, SDK and extractor static tests. |
| `web/MATRIX.md` | Reproduction commands, coverage limits and historical results. |

## Usage

### ES Module SDK (`web/prism_sdk.mjs`)

Pipe this example to `node --input-type=module` from the repository root.
It reads the [synthetic archive](../samples/README.md).

```js
import { readFile } from "node:fs/promises";
import { openArchive, extractFile, readRange, verifyAllFiles } from "./web/prism_sdk.mjs";

const bytes = await readFile("samples/demo_showcase.pzm");
const archive = await openArchive(bytes, {
  limits: { maxTotalExtractBytes: 64 * 1024 * 1024 },
});
const file = extractFile(archive, "trace.jsonl", { rejectUnsafePath: true });
const slice = readRange(archive, "trace.jsonl", 0, 128);
const report = verifyAllFiles(archive, { rejectUnsafePath: true });
if (!report.ok) throw new Error("Archive verification failed");
console.log(file.bytes.length, slice.bytes.length, report.passed); // 65536 128 12
```

For encrypted archives, supply `password` to `openArchive`. Check
`slice.fullHashVerified` to see whether the range read verified the entire
file. For user-selected entries, use `listEntries` to check the kind and
path before writing to disk.

In a browser, load the local decoder before the SDK and provide a file picker.

```html
<input type="file" id="archive" accept=".pzm">
<script src="./pzm_decoder.js"></script>
<script type="module">
  import { openArchive, listEntries } from "./prism_sdk.mjs";
  document.querySelector("#archive").onchange = async ({ target }) => {
    const file = target.files[0];
    if (file) console.log(listEntries(await openArchive(await file.arrayBuffer())));
  };
</script>
```

The SDK reports failures through `PrismError` with codes `LIMIT_EXCEEDED`, `CORRUPT_ARCHIVE`, `BAD_PASSPHRASE`,
`RANGE_UNSUPPORTED`, `ABORTED`, `UNSAFE_PATH`.

### Low-level decoder (`web/pzm_decoder.js`)

The low-level API exposes the following operations.

- `await PzmArchiveReader.open(source, { password, limits })` (also accepts legacy `(source, passphrase)`).
- `new PzmArchiveReader(source, passphraseOrOptions, options)` — synchronous open (PBKDF2 for legacy encrypted archives, Argon2id when flag `0x08` is set).
- `reader.kdf` — `"argon2id"`, `"pbkdf2"` or `null` (unencrypted).
- `reader.hasExtMetadata` — `true` when header flag `0x04` (`PZM_FLAG_EXT_FS_METADATA`) is set.
- `reader.files` — `[{ index, path, kind, mode, mtime, symlinkTarget, safePath, size, sha256, formula, formulaLabel, touchedClusters, blastBytes }]`.
- `reader.getFileIndex(path)` — O(1) lookup map (`-1` if absent).
- `reader.extractFile(indexOrPath, cold = true)` → `{ bytes, ms, actualSha, verified }`.
- `reader.readRange(indexOrPath, start, len, { strict = false })` → `{ bytes, mode, fullHashVerified }`.
  - `Canonical` (`DirectChunks`): decodes only overlapping clusters (`mode: "partial"`).
  - Stateful / peeled formulas: falls back (`mode: "full-reconstruction"`) or throws `RANGE_UNSUPPORTED` when `strict: true`.
- Exported helpers include `DEFAULT_LIMITS`, `PZM_FLAG_ENCRYPTED`, `PZM_FLAG_PARITY`, `PZM_FLAG_EXT_FS_METADATA`, `PZM_FLAG_KDF_ARGON2ID`, `isSafeRelativePath`, `sha256Hex`, `readVarintBig`, `decodeDagRecipe`, `verifyDagRecipe`, `pbkdf2HmacSha256`, `chacha20Block`, `poly1305Mac`, `aeadOpenFrame`.

### Offline browser extractor (`web/extractor.html`)

Run `python3 -m http.server 8765 --bind 127.0.0.1 --directory web` from the
repository root. Open [the extractor](http://127.0.0.1:8765/extractor.html)
and drop a `.pzm` file. The browser loads the page and local scripts over
HTTP and processes archive bytes in memory.

- Header summary card with version, flags, badges (`Encrypted`, `XOR Parity`, `Ext Metadata (0x04)`, `Healed`), counts, raw/packed size, and ratio.
- Searchable and kind-filterable entry table with mode bits, size, formula, unsafe-path badges, and symlink targets.
- Per-entry **Download** (disabled for dirs/symlinks/unsafe paths), **Verify**, and **Preview** for raster images and plain text.
- **Verify All** with progress bar and `AbortController` cancellation.

## Security notes

- Encrypted frames are authenticated before decryption. The decoder reports a wrong password as `AUTH_FAILED` and the SDK maps this to `BAD_PASSPHRASE`.
- Canonical minimal LEB128 varints are enforced (overlong and >64-bit encodings are rejected).
- `DagRecipe` verification checks `maxNodes`, `maxInputs`, `maxRecipeBytes`, `maxClusterOutBytes`, per-opcode param lengths, arities, and value domains before executing a frame.
- `extractor.html` enforces a restrictive CSP (`connect-src 'none'`), avoids `innerHTML`, and never renders untrusted HTML or SVG as active DOM.
- The asynchronous API uses WebCrypto for legacy PBKDF2 where available.
  Argon2id runs synchronously in JavaScript on both paths. The current writer
  requests 64 MiB, three passes and four lanes. A reader may accept higher
  costs from the header. Use a worker for interactive applications.
- Cancellation is cooperative. The SDK checks the signal between files in
  `verifyAllFiles`. It cannot interrupt synchronous decoding mid-file.
- See [SECURITY.md](../SECURITY.md) for the threat model and limits.

## Tests

Follow [the matrix instructions](MATRIX.md) to build the native CLI and
WASM module and run both Node suites. The extractor checks are static.
