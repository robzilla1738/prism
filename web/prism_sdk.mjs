/**
 * Prism (.pzm) Zero-Dependency JavaScript SDK
 *
 * Works identically in Node.js (>= 18) and modern browsers with zero npm
 * dependencies and zero network calls.
 *
 * Browser usage:
 *   <script src="./pzm_decoder.js"></script>
 *   <script type="module">
 *     import { openArchive, listEntries, extractFile, readRange, verifyAllFiles } from "./prism_sdk.mjs";
 *     const archive = await openArchive(arrayBuffer, { password: "..." });
 *     const entries = listEntries(archive);
 *     const { bytes } = extractFile(archive, entries[0].path);
 *   </script>
 *
 * Node.js usage:
 *   import { openArchive, listEntries, extractFile, readRange, verifyAllFiles } from "./web/prism_sdk.mjs";
 */

/**
 * @typedef {"LIMIT_EXCEEDED"|"CORRUPT_ARCHIVE"|"BAD_PASSPHRASE"|"RANGE_UNSUPPORTED"|"ABORTED"|"UNSAFE_PATH"} PrismErrorCode
 */

/**
 * @typedef {Object} PrismLimits
 * @property {number} [maxNodes]
 * @property {number} [maxInputs]
 * @property {number} [maxClusterOutBytes]
 * @property {number} [maxRecipeBytes]
 * @property {number} [maxIndexBytes]
 * @property {number} [maxClusterCount]
 * @property {number} [maxChunkCount]
 * @property {number} [maxFileCount]
 * @property {number} [maxPathBytes]
 * @property {number} [maxTotalExtractBytes]
 * @property {number} [maxVarintBytes]
 */

/**
 * @typedef {Object} PrismEntry
 * @property {number} index
 * @property {string} path
 * @property {"file"|"dir"|"symlink"} kind
 * @property {number} mode
 * @property {number} mtime
 * @property {number} size
 * @property {string} sha256
 * @property {string} formula
 * @property {number[]} touchedClusters
 * @property {number} blastRadiusBytes
 * @property {string|null} symlinkTarget
 * @property {boolean} safePath
 */

/**
 * @typedef {Object} PrismArchive
 * @property {number} version
 * @property {number} flags
 * @property {boolean} encrypted
 * @property {boolean} hasParity
 * @property {boolean} hasExtMetadata
 * @property {number[]} healedClusters
 * @property {number} archiveBytes
 * @property {number} originalBytes
 * @property {number} clusterCount
 * @property {number} chunkCount
 * @property {number} fileCount
 * @property {PrismLimits} limits
 * @property {Object} reader
 */

/**
 * Typed error thrown by all Prism SDK operations.
 */
export class PrismError extends Error {
  /**
   * @param {PrismErrorCode} code
   * @param {string} message
   * @param {Object} [options]
   * @param {unknown} [options.cause]
   * @param {string} [options.reason]
   */
  constructor(code, message, options = {}) {
    super(message, options.cause !== undefined ? { cause: options.cause } : undefined);
    this.name = "PrismError";
    /** @type {PrismErrorCode} */
    this.code = code;
    if (options.reason !== undefined) {
      this.reason = options.reason;
    }
  }
}

let _decoderPromise = null;
let _decoderSync = globalThis.PzmDecoder ?? null;

async function loadDecoder() {
  if (_decoderSync) return _decoderSync;
  if (!_decoderPromise) {
    _decoderPromise = import("./pzm_decoder.js").then((mod) => {
      _decoderSync = mod.default ?? mod;
      return _decoderSync;
    });
  }
  return _decoderPromise;
}

// Preload immediately so synchronous exports (DEFAULT_LIMITS, isSafeRelativePath)
// are available right after importing this module in both Node.js and browsers.
const _decoder = await loadDecoder();

/** @type {Readonly<Required<PrismLimits>>} */
export const DEFAULT_LIMITS = _decoder.DEFAULT_LIMITS;

/**
 * Strict relative path validator matching Rust archive unpack rules.
 * Rejects empty paths, NUL bytes, backslashes, leading slashes, Windows drive
 * prefixes, and any `..` traversal segment.
 *
 * @param {string} entryPath
 * @returns {boolean}
 */
export function isSafeRelativePath(entryPath) {
  return _decoder.isSafeRelativePath(entryPath);
}

/**
 * Check an optional AbortSignal and throw `PrismError("ABORTED", ...)` if aborted.
 * @param {AbortSignal|undefined|null} signal
 */
function checkAborted(signal) {
  if (signal && signal.aborted) {
    const reason = signal.reason ? String(signal.reason) : "Operation aborted";
    throw new PrismError("ABORTED", reason);
  }
}

/**
 * Convert a low-level decoder error into a typed `PrismError`.
 * @param {unknown} err
 * @returns {PrismError}
 */
function normalizeError(err) {
  if (err instanceof PrismError) return err;
  const msg = err instanceof Error ? err.message : String(err);
  const code = err && typeof err === "object" ? err.code : undefined;
  if (code === "AUTH_REQUIRED" || code === "AUTH_FAILED") {
    return new PrismError("BAD_PASSPHRASE", msg, { cause: err, reason: code });
  }
  if (code === "LIMIT_EXCEEDED") {
    return new PrismError("LIMIT_EXCEEDED", msg, { cause: err });
  }
  if (code === "RANGE_UNSUPPORTED") {
    return new PrismError("RANGE_UNSUPPORTED", msg, { cause: err });
  }
  if (code === "UNSAFE_PATH") {
    return new PrismError("UNSAFE_PATH", msg, { cause: err });
  }
  if (code === "ABORTED") {
    return new PrismError("ABORTED", msg, { cause: err });
  }
  return new PrismError("CORRUPT_ARCHIVE", msg, { cause: err });
}

function unwrapReader(archive) {
  if (archive && typeof archive.extractFile === "function" && Array.isArray(archive.files)) {
    return archive;
  }
  if (archive && archive.reader && Array.isArray(archive.reader.files)) {
    return archive.reader;
  }
  throw new PrismError("CORRUPT_ARCHIVE", "Expected an opened PrismArchive or PzmArchiveReader");
}

function toEntryMeta(f) {
  return {
    index: f.index,
    path: f.path,
    kind: f.kind,
    mode: f.mode,
    mtime: f.mtime,
    size: f.size,
    sha256: f.sha256,
    formula: f.formulaLabel,
    touchedClusters: [...f.touchedClusters],
    blastRadiusBytes: f.blastBytes,
    symlinkTarget: f.symlinkTarget ?? null,
    safePath: Boolean(f.safePath),
  };
}

function buildArchiveHandle(reader) {
  let originalBytes = 0;
  for (const f of reader.files) originalBytes += f.size;
  return {
    version: 1,
    flags: reader.flags,
    encrypted: reader.encrypted,
    hasParity: reader.hasParity,
    hasExtMetadata: reader.hasExtMetadata,
    healedClusters: [...reader.healedClusters],
    archiveBytes: reader.bytes.byteLength,
    originalBytes,
    clusterCount: reader.clusters.length,
    chunkCount: reader.chunks.length,
    fileCount: reader.files.length,
    limits: { ...reader.limits },
    reader,
  };
}

/**
 * Open a `.pzm` archive asynchronously (uses WebCrypto PBKDF2 when available).
 *
 * @param {ArrayBuffer|ArrayBufferView|Uint8Array} source
 * @param {Object} [options]
 * @param {string|Uint8Array|null} [options.password]
 * @param {string|Uint8Array|null} [options.passphrase]
 * @param {PrismLimits} [options.limits]
 * @param {AbortSignal} [options.signal]
 * @returns {Promise<PrismArchive>}
 */
export async function openArchive(source, options = {}) {
  checkAborted(options && options.signal);
  try {
    const pass = options && (options.password ?? options.passphrase ?? null);
    const reader = await _decoder.PzmArchiveReader.open(source, {
      password: pass,
      limits: options && options.limits,
    });
    checkAborted(options && options.signal);
    return buildArchiveHandle(reader);
  } catch (err) {
    throw normalizeError(err);
  }
}

/**
 * List normalized entry metadata for all files in an opened archive.
 *
 * @param {PrismArchive|Object} archive
 * @param {Object} [options]
 * @param {boolean} [options.onlySafe=false]
 * @param {"file"|"dir"|"symlink"} [options.kind]
 * @param {AbortSignal} [options.signal]
 * @returns {PrismEntry[]}
 */
export function listEntries(archive, options = {}) {
  checkAborted(options && options.signal);
  const reader = unwrapReader(archive);
  const out = [];
  for (const f of reader.files) {
    if (options.onlySafe && !f.safePath) continue;
    if (options.kind && f.kind !== options.kind) continue;
    out.push(toEntryMeta(f));
  }
  return out;
}

/**
 * Extract a single file by index or exact path (O(1) path lookup) and verify SHA-256.
 *
 * @param {PrismArchive|Object} archive
 * @param {number|string} indexOrPath
 * @param {Object} [options]
 * @param {boolean} [options.cold=true]
 * @param {boolean} [options.rejectUnsafePath=false]
 * @param {AbortSignal} [options.signal]
 * @returns {{ bytes: Uint8Array, sha256: string, verified: boolean, ms: number, entry: PrismEntry }}
 */
export function extractFile(archive, indexOrPath, options = {}) {
  checkAborted(options && options.signal);
  const reader = unwrapReader(archive);
  try {
    const idx = reader.resolveFileIndex(indexOrPath);
    const f = reader.files[idx];
    if (options.rejectUnsafePath && !f.safePath) {
      throw new PrismError("UNSAFE_PATH", `Refusing unsafe archive path: ${f.path}`);
    }
    const { bytes, ms, actualSha, verified } = reader.extractFile(idx, options.cold !== false);
    checkAborted(options && options.signal);
    return {
      bytes,
      sha256: actualSha,
      verified,
      ms,
      entry: toEntryMeta(f),
    };
  } catch (err) {
    throw normalizeError(err);
  }
}

/**
 * Read byte range `[start, start + len)` from a file entry.
 * For `Canonical` (`DirectChunks`) files, decodes only overlapping clusters and
 * returns `mode: "partial"`. For peeled/stateful formulas, throws
 * `PrismError("RANGE_UNSUPPORTED")` if `strict: true`, otherwise falls back to
 * full reconstruction and returns `mode: "full-reconstruction"`.
 *
 * @param {PrismArchive|Object} archive
 * @param {number|string} indexOrPath
 * @param {number} start
 * @param {number} len
 * @param {Object} [options]
 * @param {boolean} [options.strict=false]
 * @param {boolean} [options.rejectUnsafePath=false]
 * @param {AbortSignal} [options.signal]
 * @returns {{ bytes: Uint8Array, mode: "partial"|"full-reconstruction", fullHashVerified: boolean, entry: PrismEntry }}
 */
export function readRange(archive, indexOrPath, start, len, options = {}) {
  checkAborted(options && options.signal);
  const reader = unwrapReader(archive);
  try {
    const idx = reader.resolveFileIndex(indexOrPath);
    const f = reader.files[idx];
    if (options.rejectUnsafePath && !f.safePath) {
      throw new PrismError("UNSAFE_PATH", `Refusing unsafe archive path: ${f.path}`);
    }
    const res = reader.readRange(idx, start, len, { strict: Boolean(options.strict) });
    checkAborted(options && options.signal);
    return {
      bytes: res.bytes,
      mode: res.mode,
      fullHashVerified: res.fullHashVerified,
      entry: toEntryMeta(f),
    };
  } catch (err) {
    throw normalizeError(err);
  }
}

/**
 * Verify every entry's SHA-256 and size in an opened archive, enforcing cumulative
 * `maxTotalExtractBytes` and supporting `AbortSignal` + progress callbacks.
 *
 * @param {PrismArchive|Object} archive
 * @param {Object} [options]
 * @param {AbortSignal} [options.signal]
 * @param {boolean} [options.rejectUnsafePath=false]
 * @param {boolean} [options.useCache=true]
 * @param {(info: { done: number, total: number, entry: PrismEntry, ok: boolean, error?: PrismError }) => void} [options.onProgress]
 * @returns {{ ok: boolean, total: number, passed: number, failed: number, totalBytes: number, results: Array<{ index: number, path: string, ok: boolean, size: number, sha256: string, ms: number, error?: PrismError }> }}
 */
export function verifyAllFiles(archive, options = {}) {
  const signal = options && options.signal;
  const onProgress = options && typeof options.onProgress === "function" ? options.onProgress : null;
  const useCache = !(options && options.useCache === false);
  const rejectUnsafePath = Boolean(options && options.rejectUnsafePath);
  const reader = unwrapReader(archive);
  const total = reader.files.length;
  const results = [];
  let passed = 0;
  let failed = 0;
  let totalBytes = 0;
  const maxTotal = reader.limits.maxTotalExtractBytes;

  for (let i = 0; i < total; i++) {
    checkAborted(signal);
    const f = reader.files[i];
    const meta = toEntryMeta(f);
    try {
      if (rejectUnsafePath && !f.safePath) {
        throw new PrismError("UNSAFE_PATH", `Refusing unsafe archive path: ${f.path}`);
      }
      if (totalBytes + f.size > maxTotal) {
        throw new PrismError(
          "LIMIT_EXCEEDED",
          `Cumulative extracted bytes exceed maxTotalExtractBytes (${maxTotal})`
        );
      }
      const { bytes, ms, actualSha, verified } = reader.extractFile(i, !useCache);
      totalBytes += bytes.length;
      if (!verified) {
        throw new PrismError("CORRUPT_ARCHIVE", `SHA-256 mismatch on ${f.path}`);
      }
      passed++;
      const row = { index: i, path: f.path, ok: true, size: bytes.length, sha256: actualSha, ms };
      results.push(row);
      if (onProgress) onProgress({ done: i + 1, total, entry: meta, ok: true });
    } catch (err) {
      const pErr = normalizeError(err);
      if (pErr.code === "ABORTED") throw pErr;
      failed++;
      const row = { index: i, path: f.path, ok: false, size: f.size, sha256: "", ms: 0, error: pErr };
      results.push(row);
      if (onProgress) onProgress({ done: i + 1, total, entry: meta, ok: false, error: pErr });
    }
  }

  return {
    ok: failed === 0,
    total,
    passed,
    failed,
    totalBytes,
    results,
  };
}

/**
 * Verify an entire archive from raw bytes or an already-opened handle.
 *
 * @param {PrismArchive|Object|ArrayBuffer|ArrayBufferView|Uint8Array} archiveOrSource
 * @param {Object} [options]
 * @param {string|Uint8Array|null} [options.password]
 * @param {string|Uint8Array|null} [options.passphrase]
 * @param {PrismLimits} [options.limits]
 * @param {AbortSignal} [options.signal]
 * @param {boolean} [options.rejectUnsafePath=false]
 * @param {(info: { done: number, total: number, entry: PrismEntry, ok: boolean, error?: PrismError }) => void} [options.onProgress]
 * @returns {Promise<{ ok: boolean, fileCount: number, clusterCount: number, healedClusters: number[], passed: number, failed: number, totalBytes: number, results: Array<Object>, errors: PrismError[] }>}
 */
export async function verifyArchive(archiveOrSource, options = {}) {
  const signal = options && options.signal;
  checkAborted(signal);
  const isOpened = archiveOrSource
    && ((typeof archiveOrSource.extractFile === "function" && Array.isArray(archiveOrSource.files))
      || (archiveOrSource.reader && Array.isArray(archiveOrSource.reader.files)));
  const handle = isOpened
    ? (archiveOrSource.reader ? archiveOrSource : buildArchiveHandle(archiveOrSource))
    : await openArchive(archiveOrSource, options);

  const report = verifyAllFiles(handle, {
    signal,
    rejectUnsafePath: Boolean(options && options.rejectUnsafePath),
    onProgress: options && options.onProgress,
  });

  return {
    ok: report.ok,
    fileCount: handle.fileCount,
    clusterCount: handle.clusterCount,
    healedClusters: [...handle.reader.healedClusters],
    passed: report.passed,
    failed: report.failed,
    totalBytes: report.totalBytes,
    results: report.results,
    errors: report.results.filter((r) => !r.ok && r.error).map((r) => r.error),
  };
}
