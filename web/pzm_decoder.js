// Clean-Room Reference JavaScript Universal Decoder for Prism (.pzm formats 1.0-1.2)
// Follows SPEC.md: the 21-opcode acyclic ISA (0x00-0x13 frozen in 1.0, DctAdaptive 0x14 added in 1.2),
// all 9 FileFormulas, ChaCha20-Poly1305 AEAD with PBKDF2 (1.0/1.1) or Argon2id (1.2) keys, and XOR parity
// (Canonical, PeeledDeflate, PeeledPNG+YCoCgR, PeeledZIP/Office, PeeledPDF/Flate, PeeledJPEG/DCT, PeeledJPEG/Spatial, PeeledTAR, Spliced)

const PZM_OPC_NAMES = [
  "Identity", "Rans4x8", "FieldLz", "Transpose", "FloatPlane", "Delta",
  "ZigZag", "XorPrev", "RleZero", "Bitpack", "DictGather", "SplitJoin",
  "StitchMask", "Paeth2D", "YCoCgR", "BcjX86", "BcjArm64", "ReplayDeflate",
  "ContextRans", "DctSpatial", "DctAdaptive"
];

const STREAM_CLASS_NAMES = [
  "SemiStructuredText", "ProseAndCode", "ImagePixels", "TypedNumericBinary",
  "ExecutableCode", "ReplayResiduals", "GenericBinary", "JpegDctGrid"
];

const PZM_FLAG_ENCRYPTED = 0x01;
const PZM_FLAG_PARITY = 0x02;
const PZM_FLAG_EXT_FS_METADATA = 0x04;
const PZM_FLAG_KDF_ARGON2ID = 0x08;
const PZM_KNOWN_FLAGS = 0x0F;
const PZM_PBKDF2_ITERS = 32768;

const MODE_TYPE_MASK = 0o170000;
const MODE_TYPE_DIR = 0o040000;
const MODE_TYPE_SYMLINK = 0o120000;
const MODE_TYPE_REGULAR = 0o100000;

const MAX_FORMULA_DEPTH = 32;

const DEFAULT_LIMITS = Object.freeze({
  maxNodes: 64,
  maxInputs: 8,
  maxClusterOutBytes: 128 * 1024 * 1024,
  maxRecipeBytes: 1 * 1024 * 1024,
  maxIndexBytes: 32 * 1024 * 1024,
  maxClusterCount: 65536,
  maxChunkCount: 262144,
  maxFileCount: 131072,
  maxPathBytes: 4096,
  maxTotalExtractBytes: 512 * 1024 * 1024,
  maxVarintBytes: 10,
});

function pzmError(code, message, extra = null) {
  const err = new Error(message);
  err.code = code;
  if (extra) Object.assign(err, extra);
  return err;
}

function resolveLimits(userLimits) {
  if (!userLimits) return { ...DEFAULT_LIMITS };
  if (typeof userLimits !== "object") {
    throw pzmError("CORRUPT_ARCHIVE", "limits must be an object");
  }
  const out = { ...DEFAULT_LIMITS };
  for (const key of Object.keys(DEFAULT_LIMITS)) {
    if (userLimits[key] !== undefined && userLimits[key] !== null) {
      const v = userLimits[key];
      if (typeof v !== "number" || !Number.isFinite(v) || v < 0 || !Number.isInteger(v)) {
        throw pzmError("CORRUPT_ARCHIVE", `Invalid limit ${key}: ${v}`);
      }
      out[key] = v;
    }
  }
  return out;
}

function classifyEntryKind(entryPath, mode) {
  const ty = mode & MODE_TYPE_MASK;
  if (ty === MODE_TYPE_SYMLINK) return "symlink";
  if (ty === MODE_TYPE_DIR || (typeof entryPath === "string" && entryPath.endsWith("/"))) return "dir";
  return "file";
}

function isSafeRelativePath(entryPath) {
  if (typeof entryPath !== "string" || entryPath.length === 0) return false;
  if (entryPath.includes("\0") || entryPath.includes("\\")) return false;
  if (entryPath.startsWith("/")) return false;
  // Reject Windows drive-letter prefixes such as "C:" or "C:/foo".
  if (/^[A-Za-z]:/.test(entryPath)) return false;
  const trimmed = entryPath.replace(/\/+$/, "");
  if (trimmed.length === 0) return false;
  const parts = trimmed.split("/");
  let normalCount = 0;
  for (const part of parts) {
    if (part === "" || part === ".") continue;
    if (part === "..") return false;
    normalCount++;
  }
  return normalCount > 0;
}

const CRC32_TAB = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32Update(init, buf) {
  let c = (~init) >>> 0;
  for (let i = 0; i < buf.length; i++) c = (CRC32_TAB[(c ^ buf[i]) & 0xFF] ^ (c >>> 8)) >>> 0;
  return (~c) >>> 0;
}

function crc32Ieee(buf) { return crc32Update(0, buf); }

function adler32(buf) {
  let s1 = 1, s2 = 0, i = 0;
  while (i < buf.length) {
    const end = Math.min(i + 5552, buf.length);
    for (; i < end; i++) { s1 += buf[i]; s2 += s1; }
    s1 %= 65521; s2 %= 65521;
  }
  return (((s2 << 16) | s1) >>> 0);
}

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
]);

function rotr32(x, n) { return ((x >>> n) | (x << (32 - n))) >>> 0; }

function sha256Hex(data) {
  let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
  let h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
  const bitLen = BigInt(data.length) * 8n;
  const padLen = ((56 - ((data.length + 1) % 64)) + 64) % 64;
  const msg = new Uint8Array(data.length + 1 + padLen + 8);
  msg.set(data, 0);
  msg[data.length] = 0x80;
  const dv = new DataView(msg.buffer);
  dv.setBigUint64(msg.length - 8, bitLen, false);

  const w = new Uint32Array(64);
  for (let off = 0; off < msg.length; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      const ch = ((e & f) ^ ((~e) & g)) >>> 0;
      const t1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      const maj = ((a & b) ^ (a & c) ^ (b & c)) >>> 0;
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
  }
  return [h0, h1, h2, h3, h4, h5, h6, h7].map(v => v.toString(16).padStart(8, "0")).join("");
}

function sha256Bytes(data) {
  const hex = sha256Hex(data);
  const out = new Uint8Array(32);
  for (let i = 0; i < 32; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

function hmacSha256(key, data) {
  const kBlock = new Uint8Array(64);
  if (key.length > 64) kBlock.set(sha256Bytes(key), 0);
  else kBlock.set(key, 0);
  const inner = new Uint8Array(64 + data.length);
  const outer = new Uint8Array(64 + 32);
  for (let i = 0; i < 64; i++) {
    inner[i] = kBlock[i] ^ 0x36;
    outer[i] = kBlock[i] ^ 0x5c;
  }
  inner.set(data, 64);
  outer.set(sha256Bytes(inner), 64);
  return sha256Bytes(outer);
}

function pbkdf2HmacSha256(passBytes, salt16, iters = PZM_PBKDF2_ITERS) {
  const sb = new Uint8Array(20);
  sb.set(salt16, 0);
  sb[19] = 1;
  let u = hmacSha256(passBytes, sb);
  const out = new Uint8Array(u);
  for (let i = 1; i < iters; i++) {
    u = hmacSha256(passBytes, u);
    for (let k = 0; k < 32; k++) out[k] ^= u[k];
  }
  return out;
}

function rotl32(x, n) { return ((x << n) | (x >>> (32 - n))) >>> 0; }

function chachaQR(s, a, b, c, d) {
  s[a] = (s[a] + s[b]) >>> 0; s[d] = rotl32(s[d] ^ s[a], 16);
  s[c] = (s[c] + s[d]) >>> 0; s[b] = rotl32(s[b] ^ s[c], 12);
  s[a] = (s[a] + s[b]) >>> 0; s[d] = rotl32(s[d] ^ s[a], 8);
  s[c] = (s[c] + s[d]) >>> 0; s[b] = rotl32(s[b] ^ s[c], 7);
}

function chacha20Block(key32, counter, nonce12) {
  const st = new Uint32Array(16);
  st[0] = 0x61707865; st[1] = 0x3320646e; st[2] = 0x79622d32; st[3] = 0x6b206574;
  const kdv = new DataView(key32.buffer, key32.byteOffset, 32);
  for (let i = 0; i < 8; i++) st[4 + i] = kdv.getUint32(i * 4, true);
  st[12] = counter >>> 0;
  const ndv = new DataView(nonce12.buffer, nonce12.byteOffset, 12);
  for (let i = 0; i < 3; i++) st[13 + i] = ndv.getUint32(i * 4, true);
  const w = new Uint32Array(st);
  for (let r = 0; r < 10; r++) {
    chachaQR(w, 0, 4, 8, 12); chachaQR(w, 1, 5, 9, 13);
    chachaQR(w, 2, 6, 10, 14); chachaQR(w, 3, 7, 11, 15);
    chachaQR(w, 0, 5, 10, 15); chachaQR(w, 1, 6, 11, 12);
    chachaQR(w, 2, 7, 8, 13); chachaQR(w, 3, 4, 9, 14);
  }
  const out = new Uint8Array(64);
  const odv = new DataView(out.buffer);
  for (let i = 0; i < 16; i++) odv.setUint32(i * 4, (w[i] + st[i]) >>> 0, true);
  return out;
}

function poly1305Mac(otk32, msg) {
  let r = 0n;
  for (let i = 0; i < 16; i++) r |= BigInt(otk32[i]) << BigInt(i * 8);
  r &= 0x0ffffffc0ffffffc0ffffffc0fffffffn;
  let s = 0n;
  for (let i = 0; i < 16; i++) s |= BigInt(otk32[16 + i]) << BigInt(i * 8);
  const P = (1n << 130n) - 5n;
  let h = 0n;
  for (let off = 0; off < msg.length; off += 16) {
    const chunkLen = Math.min(16, msg.length - off);
    let n = 0n;
    for (let i = 0; i < chunkLen; i++) n |= BigInt(msg[off + i]) << BigInt(i * 8);
    n |= 1n << BigInt(chunkLen * 8);
    h = ((h + n) * r) % P;
  }
  let res = (h + s) & ((1n << 128n) - 1n);
  const tag = new Uint8Array(16);
  for (let i = 0; i < 16; i++) tag[i] = Number((res >> BigInt(i * 8)) & 0xFFn);
  return tag;
}

function pzmFrameNonce(frameId) {
  const n = new Uint8Array(12);
  n[0] = 0x50; n[1] = 0x5a; n[2] = 0x4d; n[3] = 0x31; // "PZM1"
  const dv = new DataView(n.buffer);
  const u = frameId >>> 0;
  dv.setUint32(4, u, true);
  dv.setUint32(8, (~u) >>> 0, true);
  return n;
}

function aeadOpenFrame(key32, frameId, aadStr, sealed) {
  if (sealed.length < 16) throw new Error("Encrypted frame truncated");
  const ctLen = sealed.length - 16;
  const ct = sealed.subarray(0, ctLen);
  const recvTag = sealed.subarray(ctLen);
  const nonce = pzmFrameNonce(frameId);
  const otk = chacha20Block(key32, 0, nonce).subarray(0, 32);
  const aad = new TextEncoder().encode(aadStr);
  const padAad = (16 - (aad.length % 16)) % 16;
  const padCt = (16 - (ct.length % 16)) % 16;
  const macIn = new Uint8Array(aad.length + padAad + ct.length + padCt + 16);
  macIn.set(aad, 0);
  macIn.set(ct, aad.length + padAad);
  const mdv = new DataView(macIn.buffer);
  mdv.setBigUint64(macIn.length - 16, BigInt(aad.length), true);
  mdv.setBigUint64(macIn.length - 8, BigInt(ct.length), true);
  const calcTag = poly1305Mac(otk, macIn);
  let diff = 0;
  for (let i = 0; i < 16; i++) diff |= recvTag[i] ^ calcTag[i];
  if (diff !== 0) {
    const err = new Error("AEAD Poly1305 authentication failed (wrong password or tampered ciphertext)");
    err.code = "AUTH_FAILED";
    throw err;
  }
  const plain = new Uint8Array(ct);
  let ctr = 1;
  for (let off = 0; off < plain.length; off += 64) {
    const ks = chacha20Block(key32, ctr++, nonce);
    const end = Math.min(64, plain.length - off);
    for (let i = 0; i < end; i++) plain[off + i] ^= ks[i];
  }
  return plain;
}

// --- Archive input / passphrase helpers (shared by sync ctor and async open) ---

// Accept a Uint8Array/Buffer, any other ArrayBuffer view (e.g. DataView), an
// ArrayBuffer (e.g. fetch().arrayBuffer()), or a plain byte array. Returns a
// zero-copy Uint8Array view where possible: callers must not mutate the
// underlying buffer while the reader is in use.
function normalizeArchiveBytes(input) {
  if (ArrayBuffer.isView(input)) return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  return new Uint8Array(input);
}

function passphraseToBytes(passphrase) {
  if (typeof passphrase === "string") return new TextEncoder().encode(passphrase);
  return normalizeArchiveBytes(passphrase);
}

function authRequiredError() {
  const err = new Error("Archive is encrypted with ChaCha20-Poly1305 AEAD — password required");
  err.code = "AUTH_REQUIRED";
  return err;
}

function isMissingPassphrase(passphrase) {
  return passphrase === null || passphrase === undefined || passphrase === "";
}

// Derive the AEAD master key with WebCrypto PBKDF2-HMAC-SHA256 when available
// (browsers in secure contexts, modern Node). Returns null when subtle crypto
// is unavailable so callers can fall back to the synchronous pure-JS
// pbkdf2HmacSha256 above; both paths derive identical keys (32768 iterations,
// 16-byte salt at header offset 8..24, 256-bit output, per SPEC/Rust).
async function deriveAeadKeySubtle(passBytes, salt16) {
  const subtle = globalThis.crypto && globalThis.crypto.subtle;
  if (!subtle) return null;
  try {
    const keyMaterial = await subtle.importKey("raw", passBytes, "PBKDF2", false, ["deriveBits"]);
    const bits = await subtle.deriveBits(
      { name: "PBKDF2", hash: "SHA-256", salt: salt16, iterations: PZM_PBKDF2_ITERS },
      keyMaterial,
      256
    );
    return new Uint8Array(bits);
  } catch {
    return null;
  }
}

function readVarintBig(buf, state, maxVarintBytes = DEFAULT_LIMITS.maxVarintBytes) {
  let res = 0n, shift = 0n, bytesRead = 0;
  while (true) {
    if (state.cur >= buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF in varint");
    const b = buf[state.cur++];
    bytesRead++;
    if (bytesRead > maxVarintBytes) {
      if (maxVarintBytes < 10) {
        throw pzmError("LIMIT_EXCEEDED", `Varint length exceeds maxVarintBytes (${maxVarintBytes})`);
      }
      throw pzmError("CORRUPT_ARCHIVE", "Varint overflow (>64-bit)");
    }
    if (shift === 63n && (b & 0x7E) !== 0) {
      throw pzmError("CORRUPT_ARCHIVE", "Varint overflow (>64-bit)");
    }
    res |= BigInt(b & 0x7F) << shift;
    if ((b & 0x80) === 0) {
      if (bytesRead > 1 && (b & 0x7F) === 0) {
        throw pzmError("CORRUPT_ARCHIVE", "Non-canonical overlong varint");
      }
      return res;
    }
    shift += 7n;
    if (shift >= 64n) throw pzmError("CORRUPT_ARCHIVE", "Varint overflow (>64-bit)");
  }
}

const MAX_SAFE_BIG = BigInt(Number.MAX_SAFE_INTEGER);
const MAX_U32_BIG = 0xFFFFFFFFn;

function readVarintNum(buf, state, maxVarintBytes = DEFAULT_LIMITS.maxVarintBytes) {
  const v = readVarintBig(buf, state, maxVarintBytes);
  if (v > MAX_SAFE_BIG) throw pzmError("CORRUPT_ARCHIVE", "Varint exceeds safe JS integer range");
  return Number(v);
}

function readVarintU32(buf, state, maxVarintBytes = DEFAULT_LIMITS.maxVarintBytes) {
  const v = readVarintBig(buf, state, maxVarintBytes);
  if (v > MAX_U32_BIG) throw pzmError("CORRUPT_ARCHIVE", "Varint exceeds u32 range");
  return Number(v);
}

function zigZagDecodeBig(u) { return (u >> 1n) ^ (-(u & 1n)); }
const MASK64 = (1n << 64n) - 1n;
function wrapAddI64(a, b) {
  return BigInt.asIntN(64, (BigInt.asUintN(64, a) + BigInt.asUintN(64, b)) & MASK64);
}

function decodeDagRecipe(buf, state, limits = DEFAULT_LIMITS) {
  const recipeStart = state.cur;
  const maxVarint = limits.maxVarintBytes;
  const count = readVarintNum(buf, state, maxVarint);
  if (count === 0) throw pzmError("CORRUPT_ARCHIVE", "Invalid DAG node count: 0");
  if (count > limits.maxNodes) {
    throw pzmError("LIMIT_EXCEEDED", `DAG node count ${count} exceeds limit ${limits.maxNodes}`);
  }
  const nodes = [];
  for (let i = 0; i < count; i++) {
    if (state.cur >= buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF reading DAG opcode");
    const op = buf[state.cur++];
    if (op > 0x14) throw pzmError("CORRUPT_ARCHIVE", "Unknown Prism opcode 0x" + op.toString(16) + " (archive is corrupt or needs a newer Prism)");
    const outLen = readVarintU32(buf, state, maxVarint);
    const paramLen = readVarintNum(buf, state, maxVarint);
    if (paramLen > limits.maxRecipeBytes || state.cur - recipeStart + paramLen > limits.maxRecipeBytes) {
      throw pzmError("LIMIT_EXCEEDED", `DAG recipe exceeds maxRecipeBytes (${limits.maxRecipeBytes})`);
    }
    if (state.cur + paramLen > buf.length) {
      throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF reading DAG node params");
    }
    const params = buf.subarray(state.cur, state.cur + paramLen);
    state.cur += paramLen;
    const inCount = readVarintNum(buf, state, maxVarint);
    if (inCount > limits.maxInputs) {
      throw pzmError("LIMIT_EXCEEDED", `Node input count ${inCount} exceeds limit ${limits.maxInputs}`);
    }
    const inputs = [];
    for (let k = 0; k < inCount; k++) {
      if (state.cur >= buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF reading DAG input tag");
      const tag = buf[state.cur++];
      if (tag === 0) {
        const offset = readVarintU32(buf, state, maxVarint);
        const len = readVarintU32(buf, state, maxVarint);
        inputs.push({ kind: "raw", offset, len });
      } else if (tag === 1) {
        if (state.cur >= buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF reading DAG node ref");
        const idx = buf[state.cur++];
        inputs.push({ kind: "node", idx });
      } else {
        throw pzmError("CORRUPT_ARCHIVE", "Bad DAG input tag " + tag);
      }
    }
    if (state.cur - recipeStart > limits.maxRecipeBytes) {
      throw pzmError("LIMIT_EXCEEDED", `DAG recipe exceeds maxRecipeBytes (${limits.maxRecipeBytes})`);
    }
    nodes.push({ op, name: PZM_OPC_NAMES[op], outLen, params, inputs });
  }
  return nodes;
}

function validateNodeShapeAndDomain(n) {
  const p = n.params;
  const pLen = p.length;
  const inLen = n.inputs.length;
  switch (n.op) {
    case 0x00: // Identity
    case 0x01: // Rans4x8
    case 0x08: // RleZero
    case 0x0F: // BcjX86
    case 0x10: // BcjArm64
      if (pLen !== 0) throw pzmError("CORRUPT_ARCHIVE", `${n.name} takes no params (got ${pLen})`);
      if (inLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `${n.name} expects 1 input (got ${inLen})`);
      break;
    case 0x02: { // FieldLz
      const mode = pLen > 0 ? p[0] : 0;
      if (mode === 0) {
        if (pLen !== 0) throw pzmError("CORRUPT_ARCHIVE", `FieldLz mode 0 expects 0 params (got ${pLen})`);
        if (inLen !== 4) throw pzmError("CORRUPT_ARCHIVE", `FieldLz mode 0 expects 4 inputs (got ${inLen})`);
      } else if (mode === 1) {
        if (pLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `FieldLz mode 1 expects 1 param (got ${pLen})`);
        if (inLen !== 5) throw pzmError("CORRUPT_ARCHIVE", `FieldLz mode 1 expects 5 inputs (got ${inLen})`);
      } else if (mode === 2) {
        if (pLen !== 2) throw pzmError("CORRUPT_ARCHIVE", `FieldLz mode 2 expects 2 params (got ${pLen})`);
        if (p[1] > 2) throw pzmError("CORRUPT_ARCHIVE", `FieldLz mode 2 invalid context mode ${p[1]}`);
        if (inLen !== 5) throw pzmError("CORRUPT_ARCHIVE", `FieldLz mode 2 expects 5 inputs (got ${inLen})`);
      } else {
        throw pzmError("CORRUPT_ARCHIVE", `FieldLz invalid mode ${mode}`);
      }
      break;
    }
    case 0x03: // Transpose
      if (pLen !== 2) throw pzmError("CORRUPT_ARCHIVE", `Transpose expects 2 params (got ${pLen})`);
      if (inLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `Transpose expects 1 input (got ${inLen})`);
      break;
    case 0x04: // FloatPlane
      if (pLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `FloatPlane expects 1 param (got ${pLen})`);
      if (p[0] !== 4 && p[0] !== 8) throw pzmError("CORRUPT_ARCHIVE", `FloatPlane invalid width ${p[0]}`);
      if (inLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `FloatPlane expects 1 input (got ${inLen})`);
      break;
    case 0x05: // Delta
      if (pLen !== 2) throw pzmError("CORRUPT_ARCHIVE", `Delta expects 2 params (got ${pLen})`);
      if (p[0] !== 1 && p[0] !== 2 && p[0] !== 4 && p[0] !== 8) {
        throw pzmError("CORRUPT_ARCHIVE", `Delta invalid wordBytes ${p[0]}`);
      }
      if (inLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `Delta expects 1 input (got ${inLen})`);
      break;
    case 0x06: // ZigZag
      if (pLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `ZigZag expects 1 param (got ${pLen})`);
      if (p[0] !== 1 && p[0] !== 2 && p[0] !== 4 && p[0] !== 8) {
        throw pzmError("CORRUPT_ARCHIVE", `ZigZag invalid wordBytes ${p[0]}`);
      }
      if (inLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `ZigZag expects 1 input (got ${inLen})`);
      break;
    case 0x07: // XorPrev
      if (pLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `XorPrev expects 1 param (got ${pLen})`);
      if (p[0] < 1 || p[0] > 64) throw pzmError("CORRUPT_ARCHIVE", `XorPrev invalid stride ${p[0]}`);
      if (inLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `XorPrev expects 1 input (got ${inLen})`);
      break;
    case 0x09: // Bitpack
      if (pLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `Bitpack expects 1 param (got ${pLen})`);
      if (p[0] !== 1 && p[0] !== 2 && p[0] !== 4) {
        throw pzmError("CORRUPT_ARCHIVE", `Bitpack invalid bits ${p[0]}`);
      }
      if (inLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `Bitpack expects 1 input (got ${inLen})`);
      break;
    case 0x0A: // DictGather
    case 0x11: // ReplayDeflate
      if (pLen !== 0) throw pzmError("CORRUPT_ARCHIVE", `${n.name} takes no params (got ${pLen})`);
      if (inLen !== 2) throw pzmError("CORRUPT_ARCHIVE", `${n.name} expects 2 inputs (got ${inLen})`);
      break;
    case 0x0B: // SplitJoin
      if (pLen !== 0) throw pzmError("CORRUPT_ARCHIVE", `SplitJoin takes no params (got ${pLen})`);
      if (inLen === 0) throw pzmError("CORRUPT_ARCHIVE", "SplitJoin expects at least 1 input");
      break;
    case 0x0C: // StitchMask
      if (pLen !== 0) throw pzmError("CORRUPT_ARCHIVE", `StitchMask takes no params (got ${pLen})`);
      if (inLen !== 7) throw pzmError("CORRUPT_ARCHIVE", `StitchMask expects 7 inputs (got ${inLen})`);
      break;
    case 0x0D: { // Paeth2D
      if (pLen !== 6) throw pzmError("CORRUPT_ARCHIVE", `Paeth2D expects 6 params (got ${pLen})`);
      if (p[0] === 0) throw pzmError("CORRUPT_ARCHIVE", "Paeth2D bpp must be >= 1");
      if (p[5] > 1) throw pzmError("CORRUPT_ARCHIVE", `Paeth2D invalid prefix flag ${p[5]}`);
      if (inLen !== 2) throw pzmError("CORRUPT_ARCHIVE", `Paeth2D expects 2 inputs (got ${inLen})`);
      break;
    }
    case 0x0E: // YCoCgR
      if (pLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `YCoCgR expects 1 param (got ${pLen})`);
      if (p[0] !== 3 && p[0] !== 4) throw pzmError("CORRUPT_ARCHIVE", `YCoCgR invalid channels ${p[0]}`);
      if (inLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `YCoCgR expects 1 input (got ${inLen})`);
      break;
    case 0x12: // ContextRans
      if (pLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `ContextRans expects 1 param (got ${pLen})`);
      if (p[0] > 2) throw pzmError("CORRUPT_ARCHIVE", `ContextRans invalid mode ${p[0]}`);
      if (inLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `ContextRans expects 1 input (got ${inLen})`);
      break;
    case 0x13: { // DctSpatial
      if (pLen !== 4) throw pzmError("CORRUPT_ARCHIVE", `DctSpatial expects 4 params (got ${pLen})`);
      if (inLen !== 5) throw pzmError("CORRUPT_ARCHIVE", `DctSpatial expects 5 inputs (got ${inLen})`);
      const bw = p[0] | (p[1] << 8);
      const bh = p[2] | (p[3] << 8);
      if (bw * bh * 128 !== n.outLen) {
        throw pzmError("CORRUPT_ARCHIVE", `DctSpatial dimensions ${bw}x${bh} do not match outLen ${n.outLen}`);
      }
      break;
    }
    case 0x14: { // DctAdaptive (format 1.2)
      if (pLen !== 132) throw pzmError("CORRUPT_ARCHIVE", `DctAdaptive expects 132 params (got ${pLen})`);
      if (inLen !== 1) throw pzmError("CORRUPT_ARCHIVE", `DctAdaptive expects 1 input (got ${inLen})`);
      const bw = p[0] | (p[1] << 8);
      const bh = p[2] | (p[3] << 8);
      if (bw === 0 || bh === 0 || bw * bh * 128 !== n.outLen) {
        throw pzmError("CORRUPT_ARCHIVE", `DctAdaptive dimensions ${bw}x${bh} do not match outLen ${n.outLen}`);
      }
      break;
    }
    default:
      throw pzmError("CORRUPT_ARCHIVE", `Unknown Prism opcode 0x${n.op.toString(16)}`);
  }
}

function verifyDagRecipe(nodes, payloadLen, limits = DEFAULT_LIMITS) {
  if (nodes.length === 0) throw pzmError("CORRUPT_ARCHIVE", "DAG recipe contains zero nodes");
  if (nodes.length > limits.maxNodes) {
    throw pzmError("LIMIT_EXCEEDED", `DAG node count ${nodes.length} exceeds limit ${limits.maxNodes}`);
  }
  let workingSet = 0;
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    if (n.inputs.length > limits.maxInputs) {
      throw pzmError("LIMIT_EXCEEDED", `Node input count ${n.inputs.length} exceeds limit ${limits.maxInputs}`);
    }
    validateNodeShapeAndDomain(n);
    if (n.outLen > limits.maxClusterOutBytes || workingSet > limits.maxClusterOutBytes - n.outLen) {
      throw pzmError("LIMIT_EXCEEDED", `Working set exceeds ${limits.maxClusterOutBytes} byte limit`);
    }
    workingSet += n.outLen;
    for (const inp of n.inputs) {
      if (inp.kind === "node") {
        if (inp.idx >= i) throw pzmError("CORRUPT_ARCHIVE", "Cycle or forward reference in DAG");
      } else {
        if (inp.offset > payloadLen || inp.len > payloadLen - inp.offset) {
          throw pzmError("CORRUPT_ARCHIVE", "RawSlice out of bounds");
        }
      }
    }
  }
  return workingSet;
}

function ransDecode4x(input, expectedLen) {
  if (input.length === 0) throw new Error("Empty rANS buffer");
  const mode = input[0];
  if (mode === 0) return new Uint8Array(0);
  if (mode === 1) {
    const sym = input[1];
    const st = { cur: 2 };
    const len = readVarintNum(input, st);
    const out = new Uint8Array(len);
    out.fill(sym);
    return out;
  }
  if (mode === 2) return new Uint8Array(input.subarray(1));
  if (mode !== 3) throw new Error("Invalid rANS mode " + mode);

  const st = { cur: 1 };
  const outLen = readVarintNum(input, st);
  if (outLen !== expectedLen) throw new Error("rANS length mismatch");
  const bitmap = input.subarray(st.cur, st.cur + 32);
  st.cur += 32;

  const lutSym = new Uint8Array(4096);
  const lutFreq = new Uint16Array(4096);
  const lutStart = new Uint16Array(4096);
  let cum = 0;
  for (let sym = 0; sym < 256; sym++) {
    if ((bitmap[sym >> 3] & (1 << (sym & 7))) !== 0) {
      const freq = readVarintNum(input, st) + 1;
      for (let p = cum; p < cum + freq; p++) {
        lutSym[p] = sym; lutFreq[p] = freq; lutStart[p] = cum;
      }
      cum += freq;
    }
  }
  if (cum !== 4096) throw new Error("rANS freq sum != 4096");

  const dv = new DataView(input.buffer, input.byteOffset + st.cur, 16);
  let s0 = dv.getUint32(0, true), s1 = dv.getUint32(4, true),
      s2 = dv.getUint32(8, true), s3 = dv.getUint32(12, true);
  let ptr = st.cur + 16;
  const RANS_L = 1 << 23;
  const out = new Uint8Array(outLen);
  const quads = outLen >>> 2;

  for (let q = 0; q < quads; q++) {
    const base = q << 2;
    let slot = s0 & 0xFFF; out[base] = lutSym[slot];
    s0 = (lutFreq[slot] * (s0 >>> 12) + slot - lutStart[slot]) >>> 0;
    while (s0 < RANS_L) s0 = ((s0 << 8) | input[ptr++]) >>> 0;

    slot = s1 & 0xFFF; out[base + 1] = lutSym[slot];
    s1 = (lutFreq[slot] * (s1 >>> 12) + slot - lutStart[slot]) >>> 0;
    while (s1 < RANS_L) s1 = ((s1 << 8) | input[ptr++]) >>> 0;

    slot = s2 & 0xFFF; out[base + 2] = lutSym[slot];
    s2 = (lutFreq[slot] * (s2 >>> 12) + slot - lutStart[slot]) >>> 0;
    while (s2 < RANS_L) s2 = ((s2 << 8) | input[ptr++]) >>> 0;

    slot = s3 & 0xFFF; out[base + 3] = lutSym[slot];
    s3 = (lutFreq[slot] * (s3 >>> 12) + slot - lutStart[slot]) >>> 0;
    while (s3 < RANS_L) s3 = ((s3 << 8) | input[ptr++]) >>> 0;
  }

  const remStates = [s0, s1, s2, s3];
  for (let r = 0; r < (outLen & 3); r++) {
    let s = remStates[r];
    const slot = s & 0xFFF;
    out[(quads << 2) + r] = lutSym[slot];
    s = (lutFreq[slot] * (s >>> 12) + slot - lutStart[slot]) >>> 0;
    while (s < RANS_L) s = ((s << 8) | input[ptr++]) >>> 0;
    remStates[r] = s;
  }
  return out;
}

function fieldLzDecode(literals, tokens, extras, offsets, expectedLen) {
  const out = new Uint8Array(expectedLen);
  let outPos = 0, litCur = 0, offCur = 0;
  const extSt = { cur: 0 };
  const rep = [1, 4, 8, 16];

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const litCode = (tok >>> 5) & 7;
    const offCode = (tok >>> 2) & 7;
    const mlCode = tok & 3;

    const litLen = litCode < 7 ? litCode : (7 + readVarintNum(extras, extSt));
    if (litLen > 0) {
      out.set(literals.subarray(litCur, litCur + litLen), outPos);
      litCur += litLen; outPos += litLen;
    }
    if (offCode === 7) break;

    const ml = mlCode < 3 ? (3 + mlCode) : (6 + readVarintNum(extras, extSt));
    let dist = 0;
    if (offCode <= 3) {
      dist = rep[offCode];
      for (let k = offCode; k >= 1; k--) rep[k] = rep[k - 1];
      rep[0] = dist;
    } else if (offCode === 4) {
      dist = offsets[offCur++] + 1;
      rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist;
    } else if (offCode === 5) {
      dist = (offsets[offCur] | (offsets[offCur + 1] << 8)) + 257; offCur += 2;
      rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist;
    } else {
      dist = (offsets[offCur] | (offsets[offCur + 1] << 8) | (offsets[offCur + 2] << 16)) + 65793; offCur += 3;
      rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist;
    }

    const start = outPos - dist;
    if (dist >= ml) {
      out.copyWithin(outPos, start, start + ml);
      outPos += ml;
    } else if (dist === 1) {
      out.fill(out[start], outPos, outPos + ml);
      outPos += ml;
    } else {
      for (let m = 0; m < ml; m++) out[outPos++] = out[start + m];
    }
  }
  if (outPos !== expectedLen) throw new Error("FieldLZ outPos mismatch");
  return out;
}

function transposeDecode(input, stride) {
  if (stride <= 1 || input.length < stride) return input.slice();
  const rows = Math.floor(input.length / stride);
  const body = rows * stride;
  const out = new Uint8Array(input.length);
  for (let c = 0; c < stride; c++) {
    const pBase = c * rows;
    for (let r = 0; r < rows; r++) out[r * stride + c] = input[pBase + r];
  }
  out.set(input.subarray(body), body);
  return out;
}

function floatPlaneDecode(input, width, expectedLen) {
  if (width === 4) {
    const count = Math.floor(expectedLen / 4);
    if (count === 0) return input.slice();
    const signBytes = Math.ceil(count / 8);
    const exps = input.subarray(0, count);
    const signs = input.subarray(count, count + signBytes);
    let off = count + signBytes;
    const m2 = input.subarray(off, off + count); off += count;
    const m1 = input.subarray(off, off + count); off += count;
    const m0 = input.subarray(off, off + count); off += count;
    const out = new Uint8Array(expectedLen);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < count; i++) {
      const sign = (signs[i >>> 3] >>> (i & 7)) & 1;
      const w = ((sign << 31) | (exps[i] << 23) | ((m2[i] & 0x7F) << 16) | (m1[i] << 8) | m0[i]) >>> 0;
      dv.setUint32(i * 4, w, true);
    }
    out.set(input.subarray(off), count * 4);
    return out;
  } else {
    const count = Math.floor(expectedLen / 8);
    const body = count * 8;
    const out = new Uint8Array(expectedLen);
    for (let i = 0; i < count; i++) {
      for (let p = 0; p < 8; p++) out[i * 8 + (7 - p)] = input[p * count + i];
    }
    out.set(input.subarray(body), body);
    return out;
  }
}

function deltaDecode(input, wordBytes, strideElems) {
  const stride = Math.max(1, strideElems);
  const out = input.slice();
  const dv = new DataView(out.buffer);
  if (wordBytes === 1) {
    for (let i = stride; i < out.length; i++) out[i] = (out[i] + out[i - stride]) & 0xFF;
  } else if (wordBytes === 2) {
    const n = Math.floor(out.length / 2);
    for (let i = stride; i < n; i++) dv.setUint16(i * 2, (dv.getUint16(i * 2, true) + dv.getUint16((i - stride) * 2, true)) & 0xFFFF, true);
  } else if (wordBytes === 4) {
    const n = Math.floor(out.length / 4);
    for (let i = stride; i < n; i++) dv.setUint32(i * 4, (dv.getUint32(i * 4, true) + dv.getUint32((i - stride) * 4, true)) >>> 0, true);
  } else if (wordBytes === 8) {
    const n = Math.floor(out.length / 8);
    for (let i = stride; i < n; i++) dv.setBigUint64(i * 8, (dv.getBigUint64(i * 8, true) + dv.getBigUint64((i - stride) * 8, true)) & MASK64, true);
  }
  return out;
}

function zigZagBufDecode(input, wordBytes) {
  const out = input.slice();
  const dv = new DataView(out.buffer);
  if (wordBytes === 1) {
    for (let i = 0; i < out.length; i++) out[i] = ((out[i] >>> 1) ^ (-(out[i] & 1))) & 0xFF;
  } else if (wordBytes === 2) {
    for (let i = 0; i + 2 <= out.length; i += 2) { const v = dv.getUint16(i, true); dv.setInt16(i, (v >>> 1) ^ (-(v & 1)), true); }
  } else if (wordBytes === 4) {
    for (let i = 0; i + 4 <= out.length; i += 4) { const v = dv.getUint32(i, true); dv.setInt32(i, (v >>> 1) ^ (-(v & 1)), true); }
  } else if (wordBytes === 8) {
    for (let i = 0; i + 8 <= out.length; i += 8) dv.setBigInt64(i, zigZagDecodeBig(dv.getBigUint64(i, true)), true);
  }
  return out;
}

function xorPrevDecode(input, stride) {
  const s = Math.max(1, stride);
  const out = input.slice();
  for (let i = s; i < out.length; i++) out[i] ^= out[i - s];
  return out;
}

function rleZeroDecode(input, expectedLen) {
  const out = new Uint8Array(expectedLen);
  let pos = 0;
  const st = { cur: 0 };
  while (st.cur < input.length) {
    const b = input[st.cur++];
    if (b === 0) pos += readVarintNum(input, st) + 1;
    else out[pos++] = b;
  }
  return out;
}

function bitpackDecode(packed, bits, expectedLen) {
  const perByte = 8 / bits;
  const mask = (1 << bits) - 1;
  const out = new Uint8Array(expectedLen);
  for (let i = 0; i < expectedLen; i++) {
    out[i] = (packed[Math.floor(i / perByte)] >>> ((i % perByte) * bits)) & mask;
  }
  return out;
}

function dictGatherDecode(dictBlob, indexStream, expectedLen) {
  const dst = { cur: 0 };
  const count = dictBlob.length === 0 ? 0 : readVarintNum(dictBlob, dst);
  const entries = [];
  for (let i = 0; i < count; i++) {
    const len = readVarintNum(dictBlob, dst);
    entries.push(dictBlob.subarray(dst.cur, dst.cur + len));
    dst.cur += len;
  }
  const out = new Uint8Array(expectedLen);
  let pos = 0;
  const ist = { cur: 0 };
  while (ist.cur < indexStream.length) {
    const e = entries[readVarintNum(indexStream, ist)];
    out.set(e, pos); pos += e.length;
  }
  return out;
}

const POW10_BIG = [1n, 10n, 100n, 1000n, 10000n, 100000n, 1000000n, 10000000n, 100000000n, 1000000000n];

function stitchMaskDecode(skeleton, tags, intDeltas, floatScales, floatDeltas, dictIds, dictBlob, expectedLen) {
  const dst = { cur: 0 };
  const dCount = dictBlob.length === 0 ? 0 : readVarintNum(dictBlob, dst);
  const dict = [];
  for (let i = 0; i < dCount; i++) {
    const len = readVarintNum(dictBlob, dst);
    dict.push(dictBlob.subarray(dst.cur, dst.cur + len));
    dst.cur += len;
  }

  const out = new Uint8Array(expectedLen);
  let outPos = 0, tagIdx = 0, fscur = 0;
  const ist = { cur: 0 }, fdst = { cur: 0 }, idst = { cur: 0 };
  const prevInts = Array.from({ length: 8 }, () => new Array(16).fill(0n));
  const prevFloats = Array.from({ length: 8 }, () => new Array(16).fill(0n));
  let colSlot = 0, lineHash = 0, lockedCtx = -1;
  const enc = new TextEncoder();

  for (let i = 0; i < skeleton.length; i++) {
    const b = skeleton[i];
    if (b === 10 || b === 13) { colSlot = 0; lineHash = 0; lockedCtx = -1; out[outPos++] = b; continue; }
    if (b !== 0) {
      if (lockedCtx === -1) lineHash = (Math.imul(lineHash, 31) + b) >>> 0;
      out[outPos++] = b;
      continue;
    }
    const tag = tags[tagIdx++];
    if (tag === 0) {
      out[outPos++] = 0;
    } else if (tag === 1) {
      if (lockedCtx === -1) lockedCtx = ((lineHash ^ (lineHash >>> 4)) & 7);
      const slot = colSlot & 15;
      const val = wrapAddI64(prevInts[lockedCtx][slot], zigZagDecodeBig(readVarintBig(intDeltas, ist)));
      prevInts[lockedCtx][slot] = val;
      const bytes = enc.encode(val.toString());
      out.set(bytes, outPos); outPos += bytes.length; colSlot++;
    } else if (tag === 2) {
      const scale = floatScales[fscur++];
      if (lockedCtx === -1) lockedCtx = ((lineHash ^ (lineHash >>> 4)) & 7);
      const slot = colSlot & 15;
      const val = wrapAddI64(prevFloats[lockedCtx][slot], zigZagDecodeBig(readVarintBig(floatDeltas, fdst)));
      prevFloats[lockedCtx][slot] = val;
      const neg = val < 0n;
      const abs = neg ? -val : val;
      const p10 = POW10_BIG[scale];
      const str = (neg ? "-" : "") + (abs / p10).toString() + "." + (abs % p10).toString().padStart(scale, "0");
      const bytes = enc.encode(str);
      out.set(bytes, outPos); outPos += bytes.length; colSlot++;
    } else if (tag === 3) {
      if (lockedCtx === -1) lockedCtx = ((lineHash ^ (lineHash >>> 4)) & 7);
      const tok = dict[readVarintNum(dictIds, idst)];
      out.set(tok, outPos); outPos += tok.length; colSlot++;
    } else {
      throw new Error("Invalid StitchMask tag " + tag);
    }
  }
  if (outPos !== expectedLen) throw new Error("StitchMask output mismatch");
  return out;
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function paeth2dDecode(filters, pixels, bpp, stride, emitPrefix) {
  const rows = filters.length;
  const outRow = stride + (emitPrefix ? 1 : 0);
  const out = new Uint8Array(rows * outRow);
  const prev = new Uint8Array(stride);
  const cur = new Uint8Array(stride);
  for (let r = 0; r < rows; r++) {
    const f = filters[r];
    const sBase = r * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? cur[x - bpp] : 0, b = prev[x], c = x >= bpp ? prev[x - bpp] : 0;
      const v = pixels[sBase + x];
      if (f === 0) cur[x] = v;
      else if (f === 1) cur[x] = (v + a) & 0xFF;
      else if (f === 2) cur[x] = (v + b) & 0xFF;
      else if (f === 3) cur[x] = (v + ((a + b) >>> 1)) & 0xFF;
      else cur[x] = (v + paethPredictor(a, b, c)) & 0xFF;
    }
    const dBase = r * outRow;
    if (emitPrefix) { out[dBase] = f; out.set(cur, dBase + 1); }
    else out.set(cur, dBase);
    prev.set(cur);
  }
  return out;
}

function pngApplyFilters(filters, rawPixels, bpp, stride) {
  const rows = filters.length;
  const out = new Uint8Array(rows * (1 + stride));
  const prev = new Uint8Array(stride);
  for (let r = 0; r < rows; r++) {
    const f = filters[r];
    const cur = rawPixels.subarray(r * stride, (r + 1) * stride);
    const dBase = r * (1 + stride);
    out[dBase] = f;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? cur[x - bpp] : 0, b = prev[x], c = x >= bpp ? prev[x - bpp] : 0;
      let pred = 0;
      if (f === 1) pred = a;
      else if (f === 2) pred = b;
      else if (f === 3) pred = (a + b) >>> 1;
      else if (f === 4) pred = paethPredictor(a, b, c);
      out[dBase + 1 + x] = (cur[x] - pred) & 0xFF;
    }
    prev.set(cur);
  }
  return out;
}

function ycocg8Decode(pixels, channels) {
  const out = pixels.slice();
  if (channels !== 3 && channels !== 4) return out;
  for (let i = 0; i + channels <= out.length; i += channels) {
    const y = out[i], cg = out[i + 1], cb = out[i + 2];
    const g = (y - (((cg + cb) & 0xFF) >>> 2)) & 0xFF;
    out[i] = (cg + g) & 0xFF; out[i + 1] = g; out[i + 2] = (cb + g) & 0xFF;
  }
  return out;
}

function bcjX86Decode(input) {
  const out = input.slice();
  const dv = new DataView(out.buffer);
  let i = 0;
  while (i + 5 <= out.length) {
    if (out[i] === 0xE8 || out[i] === 0xE9) {
      dv.setUint32(i + 1, (dv.getUint32(i + 1, true) - (i + 5)) >>> 0, true);
      i += 5;
    } else i++;
  }
  return out;
}

function bcjArm64Decode(input) {
  const out = input.slice();
  const dv = new DataView(out.buffer);
  const words = Math.floor(out.length / 4);
  for (let w = 0; w < words; w++) {
    const insn = dv.getUint32(w * 4, true);
    if ((insn & 0xFC000000) >>> 0 === 0x94000000) {
      dv.setUint32(w * 4, (0x94000000 | (((insn & 0x03FFFFFF) - w) & 0x03FFFFFF)) >>> 0, true);
    }
  }
  return out;
}

// 0x11: ReplayDeflate (11-profile ReferenceLzPredictor + Tag 4 chain-rank + Baseline JPEG 10-stream replay)
const LEN_BASE = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
const LEN_EXTRA = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
const DIST_BASE = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
const DIST_EXTRA = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];
const CL_ORDER = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];
const PRED_PROFILES = [
  [4, 0, 258, 4, false, 3],
  [8, 0, 258, 6, false, 3],
  [16, 8, 32, 258, false, 3],
  [128, 32, 128, 258, false, 3],
  [512, 258, 258, 258, false, 3],
  [64, 16, 64, 258, false, 3],
  [32, 16, 64, 258, true, 4],
  [128, 64, 258, 258, true, 4],
  [128, 32, 128, 258, false, 6],
  [512, 258, 258, 258, false, 6],
  [16, 8, 32, 258, false, 6]
];

class RefLzPredictor {
  constructor(profileId) {
    const p = PRED_PROFILES[Math.min(profileId, PRED_PROFILES.length - 1)];
    this.chainDepth = p[0];
    this.lazyLimit = p[1];
    this.niceLen = p[2];
    this.maxInsertLen = p[3];
    this.useHash4 = p[4];
    this.minAcceptLen = p[5];
    this.head = new Int32Array(32768).fill(-1);
    this.prev = new Int32Array(32768).fill(-1);
    this.pos = 0;
  }
  hashAt(data, p) {
    if (this.useHash4) {
      if (p + 4 <= data.length) {
        const v = (data[p] | (data[p + 1] << 8) | (data[p + 2] << 16) | (data[p + 3] << 24)) >>> 0;
        return (Math.imul(v, 0x1E35A7BD) >>> 17) & 0x7FFF;
      }
      return 0;
    }
    return (((data[p] << 10) ^ (data[p + 1] << 5) ^ data[p + 2]) & 0x7FFF);
  }
  bestMatchAt(data, p, end) {
    const minM = this.useHash4 ? 4 : 3;
    if (p + minM > end) return null;
    const maxLen = Math.min(258, end - p);
    let cand = this.head[this.hashAt(data, p)];
    let bestLen = minM - 1, bestDist = 0, steps = 0;
    while (cand >= 0 && steps < this.chainDepth) {
      const dist = p - cand;
      if (dist <= 0 || dist > 32768) break;
      const chk = Math.min(bestLen, maxLen - 1);
      if (data[cand + chk] === data[p + chk] &&
          data[cand] === data[p] && data[cand + 1] === data[p + 1] && data[cand + 2] === data[p + 2] &&
          (!this.useHash4 || data[cand + 3] === data[p + 3])) {
        let ml = minM;
        while (ml < maxLen && data[cand + ml] === data[p + ml]) ml++;
        if (ml > bestLen) {
          bestLen = ml; bestDist = dist;
          if (bestLen >= this.niceLen || bestLen === maxLen) break;
        }
      }
      const next = this.prev[cand & 0x7FFF];
      if (next >= cand) break;
      cand = next; steps++;
    }
    if (bestLen >= this.minAcceptLen && bestLen >= minM && !(bestLen === 3 && bestDist > 4096)) {
      return { len: bestLen, dist: bestDist };
    }
    return null;
  }
  distAtChainRank(data, targetRank) {
    const p = this.pos;
    let cand = this.head[this.hashAt(data, p)];
    let rank = 0;
    while (cand >= 0 && rank <= targetRank) {
      const dist = p - cand;
      if (dist <= 0 || dist > 32768) break;
      if (rank === targetRank) return dist;
      const next = this.prev[cand & 0x7FFF];
      if (next >= cand) break;
      cand = next; rank++;
    }
    throw new Error("Missing ReplayDeflate chain rank");
  }
  predict(data, blockEnd) {
    const p = this.pos;
    const m = this.bestMatchAt(data, p, blockEnd);
    if (m) {
      if (m.len < this.lazyLimit && p + 1 < blockEnd) {
        const nm = this.bestMatchAt(data, p + 1, blockEnd);
        if (nm && nm.len > m.len) return { lit: data[p] };
      }
      return { len: m.len, dist: m.dist, alt258: false };
    }
    return { lit: data[p] };
  }
  advance(data, stepBytes) {
    const limit = Math.max(0, data.length - (this.useHash4 ? 3 : 2));
    if (stepBytes > this.maxInsertLen) {
      const p = this.pos;
      if (p < limit) {
        const h = this.hashAt(data, p);
        this.prev[p & 0x7FFF] = this.head[h];
        this.head[h] = p;
      }
      this.pos += stepBytes;
      return;
    }
    for (let s = 0; s < stepBytes; s++) {
      const p = this.pos;
      if (p < limit) {
        const h = this.hashAt(data, p);
        this.prev[p & 0x7FFF] = this.head[h];
        this.head[h] = p;
      }
      this.pos++;
    }
  }
}

class BitWriter {
  constructor(cap) {
    this.buf = new Uint8Array(Math.max(64, cap));
    this.len = 0; this.bitBuf = 0; this.bitCount = 0;
  }
  ensure(extra) {
    if (this.len + extra > this.buf.length) {
      const next = new Uint8Array(Math.max(this.buf.length * 2, this.len + extra + 64));
      next.set(this.buf.subarray(0, this.len));
      this.buf = next;
    }
  }
  writeBits(val, nbits) {
    if (nbits === 0) return;
    const mask = nbits === 32 ? 0xFFFFFFFF : ((1 << nbits) - 1);
    let v = (val & mask) >>> 0, rem = nbits;
    while (rem > 0) {
      const take = Math.min(rem, 16);
      this.bitBuf |= ((v & ((1 << take) - 1)) << this.bitCount);
      this.bitCount += take; v >>>= take; rem -= take;
      while (this.bitCount >= 8) {
        this.ensure(1);
        this.buf[this.len++] = this.bitBuf & 0xFF;
        this.bitBuf >>>= 8; this.bitCount -= 8;
      }
    }
  }
  padToByteWith(padBits) {
    const rem = this.bitCount & 7;
    if (rem !== 0) this.writeBits(padBits, 8 - rem);
  }
  writeBytesAligned(bytes) {
    this.ensure(bytes.length);
    this.buf.set(bytes, this.len); this.len += bytes.length;
  }
  finishWithTail(tailPadBits, tailPadLen) {
    if (tailPadLen > 0) this.writeBits(tailPadBits, tailPadLen);
    if (this.bitCount > 0) { this.ensure(1); this.buf[this.len++] = this.bitBuf & 0xFF; }
    return this.buf.subarray(0, this.len);
  }
}

function revBits16(code, len) {
  let rev = 0, c = code;
  for (let i = 0; i < len; i++) { rev = (rev << 1) | (c & 1); c >>>= 1; }
  return rev;
}

function buildCanonicalCodes(lengths) {
  const blCount = new Uint16Array(16);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const nextCode = new Uint16Array(16);
  let code = 0;
  for (let bits = 1; bits <= 15; bits++) { code = (code + blCount[bits - 1]) << 1; nextCode[bits] = code; }
  const codes = new Uint16Array(lengths.length), lens = new Uint8Array(lengths.length);
  for (let sym = 0; sym < lengths.length; sym++) {
    const l = lengths[sym];
    if (l > 0) { codes[sym] = revBits16(nextCode[l]++, l); lens[sym] = l; }
  }
  return { codes, lens };
}

function encodeLenSym(len, alt258) {
  if (len === 258) return alt258 ? [284, 31, 5] : [285, 0, 0];
  for (let i = 0; i < 28; i++) if (len >= LEN_BASE[i] && len < LEN_BASE[i + 1]) return [257 + i, len - LEN_BASE[i], LEN_EXTRA[i]];
  return [285, 0, 0];
}

function encodeDistSym(dist) {
  for (let i = 0; i < 30; i++) {
    const end = i + 1 < 30 ? DIST_BASE[i + 1] : 32769;
    if (dist >= DIST_BASE[i] && dist < end) return [i, dist - DIST_BASE[i], DIST_EXTRA[i]];
  }
  return [29, dist - DIST_BASE[29], DIST_EXTRA[29]];
}

function replayRawDeflate(plaintext, recipe, st) {
  const profileId = recipe[st.cur++];
  const numBlocks = readVarintNum(recipe, st);
  const pred = new RefLzPredictor(profileId);
  const bw = new BitWriter(Math.floor(plaintext.length / 2) + 64);

  for (let b = 0; b < numBlocks; b++) {
    const bhdr = recipe[st.cur++];
    const bfinal = bhdr & 1, btype = (bhdr >>> 1) & 3;
    const blockPlainLen = readVarintNum(recipe, st);
    const blockEnd = pred.pos + blockPlainLen;

    bw.writeBits(bfinal, 1); bw.writeBits(btype, 2);

    if (btype === 0) {
      const padBits = recipe[st.cur++];
      const nlenXor = recipe[st.cur] | (recipe[st.cur + 1] << 8); st.cur += 2;
      bw.padToByteWith(padBits);
      const len16 = blockPlainLen & 0xFFFF, nlen16 = ((~len16) & 0xFFFF) ^ nlenXor;
      bw.writeBytesAligned(new Uint8Array([len16 & 0xFF, len16 >>> 8, nlen16 & 0xFF, nlen16 >>> 8]));
      bw.writeBytesAligned(plaintext.subarray(pred.pos, blockEnd));
      pred.advance(plaintext, blockPlainLen);
      continue;
    }

    let litTab, distTab;
    if (btype === 1) {
      const ll = new Uint8Array(288);
      ll.fill(8, 0, 144); ll.fill(9, 144, 256); ll.fill(7, 256, 280); ll.fill(8, 280, 288);
      litTab = buildCanonicalCodes(ll);
      distTab = buildCanonicalCodes(new Uint8Array(32).fill(5));
    } else {
      const hlit = recipe[st.cur++] + 257, hdist = recipe[st.cur++] + 1, hclen = recipe[st.cur++] + 4;
      bw.writeBits(hlit - 257, 5); bw.writeBits(hdist - 1, 5); bw.writeBits(hclen - 4, 4);
      const clLens = new Uint8Array(19);
      for (let i = 0; i < hclen; i++) { const l = recipe[st.cur++]; clLens[CL_ORDER[i]] = l; bw.writeBits(l, 3); }
      const clTab = buildCanonicalCodes(clLens);
      const rleOps = readVarintNum(recipe, st);
      const allLens = [];
      for (let r = 0; r < rleOps; r++) {
        const sym = recipe[st.cur++];
        bw.writeBits(clTab.codes[sym], clTab.lens[sym]);
        if (sym <= 15) allLens.push(sym);
        else if (sym === 16) { const ex = recipe[st.cur++]; bw.writeBits(ex, 2); const pv = allLens[allLens.length - 1]; for (let k = 0; k < 3 + ex; k++) allLens.push(pv); }
        else if (sym === 17) { const ex = recipe[st.cur++]; bw.writeBits(ex, 3); for (let k = 0; k < 3 + ex; k++) allLens.push(0); }
        else { const ex = recipe[st.cur++]; bw.writeBits(ex, 7); for (let k = 0; k < 11 + ex; k++) allLens.push(0); }
      }
      litTab = buildCanonicalCodes(Uint8Array.from(allLens.slice(0, hlit)));
      distTab = buildCanonicalCodes(Uint8Array.from(allLens.slice(hlit)));
    }

    let pendingHits = readVarintNum(recipe, st);
    while (pred.pos < blockEnd) {
      const guess = pred.predict(plaintext, blockEnd);
      let tok;
      if (pendingHits > 0) {
        pendingHits--; tok = guess;
      } else {
        const tag = recipe[st.cur++];
        if (tag === 0) tok = { lit: plaintext[pred.pos] };
        else if (tag === 1) {
          const dlen = Number(zigZagDecodeBig(readVarintBig(recipe, st)));
          tok = { len: guess.len + dlen, dist: guess.dist, alt258: false };
        } else if (tag === 2 || tag === 3) {
          const len = recipe[st.cur++] + 3;
          const dist = readVarintNum(recipe, st) + 1;
          tok = { len, dist, alt258: tag === 3 };
        } else if (tag === 4) {
          const packed = recipe[st.cur++];
          const rank = packed >>> 4, lenCode = packed & 0x0F;
          const len = lenCode < 15 ? (3 + lenCode) : (18 + readVarintNum(recipe, st));
          const dist = pred.distAtChainRank(plaintext, rank);
          tok = { len, dist, alt258: false };
        } else {
          throw new Error("Unknown ReplayDeflate tag " + tag);
        }
        const step = tok.lit !== undefined ? 1 : tok.len;
        if (pred.pos + step < blockEnd) pendingHits = readVarintNum(recipe, st);
      }

      if (tok.lit !== undefined) {
        bw.writeBits(litTab.codes[tok.lit], litTab.lens[tok.lit]);
        pred.advance(plaintext, 1);
      } else {
        const [lsym, lextra, lbits] = encodeLenSym(tok.len, tok.alt258);
        bw.writeBits(litTab.codes[lsym], litTab.lens[lsym]); bw.writeBits(lextra, lbits);
        const [dsym, dextra, dbits] = encodeDistSym(tok.dist);
        bw.writeBits(distTab.codes[dsym], distTab.lens[dsym]); bw.writeBits(dextra, dbits);
        pred.advance(plaintext, tok.len);
      }
    }
    bw.writeBits(litTab.codes[256], litTab.lens[256]);
  }
  const tailPadBits = recipe[st.cur++], tailPadLen = recipe[st.cur++];
  return bw.finishWithTail(tailPadBits, tailPadLen);
}

// Baseline JPEG 10-Stream Reconstructor
function parseJpegPrefix(prefix) {
  let i = 2, width = 0, height = 0, maxH = 1, maxV = 1, restartInterval = 0;
  const sofComps = [], scanComps = [];
  const dcTables = [null, null, null, null], acTables = [null, null, null, null];

  while (i < prefix.length) {
    while (i < prefix.length && prefix[i] === 0xFF) i++;
    if (i >= prefix.length) break;
    const m = prefix[i++];
    if (m === 0xD8 || m === 0x01 || (m >= 0xD0 && m <= 0xD7)) continue;
    const segLen = (prefix[i] << 8) | prefix[i + 1];
    const seg = prefix.subarray(i + 2, i + segLen);
    i += segLen;

    if (m === 0xC0) {
      height = (seg[1] << 8) | seg[2];
      width = (seg[3] << 8) | seg[4];
      const ncomp = seg[5];
      for (let c = 0; c < ncomp; c++) {
        const cid = seg[6 + c * 3], hv = seg[6 + c * 3 + 1];
        const h = hv >>> 4, v = hv & 0x0F;
        maxH = Math.max(maxH, h); maxV = Math.max(maxV, v);
        sofComps.push({ cid, h, v });
      }
    } else if (m === 0xC4) {
      let p = 0;
      while (p < seg.length) {
        const tc = (seg[p] >>> 4) & 0x0F, th = seg[p] & 0x0F;
        const counts = seg.subarray(p + 1, p + 17); p += 17;
        let tot = 0; for (let b = 0; b < 16; b++) tot += counts[b];
        const syms = seg.subarray(p, p + tot); p += tot;
        const codes = new Uint16Array(256), lens = new Uint8Array(256);
        let code = 0, sIdx = 0;
        for (let bits = 1; bits <= 16; bits++) {
          for (let k = 0; k < counts[bits - 1]; k++) {
            const sym = syms[sIdx++];
            codes[sym] = code++; lens[sym] = bits;
          }
          code <<= 1;
        }
        if (tc === 0) dcTables[th] = { codes, lens };
        else acTables[th] = { codes, lens };
      }
    } else if (m === 0xDD) {
      restartInterval = (seg[0] << 8) | seg[1];
    } else if (m === 0xDA) {
      const ns = seg[0];
      for (let idx = 0; idx < ns; idx++) {
        const cid = seg[1 + idx * 2], tdTa = seg[1 + idx * 2 + 1];
        const sc = sofComps.find(x => x.cid === cid);
        scanComps.push({
          h: sc.h, v: sc.v, dcTab: tdTa >>> 4, acTab: tdTa & 0x0F, isChroma: idx > 0
        });
      }
    }
  }
  const mcusX = Math.ceil(width / (maxH * 8)), mcusY = Math.ceil(height / (maxV * 8));
  return { restartInterval, scanComps, dcTables, acTables, totalMcus: mcusX * mcusY };
}

class MsbBitReader {
  constructor(buf) { this.buf = buf; this.bytePos = 0; this.bitOff = 0; }
  readBits(n) {
    let acc = 0;
    while (n > 0) {
      const avail = 8 - this.bitOff, take = Math.min(n, avail);
      const bits = (this.buf[this.bytePos] >>> (avail - take)) & ((1 << take) - 1);
      acc = (acc << take) | bits;
      this.bitOff += take;
      if (this.bitOff === 8) { this.bitOff = 0; this.bytePos++; }
      n -= take;
    }
    return acc;
  }
}

class JpegScanWriter {
  constructor(cap) { this.buf = new Uint8Array(Math.max(64, cap)); this.len = 0; this.bitBuf = 0; this.bitCount = 0; }
  ensure(ex) {
    if (this.len + ex > this.buf.length) {
      const nxt = new Uint8Array(Math.max(this.buf.length * 2, this.len + ex + 64));
      nxt.set(this.buf.subarray(0, this.len)); this.buf = nxt;
    }
  }
  writeBitsMsb(val, nbits) {
    if (nbits === 0) return;
    const mask = nbits === 16 ? 0xFFFF : ((1 << nbits) - 1);
    this.bitBuf = ((this.bitBuf << nbits) | (val & mask)) >>> 0;
    this.bitCount += nbits;
    while (this.bitCount >= 8) {
      const shift = this.bitCount - 8;
      const b = (this.bitBuf >>> shift) & 0xFF;
      this.ensure(2);
      this.buf[this.len++] = b;
      if (b === 0xFF) this.buf[this.len++] = 0x00;
      this.bitCount -= 8;
    }
  }
  flushRst(padBits, padLen, rstIdx) {
    if (padLen > 0) this.writeBitsMsb(padBits, padLen);
    this.ensure(2);
    this.buf[this.len++] = 0xFF; this.buf[this.len++] = 0xD0 + (rstIdx & 7);
  }
  finish(tailPadBits, tailPadLen) {
    if (tailPadLen > 0) this.writeBitsMsb(tailPadBits, tailPadLen);
    return this.buf.subarray(0, this.len);
  }
}

function acBandIdx(isChroma, k) {
  if (!isChroma) return k <= 2 ? 0 : (k <= 5 ? 1 : (k <= 15 ? 2 : 3));
  return k <= 5 ? 4 : 5;
}

function replayJpeg10Streams(streams, recipe, expectedLen) {
  const st = { cur: 1 };
  const preLen = readVarintNum(recipe, st);
  const prefix = recipe.subarray(st.cur, st.cur + preLen); st.cur += preLen;
  const sufLen = readVarintNum(recipe, st);
  const suffix = recipe.subarray(st.cur, st.cur + sufLen); st.cur += sufLen;
  const totalMcus = readVarintNum(recipe, st);
  const rstCount = readVarintNum(recipe, st);
  const rstPads = recipe.subarray(st.cur, st.cur + rstCount * 2); st.cur += rstCount * 2;
  const tailPadBits = recipe[st.cur++], tailPadLen = recipe[st.cur++];

  const hdr = parseJpegPrefix(prefix);
  let dcY = 0, dcC = 0, rstIdx = 0;
  const acCurs = [0, 0, 0, 0, 0, 0];
  const signBr = new MsbBitReader(streams[8]), magBr = new MsbBitReader(streams[9]);
  const writer = new JpegScanWriter(Math.max(64, expectedLen - prefix.length - suffix.length));

  for (let mcu = 0; mcu < totalMcus; mcu++) {
    if (hdr.restartInterval > 0 && mcu > 0 && (mcu % hdr.restartInterval) === 0) {
      writer.flushRst(rstPads[rstIdx * 2], rstPads[rstIdx * 2 + 1], rstIdx);
      rstIdx++;
    }
    for (const spec of hdr.scanComps) {
      const dcTab = hdr.dcTables[spec.dcTab], acTab = hdr.acTables[spec.acTab];
      const blocks = spec.h * spec.v;
      for (let b = 0; b < blocks; b++) {
        const ssss = !spec.isChroma ? streams[0][dcY++] : streams[1][dcC++];
        writer.writeBitsMsb(dcTab.codes[ssss], dcTab.lens[ssss]);
        if (ssss > 0) {
          const sign = signBr.readBits(1);
          const tail = ssss > 1 ? magBr.readBits(ssss - 1) : 0;
          writer.writeBitsMsb((sign << (ssss - 1)) | tail, ssss);
        }
        let k = 1;
        while (k <= 63) {
          const bi = acBandIdx(spec.isChroma, k);
          const rs = streams[2 + bi][acCurs[bi]++];
          writer.writeBitsMsb(acTab.codes[rs], acTab.lens[rs]);
          if (rs === 0) break;
          const run = rs >>> 4, sz = rs & 0x0F;
          if (sz > 0) {
            const sign = signBr.readBits(1);
            const tail = sz > 1 ? magBr.readBits(sz - 1) : 0;
            writer.writeBitsMsb((sign << (sz - 1)) | tail, sz);
          }
          k += run + 1;
        }
      }
    }
  }

  const scanBytes = writer.finish(tailPadBits, tailPadLen);
  const out = new Uint8Array(prefix.length + scanBytes.length + suffix.length);
  out.set(prefix, 0);
  out.set(scanBytes, prefix.length);
  out.set(suffix, prefix.length + scanBytes.length);
  if (out.length !== expectedLen) throw new Error("JPEG replay len mismatch");
  return out;
}

function replayDeflateDecode(plaintext, recipe, expectedLen) {
  const env = recipe[0];
  const st = { cur: 1 };
  let out;
  if (env === 1) {
    out = replayRawDeflate(plaintext, recipe, st);
  } else if (env === 2) {
    const hLen = readVarintNum(recipe, st);
    const hdr = recipe.subarray(st.cur, st.cur + hLen); st.cur += hLen;
    const raw = replayRawDeflate(plaintext, recipe, st);
    out = new Uint8Array(hdr.length + raw.length + 4);
    out.set(hdr, 0); out.set(raw, hdr.length);
    new DataView(out.buffer).setUint32(hdr.length + raw.length, adler32(plaintext), false);
  } else if (env === 3) {
    const hLen = readVarintNum(recipe, st);
    const hdr = recipe.subarray(st.cur, st.cur + hLen); st.cur += hLen;
    const raw = replayRawDeflate(plaintext, recipe, st);
    const tLen = readVarintNum(recipe, st);
    const trail = recipe.subarray(st.cur, st.cur + tLen); st.cur += tLen;
    out = new Uint8Array(hdr.length + raw.length + 8 + trail.length);
    out.set(hdr, 0); out.set(raw, hdr.length);
    const dv = new DataView(out.buffer);
    dv.setUint32(hdr.length + raw.length, crc32Ieee(plaintext), true);
    dv.setUint32(hdr.length + raw.length + 4, plaintext.length >>> 0, true);
    out.set(trail, hdr.length + raw.length + 8);
  } else if (env === 4) {
    const preLen = readVarintNum(recipe, st);
    const preIdat = recipe.subarray(st.cur, st.cur + preLen); st.cur += preLen;
    const idatCount = readVarintNum(recipe, st);
    const idatSizes = [];
    for (let i = 0; i < idatCount; i++) idatSizes.push(readVarintNum(recipe, st));
    const postLen = readVarintNum(recipe, st);
    const postIdat = recipe.subarray(st.cur, st.cur + postLen); st.cur += postLen;
    const zhLen = readVarintNum(recipe, st);
    const zhdr = recipe.subarray(st.cur, st.cur + zhLen); st.cur += zhLen;
    const raw = replayRawDeflate(plaintext, recipe, st);

    const zStream = new Uint8Array(zhdr.length + raw.length + 4);
    zStream.set(zhdr, 0); zStream.set(raw, zhdr.length);
    new DataView(zStream.buffer, zStream.byteOffset, zStream.byteLength)
      .setUint32(zhdr.length + raw.length, adler32(plaintext), false);

    out = new Uint8Array(expectedLen);
    const dv = new DataView(out.buffer);
    let pos = 0;
    out.set([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A], pos); pos += 8;
    out.set(preIdat, pos); pos += preIdat.length;
    let zOff = 0;
    const idatTag = new Uint8Array([0x49, 0x44, 0x41, 0x54]);
    for (const sz of idatSizes) {
      const slice = zStream.subarray(zOff, zOff + sz); zOff += sz;
      dv.setUint32(pos, sz, false); pos += 4;
      out.set(idatTag, pos); pos += 4;
      out.set(slice, pos); pos += sz;
      dv.setUint32(pos, crc32Update(crc32Update(0, idatTag), slice), false); pos += 4;
    }
    out.set(postIdat, pos);
  } else if (env === 5) {
    const bst = { cur: 0 };
    const slices = [];
    for (let k = 0; k < 10; k++) {
      const slen = readVarintNum(plaintext, bst);
      slices.push(plaintext.subarray(bst.cur, bst.cur + slen));
      bst.cur += slen;
    }
    out = replayJpeg10Streams(slices, recipe, expectedLen);
  } else {
    throw new Error("Unknown ReplayDeflate envelope " + env);
  }
  if (out.length !== expectedLen) throw new Error("ReplayDeflate len mismatch");
  return out;
}


const CTX_TABS = (() => {
  const hi4 = new Uint8Array(256);
  const lex16 = new Uint8Array(256);
  const mag16 = new Uint8Array(256);
  const vowels = new Set([97, 101, 105, 111, 117]);
  const cons8 = new Set([114, 115, 116, 108, 110, 99, 104, 100]);
  for (let i = 0; i < 256; i++) {
    hi4[i] = i >>> 4;
    if (i === 9 || i === 10 || i === 13) lex16[i] = 1;
    else if (i < 32) lex16[i] = 0;
    else if (i === 32) lex16[i] = 2;
    else if (i === 60 || i === 62) lex16[i] = 3;
    else if (i === 47 || i === 61) lex16[i] = 4;
    else if (i === 34 || i === 39) lex16[i] = 5;
    else if (i >= 48 && i <= 57) lex16[i] = 6;
    else if (i >= 65 && i <= 90) lex16[i] = 7;
    else if (vowels.has(i)) lex16[i] = 8;
    else if (cons8.has(i)) lex16[i] = 9;
    else if (i >= 97 && i <= 122) lex16[i] = 10;
    else if (i < 128) lex16[i] = 11;
    else if (i >= 0xC0 && i <= 0xDF) lex16[i] = 12;
    else if (i >= 0xE0 && i <= 0xEF) lex16[i] = 13;
    else if (i >= 0x80 && i <= 0x9F) lex16[i] = 14;
    else lex16[i] = 15;

    const mag = i < 128 ? i : (256 - i);
    const neg = i >= 128 ? 1 : 0;
    if (mag === 0) mag16[i] = 0;
    else if (mag === 1) mag16[i] = 1 + neg;
    else if (mag === 2) mag16[i] = 3 + neg;
    else if (mag <= 4) mag16[i] = 5 + neg;
    else if (mag <= 8) mag16[i] = 7 + neg;
    else if (mag <= 16) mag16[i] = 9 + neg;
    else if (mag <= 32) mag16[i] = 11 + neg;
    else if (mag <= 64) mag16[i] = 13;
    else mag16[i] = 14 + neg;
  }
  return [hi4, lex16, mag16];
})();

function contextTableForMode(mode) {
  return mode === 0 ? CTX_TABS[0] : (mode === 1 ? CTX_TABS[1] : CTX_TABS[2]);
}

function contextRansDecode(input, mode, expectedLen) {
  if (input.length < 2) throw new Error("ContextRans truncated");
  const activeMask = input[0] | (input[1] << 8);
  if (expectedLen === 0) return new Uint8Array(0);
  const st = { cur: 2 };
  const buckets = new Array(16);
  let sumRaw = 0;
  for (let c = 0; c < 16; c++) {
    if ((activeMask & (1 << c)) !== 0) {
      const rawLen = readVarintNum(input, st);
      const compLen = readVarintNum(input, st);
      buckets[c] = ransDecode4x(input.subarray(st.cur, st.cur + compLen), rawLen);
      st.cur += compLen;
      sumRaw += rawLen;
    } else {
      buckets[c] = new Uint8Array(0);
    }
  }
  if (sumRaw !== expectedLen) throw new Error("ContextRans length mismatch");
  const tab = contextTableForMode(mode);
  const curs = new Int32Array(16);
  const out = new Uint8Array(expectedLen);
  let prev = 0;
  for (let i = 0; i < expectedLen; i++) {
    const c = tab[prev];
    const b = buckets[c][curs[c]++];
    out[i] = b;
    prev = b;
  }
  return out;
}

function unpackMultiRansBuckets(input, expectedCount) {
  const st = { cur: 0 };
  const count = readVarintNum(input, st);
  if (count !== expectedCount) throw new Error("Multi-rANS count mismatch");
  const mask = (input[st.cur] | (input[st.cur + 1] << 8) | (input[st.cur + 2] << 16) | (input[st.cur + 3] << 24)) >>> 0;
  st.cur += 4;
  const out = new Array(count);
  for (let i = 0; i < count; i++) {
    if ((mask & (1 << i)) !== 0) {
      const rawLen = readVarintNum(input, st);
      const compLen = readVarintNum(input, st);
      out[i] = ransDecode4x(input.subarray(st.cur, st.cur + compLen), rawLen);
      st.cur += compLen;
    } else {
      out[i] = new Uint8Array(0);
    }
  }
  return out;
}

class LsbBitReaderJS {
  constructor(buf) { this.buf = buf; this.pos = 0; this.acc = 0n; this.bits = 0; }
  read(nbits) {
    if (nbits === 0) return 0;
    while (this.bits < nbits) {
      if (this.pos >= this.buf.length) throw new Error("LsbBitReader EOF");
      this.acc |= BigInt(this.buf[this.pos++]) << BigInt(this.bits);
      this.bits += 8;
    }
    const mask = (1n << BigInt(nbits)) - 1n;
    const v = Number(this.acc & mask);
    this.acc >>= BigInt(nbits);
    this.bits -= nbits;
    return v >>> 0;
  }
}

function decodeDistSlotHeaderJS(slot) {
  if (slot < 4) return [slot, 0];
  if (slot >= 50) throw new Error("FieldLz v2 invalid distance slot " + slot);
  const bits = slot >>> 1;
  const mid = slot & 1;
  const nExtra = bits - 1;
  const base = ((2 | mid) * (1 << nExtra)) >>> 0;
  return [base, nExtra];
}

function fieldLzDecodeV2(literals, tokens, extras, distSlots, distExtraBits, expectedLen) {
  const out = new Uint8Array(expectedLen);
  let outPos = 0, litCur = 0, slotCur = 0;
  const extSt = { cur: 0 };
  const br = new LsbBitReaderJS(distExtraBits);
  const rep = [1, 4, 8, 16];

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const litCode = (tok >>> 6) & 3;
    const offCode = (tok >>> 3) & 7;
    const mlCode = tok & 7;
    const litLen = litCode < 3 ? litCode : (3 + readVarintNum(extras, extSt));
    if (litLen > 0) {
      out.set(literals.subarray(litCur, litCur + litLen), outPos);
      litCur += litLen; outPos += litLen;
    }
    if (offCode === 7) break;
    const ml = mlCode < 7 ? (3 + mlCode) : (10 + readVarintNum(extras, extSt));
    let dist;
    if (offCode === 0) dist = rep[0];
    else if (offCode <= 3) {
      dist = rep[offCode];
      for (let k = offCode; k > 0; k--) rep[k] = rep[k - 1];
      rep[0] = dist;
    } else if (offCode === 4) {
      const [base, nb] = decodeDistSlotHeaderJS(distSlots[slotCur++]);
      dist = base + br.read(nb) + 1;
      rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist;
    } else throw new Error("Invalid FieldLz v2 offCode " + offCode);

    let src = outPos - dist;
    for (let k = 0; k < ml; k++) out[outPos++] = out[src++];
  }
  if (outPos !== expectedLen) throw new Error("FieldLz v2 length mismatch");
  return out;
}

function fieldLzDecodeV2TrueCtx(litPacked16, ctxMode, tokens, extras, distSlots, distExtraBits, expectedLen) {
  const litBuckets = unpackMultiRansBuckets(litPacked16, 16);
  const tab = contextTableForMode(ctxMode);
  const litCurs = new Int32Array(16);
  const out = new Uint8Array(expectedLen);
  let outPos = 0, slotCur = 0;
  const extSt = { cur: 0 };
  const br = new LsbBitReaderJS(distExtraBits);
  const rep = [1, 4, 8, 16];

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const litCode = (tok >>> 6) & 3;
    const offCode = (tok >>> 3) & 7;
    const mlCode = tok & 7;
    const litLen = litCode < 3 ? litCode : (3 + readVarintNum(extras, extSt));
    for (let k = 0; k < litLen; k++) {
      const prevB = outPos > 0 ? out[outPos - 1] : 0;
      const c = tab[prevB];
      out[outPos++] = litBuckets[c][litCurs[c]++];
    }
    if (offCode === 7) break;
    const ml = mlCode < 7 ? (3 + mlCode) : (10 + readVarintNum(extras, extSt));
    let dist;
    if (offCode === 0) dist = rep[0];
    else if (offCode <= 3) {
      dist = rep[offCode];
      for (let k = offCode; k > 0; k--) rep[k] = rep[k - 1];
      rep[0] = dist;
    } else if (offCode === 4) {
      const [base, nb] = decodeDistSlotHeaderJS(distSlots[slotCur++]);
      dist = base + br.read(nb) + 1;
      rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist;
    } else throw new Error("Invalid FieldLz mode 2 offCode " + offCode);

    let src = outPos - dist;
    for (let k = 0; k < ml; k++) out[outPos++] = out[src++];
  }
  if (outPos !== expectedLen) throw new Error("FieldLz mode 2 length mismatch");
  return out;
}

function zzDecodeI32JS(u) { return ((u >>> 1) ^ (-(u & 1))) | 0; }
function acBand4JS(k) { return k <= 2 ? 0 : (k <= 9 ? 1 : (k <= 27 ? 2 : 3)); }
function readCoeffSymJS(sym, bits) {
  if (sym <= 30) return sym;
  const code = sym - 31;
  const bl = (code >>> 2) + 5;
  const top2 = code & 3;
  const sh = bl - 3;
  return (((4 | top2) << sh) | bits.read(sh)) >>> 0;
}

function dctSpatialDecode(dcPacked, eobPacked, acPacked, eobNzPacked, extraBits, bw, bh, expectedLen) {
  const totalBlocks = bw * bh;
  if (totalBlocks * 128 !== expectedLen) throw new Error("DctSpatial length mismatch");
  const dcB = unpackMultiRansBuckets(dcPacked, 4);
  const eobB = unpackMultiRansBuckets(eobPacked, 8);
  const acB = unpackMultiRansBuckets(acPacked, 16);
  const eobNzB = unpackMultiRansBuckets(eobNzPacked, 4);
  const bits = new LsbBitReaderJS(extraBits);
  const dcC = new Int32Array(4), eobC = new Int32Array(8), acC = new Int32Array(16), enzC = new Int32Array(4);
  const grid = new Int16Array(totalBlocks * 64);
  const eobGrid = new Uint8Array(totalBlocks);

  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      const bIdx = by * bw + bx;
      const base = bIdx * 64;
      let predDc = 0, dctx = 2;
      if (bx > 0 && by > 0) {
        const wb = (by * bw + (bx - 1)) * 64;
        const nb = ((by - 1) * bw + bx) * 64;
        const nwb = ((by - 1) * bw + (bx - 1)) * 64;
        const w = grid[wb] - (grid[wb + 1] >> 2);
        const n = grid[nb] - (grid[nb + 2] >> 2);
        const nw = grid[nwb];
        const lo = w < n ? w : n, hi = w < n ? n : w;
        predDc = nw >= hi ? lo : (nw <= lo ? hi : (w + n - nw));
        const grad = Math.abs(w - n);
        dctx = grad <= 2 ? 0 : (grad <= 8 ? 1 : (grad <= 24 ? 2 : 3));
      } else if (bx > 0) {
        predDc = grid[(by * bw + (bx - 1)) * 64]; dctx = 1;
      } else if (by > 0) {
        predDc = grid[((by - 1) * bw + bx) * 64]; dctx = 1;
      }
      const dsym = dcB[dctx][dcC[dctx]++];
      let dzz;
      if (dsym < 64) dzz = dsym;
      else { const sh = (dsym - 64) - 1; dzz = ((1 << sh) | bits.read(sh)) >>> 0; }
      const dr = zzDecodeI32JS(dzz);
      grid[base] = predDc + dr;

      const ne = by > 0 ? eobGrid[(by - 1) * bw + bx] : 0;
      const we = bx > 0 ? eobGrid[by * bw + (bx - 1)] : 0;
      const ectx = Math.min(7, (ne + we + 1) >>> 4);
      const eob = eobB[ectx][eobC[ectx]++];
      eobGrid[bIdx] = eob;
      if (eob === 0) continue;

      const drAbs = Math.abs(dr);
      for (let k = 1; k < eob; k++) {
        const band = acBand4JS(k);
        const nv = by > 0 ? Math.abs(grid[((by - 1) * bw + bx) * 64 + k]) : 0;
        const wv = bx > 0 ? Math.abs(grid[(by * bw + (bx - 1)) * 64 + k]) : 0;
        const pk = k > 1 ? Math.abs(grid[base + k - 1]) : drAbs;
        const en = nv + wv + (pk >>> 1);
        const actx = en === 0 ? 0 : (en <= 2 ? 1 : (en <= 7 ? 2 : 3));
        const cid = (band << 2) | actx;
        const azz = readCoeffSymJS(acB[cid][acC[cid]++], bits);
        grid[base + k] = zzDecodeI32JS(azz);
      }
      const bLast = acBand4JS(eob);
      const azzM1 = readCoeffSymJS(eobNzB[bLast][enzC[bLast]++], bits);
      grid[base + eob] = zzDecodeI32JS((azzM1 + 1) >>> 0);
    }
  }
  const out = new Uint8Array(expectedLen);
  const dv = new DataView(out.buffer);
  for (let i = 0; i < grid.length; i++) dv.setInt16(i * 2, grid[i], true);
  return out;
}

function jpegDiffCatBitsJS(val) {
  if (val === 0) return [0, 0];
  if (val > 0) {
    const sz = 32 - Math.clz32(val);
    return [sz, val & 0xFFFF];
  } else {
    const u = -val;
    const sz = 32 - Math.clz32(u);
    const mask = (1 << sz) - 1;
    return [sz, (~u) & mask];
  }
}

class JpegScanWriterJS {
  constructor() { this.out = []; this.bitBuf = 0; this.bitCount = 0; }
  writeBitsMsb(val, nbits) {
    if (nbits === 0) return;
    const mask = nbits === 16 ? 0xFFFF : ((1 << nbits) - 1);
    this.bitBuf = ((this.bitBuf << nbits) | (val & mask)) >>> 0;
    this.bitCount += nbits;
    while (this.bitCount >= 8) {
      const sh = this.bitCount - 8;
      const b = (this.bitBuf >>> sh) & 0xFF;
      this.out.push(b);
      if (b === 0xFF) this.out.push(0x00);
      this.bitCount -= 8;
    }
  }
  emitHuff(tab, sym) {
    const l = tab.lens[sym];
    if (!l) throw new Error("Missing JPEG Huffman code for sym " + sym);
    this.writeBitsMsb(tab.codes[sym], l);
  }
  flushRestart(padBits, padLen, rstIdx) {
    if (padLen > 0) this.writeBitsMsb(padBits, padLen);
    this.out.push(0xFF, 0xD0 + (rstIdx & 7));
  }
  finish(padBits, padLen) {
    if (padLen > 0) this.writeBitsMsb(padBits, padLen);
    return Uint8Array.from(this.out);
  }
}

function emitEobRunJS(writer, acTab, eobRun, refBits) {
  if (eobRun === 0) return;
  const log2 = 31 - Math.clz32(eobRun);
  writer.emitHuff(acTab, log2 << 4);
  if (log2 > 0) writer.writeBitsMsb(eobRun - (1 << log2), log2);
  for (let i = 0; i < refBits.length; i++) writer.writeBitsMsb(refBits[i], 1);
}

function replayJpegV2Multiscan(compGridsBytes, recipe, expectedLen) {
  if (recipe.length === 0 || recipe[0] !== 6) throw new Error("Bad JPEG v2 recipe magic");
  const st = { cur: 1 };
  const numScans = readVarintNum(recipe, st);
  const jst = {
    sofMarker: 0, width: 0, height: 0, maxH: 1, maxV: 1, mcusX: 0, mcusY: 0,
    sofComps: [], restartInterval: 0, dcTables: [null, null, null, null], acTables: [null, null, null, null],
    scanComps: [], ss: 0, se: 63, ah: 0, al: 0
  };

  function ingestGap(gap) {
    let i = (gap.length >= 2 && gap[0] === 0xFF && gap[1] === 0xD8) ? 2 : 0;
    while (i < gap.length) {
      while (i < gap.length && gap[i] === 0xFF) i++;
      if (i >= gap.length) break;
      const marker = gap[i++];
      if (marker === 0xD8 || marker === 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
      const segLen = (gap[i] << 8) | gap[i + 1];
      const seg = gap.subarray(i + 2, i + segLen);
      i += segLen;
      if (marker >= 0xC0 && marker <= 0xC2) {
        jst.sofMarker = marker;
        jst.height = (seg[1] << 8) | seg[2];
        jst.width = (seg[3] << 8) | seg[4];
        const ncomp = seg[5];
        const rawC = [];
        jst.maxH = 1; jst.maxV = 1;
        for (let c = 0; c < ncomp; c++) {
          const cid = seg[6 + c * 3], hv = seg[6 + c * 3 + 1];
          const h = hv >>> 4, v = hv & 0x0F;
          if (h > jst.maxH) jst.maxH = h;
          if (v > jst.maxV) jst.maxV = v;
          rawC.push([cid, h, v]);
        }
        jst.mcusX = Math.ceil(jst.width / (jst.maxH * 8));
        jst.mcusY = Math.ceil(jst.height / (jst.maxV * 8));
        jst.sofComps = rawC.map(([id, hs, vs]) => {
          const vpw = Math.ceil((jst.width * hs) / jst.maxH);
          const vph = Math.ceil((jst.height * vs) / jst.maxV);
          return { id, hSamp: hs, vSamp: vs, paddedBw: jst.mcusX * hs, paddedBh: jst.mcusY * vs, visBw: Math.ceil(vpw / 8), visBh: Math.ceil(vph / 8) };
        });
      } else if (marker === 0xC4) {
        let p = 0;
        while (p < seg.length) {
          const tc = (seg[p] >>> 4) & 0x0F, th = seg[p] & 0x0F;
          const counts = seg.subarray(p + 1, p + 17); p += 17;
          let tot = 0;
          for (let b = 0; b < 16; b++) tot += counts[b];
          const syms = seg.subarray(p, p + tot); p += tot;
          const codes = new Uint16Array(256), lens = new Uint8Array(256);
          let code = 0, sIdx = 0;
          for (let bits = 1; bits <= 16; bits++) {
            for (let k = 0; k < counts[bits - 1]; k++) {
              const sym = syms[sIdx++];
              codes[sym] = code++; lens[sym] = bits;
            }
            code <<= 1;
          }
          if (tc === 0) jst.dcTables[th] = { codes, lens };
          else jst.acTables[th] = { codes, lens };
        }
      } else if (marker === 0xDD) {
        jst.restartInterval = (seg[0] << 8) | seg[1];
      } else if (marker === 0xDA) {
        const ns = seg[0];
        jst.ss = seg[1 + ns * 2]; jst.se = seg[1 + ns * 2 + 1];
        jst.ah = seg[1 + ns * 2 + 2] >>> 4; jst.al = seg[1 + ns * 2 + 2] & 0x0F;
        jst.scanComps = [];
        for (let idx = 0; idx < ns; idx++) {
          const cid = seg[1 + idx * 2], tdta = seg[1 + idx * 2 + 1];
          const compIdx = jst.sofComps.findIndex(c => c.id === cid);
          const sc = jst.sofComps[compIdx];
          jst.scanComps.push({ id: cid, compIdx, hSamp: sc.hSamp, vSamp: sc.vSamp, dcTab: tdta >>> 4, acTab: tdta & 0x0F });
        }
      }
    }
  }

  let parsedGrids = null;
  const chunksOut = [];

  for (let sIdx = 0; sIdx < numScans; sIdx++) {
    const gapLen = readVarintNum(recipe, st);
    const gap = recipe.subarray(st.cur, st.cur + gapLen); st.cur += gapLen;
    ingestGap(gap);
    chunksOut.push(gap);

    if (!parsedGrids) {
      parsedGrids = jst.sofComps.map((sc, cIdx) => {
        const raw = compGridsBytes[cIdx];
        const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
        const g = new Int16Array(sc.paddedBw * sc.paddedBh * 64);
        for (let k = 0; k < g.length; k++) g[k] = dv.getInt16(k * 2, true);
        return g;
      });
    }

    const rstCount = readVarintNum(recipe, st);
    const rstPads = recipe.subarray(st.cur, st.cur + rstCount * 2); st.cur += rstCount * 2;
    const ovCount = readVarintNum(recipe, st);
    const overrides = [];
    let prevU = 0;
    for (let k = 0; k < ovCount; k++) {
      prevU += readVarintNum(recipe, st);
      overrides.push([prevU, readVarintNum(recipe, st)]);
    }
    let ovPtr = 0;
    const tailPadBits = recipe[st.cur++], tailPadLen = recipe[st.cur++];

    const writer = new JpegScanWriterJS();
    let rstIdx = 0;
    const lastDc = new Int32Array(4);
    const ns = jst.scanComps.length;
    const totalUnits = ns > 1 ? (jst.mcusX * jst.mcusY) : (jst.sofComps[jst.scanComps[0].compIdx].visBw * jst.sofComps[jst.scanComps[0].compIdx].visBh);

    let eobRun = 0;
    let eobRefBits = [];
    let maxHuffEob = 0;
    if (jst.se > 0) {
      const acT = jst.acTables[jst.scanComps[0].acTab];
      let maxL2 = 0;
      for (let l2 = 1; l2 <= 14; l2++) {
        if (acT.lens[l2 << 4] > 0) maxL2 = l2; else break;
      }
      maxHuffEob = (1 << (maxL2 + 1)) - 1;
    }

    for (let unit = 0; unit < totalUnits; unit++) {
      if (jst.restartInterval > 0 && unit > 0 && (unit % jst.restartInterval) === 0) {
        if (eobRun > 0) {
          emitEobRunJS(writer, jst.acTables[jst.scanComps[0].acTab], eobRun, eobRefBits);
          eobRun = 0; eobRefBits = [];
        }
        writer.flushRestart(rstPads[rstIdx * 2], rstPads[rstIdx * 2 + 1], rstIdx);
        rstIdx++;
        lastDc.fill(0);
      }

      if (ns > 1) {
        const my = Math.floor(unit / jst.mcusX), mx = unit % jst.mcusX;
        for (const spec of jst.scanComps) {
          const sc = jst.sofComps[spec.compIdx];
          const grid = parsedGrids[spec.compIdx];
          for (let vy = 0; vy < spec.vSamp; vy++) {
            for (let hx = 0; hx < spec.hSamp; hx++) {
              const by = my * spec.vSamp + vy, bx = mx * spec.hSamp + hx;
              const bOff = (by * sc.paddedBw + bx) * 64;
              if (jst.ss === 0 && jst.se === 63 && jst.ah === 0) {
                const dcT = jst.dcTables[spec.dcTab], acT = jst.acTables[spec.acTab];
                const dcVal = grid[bOff] >> jst.al;
                const [ssss, dbits] = jpegDiffCatBitsJS(dcVal - lastDc[spec.compIdx]);
                lastDc[spec.compIdx] = dcVal;
                writer.emitHuff(dcT, ssss);
                if (ssss > 0) writer.writeBitsMsb(dbits, ssss);
                let zrun = 0;
                for (let k = 1; k <= 63; k++) {
                  const v = grid[bOff + k] >> jst.al;
                  if (v === 0) zrun++;
                  else {
                    while (zrun >= 16) { writer.emitHuff(acT, 0xF0); zrun -= 16; }
                    const [sz, abits] = jpegDiffCatBitsJS(v);
                    writer.emitHuff(acT, (zrun << 4) | sz);
                    writer.writeBitsMsb(abits, sz);
                    zrun = 0;
                  }
                }
                if (zrun > 0) writer.emitHuff(acT, 0x00);
              } else if (jst.ss === 0 && jst.se === 0 && jst.ah === 0) {
                const dcT = jst.dcTables[spec.dcTab];
                const dcVal = grid[bOff] >> jst.al;
                const [ssss, dbits] = jpegDiffCatBitsJS(dcVal - lastDc[spec.compIdx]);
                lastDc[spec.compIdx] = dcVal;
                writer.emitHuff(dcT, ssss);
                if (ssss > 0) writer.writeBitsMsb(dbits, ssss);
              } else {
                writer.writeBitsMsb((grid[bOff] >> jst.al) & 1, 1);
              }
            }
          }
        }
      } else {
        const spec = jst.scanComps[0];
        const sc = jst.sofComps[spec.compIdx];
        const grid = parsedGrids[spec.compIdx];
        const by = Math.floor(unit / sc.visBw), bx = unit % sc.visBw;
        const bOff = (by * sc.paddedBw + bx) * 64;

        if (jst.ss === 0 && jst.se === 63 && jst.ah === 0) {
          const dcT = jst.dcTables[spec.dcTab], acT = jst.acTables[spec.acTab];
          const dcVal = grid[bOff] >> jst.al;
          const [ssss, dbits] = jpegDiffCatBitsJS(dcVal - lastDc[spec.compIdx]);
          lastDc[spec.compIdx] = dcVal;
          writer.emitHuff(dcT, ssss);
          if (ssss > 0) writer.writeBitsMsb(dbits, ssss);
          let zrun = 0;
          for (let k = 1; k <= 63; k++) {
            const v = grid[bOff + k] >> jst.al;
            if (v === 0) zrun++;
            else {
              while (zrun >= 16) { writer.emitHuff(acT, 0xF0); zrun -= 16; }
              const [sz, abits] = jpegDiffCatBitsJS(v);
              writer.emitHuff(acT, (zrun << 4) | sz);
              writer.writeBitsMsb(abits, sz);
              zrun = 0;
            }
          }
          if (zrun > 0) writer.emitHuff(acT, 0x00);
        } else if (jst.ss === 0 && jst.se === 0 && jst.ah === 0) {
          const dcT = jst.dcTables[spec.dcTab];
          const dcVal = grid[bOff] >> jst.al;
          const [ssss, dbits] = jpegDiffCatBitsJS(dcVal - lastDc[spec.compIdx]);
          lastDc[spec.compIdx] = dcVal;
          writer.emitHuff(dcT, ssss);
          if (ssss > 0) writer.writeBitsMsb(dbits, ssss);
        } else if (jst.ss === 0 && jst.se === 0 && jst.ah > 0) {
          writer.writeBitsMsb((grid[bOff] >> jst.al) & 1, 1);
        } else if (jst.ss >= 1 && jst.ah === 0) {
          const acT = jst.acTables[spec.acTab];
          let zrun = 0;
          for (let k = jst.ss; k <= jst.se; k++) {
            const rv = grid[bOff + k];
            const v = rv >= 0 ? (rv >> jst.al) : -((-rv) >> jst.al);
            if (v === 0) zrun++;
            else {
              if (eobRun > 0) { emitEobRunJS(writer, acT, eobRun, []); eobRun = 0; }
              while (zrun >= 16) { writer.emitHuff(acT, 0xF0); zrun -= 16; }
              const [sz, abits] = jpegDiffCatBitsJS(v);
              writer.emitHuff(acT, (zrun << 4) | sz);
              writer.writeBitsMsb(abits, sz);
              zrun = 0;
            }
          }
          if (zrun > 0) {
            eobRun++;
            let forced = false;
            if (ovPtr < overrides.length && overrides[ovPtr][0] === unit) {
              forced = (eobRun === overrides[ovPtr][1]);
              ovPtr++;
            }
            if (forced || eobRun === maxHuffEob || eobRun === 0x7FFF) {
              emitEobRunJS(writer, acT, eobRun, []); eobRun = 0;
            }
          }
        } else {
          const acT = jst.acTables[spec.acTab];
          let lastNewNz = -1;
          for (let k = jst.ss; k <= jst.se; k++) {
            const av = Math.abs(grid[bOff + k]);
            if ((av >> jst.ah) === 0 && ((av >> jst.al) & 1) === 1) lastNewNz = k;
          }
          let zrun = 0;
          const pendingRefs = [];
          const zrlSplits = [];
          if (lastNewNz >= jst.ss) {
            for (let k = jst.ss; k <= lastNewNz; k++) {
              const rv = grid[bOff + k], av = Math.abs(rv);
              if ((av >> jst.ah) !== 0) pendingRefs.push((av >> jst.al) & 1);
              else if (((av >> jst.al) & 1) === 0) {
                zrun++;
                if (zrun === 16 && k < lastNewNz) { zrlSplits.push(pendingRefs.length); zrun = 0; }
              } else {
                if (eobRun > 0) { emitEobRunJS(writer, acT, eobRun, eobRefBits); eobRun = 0; eobRefBits = []; }
                let prevSp = 0;
                for (const sp of zrlSplits) {
                  writer.emitHuff(acT, 0xF0);
                  for (let r = prevSp; r < sp; r++) writer.writeBitsMsb(pendingRefs[r], 1);
                  prevSp = sp;
                }
                zrlSplits.length = 0;
                writer.emitHuff(acT, (zrun << 4) | 1);
                writer.writeBitsMsb(rv > 0 ? 1 : 0, 1);
                for (let r = prevSp; r < pendingRefs.length; r++) writer.writeBitsMsb(pendingRefs[r], 1);
                pendingRefs.length = 0;
                zrun = 0;
              }
            }
          }
          const tailStart = lastNewNz >= jst.ss ? (lastNewNz + 1) : jst.ss;
          if (tailStart <= jst.se) {
            for (let k = tailStart; k <= jst.se; k++) {
              const av = Math.abs(grid[bOff + k]);
              if ((av >> jst.ah) !== 0) eobRefBits.push((av >> jst.al) & 1);
            }
            eobRun++;
            let forced = false;
            if (ovPtr < overrides.length && overrides[ovPtr][0] === unit) {
              forced = (eobRun === overrides[ovPtr][1]);
              ovPtr++;
            }
            if (forced || eobRun === maxHuffEob || eobRun === 0x7FFF) {
              emitEobRunJS(writer, acT, eobRun, eobRefBits); eobRun = 0; eobRefBits = [];
            }
          }
        }
      }
    }
    if (eobRun > 0) emitEobRunJS(writer, jst.acTables[jst.scanComps[0].acTab], eobRun, eobRefBits);
    chunksOut.push(writer.finish(tailPadBits, tailPadLen));
  }
  const sufLen = readVarintNum(recipe, st);
  chunksOut.push(recipe.subarray(st.cur, st.cur + sufLen));
  let total = 0;
  for (const c of chunksOut) total += c.length;
  if (total !== expectedLen) throw new Error("Replayed JPEG v2 length mismatch: " + total + " vs " + expectedLen);
  const out = new Uint8Array(total);
  let p = 0;
  for (const c of chunksOut) { out.set(c, p); p += c.length; }
  return out;
}

function executeClusterFrame(frame, limits = DEFAULT_LIMITS) {
  const st = { cur: 0 };
  const nodes = decodeDagRecipe(frame, st, limits);
  const payload = frame.subarray(st.cur);
  verifyDagRecipe(nodes, payload.length, limits);
  const outs = [];
  const res = (inp) => inp.kind === "raw" ? payload.subarray(inp.offset, inp.offset + inp.len) : outs[inp.idx];

  for (const n of nodes) {
    let buf;
    switch (n.op) {
      case 0x00: buf = res(n.inputs[0]).slice(); break;
      case 0x01: buf = ransDecode4x(res(n.inputs[0]), n.outLen); break;
      case 0x02: {
        const mode = n.params.length > 0 ? n.params[0] : 0;
        if (mode === 0) buf = fieldLzDecode(res(n.inputs[0]), res(n.inputs[1]), res(n.inputs[2]), res(n.inputs[3]), n.outLen);
        else if (mode === 1) buf = fieldLzDecodeV2(res(n.inputs[0]), res(n.inputs[1]), res(n.inputs[2]), res(n.inputs[3]), res(n.inputs[4]), n.outLen);
        else if (mode === 2) buf = fieldLzDecodeV2TrueCtx(res(n.inputs[0]), n.params[1], res(n.inputs[1]), res(n.inputs[2]), res(n.inputs[3]), res(n.inputs[4]), n.outLen);
        else throw new Error("Unknown FieldLz mode " + mode);
        break;
      }
      case 0x03: buf = transposeDecode(res(n.inputs[0]), n.params[0] | (n.params[1] << 8)); break;
      case 0x04: buf = floatPlaneDecode(res(n.inputs[0]), n.params[0], n.outLen); break;
      case 0x05: buf = deltaDecode(res(n.inputs[0]), n.params[0], n.params[1]); break;
      case 0x06: buf = zigZagBufDecode(res(n.inputs[0]), n.params[0]); break;
      case 0x07: buf = xorPrevDecode(res(n.inputs[0]), n.params[0]); break;
      case 0x08: buf = rleZeroDecode(res(n.inputs[0]), n.outLen); break;
      case 0x09: buf = bitpackDecode(res(n.inputs[0]), n.params[0], n.outLen); break;
      case 0x0A: buf = dictGatherDecode(res(n.inputs[0]), res(n.inputs[1]), n.outLen); break;
      case 0x0B: {
        buf = new Uint8Array(n.outLen);
        let p = 0;
        for (const inp of n.inputs) { const s = res(inp); buf.set(s, p); p += s.length; }
        break;
      }
      case 0x0C:
        buf = stitchMaskDecode(
          res(n.inputs[0]), res(n.inputs[1]), res(n.inputs[2]),
          res(n.inputs[3]), res(n.inputs[4]), res(n.inputs[5]), res(n.inputs[6]), n.outLen
        );
        break;
      case 0x0D: {
        const bpp = n.params[0];
        const stride = (n.params[1] | (n.params[2] << 8) | (n.params[3] << 16) | (n.params[4] << 24)) >>> 0;
        buf = paeth2dDecode(res(n.inputs[0]), res(n.inputs[1]), bpp, stride, n.params[5] !== 0);
        break;
      }
      case 0x0E: buf = ycocg8Decode(res(n.inputs[0]), n.params[0]); break;
      case 0x0F: buf = bcjX86Decode(res(n.inputs[0])); break;
      case 0x10: buf = bcjArm64Decode(res(n.inputs[0])); break;
      case 0x11: buf = replayDeflateDecode(res(n.inputs[0]), res(n.inputs[1]), n.outLen); break;
      case 0x12: buf = contextRansDecode(res(n.inputs[0]), n.params.length > 0 ? n.params[0] : 0, n.outLen); break;
      case 0x13: {
        const bw = n.params[0] | (n.params[1] << 8);
        const bh = n.params[2] | (n.params[3] << 8);
        buf = dctSpatialDecode(res(n.inputs[0]), res(n.inputs[1]), res(n.inputs[2]), res(n.inputs[3]), res(n.inputs[4]), bw, bh, n.outLen);
        break;
      }
      case 0x14: {
        const bw = n.params[0] | (n.params[1] << 8);
        const bh = n.params[2] | (n.params[3] << 8);
        const quant = new Array(64);
        for (let k = 0; k < 64; k++) quant[k] = n.params[4 + 2 * k] | (n.params[5 + 2 * k] << 8);
        buf = dctAdaptiveDecode(res(n.inputs[0]), bw, bh, quant, n.outLen);
        break;
      }
      default: throw new Error("Unsupported opcode " + n.op);
    }
    outs.push(buf);
  }
  return outs[outs.length - 1];
}

function decodeFormula(buf, st, limits = DEFAULT_LIMITS, depth = 0) {
  if (depth > MAX_FORMULA_DEPTH) {
    throw pzmError("LIMIT_EXCEEDED", `FileFormula nesting exceeds max depth ${MAX_FORMULA_DEPTH}`);
  }
  if (st.cur >= buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF in FileFormula tag");
  const maxVarint = limits.maxVarintBytes;
  const tag = buf[st.cur++];
  if (tag === 0) {
    const n = readVarintNum(buf, st, maxVarint);
    if (n > limits.maxChunkCount) throw pzmError("LIMIT_EXCEEDED", `Formula chunk count ${n} exceeds limit ${limits.maxChunkCount}`);
    const ids = [];
    for (let i = 0; i < n; i++) ids.push(readVarintU32(buf, st, maxVarint));
    return { kind: "Canonical", tag: 0, ids };
  }
  if (tag === 1) {
    const n = readVarintNum(buf, st, maxVarint);
    if (n > limits.maxChunkCount) throw pzmError("LIMIT_EXCEEDED", `Formula chunk count ${n} exceeds limit ${limits.maxChunkCount}`);
    const canonicalChunks = [];
    for (let i = 0; i < n; i++) canonicalChunks.push(readVarintU32(buf, st, maxVarint));
    const recipeChunk = readVarintU32(buf, st, maxVarint), originalLen = readVarintU32(buf, st, maxVarint);
    return { kind: "PeeledDeflate", tag: 1, canonicalChunks, recipeChunk, originalLen };
  }
  if (tag === 2) {
    if (st.cur >= buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF in PeeledPng");
    const bpp = buf[st.cur++], strideBytes = readVarintU32(buf, st, maxVarint);
    if (st.cur >= buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF in PeeledPng");
    const ycocg = buf[st.cur++] !== 0;
    const filterChunk = readVarintU32(buf, st, maxVarint), n = readVarintNum(buf, st, maxVarint);
    if (n > limits.maxChunkCount) throw pzmError("LIMIT_EXCEEDED", `Formula chunk count ${n} exceeds limit ${limits.maxChunkCount}`);
    const pixelChunks = [];
    for (let i = 0; i < n; i++) pixelChunks.push(readVarintU32(buf, st, maxVarint));
    const recipeChunk = readVarintU32(buf, st, maxVarint), originalLen = readVarintU32(buf, st, maxVarint);
    return { kind: "PeeledPNG+YCoCgR", tag: 2, bpp, strideBytes, ycocg, filterChunk, pixelChunks, recipeChunk, originalLen };
  }
  if (tag === 3) {
    const gapBlobChunk = readVarintU32(buf, st, maxVarint), n = readVarintNum(buf, st, maxVarint);
    if (n > limits.maxFileCount) throw pzmError("LIMIT_EXCEEDED", `ZIP entry count ${n} exceeds limit ${limits.maxFileCount}`);
    const entries = [];
    for (let i = 0; i < n; i++) {
      const prefixGapChunk = readVarintU32(buf, st, maxVarint), prefixOffset = readVarintU32(buf, st, maxVarint), prefixLen = readVarintU32(buf, st, maxVarint);
      if (st.cur >= buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF in PeeledZip entry");
      const isDeflated = buf[st.cur++] !== 0;
      const innerFormula = decodeFormula(buf, st, limits, depth + 1);
      if (st.cur >= buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF in PeeledZip entry");
      const hasRc = buf[st.cur++] !== 0;
      const deflateRecipeChunk = hasRc ? readVarintU32(buf, st, maxVarint) : null;
      const expectedCompressedLen = readVarintU32(buf, st, maxVarint);
      entries.push({ prefixGapChunk, prefixOffset, prefixLen, isDeflated, innerFormula, deflateRecipeChunk, expectedCompressedLen });
    }
    const suffixOffset = readVarintU32(buf, st, maxVarint), suffixLen = readVarintU32(buf, st, maxVarint), originalLen = readVarintU32(buf, st, maxVarint);
    return { kind: "PeeledZIP/Office", tag: 3, gapBlobChunk, entries, suffixOffset, suffixLen, originalLen };
  }
  if (tag === 4) {
    const gapBlobChunk = readVarintU32(buf, st, maxVarint), n = readVarintNum(buf, st, maxVarint);
    if (n > limits.maxChunkCount) throw pzmError("LIMIT_EXCEEDED", `PDF segment count ${n} exceeds limit ${limits.maxChunkCount}`);
    const segments = [];
    for (let i = 0; i < n; i++) {
      const prefixOffset = readVarintU32(buf, st, maxVarint), prefixLen = readVarintU32(buf, st, maxVarint);
      const cn = readVarintNum(buf, st, maxVarint);
      if (cn > limits.maxChunkCount) throw pzmError("LIMIT_EXCEEDED", `PDF canonical chunk count ${cn} exceeds limit ${limits.maxChunkCount}`);
      const canonicalChunks = [];
      for (let k = 0; k < cn; k++) canonicalChunks.push(readVarintU32(buf, st, maxVarint));
      const recipeChunk = readVarintU32(buf, st, maxVarint), expectedCompressedLen = readVarintU32(buf, st, maxVarint);
      segments.push({ prefixOffset, prefixLen, canonicalChunks, recipeChunk, expectedCompressedLen });
    }
    const suffixOffset = readVarintU32(buf, st, maxVarint), suffixLen = readVarintU32(buf, st, maxVarint), originalLen = readVarintU32(buf, st, maxVarint);
    return { kind: "PeeledPDF/Flate", tag: 4, gapBlobChunk, segments, suffixOffset, suffixLen, originalLen };
  }
  if (tag === 5) {
    const streamChunks = [];
    for (let i = 0; i < 10; i++) streamChunks.push(readVarintU32(buf, st, maxVarint));
    const recipeChunk = readVarintU32(buf, st, maxVarint), originalLen = readVarintU32(buf, st, maxVarint);
    return { kind: "PeeledJPEG/DCT", tag: 5, streamChunks, recipeChunk, originalLen };
  }
  if (tag === 6) {
    const ncomp = readVarintNum(buf, st, maxVarint);
    if (ncomp === 0 || ncomp > 4) throw pzmError("CORRUPT_ARCHIVE", "Invalid PeeledJpegV2 component count " + ncomp);
    const compGridChunks = [];
    for (let c = 0; c < ncomp; c++) {
      const cn = readVarintNum(buf, st, maxVarint);
      if (cn > limits.maxChunkCount) throw pzmError("LIMIT_EXCEEDED", `JPEG grid chunk count ${cn} exceeds limit ${limits.maxChunkCount}`);
      const cvec = [];
      for (let k = 0; k < cn; k++) cvec.push(readVarintU32(buf, st, maxVarint));
      compGridChunks.push(cvec);
    }
    const recipeChunk = readVarintU32(buf, st, maxVarint), originalLen = readVarintU32(buf, st, maxVarint);
    return { kind: "PeeledJPEG/Spatial", tag: 6, compGridChunks, recipeChunk, originalLen };
  }
  if (tag === 7) {
    const gapBlobChunk = readVarintU32(buf, st, maxVarint), n = readVarintNum(buf, st, maxVarint);
    if (n > limits.maxFileCount) throw pzmError("LIMIT_EXCEEDED", `TAR entry count ${n} exceeds limit ${limits.maxFileCount}`);
    const entries = [];
    for (let i = 0; i < n; i++) {
      const prefixOffset = readVarintU32(buf, st, maxVarint), prefixLen = readVarintU32(buf, st, maxVarint);
      const innerFormula = decodeFormula(buf, st, limits, depth + 1);
      const expectedLen = readVarintU32(buf, st, maxVarint);
      entries.push({ prefixOffset, prefixLen, innerFormula, expectedLen });
    }
    const suffixOffset = readVarintU32(buf, st, maxVarint), suffixLen = readVarintU32(buf, st, maxVarint), originalLen = readVarintU32(buf, st, maxVarint);
    return { kind: "PeeledTAR", tag: 7, gapBlobChunk, entries, suffixOffset, suffixLen, originalLen };
  }
  if (tag === 8) {
    const base = decodeFormula(buf, st, limits, depth + 1);
    const n = readVarintNum(buf, st, maxVarint);
    if (n > limits.maxChunkCount) throw pzmError("LIMIT_EXCEEDED", `Spliced insert count ${n} exceeds limit ${limits.maxChunkCount}`);
    const inserts = [];
    for (let i = 0; i < n; i++) {
      const at = readVarintU32(buf, st, maxVarint);
      const inner = decodeFormula(buf, st, limits, depth + 1);
      const expectedLen = readVarintU32(buf, st, maxVarint);
      inserts.push({ at, inner, expectedLen });
    }
    const originalLen = readVarintU32(buf, st, maxVarint);
    return { kind: "Spliced", tag: 8, base, inserts, originalLen };
  }
  throw pzmError("CORRUPT_ARCHIVE", "Unknown FileFormula tag " + tag + " (archive is corrupt or needs a newer Prism)");
}

function collectFormulaChunks(f, out) {
  if (f.tag === 0) out.push(...f.ids);
  else if (f.tag === 1) out.push(...f.canonicalChunks, f.recipeChunk);
  else if (f.tag === 2) out.push(f.filterChunk, ...f.pixelChunks, f.recipeChunk);
  else if (f.tag === 3) {
    out.push(f.gapBlobChunk);
    for (const e of f.entries) {
      out.push(e.prefixGapChunk);
      collectFormulaChunks(e.innerFormula, out);
      if (e.deflateRecipeChunk !== null) out.push(e.deflateRecipeChunk);
    }
  } else if (f.tag === 4) {
    out.push(f.gapBlobChunk);
    for (const s of f.segments) out.push(...s.canonicalChunks, s.recipeChunk);
  } else if (f.tag === 5) {
    out.push(...f.streamChunks, f.recipeChunk);
  } else if (f.tag === 6) {
    for (const cvec of f.compGridChunks) out.push(...cvec);
    out.push(f.recipeChunk);
  } else if (f.tag === 7) {
    out.push(f.gapBlobChunk);
    for (const e of f.entries) collectFormulaChunks(e.innerFormula, out);
  } else if (f.tag === 8) {
    collectFormulaChunks(f.base, out);
    for (const ins of f.inserts) collectFormulaChunks(ins.inner, out);
  }
}

// ---------------------------------------------------------------------------
// Format 1.2 additions: BLAKE2b + Argon2id (RFC 7693 / RFC 9106) for the
// PZM_FLAG_KDF_ARGON2ID header, and the DctAdaptive (0x14) grid decoder.
// 64-bit words are kept as (lo, hi) u32 pairs in Uint32Arrays.
// ---------------------------------------------------------------------------

const B2B_IV32 = new Uint32Array([
  0xF3BCC908, 0x6A09E667, 0x84CAA73B, 0xBB67AE85, 0xFE94F82B, 0x3C6EF372, 0x5F1D36F1, 0xA54FF53A,
  0xADE682D1, 0x510E527F, 0x2B3E6C1F, 0x9B05688C, 0xFB41BD6B, 0x1F83D9AB, 0x137E2179, 0x5BE0CD19,
]);
const B2B_SIGMA = [
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
  14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3,
  11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4,
  7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8,
  9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13,
  2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9,
  12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11,
  13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10,
  6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5,
  10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0,
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
  14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3,
];

function b2bAdd(v, a, lo, hi) {
  const o0 = v[a] + lo;
  v[a] = o0;
  v[a + 1] = v[a + 1] + hi + (o0 >= 0x100000000 ? 1 : 0);
}

function b2bG(v, m, a, b, c, d, ix, iy) {
  b2bAdd(v, a, v[b], v[b + 1]); b2bAdd(v, a, m[ix], m[ix + 1]);
  let x0 = v[d] ^ v[a], x1 = v[d + 1] ^ v[a + 1];
  v[d] = x1; v[d + 1] = x0;
  b2bAdd(v, c, v[d], v[d + 1]);
  x0 = v[b] ^ v[c]; x1 = v[b + 1] ^ v[c + 1];
  v[b] = (x0 >>> 24) ^ (x1 << 8); v[b + 1] = (x1 >>> 24) ^ (x0 << 8);
  b2bAdd(v, a, v[b], v[b + 1]); b2bAdd(v, a, m[iy], m[iy + 1]);
  x0 = v[d] ^ v[a]; x1 = v[d + 1] ^ v[a + 1];
  v[d] = (x0 >>> 16) ^ (x1 << 16); v[d + 1] = (x1 >>> 16) ^ (x0 << 16);
  b2bAdd(v, c, v[d], v[d + 1]);
  x0 = v[b] ^ v[c]; x1 = v[b + 1] ^ v[c + 1];
  v[b] = (x1 >>> 31) ^ (x0 << 1); v[b + 1] = (x0 >>> 31) ^ (x1 << 1);
}

class Blake2b {
  constructor(outLen) {
    if (!(outLen >= 1 && outLen <= 64)) throw new Error("BLAKE2b output length must be 1..64");
    this.h = new Uint32Array(B2B_IV32);
    this.h[0] ^= 0x01010000 ^ outLen;
    this.t = 0;
    this.buf = new Uint8Array(128);
    this.bufLen = 0;
    this.outLen = outLen;
    this.v = new Uint32Array(32);
    this.m = new Uint32Array(32);
  }
  compress(last) {
    const v = this.v, m = this.m, h = this.h, b = this.buf;
    for (let i = 0; i < 32; i++) m[i] = b[4 * i] | (b[4 * i + 1] << 8) | (b[4 * i + 2] << 16) | (b[4 * i + 3] << 24);
    for (let i = 0; i < 16; i++) { v[i] = h[i]; v[i + 16] = B2B_IV32[i]; }
    v[24] ^= this.t >>> 0;
    v[25] ^= Math.floor(this.t / 0x100000000);
    if (last) { v[28] = ~v[28]; v[29] = ~v[29]; }
    for (let r = 0; r < 12; r++) {
      const s = r * 16;
      const S = B2B_SIGMA;
      b2bG(v, m, 0, 8, 16, 24, S[s] * 2, S[s + 1] * 2);
      b2bG(v, m, 2, 10, 18, 26, S[s + 2] * 2, S[s + 3] * 2);
      b2bG(v, m, 4, 12, 20, 28, S[s + 4] * 2, S[s + 5] * 2);
      b2bG(v, m, 6, 14, 22, 30, S[s + 6] * 2, S[s + 7] * 2);
      b2bG(v, m, 0, 10, 20, 30, S[s + 8] * 2, S[s + 9] * 2);
      b2bG(v, m, 2, 12, 22, 24, S[s + 10] * 2, S[s + 11] * 2);
      b2bG(v, m, 4, 14, 16, 26, S[s + 12] * 2, S[s + 13] * 2);
      b2bG(v, m, 6, 8, 18, 28, S[s + 14] * 2, S[s + 15] * 2);
    }
    for (let i = 0; i < 16; i++) h[i] ^= v[i] ^ v[i + 16];
  }
  update(data) {
    let off = 0;
    while (off < data.length) {
      if (this.bufLen === 128) {
        this.t += 128;
        this.compress(false);
        this.bufLen = 0;
      }
      const take = Math.min(128 - this.bufLen, data.length - off);
      this.buf.set(data.subarray(off, off + take), this.bufLen);
      this.bufLen += take;
      off += take;
    }
    return this;
  }
  digest() {
    this.t += this.bufLen;
    this.buf.fill(0, this.bufLen);
    this.compress(true);
    const out = new Uint8Array(this.outLen);
    for (let i = 0; i < this.outLen; i++) out[i] = this.h[i >> 2] >>> (8 * (i & 3));
    return out;
  }
}

function blake2b(data, outLen = 64) { return new Blake2b(outLen).update(data).digest(); }

function u32le(x) { return new Uint8Array([x & 255, (x >>> 8) & 255, (x >>> 16) & 255, (x >>> 24) & 255]); }

// Argon2 variable-length hash H' (RFC 9106 section 3.3).
function blake2bLong(outLen, parts) {
  const first = new Blake2b(Math.min(outLen, 64)).update(u32le(outLen));
  for (const p of parts) first.update(p);
  if (outLen <= 64) return first.digest();
  const out = new Uint8Array(outLen);
  let v = first.digest();
  out.set(v.subarray(0, 32), 0);
  let pos = 32;
  while (outLen - pos > 64) {
    v = blake2b(v, 64);
    out.set(v.subarray(0, 32), pos);
    pos += 32;
  }
  out.set(blake2b(v, outLen - pos), pos);
  return out;
}

const ARGON2_MAX_M_KIB = 1 << 20;
const ARGON2_MAX_T_COST = 16;
const ARGON2_MAX_LANES = 16;

function validateArgon2Params(p) {
  if (!(p.lanes >= 1 && p.lanes <= ARGON2_MAX_LANES && p.tCost >= 1 && p.tCost <= ARGON2_MAX_T_COST &&
        p.mKib >= 8 * p.lanes && p.mKib <= ARGON2_MAX_M_KIB)) {
    throw pzmError("CORRUPT_ARCHIVE", "Argon2id parameters out of range");
  }
}

// v[a] = v[a] + v[b] + 2 * lo32(v[a]) * lo32(v[b])  (mod 2^64)
function argonFBlaMka(v, a, b) {
  const xl = v[a], yl = v[b];
  const a0 = xl & 0xffff, a1 = xl >>> 16, b0 = yl & 0xffff, b1 = yl >>> 16;
  const p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0;
  const mid = (p00 >>> 16) + (p01 & 0xffff) + (p10 & 0xffff);
  const plo = (((mid & 0xffff) << 16) | (p00 & 0xffff)) >>> 0;
  const phi = a1 * b1 + (p01 >>> 16) + (p10 >>> 16) + (mid >>> 16);
  const lo = xl + yl + plo * 2;
  const carry = Math.floor(lo / 0x100000000);
  v[a] = lo;
  v[a + 1] = v[a + 1] + v[b + 1] + phi * 2 + carry;
}

function argonGB(v, a, b, c, d) {
  argonFBlaMka(v, a, b);
  let x0 = v[d] ^ v[a], x1 = v[d + 1] ^ v[a + 1];
  v[d] = x1; v[d + 1] = x0;
  argonFBlaMka(v, c, d);
  x0 = v[b] ^ v[c]; x1 = v[b + 1] ^ v[c + 1];
  v[b] = (x0 >>> 24) ^ (x1 << 8); v[b + 1] = (x1 >>> 24) ^ (x0 << 8);
  argonFBlaMka(v, a, b);
  x0 = v[d] ^ v[a]; x1 = v[d + 1] ^ v[a + 1];
  v[d] = (x0 >>> 16) ^ (x1 << 16); v[d + 1] = (x1 >>> 16) ^ (x0 << 16);
  argonFBlaMka(v, c, d);
  x0 = v[b] ^ v[c]; x1 = v[b + 1] ^ v[c + 1];
  v[b] = (x1 >>> 31) ^ (x0 << 1); v[b + 1] = (x0 >>> 31) ^ (x1 << 1);
}

// P over 16 u64 words given by u64 index; indices are doubled to u32 offsets.
function argonP(v, i) {
  argonGB(v, 2 * i[0], 2 * i[4], 2 * i[8], 2 * i[12]);
  argonGB(v, 2 * i[1], 2 * i[5], 2 * i[9], 2 * i[13]);
  argonGB(v, 2 * i[2], 2 * i[6], 2 * i[10], 2 * i[14]);
  argonGB(v, 2 * i[3], 2 * i[7], 2 * i[11], 2 * i[15]);
  argonGB(v, 2 * i[0], 2 * i[5], 2 * i[10], 2 * i[15]);
  argonGB(v, 2 * i[1], 2 * i[6], 2 * i[11], 2 * i[12]);
  argonGB(v, 2 * i[2], 2 * i[7], 2 * i[8], 2 * i[13]);
  argonGB(v, 2 * i[3], 2 * i[4], 2 * i[9], 2 * i[14]);
}

const ARGON_ROWS = [], ARGON_COLS = [];
for (let row = 0; row < 8; row++) {
  const b = 16 * row;
  ARGON_ROWS.push(Array.from({ length: 16 }, (_, k) => b + k));
}
for (let col = 0; col < 8; col++) {
  const b = 2 * col;
  ARGON_COLS.push([b, b + 1, b + 16, b + 17, b + 32, b + 33, b + 48, b + 49, b + 64, b + 65, b + 80, b + 81, b + 96, b + 97, b + 112, b + 113]);
}

const ARGON_R = new Uint32Array(256), ARGON_TMP = new Uint32Array(256);
// next = P(prev ^ ref) ^ prev ^ ref (^ next when withXor); next may not alias prev/ref.
function argonFill(prev, ref, next, withXor) {
  const r = ARGON_R, tmp = ARGON_TMP;
  for (let i = 0; i < 256; i++) r[i] = prev[i] ^ ref[i];
  if (withXor) for (let i = 0; i < 256; i++) tmp[i] = r[i] ^ next[i];
  else tmp.set(r);
  for (const ix of ARGON_ROWS) argonP(r, ix);
  for (const ix of ARGON_COLS) argonP(r, ix);
  for (let i = 0; i < 256; i++) next[i] = tmp[i] ^ r[i];
}

// Argon2id v0x13. params = { mKib, tCost, lanes }.
function argon2id(password, salt, secret, ad, params, outLen) {
  validateArgon2Params(params);
  const lanes = params.lanes, tCost = params.tCost;
  const mPrime = 4 * lanes * Math.floor(params.mKib / (4 * lanes));
  const laneLen = mPrime / lanes, segLen = laneLen / 4;
  const h = new Blake2b(64);
  for (const x of [lanes, outLen, params.mKib, tCost, 0x13, 2]) h.update(u32le(x));
  for (const part of [password, salt, secret, ad]) { h.update(u32le(part.length)); h.update(part); }
  const h0 = new Uint8Array(72);
  h0.set(h.digest(), 0);
  const mem = new Uint32Array(mPrime * 256);
  const blk = (i) => mem.subarray(i * 256, i * 256 + 256);
  for (let l = 0; l < lanes; l++) {
    for (let j = 0; j < 2; j++) {
      h0.set(u32le(j), 64); h0.set(u32le(l), 68);
      const b = blake2bLong(1024, [h0]);
      const dst = blk(l * laneLen + j);
      for (let k = 0; k < 256; k++) dst[k] = b[4 * k] | (b[4 * k + 1] << 8) | (b[4 * k + 2] << 16) | (b[4 * k + 3] << 24);
    }
  }
  const zero = new Uint32Array(256), input = new Uint32Array(256), addr = new Uint32Array(256), a2 = new Uint32Array(256);
  const nextAddresses = () => {
    input[12] = input[12] + 1;
    argonFill(zero, input, a2, false);
    argonFill(zero, a2, addr, false);
  };
  for (let pass = 0; pass < tCost; pass++) {
    for (let slice = 0; slice < 4; slice++) {
      for (let lane = 0; lane < lanes; lane++) {
        const independent = pass === 0 && slice < 2;
        if (independent) {
          input.fill(0);
          input[0] = pass; input[2] = lane; input[4] = slice; input[6] = mPrime; input[8] = tCost; input[10] = 2;
        }
        let start = 0;
        if (pass === 0 && slice === 0) {
          start = 2;
          if (independent) nextAddresses();
        }
        const laneBase = lane * laneLen;
        for (let i = start; i < segLen; i++) {
          const col = slice * segLen + i;
          const cur = laneBase + col;
          const prev = col === 0 ? laneBase + laneLen - 1 : cur - 1;
          let j1, j2;
          if (independent) {
            if (i % 128 === 0) nextAddresses();
            j1 = addr[2 * (i % 128)]; j2 = addr[2 * (i % 128) + 1];
          } else {
            j1 = mem[prev * 256]; j2 = mem[prev * 256 + 1];
          }
          let refLane = j2 % lanes;
          if (pass === 0 && slice === 0) refLane = lane;
          const sameLane = refLane === lane;
          let area;
          if (pass === 0) {
            if (slice === 0) area = i - 1;
            else if (sameLane) area = slice * segLen + i - 1;
            else area = slice * segLen - (i === 0 ? 1 : 0);
          } else if (sameLane) area = laneLen - segLen + i - 1;
          else area = laneLen - segLen - (i === 0 ? 1 : 0);
          // rel = (j1 * j1) >> 32 computed exactly with 16-bit halves.
          const a0 = j1 & 0xffff, a1 = j1 >>> 16;
          const p00 = a0 * a0, p01 = a0 * a1;
          const mid = (p00 >>> 16) + 2 * (p01 & 0xffff);
          const relHi = a1 * a1 + 2 * (p01 >>> 16) + Math.floor(mid / 65536);
          const rel = area - 1 - Math.floor((area * relHi) / 0x100000000);
          const startPos = pass !== 0 && slice !== 3 ? (slice + 1) * segLen : 0;
          const abs = (startPos + rel) % laneLen;
          argonFill(blk(prev), blk(refLane * laneLen + abs), blk(cur), pass !== 0);
        }
      }
    }
  }
  const c = new Uint32Array(blk(laneLen - 1));
  for (let l = 1; l < lanes; l++) {
    const last = blk(l * laneLen + laneLen - 1);
    for (let k = 0; k < 256; k++) c[k] ^= last[k];
  }
  const cb = new Uint8Array(1024);
  for (let k = 0; k < 256; k++) { const w = c[k]; cb[4 * k] = w; cb[4 * k + 1] = w >>> 8; cb[4 * k + 2] = w >>> 16; cb[4 * k + 3] = w >>> 24; }
  return blake2bLong(outLen, [cb]);
}

// Parse and validate the container header (SPEC.md §2, §6.3).
function parsePzmHeader(bytes) {
  if (bytes.length < 8) throw pzmError("CORRUPT_ARCHIVE", "Archive too small");
  if (bytes[0] !== 0x50 || bytes[1] !== 0x5A || bytes[2] !== 0x4D || bytes[3] !== 0x01) {
    throw pzmError("CORRUPT_ARCHIVE", "Invalid PZM\x01 header magic");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const flags = dv.getUint32(4, true);
  if ((flags & ~PZM_KNOWN_FLAGS) !== 0) {
    throw pzmError("UNSUPPORTED_FORMAT", "Unknown archive header flag bits (written by a newer Prism; update Prism to open it)");
  }
  const encrypted = (flags & PZM_FLAG_ENCRYPTED) !== 0;
  if (!encrypted) {
    if ((flags & PZM_FLAG_KDF_ARGON2ID) !== 0) throw pzmError("CORRUPT_ARCHIVE", "KDF flag set on an unencrypted archive");
    return { flags, encrypted, salt: null, argon2: null, headerLen: 8 };
  }
  if (bytes.length < 24) throw pzmError("CORRUPT_ARCHIVE", "Encrypted archive truncated");
  const salt = bytes.subarray(8, 24);
  if ((flags & PZM_FLAG_KDF_ARGON2ID) === 0) return { flags, encrypted, salt, argon2: null, headerLen: 24 };
  if (bytes.length < 36) throw pzmError("CORRUPT_ARCHIVE", "Encrypted archive truncated");
  const argon2 = { mKib: dv.getUint32(24, true), tCost: dv.getUint32(28, true), lanes: dv.getUint32(32, true) };
  validateArgon2Params(argon2);
  return { flags, encrypted, salt, argon2, headerLen: 36 };
}

const PZM_KDF_AD = new TextEncoder().encode("PZM1-KDF");

// Synchronous key derivation for either KDF.
function derivePzmKey(header, passBytes) {
  if (header.argon2) return argon2id(passBytes, header.salt, new Uint8Array(0), PZM_KDF_AD, header.argon2, 32);
  return pbkdf2HmacSha256(passBytes, header.salt, PZM_PBKDF2_ITERS);
}

// --- DctAdaptive (0x14): port of prism-vm/src/dct_adaptive.rs (decoder only) ---

const DCTA_RATE = [1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7];
const DCTA_MAX_EXP = 16;
const DCTA_NZ_BUCKETS = 11, DCTA_MAG_BUCKETS = 8, DCTA_KGROUPS = 10, DCTA_DC_CTX = 6, DCTA_PB = 12;
const DCTA_NAT2ZZ = [
  0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43, 9, 11,
  18, 24, 31, 40, 44, 53, 10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60, 21, 34,
  37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63,
];
const DCTA_ZZ2NAT = new Array(64);
for (let i = 0; i < 64; i++) DCTA_ZZ2NAT[DCTA_NAT2ZZ[i]] = i;
const DCTA_A0 = [5793, 8035, 7568, 6811, 5793, 4551, 3135, 1598];
const DCTA_A1 = [5793, 6811, 3135, -1598, -5793, -8035, -7568, -4551];
const DCTA_A6 = [5793, -6811, 3135, 1598, -5793, 8035, -7568, 4551];
const DCTA_A7 = [5793, -8035, 7568, -6811, 5793, -4551, 3135, -1598];
const DCTA_NB = DCTA_A7.map((v, u) => v + Math.trunc((v - DCTA_A6[u]) / 2));
const DCTA_CB = DCTA_A0.map((v, u) => v - Math.trunc((DCTA_A1[u] - v) / 2));
const DCTA_INNER = [];
for (let k = 1; k < 64; k++) { const nat = DCTA_ZZ2NAT[k]; if (nat >> 3 >= 1 && (nat & 7) >= 1) DCTA_INNER.push(k); }
const dctaZz = (r, c) => DCTA_NAT2ZZ[r * 8 + c];

function dctaNzBucket(n) { return n <= 4 ? n : n <= 6 ? 5 : n <= 9 ? 6 : n <= 14 ? 7 : n <= 21 ? 8 : n <= 31 ? 9 : 10; }
function dctaMagBucket(m) { return m === 0 ? 0 : m === 1 ? 1 : m === 2 ? 2 : m <= 4 ? 3 : m <= 8 ? 4 : m <= 16 ? 5 : m <= 40 ? 6 : 7; }
function dctaPredBucket(p) {
  return p === 0 ? 0 : p === 1 ? 1 : p === 2 ? 2 : p <= 4 ? 3 : p <= 8 ? 4 : p <= 16 ? 5 : p <= 32 ? 6 : p <= 64 ? 7 : p <= 128 ? 8 : p <= 256 ? 9 : 10;
}
function dctaKgroup(k) { return k === 0 ? 0 : k <= 2 ? 1 : k <= 5 ? 2 : k <= 9 ? 3 : k <= 14 ? 4 : k <= 20 ? 5 : k <= 27 ? 6 : k <= 35 ? 7 : k <= 48 ? 8 : 9; }
function dctaSgn3(v) { return v === 0 ? 0 : v > 0 ? 1 : 2; }
function dctaDivRound(n, d) {
  if (d === 0) return 0;
  const half = Math.trunc(d / 2);
  return (n >= 0) === (d > 0) ? Math.trunc((n + half) / d) : Math.trunc((n - half) / d);
}

class DctaBits {
  constructor(n) { this.p = new Uint16Array(n).fill(32768); this.n = new Uint8Array(n); }
}

class DctaDecoder {
  constructor(buf) {
    this.buf = buf; this.pos = 0; this.range = 0xFFFFFFFF; this.code = 0;
    for (let i = 0; i < 5; i++) this.code = ((this.code << 8) | this.nextByte()) >>> 0;
  }
  nextByte() { const b = this.pos < this.buf.length ? this.buf[this.pos] : 0; this.pos++; return b; }
  bit(m, i) {
    const p = m.p[i];
    const bound = (this.range >>> 16) * p;
    let bit;
    if (this.code < bound) { this.range = bound; bit = 0; }
    else { this.code -= bound; this.range -= bound; bit = 1; }
    const n = m.n[i];
    const shift = DCTA_RATE[n];
    if (n < DCTA_RATE.length - 1) m.n[i] = n + 1;
    let np = bit === 0 ? p + ((65536 - p) >> shift) : p - (p >> shift);
    if (np < 64) np = 64; else if (np > 65536 - 64) np = 65536 - 64;
    m.p[i] = np;
    while (this.range < 0x1000000) {
      this.range = (this.range * 256) >>> 0;
      this.code = ((this.code << 8) | this.nextByte()) >>> 0;
    }
    return bit;
  }
  overrun() { return Math.max(0, this.pos - this.buf.length); }
}

class DctaNum {
  constructor(ctxs) {
    this.exp = new DctaBits(ctxs * DCTA_MAX_EXP);
    this.mantHi = new DctaBits(ctxs * DCTA_MAX_EXP);
    this.mantLo = new DctaBits(DCTA_MAX_EXP * DCTA_MAX_EXP);
  }
  mag(d, ctx) {
    let e = 1;
    while (e < DCTA_MAX_EXP) {
      if (d.bit(this.exp, ctx * DCTA_MAX_EXP + e - 1) === 0) break;
      e++;
    }
    if (e === 1) return 1;
    let v = 1;
    const top = e - 2;
    for (let b = top; b >= 0; b--) {
      const bit = b === top ? d.bit(this.mantHi, ctx * DCTA_MAX_EXP + e - 1) : d.bit(this.mantLo, (e - 1) * DCTA_MAX_EXP + b);
      v = v * 2 + bit;
    }
    return v;
  }
}

function dctAdaptiveDecode(coded, bw, bh, quant, expectedLen) {
  const blocks = bw * bh;
  if (blocks === 0 || expectedLen !== blocks * 128) throw pzmError("CORRUPT_ARCHIVE", "DctAdaptive expected_len != blocks * 128");
  if (coded.length === 0 || coded[0] !== 1) throw pzmError("CORRUPT_ARCHIVE", "DctAdaptive unknown stream version");
  const d = new DctaDecoder(coded.subarray(1));
  const fail = (msg) => { throw pzmError("CORRUPT_ARCHIVE", msg); };
  const nzInt = new DctaBits(DCTA_NZ_BUCKETS * 64), nzEdge = new DctaBits(2 * DCTA_NZ_BUCKETS * 9 * 8);
  const zero = new DctaBits(49 * DCTA_NZ_BUCKETS * DCTA_MAG_BUCKETS * 3), sign = new DctaBits(63 * 9);
  const ac = new DctaNum(DCTA_KGROUPS * DCTA_MAG_BUCKETS * 4);
  const ezero = new DctaBits(2 * 7 * 7 * DCTA_PB), esign = new DctaBits(2 * 7 * DCTA_PB * 3);
  const edge = new DctaNum(2 * 7 * DCTA_PB * 16);
  const dcZero = new DctaBits(DCTA_DC_CTX), dcSign = new DctaBits(DCTA_DC_CTX * 3), dcNum = new DctaNum(DCTA_DC_CTX);
  const q = quant.map(x => Math.max(1, x));
  const grid = new Int16Array(blocks * 64);
  const nzi = new Uint8Array(blocks), nzt = new Uint8Array(blocks), nzl = new Uint8Array(blocks);
  const g = (base, r, c) => grid[base + dctaZz(r, c)];

  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      const bi = by * bw + bx, base = bi * 64;
      const hasN = by > 0, hasW = bx > 0;
      const nb = hasN ? (bi - bw) * 64 : 0, wb = hasW ? (bi - 1) * 64 : 0, nwb = hasN && hasW ? (bi - bw - 1) * 64 : 0;

      const predNz = hasN && hasW ? (nzi[bi - bw] + nzi[bi - 1] + 1) >> 1 : hasN ? nzi[bi - bw] : hasW ? nzi[bi - 1] : 0;
      const nctx = dctaNzBucket(predNz) * 64;
      let node = 1;
      for (let b = 5; b >= 0; b--) node = (node << 1) | d.bit(nzInt, nctx + node);
      const nz = node - 64;
      if (nz > 49) fail("DctAdaptive interior count > 49");
      nzi[bi] = nz;

      let left = nz;
      for (let idx = 0; idx < 49; idx++) {
        const k = DCTA_INNER[idx];
        if (left === 0) break;
        const a = hasN ? Math.abs(grid[nb + k]) : 0;
        const b = hasW ? Math.abs(grid[wb + k]) : 0;
        const dd = hasN && hasW ? Math.abs(grid[nwb + k]) : 0;
        const pm = hasN && hasW ? Math.floor((2 * a + 2 * b + dd + 2) / 5) : hasN ? a : hasW ? b : 0;
        const mb = dctaMagBucket(pm);
        const nat = DCTA_ZZ2NAT[k], r0 = nat >> 3, c0 = nat & 7;
        let ib = 0;
        if (c0 >= 2) ib += Math.abs(grid[base + dctaZz(r0, c0 - 1)]);
        if (r0 >= 2) ib += Math.abs(grid[base + dctaZz(r0 - 1, c0)]);
        const ibb = Math.min(ib, 2);
        const nonzero = left === 49 - idx ? 1
          : d.bit(zero, ((idx * DCTA_NZ_BUCKETS + dctaNzBucket(left)) * DCTA_MAG_BUCKETS + mb) * 3 + ibb);
        if (nonzero === 0) continue;
        left--;
        const ibm = ib === 0 ? 0 : ib <= 2 ? 1 : ib <= 6 ? 2 : 3;
        const mag = ac.mag(d, (dctaKgroup(k) * DCTA_MAG_BUCKETS + mb) * 4 + ibm);
        const sn = hasN ? dctaSgn3(grid[nb + k]) : 0;
        const sw = hasW ? dctaSgn3(grid[wb + k]) : 0;
        const val = d.bit(sign, (k - 1) * 9 + sn * 3 + sw) === 1 ? -mag : mag;
        if (val < -32768 || val > 32767) fail("DctAdaptive AC out of range");
        grid[base + k] = val;
      }
      if (left > 0) fail("DctAdaptive interior count overrun");

      for (let e = 0; e < 2; e++) {
        const avail = e === 0 ? hasN : hasW;
        const other = e === 0 ? nb : wb;
        const posZz = (i) => e === 0 ? dctaZz(0, i) : dctaZz(i, 0);
        const neighCnt = avail ? (e === 0 ? nzt[bi - bw] : nzl[bi - 1]) : 8;
        const tb = ((e * DCTA_NZ_BUCKETS + dctaNzBucket(nz)) * 9 + neighCnt) * 8;
        let cn = 1;
        for (let b = 2; b >= 0; b--) cn = (cn << 1) | d.bit(nzEdge, tb + cn);
        const cnt = cn - 8;
        if (e === 0) nzt[bi] = cnt; else nzl[bi] = cnt;
        let eleft = cnt;
        for (let i = 1; i < 8; i++) {
          const k = posZz(i);
          if (eleft === 0) break;
          let pred = 0, pb = DCTA_PB - 1;
          if (avail) {
            let sum = 0;
            for (let j = 0; j < 8; j++) {
              const rn = e === 0 ? j : i, cc = e === 0 ? i : j;
              const z = dctaZz(rn, cc);
              sum += g(other, rn, cc) * q[z] * DCTA_NB[j];
              if (j >= 1) sum -= g(base, rn, cc) * q[z] * DCTA_CB[j];
            }
            pred = dctaDivRound(sum, DCTA_CB[0] * q[k]);
            pb = dctaPredBucket(Math.abs(pred));
          }
          const nonzero = eleft === 8 - i ? 1 : d.bit(ezero, ((e * 7 + (i - 1)) * 7 + (eleft - 1)) * DCTA_PB + pb);
          if (nonzero === 0) continue;
          eleft--;
          const ctx = (e * 7 + (i - 1)) * DCTA_PB + pb;
          const om = avail ? Math.abs(grid[other + k]) : 0;
          const omb = om === 0 ? 0 : om <= 2 ? 1 : om <= 8 ? 2 : 3;
          const ia = e === 0 ? dctaZz(1, i) : dctaZz(i, 1);
          const ip = e === 0 ? dctaZz(0, i - 1) : dctaZz(i - 1, 0);
          let ib = Math.abs(grid[base + ia]);
          if (i >= 2) ib += Math.abs(grid[base + ip]);
          const ibm = ib === 0 ? 0 : ib <= 2 ? 1 : ib <= 8 ? 2 : 3;
          const mag = edge.mag(d, (ctx * 4 + omb) * 4 + ibm);
          const val = d.bit(esign, ctx * 3 + dctaSgn3(pred)) === 1 ? -mag : mag;
          if (val < -32768 || val > 32767) fail("DctAdaptive edge out of range");
          grid[base + k] = val;
        }
        if (eleft > 0) fail("DctAdaptive edge count overrun");
      }

      const dcFrom = (e) => {
        const other = e === 0 ? nb : wb;
        let sum = 0;
        for (let j = 0; j < 8; j++) {
          const r = e === 0 ? j : 0, cc = e === 0 ? 0 : j;
          const z = dctaZz(r, cc);
          sum += g(other, r, cc) * q[z] * DCTA_NB[j];
          if (j >= 1) sum -= g(base, r, cc) * q[z] * DCTA_CB[j];
        }
        return dctaDivRound(sum, DCTA_CB[0] * q[0]);
      };
      let pred, dctx;
      if (hasN && hasW) {
        const pn = dcFrom(0), pw = dcFrom(1);
        const df = Math.abs(pn - pw);
        dctx = df <= 1 ? 0 : df <= 3 ? 1 : df <= 8 ? 2 : df <= 20 ? 3 : 4;
        pred = Math.trunc((pn + pw) / 2);
      } else if (hasN) { pred = dcFrom(0); dctx = 5; }
      else if (hasW) { pred = dcFrom(1); dctx = 5; }
      else { pred = 0; dctx = 5; }
      pred = Math.max(-32768, Math.min(32767, pred));
      let res = 0;
      if (d.bit(dcZero, dctx) !== 0) {
        const mag = dcNum.mag(d, dctx);
        res = d.bit(dcSign, dctx * 3) === 1 ? -mag : mag;
      }
      if (Math.abs(res) > 32768) fail("DctAdaptive DC residual out of range");
      grid[base] = pred + res; // Int16Array store wraps like `as i16`
    }
  }
  if (d.overrun() > 4) throw pzmError("CORRUPT_ARCHIVE", "DctAdaptive stream truncated");
  const out = new Uint8Array(expectedLen);
  for (let i = 0; i < grid.length; i++) { out[2 * i] = grid[i] & 0xff; out[2 * i + 1] = (grid[i] >> 8) & 0xff; }
  return out;
}

function normalizeOpenArgs(passphraseOrOptions, options) {
  const isPlainOpts = passphraseOrOptions !== null
    && typeof passphraseOrOptions === "object"
    && !ArrayBuffer.isView(passphraseOrOptions)
    && !(passphraseOrOptions instanceof ArrayBuffer)
    && !Array.isArray(passphraseOrOptions);
  if (isPlainOpts) {
    return {
      passphrase: passphraseOrOptions.password ?? passphraseOrOptions.passphrase ?? null,
      options: passphraseOrOptions,
    };
  }
  return {
    passphrase: passphraseOrOptions ?? null,
    options: options || null,
  };
}

class PzmArchiveReader {
  // Synchronous constructor. Accepts either:
  //   new PzmArchiveReader(bytes, passphrase, options)
  //   new PzmArchiveReader(bytes, { password, passphrase, limits, aeadKey })
  // `passphrase` (string or Uint8Array) is required iff the archive header has
  // PZM_FLAG_ENCRYPTED. Prefer `await PzmArchiveReader.open(bytes, { password, limits })`
  // in interactive/browser contexts so WebCrypto can derive the key off-thread.
  constructor(bytes, passphraseOrOptions = null, rawOptions = null) {
    const { passphrase, options } = normalizeOpenArgs(passphraseOrOptions, rawOptions);
    this.limits = resolveLimits(options && options.limits);
    this.bytes = normalizeArchiveBytes(bytes);
    if (this.bytes.length < 36) throw pzmError("CORRUPT_ARCHIVE", "Archive too small");
    const header = parsePzmHeader(this.bytes);
    const dv = new DataView(this.bytes.buffer, this.bytes.byteOffset, this.bytes.byteLength);
    this.flags = header.flags;
    this.kdf = header.argon2 ? "argon2id" : header.encrypted ? "pbkdf2" : null;
    this.encrypted = (this.flags & PZM_FLAG_ENCRYPTED) !== 0;
    this.hasParity = (this.flags & PZM_FLAG_PARITY) !== 0;
    this.hasExtMetadata = (this.flags & PZM_FLAG_EXT_FS_METADATA) !== 0;
    this.healedClusters = [];
    this.aeadKey = null;

    const presetKey = options && options.aeadKey ? normalizeArchiveBytes(options.aeadKey) : null;
    if (presetKey !== null && presetKey.length !== 32) {
      throw pzmError("CORRUPT_ARCHIVE", "options.aeadKey must be exactly 32 bytes");
    }
    if (this.encrypted) {
      if (this.bytes.length < header.headerLen + 28) throw pzmError("CORRUPT_ARCHIVE", "Encrypted archive truncated");
      if (presetKey !== null) {
        this.aeadKey = new Uint8Array(presetKey);
      } else if (isMissingPassphrase(passphrase)) {
        throw authRequiredError();
      } else {
        this.aeadKey = derivePzmKey(header, passphraseToBytes(passphrase));
      }
    }

    const headerLen = header.headerLen;
    const fstart = this.bytes.length - 28;
    if (this.bytes[fstart + 24] !== 0x4D || this.bytes[fstart + 25] !== 0x5A ||
        this.bytes[fstart + 26] !== 0x50 || this.bytes[fstart + 27] !== 0x01) {
      throw pzmError("CORRUPT_ARCHIVE", "Invalid MZP\x01 footer magic");
    }
    const idxOffsetBig = dv.getBigUint64(fstart, true);
    const idxCompLenBig = dv.getBigUint64(fstart + 8, true);
    const idxRawLen = dv.getUint32(fstart + 16, true);
    const idxCrc = dv.getUint32(fstart + 20, true);
    if (idxOffsetBig < BigInt(headerLen) || idxOffsetBig > BigInt(fstart) ||
        idxCompLenBig > BigInt(fstart) - idxOffsetBig) {
      throw pzmError("CORRUPT_ARCHIVE", "Index frame out of bounds");
    }
    if (idxRawLen > this.limits.maxIndexBytes) {
      throw pzmError("LIMIT_EXCEEDED", `Index size ${idxRawLen} exceeds maxIndexBytes (${this.limits.maxIndexBytes})`);
    }
    const idxOffset = Number(idxOffsetBig);
    const idxCompLen = Number(idxCompLenBig);
    const idxDiskFrame = this.bytes.subarray(idxOffset, idxOffset + idxCompLen);
    if (crc32Ieee(idxDiskFrame) !== idxCrc) throw pzmError("CORRUPT_ARCHIVE", "Index frame CRC32 mismatch");
    const idxPlainFrame = this.aeadKey ? aeadOpenFrame(this.aeadKey, 0xFFFFFFFF, "PZM1-INDEX", idxDiskFrame) : idxDiskFrame;

    // Pre-check index DAG limits with maxIndexBytes before allocating decoded index buffer.
    const idxLimits = {
      ...this.limits,
      maxClusterOutBytes: Math.min(this.limits.maxClusterOutBytes, this.limits.maxIndexBytes),
    };
    const idxRaw = executeClusterFrame(idxPlainFrame, idxLimits);
    if (idxRaw.length > this.limits.maxIndexBytes) {
      throw pzmError("LIMIT_EXCEEDED", `Decoded index size ${idxRaw.length} exceeds maxIndexBytes (${this.limits.maxIndexBytes})`);
    }

    // Pre-scan cluster boundaries before full DAG inspection so parity healing is available even during open!
    this.paritySlice = null;
    this._pathIndex = new Map();
    this.parseIndex(idxRaw, idxOffset, headerLen);
    this.clusterCache = new Array(this.clusters.length).fill(null);

    // Populate symlinkTarget for flag 0x04 symlink entries when within path-length limit.
    for (let i = 0; i < this.files.length; i++) {
      const f = this.files[i];
      if (f.kind === "symlink" && f.size <= this.limits.maxPathBytes) {
        try {
          const { bytes: targetBytes } = this.extractFile(i, false);
          f.symlinkTarget = new TextDecoder("utf-8", { fatal: false }).decode(targetBytes);
        } catch (err) {
          if (err && err.code === "LIMIT_EXCEEDED") throw err;
          f.symlinkTarget = null;
        }
      }
    }
  }

  // Async factory: accepts either:
  //   PzmArchiveReader.open(bytes, { password, limits })
  //   PzmArchiveReader.open(bytes, passphrase, options)
  // Opens unencrypted archives with no passphrase, and encrypted archives by
  // deriving the AEAD key via WebCrypto PBKDF2 when available (falling back
  // to the synchronous pure-JS derivation otherwise). Rejects with AUTH_REQUIRED
  // when encrypted without a passphrase and AUTH_FAILED on a wrong password.
  static async open(bytes, passphraseOrOptions = null, rawOptions = null) {
    const { passphrase, options } = normalizeOpenArgs(passphraseOrOptions, rawOptions);
    const limits = resolveLimits(options && options.limits);
    const buf = normalizeArchiveBytes(bytes);
    if (buf.length >= 36) {
      const header = parsePzmHeader(buf);
      if (header.encrypted) {
        if (buf.length < header.headerLen + 28) throw pzmError("CORRUPT_ARCHIVE", "Encrypted archive truncated");
        if (isMissingPassphrase(passphrase)) throw authRequiredError();
        const passBytes = passphraseToBytes(passphrase);
        let key = null;
        // WebCrypto has no Argon2id, so format-1.2 keys are derived in pure JS.
        if (!header.argon2) key = await deriveAeadKeySubtle(passBytes, header.salt);
        if (key === null) key = derivePzmKey(header, passBytes);
        return new PzmArchiveReader(buf, null, { ...(options || {}), limits, aeadKey: key });
      }
    }
    return new PzmArchiveReader(buf, null, { ...(options || {}), limits });
  }

  recoverClusterViaParity(brokenId) {
    if (!this.paritySlice) throw pzmError("CORRUPT_ARCHIVE", "Cluster #" + brokenId + " CRC32 mismatch (no parity block)");
    const target = this.clusters[brokenId];
    if (target.compressedLen > this.paritySlice.length) throw pzmError("CORRUPT_ARCHIVE", "Parity stripe too short");
    const healed = new Uint8Array(this.paritySlice.subarray(0, target.compressedLen));
    for (let cid = 0; cid < this.clusters.length; cid++) {
      if (cid === brokenId) continue;
      const cd = this.clusters[cid];
      const other = this.bytes.subarray(cd.fileOffset, cd.fileOffset + cd.compressedLen);
      if (crc32Ieee(other) !== cd.crc32) {
        throw pzmError("CORRUPT_ARCHIVE", "Multiple damaged clusters cannot be healed by single XOR parity");
      }
      const overlap = Math.min(target.compressedLen, other.length);
      for (let k = 0; k < overlap; k++) healed[k] ^= other[k];
    }
    if (crc32Ieee(healed) !== target.crc32) throw pzmError("CORRUPT_ARCHIVE", "Parity recovery CRC32 check failed");
    if (!this.healedClusters.includes(brokenId)) this.healedClusters.push(brokenId);
    return healed;
  }

  parseIndex(buf, idxOffset, headerLen = 8) {
    const limits = this.limits;
    const maxVarint = limits.maxVarintBytes;
    const st = { cur: 0 };
    const nClusters = readVarintNum(buf, st, maxVarint);
    if (nClusters > limits.maxClusterCount) {
      throw pzmError("LIMIT_EXCEEDED", `Cluster count ${nClusters} exceeds limit ${limits.maxClusterCount}`);
    }
    const rawClusters = [];
    for (let i = 0; i < nClusters; i++) {
      const fileOffset = readVarintNum(buf, st, maxVarint);
      const compressedLen = readVarintU32(buf, st, maxVarint);
      const uncompressedLen = readVarintU32(buf, st, maxVarint);
      if (st.cur + 5 > buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF in cluster descriptor");
      const streamClass = buf[st.cur++];
      const crc32 = (buf[st.cur] | (buf[st.cur + 1] << 8) | (buf[st.cur + 2] << 16) | (buf[st.cur + 3] << 24)) >>> 0;
      st.cur += 4;
      if (fileOffset < headerLen || fileOffset > idxOffset || compressedLen > idxOffset - fileOffset) {
        throw pzmError("CORRUPT_ARCHIVE", `Cluster #${i} byte range out of bounds`);
      }
      if (uncompressedLen > limits.maxClusterOutBytes) {
        throw pzmError("LIMIT_EXCEEDED", `Cluster #${i} uncompressedLen ${uncompressedLen} exceeds limit ${limits.maxClusterOutBytes}`);
      }
      rawClusters.push({ id: i, fileOffset, compressedLen, uncompressedLen, streamClass, crc32 });
    }
    this.clusters = rawClusters;

    if (this.hasParity) {
      const lastEnd = rawClusters.length > 0
        ? (rawClusters[rawClusters.length - 1].fileOffset + rawClusters[rawClusters.length - 1].compressedLen)
        : headerLen;
      if (idxOffset >= lastEnd + 12) {
        const magic = new TextDecoder().decode(this.bytes.subarray(lastEnd, lastEnd + 8));
        const plen = new DataView(this.bytes.buffer, this.bytes.byteOffset + lastEnd + 8, 4).getUint32(0, true);
        if (magic === "PZMPAR01" && lastEnd + 12 + plen === idxOffset) {
          this.paritySlice = this.bytes.subarray(lastEnd + 12, idxOffset);
        }
      }
    }

    this.clusters = rawClusters.map(rc => {
      let diskSlice = this.bytes.subarray(rc.fileOffset, rc.fileOffset + rc.compressedLen);
      if (crc32Ieee(diskSlice) !== rc.crc32) {
        diskSlice = this.recoverClusterViaParity(rc.id);
      }
      const plainFrame = this.aeadKey ? aeadOpenFrame(this.aeadKey, rc.id, "PZM1-CLUSTER", diskSlice) : diskSlice;
      const rst = { cur: 0 };
      const nodes = decodeDagRecipe(plainFrame, rst, limits);
      const workingSet = verifyDagRecipe(nodes, plainFrame.length - rst.cur, limits);
      const pipeline = [];
      for (const nd of nodes) if (!pipeline.includes(nd.name)) pipeline.push(nd.name);
      return {
        ...rc,
        className: STREAM_CLASS_NAMES[rc.streamClass] || "GenericBinary",
        nodes, headerBytes: rst.cur, workingSet,
        pipeline: pipeline.join(" -> ")
      };
    });

    const nChunks = readVarintNum(buf, st, maxVarint);
    if (nChunks > limits.maxChunkCount) {
      throw pzmError("LIMIT_EXCEEDED", `Chunk count ${nChunks} exceeds limit ${limits.maxChunkCount}`);
    }
    this.chunks = [];
    for (let i = 0; i < nChunks; i++) {
      const clusterId = readVarintU32(buf, st, maxVarint);
      const offset = readVarintU32(buf, st, maxVarint);
      const len = readVarintU32(buf, st, maxVarint);
      if (clusterId >= this.clusters.length) {
        throw pzmError("CORRUPT_ARCHIVE", `Chunk #${i} clusterId ${clusterId} out of bounds`);
      }
      const clLen = this.clusters[clusterId].uncompressedLen;
      if (offset > clLen || len > clLen - offset) {
        throw pzmError("CORRUPT_ARCHIVE", `Chunk #${i} slice [${offset}..${offset + len}] exceeds cluster ${clusterId} (${clLen})`);
      }
      this.chunks.push({ clusterId, offset, len });
    }

    const dec = new TextDecoder("utf-8", { fatal: true });
    const nFiles = readVarintNum(buf, st, maxVarint);
    if (nFiles > limits.maxFileCount) {
      throw pzmError("LIMIT_EXCEEDED", `File count ${nFiles} exceeds limit ${limits.maxFileCount}`);
    }
    this.files = [];
    this._pathIndex = new Map();
    for (let i = 0; i < nFiles; i++) {
      const pLen = readVarintNum(buf, st, maxVarint);
      if (pLen > limits.maxPathBytes) {
        throw pzmError("LIMIT_EXCEEDED", `Entry #${i} path length ${pLen} exceeds maxPathBytes (${limits.maxPathBytes})`);
      }
      if (st.cur + pLen > buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF in file path");
      let entryPath;
      try {
        entryPath = dec.decode(buf.subarray(st.cur, st.cur + pLen));
      } catch {
        throw pzmError("CORRUPT_ARCHIVE", `Entry #${i} contains invalid UTF-8 path`);
      }
      st.cur += pLen;
      const size = readVarintNum(buf, st, maxVarint);
      const mode = readVarintU32(buf, st, maxVarint);
      const mtime = readVarintNum(buf, st, maxVarint);
      if (st.cur + 32 > buf.length) throw pzmError("CORRUPT_ARCHIVE", "Unexpected EOF in file SHA-256");
      const shaBytes = buf.subarray(st.cur, st.cur + 32); st.cur += 32;
      const sha256 = Array.from(shaBytes).map(b => b.toString(16).padStart(2, "0")).join("");
      const formula = decodeFormula(buf, st, limits);

      const refChunks = [];
      collectFormulaChunks(formula, refChunks);
      const touchedSet = new Set();
      for (const cid of refChunks) {
        if (cid >= this.chunks.length) {
          throw pzmError("CORRUPT_ARCHIVE", `Entry #${i} references out-of-bounds chunk ${cid}`);
        }
        touchedSet.add(this.chunks[cid].clusterId);
      }
      let blastBytes = 0;
      for (const clId of touchedSet) blastBytes += this.clusters[clId].uncompressedLen;

      const kind = classifyEntryKind(entryPath, mode);
      const safePath = isSafeRelativePath(entryPath);

      if (!this._pathIndex.has(entryPath)) {
        this._pathIndex.set(entryPath, i);
      }

      this.files.push({
        index: i, path: entryPath, size, mode, mtime, sha256, formula,
        formulaLabel: formula.kind,
        kind,
        symlinkTarget: null,
        safePath,
        touchedClusters: Array.from(touchedSet).sort((a, b) => a - b),
        blastBytes
      });
    }
  }

  // O(1) path lookup (returns file index or -1 if absent).
  getFileIndex(entryPath) {
    const idx = this._pathIndex.get(entryPath);
    return idx === undefined ? -1 : idx;
  }

  resolveFileIndex(indexOrPath) {
    if (typeof indexOrPath === "number") {
      if (!Number.isInteger(indexOrPath) || indexOrPath < 0 || indexOrPath >= this.files.length) {
        throw pzmError("CORRUPT_ARCHIVE", `File index out of bounds: ${indexOrPath}`);
      }
      return indexOrPath;
    }
    if (typeof indexOrPath === "string") {
      const idx = this._pathIndex.get(indexOrPath);
      if (idx === undefined) {
        throw pzmError("CORRUPT_ARCHIVE", `Entry not found in archive: ${indexOrPath}`);
      }
      return idx;
    }
    throw pzmError("CORRUPT_ARCHIVE", "Expected file index (number) or path (string)");
  }

  decodeCluster(cid, useCache = true) {
    if (cid < 0 || cid >= this.clusters.length) {
      throw pzmError("CORRUPT_ARCHIVE", `Cluster index out of bounds: ${cid}`);
    }
    if (useCache && this.clusterCache[cid]) return this.clusterCache[cid];
    const cd = this.clusters[cid];
    let diskFrame = this.bytes.subarray(cd.fileOffset, cd.fileOffset + cd.compressedLen);
    if (crc32Ieee(diskFrame) !== cd.crc32) {
      diskFrame = this.recoverClusterViaParity(cid);
    }
    const plainFrame = this.aeadKey ? aeadOpenFrame(this.aeadKey, cid, "PZM1-CLUSTER", diskFrame) : diskFrame;
    const raw = executeClusterFrame(plainFrame, this.limits);
    if (raw.length !== cd.uncompressedLen) {
      throw pzmError("CORRUPT_ARCHIVE", "Cluster #" + cid + " length mismatch");
    }
    if (useCache) this.clusterCache[cid] = raw;
    return raw;
  }

  getChunkSlice(chunkId, localCache) {
    const ch = this.chunks[chunkId];
    let clBuf = localCache[ch.clusterId];
    if (!clBuf) { clBuf = this.decodeCluster(ch.clusterId, false); localCache[ch.clusterId] = clBuf; }
    return clBuf.subarray(ch.offset, ch.offset + ch.len);
  }

  evalFormula(f, localCache) {
    if (f.originalLen !== undefined && f.originalLen > this.limits.maxTotalExtractBytes) {
      throw pzmError("LIMIT_EXCEEDED", `Formula originalLen ${f.originalLen} exceeds maxTotalExtractBytes (${this.limits.maxTotalExtractBytes})`);
    }
    if (f.tag === 0) {
      let total = 0;
      for (const id of f.ids) {
        total += this.chunks[id].len;
        if (total > this.limits.maxTotalExtractBytes) {
          throw pzmError("LIMIT_EXCEEDED", `DirectChunks total exceeds maxTotalExtractBytes (${this.limits.maxTotalExtractBytes})`);
        }
      }
      const out = new Uint8Array(total);
      let pos = 0;
      for (const id of f.ids) { const s = this.getChunkSlice(id, localCache); out.set(s, pos); pos += s.length; }
      return out;
    }
    if (f.tag === 1) {
      const canonical = this.evalFormula({ tag: 0, ids: f.canonicalChunks }, localCache);
      return replayDeflateDecode(canonical, this.getChunkSlice(f.recipeChunk, localCache), f.originalLen);
    }
    if (f.tag === 2) {
      let rawPixels = this.evalFormula({ tag: 0, ids: f.pixelChunks }, localCache);
      if (f.ycocg) rawPixels = ycocg8Decode(rawPixels, f.bpp);
      const scanlines = pngApplyFilters(this.getChunkSlice(f.filterChunk, localCache), rawPixels, f.bpp, f.strideBytes);
      return replayDeflateDecode(scanlines, this.getChunkSlice(f.recipeChunk, localCache), f.originalLen);
    }
    if (f.tag === 3) {
      const out = new Uint8Array(f.originalLen);
      const gap = this.getChunkSlice(f.gapBlobChunk, localCache);
      let pos = 0;
      for (const e of f.entries) {
        const pre = gap.subarray(e.prefixOffset, e.prefixOffset + e.prefixLen);
        out.set(pre, pos); pos += pre.length;
        const innerRaw = this.evalFormula(e.innerFormula, localCache);
        if (e.isDeflated) {
          const comp = replayDeflateDecode(innerRaw, this.getChunkSlice(e.deflateRecipeChunk, localCache), e.expectedCompressedLen);
          out.set(comp, pos); pos += comp.length;
        } else {
          out.set(innerRaw, pos); pos += innerRaw.length;
        }
      }
      const suf = gap.subarray(f.suffixOffset, f.suffixOffset + f.suffixLen);
      out.set(suf, pos); pos += suf.length;
      if (pos !== f.originalLen) throw new Error("PeeledZip length mismatch");
      return out;
    }
    if (f.tag === 4) {
      const out = new Uint8Array(f.originalLen);
      const gap = this.getChunkSlice(f.gapBlobChunk, localCache);
      let pos = 0;
      for (const seg of f.segments) {
        const pre = gap.subarray(seg.prefixOffset, seg.prefixOffset + seg.prefixLen);
        out.set(pre, pos); pos += pre.length;
        const canonical = this.evalFormula({ tag: 0, ids: seg.canonicalChunks }, localCache);
        const comp = replayDeflateDecode(canonical, this.getChunkSlice(seg.recipeChunk, localCache), seg.expectedCompressedLen);
        out.set(comp, pos); pos += comp.length;
      }
      const suf = gap.subarray(f.suffixOffset, f.suffixOffset + f.suffixLen);
      out.set(suf, pos); pos += suf.length;
      if (pos !== f.originalLen) throw new Error("PeeledPdf length mismatch");
      return out;
    }
    if (f.tag === 5) {
      const streams = f.streamChunks.map(cid => this.getChunkSlice(cid, localCache));
      return replayJpeg10Streams(streams, this.getChunkSlice(f.recipeChunk, localCache), f.originalLen);
    }
    if (f.tag === 6) {
      const grids = f.compGridChunks.map(cvec => this.evalFormula({ tag: 0, ids: cvec }, localCache));
      return replayJpegV2Multiscan(grids, this.getChunkSlice(f.recipeChunk, localCache), f.originalLen);
    }
    if (f.tag === 7) {
      const out = new Uint8Array(f.originalLen);
      const gap = this.getChunkSlice(f.gapBlobChunk, localCache);
      let pos = 0;
      for (const e of f.entries) {
        const pre = gap.subarray(e.prefixOffset, e.prefixOffset + e.prefixLen);
        out.set(pre, pos); pos += pre.length;
        const innerRaw = this.evalFormula(e.innerFormula, localCache);
        if (innerRaw.length !== e.expectedLen) throw new Error("PeeledTar entry length mismatch");
        out.set(innerRaw, pos); pos += innerRaw.length;
      }
      const suf = gap.subarray(f.suffixOffset, f.suffixOffset + f.suffixLen);
      out.set(suf, pos); pos += suf.length;
      if (pos !== f.originalLen) throw new Error("PeeledTar total length mismatch");
      return out;
    }
    if (f.tag === 8) {
      const base = this.evalFormula(f.base, localCache);
      const out = new Uint8Array(f.originalLen);
      let pos = 0, prev = 0;
      for (const ins of f.inserts) {
        if (ins.at < prev || ins.at > base.length) throw pzmError("CORRUPT_ARCHIVE", "Spliced insert offset out of order or bounds");
        const head = base.subarray(prev, ins.at);
        if (pos + head.length > f.originalLen) throw pzmError("CORRUPT_ARCHIVE", "Spliced output exceeds original length");
        out.set(head, pos); pos += head.length;
        prev = ins.at;
        const inner = this.evalFormula(ins.inner, localCache);
        if (inner.length !== ins.expectedLen) throw pzmError("CORRUPT_ARCHIVE", "Spliced insert length mismatch");
        if (pos + inner.length > f.originalLen) throw pzmError("CORRUPT_ARCHIVE", "Spliced output exceeds original length");
        out.set(inner, pos); pos += inner.length;
      }
      const tail = base.subarray(prev);
      if (pos + tail.length !== f.originalLen) throw pzmError("CORRUPT_ARCHIVE", "Spliced total length mismatch");
      out.set(tail, pos);
      return out;
    }
    throw new Error("Unsupported formula");
  }

  extractFile(fileIdxOrPath, cold = true) {
    const fileIdx = this.resolveFileIndex(fileIdxOrPath);
    const entry = this.files[fileIdx];
    if (entry.size > this.limits.maxTotalExtractBytes) {
      throw pzmError("LIMIT_EXCEEDED", `File size ${entry.size} exceeds maxTotalExtractBytes (${this.limits.maxTotalExtractBytes})`);
    }
    const cache = cold ? new Array(this.clusters.length).fill(null) : this.clusterCache;
    const t0 = performance.now();
    const bytes = this.evalFormula(entry.formula, cache);
    const ms = performance.now() - t0;
    const actualSha = sha256Hex(bytes);
    const verified = (bytes.length === entry.size) && (actualSha === entry.sha256);
    if (!verified) throw pzmError("CORRUPT_ARCHIVE", "SHA-256 mismatch on " + entry.path + ": got " + actualSha);
    return { bytes, ms, actualSha, verified };
  }

  // Range read matching Rust `read_file_range`:
  // - For DirectChunks (Canonical) formulas, decodes ONLY overlapping clusters
  //   and returns { bytes, mode: 'partial', fullHashVerified }.
  // - For stateful/peeled formulas, throws RANGE_UNSUPPORTED when strict === true;
  //   otherwise falls back cleanly to full reconstruction + slice, returning
  //   { bytes, mode: 'full-reconstruction', fullHashVerified: true }.
  // - Clamps end at EOF; start === fileSize yields empty bytes; start > fileSize throws.
  readRange(indexOrPath, start, len, { strict = false } = {}) {
    const fileIdx = this.resolveFileIndex(indexOrPath);
    const entry = this.files[fileIdx];
    if (!Number.isInteger(start) || start < 0 || !Number.isInteger(len) || len < 0) {
      throw pzmError("CORRUPT_ARCHIVE", `Invalid range arguments: start=${start}, len=${len}`);
    }
    const total = entry.size;
    if (start > total) {
      throw pzmError("CORRUPT_ARCHIVE", `range start ${start} beyond EOF (${total})`);
    }
    const end = Math.min(total, start + len);
    const outLen = end - start;
    if (outLen > this.limits.maxTotalExtractBytes) {
      throw pzmError("LIMIT_EXCEEDED", `Range length ${outLen} exceeds maxTotalExtractBytes (${this.limits.maxTotalExtractBytes})`);
    }

    if (entry.formula.tag === 0) {
      const chunkIds = entry.formula.ids;
      let sum = 0;
      for (const cid of chunkIds) {
        if (cid >= this.chunks.length) {
          throw pzmError("CORRUPT_ARCHIVE", `chunk_id ${cid} out of bounds`);
        }
        sum += this.chunks[cid].len;
      }
      if (sum !== total) {
        throw pzmError("CORRUPT_ARCHIVE", `DirectChunks length ${sum} does not match file size ${total}`);
      }
      const out = new Uint8Array(outLen);
      const localCache = new Array(this.clusters.length).fill(null);
      let fileOff = 0;
      for (const cid of chunkIds) {
        const ch = this.chunks[cid];
        const chunkEnd = fileOff + ch.len;
        const ovStart = Math.max(start, fileOff);
        const ovEnd = Math.min(end, chunkEnd);
        if (ovStart < ovEnd) {
          let clBuf = localCache[ch.clusterId];
          if (!clBuf) {
            clBuf = this.decodeCluster(ch.clusterId, false);
            localCache[ch.clusterId] = clBuf;
          }
          const cs = ch.offset + (ovStart - fileOff);
          const ce = ch.offset + (ovEnd - fileOff);
          if (ce > clBuf.length) {
            throw pzmError("CORRUPT_ARCHIVE", `chunk slice ${cs}..${ce} exceeds cluster ${ch.clusterId} (${clBuf.length} B)`);
          }
          out.set(clBuf.subarray(cs, ce), ovStart - start);
        }
        fileOff = chunkEnd;
      }
      let fullHashVerified = false;
      if (start === 0 && outLen === total) {
        const actualSha = sha256Hex(out);
        if (actualSha !== entry.sha256) {
          throw pzmError("CORRUPT_ARCHIVE", `SHA-256 mismatch on whole-file range for ${entry.path}`);
        }
        fullHashVerified = true;
      }
      return { bytes: out, mode: "partial", fullHashVerified };
    }

    if (strict) {
      throw pzmError(
        "RANGE_UNSUPPORTED",
        `Entry ${entry.path} uses ${entry.formulaLabel} formula; partial reads require Canonical (DirectChunks) — use extractFile for full reconstruction`
      );
    }

    const full = this.extractFile(fileIdx, true);
    const sliced = full.bytes.subarray(start, end).slice();
    return { bytes: sliced, mode: "full-reconstruction", fullHashVerified: true };
  }
}

const PZM_DECODER_EXPORTS = {
  PzmArchiveReader,
  DEFAULT_LIMITS,
  PZM_FLAG_ENCRYPTED,
  PZM_FLAG_PARITY,
  PZM_FLAG_EXT_FS_METADATA,
  PZM_FLAG_KDF_ARGON2ID,
  isSafeRelativePath,
  sha256Hex,
  // Low-level verification helpers, exported for testing/independent audits.
  readVarintBig,
  decodeDagRecipe,
  verifyDagRecipe,
  // Crypto primitives, exported for testing/advanced use. aeadOpenFrame
  // takes (key32, frameId, aadString, sealedBytes) and throws AUTH_FAILED
  // on any tag mismatch instead of returning unauthenticated plaintext.
  pbkdf2HmacSha256,
  blake2b,
  argon2id,
  parsePzmHeader,
  dctAdaptiveDecode,
  chacha20Block,
  poly1305Mac,
  aeadOpenFrame,
};

if (typeof module !== "undefined" && module.exports) {
  module.exports = PZM_DECODER_EXPORTS;
} else {
  // Browser classic-script / worker context: expose as a global namespace.
  globalThis.PzmDecoder = PZM_DECODER_EXPORTS;
}
