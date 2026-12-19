#!/usr/bin/env node
// Differential test harness for web/pzm_decoder.js (Prism .pzm v1.0).
//
// Runnable with:  node web/test_decoder.mjs        (Node >= 18, no dependencies)
//
// What it does:
//   1. Decodes samples/demo_showcase.pzm with the JS decoder and verifies, for
//      every file, that the extracted bytes hash (node:crypto SHA-256, computed
//      independently of the decoder's own SHA-256) to the digest stored in the
//      archive index and to the golden digest of the synthetic input.
//   2. If a prism CLI binary is available (env PRISM_BIN, else
//      <repo>/target/release/prism, else `prism` on PATH), generates fresh
//      fixtures at test time: an encrypted+parity archive and an
//      encrypted/no-parity archive packed with --password test-pass-123.
//      It then verifies the encrypted round-trip (sync constructor and, when
//      present, the async PzmArchiveReader.open), wrong-password and
//      missing-password rejection, and tamper rejection (salt flip, index
//      flip, cluster flip without parity, and — when the parity stripe has
//      been tampered with as well — a heal attempt that must fail).
//      A single flipped ciphertext byte inside an AEAD frame must never
//      yield garbage: the decoder must throw.
//   3. Unit-checks the exported AEAD primitives against RFC 8439 vectors and
//      a flipped-byte tag-mismatch case, when they are exported.
//
// Exit code: 0 iff every executed check passed. If no prism binary is found,
// the encrypted-fixture section is skipped with a loud warning (exit code is
// still driven by the demo section) — set PRISM_BIN to enable it, e.g.
//   PRISM_BIN=/path/to/prism node web/test_decoder.mjs

import { createRequire } from "node:module";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url)); // web/
const repoRoot = path.dirname(here);
const requireCjs = createRequire(import.meta.url);
const decoderPath = path.join(here, "pzm_decoder.js");
const { PzmArchiveReader } = requireCjs(decoderPath);
const decoderExports = requireCjs(decoderPath);

let passed = 0;
let failed = 0;
const failures = [];

function check(label, ok, detail = "") {
  if (ok) {
    passed++;
    console.log(`  OK    ${label}${detail ? " — " + detail : ""}`);
  } else {
    failed++;
    failures.push(label);
    console.log(`  FAIL  ${label}${detail ? " — " + detail : ""}`);
  }
}

function sha256Hex(data) {
  return createHash("sha256").update(data).digest("hex");
}

// Decode every file in an opened reader; verify node:crypto SHA-256 of the
// extracted bytes against the index digest (reader.files[i].sha256).
function verifyAllFiles(label, reader) {
  console.log(`  ${label}: ${reader.files.length} file(s), ${reader.clusters.length} cluster(s), encrypted=${reader.encrypted}, parity=${reader.hasParity}`);
  let allOk = true;
  reader.files.forEach((f, i) => {
    try {
      const { bytes } = reader.extractFile(i);
      const digest = sha256Hex(bytes);
      const ok = bytes.length === f.size && digest === f.sha256;
      if (!ok) allOk = false;
      console.log(`    [${i}] ${ok ? "OK  " : "FAIL"} ${f.path} size=${f.size} sha256=${digest} (index ${f.sha256})`);
      check(`${label}: ${f.path}`, ok, ok ? `${bytes.length} bytes` : "size or SHA-256 mismatch vs index");
    } catch (err) {
      allOk = false;
      console.log(`    [${i}] FAIL ${f.path}: ${err.message}`);
      check(`${label}: ${f.path}`, false, err.message);
    }
  });
  return allOk;
}

function expectThrow(label, fn, predicate) {
  try {
    fn();
    check(label, false, "did not throw");
    return null;
  } catch (err) {
    const ok = predicate ? predicate(err) : true;
    check(label, ok, ok ? `threw: ${err.message}` : `threw unexpected error: ${err.message} (code=${err.code})`);
    return err;
  }
}

async function expectThrowAsync(label, fn, predicate) {
  try {
    await fn();
    check(label, false, "did not throw");
    return null;
  } catch (err) {
    const ok = predicate ? predicate(err) : true;
    check(label, ok, ok ? `threw: ${err.message}` : `threw unexpected error: ${err.message} (code=${err.code})`);
    return err;
  }
}

// ---------------------------------------------------------------------------
// 1. Demo archive (always run)
// ---------------------------------------------------------------------------
console.log("== demo_showcase.pzm (unencrypted baseline) ==");
const demoPath = path.join(repoRoot, "samples", "demo_showcase.pzm");
if (!existsSync(demoPath)) {
  console.log(`  FAIL  demo archive not found at ${demoPath}`);
  failed++;
} else {
  const demoBytes = readFileSync(demoPath);
  let reader = null;
  try {
    reader = new PzmArchiveReader(demoBytes);
    check("demo: opens", true, `${reader.files.length} files`);
  } catch (err) {
    check("demo: opens", false, err.message);
  }
  if (reader) {
    check("demo: frozen v1 archive without optional flags", reader.flags === 0);
    check("demo: image cluster exercises frozen Paeth2D decoding",
      reader.clusters.some((c) => c.className === "ImagePixels" && c.pipeline.includes("Paeth2D")));
    verifyAllFiles("demo", reader);
    const manifest = readFileSync(path.join(repoRoot, "samples", "demo_showcase.sha256"), "ascii");
    const golden = new Map(manifest.trimEnd().split("\n").map((line) => {
      const [sha, name] = line.split("  ");
      return [name, sha];
    }));
    check("demo: all 12 index digests match the generated inputs",
      reader.files.length === 12 && golden.size === 12
      && reader.files.every((f) => golden.get(f.path) === f.sha256)
      && new Set(reader.files.map((f) => f.path)).size === golden.size);
  }

  // Input-shape tolerance: ArrayBuffer (browser fetch) and DataView inputs.
  const exactAb = demoBytes.buffer.slice(demoBytes.byteOffset, demoBytes.byteOffset + demoBytes.byteLength);
  try {
    const rAb = new PzmArchiveReader(exactAb);
    const okAb = rAb.files.length === reader.files.length;
    check("demo: ArrayBuffer input opens", okAb, `${rAb.files.length} files`);
  } catch (err) {
    check("demo: ArrayBuffer input opens", false, err.message);
  }
  try {
    const rDv = new PzmArchiveReader(new DataView(exactAb));
    check("demo: DataView input opens", rDv.files.length === reader.files.length, `${rDv.files.length} files`);
  } catch (err) {
    check("demo: DataView input opens", false, err.message);
  }

  // Async open on an unencrypted archive (no passphrase needed).
  if (typeof PzmArchiveReader.open === "function") {
    try {
      const asyncReader = await PzmArchiveReader.open(demoBytes);
      check("demo: async open() (unencrypted)", asyncReader.encrypted === false, `${asyncReader.files.length} files`);
      const f0 = asyncReader.files[0];
      const { bytes } = asyncReader.extractFile(0);
      check(`demo async: ${f0.path}`, sha256Hex(bytes) === f0.sha256);
    } catch (err) {
      check("demo: async open() (unencrypted)", false, err.message);
    }
  } else {
    console.log("  SKIP  PzmArchiveReader.open (async) not available in this decoder build");
  }
}

// ---------------------------------------------------------------------------
// 2. AEAD / PBKDF2 unit vectors (only when the helpers are exported)
// ---------------------------------------------------------------------------
console.log("== crypto primitives (RFC 8439 / PBKDF2 vectors, when exported) ==");
if (typeof decoderExports.pbkdf2HmacSha256 === "function") {
  // RFC 7914 §12 PBKDF2-HMAC-SHA256 vector: P="password", S="salt", c=1, dkLen=32.
  // The decoder helper appends INT32_BE(1) to the given salt, i.e. a 4-byte salt
  // "salt" is exactly one PBKDF2 block; pad to the 16-byte-salt helper contract
  // by using a 16-byte salt and comparing against node:crypto instead.
  const { pbkdf2Sync } = requireCjs("node:crypto");
  const pass = new TextEncoder().encode("test-pass-123");
  const salt = Uint8Array.from({ length: 16 }, (_, i) => i + 1);
  const mine = Buffer.from(decoderExports.pbkdf2HmacSha256(pass, salt, 32768)).toString("hex");
  const ref = pbkdf2Sync(pass, Buffer.from(salt), 32768, 32, "sha256").toString("hex");
  check("PBKDF2-HMAC-SHA256 (32768 iters) matches node:crypto", mine === ref, mine.slice(0, 16) + "…");
} else {
  console.log("  SKIP  pbkdf2HmacSha256 not exported (unit check unavailable)");
}

if (typeof decoderExports.chacha20Block === "function" && typeof decoderExports.poly1305Mac === "function") {
  // RFC 8439 §2.3.2 ChaCha20 inputs (key 00..1f, nonce 00000009 0000004a
  // 00000000, counter 1), checked differentially against node:crypto's
  // native ChaCha20 (16-byte IV = LE counter || nonce) rather than a
  // hand-transcribed constant. First 16 bytes also match the RFC vector
  // prefix 10f1e7e4d13b5915500fdd1fa32071c4.
  const { createCipheriv } = requireCjs("node:crypto");
  const keyHex = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
  const nonceHex = "000000090000004a00000000";
  const key = Uint8Array.from(Buffer.from(keyHex, "hex"));
  const nonce = Uint8Array.from(Buffer.from(nonceHex, "hex"));
  const block = Buffer.from(decoderExports.chacha20Block(key, 1, nonce)).toString("hex");
  const iv = Buffer.alloc(16);
  iv.writeUInt32LE(1, 0);
  Buffer.from(nonceHex, "hex").copy(iv, 4);
  const native = createCipheriv("chacha20", Buffer.from(keyHex, "hex"), iv).update(Buffer.alloc(64)).toString("hex");
  check("ChaCha20 block matches node:crypto (RFC 8439 §2.3.2 inputs)", block === native, block.slice(0, 32) + "…");
  // RFC 8439 §2.5.2 Poly1305 one-time-authenticator vector.
  const otk = Uint8Array.from(Buffer.from("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b", "hex"));
  const msg = new TextEncoder().encode("Cryptographic Forum Research Group");
  const tag = Buffer.from(decoderExports.poly1305Mac(otk, msg)).toString("hex");
  check("Poly1305 matches RFC 8439 §2.5.2", tag === "a8061dc1305136c6c22b8baf0c0127a9", tag);
} else {
  console.log("  SKIP  chacha20Block/poly1305Mac not exported (unit checks unavailable)");
}

if (typeof decoderExports.aeadOpenFrame === "function" && typeof decoderExports.pbkdf2HmacSha256 === "function") {
  const key = decoderExports.pbkdf2HmacSha256(new TextEncoder().encode("test-pass-123"), new Uint8Array(16).fill(7), 1024);
  // Seal is not exported; construct a tamper case from a frame sealed by the
  // Rust test-suite shape is unavailable here, so instead verify that a
  // garbage tag is rejected rather than returning plaintext.
  const sealed = new Uint8Array(48).fill(0xAB); // ciphertext||tag, all wrong
  expectThrow("AEAD unit: forged frame rejected (no garbage returned)", () =>
    decoderExports.aeadOpenFrame(key, 0, "PZM1-CLUSTER", sealed),
    (e) => e.code === "AUTH_FAILED"
  );
} else {
  console.log("  SKIP  aeadOpenFrame not exported (unit tamper check unavailable)");
}

// ---------------------------------------------------------------------------
// 3. Encrypted round-trip fixtures generated with the prism binary (if any)
// ---------------------------------------------------------------------------
console.log("== encrypted fixtures (generated at test time) ==");
const PASSWORD = "test-pass-123";

function findPrismBin() {
  if (process.env.PRISM_BIN) return existsSync(process.env.PRISM_BIN) ? process.env.PRISM_BIN : null;
  const inRepo = path.join(repoRoot, "target", "release", "prism");
  if (existsSync(inRepo)) return inRepo;
  return "prism"; // PATH lookup; spawn failure is handled loudly below
}

const prismBin = findPrismBin();
let prismUsable = false;
if (prismBin) {
  // `prism --help` prints usage but exits 1, so usability = usage text seen,
  // regardless of exit code. spawnSync never throws on a found binary.
  const { spawnSync } = requireCjs("node:child_process");
  const probe = spawnSync(prismBin, ["--help"], { encoding: "utf8" });
  const out = `${probe.stdout ?? ""}${probe.stderr ?? ""}`;
  prismUsable = !probe.error && out.includes("Usage:");
}

if (!prismUsable) {
  console.log("");
  console.log("  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
  console.log("  WARNING: no usable prism binary found — encrypted-fixture section SKIPPED.");
  console.log("  Looked for: $PRISM_BIN, <repo>/target/release/prism, and `prism` on PATH.");
  console.log("  Build one with:");
  console.log("    CARGO_TARGET_DIR=/tmp/w7-target cargo build --release -p prism-cli");
  console.log("  then re-run with:");
  console.log("    PRISM_BIN=/tmp/w7-target/release/prism node web/test_decoder.mjs");
  console.log("  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
  console.log("");
} else {
  const tmp = mkdtempSync(path.join(tmpdir(), "pzm-test-"));
  try {
    // Fixture corpus: empty file, text, deterministic binary, nested path,
    // and a larger compressible payload (multi-cluster when packed).
    const srcDir = path.join(tmp, "src");
    mkdirSync(path.join(srcDir, "sub"), { recursive: true });
    const originals = new Map();
    const addOrig = (rel, bytes) => { originals.set(rel, bytes); writeFileSync(path.join(srcDir, rel), bytes); };
    addOrig("empty.txt", Buffer.alloc(0));
    addOrig("hello.txt", Buffer.from("Hello Prism encrypted world!\n".repeat(500)));
    const bin = Buffer.alloc(70000);
    let s = 0x12345678;
    for (let i = 0; i < bin.length; i++) { s = (s * 1103515245 + 12345) >>> 0; bin[i] = (s >>> 16) & 0xff; }
    addOrig("sub/data.bin", bin);
    addOrig("sub/notes.md", Buffer.from("# Prism\n\nEncrypted fixture.\n".repeat(300)));

    const encParity = path.join(tmp, "enc_parity.pzm");
    const encPlain = path.join(tmp, "enc_noparity.pzm");
    execFileSync(prismBin, ["pack", srcDir, encParity, "--password", PASSWORD, "--parity"], { stdio: "inherit" });
    execFileSync(prismBin, ["pack", srcDir, encPlain, "--password", PASSWORD], { stdio: "inherit" });

    const encParityBytes = readFileSync(encParity);
    const encPlainBytes = readFileSync(encPlain);

    // 3a. Correct password — sync constructor.
    let reader = null;
    try {
      reader = new PzmArchiveReader(encParityBytes, PASSWORD);
      check("encrypted+parity: sync open with correct password", reader.encrypted === true);
    } catch (err) {
      check("encrypted+parity: sync open with correct password", false, err.message);
    }
    if (reader) {
      verifyAllFiles("encrypted+parity (sync)", reader);
      // Independent check: bytes equal the originals we packed.
      for (let i = 0; i < reader.files.length; i++) {
        const f = reader.files[i];
        const orig = originals.get(f.path);
        const { bytes } = reader.extractFile(i);
        check(`encrypted+parity: ${f.path} equals packed original`, !!orig && Buffer.from(bytes).equals(orig));
      }
    }

    // 3b. Correct password — async open (WebCrypto PBKDF2 path), when present.
    if (typeof PzmArchiveReader.open === "function") {
      try {
        const asyncReader = await PzmArchiveReader.open(encParityBytes, PASSWORD);
        check("encrypted+parity: async open() with correct password", true);
        verifyAllFiles("encrypted+parity (async)", asyncReader);
      } catch (err) {
        check("encrypted+parity: async open() with correct password", false, err.message);
      }
      await expectThrowAsync("encrypted: async open() wrong password rejected", () =>
        PzmArchiveReader.open(encParityBytes, "wrong-password"), (e) => e.code === "AUTH_FAILED");
      await expectThrowAsync("encrypted: async open() without password rejected", () =>
        PzmArchiveReader.open(encParityBytes), (e) => e.code === "AUTH_REQUIRED");
    } else {
      console.log("  SKIP  PzmArchiveReader.open (async) not available in this decoder build");
    }

    // 3c. Wrong / missing password — sync.
    expectThrow("encrypted: wrong password rejected (never garbage)", () =>
      new PzmArchiveReader(encParityBytes, "wrong-password"), (e) => e.code === "AUTH_FAILED");
    expectThrow("encrypted: missing password rejected", () =>
      new PzmArchiveReader(encParityBytes), (e) => e.code === "AUTH_REQUIRED");

    // 3d. Tamper: salt flip (offset 8..24). The footer CRC covers only the
    // index disk frame, so this reaches AEAD and must fail authentication.
    const saltFlip = Buffer.from(encParityBytes);
    saltFlip[8] ^= 0x01;
    expectThrow("tamper: flipped salt byte rejected (AUTH_FAILED)", () =>
      new PzmArchiveReader(saltFlip, PASSWORD), (e) => e.code === "AUTH_FAILED");

    // 3e. Tamper: flip a byte in the index disk frame (just before the
    // 28-byte footer). Footer CRC32 must reject it before any decryption.
    const idxFlip = Buffer.from(encParityBytes);
    idxFlip[idxFlip.length - 28 - 1] ^= 0xFF;
    expectThrow("tamper: flipped index-frame byte rejected", () =>
      new PzmArchiveReader(idxFlip, PASSWORD));

    // 3e2. Format 1.2: new encrypted archives carry the Argon2id flag and
    // cost parameters (36-byte header). The costs are bound into the key, so
    // lowering them must fail authentication, and absurd values must be
    // rejected before any memory is allocated.
    const encFlags = encParityBytes.readUInt32LE(4);
    const headerLen = (encFlags & 0x08) !== 0 ? 36 : 24;
    check("format 1.2: new encrypted archive uses the Argon2id KDF flag", (encFlags & 0x08) !== 0,
      "flags=0x" + encFlags.toString(16));
    const tLow = Buffer.from(encParityBytes);
    tLow.writeUInt32LE(1, 28);
    expectThrow("tamper: lowered Argon2id time cost rejected (AUTH_FAILED)", () =>
      new PzmArchiveReader(tLow, PASSWORD), (e) => e.code === "AUTH_FAILED");
    const mHuge = Buffer.from(encParityBytes);
    mHuge.writeUInt32LE(0x7FFFFFFF, 24);
    expectThrow("tamper: oversized Argon2id memory cost rejected before allocating", () =>
      new PzmArchiveReader(mHuge, PASSWORD), (e) => e.code === "CORRUPT_ARCHIVE");
    const unknownFlag = Buffer.from(encParityBytes);
    unknownFlag.writeUInt32LE(encFlags | 0x10, 4);
    expectThrow("format: unknown header flag bit rejected with an upgrade hint", () =>
      new PzmArchiveReader(unknownFlag, PASSWORD), (e) => e.code === "UNSUPPORTED_FORMAT");

    // 3f. Tamper: flip a ciphertext byte in the first cluster of the
    // NO-parity archive. Rejection is mandatory (CRC or AEAD); garbage out
    // is a failure. Cluster 0 starts right after the header.
    const clusterFlip = Buffer.from(encPlainBytes);
    clusterFlip[headerLen] ^= 0x01;
    expectThrow("tamper: flipped cluster byte (no parity) rejected", () =>
      new PzmArchiveReader(clusterFlip, PASSWORD));

    // 3g. Tamper: same flip in the PARITY archive must be healed by the XOR
    // parity stripe (over sealed frames) and then pass AEAD + SHA-256.
    const healedFlip = Buffer.from(encParityBytes);
    healedFlip[headerLen] ^= 0x01;
    try {
      const healed = new PzmArchiveReader(healedFlip, PASSWORD);
      verifyAllFiles("encrypted+parity (1 flipped cluster byte, healed)", healed);
    } catch (err) {
      check("encrypted+parity: single flipped cluster byte healed via parity", false, err.message);
    }

    // 3h. Tamper: flip a cluster byte AND a parity-stripe byte, so the heal
    // produces wrong bytes that fail CRC/AEAD — must be rejected, not garbage.
    // Parity stripe: locate "PZMPAR01" magic; stripe bytes follow magic+len(4).
    const magicAt = encParityBytes.indexOf(Buffer.from("PZMPAR01"));
    check("encrypted+parity: parity record present", magicAt > 24, `magic at offset ${magicAt}`);
    if (magicAt > 24) {
      const doubleFlip = Buffer.from(encParityBytes);
      doubleFlip[headerLen] ^= 0x01; // cluster 0 ciphertext
      doubleFlip[magicAt + 12] ^= 0x01; // first parity-stripe byte
      expectThrow("tamper: flipped cluster+parity bytes rejected", () =>
        new PzmArchiveReader(doubleFlip, PASSWORD));
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------
console.log("");
console.log("== format 1.2: conformance vectors (docs/conformance-vectors.json) ==");
{
  const conf = JSON.parse(readFileSync(path.join(repoRoot, "docs", "conformance-vectors.json"), "utf8"));
  const hexBytes = (h) => Uint8Array.from(Buffer.from(h, "hex"));
  const toHex = (b) => Buffer.from(b).toString("hex");
  const blake = decoderExports.blake2b ? toHex(decoderExports.blake2b(Buffer.from("abc"), 64)) : "";
  check("BLAKE2b-512(\"abc\") matches RFC 7693 Appendix A", blake.startsWith("ba80a53f981c4d0d6a2797b69f12f6e9"), blake.slice(0, 16) + "…");
  const v = conf.crypto.argon2id_rfc9106_5_3;
  const tag = toHex(decoderExports.argon2id(hexBytes(v.password_hex), hexBytes(v.salt_hex), hexBytes(v.secret_hex),
    hexBytes(v.ad_hex), { mKib: v.m_kib, tCost: v.t_cost, lanes: v.lanes }, 32));
  check("Argon2id matches RFC 9106 §5.3", tag === v.tag_hex, tag.slice(0, 16) + "…");
  const k = conf.crypto.pzm_argon2id_archive_key;
  const key = toHex(decoderExports.argon2id(Buffer.from(k.password_ascii), hexBytes(k.salt_hex), new Uint8Array(0),
    Buffer.from(k.ad_ascii), { mKib: k.m_kib, tCost: k.t_cost, lanes: k.lanes }, 32));
  check("Argon2id .pzm archive key vector", key === k.key_hex, key.slice(0, 16) + "…");
  for (const h of conf.header_v1.valid) {
    let ok = false, detail = "";
    try {
      const parsed = decoderExports.parsePzmHeader(hexBytes(h.hex));
      ok = parsed.flags === h.flags && parsed.headerLen === h.data_offset;
      detail = `data offset ${parsed.headerLen}`;
    } catch (err) { detail = err.message; }
    check(`header vector ${h.name} parses`, ok, detail);
  }
  for (const h of conf.header_v1.invalid) {
    expectThrow(`header vector ${h.name} rejected`, () => decoderExports.parsePzmHeader(hexBytes(h.hex)));
  }
}

console.log("");
console.log("== format 1.2: DctAdaptive JPEGs and Spliced PDF images (generated at test time) ==");
if (!prismBin) {
  console.log("  SKIP  no prism binary (set PRISM_BIN) — format 1.2 archive section not run");
} else {
  const tmp12 = mkdtempSync(path.join(tmpdir(), "pzm-test12-"));
  try {
    // Inputs: the demo JPEGs (extracted by the JS decoder itself), plus a
    // one-page PDF that embeds the progressive JPEG as a /DCTDecode image so
    // the packer peels it into a Spliced formula.
    const demo = new PzmArchiveReader(readFileSync(path.join(repoRoot, "samples", "demo_showcase.pzm")));
    const src12 = path.join(tmp12, "src");
    mkdirSync(src12);
    let jpeg = null;
    demo.files.forEach((f, i) => {
      if (!/\.jpe?g$/i.test(f.path)) return;
      const { bytes } = demo.extractFile(i);
      writeFileSync(path.join(src12, path.basename(f.path)), bytes);
      if (!jpeg || bytes.length > jpeg.length) jpeg = bytes;
    });
    const enc = (t) => Buffer.from(t, "latin1");
    const parts = [enc("%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")];
    const offsets = [];
    const obj = (n, body) => { offsets[n] = parts.reduce((a, b) => a + b.length, 0); parts.push(enc(`${n} 0 obj\n`), ...body, enc("\nendobj\n")); };
    obj(1, [enc("<< /Type /Catalog /Pages 2 0 R >>")]);
    obj(2, [enc("<< /Type /Pages /Kids [3 0 R] /Count 1 >>")]);
    obj(3, [enc("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>")]);
    obj(4, [enc(`<< /Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpeg.length} >>\nstream\n`), Buffer.from(jpeg), enc("\nendstream")]);
    const content = "q 200 0 0 200 0 0 cm /Im0 Do Q";
    obj(5, [enc(`<< /Length ${content.length} >>\nstream\n${content}\nendstream`)]);
    const xrefAt = parts.reduce((a, b) => a + b.length, 0);
    let xref = "xref\n0 6\n0000000000 65535 f \n";
    for (let n = 1; n <= 5; n++) xref += String(offsets[n]).padStart(10, "0") + " 00000 n \n";
    parts.push(enc(xref + `trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xrefAt}\n%%EOF\n`));
    writeFileSync(path.join(src12, "image.pdf"), Buffer.concat(parts));

    const plain12 = path.join(tmp12, "l9.pzm");
    const enc12 = path.join(tmp12, "l9-enc.pzm");
    execFileSync(prismBin, ["pack", src12, plain12, "--level", "9"], { stdio: "ignore" });
    execFileSync(prismBin, ["pack", src12, enc12, "--level", "9", "--password", PASSWORD, "--parity"], { stdio: "ignore" });
    const r12 = new PzmArchiveReader(readFileSync(plain12));
    check("format 1.2: L9 archive uses the DctAdaptive opcode",
      r12.clusters.some((c) => (c.pipeline || "").includes("DctAdaptive")));
    const hasSpliced = (f) => f && (f.tag === 8 || (f.entries || []).some((e) => hasSpliced(e.innerFormula)));
    check("format 1.2: the PDF's JPEG is peeled into a Spliced formula",
      r12.files.some((f) => f.path.endsWith("image.pdf") && hasSpliced(f.formula)));
    verifyAllFiles("format 1.2 (L9)", r12);
    const r12e = new PzmArchiveReader(readFileSync(enc12), PASSWORD);
    check("format 1.2: encrypted archive derives its key with Argon2id", r12e.kdf === "argon2id", String(r12e.kdf));
    verifyAllFiles("format 1.2 (L9, Argon2id + parity)", r12e);
  } catch (err) {
    check("format 1.2 archive section", false, err.message);
  } finally {
    rmSync(tmp12, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------
console.log("");
console.log(`RESULT: ${passed} passed, ${failed} failed${failed ? " — " + failures.join("; ") : ""}`);
process.exit(failed === 0 ? 0 : 1);
