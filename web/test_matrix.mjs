#!/usr/bin/env node
// Cross-implementation differential conformance matrix: Rust CLI <-> JS <-> WASM.
//
// Runnable with:
//   PRISM_BIN=/tmp/y3-target/release/prism node web/test_matrix.mjs
//   PRISM_WASM=/tmp/y3-target/wasm32-unknown-unknown/release/prism_wasm.wasm \
//     PRISM_BIN=... node web/test_matrix.mjs
// Flags: --no-wasm (skip WASM leg) | --wasm=<path> | --keep (keep temp dir)
//
// What it does (regenerated fresh into a temp dir on every run):
//   1. Builds a small deterministic fixture tree (empty file, text, structured
//      JSON, nested paths, incompressible binary, compressible pattern).
//   2. Packs 12 archives with the Rust CLI: levels {1,6,9} x modes
//      {plain, encrypted(--password-env), parity, encrypted+parity}.
//   3. Per archive: Rust `prism verify` (all CRC32 + SHA-256), Rust
//      `prism inspect --json` index digests vs the JS reader's index, JS
//      `PzmArchiveReader.open` (async/WebCrypto path) extracting EVERY file
//      and comparing bytes to (a) the packed originals and (b) node:crypto
//      SHA-256 vs the index, Rust `prism cat` of one file as byte oracle,
//      and wrong-/missing-password rejection for encrypted cells.
//   4. Salt regression: one encrypted archive is packed twice; the two
//      archives and their header salts (bytes 8..24) must differ (OS-random
//      salt, wave 1/2) while JS opens both with the same password — proving
//      the JS decoder derives its key from the header salt, not a constant.
//   5. WASM leg (unless --no-wasm / MATRIX_WASM=0): instantiates
//      prism_wasm.wasm, drives prism_prepare_archive / prism_inspect_loaded /
//      prism_extract_file / prism_read_range / prism_verify_all over the demo
//      archive, checks file_count==12, every extracted SHA-256 vs the inspect
//      JSON, byte-equality with the JS decoder's extracts, read_range slice
//      equality + honest refusals, and that stream classes 6 (GenericBinary)
//      and 7 (JpegDctGrid) are reported distinctly (Y3 regression).
//
// Exit code: 0 iff every executed check passed. If no prism binary is found
// the Rust/JS matrix cannot run and the script exits 2 loudly (build hints
// printed). If the WASM binary cannot be found the WASM leg is reported as
// SKIP unless --wasm / PRISM_WASM was given explicitly, in which case it fails.

import { createRequire } from "node:module";
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import {
  chmodSync, existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url)); // web/
const repoRoot = path.dirname(here);
const requireCjs = createRequire(import.meta.url);
const decoderMod = requireCjs(path.join(here, "pzm_decoder.js"));
const {
  PzmArchiveReader,
  DEFAULT_LIMITS,
  PZM_FLAG_EXT_FS_METADATA,
  isSafeRelativePath,
  readVarintBig,
  decodeDagRecipe,
  verifyDagRecipe,
} = decoderMod;
const sdk = await import(path.join(here, "prism_sdk.mjs"));

// ---------------------------------------------------------------------------
// CLI args / env
// ---------------------------------------------------------------------------
const argv = process.argv.slice(2);
const opt = (name) => argv.find((a) => a.startsWith(`--${name}=`))?.split("=").slice(1).join("=");
const hasFlag = (name) => argv.includes(`--${name}`);
const keepTmp = hasFlag("keep");
const wasmDisabled = hasFlag("no-wasm") || process.env.MATRIX_WASM === "0";
const wasmExplicit = opt("wasm") || process.env.PRISM_WASM || null;

const PASSWORD = "matrix-pass-Y3-123";
const PASS_ENV = "MATRIX_PASS";
const ORACLE_PATH = "sub/data.bin"; // largest deterministic file; `prism cat` oracle

function sha256Hex(data) {
  return createHash("sha256").update(data).digest("hex");
}

// ---------------------------------------------------------------------------
// Check bookkeeping
// ---------------------------------------------------------------------------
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
  return ok;
}

function findPrismBin() {
  // An explicit $PRISM_BIN that does not exist is a hard error (exit 2 path
  // in the caller), never a silent fallback to some other binary.
  if (process.env.PRISM_BIN && !existsSync(process.env.PRISM_BIN)) return null;
  const candidates = [];
  if (process.env.PRISM_BIN) candidates.push(process.env.PRISM_BIN);
  if (process.env.CARGO_TARGET_DIR) candidates.push(path.join(process.env.CARGO_TARGET_DIR, "release", "prism"));
  candidates.push(path.join(repoRoot, "target", "release", "prism"), "prism");
  for (const c of candidates) {
    if (c === "prism") {
      const probe = spawnSync("prism", ["--help"], { encoding: "utf8" });
      if (!probe.error) return c;
    } else if (existsSync(c)) {
      return c;
    }
  }
  return null;
}

function findWasmBin() {
  if (wasmExplicit) return existsSync(wasmExplicit) ? wasmExplicit : null;
  const candidates = [];
  if (process.env.CARGO_TARGET_DIR) {
    candidates.push(path.join(process.env.CARGO_TARGET_DIR, "wasm32-unknown-unknown", "release", "prism_wasm.wasm"));
  }
  candidates.push(
    path.join(repoRoot, "target", "wasm32-unknown-unknown", "release", "prism_wasm.wasm"),
    "/tmp/y3-target/wasm32-unknown-unknown/release/prism_wasm.wasm",
  );
  return candidates.find((c) => existsSync(c)) ?? null;
}

// Run prism, capturing output; never throws. Password travels only via env.
function runPrism(args) {
  const r = spawnSync(prismBin, args, {
    encoding: "buffer",
    env: { ...process.env, [PASS_ENV]: PASSWORD },
    maxBuffer: 64 * 1024 * 1024,
  });
  return {
    status: r.status ?? -1,
    error: r.error ? String(r.error) : "",
    stdout: r.stdout ? r.stdout.toString("utf8") : "",
    stderr: r.stderr ? r.stderr.toString("utf8") : "",
  };
}
const passArgs = (encrypted) => (encrypted ? ["--password-env", PASS_ENV] : []);

// ---------------------------------------------------------------------------
// Fixtures: deterministic tree (seeded LCG, regenerated every run)
// ---------------------------------------------------------------------------
function buildFixtures(srcDir) {
  mkdirSync(path.join(srcDir, "sub", "nested"), { recursive: true });
  const originals = new Map();
  const add = (rel, bytes) => {
    originals.set(rel, Buffer.from(bytes));
    writeFileSync(path.join(srcDir, rel), bytes);
  };
  add("empty.txt", Buffer.alloc(0));
  add("hello.txt", Buffer.from("Hello Prism cross-implementation matrix!\n".repeat(60)));
  add("sub/notes.md", Buffer.from("# Matrix fixture\n\n- text\n- binary\n- nested\n".repeat(80)));
  add("sub/nested/data.json", Buffer.from(
    Array.from({ length: 300 }, (_, i) => JSON.stringify({ i, key: `v${i % 17}`, ok: i % 3 === 0 })).join("\n") + "\n",
  ));
  // Incompressible deterministic binary (LCG; same seed as web/test_decoder.mjs).
  const bin = Buffer.alloc(70000);
  let s = 0x12345678;
  for (let i = 0; i < bin.length; i++) { s = (s * 1103515245 + 12345) >>> 0; bin[i] = (s >>> 16) & 0xff; }
  add(ORACLE_PATH, bin);
  // Highly compressible repeating pattern (exercises FieldLZ/rANS paths).
  const pat = Buffer.alloc(32768);
  for (let i = 0; i < pat.length; i++) pat[i] = (i * 7 + ((i >> 3) & 0xFF)) & 0xFF;
  add("sub/pattern.bin", pat);
  return originals;
}

// ---------------------------------------------------------------------------
// Resolve binaries
// ---------------------------------------------------------------------------
const prismBin = findPrismBin();
if (!prismBin) {
  console.log("FATAL: no usable prism binary found (looked at $PRISM_BIN, $CARGO_TARGET_DIR/release/prism, <repo>/target/release/prism, PATH).");
  console.log("Build one with:");
  console.log("  CARGO_TARGET_DIR=/tmp/y3-target cargo build --release -p prism-cli");
  console.log("  cargo build --release -p prism-wasm --target wasm32-unknown-unknown");
  console.log("then re-run, e.g.:");
  console.log("  PRISM_BIN=/tmp/y3-target/release/prism node web/test_matrix.mjs");
  process.exit(2);
}
const probe = runPrism(["--help"]);
if (!`${probe.stdout}${probe.stderr}`.includes("Usage:")) {
  console.log(`FATAL: ${prismBin} does not look like the prism CLI (no Usage: in --help output).`);
  process.exit(2);
}
console.log(`prism binary: ${prismBin}`);

const tmp = mkdtempSync(path.join(tmpdir(), "pzm-matrix-"));
const srcDir = path.join(tmp, "src");
const originals = buildFixtures(srcDir);
const FILE_COUNT = originals.size;
console.log(`fixtures: ${FILE_COUNT} files, ${[...originals.values()].reduce((a, b) => a + b.length, 0)} original bytes, in ${tmp}`);

const LEVELS = [1, 6, 9];
const MODES = [
  { name: "plain", encrypted: false, parity: false },
  { name: "encrypted", encrypted: true, parity: false },
  { name: "parity", encrypted: false, parity: true },
  { name: "enc+parity", encrypted: true, parity: true },
];
const cellResults = [];
let saltRegressOk = false;

try {
  // -------------------------------------------------------------------------
  // Rust <-> JS matrix: 12 cells
  // -------------------------------------------------------------------------
  console.log("\n== Rust <-> JS matrix ==");
  for (const level of LEVELS) {
    for (const mode of MODES) {
      const label = `L${level}/${mode.name}`;
      const cell = { level, mode: mode.name, archiveBytes: 0, jsMs: 0, ok: false };
      const reasons = [];
      const arch = path.join(tmp, `m_L${level}_${mode.name.replace("+", "")}.pzm`);
      const packArgs = ["pack", srcDir, arch, "--level", String(level)];
      if (mode.parity) packArgs.push("--parity");
      packArgs.push(...passArgs(mode.encrypted));
      const t0 = performance.now();
      const packed = runPrism(packArgs);
      if (!check(`${label}: pack`, packed.status === 0, packed.status === 0 ? `${((performance.now() - t0) / 1000).toFixed(2)}s` : `${packed.stderr.trim()} ${packed.error}`)) {
        reasons.push("pack failed");
        cellResults.push({ ...cell, reasons });
        continue;
      }
      const archBytes = readFileSync(arch);
      cell.archiveBytes = archBytes.length;
      const saltHex = mode.encrypted ? archBytes.subarray(8, 24).toString("hex") : "-";

      // Rust verify (oracle: every CRC32 + SHA-256 via the streaming reader).
      const verified = runPrism(["verify", arch, ...passArgs(mode.encrypted)]);
      const verifyOk = verified.status === 0 && verified.stdout.includes(`Verified ${FILE_COUNT} files`);
      if (!check(`${label}: rust verify`, verifyOk, verifyOk ? "all CRC32+SHA-256" : `${verified.stderr.trim() || verified.stdout.trim()}`)) reasons.push("rust verify");

      // Rust inspect --json index vs JS index (cross-implementation metadata).
      const inspected = runPrism(["inspect", arch, "--json", ...passArgs(mode.encrypted)]);
      let rustIndexOk = false;
      let rustIndex = null;
      try {
        rustIndex = JSON.parse(inspected.stdout);
        rustIndexOk = inspected.status === 0
          && rustIndex.file_count === FILE_COUNT
          && rustIndex.encrypted === mode.encrypted
          && rustIndex.has_parity === mode.parity;
      } catch { rustIndexOk = false; }
      if (!check(`${label}: rust inspect --json`, rustIndexOk, rustIndexOk ? `flags enc=${mode.encrypted} parity=${mode.parity}` : `${inspected.stderr.trim() || inspected.stdout.slice(0, 200)}`)) reasons.push("rust inspect");

      // JS open (async/WebCrypto) + extract EVERY file vs originals + index SHA.
      let reader = null;
      let jsOk = true;
      const tJs = performance.now();
      try {
        reader = await PzmArchiveReader.open(archBytes, mode.encrypted ? PASSWORD : null);
      } catch (err) {
        jsOk = false;
        reasons.push(`js open: ${err.message}`);
        check(`${label}: js open`, false, err.message);
      }
      let oracleBytes = null;
      if (reader) {
        if (reader.encrypted !== mode.encrypted || reader.hasParity !== mode.parity || reader.files.length !== FILE_COUNT) {
          jsOk = false;
          reasons.push(`js metadata enc=${reader.encrypted} parity=${reader.hasParity} files=${reader.files.length}`);
        }
        const byPath = new Map(reader.files.map((f, i) => [f.path, { f, i }]));
        for (const [rel, orig] of originals) {
          const hit = byPath.get(rel);
          if (!hit) { jsOk = false; reasons.push(`js missing ${rel}`); continue; }
          try {
            const { bytes } = reader.extractFile(hit.i);
            const nodeSha = sha256Hex(bytes);
            const sameBytes = Buffer.from(bytes).equals(orig);
            const sameSha = nodeSha === hit.f.sha256 && nodeSha === sha256Hex(orig);
            const rustShaAgree = rustIndex?.files?.find((rf) => rf.path === rel)?.sha256 === hit.f.sha256;
            if (!(sameBytes && sameSha && bytes.length === hit.f.size && rustShaAgree)) {
              jsOk = false;
              reasons.push(`js ${rel}: bytes=${sameBytes} sha=${sameSha} len=${bytes.length} rustIndex=${rustShaAgree}`);
            }
            if (rel === ORACLE_PATH) oracleBytes = Buffer.from(bytes);
          } catch (err) {
            jsOk = false;
            reasons.push(`js extract ${rel}: ${err.message}`);
          }
        }
        cell.jsMs = performance.now() - tJs;
        if (!check(`${label}: js extracts all ${FILE_COUNT} files`, jsOk, jsOk ? `${cell.jsMs.toFixed(0)} ms, bytes+SHA-256 vs originals/index/rust-inspect` : reasons.join("; "))) {
          // reasons already recorded
        }
      }

      // Rust cat oracle: one file per archive, byte-compared to JS + original.
      const catOut = path.join(tmp, `cat_L${level}_${mode.name.replace("+", "")}.bin`);
      const catted = runPrism(["cat", arch, ORACLE_PATH, "-o", catOut, ...passArgs(mode.encrypted)]);
      let catOk = false;
      try {
        const catBytes = readFileSync(catOut);
        catOk = catted.status === 0
          && catBytes.equals(originals.get(ORACLE_PATH))
          && (oracleBytes === null || catBytes.equals(oracleBytes));
      } catch { catOk = false; }
      if (!check(`${label}: rust cat oracle (${ORACLE_PATH})`, catOk, catOk ? `${originals.get(ORACLE_PATH).length} bytes identical` : `${catted.stderr.trim()}`)) reasons.push("cat oracle");

      // Wrong / missing password must reject (never garbage plaintext).
      if (mode.encrypted) {
        let wrongOk = false;
        let missingOk = false;
        try { await PzmArchiveReader.open(archBytes, "wrong-password"); } catch (e) { wrongOk = e.code === "AUTH_FAILED"; }
        try { await PzmArchiveReader.open(archBytes); } catch (e) { missingOk = e.code === "AUTH_REQUIRED"; }
        if (!check(`${label}: js wrong-password rejected`, wrongOk, wrongOk ? "AUTH_FAILED" : "accepted or wrong error code")) reasons.push("wrong-pw async");
        if (!check(`${label}: js missing-password rejected`, missingOk, missingOk ? "AUTH_REQUIRED" : "accepted or wrong error code")) reasons.push("missing-pw async");
        // Synchronous constructor spot-check (pure-JS PBKDF2 path) on L6/enc.
        if (level === 6 && mode.name === "encrypted") {
          let syncOk = false;
          let syncWrongOk = false;
          try {
            const sr = new PzmArchiveReader(archBytes, PASSWORD);
            const { bytes } = sr.extractFile(sr.files.findIndex((f) => f.path === ORACLE_PATH));
            syncOk = Buffer.from(bytes).equals(originals.get(ORACLE_PATH));
          } catch { syncOk = false; }
          try { new PzmArchiveReader(archBytes, "wrong-password"); } catch (e) { syncWrongOk = e.code === "AUTH_FAILED"; }
          check(`${label}: js sync ctor round-trip`, syncOk);
          check(`${label}: js sync wrong-password rejected`, syncWrongOk, syncWrongOk ? "AUTH_FAILED" : "");
          if (!syncOk) reasons.push("sync ctor");
          if (!syncWrongOk) reasons.push("sync wrong-pw");
        }
      }

      cell.ok = reasons.length === 0;
      cell.salt = saltHex;
      if (!cell.ok && reasons.length === 0) reasons.push("see FAIL lines above");
      cellResults.push({ ...cell, reasons });
    }
  }

  // -------------------------------------------------------------------------
  // Salt regression: OS-random per-archive salt; JS reads it from the header
  // -------------------------------------------------------------------------
  console.log("\n== encrypted salt regression (header salt, wave 1/2) ==");
  const saltArch1 = path.join(tmp, "salt1.pzm");
  const saltArch2 = path.join(tmp, "salt2.pzm");
  const sp1 = runPrism(["pack", srcDir, saltArch1, "--level", "6", "--parity", ...passArgs(true)]);
  const sp2 = runPrism(["pack", srcDir, saltArch2, "--level", "6", "--parity", ...passArgs(true)]);
  const b1 = readFileSync(saltArch1);
  const b2 = readFileSync(saltArch2);
  const salt1 = b1.subarray(8, 24).toString("hex");
  const salt2 = b2.subarray(8, 24).toString("hex");
  const archivesDiffer = !b1.equals(b2);
  let bothOpen = false;
  try {
    const r1 = await PzmArchiveReader.open(b1, PASSWORD);
    const r2 = await PzmArchiveReader.open(b2, PASSWORD);
    const e1 = r1.extractFile(r1.files.findIndex((f) => f.path === ORACLE_PATH)).bytes;
    const e2 = r2.extractFile(r2.files.findIndex((f) => f.path === ORACLE_PATH)).bytes;
    bothOpen = Buffer.from(e1).equals(Buffer.from(e2)) && Buffer.from(e1).equals(originals.get(ORACLE_PATH));
  } catch { bothOpen = false; }
  saltRegressOk = sp1.status === 0 && sp2.status === 0 && archivesDiffer
    && salt1 !== salt2 && salt1.length === 32 && bothOpen;
  check("salt: two encrypted packs differ (OS-random salt)", saltRegressOk,
    saltRegressOk ? `salt1=${salt1.slice(0, 12)}.. salt2=${salt2.slice(0, 12)}.., both JS-open with same password` : `pack=(${sp1.status},${sp2.status}) differ=${archivesDiffer} saltsDiffer=${salt1 !== salt2} bothOpen=${bothOpen}`);
} catch (err) {
  check("matrix harness completed without harness error", false, err.stack || String(err));
} finally {
  if (!keepTmp) rmSync(tmp, { recursive: true, force: true });
}

// ---------------------------------------------------------------------------
// WASM leg
// ---------------------------------------------------------------------------
let wasmStatus = "skip";
if (wasmDisabled) {
  console.log("\n== WASM leg: SKIPPED (--no-wasm / MATRIX_WASM=0) ==");
} else {
  const wasmPath = findWasmBin();
  if (!wasmPath) {
    wasmStatus = wasmExplicit ? "fail" : "skip";
    if (wasmExplicit) {
      check("wasm: binary exists at explicit path", false, wasmExplicit);
    } else {
      console.log("\n== WASM leg: SKIPPED (no prism_wasm.wasm found) ==");
      console.log("  Build it with: cargo build --release -p prism-wasm --target wasm32-unknown-unknown");
      console.log(`  then pass --wasm=<path>, PRISM_WASM=<path>, or CARGO_TARGET_DIR=<dir>. Searched repo target/ and /tmp/y3-target.`);
    }
  } else {
    console.log(`\n== WASM leg (${wasmPath}) ==`);
    wasmStatus = "pass";
    try {
      const wasmBytes = readFileSync(wasmPath);
      const imports = WebAssembly.Module.imports(await WebAssembly.compile(wasmBytes));
      const { instance } = await WebAssembly.instantiate(wasmBytes, {});
      const ex = instance.exports;
      const needed = ["memory", "prism_prepare_archive", "prism_result_ptr", "prism_result_len",
        "prism_inspect_loaded", "prism_extract_file", "prism_read_range", "prism_verify_all"];
      const missing = needed.filter((n) => !(n in ex));
      if (!check("wasm: required exports present", missing.length === 0, missing.length ? `missing ${missing.join(",")}` : `${needed.length} exports, ${imports.length} imports`)) wasmStatus = "fail";
      check("wasm: zero imports (self-contained)", imports.length === 0, `${wasmBytes.length} bytes`);

      // Copy result bytes out BEFORE any further wasm call (buffer may grow/detach).
      const resultBytes = () => Buffer.from(new Uint8Array(ex.memory.buffer, ex.prism_result_ptr(), ex.prism_result_len()).slice());
      const loadArchive = (bytes) => {
        const ptr = ex.prism_prepare_archive(bytes.length); // fetch buffer after alloc
        new Uint8Array(ex.memory.buffer).set(bytes, ptr);
      };

      const demoPath = path.join(repoRoot, "samples", "demo_showcase.pzm");
      const demoBytes = readFileSync(demoPath);
      loadArchive(demoBytes);
      const inspectRet = ex.prism_inspect_loaded();
      let meta = null;
      try { meta = JSON.parse(resultBytes().toString("utf8")); } catch { meta = null; }
      const inspectOk = inspectRet === 1 && meta && meta.file_count === 12;
      if (!check("wasm: inspect demo (file_count==12)", !!inspectOk, inspectOk ? `${meta.file_count} files, ${meta.clusters?.length} clusters` : `ret=${inspectRet} ${resultBytes().toString("utf8").slice(0, 160)}`)) wasmStatus = "fail";

      if (meta) {
        // Stream-class regression: ids 6/7 must be distinct names, all 8 valid.
        const ALL_CLASSES = ["SemiStructuredText", "ProseAndCode", "ImagePixels", "TypedNumericBinary",
          "ExecutableCode", "ReplayResiduals", "GenericBinary", "JpegDctGrid"];
        const classSet = new Set(meta.clusters.map((c) => c.class));
        const classesOk = meta.clusters.every((c) => ALL_CLASSES.includes(c.class));
        const distinctOk = classSet.has("GenericBinary") && classSet.has("JpegDctGrid");
        if (!check("wasm: stream classes valid (8-name set)", classesOk, [...classSet].join(","))) wasmStatus = "fail";
        if (!check("wasm: GenericBinary(6) != JpegDctGrid(7) (Y3 regression)", distinctOk,
          distinctOk ? "both present distinctly" : `saw ${[...classSet].join(",")}`)) wasmStatus = "fail";

        const verifyRet = ex.prism_verify_all();
        if (!check("wasm: prism_verify_all == 12", verifyRet === 12, `returned ${verifyRet}`)) wasmStatus = "fail";

        // JS demo extracts as cross-implementation oracle for WASM bytes.
        const jsDemo = new PzmArchiveReader(demoBytes);
        let allExtractOk = true;
        for (let i = 0; i < meta.file_count; i++) {
          const ret = ex.prism_extract_file(i);
          const bytes = resultBytes();
          const jsBytes = Buffer.from(jsDemo.extractFile(i).bytes);
          const ok = ret === 1 && bytes.length === meta.files[i].size
            && sha256Hex(bytes) === meta.files[i].sha256
            && bytes.equals(jsBytes)
            && sha256Hex(jsBytes) === meta.files[i].sha256;
          if (!ok) allExtractOk = false;
          console.log(`    wasm[${i}] ${ok ? "OK  " : "FAIL"} ${meta.files[i].path} ret=${ret} size=${bytes.length} sha256match=${sha256Hex(bytes) === meta.files[i].sha256} jsEqual=${bytes.equals(jsBytes)}`);
          if (!ok) wasmStatus = "fail";
        }
        check("wasm: extracts 12/12 demo files (SHA vs JSON + bytes vs JS)", allExtractOk);

        // prism_read_range: Canonical (=DirectChunks) slice + honest refusals.
        const directIdx = meta.files.findIndex((f) => f.formula === "Canonical" && f.size > 110);
        if (directIdx >= 0) {
          const jsFull = Buffer.from(jsDemo.extractFile(directIdx).bytes);
          const n = ex.prism_read_range(directIdx, 10, 100);
          const range = resultBytes();
          const rangeOk = n === 100 && range.length === 100 && range.equals(jsFull.subarray(10, 110));
          if (!check(`wasm: read_range slice (file ${directIdx} ${meta.files[directIdx].path} [10,110))`, rangeOk, rangeOk ? "matches JS extract slice" : `ret=${n} len=${range.length}`)) wasmStatus = "fail";
          const beyondRet = ex.prism_read_range(directIdx, meta.files[directIdx].size + 1, 10);
          const beyondMsg = resultBytes().toString("utf8");
          if (!check("wasm: read_range beyond EOF refused", beyondRet === 0 && beyondMsg.includes("beyond EOF"), beyondMsg.slice(0, 80))) wasmStatus = "fail";
        } else {
          check("wasm: read_range slice (demo has a Canonical file)", false, "no Canonical file >110 B in demo");
          wasmStatus = "fail";
        }
        const peeledIdx = meta.files.findIndex((f) => f.path === "atlas_panels.pdf"
          && f.formula === "PeeledPDF/Flate");
        if (peeledIdx >= 0) {
          const ret = ex.prism_read_range(peeledIdx, 0, 10);
          const msg = resultBytes().toString("utf8");
          if (!check("wasm: read_range refuses non-Canonical honestly", ret === 0 && msg.includes("prism_extract_file"),
            `file ${peeledIdx} (${meta.files[peeledIdx].formula}): ${msg.slice(0, 100)}`)) wasmStatus = "fail";

          // New Wave 1: prism_read_range_ex with strict=0 falls back cleanly, strict=1 returns STATUS_ERR_RANGE_UNSUPPORTED (4).
          if ("prism_read_range_ex" in ex && "prism_last_status" in ex) {
            const strictRet = ex.prism_read_range_ex(peeledIdx, 0, 10, 1);
            const strictStatus = ex.prism_last_status();
            if (!check("wasm: read_range_ex strict=1 refuses peeled formula", strictRet === 0 && strictStatus === 4,
              `status=${strictStatus}`)) wasmStatus = "fail";
            const jsFullPeeled = Buffer.from(jsDemo.extractFile(peeledIdx).bytes);
            const fbRet = ex.prism_read_range_ex(peeledIdx, 4, 32, 0);
            const fbStatus = ex.prism_last_status();
            const fbBytes = resultBytes();
            if (!check("wasm: read_range_ex strict=0 fallback matches JS slice",
              fbRet === 32 && fbStatus === 2 && fbBytes.equals(jsFullPeeled.subarray(4, 36)),
              `ret=${fbRet} status=${fbStatus}`)) wasmStatus = "fail";
            const eofRet = ex.prism_read_range_ex(directIdx, meta.files[directIdx].size, 10, 1);
            const eofStatus = ex.prism_last_status();
            if (!check("wasm: read_range_ex at EOF clamps to 0 B with OK_PARTIAL",
              eofRet === 0 && eofStatus === 1 && ex.prism_result_len() === 0,
              `ret=${eofRet} status=${eofStatus}`)) wasmStatus = "fail";
          }
        } else {
          check("wasm: demo has its peeled four-stream PDF", false);
          wasmStatus = "fail";
        }

        // New Wave 1: WASM extended metadata fields in inspect JSON + crafted resource-limit rejection.
        const hasExtFields = "flags" in meta && "encrypted" in meta && "has_parity" in meta && "has_ext_fs_metadata" in meta
          && meta.files.every((f) => "kind" in f && "mode" in f && "mtime" in f && "safe_path" in f && "symlink_target" in f);
        if (!check("wasm: inspect JSON exposes extended metadata fields", hasExtFields)) wasmStatus = "fail";

        const bigPtr = ex.prism_prepare_archive(0x20000000); // 512 MiB > MAX_ARCHIVE_BYTES (256 MiB)
        const bigStatus = "prism_last_status" in ex ? ex.prism_last_status() : -1;
        if (!check("wasm: rejects oversized prism_prepare_archive without trapping",
          bigPtr === 0 && bigStatus === 5, `ptr=${bigPtr} status=${bigStatus}`)) wasmStatus = "fail";

        const badFooter = Buffer.from(demoBytes);
        const fstart = badFooter.length - 28;
        badFooter.writeUInt32LE(64 * 1024 * 1024, fstart + 16); // idx_raw_len > MAX_INDEX_BYTES
        loadArchive(badFooter);
        const badRet = ex.prism_inspect_loaded();
        const badStatus = "prism_last_status" in ex ? ex.prism_last_status() : -1;
        if (!check("wasm: rejects absurd index raw len cleanly", badRet === 0 && badStatus === 5,
          `ret=${badRet} status=${badStatus}`)) wasmStatus = "fail";

        const badOff = Buffer.from(demoBytes);
        badOff.writeBigUInt64LE(0xFFFFFFFFFFFFFFFFn, badOff.length - 28);
        loadArchive(badOff);
        const offRet = ex.prism_inspect_loaded();
        if (!check("wasm: rejects overflowing index offset cleanly", offRet === 0)) wasmStatus = "fail";
      }
    } catch (err) {
      wasmStatus = "fail";
      check("wasm leg completed without harness error", false, err.stack || String(err));
    }
  }
}

// ---------------------------------------------------------------------------
// Wave 1 Conformance: Flag 0x04 metadata (Rust <-> JS <-> WASM)
// ---------------------------------------------------------------------------
console.log("\n== Wave 1: flag 0x04 metadata (Rust <-> JS <-> WASM) ==");
{
  const metaTmp = mkdtempSync(path.join(tmpdir(), "pzm-meta-"));
  try {
    const mSrc = path.join(metaTmp, "src");
    mkdirSync(path.join(mSrc, "empty_dir"), { recursive: true });
    mkdirSync(path.join(mSrc, "sub"), { recursive: true });
    const dataPath = path.join(mSrc, "sub", "hello.txt");
    writeFileSync(dataPath, "hello metadata\n");
    const scriptPath = path.join(mSrc, "run.sh");
    writeFileSync(scriptPath, "#!/bin/sh\necho ok\n");
    chmodSync(scriptPath, 0o755);
    const fixedTime = 1700000000;
    utimesSync(scriptPath, fixedTime, fixedTime);
    symlinkSync("sub/hello.txt", path.join(mSrc, "link_hello"));

    const mArch = path.join(metaTmp, "ext_meta.pzm");
    const mp = runPrism(["pack", mSrc, mArch, "--level", "3"]);
    check("ext-meta: rust pack succeeds", mp.status === 0, mp.stderr.trim());
    const mBytes = readFileSync(mArch);
    const reader = await PzmArchiveReader.open(mBytes);
    check("ext-meta: flag 0x04 set", reader.hasExtMetadata && (reader.flags & PZM_FLAG_EXT_FS_METADATA) !== 0,
      `flags=0x${reader.flags.toString(16)}`);

    const dirEntry = reader.files[reader.getFileIndex("empty_dir")];
    const linkEntry = reader.files[reader.getFileIndex("link_hello")];
    const scriptEntry = reader.files[reader.getFileIndex("run.sh")];
    check("ext-meta: O(1) path lookup finds entries", !!dirEntry && !!linkEntry && !!scriptEntry);
    check("ext-meta: missing path returns -1", reader.getFileIndex("does/not/exist") === -1);
    check("ext-meta: empty dir kind=='dir'", dirEntry?.kind === "dir" && dirEntry?.size === 0, `kind=${dirEntry?.kind}`);
    check("ext-meta: symlink kind & target decoded", linkEntry?.kind === "symlink" && linkEntry?.symlinkTarget === "sub/hello.txt",
      `kind=${linkEntry?.kind} target=${linkEntry?.symlinkTarget}`);
    check("ext-meta: exec mode 0o755 preserved", scriptEntry && (scriptEntry.mode & 0o777) === 0o755,
      scriptEntry ? `0o${(scriptEntry.mode & 0o777).toString(8)}` : "missing");
    check("ext-meta: mtime preserved", scriptEntry && Math.abs(scriptEntry.mtime - fixedTime) <= 1,
      scriptEntry ? `mtime=${scriptEntry.mtime}` : "missing");

    // Cross-check with WASM inspect JSON if available.
    const wasmPath = wasmDisabled ? null : findWasmBin();
    if (wasmPath) {
      const wasmBytes = readFileSync(wasmPath);
      const { instance } = await WebAssembly.instantiate(wasmBytes, {});
      const ex = instance.exports;
      const ptr = ex.prism_prepare_archive(mBytes.length);
      new Uint8Array(ex.memory.buffer).set(mBytes, ptr);
      const ok = ex.prism_inspect_loaded() === 1;
      const wMeta = ok ? JSON.parse(Buffer.from(new Uint8Array(ex.memory.buffer, ex.prism_result_ptr(), ex.prism_result_len()).slice()).toString("utf8")) : null;
      const wDir = wMeta?.files?.find((f) => f.path === "empty_dir");
      const wLink = wMeta?.files?.find((f) => f.path === "link_hello");
      const wScript = wMeta?.files?.find((f) => f.path === "run.sh");
      check("ext-meta: WASM flag 0x04 + dir + symlink + mode + mtime match JS",
        !!wMeta && wMeta.has_ext_fs_metadata === true
        && wDir?.kind === "dir"
        && wLink?.kind === "symlink" && wLink?.symlink_target === "sub/hello.txt"
        && (wScript?.mode & 0o777) === 0o755
        && Math.abs((wScript?.mtime ?? 0) - fixedTime) <= 1);
    }
  } finally {
    rmSync(metaTmp, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------
// Wave 1 Conformance: readRange parity with Rust CLI `cat --range`
// ---------------------------------------------------------------------------
console.log("\n== Wave 1: readRange (partial vs fallback vs strict vs EOF clamp) ==");
{
  const demoPath = path.join(repoRoot, "samples", "demo_showcase.pzm");
  const demoBytes = readFileSync(demoPath);
  const demoReader = await PzmArchiveReader.open(demoBytes);
  const rrTmp = mkdtempSync(path.join(tmpdir(), "pzm-rr-"));
  try {
    const directEntry = demoReader.files.find((f) => f.path === "trace.jsonl");
    const peeledEntry = demoReader.files.find((f) => f.path === "atlas_panels.pdf");
    check("demo: fixed direct trace and ordered peeled PDF",
      directEntry?.formulaLabel === "Canonical" && directEntry?.size === 65_536
      && peeledEntry?.formulaLabel === "PeeledPDF/Flate"
      && peeledEntry.formula.segments.length === 4
      && peeledEntry.formula.segments.every((segment, i, segments) => segment.prefixLen > 0
        && segment.prefixOffset === (i === 0 ? 0 : segments[i - 1].prefixOffset + segments[i - 1].prefixLen)));
    const directFull = demoReader.extractFile(directEntry.index).bytes;

    // Partial slice matches Rust CLI `cat --range` byte-for-byte.
    const rOut1 = path.join(rrTmp, "d1.bin");
    const c1 = runPrism(["cat", demoPath, directEntry.path, "--range", "100:500", "-o", rOut1]);
    const j1 = demoReader.readRange(directEntry.path, 100, 500);
    check("readRange: DirectChunks partial matches rust cat --range",
      c1.status === 0 && j1.mode === "partial" && j1.fullHashVerified === false
      && Buffer.from(j1.bytes).equals(readFileSync(rOut1)));

    // Whole-file DirectChunks range verifies SHA-256.
    const jWhole = demoReader.readRange(directEntry.path, 0, directEntry.size);
    check("readRange: full DirectChunks span sets fullHashVerified=true",
      jWhole.mode === "partial" && jWhole.fullHashVerified === true
      && Buffer.from(jWhole.bytes).equals(Buffer.from(directFull)));

    // EOF clamp: start + len > size.
    const jClamp = demoReader.readRange(directEntry.path, directEntry.size - 25, 1000);
    check("readRange: clamps at EOF",
      jClamp.mode === "partial" && jClamp.bytes.length === 25
      && Buffer.from(jClamp.bytes).equals(Buffer.from(directFull.subarray(directEntry.size - 25))));

    // start == EOF -> empty partial.
    const jEof = demoReader.readRange(directEntry.path, directEntry.size, 10);
    check("readRange: start == EOF returns empty partial", jEof.mode === "partial" && jEof.bytes.length === 0);

    // start > EOF -> throws.
    let beyondThrew = false;
    try { demoReader.readRange(directEntry.path, directEntry.size + 1, 1); } catch (e) { beyondThrew = e.message.includes("beyond EOF"); }
    check("readRange: start > EOF throws", beyondThrew);

    // Peeled formula: fallback mode vs strict: true rejection vs Rust CLI `cat --range`.
    const rOut2 = path.join(rrTmp, "p1.bin");
    const c2 = runPrism(["cat", demoPath, peeledEntry.path, "--range", "4:64", "-o", rOut2]);
    const jFallback = demoReader.readRange(peeledEntry.path, 4, 64);
    check("readRange: peeled fallback matches rust cat --range",
      c2.status === 0 && jFallback.mode === "full-reconstruction" && jFallback.fullHashVerified === true
      && Buffer.from(jFallback.bytes).equals(readFileSync(rOut2)));

    let strictCode = "";
    try { demoReader.readRange(peeledEntry.path, 0, 10, { strict: true }); } catch (e) { strictCode = e.code; }
    check("readRange: strict=true rejects peeled formula (RANGE_UNSUPPORTED)", strictCode === "RANGE_UNSUPPORTED", `code=${strictCode}`);
  } finally {
    rmSync(rrTmp, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------
// Wave 1 Conformance: limits, canonical varints, DAG validation, path safety
// ---------------------------------------------------------------------------
console.log("\n== Wave 1: limits, canonical varints, DAG rules & path safety ==");
{
  const demoBytes = readFileSync(path.join(repoRoot, "samples", "demo_showcase.pzm"));
  const expectLimit = async (label, fn) => {
    let code = "";
    try { await fn(); } catch (e) { code = e.code; }
    check(label, code === "LIMIT_EXCEEDED", `code=${code}`);
  };
  await expectLimit("limits: maxFileCount trips LIMIT_EXCEEDED", () =>
    PzmArchiveReader.open(demoBytes, { limits: { maxFileCount: 2 } }));
  await expectLimit("limits: maxPathBytes trips LIMIT_EXCEEDED", () =>
    PzmArchiveReader.open(demoBytes, { limits: { maxPathBytes: 4 } }));
  await expectLimit("limits: maxClusterOutBytes trips LIMIT_EXCEEDED", () =>
    PzmArchiveReader.open(demoBytes, { limits: { maxClusterOutBytes: 1024 } }));
  await expectLimit("limits: maxIndexBytes trips LIMIT_EXCEEDED", () =>
    PzmArchiveReader.open(demoBytes, { limits: { maxIndexBytes: 16 } }));
  await expectLimit("limits: maxNodes trips LIMIT_EXCEEDED", () =>
    PzmArchiveReader.open(demoBytes, { limits: { maxNodes: 1 } }));
  await expectLimit("limits: maxRecipeBytes trips LIMIT_EXCEEDED", () =>
    PzmArchiveReader.open(demoBytes, { limits: { maxRecipeBytes: 2 } }));

  const tightExtract = await PzmArchiveReader.open(demoBytes, { limits: { maxTotalExtractBytes: 100 } });
  await expectLimit("limits: maxTotalExtractBytes trips on extractFile", () => tightExtract.extractFile(0));

  // Canonical LEB128 varint checks.
  const expectVarintErr = (label, bytes, maxBytes = 10) => {
    let threw = false;
    try { readVarintBig(Uint8Array.from(bytes), { cur: 0 }, maxBytes); } catch { threw = true; }
    check(label, threw);
  };
  expectVarintErr("varint: rejects overlong 0 [0x80, 0x00]", [0x80, 0x00]);
  expectVarintErr("varint: rejects overlong 1 [0x81, 0x00]", [0x81, 0x00]);
  expectVarintErr("varint: rejects >64-bit 10th byte payload > 1", [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02]);
  expectVarintErr("varint: rejects 11-byte encoding", [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x81, 0x00]);
  check("varint: accepts canonical u64::MAX",
    readVarintBig(Uint8Array.from([0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]), { cur: 0 }) === 0xffffffffffffffffn);
  expectVarintErr("varint: enforces custom maxVarintBytes", [0x80, 0x01], 1);

  // Per-opcode DAG validation checks.
  const expectDagErr = (label, nodes, payloadLen = 8) => {
    let threw = false;
    try { verifyDagRecipe(nodes, payloadLen); } catch { threw = true; }
    check(label, threw);
  };
  const raw4 = { kind: "raw", offset: 0, len: 4 };
  expectDagErr("dag: rejects Identity with spurious params", [{ op: 0x00, name: "Identity", outLen: 4, params: Uint8Array.from([1]), inputs: [raw4] }]);
  expectDagErr("dag: rejects FloatPlane bad width", [{ op: 0x04, name: "FloatPlane", outLen: 4, params: Uint8Array.from([3]), inputs: [raw4] }]);
  expectDagErr("dag: rejects Bitpack bad bits", [{ op: 0x09, name: "Bitpack", outLen: 4, params: Uint8Array.from([5]), inputs: [raw4] }]);
  expectDagErr("dag: rejects XorPrev stride 0", [{ op: 0x07, name: "XorPrev", outLen: 4, params: Uint8Array.from([0]), inputs: [raw4] }]);
  expectDagErr("dag: rejects YCoCgR bad channels", [{ op: 0x0E, name: "YCoCgR", outLen: 4, params: Uint8Array.from([2]), inputs: [raw4] }]);
  expectDagErr("dag: rejects Paeth2D wrong arity", [{ op: 0x0D, name: "Paeth2D", outLen: 4, params: new Uint8Array(6).fill(1), inputs: [raw4] }]);
  expectDagErr("dag: rejects FieldLz mode 2 wrong params", [{ op: 0x02, name: "FieldLz", outLen: 4, params: Uint8Array.from([2]), inputs: [raw4, raw4, raw4, raw4, raw4] }]);
  expectDagErr("dag: rejects ContextRans mode 3", [{ op: 0x12, name: "ContextRans", outLen: 4, params: Uint8Array.from([3]), inputs: [raw4] }]);
  {
    let emptyThrew = false;
    try { decodeDagRecipe(Uint8Array.from([0]), { cur: 0 }); } catch { emptyThrew = true; }
    check("dag: decodeDagRecipe rejects 0-node recipe", emptyThrew);
    let inputsCode = "";
    try { decodeDagRecipe(Uint8Array.from([1, 0x00, 4, 0, 9]), { cur: 0 }); } catch (e) { inputsCode = e.code; }
    check("dag: decodeDagRecipe rejects >maxInputs (LIMIT_EXCEEDED)", inputsCode === "LIMIT_EXCEEDED", `code=${inputsCode}`);
  }

  // Path safety helper checks.
  check("isSafeRelativePath: accepts valid paths",
    isSafeRelativePath("sub/file.txt") && isSafeRelativePath("empty_dir/") && isSafeRelativePath("a/b/c.json"));
  check("isSafeRelativePath: rejects unsafe paths",
    !isSafeRelativePath("")
    && !isSafeRelativePath("/etc/passwd")
    && !isSafeRelativePath("../escape.txt")
    && !isSafeRelativePath("a/../../escape.txt")
    && !isSafeRelativePath("a\\b.txt")
    && !isSafeRelativePath("C:/Windows/System32")
    && !isSafeRelativePath("a/\0b"));
}

// ---------------------------------------------------------------------------
// Wave 1 Conformance: web/prism_sdk.mjs API & AbortSignal
// ---------------------------------------------------------------------------
console.log("\n== Wave 1: web/prism_sdk.mjs API & AbortSignal ==");
{
  const demoBytes = readFileSync(path.join(repoRoot, "samples", "demo_showcase.pzm"));
  check("sdk: exports DEFAULT_LIMITS and PrismError",
    sdk.DEFAULT_LIMITS.maxNodes === 64 && sdk.DEFAULT_LIMITS.maxVarintBytes === 10
    && typeof sdk.PrismError === "function" && typeof sdk.isSafeRelativePath === "function");

  const arch = await sdk.openArchive(demoBytes);
  const entries = sdk.listEntries(arch);
  check("sdk: openArchive + listEntries (12 entries)", arch.fileCount === 12 && entries.length === 12);

  const direct = entries.find((e) => e.formula === "Canonical" && e.size > 100);
  const extracted = sdk.extractFile(arch, direct.path);
  check("sdk: extractFile by path verifies SHA-256",
    extracted.verified && extracted.sha256 === direct.sha256 && extracted.bytes.length === direct.size);

  const ranged = sdk.readRange(arch, direct.path, 5, 50);
  check("sdk: readRange matches extract slice",
    ranged.mode === "partial" && Buffer.from(ranged.bytes).equals(Buffer.from(extracted.bytes.subarray(5, 55))));

  const peeled = entries.find((e) => e.formula !== "Canonical");
  let rangeErrCode = "";
  try { sdk.readRange(arch, peeled.path, 0, 10, { strict: true }); } catch (e) {
    rangeErrCode = e instanceof sdk.PrismError ? e.code : "";
  }
  check("sdk: strict readRange throws PrismError(RANGE_UNSUPPORTED)", rangeErrCode === "RANGE_UNSUPPORTED");

  const report = await sdk.verifyArchive(arch);
  check("sdk: verifyArchive passes all 12 files", report.ok && report.passed === 12 && report.failed === 0);

  let limitCode = "";
  try { await sdk.openArchive(demoBytes, { limits: { maxNodes: 1 } }); } catch (e) {
    limitCode = e instanceof sdk.PrismError ? e.code : "";
  }
  check("sdk: openArchive throws PrismError(LIMIT_EXCEEDED)", limitCode === "LIMIT_EXCEEDED");

  let corruptCode = "";
  try { await sdk.openArchive(new Uint8Array([1, 2, 3, 4])); } catch (e) {
    corruptCode = e instanceof sdk.PrismError ? e.code : "";
  }
  check("sdk: openArchive throws PrismError(CORRUPT_ARCHIVE)", corruptCode === "CORRUPT_ARCHIVE");

  // AbortSignal cancellation (pre-aborted and mid-loop).
  const pre = new AbortController();
  pre.abort("stop now");
  let preCode = "";
  try { await sdk.openArchive(demoBytes, { signal: pre.signal }); } catch (e) {
    preCode = e instanceof sdk.PrismError ? e.code : "";
  }
  check("sdk: pre-aborted openArchive throws PrismError(ABORTED)", preCode === "ABORTED");

  const mid = new AbortController();
  let midCode = "";
  let seen = 0;
  try {
    sdk.verifyAllFiles(arch, {
      signal: mid.signal,
      onProgress: ({ done }) => {
        seen = done;
        if (done === 2) mid.abort("mid-run cancel");
      },
    });
  } catch (e) {
    midCode = e instanceof sdk.PrismError ? e.code : "";
  }
  check("sdk: mid-verifyAllFiles abort stops early with ABORTED", midCode === "ABORTED" && seen === 2, `code=${midCode} seen=${seen}`);
}

// ---------------------------------------------------------------------------
// Wave 1 Conformance: web/extractor.html static syntax & offline checks
// ---------------------------------------------------------------------------
console.log("\n== Wave 1: web/extractor.html static syntax & offline checks ==");
{
  const htmlPath = path.join(here, "extractor.html");
  const html = readFileSync(htmlPath, "utf8");
  check("extractor: references local ./pzm_decoder.js and ./prism_sdk.mjs",
    html.includes('src="./pzm_decoder.js"') && html.includes('from "./prism_sdk.mjs"'));
  const hasExternalUrl = /https?:\/\/|\/\/[a-z0-9.-]+\.[a-z]{2,}/i.test(html);
  check("extractor: zero external URLs / CDN links", !hasExternalUrl);
  check("extractor: no innerHTML usage (XSS-safe DOM construction)", !/\.innerHTML\b/.test(html));

  const modMatch = html.match(/<script\s+type="module">([\s\S]*?)<\/script>/);
  let syntaxOk = false;
  let syntaxDetail = "module script tag missing";
  if (modMatch) {
    const tmpJs = path.join(tmpdir(), `pzm-extractor-check-${process.pid}.mjs`);
    try {
      writeFileSync(tmpJs, modMatch[1]);
      const chk = spawnSync(process.execPath, ["--check", tmpJs], { encoding: "utf8" });
      syntaxOk = chk.status === 0;
      syntaxDetail = syntaxOk ? "node --check passed" : (chk.stderr || chk.stdout).trim();
    } finally {
      if (existsSync(tmpJs)) rmSync(tmpJs, { force: true });
    }
  }
  check("extractor: inline module JS passes node --check", syntaxOk, syntaxDetail);
}

// ---------------------------------------------------------------------------
// Matrix table + summary
// ---------------------------------------------------------------------------
console.log("\n== matrix results ==");
console.log("| level | mode | archive B | Rust verify+inspect+cat | JS (async) all files | wrong-pw | result |");
console.log("|------:|------|----------:|:-----------------------:|:--------------------:|:--------:|:------:|");
for (const c of cellResults) {
  const wrongOk = c.mode.startsWith("enc") ? (c.reasons.some((r) => /wrong-pw|missing-pw/.test(r)) ? "FAIL" : "reject") : "-";
  console.log(`| ${c.level} | ${c.mode} | ${c.archiveBytes} | ${c.reasons.some((r) => /verify|inspect|cat/.test(r)) ? "FAIL" : "PASS"} | ${c.reasons.some((r) => /^js /.test(r)) ? "FAIL" : "PASS"} (${c.jsMs.toFixed(0)} ms) | ${wrongOk} | ${c.ok ? "PASS" : "FAIL"} |`);
}
const cellsPassed = cellResults.filter((c) => c.ok).length;
console.log(`\nMATRIX_RESULT cells=${cellResults.length} passed=${cellsPassed} failed=${cellResults.length - cellsPassed} salt_regression=${saltRegressOk ? "pass" : "FAIL"} wasm=${wasmStatus}`);
console.log(`RESULT: ${passed} passed, ${failed} failed${failed ? " — " + failures.join("; ") : ""}`);
if (keepTmp) console.log(`(temp dir kept: ${tmp})`);
process.exit(failed === 0 && cellsPassed === cellResults.length && cellResults.length === 12 && saltRegressOk && wasmStatus !== "fail" ? 0 : 1);
