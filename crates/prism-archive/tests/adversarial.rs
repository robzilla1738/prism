#![forbid(unsafe_code)]

//! Deterministic adversarial mutation tests (X1, wave 2).
//!
//! These tests feed corrupted copies of `samples/demo_showcase.pzm` (and of a
//! freshly packed passphrase archive) to both readers and assert the security
//! invariants of the format:
//!
//! * **Never panic.** Every reader call is wrapped in
//!   `catch_unwind(AssertUnwindSafe(..))`; a panic is recorded as a failure
//!   with the exact mutation that reproduced it.
//! * **Never silently wrong output.** If extraction returns `Ok(bytes)`, the
//!   bytes must (a) match the SHA-256 / size recorded in the (possibly
//!   mutated) index entry and (b) be byte-identical to the file extracted
//!   from the pristine archive. The readers already enforce (a); (b) catches
//!   a mutation that rewrites index hashes to match garbage.
//! * Corruption must otherwise surface as `Err` (graceful rejection), never
//!   as a hang (durations are recorded; >5s per case is reported as slow).
//!
//! Mutations are driven by a seeded xorshift64* PRNG implemented below — no
//! `rand` dependency, fully reproducible. Seeds:
//!   single-byte flips  `SEED_FLIP  = 0x5851_4144_0000_0001`
//!   multi-byte spans   `SEED_MULTI = 0x5851_4144_0000_0002`
//!
//! A `[adversarial]` summary line (case counts, panics, silent-wrong cases,
//! stream-reader cases, slow cases) is printed with `eprintln!` at the end
//! of the main mutation test and is visible with `--nocapture`.
//!
//! Format offsets used by the targeted attacks (v1, see `prism_isa`):
//!   header  `0..4` magic `PZM\x01`, `4..8` flags LE, `8..24` salt (encrypted)
//!   footer  last 28 bytes: `idx_offset:u64le, idx_comp_len:u64le,
//!           idx_raw_len:u32le, idx_crc:u32le, magic MZP\x01`

use prism_archive::{
    pack_files_to_vec_with_options, verify_archive_bytes, verify_archive_bytes_with_passphrase,
    InputMemFile, PackOptions, StreamArchiveReader,
};
use prism_isa::{sha256, PZM_FLAG_ENCRYPTED, PZM_FLAG_PARITY, PZM_MAGIC_HEAD, PZM_MAGIC_TAIL};
use prism_vm::archive_reader::MemoryArchiveReader;
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Once;
use std::time::{Duration, Instant};

const DEMO: &[u8] = include_bytes!("../../../samples/demo_showcase.pzm");
const SEED_FLIP: u64 = 0x5851_4144_0000_0001;
const SEED_MULTI: u64 = 0x5851_4144_0000_0002;
const SLOW_THRESHOLD: Duration = Duration::from_secs(5);
const ENCRYPTED_PASSWORD: &[u8] = b"x1-adversarial-pw";

// ---------------------------------------------------------------------------
// Deterministic PRNG: xorshift64*
// ---------------------------------------------------------------------------

struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    fn new(seed: u64) -> Self {
        assert_ne!(seed, 0, "xorshift state must be nonzero");
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform-ish value in `0..n` (`n` must be > 0). Modulo bias is
    /// irrelevant for mutation fuzzing; determinism is what matters.
    fn below(&mut self, n: usize) -> usize {
        assert!(n > 0);
        (self.next_u64() % n as u64) as usize
    }

    fn nonzero_byte(&mut self) -> u8 {
        let b = (self.next_u64() >> 32) as u8;
        if b == 0 {
            0xFF
        } else {
            b
        }
    }
}

// ---------------------------------------------------------------------------
// Reporting helpers
// ---------------------------------------------------------------------------

static HOOK_ONCE: Once = Once::new();

/// Silence the default panic hook: panics are caught with `catch_unwind`
/// and reported structurally, so the default backtrace spam (potentially
/// hundreds of cases) would only bury the summary. A panic that escapes a
/// `catch_unwind` still fails its test.
fn silence_panic_hook() {
    HOOK_ONCE.call_once(|| {
        std::panic::set_hook(Box::new(|_| {}));
    });
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "<non-string panic payload>".to_string()
    }
}

#[derive(Default, Clone)]
struct Failure {
    label: String,
    detail: String,
}

#[derive(Default)]
struct Tally {
    cases: usize,
    mem_open_ok: usize,
    mem_open_err: usize,
    files_ok: usize,
    files_err: usize,
    stream_cases: usize,
    stream_open_ok: usize,
    stream_open_err: usize,
    stream_files_ok: usize,
    stream_files_err: usize,
    panics: Vec<Failure>,
    silent_wrong: Vec<Failure>,
    slow: Vec<Failure>,
}

struct PristineFile {
    path: String,
    sha256: [u8; 32],
    bytes: Vec<u8>,
}

struct Pristine {
    files: Vec<PristineFile>,
    by_path: HashMap<String, usize>,
    footer_start: usize,
    idx_offset: u64,
    idx_comp_len: u64,
    idx_crc: u32,
    first_cluster_offset: usize,
    first_cluster_len: usize,
}

fn hex32(digest: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in digest.iter() {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn footer_of(buf: &[u8]) -> (usize, u64, u64, u32) {
    let fstart = buf.len() - 28;
    let idx_offset = u64::from_le_bytes(buf[fstart..fstart + 8].try_into().unwrap());
    let idx_comp_len = u64::from_le_bytes(buf[fstart + 8..fstart + 16].try_into().unwrap());
    let idx_crc = u32::from_le_bytes(buf[fstart + 20..fstart + 24].try_into().unwrap());
    (fstart, idx_offset, idx_comp_len, idx_crc)
}

fn extract_pristine(demo: &[u8]) -> Pristine {
    let reader = MemoryArchiveReader::open(demo).expect("pristine demo must open");
    let mut files = Vec::new();
    let mut by_path = HashMap::new();
    for (i, entry) in reader.index.files.iter().enumerate() {
        let bytes = reader
            .extract_file(i)
            .expect("pristine demo file must extract");
        assert_eq!(bytes.len() as u64, entry.original_size, "pristine size");
        assert_eq!(sha256(&bytes), entry.sha256, "pristine sha");
        by_path.entry(entry.path.clone()).or_insert(files.len());
        files.push(PristineFile {
            path: entry.path.clone(),
            sha256: entry.sha256,
            bytes,
        });
    }
    assert!(!files.is_empty(), "pristine demo must contain files");
    let (footer_start, idx_offset, idx_comp_len, idx_crc) = footer_of(demo);
    let c0 = reader
        .index
        .clusters
        .first()
        .expect("pristine demo must have a cluster");
    Pristine {
        files,
        by_path,
        footer_start,
        idx_offset,
        idx_comp_len,
        idx_crc,
        first_cluster_offset: c0.file_offset as usize,
        first_cluster_len: c0.compressed_len as usize,
    }
}

/// Compare an `Ok` extraction against the pristine corpus. Returns
/// `Some(detail)` if the bytes are silently wrong.
fn silent_wrong_detail(
    pristine: &Pristine,
    idx: usize,
    path: &str,
    entry_sha: &[u8; 32],
    entry_size: u64,
    bytes: &[u8],
) -> Option<String> {
    if sha256(bytes) != *entry_sha || bytes.len() as u64 != entry_size {
        return Some(format!(
            "extract Ok but bytes do not match (mutated) index entry: \
             path={path:?} idx={idx} len={} want_len={entry_size} \
             sha={} want_sha={}",
            bytes.len(),
            hex32(&sha256(bytes)),
            hex32(entry_sha)
        ));
    }
    match pristine.by_path.get(path) {
        Some(&pidx) if pristine.files[pidx].path == path => {
            if pristine.files[pidx].bytes.as_slice() != bytes {
                return Some(format!(
                    "extract Ok with WRONG BYTES vs pristine: path={path:?} idx={idx} \
                     len={} pristine_len={} sha={} pristine_sha={}",
                    bytes.len(),
                    pristine.files[pidx].bytes.len(),
                    hex32(&sha256(bytes)),
                    hex32(&pristine.files[pidx].sha256)
                ));
            }
            None
        }
        _ => Some(format!(
            "extract Ok for path not present in pristine archive: path={path:?} idx={idx}"
        )),
    }
}

struct MemOutcome {
    open_ok: bool,
    files_ok: usize,
    files_err: usize,
    silent: Vec<String>,
    open_err: String,
}

/// One memory-reader attempt. Panics propagate to the caller's catch.
fn run_memory_once(buf: &[u8], pristine: &Pristine) -> MemOutcome {
    match MemoryArchiveReader::open(buf) {
        Err(e) => MemOutcome {
            open_ok: false,
            files_ok: 0,
            files_err: 0,
            silent: Vec::new(),
            open_err: e.to_string(),
        },
        Ok(reader) => {
            let mut out = MemOutcome {
                open_ok: true,
                files_ok: 0,
                files_err: 0,
                silent: Vec::new(),
                open_err: String::new(),
            };
            for idx in 0..reader.index.files.len() {
                let entry = &reader.index.files[idx];
                match reader.extract_file(idx) {
                    Ok(bytes) => {
                        out.files_ok += 1;
                        if let Some(d) = silent_wrong_detail(
                            pristine,
                            idx,
                            &entry.path,
                            &entry.sha256,
                            entry.original_size,
                            &bytes,
                        ) {
                            out.silent.push(d);
                        }
                    }
                    Err(_) => out.files_err += 1,
                }
            }
            out
        }
    }
}

static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_path(tag: &str) -> std::path::PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "prism_x1_adv_{}_{}_{}.pzm",
        std::process::id(),
        tag,
        n
    ))
}

#[allow(dead_code)]
struct StreamOutcome {
    open_ok: bool,
    files_ok: usize,
    files_err: usize,
    silent: Vec<String>,
    open_err: String,
}

/// One streaming-reader attempt on a temp file. The temp file is removed by
/// the caller even if this panics. Panics propagate to the caller's catch.
fn run_stream_once(path: &std::path::Path, pristine: &Pristine) -> StreamOutcome {
    match StreamArchiveReader::open(path) {
        Err(e) => StreamOutcome {
            open_ok: false,
            files_ok: 0,
            files_err: 0,
            silent: Vec::new(),
            open_err: e,
        },
        Ok(mut reader) => {
            let mut out = StreamOutcome {
                open_ok: true,
                files_ok: 0,
                files_err: 0,
                silent: Vec::new(),
                open_err: String::new(),
            };
            for idx in 0..reader.index.files.len() {
                let (entry_path, entry_sha, entry_size) = {
                    let e = &reader.index.files[idx];
                    (e.path.clone(), e.sha256, e.original_size)
                };
                match reader.extract_file_by_index(idx) {
                    Ok(bytes) => {
                        out.files_ok += 1;
                        if let Some(d) = silent_wrong_detail(
                            pristine,
                            idx,
                            &entry_path,
                            &entry_sha,
                            entry_size,
                            &bytes,
                        ) {
                            out.silent.push(d);
                        }
                    }
                    Err(_) => out.files_err += 1,
                }
            }
            out
        }
    }
}

/// Run one mutated buffer through the memory reader (always) and the
/// streaming reader (when `with_stream`), recording panics / silent-wrong
/// output / slow cases into `tally`. Never panics itself.
fn run_case(tally: &mut Tally, label: &str, buf: &[u8], pristine: &Pristine, with_stream: bool) {
    tally.cases += 1;
    let started = Instant::now();

    let mem = catch_unwind(AssertUnwindSafe(|| run_memory_once(buf, pristine)));
    match mem {
        Ok(out) => {
            if out.open_ok {
                tally.mem_open_ok += 1;
            } else {
                tally.mem_open_err += 1;
            }
            tally.files_ok += out.files_ok;
            tally.files_err += out.files_err;
            for d in out.silent {
                tally.silent_wrong.push(Failure {
                    label: label.to_string(),
                    detail: d,
                });
            }
        }
        Err(payload) => tally.panics.push(Failure {
            label: label.to_string(),
            detail: format!(
                "memory reader panicked: {}",
                panic_payload_message(payload.as_ref())
            ),
        }),
    }

    if with_stream {
        tally.stream_cases += 1;
        let path = temp_path("mut");
        let write_res = std::fs::write(&path, buf);
        match write_res {
            Err(e) => tally.silent_wrong.push(Failure {
                label: label.to_string(),
                detail: format!("could not write temp file for stream case: {e}"),
            }),
            Ok(()) => {
                let stream = catch_unwind(AssertUnwindSafe(|| run_stream_once(&path, pristine)));
                let _ = std::fs::remove_file(&path);
                match stream {
                    Ok(out) => {
                        if out.open_ok {
                            tally.stream_open_ok += 1;
                        } else {
                            tally.stream_open_err += 1;
                        }
                        tally.stream_files_ok += out.files_ok;
                        tally.stream_files_err += out.files_err;
                        for d in out.silent {
                            tally.silent_wrong.push(Failure {
                                label: label.to_string(),
                                detail: format!("stream reader: {d}"),
                            });
                        }
                    }
                    Err(payload) => tally.panics.push(Failure {
                        label: label.to_string(),
                        detail: format!(
                            "stream reader panicked: {}",
                            panic_payload_message(payload.as_ref())
                        ),
                    }),
                }
            }
        }
    }

    let elapsed = started.elapsed();
    if elapsed > SLOW_THRESHOLD {
        tally.slow.push(Failure {
            label: label.to_string(),
            detail: format!("case took {elapsed:?} (> {SLOW_THRESHOLD:?})"),
        });
    }
}

fn print_tally(context: &str, tally: &Tally) {
    eprintln!(
        "[adversarial:{context}] cases={} mem_open_ok={} mem_open_err={} \
         files_ok={} files_err={} stream_cases={} stream_open_ok={} \
         stream_open_err={} stream_files_ok={} stream_files_err={} \
         panics={} silent_wrong={} slow={}",
        tally.cases,
        tally.mem_open_ok,
        tally.mem_open_err,
        tally.files_ok,
        tally.files_err,
        tally.stream_cases,
        tally.stream_open_ok,
        tally.stream_open_err,
        tally.stream_files_ok,
        tally.stream_files_err,
        tally.panics.len(),
        tally.silent_wrong.len(),
        tally.slow.len()
    );
    for f in &tally.panics {
        eprintln!("  PANIC {}: {}", f.label, f.detail);
    }
    for f in &tally.silent_wrong {
        eprintln!("  SILENT-WRONG {}: {}", f.label, f.detail);
    }
    for f in &tally.slow {
        eprintln!("  SLOW {}: {}", f.label, f.detail);
    }
}

fn assert_tally_clean(context: &str, tally: &Tally) {
    assert!(
        tally.panics.is_empty(),
        "[{context}] {} panic(s) under mutation:\n{}",
        tally.panics.len(),
        tally
            .panics
            .iter()
            .map(|f| format!("  {}: {}", f.label, f.detail))
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        tally.silent_wrong.is_empty(),
        "[{context}] {} silent-wrong-output case(s):\n{}",
        tally.silent_wrong.len(),
        tally
            .silent_wrong
            .iter()
            .map(|f| format!("  {}: {}", f.label, f.detail))
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        tally.slow.is_empty(),
        "[{context}] {} slow/hang-suspect case(s):\n{}",
        tally.slow.len(),
        tally
            .slow
            .iter()
            .map(|f| format!("  {}: {}", f.label, f.detail))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

// ---------------------------------------------------------------------------
// Task 1: bulk seeded mutations of the demo archive
// ---------------------------------------------------------------------------

#[test]
fn adversarial_demo_mutations_never_panic_or_return_wrong_bytes() {
    silence_panic_hook();
    let pristine = extract_pristine(DEMO);
    let len = DEMO.len();
    let mut tally = Tally::default();
    let mut case_no: usize = 0;

    // Sanity: the pristine archive itself must extract cleanly (and through
    // the streaming reader), proving the harness compares against truth.
    run_case(&mut tally, "pristine(full)", DEMO, &pristine, true);
    let pristine_silent_before = tally.silent_wrong.len();
    assert_eq!(pristine_silent_before, 0, "pristine sanity must be clean");
    assert_eq!(tally.files_ok, pristine.files.len());

    // (a) Truncations: maintain at least 400 probes even for the more compact
    //     synthetic archive, plus boundary lengths 0, 1, and len-1.
    //     Full length is the pristine case above.
    let stride = (len / 400).clamp(1, 97);
    let mut trunc_lengths: Vec<usize> = (0..len).step_by(stride).collect();
    for extra in [0usize, 1, len.saturating_sub(1)] {
        if !trunc_lengths.contains(&extra) {
            trunc_lengths.push(extra);
        }
    }
    trunc_lengths.sort_unstable();
    for tlen in trunc_lengths {
        case_no += 1;
        let label = format!("truncate case#{case_no} len={tlen}/{len} seed=n/a");
        run_case(
            &mut tally,
            &label,
            &DEMO[..tlen],
            &pristine,
            case_no % 10 == 0,
        );
    }

    // (a') First/last byte flips of the full-length buffer.
    for (off, name) in [(0usize, "first"), (len - 1, "last")] {
        case_no += 1;
        let mut buf = DEMO.to_vec();
        buf[off] ^= 0xFF;
        let label = format!("byte-flip-{name} case#{case_no} off={off} xor=0xFF len={len}");
        run_case(&mut tally, &label, &buf, &pristine, true);
    }

    // (b) 300 seeded single-byte flips.
    let mut rng = XorShift64Star::new(SEED_FLIP);
    for i in 0..300 {
        case_no += 1;
        let off = rng.below(len);
        let mask = rng.nonzero_byte();
        let mut buf = DEMO.to_vec();
        buf[off] ^= mask;
        let label =
            format!("flip1 case#{case_no} i={i} off={off} xor=0x{mask:02X} seed={SEED_FLIP:#x}");
        run_case(&mut tally, &label, &buf, &pristine, case_no % 10 == 0);
    }

    // (c) 200 seeded multi-byte corruptions (span 2..=16 bytes).
    let mut rng = XorShift64Star::new(SEED_MULTI);
    for i in 0..200 {
        case_no += 1;
        let span = 2 + rng.below(15);
        let off = rng.below(len - span + 1);
        let mut buf = DEMO.to_vec();
        let mut masks = Vec::with_capacity(span);
        for k in 0..span {
            let m = rng.nonzero_byte();
            masks.push(m);
            buf[off + k] ^= m;
        }
        let masks_hex: Vec<String> = masks.iter().map(|m| format!("{m:02X}")).collect();
        let label = format!(
            "flipN case#{case_no} i={i} off={off} span={span} xor=[{}] seed={SEED_MULTI:#x}",
            masks_hex.join(",")
        );
        run_case(&mut tally, &label, &buf, &pristine, case_no % 10 == 0);
    }

    print_tally("demo-mutations", &tally);
    assert_tally_clean("demo-mutations", &tally);
    assert!(
        tally.mem_open_ok >= 1,
        "expected at least the pristine case to open successfully"
    );
}

// ---------------------------------------------------------------------------
// Task 2: targeted header / footer / index attacks
// ---------------------------------------------------------------------------

/// Assert a mutated buffer is rejected by the memory reader at open
/// (and, on a temp file, by the streaming reader). Panics are failures.
fn expect_open_err(tally: &mut Tally, benign: &mut Vec<String>, label: &str, buf: &[u8]) {
    tally.cases += 1;
    let mem = catch_unwind(AssertUnwindSafe(|| {
        MemoryArchiveReader::open(buf).map(|_| ())
    }));
    match mem {
        Err(payload) => tally.panics.push(Failure {
            label: label.to_string(),
            detail: format!("panicked: {}", panic_payload_message(payload.as_ref())),
        }),
        Ok(Ok(())) => benign.push(format!(
            "{label}: memory open unexpectedly SUCCEEDED (len={})",
            buf.len()
        )),
        Ok(Err(_)) => {}
    }
    // verify_archive_bytes must agree (it also extracts every file).
    let v = catch_unwind(AssertUnwindSafe(|| verify_archive_bytes(buf)));
    match v {
        Err(payload) => tally.panics.push(Failure {
            label: label.to_string(),
            detail: format!(
                "verify panicked: {}",
                panic_payload_message(payload.as_ref())
            ),
        }),
        Ok(Ok(n)) => benign.push(format!(
            "{label}: verify_archive_bytes unexpectedly Ok({n})"
        )),
        Ok(Err(_)) => {}
    }
    // Streaming reader on a temp file, when the case is not a pure
    // truncation that would make the temp write pointless-failing.
    tally.stream_cases += 1;
    let path = temp_path("targeted");
    if std::fs::write(&path, buf).is_ok() {
        let s = catch_unwind(AssertUnwindSafe(|| {
            StreamArchiveReader::open(&path).map(|_| ())
        }));
        let _ = std::fs::remove_file(&path);
        match s {
            Err(payload) => tally.panics.push(Failure {
                label: label.to_string(),
                detail: format!(
                    "stream open panicked: {}",
                    panic_payload_message(payload.as_ref())
                ),
            }),
            Ok(Ok(())) => {
                tally.stream_open_ok += 1;
                benign.push(format!("{label}: stream open unexpectedly SUCCEEDED"))
            }
            Ok(Err(_)) => tally.stream_open_err += 1,
        }
    }
}

/// For lenient-by-design spots (see test below): accept either Err, or Ok
/// with byte-exact pristine extraction, and record which happened as a
/// finding for the report.
fn expect_err_or_exact_pristine(
    tally: &mut Tally,
    benign: &mut Vec<String>,
    label: &str,
    buf: &[u8],
    pristine: &Pristine,
) {
    tally.cases += 1;
    let res = catch_unwind(AssertUnwindSafe(|| run_memory_once(buf, pristine)));
    match res {
        Err(payload) => tally.panics.push(Failure {
            label: label.to_string(),
            detail: format!("panicked: {}", panic_payload_message(payload.as_ref())),
        }),
        Ok(out) => {
            for d in &out.silent {
                tally.silent_wrong.push(Failure {
                    label: label.to_string(),
                    detail: d.clone(),
                });
            }
            if out.open_ok {
                tally.mem_open_ok += 1;
                tally.files_ok += out.files_ok;
                tally.files_err += out.files_err;
                benign.push(format!(
                    "{label}: LENIENT Ok (files_ok={} files_err={}) — \
                     extraction {}",
                    out.files_ok,
                    out.files_err,
                    if out.files_err == 0 && out.silent.is_empty() {
                        "byte-exact vs pristine"
                    } else if out.silent.is_empty() {
                        "byte-exact where Ok"
                    } else {
                        "WITH SILENT-WRONG (see failures)"
                    }
                ));
                if out.files_err > 0 {
                    tally.silent_wrong.push(Failure {
                        label: label.to_string(),
                        detail: format!(
                            "flags/header leniency opened an archive whose extraction then failed for {} file(s)",
                            out.files_err
                        ),
                    });
                }
            } else {
                tally.mem_open_err += 1;
                benign.push(format!("{label}: Err ({})", out.open_err));
            }
        }
    }
}

#[test]
fn adversarial_targeted_header_and_index_attacks() {
    silence_panic_hook();
    let pristine = extract_pristine(DEMO);
    let len = DEMO.len();
    let fstart = pristine.footer_start;
    let idx_off = pristine.idx_offset as usize;
    let mut tally = Tally::default();
    let mut benign: Vec<String> = Vec::new();

    let with_bytes = |mutate: &dyn Fn(&mut Vec<u8>)| -> Vec<u8> {
        let mut b = DEMO.to_vec();
        mutate(&mut b);
        b
    };

    // -- Must Err at open: magics -------------------------------------------
    for (off, name) in [(0usize, "head[0]"), (3, "head[3]")] {
        let b = with_bytes(&|b| b[off] ^= 0xFF);
        expect_open_err(
            &mut tally,
            &mut benign,
            &format!("header-magic flip {name}"),
            &b,
        );
    }
    for k in 0..4 {
        let off = fstart + 24 + k;
        let b = with_bytes(&move |b| b[off] ^= 0xFF);
        expect_open_err(
            &mut tally,
            &mut benign,
            &format!("footer-magic flip byte{k} off={off}"),
            &b,
        );
    }

    // -- Must Err at open: idx_offset / idx_comp_len -------------------------
    let idx_cases: Vec<(String, u64, Option<u64>)> = vec![
        ("idx_offset=u64::MAX".into(), u64::MAX, None),
        ("idx_offset=len+1000".into(), len as u64 + 1000, None),
        ("idx_offset=0".into(), 0, None),
        ("idx_offset=8".into(), 8, None),
        ("idx_offset=fstart".into(), fstart as u64, None),
        ("idx_offset=idx_off-1".into(), pristine.idx_offset - 1, None),
        (
            "idx_comp_len=u64::MAX".into(),
            pristine.idx_offset,
            Some(u64::MAX),
        ),
        ("idx_comp_len=0".into(), pristine.idx_offset, Some(0)),
        (
            "idx_comp_len=idx_len+1".into(),
            pristine.idx_offset,
            Some(pristine.idx_comp_len + 1),
        ),
        ("idx_comp_len=1".into(), pristine.idx_offset, Some(1)),
    ];
    for (name, off_val, len_val) in idx_cases {
        let b = with_bytes(&|b| {
            b[fstart..fstart + 8].copy_from_slice(&off_val.to_le_bytes());
            if let Some(l) = len_val {
                b[fstart + 8..fstart + 16].copy_from_slice(&l.to_le_bytes());
            }
        });
        expect_open_err(&mut tally, &mut benign, &format!("footer {name}"), &b);
    }

    // -- Must Err at open: index CRC (footer field and index frame bytes) ---
    {
        let b = with_bytes(&|b| b[fstart + 20] ^= 0xFF);
        expect_open_err(&mut tally, &mut benign, "idx_crc field flip", &b);
    }
    for rel in [
        0usize,
        5,
        (pristine.idx_comp_len as usize).saturating_sub(1),
    ] {
        let off = idx_off + rel;
        let b = with_bytes(&move |b| b[off] ^= 0xFF);
        expect_open_err(
            &mut tally,
            &mut benign,
            &format!("index-frame byte flip rel={rel} off={off}"),
            &b,
        );
    }

    // -- Must Err at open: encrypted bit set on a plaintext archive ----------
    {
        let b = with_bytes(&|b| {
            let mut f = u32::from_le_bytes(b[4..8].try_into().unwrap()) | PZM_FLAG_ENCRYPTED;
            b[4..8].copy_from_slice(&mut f.to_le_bytes());
            let _ = &mut f;
        });
        expect_open_err(
            &mut tally,
            &mut benign,
            "flags encrypted-bit on plaintext (no pw)",
            &b,
        );
        // With *a* password it must still fail (bytes 8..24 become a bogus
        // salt and the index AEAD tag check must reject).
        tally.cases += 1;
        let r = catch_unwind(AssertUnwindSafe(|| {
            MemoryArchiveReader::open_with_passphrase(&b, Some(b"irrelevant-pw")).map(|_| ())
        }));
        match r {
            Err(p) => tally.panics.push(Failure {
                label: "flags encrypted-bit with pw".into(),
                detail: panic_payload_message(p.as_ref()),
            }),
            Ok(Ok(())) => benign.push(
                "flags encrypted-bit on plaintext WITH pw: open unexpectedly SUCCEEDED".to_string(),
            ),
            Ok(Err(_)) => {}
        }
    }

    // -- Must Err at extract: cluster data corruption (cluster CRC) ----------
    {
        let off = pristine.first_cluster_offset;
        let b = with_bytes(&move |b| b[off] ^= 0xFF);
        tally.cases += 1;
        let res = catch_unwind(AssertUnwindSafe(|| run_memory_once(&b, &pristine)));
        match res {
            Err(p) => tally.panics.push(Failure {
                label: format!("cluster0 data flip off={off}"),
                detail: panic_payload_message(p.as_ref()),
            }),
            Ok(out) => {
                for d in &out.silent {
                    tally.silent_wrong.push(Failure {
                        label: format!("cluster0 data flip off={off}"),
                        detail: d.clone(),
                    });
                }
                if out.open_ok && out.files_err == 0 && out.files_ok > 0 {
                    tally.silent_wrong.push(Failure {
                        label: format!("cluster0 data flip off={off}"),
                        detail: "extraction succeeded for every file despite corrupted cluster0 (no parity in demo?)".into(),
                    });
                }
                benign.push(format!(
                    "cluster0 data flip off={off}: open_ok={} files_ok={} files_err={}",
                    out.open_ok, out.files_ok, out.files_err
                ));
            }
        }
        // verify_archive_bytes must also reject it.
        let v = catch_unwind(AssertUnwindSafe(|| verify_archive_bytes(&b)));
        match v {
            Ok(Ok(n)) => tally.silent_wrong.push(Failure {
                label: format!("cluster0 data flip off={off} verify"),
                detail: format!("verify_archive_bytes unexpectedly Ok({n})"),
            }),
            Ok(Err(_)) => {}
            Err(p) => tally.panics.push(Failure {
                label: "cluster0 verify".into(),
                detail: panic_payload_message(p.as_ref()),
            }),
        }
        // Streaming reader must reject extraction too (open may succeed).
        tally.stream_cases += 1;
        let path = temp_path("cluster");
        if std::fs::write(&path, &b).is_ok() {
            let s = catch_unwind(AssertUnwindSafe(|| run_stream_once(&path, &pristine)));
            let _ = std::fs::remove_file(&path);
            match s {
                Ok(out) => {
                    tally.stream_files_ok += out.files_ok;
                    tally.stream_files_err += out.files_err;
                    for d in out.silent {
                        tally.silent_wrong.push(Failure {
                            label: "cluster0 stream".into(),
                            detail: d,
                        });
                    }
                    if out.open_ok && out.files_err == 0 && out.files_ok > 0 {
                        tally.silent_wrong.push(Failure {
                            label: "cluster0 stream".into(),
                            detail: "stream extraction succeeded for every file despite corrupted cluster0".into(),
                        });
                    }
                }
                Err(p) => tally.panics.push(Failure {
                    label: "cluster0 stream".into(),
                    detail: panic_payload_message(p.as_ref()),
                }),
            }
        }
    }

    // -- Lenient spots: Err OR byte-exact Ok, classified as findings ---------
    // (a) Parity bit set on a parity-free archive: the reader probes for the
    //     parity magic, finds none, and carries on. Benign, but the flag is
    //     not validated.
    {
        let b = with_bytes(&|b| {
            let f = u32::from_le_bytes(b[4..8].try_into().unwrap()) | PZM_FLAG_PARITY;
            b[4..8].copy_from_slice(&f.to_le_bytes());
        });
        expect_err_or_exact_pristine(
            &mut tally,
            &mut benign,
            "flags parity-bit set on parity-free demo",
            &b,
            &pristine,
        );
    }
    // (b) Unknown/reserved flag bits: currently ignored by both readers.
    for bit in [0x0000_0004u32, 0x0000_0008, 0x8000_0000, 0xFFFF_FFFC] {
        let b = with_bytes(&move |b| {
            let f = u32::from_le_bytes(b[4..8].try_into().unwrap()) | bit;
            b[4..8].copy_from_slice(&f.to_le_bytes());
        });
        expect_err_or_exact_pristine(
            &mut tally,
            &mut benign,
            &format!("flags unknown bits set {bit:#010x}"),
            &b,
            &pristine,
        );
    }
    // (c) Footer idx_raw_len is written by the packer but not consulted by
    //     either reader, so flipping it changes nothing.
    {
        let b = with_bytes(&|b| b[fstart + 16] ^= 0xFF);
        expect_err_or_exact_pristine(
            &mut tally,
            &mut benign,
            "footer idx_raw_len flip (unvalidated field)",
            &b,
            &pristine,
        );
    }
    // (d) Header magic constant sanity for the offsets above.
    assert_eq!(&DEMO[..4], &PZM_MAGIC_HEAD);
    assert_eq!(&DEMO[len - 4..], &PZM_MAGIC_TAIL);
    let _ = pristine.idx_crc;
    let _ = pristine.first_cluster_len;

    eprintln!("[adversarial:targeted] classification of lenient/unexpected outcomes:");
    for line in &benign {
        eprintln!("  FINDING-CANDIDATE {line}");
    }
    print_tally("targeted", &tally);
    assert_tally_clean("targeted", &tally);
    // Any "unexpectedly SUCCEEDED" open/verify for the must-Err cases above
    // is recorded in `benign` with that wording; treat it as a failure so
    // the coordinator sees a red test rather than a buried printout.
    let unexpected: Vec<&String> = benign
        .iter()
        .filter(|l| l.contains("unexpectedly"))
        .collect();
    assert!(
        unexpected.is_empty(),
        "targeted attacks that unexpectedly succeeded:\n{}",
        unexpected
            .iter()
            .map(|s| format!("  {s}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

// ---------------------------------------------------------------------------
// Task 3: encrypted archive mutations
// ---------------------------------------------------------------------------

fn pack_encrypted(payload: &[u8]) -> Vec<u8> {
    let files = vec![InputMemFile {
        path: "secret.txt".to_string(),
        bytes: payload.to_vec(),
        mode: 0o644,
        mtime: 1_700_000_000,
    }];
    let opts = PackOptions {
        level: 1,
        verify_after: true,
        passphrase: Some(String::from_utf8(ENCRYPTED_PASSWORD.to_vec()).unwrap()),
        parity: false,
    };
    let (pzm, stats) = pack_files_to_vec_with_options(&files, &opts)
        .expect("packing the encrypted fixture must succeed");
    assert!(stats.encrypted, "fixture must be encrypted");
    assert!(!stats.has_parity, "fixture must be parity-free");
    pzm
}

/// Assert `open_with_passphrase` (+ verify) rejects `buf` with `pass`,
/// without panicking. Extract-level rejection is asserted separately by
/// the cluster-ciphertext/tag cases.
fn expect_enc_open_err(tally: &mut Tally, benign: &mut Vec<String>, label: &str, buf: &[u8]) {
    tally.cases += 1;
    let r = catch_unwind(AssertUnwindSafe(|| {
        MemoryArchiveReader::open_with_passphrase(buf, Some(ENCRYPTED_PASSWORD)).map(|_| ())
    }));
    match r {
        Err(p) => tally.panics.push(Failure {
            label: label.to_string(),
            detail: panic_payload_message(p.as_ref()),
        }),
        Ok(Ok(())) => benign.push(format!("{label}: open unexpectedly SUCCEEDED")),
        Ok(Err(_)) => {}
    }
    let v = catch_unwind(AssertUnwindSafe(|| {
        verify_archive_bytes_with_passphrase(buf, Some(ENCRYPTED_PASSWORD))
    }));
    match v {
        Err(p) => tally.panics.push(Failure {
            label: label.to_string(),
            detail: format!("verify panicked: {}", panic_payload_message(p.as_ref())),
        }),
        Ok(Ok(n)) => benign.push(format!("{label}: verify unexpectedly Ok({n})")),
        Ok(Err(_)) => {}
    }
    // No-password open must additionally be AuthRequired-style Err.
    let r2 = catch_unwind(AssertUnwindSafe(|| {
        MemoryArchiveReader::open_with_passphrase(buf, None).map(|_| ())
    }));
    match r2 {
        Err(p) => tally.panics.push(Failure {
            label: label.to_string(),
            detail: format!("no-pw open panicked: {}", panic_payload_message(p.as_ref())),
        }),
        Ok(Ok(())) => benign.push(format!("{label}: no-password open unexpectedly SUCCEEDED")),
        Ok(Err(_)) => {}
    }
}

/// Assert extraction of file 0 fails (without panic / garbage) for a buffer
/// whose index is intact but whose (single) cluster is tampered with.
fn expect_enc_extract_err(tally: &mut Tally, benign: &mut Vec<String>, label: &str, buf: &[u8]) {
    tally.cases += 1;
    let r = catch_unwind(AssertUnwindSafe(|| {
        let reader = MemoryArchiveReader::open_with_passphrase(buf, Some(ENCRYPTED_PASSWORD))?;
        reader.extract_file(0)
    }));
    match r {
        Err(p) => tally.panics.push(Failure {
            label: label.to_string(),
            detail: panic_payload_message(p.as_ref()),
        }),
        Ok(Ok(bytes)) => benign.push(format!(
            "{label}: extract unexpectedly Ok({} bytes, sha={})",
            bytes.len(),
            hex32(&sha256(&bytes))
        )),
        Ok(Err(_)) => {}
    }
}

/// Assert the streaming reader rejects `buf` at open or at extraction.
fn expect_enc_stream_err(tally: &mut Tally, benign: &mut Vec<String>, label: &str, buf: &[u8]) {
    tally.stream_cases += 1;
    let path = temp_path("enc");
    if std::fs::write(&path, buf).is_err() {
        return;
    }
    let r = catch_unwind(AssertUnwindSafe(|| {
        let mut reader =
            StreamArchiveReader::open_with_passphrase(&path, Some(ENCRYPTED_PASSWORD))?;
        reader.extract_file_by_index(0)
    }));
    let _ = std::fs::remove_file(&path);
    match r {
        Err(p) => tally.panics.push(Failure {
            label: label.to_string(),
            detail: format!("stream panicked: {}", panic_payload_message(p.as_ref())),
        }),
        Ok(Ok(bytes)) => benign.push(format!(
            "{label} [stream]: extract unexpectedly Ok({} bytes)",
            bytes.len()
        )),
        Ok(Err(_)) => {}
    }
}

#[test]
fn adversarial_encrypted_archive_mutations() {
    silence_panic_hook();
    // Small, deterministic payload (text + a seeded binary tail).
    let mut rng = XorShift64Star::new(0xEC0F_1234_5678_9ABC);
    let mut payload: Vec<u8> = b"top secret, do not mutate\n".repeat(120);
    for _ in 0..913 {
        payload.push((rng.next_u64() >> 32) as u8);
    }
    let pristine = pack_encrypted(&payload);
    let plen = pristine.len();
    let (fstart, idx_off, idx_len, _idx_crc) = footer_of(&pristine);
    let idx_off = idx_off as usize;
    let idx_len = idx_len as usize;

    // Sanity: pristine encrypted archive opens/extracts with the right
    // password, and rejects wrong/no password.
    {
        let reader = MemoryArchiveReader::open_with_passphrase(&pristine, Some(ENCRYPTED_PASSWORD))
            .expect("pristine encrypted archive must open");
        assert_eq!(
            reader.extract_file(0).expect("pristine extract"),
            payload,
            "pristine encrypted roundtrip"
        );
        assert_eq!(
            MemoryArchiveReader::open_with_passphrase(&pristine, None).map(|_| ()),
            Err(prism_isa::IsaError::AuthRequired)
        );
        assert!(
            MemoryArchiveReader::open_with_passphrase(&pristine, Some(b"wrong-pw")).is_err(),
            "wrong password must Err"
        );
        assert_eq!(
            verify_archive_bytes_with_passphrase(&pristine, Some(ENCRYPTED_PASSWORD)).unwrap(),
            1
        );
    }

    let cluster0 = {
        let r =
            MemoryArchiveReader::open_with_passphrase(&pristine, Some(ENCRYPTED_PASSWORD)).unwrap();
        let c = r.index.clusters[0];
        (c.file_offset as usize, c.compressed_len as usize)
    };

    let mut tally = Tally::default();
    let mut benign: Vec<String> = Vec::new();
    let with_bytes = |mutate: &dyn Fn(&mut Vec<u8>)| -> Vec<u8> {
        let mut b = pristine.to_vec();
        mutate(&mut b);
        b
    };

    // Wrong password on the pristine archive.
    {
        tally.cases += 1;
        let r = catch_unwind(AssertUnwindSafe(|| {
            MemoryArchiveReader::open_with_passphrase(&pristine, Some(b"wrong-pw")).map(|_| ())
        }));
        match r {
            Err(p) => tally.panics.push(Failure {
                label: "wrong password".into(),
                detail: panic_payload_message(p.as_ref()),
            }),
            Ok(Ok(())) => benign.push("wrong password: open unexpectedly SUCCEEDED".into()),
            Ok(Err(_)) => {}
        }
    }

    // Salt flips (header bytes 8..24): derived key changes, index AEAD fails.
    for off in [8usize, 15, 23] {
        let b = with_bytes(&move |b| b[off] ^= 0xFF);
        expect_enc_open_err(&mut tally, &mut benign, &format!("salt flip off={off}"), &b);
        expect_enc_stream_err(&mut tally, &mut benign, &format!("salt flip off={off}"), &b);
    }

    // Index-frame AEAD tag flips: tag = last 16 bytes of the index frame.
    for rel in [idx_len - 16, idx_len - 1] {
        let off = idx_off + rel;
        let b = with_bytes(&move |b| b[off] ^= 0xFF);
        expect_enc_open_err(
            &mut tally,
            &mut benign,
            &format!("index AEAD tag flip rel={rel} off={off}"),
            &b,
        );
        expect_enc_stream_err(
            &mut tally,
            &mut benign,
            &format!("index AEAD tag flip rel={rel}"),
            &b,
        );
    }

    // Index ciphertext flip: AEAD must reject at open.
    {
        let off = idx_off + 3;
        let b = with_bytes(&move |b| b[off] ^= 0xFF);
        expect_enc_open_err(
            &mut tally,
            &mut benign,
            &format!("index ciphertext flip off={off}"),
            &b,
        );
    }

    // Cluster AEAD tag flip (last byte of cluster 0's frame): index intact,
    // extraction must Err (no parity to heal it).
    {
        let off = cluster0.0 + cluster0.1 - 1;
        let b = with_bytes(&move |b| b[off] ^= 0xFF);
        expect_enc_extract_err(
            &mut tally,
            &mut benign,
            &format!("cluster0 AEAD tag flip off={off}"),
            &b,
        );
        expect_enc_stream_err(
            &mut tally,
            &mut benign,
            &format!("cluster0 AEAD tag flip off={off}"),
            &b,
        );
    }

    // Cluster ciphertext flip (middle of cluster 0): extraction must Err.
    {
        let off = cluster0.0 + cluster0.1 / 2;
        let b = with_bytes(&move |b| b[off] ^= 0xFF);
        expect_enc_extract_err(
            &mut tally,
            &mut benign,
            &format!("cluster0 ciphertext flip off={off}"),
            &b,
        );
        expect_enc_stream_err(
            &mut tally,
            &mut benign,
            &format!("cluster0 ciphertext flip off={off}"),
            &b,
        );
    }

    // Footer magic / encrypted-flag sanity on the encrypted fixture.
    {
        let b = with_bytes(&|b| b[fstart + 24] ^= 0xFF);
        expect_enc_open_err(&mut tally, &mut benign, "encrypted footer-magic flip", &b);
    }
    {
        // Clearing the encrypted bit turns the salt bytes into bogus
        // "cluster 0" data; open may succeed but extraction must not
        // produce the payload (and must not panic).
        let b = with_bytes(&|b| {
            let f = u32::from_le_bytes(b[4..8].try_into().unwrap()) & !PZM_FLAG_ENCRYPTED;
            b[4..8].copy_from_slice(&f.to_le_bytes());
        });
        tally.cases += 1;
        let r = catch_unwind(AssertUnwindSafe(|| {
            let reader = MemoryArchiveReader::open(&b)?;
            reader.extract_file(0)
        }));
        match r {
            Err(p) => tally.panics.push(Failure {
                label: "encrypted-bit cleared".into(),
                detail: panic_payload_message(p.as_ref()),
            }),
            Ok(Ok(bytes)) => benign.push(format!(
                "encrypted-bit cleared: extract Ok({} bytes) — payload preserved: {}",
                bytes.len(),
                bytes == payload
            )),
            Ok(Err(_)) => {}
        }
    }
    let _ = plen;

    eprintln!("[adversarial:encrypted] unexpected successes (findings if any):");
    for line in &benign {
        eprintln!("  FINDING-CANDIDATE {line}");
    }
    print_tally("encrypted", &tally);
    assert_tally_clean("encrypted", &tally);
    let unexpected: Vec<&String> = benign
        .iter()
        .filter(|l| l.contains("unexpectedly"))
        .collect();
    assert!(
        unexpected.is_empty(),
        "encrypted mutations that unexpectedly succeeded:\n{}",
        unexpected
            .iter()
            .map(|s| format!("  {s}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}
