#![forbid(unsafe_code)]

//! Lab conformance tests (Worker W4): self-contained, never-skip coverage.
//!
//! Unlike `conformance.rs`, nothing here silently returns early when a
//! host-specific fixture is missing. Every fixture is either constructed
//! byte-by-byte in this file or extracted from the shipped
//! `samples/demo_showcase.pzm` (read via `MemoryArchiveReader`), so these
//! tests run identically on any machine with only this repository.
//!
//! Coverage:
//! - Baseline SOF0 + Progressive SOF2 JPEG: byte-identical roundtrip and
//!   `jpegs_peeled >= 1` when re-packed with `pack_files_to_vec_with_options`.
//! - PDF with `/FlateDecode` streams: byte-identical roundtrip and
//!   `containers_peeled >= 1` / `pdf_streams_peeled >= 1`.
//! - Hand-built stored-entry ZIP + loose duplicate file: cross-container
//!   dedup (`dedup_saved_bytes` covers the duplicated payload) and a
//!   combined archive smaller than the two archives packed separately.
//! - Corruption: a flipped byte inside a packed cluster must make
//!   verification/extraction fail (no parity healing configured).
//! - Edge cases: empty file, 1-byte file, all 256 byte values repeated,
//!   zero-filled file, and a deeply nested path — via memory pack and via a
//!   real temp-dir filesystem roundtrip through `pack_path_with_options`.

use std::path::{Path, PathBuf};

use prism_archive::{
    pack_files_to_vec_with_options, pack_path_with_options, unpack_path, verify_archive_bytes,
    InputMemFile, PackOptions, StreamArchiveReader,
};
use prism_isa::{crc32_ieee, sha256};
use prism_peel::peel_zip_verified;
use prism_vm::archive_reader::{FileFormula, MemoryArchiveReader};

const MTIME: u64 = 1_766_061_000;

fn opts(level: u8) -> PackOptions {
    PackOptions {
        level,
        verify_after: true,
        passphrase: None,
        parity: false,
    }
}

fn mem(path: &str, bytes: Vec<u8>) -> InputMemFile {
    InputMemFile {
        path: path.to_string(),
        bytes,
        mode: 0o644,
        mtime: MTIME,
    }
}

/// Pack in memory, verify, and assert every file roundtrips byte-identically.
fn pack_roundtrip(files: &[InputMemFile], level: u8) -> (Vec<u8>, prism_archive::PackStats) {
    let (pzm, stats) = pack_files_to_vec_with_options(files, &opts(level))
        .expect("pack_files_to_vec_with_options must succeed on lab fixtures");
    assert_eq!(
        verify_archive_bytes(&pzm).expect("freshly packed archive must verify"),
        files.len()
    );
    let reader = MemoryArchiveReader::open(&pzm).expect("freshly packed archive must open");
    assert_eq!(reader.index.files.len(), files.len());
    for (i, f) in files.iter().enumerate() {
        let extracted = reader
            .extract_file(i)
            .unwrap_or_else(|e| panic!("extract_file({i}={}) failed: {e:?}", f.path));
        assert_eq!(
            extracted, f.bytes,
            "byte-identical roundtrip required for {}",
            f.path
        );
        assert_eq!(reader.index.files[i].path, f.path);
    }
    (pzm, stats)
}

/// Path to the shipped demo archive, resolved relative to this crate so the
/// test is independent of the current working directory.
fn demo_pzm_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../samples/demo_showcase.pzm")
        .canonicalize()
        .expect("samples/demo_showcase.pzm must exist in the repository (lab tests never skip)")
}

/// Extract one bundled file from the shipped demo archive. Panics (never
/// skips) if the entry is absent.
fn extract_demo_entry(archive: &[u8], name: &str) -> Vec<u8> {
    let reader = MemoryArchiveReader::open(archive).expect("demo archive must open");
    let idx = reader
        .index
        .files
        .iter()
        .position(|f| f.path == name)
        .unwrap_or_else(|| panic!("demo archive must contain {name}"));
    let bytes = reader
        .extract_file(idx)
        .unwrap_or_else(|e| panic!("demo entry {name} must extract: {e:?}"));
    assert_eq!(bytes.len() as u64, reader.index.files[idx].original_size);
    bytes
}

fn demo_bytes(name: &str) -> Vec<u8> {
    let archive = std::fs::read(demo_pzm_path()).expect("demo archive must be readable");
    extract_demo_entry(&archive, name)
}

/// Collect SOF marker bytes (0xC0/0xC1/0xC2) appearing before the first SOS.
fn jpeg_sof_markers(jpeg: &[u8]) -> Vec<u8> {
    assert!(jpeg.len() >= 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8, "must start with SOI");
    let mut markers = Vec::new();
    let mut i = 2usize;
    while i + 1 < jpeg.len() {
        if jpeg[i] != 0xFF {
            break;
        }
        let marker = jpeg[i + 1];
        if marker == 0xDA {
            break; // SOS: entropy-coded data follows; no more SOF ahead.
        }
        if marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            i += 2;
            continue;
        }
        assert!(i + 3 < jpeg.len(), "truncated JPEG segment header");
        let seg_len = u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]) as usize;
        assert!(seg_len >= 2, "invalid JPEG segment length");
        if matches!(marker, 0xC0 | 0xC1 | 0xC2) {
            markers.push(marker);
        }
        i += 2 + seg_len;
    }
    markers
}

/// Build a minimal stored-entry (method 0) ZIP byte-by-byte: local headers,
/// central directory, and end-of-central-directory record. No ZIP writer is
/// shipped with prism-peel (it only peels), so the fixture is constructed
/// here with correct CRC-32 values.
fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut centrals: Vec<Vec<u8>> = Vec::new();
    for (name, data) in entries {
        let name = name.as_bytes();
        let crc = crc32_ieee(data);
        let local_offset = out.len() as u32;
        // Local file header (30 bytes) + name + stored data.
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes()); // PK\x03\x04
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method 0 = stored
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes()); // compressed size
        out.extend_from_slice(&(data.len() as u32).to_le_bytes()); // uncompressed size
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name);
        out.extend_from_slice(data);
        // Central directory header (46 bytes) + name.
        let mut cd: Vec<u8> = Vec::new();
        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes()); // PK\x01\x02
        cd.extend_from_slice(&20u16.to_le_bytes()); // version made by
        cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
        cd.extend_from_slice(&0u16.to_le_bytes()); // flags
        cd.extend_from_slice(&0u16.to_le_bytes()); // method 0
        cd.extend_from_slice(&0u16.to_le_bytes()); // mod time
        cd.extend_from_slice(&0u16.to_le_bytes()); // mod date
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
        cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
        cd.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        cd.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        cd.extend_from_slice(&local_offset.to_le_bytes());
        cd.extend_from_slice(name);
        centrals.push(cd);
    }
    let cd_offset = out.len() as u32;
    let mut cd_size = 0u32;
    for cd in &centrals {
        out.extend_from_slice(cd);
        cd_size += cd.len() as u32;
    }
    // End of central directory (22 bytes).
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes()); // PK\x05\x06
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // disk with CD start
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out
}

/// Unique temp directory that removes itself on drop.
struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "prism-lab-{}-{tag}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create lab temp dir");
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn lab_demo_showcase_verifies_and_contains_bundled_fixtures() {
    let archive = std::fs::read(demo_pzm_path()).expect("demo archive readable");
    let n = verify_archive_bytes(&archive).expect("shipped demo archive must verify");
    assert_eq!(n, 12, "demo archive ships 12 files");
    // The sample comes from the v1.0 writer, not the current packer under test.
    // In particular, its modes are legacy permission bits without entry kinds.
    assert_eq!(&archive[..8], b"PZM\x01\0\0\0\0");
    let reader = MemoryArchiveReader::open(&archive).unwrap();
    assert!(reader.index.files.iter().all(|f| f.mode == 0o644 && f.mtime == 0));
    let pdf = &reader.index.files[0];
    assert_eq!(pdf.path, "atlas_panels.pdf");
    let FileFormula::PeeledPdf { segments, suffix_offset, suffix_len, .. } = &pdf.formula else {
        panic!("atlas must use the v1 ordered PDF segment formula");
    };
    assert_eq!(segments.len(), 4);
    let mut next_prefix = 0;
    for segment in segments {
        assert_eq!(segment.prefix_offset, next_prefix);
        assert!(segment.prefix_len > 0 && segment.expected_compressed_len > 0);
        next_prefix += segment.prefix_len;
    }
    assert_eq!(*suffix_offset, next_prefix);
    assert!(*suffix_len > 0);
    let formula = |path| {
        &reader.index.files.iter().find(|f| f.path == path).expect(path).formula
    };
    assert!(matches!(formula("grid_sprite_indexed.png"), FileFormula::DirectChunks(_)));
    assert!(matches!(formula("grid_sprite_rgb.png"), FileFormula::PeeledPng { .. }));
    assert!(matches!(formula("kit_snapshot.tar"), FileFormula::PeeledTar { .. }));
    for path in ["schedule_a.docx", "schedule_b.docx"] {
        assert!(matches!(formula(path), FileFormula::PeeledZip { .. }));
    }
    let jpeg_grid = |path| match formula(path) {
        FileFormula::PeeledJpegV2 { comp_grid_chunks, .. } => comp_grid_chunks,
        _ => panic!("{path} must use v1 spatial-DCT replay"),
    };
    assert_eq!(
        jpeg_grid("tiles_baseline_sof0.jpg"),
        jpeg_grid("tiles_progressive_sof2.jpg"),
        "both frozen JPEG entries must refer to the same component grids"
    );
    assert!(matches!(formula("trace.jsonl"), FileFormula::DirectChunks(_)));
    assert!(matches!(formula("trace_backup.jsonl.gz"), FileFormula::PeeledDeflate { .. }));

    // The three fixtures used below must be present and extract cleanly;
    // this anchors the never-skip tests to shipped bits.
    for name in [
        "tiles_baseline_sof0.jpg",
        "tiles_progressive_sof2.jpg",
        "atlas_panels.pdf",
    ] {
        let bytes = extract_demo_entry(&archive, name);
        assert!(!bytes.is_empty(), "{name} must be non-empty");
        eprintln!("lab fixture {name}: {} B sha256={}", bytes.len(), hex_short(&bytes));
    }
}

fn hex_short(bytes: &[u8]) -> String {
    let d = sha256(bytes);
    d[..6].iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn lab_baseline_and_progressive_jpeg_roundtrip_never_skips() {
    let baseline = demo_bytes("tiles_baseline_sof0.jpg");
    let progressive = demo_bytes("tiles_progressive_sof2.jpg");

    // Prove the fixtures really are the formats their names claim.
    assert_eq!(
        jpeg_sof_markers(&baseline),
        vec![0xC0],
        "baseline fixture must be SOF0"
    );
    assert_eq!(
        jpeg_sof_markers(&progressive),
        vec![0xC2],
        "progressive fixture must be SOF2"
    );
    assert!(baseline.ends_with(&[0xFF, 0xD9]), "baseline must end with EOI");
    assert!(progressive.ends_with(&[0xFF, 0xD9]), "progressive must end with EOI");

    // Both together: the two fixtures share one DCT grid in the demo archive
    // (identical pixels, SOF0 vs multi-scan SOF2 framing), so packing both
    // must peel both and deduplicate all three component grids. The 512x512
    // 4:2:0 fixture has 4096 + 1024 + 1024 blocks of 64 i16 coefficients.
    let both = vec![
        mem("tiles_baseline_sof0.jpg", baseline.clone()),
        mem("tiles_progressive_sof2.jpg", progressive.clone()),
    ];
    let (both_pzm, stats) = pack_roundtrip(&both, 6);
    assert_eq!(stats.jpegs_peeled, 2, "both bundled JPEGs must peel when packed together");
    assert_eq!(stats.containers_peeled, 2);
    assert!(
        stats.dedup_saved_bytes >= (4096 + 1024 + 1024) * 64 * 2,
        "shared DCT grid must deduplicate across the SOF0/SOF2 pair, saved={}",
        stats.dedup_saved_bytes
    );
    assert!(
        (both_pzm.len() as u64) < stats.raw_input_bytes,
        "paired JPEG archive {} must be smaller than raw {}",
        both_pzm.len(),
        stats.raw_input_bytes
    );

    // Each file alone through the in-memory API must roundtrip byte-identically.
    // Baseline alone peels profitably. The more compact progressive encoding
    // only peels when it can reuse the existing grid; otherwise it stays Raw.
    let (base_pzm, base_stats) = pack_roundtrip(&[mem("tiles_baseline_sof0.jpg", baseline.clone())], 6);
    assert_eq!(base_stats.jpegs_peeled, 1, "baseline SOF0 alone must peel via vec API");
    assert!(
        (base_pzm.len() as u64) < baseline.len() as u64,
        "baseline alone: peeled archive {} must beat raw {}",
        base_pzm.len(),
        baseline.len()
    );
    let (prog_pzm, prog_stats) =
        pack_roundtrip(&[mem("tiles_progressive_sof2.jpg", progressive.clone())], 6);
    assert_eq!(
        prog_stats.jpegs_peeled, 0,
        "progressive SOF2 alone must fall back to Raw via Never-Bloat guard"
    );
    assert!(matches!(
        MemoryArchiveReader::open(&prog_pzm).unwrap().index.files[0].formula,
        FileFormula::DirectChunks(_)
    ));
    assert!(
        prog_pzm.len() < base_pzm.len(),
        "progressive Raw archive must be smaller than storing the same DCT grid with the baseline recipe"
    );
    assert!(
        (prog_pzm.len() as u64) <= progressive.len() as u64 + 128,
        "progressive alone: archive {} must stay within envelope overhead of raw {}",
        prog_pzm.len(),
        progressive.len()
    );
}

#[test]
fn lab_pdf_roundtrip_never_skips() {
    let pdf = demo_bytes("atlas_panels.pdf");
    assert!(pdf.starts_with(b"%PDF-"), "PDF fixture must start with %PDF-");
    assert!(
        pdf.windows(11).any(|w| w == b"FlateDecode"),
        "PDF fixture must contain a /FlateDecode stream"
    );

    let (pzm, stats) = pack_roundtrip(&[mem("atlas_panels.pdf", pdf.clone())], 6);
    assert_eq!(stats.containers_peeled, 1, "bundled PDF must peel as one container");
    // The fixture carries four /FlateDecode streams; all four peel.
    assert_eq!(stats.pdf_streams_peeled, 4, "all four bundled PDF streams must peel");
    assert!(
        (pzm.len() as u64) < pdf.len() as u64,
        "peeled PDF archive {} must beat raw {}",
        pzm.len(),
        pdf.len()
    );
}

#[test]
fn lab_stored_zip_cross_container_dedup() {
    // Deterministic patterned payload (~86 KiB), large enough for FastCDC
    // chunking but small enough to keep the test fast.
    let line = b"The quick brown fox jumps over the lazy dog 0123456789 prism dedup lab.\n";
    let mut content: Vec<u8> = Vec::new();
    while content.len() < 86_400 {
        content.extend_from_slice(line);
    }
    content.truncate(86_400);

    let zip = build_stored_zip(&[("a.txt", &content)]);
    // The hand-built fixture must be peelable by the shipped peeler.
    assert!(
        peel_zip_verified(&zip).is_some(),
        "hand-built stored ZIP must peel (method 0, valid CRC/CD/EOCD)"
    );

    let files = vec![mem("bundle.zip", zip.clone()), mem("a.txt", content.clone())];
    let (combined, stats) = pack_roundtrip(&files, 6);
    eprintln!(
        "lab zip dedup: containers_peeled={} dedup_saved={} combined={}B content={}B zip={}B",
        stats.containers_peeled, stats.dedup_saved_bytes, combined.len(), content.len(), zip.len()
    );
    assert!(stats.containers_peeled >= 1, "stored ZIP container must peel");
    assert!(
        stats.dedup_saved_bytes >= content.len() as u64,
        "loose a.txt must fully deduplicate against the copy inside bundle.zip: saved={} content={}",
        stats.dedup_saved_bytes,
        content.len()
    );

    // Combined archive must be smaller than packing the two files separately.
    let (zip_only, _) = pack_roundtrip(&[mem("bundle.zip", zip.clone())], 6);
    let (txt_only, _) = pack_roundtrip(&[mem("a.txt", content.clone())], 6);
    assert!(
        combined.len() < zip_only.len() + txt_only.len(),
        "combined {} must be < separate {} + {}",
        combined.len(),
        zip_only.len(),
        txt_only.len()
    );
}

#[test]
fn lab_corruption_fails_verification() {
    // Compressible text, packed WITHOUT parity: a flipped cluster byte has
    // no healing stripe to hide behind and must surface as an error.
    let mut text = Vec::new();
    for i in 0..600 {
        text.extend_from_slice(format!("lab-corruption-probe line {i}: the prism archive must detect damage\n").as_bytes());
    }
    let (pzm, _stats) = pack_roundtrip(&[mem("probe.txt", text.clone())], 6);
    assert_eq!(verify_archive_bytes(&pzm).unwrap(), 1);

    let reader = MemoryArchiveReader::open(&pzm).unwrap();
    assert!(!reader.index.clusters.is_empty(), "archive must have at least one cluster");
    let cl0 = reader.index.clusters[0];
    let flip_at = cl0.file_offset as usize;
    assert!(flip_at < pzm.len());
    let mut corrupt = pzm.clone();
    for k in 0..8usize {
        if flip_at + k < corrupt.len() {
            corrupt[flip_at + k] ^= 0xFF;
        }
    }
    assert_ne!(corrupt, pzm);

    assert!(
        verify_archive_bytes(&corrupt).is_err(),
        "verify must FAIL on a corrupted cluster, not silently succeed"
    );
    let corrupt_reader = MemoryArchiveReader::open(&corrupt)
        .expect("flipping cluster payload must still leave the index readable");
    assert!(
        corrupt_reader.extract_file(0).is_err(),
        "extract must FAIL on a corrupted cluster (CRC/SHA mismatch)"
    );

    // Truncation must also fail rather than verify.
    let truncated = &pzm[..pzm.len() - 10];
    assert!(
        verify_archive_bytes(truncated).is_err(),
        "verify must FAIL on a truncated archive"
    );
}

#[test]
fn lab_edge_cases_roundtrip_never_skips() {
    let all_bytes: Vec<u8> = (0u16..=255).map(|b| b as u8).collect::<Vec<_>>().repeat(16);
    let zeros = vec![0u8; 10_000];
    let mut deep_text = Vec::new();
    for i in 0..200 {
        deep_text.extend_from_slice(format!("deep nested lab file line {i}\n").as_bytes());
    }
    let files = vec![
        mem("empty.bin", Vec::new()),
        mem("one.bin", vec![0x41]),
        mem("allbytes.bin", all_bytes),
        mem("zeros.bin", zeros),
        mem(
            "a/b/c/d/e/f/g/h/i/j/k/l/deep.txt",
            deep_text.clone(),
        ),
    ];
    let (_pzm, stats) = pack_roundtrip(&files, 6);
    assert_eq!(stats.files_packed, files.len());
    assert_eq!(stats.raw_input_bytes, files.iter().map(|f| f.bytes.len() as u64).sum());
}

#[test]
fn lab_tempdir_filesystem_roundtrip() {
    // Exercises the path-based packer (parallel pre-peel batch path) and the
    // streaming reader / unpacker against a real temp directory.
    let src = TempDirGuard::new("src");
    let deep = src.path().join("sub/deeper/deepest");
    std::fs::create_dir_all(&deep).unwrap();
    std::fs::write(src.path().join("empty.bin"), b"").unwrap();
    std::fs::write(src.path().join("one.bin"), b"Z").unwrap();
    let mut text = Vec::new();
    for i in 0..400 {
        text.extend_from_slice(format!("{{\"id\":{i},\"status\":\"ACTIVE\",\"val\":{:.4}}}\n", i as f64 * 0.125).as_bytes());
    }
    std::fs::write(deep.join("telemetry.jsonl"), &text).unwrap();
    let pdf = demo_bytes("atlas_panels.pdf");
    std::fs::write(src.path().join("atlas_panels.pdf"), &pdf).unwrap();

    let out_pzm = src.path().join("lab.pzm");
    let stats = pack_path_with_options(src.path(), &out_pzm, 6, true)
        .expect("pack_path_with_options must succeed");
    eprintln!(
        "lab tempdir pack: files={} containers_peeled={} pdf_streams={} archive={}B",
        stats.files_packed, stats.containers_peeled, stats.pdf_streams_peeled, stats.archive_bytes
    );
    assert!(stats.files_packed >= 4);
    assert!(stats.containers_peeled >= 1, "PDF in temp dir must peel via pack_path");
    assert!(stats.pdf_streams_peeled >= 1);

    // Streaming seek reader: extract by lookup, byte-identical.
    let mut sreader = StreamArchiveReader::open(&out_pzm).expect("stream reader must open");
    let idx = sreader
        .index
        .files
        .iter()
        .position(|f| f.path == "sub/deeper/deepest/telemetry.jsonl")
        .expect("deep telemetry entry must be indexed");
    assert_eq!(sreader.extract_file_by_index(idx).unwrap(), text);

    // Full unpack to a second temp dir and compare every file on disk.
    let dst = TempDirGuard::new("dst");
    let n = unpack_path(&out_pzm, dst.path()).expect("unpack_path must succeed");
    assert_eq!(n, stats.files_packed);
    assert_eq!(
        std::fs::read(dst.path().join("sub/deeper/deepest/telemetry.jsonl")).unwrap(),
        text
    );
    assert_eq!(
        std::fs::read(dst.path().join("atlas_panels.pdf")).unwrap(),
        pdf
    );
    assert_eq!(std::fs::read(dst.path().join("empty.bin")).unwrap(), Vec::<u8>::new());
    assert_eq!(std::fs::read(dst.path().join("one.bin")).unwrap(), b"Z");
}
