#![forbid(unsafe_code)]
//! End-to-end checks for JPEG recompression through the `DctAdaptive`
//! coefficient coder: a self-made baseline JPEG must peel, shrink, and come
//! back byte for byte, both in memory and through the file-based packer.

use prism_archive::{pack_files_to_vec_with_options, InputMemFile, PackOptions};
use prism_vm::archive_reader::MemoryArchiveReader;

mod common;
use common::jpeg_gen::{make_baseline_jpeg, pdf_with_images};

fn opts() -> PackOptions {
    PackOptions { level: 9, verify_after: true, passphrase: None, parity: false }
}

#[test]
fn self_made_jpegs_shrink_and_roundtrip_byte_exact() {
    for (w, h, seed) in [(16u16, 16u16, 1u64), (100, 60, 2), (640, 480, 3), (1203, 801, 4)] {
        let jpeg = make_baseline_jpeg(w, h, seed);
        let (pzm, stats) = pack_files_to_vec_with_options(
            &[InputMemFile { path: "p.jpg".into(), bytes: jpeg.clone(), mode: 0o644, mtime: 0 }],
            &opts(),
        )
        .unwrap();
        // Tiny files may stay raw when peeling would not pay for itself.
        if w >= 640 {
            assert_eq!(stats.jpegs_peeled, 1, "{w}x{h} did not peel");
        }
        let r = MemoryArchiveReader::open(&pzm).unwrap();
        assert_eq!(r.extract_file(0).unwrap(), jpeg, "{w}x{h} changed");
        if w >= 640 {
            assert!(
                pzm.len() * 100 < jpeg.len() * 80,
                "{w}x{h}: expected >20% shrinkage, got {} -> {}",
                jpeg.len(),
                pzm.len()
            );
        }
    }
}

#[test]
fn corrupted_jpeg_bytes_still_roundtrip() {
    let mut jpeg = make_baseline_jpeg(320, 240, 9);
    let mid = jpeg.len() / 2;
    jpeg[mid] ^= 0x5A;
    jpeg.truncate(jpeg.len() - 7);
    let (pzm, _) = pack_files_to_vec_with_options(
        &[InputMemFile { path: "bad.jpg".into(), bytes: jpeg.clone(), mode: 0o644, mtime: 0 }],
        &opts(),
    )
    .unwrap();
    let r = MemoryArchiveReader::open(&pzm).unwrap();
    assert_eq!(r.extract_file(0).unwrap(), jpeg);
}

/// Files above the 16 MiB streaming threshold that look like JPEGs are read
/// whole so they can be peeled. This used to spin forever in the ingest loop.
#[test]
fn jpeg_named_file_above_streaming_threshold_packs_and_roundtrips() {
    let dir = std::env::temp_dir().join(format!("prism-big-jpeg-{}", std::process::id()));
    let src = dir.join("in");
    let out = dir.join("out");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&src).unwrap();
    let mut bytes = make_baseline_jpeg(1203, 801, 11);
    let mut x = 0x2545_f491_4f6c_dd1du64;
    while bytes.len() < 17 * 1024 * 1024 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(src.join("big.jpg"), &bytes).unwrap();
    let pzm = dir.join("big.pzm");
    let stats = prism_archive::pack_path(&src, &pzm, 1).unwrap();
    assert_eq!(stats.files_packed, 1);
    prism_archive::unpack_path(&pzm, &out).unwrap();
    assert!(std::fs::read(out.join("big.jpg")).unwrap() == bytes);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn jpeg_images_inside_pdf_are_peeled_and_spliced_back_exactly() {
    use prism_vm::archive_reader::FileFormula;
    let pdf = pdf_with_images(&[make_baseline_jpeg(640, 480, 21), make_baseline_jpeg(800, 600, 22)]);
    let (pzm, stats) = pack_files_to_vec_with_options(
        &[InputMemFile { path: "doc.pdf".into(), bytes: pdf.clone(), mode: 0o644, mtime: 0 }],
        &opts(),
    )
    .unwrap();
    assert_eq!(stats.jpegs_peeled, 2);
    let r = MemoryArchiveReader::open(&pzm).unwrap();
    match &r.index.files[0].formula {
        FileFormula::Spliced { inserts, .. } => assert_eq!(inserts.len(), 2),
        other => panic!("expected a spliced PDF, got {}", other.label()),
    }
    assert_eq!(r.extract_file(0).unwrap(), pdf);
    assert!(pzm.len() * 100 < pdf.len() * 85, "{} -> {}", pdf.len(), pzm.len());

    // A PDF whose only image is too small to bother with keeps the old path.
    let small = pdf_with_images(&[make_baseline_jpeg(16, 16, 23)]);
    let (pzm, _) = pack_files_to_vec_with_options(
        &[InputMemFile { path: "s.pdf".into(), bytes: small.clone(), mode: 0o644, mtime: 0 }],
        &opts(),
    )
    .unwrap();
    let r = MemoryArchiveReader::open(&pzm).unwrap();
    assert!(!matches!(r.index.files[0].formula, FileFormula::Spliced { .. }));
    assert_eq!(r.extract_file(0).unwrap(), small);
}
