#![forbid(unsafe_code)]

//! Reader-region regression tests: no index clone / fresh predictor per
//! extraction, first-match path lookup, streaming extraction equivalence,
//! and verified partial (`DirectChunks`) range reads.

use prism_archive::{
    build_path_index, pack_files_to_vec_with_options, verify_archive_bytes, FilePathLookup,
    FileRangeRead, InputMemFile, PackOptions, StreamArchiveReader,
};

/// Canonical range API (live.rs): `pread`-like clamping at EOF;
/// non-`DirectChunks` formulas report `NeedsFullReconstruction`.
fn unwrap_partial(r: Result<FileRangeRead, String>) -> Vec<u8> {
    match r.unwrap() {
        FileRangeRead::Partial(v) => v,
        FileRangeRead::NeedsFullReconstruction => panic!("expected Partial range read"),
    }
}
use prism_isa::sha256;
use prism_vm::archive_reader::{FileFormula, MemoryArchiveReader};
use std::collections::HashSet;
use std::path::PathBuf;

fn xorshift_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.max(1);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        out.push((s >> 24) as u8);
    }
    out
}

fn mem_file(path: &str, bytes: Vec<u8>) -> InputMemFile {
    InputMemFile {
        path: path.to_string(),
        bytes,
        mode: 0o644,
        mtime: 1_700_000_000,
    }
}

fn opts() -> PackOptions {
    PackOptions {
        level: 1,
        verify_after: true,
        passphrase: None,
        parity: false,
    }
}

fn write_temp(name: &str, bytes: &[u8]) -> PathBuf {
    let p = std::env::temp_dir().join(format!("prism_w2_{}_{}", std::process::id(), name));
    std::fs::write(&p, bytes).unwrap();
    p
}

fn synthetic_tar() -> Vec<u8> {
    let payload = b"hello tar payload ".repeat(200);
    let mut tar = Vec::new();
    let mut hdr = [0u8; 512];
    hdr[..9].copy_from_slice(b"inner.txt");
    hdr[100..107].copy_from_slice(b"0000644");
    hdr[108..115].copy_from_slice(b"0000000");
    hdr[116..123].copy_from_slice(b"0000000");
    let sz_oct = format!("{:011o}", payload.len());
    hdr[124..135].copy_from_slice(sz_oct.as_bytes());
    hdr[136..147].copy_from_slice(b"14725100000");
    hdr[148..156].fill(b' ');
    hdr[156] = b'0';
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");
    let csum: u32 = hdr.iter().map(|&b| b as u32).sum();
    let csum_oct = format!("{:06o}\0 ", csum);
    hdr[148..156].copy_from_slice(csum_oct.as_bytes());
    tar.extend_from_slice(&hdr);
    tar.extend_from_slice(&payload);
    let rem = payload.len() % 512;
    if rem != 0 {
        tar.resize(tar.len() + (512 - rem), 0);
    }
    tar.resize(tar.len() + 1024, 0);
    tar
}

#[test]
fn test_reader_paths_do_not_clone_index_or_allocate_fresh_predictor() {
    let src = include_str!("../src/lib.rs");

    // The evaluation path borrows `&self.index` and reuses `self.lz_pred`.
    let eval_start = src.find("fn eval_entry").expect("eval_entry exists");
    let eval_end = src[eval_start..]
        .find("pub fn extract_file_by_index")
        .map(|o| eval_start + o)
        .expect("extract_file_by_index exists");
    let eval_seg = &src[eval_start..eval_end];
    assert!(
        !eval_seg.contains(".index.clone()") && !eval_seg.contains("index_clone"),
        "eval_entry must not clone ArchiveIndex:\n{eval_seg}"
    );
    assert!(eval_seg.contains("&self.index"), "eval_entry must borrow index");
    assert!(
        eval_seg.contains("&mut self.lz_pred"),
        "eval_entry must reuse the reader-stored predictor"
    );

    // Whole extraction/API region: no index clone, no per-call predictor.
    let region_start = src
        .find("pub fn extract_file_by_index")
        .expect("extract region exists");
    let region_end = src[region_start..]
        .find("pub fn read_raw_range")
        .map(|o| region_start + o)
        .expect("read_raw_range exists");
    let region = &src[region_start..region_end];
    assert!(
        !region.contains(".index.clone()") && !region.contains("index_clone"),
        "reader extraction region must not clone ArchiveIndex"
    );
    assert!(
        !region.contains("ReferenceLzPredictor::new"),
        "reader extraction region must not allocate a fresh predictor per call"
    );

    // Predictor is allocated exactly once, at reader open.
    assert!(
        src.contains("lz_pred: Box::new(ReferenceLzPredictor::new(0))"),
        "predictor scratch must be stored on the reader at open"
    );
}

#[test]
fn test_file_index_by_path_duplicates_missing_stream_and_memory() {
    let a = b"first dup content".to_vec();
    let b = b"second dup content longer".to_vec();
    let files = vec![
        mem_file("dup.txt", a.clone()),
        mem_file("other.txt", b"other".to_vec()),
        mem_file("dup.txt", b.clone()),
    ];
    let (pzm, _) = pack_files_to_vec_with_options(&files, &opts()).unwrap();
    assert_eq!(verify_archive_bytes(&pzm).unwrap(), 3);
    let path = write_temp("lookup.pzm", &pzm);

    let mut reader = StreamArchiveReader::open(&path).unwrap();
    // First-match duplicate semantics, identical to a linear scan.
    assert_eq!(reader.file_index_by_path("dup.txt"), Some(0));
    assert_eq!(reader.file_index_by_path("other.txt"), Some(1));
    assert_eq!(reader.file_index_by_path("missing.txt"), None);
    assert_eq!(reader.file_index_by_path(""), None);
    assert_eq!(FilePathLookup::file_index_by_path(&reader, "dup.txt"), Some(0));
    assert_eq!(reader.extract_file_by_index(0).unwrap(), a);

    // The cached map itself is first-match.
    assert_eq!(build_path_index(&reader.index.files)["dup.txt"], 0);

    let mem = MemoryArchiveReader::open(&pzm).unwrap();
    assert_eq!(mem.file_index_by_path("dup.txt"), Some(0));
    assert_eq!(mem.file_index_by_path("other.txt"), Some(1));
    assert_eq!(mem.file_index_by_path("missing.txt"), None);
    assert_eq!(mem.file_index_by_path(""), None);
    assert_eq!(mem.extract_file(0).unwrap(), a);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_streaming_extract_matches_extract_by_index_direct_and_peeled() {
    let text = b"stream me please\n".repeat(500);
    let random = xorshift_bytes(70_000, 0x1234_5678);
    let tar = synthetic_tar();
    let files = vec![
        mem_file("notes.txt", text.clone()),
        mem_file("random.bin", random.clone()),
        mem_file("bundle.tar", tar.clone()),
        mem_file("empty.txt", Vec::new()),
    ];
    let (pzm, _) = pack_files_to_vec_with_options(&files, &opts()).unwrap();
    assert_eq!(verify_archive_bytes(&pzm).unwrap(), files.len());
    let path = write_temp("streaming.pzm", &pzm);

    let mut reader = StreamArchiveReader::open(&path).unwrap();
    for (idx, f) in files.iter().enumerate() {
        let expected = reader.extract_file_by_index(idx).unwrap();
        assert_eq!(expected, f.bytes, "extract_file_by_index mismatch for {}", f.path);

        let mut out: Vec<u8> = Vec::new();
        let (n, digest) = reader
            .extract_file_to_writer_by_index(idx, &mut out)
            .unwrap();
        assert_eq!(out, expected, "streaming mismatch for {}", f.path);
        assert_eq!(n as usize, expected.len());
        assert_eq!(digest, sha256(&expected));
        assert_eq!(digest, reader.index.files[idx].sha256);
    }

    // Path-based convenience wrapper (first-match lookup).
    let mut out: Vec<u8> = Vec::new();
    let (n, digest) = reader.extract_file_to_writer("notes.txt", &mut out).unwrap();
    assert_eq!(out, text);
    assert_eq!(n as usize, text.len());
    assert_eq!(digest, sha256(&text));
    assert!(reader
        .extract_file_to_writer("nope.txt", &mut Vec::new())
        .is_err());
    assert!(reader
        .extract_file_to_writer_by_index(999, &mut Vec::new())
        .is_err());

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_read_file_range_boundaries_rejects_and_unsupported() {
    // Compressible (not random) so the archive stays well under the
    // generalized Never-Bloat 95% threshold and bundle.tar still peels;
    // with incompressible data the guard rebuilds all-Raw by design.
    let mut big = Vec::with_capacity(300_000);
    while big.len() < 300_000 {
        big.extend_from_slice(b"prism-range-read-fixture-line-0123456789abcdef\n");
    }
    big.truncate(300_000);
    let tar = synthetic_tar();
    let files = vec![mem_file("big.bin", big.clone()), mem_file("bundle.tar", tar.clone())];
    let (pzm, _) = pack_files_to_vec_with_options(&files, &opts()).unwrap();
    let path = write_temp("range.pzm", &pzm);

    // Chunk boundaries from the on-wire index (independent expectation).
    let mem = MemoryArchiveReader::open(&pzm).unwrap();
    let chunk_ids = match &mem.index.files[0].formula {
        FileFormula::DirectChunks(ids) => ids.clone(),
        other => panic!("big.bin must be DirectChunks, got {}", other.label()),
    };
    assert!(chunk_ids.len() >= 2, "need multiple chunks, got {}", chunk_ids.len());
    let mut boundaries: Vec<u64> = vec![0];
    for &cid in &chunk_ids {
        boundaries.push(boundaries.last().unwrap() + mem.index.chunks[cid as usize].len as u64);
    }
    assert_eq!(*boundaries.last().unwrap(), big.len() as u64);
    assert!(matches!(mem.index.files[1].formula, FileFormula::PeeledTar { .. }));

    let mut reader = StreamArchiveReader::open(&path).unwrap();
    let size = big.len() as u64;
    let cases: Vec<(u64, usize)> = vec![
        (0, 10),
        (0, big.len()),                       // whole file (SHA-verified)
        (size - 10, 10),                      // tail
        (boundaries[1] - 3, 6),               // crossing a chunk boundary
        (boundaries[1], 10),                  // starting exactly at a boundary
        (boundaries[2] - 1, 1),               // last byte before a boundary
        (boundaries[2], 1),                   // first byte after a boundary
        (size, 0),                            // empty at EOF
        (5, 0),                               // empty mid-file
    ];
    for (start, len) in cases {
        let got = unwrap_partial(reader.read_file_range(0, start, len as u64));
        // pread-like clamping at EOF (matters when boundaries[2] == size).
        let exp_end = (start as usize + len).min(big.len());
        assert_eq!(
            got.as_slice(),
            &big[start as usize..exp_end],
            "range [{start}, +{len})"
        );
    }

    // pread-like EOF semantics: reads clamp at EOF; only a start beyond
    // EOF (or a bad index) is an error.
    assert!(unwrap_partial(reader.read_file_range(0, size, 1)).is_empty(), "start at EOF clamps empty");
    assert_eq!(
        unwrap_partial(reader.read_file_range(0, 0, big.len() as u64 + 1)).len(),
        big.len(),
        "len past EOF clamps to EOF"
    );
    assert!(reader.read_file_range(0, size + 1, 0).is_err(), "start past EOF");
    assert!(reader.read_file_range(0, u64::MAX, 1).is_err(), "overflow");
    assert!(reader.read_file_range(999, 0, 1).is_err(), "bad index");

    // Non-DirectChunks formulas explicitly report NeedsFullReconstruction.
    let r = reader.read_file_range(1, 0, 10).unwrap();
    assert_eq!(r, FileRangeRead::NeedsFullReconstruction);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_read_file_range_fetches_only_overlapping_clusters() {
    // > 2 MiB fast cluster target so the file spans multiple clusters.
    let big = xorshift_bytes(2_800_000, 0x2545_F491);
    let files = vec![mem_file("huge.bin", big.clone())];
    let (pzm, _) = pack_files_to_vec_with_options(&files, &opts()).unwrap();
    let path = write_temp("range_clusters.pzm", &pzm);

    let mem = MemoryArchiveReader::open(&pzm).unwrap();
    let total_clusters = mem.index.clusters.len();
    assert!(total_clusters >= 2, "expected multi-cluster archive, got {total_clusters}");
    let chunk_ids = match &mem.index.files[0].formula {
        FileFormula::DirectChunks(ids) => ids.clone(),
        other => panic!("huge.bin must be DirectChunks, got {}", other.label()),
    };
    // Distinct clusters overlapped by the final 100 bytes.
    let size = big.len() as u64;
    let range_start = size - 100;
    let mut overlapping: HashSet<u32> = HashSet::new();
    let mut chunk_start = 0u64;
    for &cid in &chunk_ids {
        let ch = mem.index.chunks[cid as usize];
        let chunk_end = chunk_start + ch.len as u64;
        if chunk_end > range_start {
            overlapping.insert(ch.cluster_id);
        }
        chunk_start = chunk_end;
    }

    let mut reader = StreamArchiveReader::open(&path).unwrap();
    let disk_before = reader.disk_bytes_read;
    assert_eq!(reader.clusters_decoded, 0);
    let got = unwrap_partial(reader.read_file_range(0, range_start, 100));
    assert_eq!(got.as_slice(), &big[range_start as usize..]);

    assert_eq!(
        reader.clusters_decoded,
        overlapping.len(),
        "only overlapping clusters must be decoded"
    );
    assert!(
        reader.clusters_decoded < total_clusters,
        "range read decoded all clusters"
    );
    let expected_disk: u64 = overlapping
        .iter()
        .map(|&cid| mem.index.clusters[cid as usize].compressed_len as u64)
        .sum();
    assert_eq!(
        reader.disk_bytes_read - disk_before,
        expected_disk,
        "disk_bytes_read must account exactly the fetched cluster frames"
    );

    let _ = std::fs::remove_file(&path);
}
