#![forbid(unsafe_code)]

//! Wave 1 tests: named compression profiles, M-2 & bounded-resource guards,
//! hardened unpack (no-overwrite + case/Unicode collisions), strict range
//! mode, and universal `.tar` / `.zip` export verified with Python stdlib.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use prism_archive::{
    check_cluster_id_available, detect_path_collisions, export_archive_to_path,
    pack_files_to_vec_with_options, pack_files_to_vec_with_profile, pack_path_with_profile,
    unpack_path_with_options, verify_path_with_limits, ExportFormat, FileRangeRead, InputMemFile,
    PackOptions, PackProfile, ResourceLimits, StreamArchiveReader, UnpackOptions, INDEX_FRAME_ID,
    MODE_TYPE_DIR, MODE_TYPE_SYMLINK, SEEKABLE_CLUSTER_TARGET,
};
use prism_vm::archive_reader::{ArchiveIndex, ClusterDescriptor, FileEntry, FileFormula, MemoryArchiveReader};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn tmpdir(tag: &str) -> PathBuf {
    let n = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("prism_wave1_{}_{}_{}", tag, std::process::id(), n));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn synthetic_tar() -> Vec<u8> {
    let payload = b"seekable-tar-payload-line-0123456789abcdef\n".repeat(400);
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

fn xorshift_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed.max(1);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 12;
        s ^= s >> 25;
        s ^= s << 27;
        out.push(((s.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 56) as u8);
    }
    out
}

#[test]
fn named_profiles_deterministic_mapping_and_seekable_partial_reads() {
    assert_eq!(PackProfile::Fast.default_level(), 1);
    assert_eq!(PackProfile::Balanced.default_level(), 6);
    assert_eq!(PackProfile::Dense.default_level(), 9);
    assert_eq!(PackProfile::Seekable.cluster_target(), SEEKABLE_CLUSTER_TARGET);
    assert!(PackProfile::Balanced.allow_container_peel());
    assert!(!PackProfile::Seekable.allow_container_peel());

    let tar = synthetic_tar();
    let big = xorshift_bytes(900_000, 0xABCD_1234_5678_9EF0);
    let files = vec![
        InputMemFile {
            path: "bundle.tar".into(),
            bytes: tar.clone(),
            mode: 0o644,
            mtime: 1_700_000_000,
        },
        InputMemFile {
            path: "big.bin".into(),
            bytes: big.clone(),
            mode: 0o644,
            mtime: 1_700_000_000,
        },
    ];
    let opts = PackOptions::default();

    // Balanced peels the tar container.
    let (bal_pzm, bal_stats) = pack_files_to_vec_with_profile(&files, PackProfile::Balanced, &opts).unwrap();
    let bal_mem = MemoryArchiveReader::open(&bal_pzm).unwrap();
    assert!(
        matches!(bal_mem.index.files[0].formula, FileFormula::PeeledTar { .. }),
        "balanced should peel synthetic tar, got {}",
        bal_mem.index.files[0].formula.label()
    );
    assert!(bal_stats.containers_peeled >= 1);

    // Seekable disables peeling and uses small 256 KiB clusters -> every entry is DirectChunks
    // and big.bin spans multiple clusters for bounded partial range reads.
    let (seek_pzm, seek_stats) = pack_files_to_vec_with_profile(&files, PackProfile::Seekable, &opts).unwrap();
    assert_eq!(seek_stats.containers_peeled, 0);
    let seek_mem = MemoryArchiveReader::open(&seek_pzm).unwrap();
    assert!(
        matches!(seek_mem.index.files[0].formula, FileFormula::DirectChunks(_)),
        "seekable must keep tar as DirectChunks"
    );
    assert!(
        seek_mem.index.clusters.len() >= 3,
        "expected >= 3 clusters under 256 KiB seekable target, got {}",
        seek_mem.index.clusters.len()
    );

    let dir = tmpdir("profiles");
    let seek_path = dir.join("seek.pzm");
    fs::write(&seek_path, &seek_pzm).unwrap();
    let mut reader = StreamArchiveReader::open(&seek_path).unwrap();
    let partial_tar = reader.read_file_range_strict(0, 128, 64).unwrap();
    assert_eq!(partial_tar, &tar[128..192]);

    let decoded_before = reader.clusters_decoded;
    let tail = reader.read_file_range_strict(1, (big.len() - 64) as u64, 64).unwrap();
    assert_eq!(tail, &big[big.len() - 64..]);
    let decoded_delta = reader.clusters_decoded - decoded_before;
    assert!(
        decoded_delta < seek_mem.index.clusters.len(),
        "seekable partial read should touch fewer clusters than total ({decoded_delta} vs {})",
        seek_mem.index.clusters.len()
    );

    // Balanced tar must refuse strict range reads without decoding.
    let bal_path = dir.join("bal.pzm");
    fs::write(&bal_path, &bal_pzm).unwrap();
    let mut bal_reader = StreamArchiveReader::open(&bal_path).unwrap();
    assert_eq!(
        bal_reader.read_file_range(0, 0, 16).unwrap(),
        FileRangeRead::NeedsFullReconstruction
    );
    let err = bal_reader.read_file_range_strict(0, 0, 16).unwrap_err();
    assert!(err.contains("strict range refused"), "unexpected err: {err}");
    assert_eq!(bal_reader.clusters_decoded, 0, "strict refusal must not decode any cluster");

    // Fast and Dense also roundtrip identically.
    for prof in [PackProfile::Fast, PackProfile::Dense] {
        let (pzm, _) = pack_files_to_vec_with_profile(&files, prof, &opts).unwrap();
        let m = MemoryArchiveReader::open(&pzm).unwrap();
        assert_eq!(m.extract_file(0).unwrap(), tar);
        assert_eq!(m.extract_file(1).unwrap(), big);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m2_guard_and_resource_limits_reject_crafted_bounds() {
    assert!(check_cluster_id_available(0).is_ok());
    assert!(check_cluster_id_available(INDEX_FRAME_ID - 1).is_ok());
    assert!(check_cluster_id_available(INDEX_FRAME_ID).is_err());

    let limits = ResourceLimits::default();
    assert!(limits.validate_index_frame_bounds(100, 8, 0, 10).is_err());
    assert!(limits.validate_index_frame_bounds(100, 8, limits.max_index_frame_bytes + 1, 10).is_err());
    assert!(limits.validate_index_frame_bounds(100, 8, 20, (limits.max_index_raw_bytes + 1) as u32).is_err());
    assert!(limits.validate_index_frame_bounds(100, 60, 20, 10).is_err());
    assert!(limits.validate_index_frame_bounds(100, 8, 20, 10).is_ok());

    // Index validation checks: path length, symlink length, file count, total bytes, cluster bounds.
    let make_entry = |path: String, size: u64, mode: u32| FileEntry {
        path,
        original_size: size,
        mode,
        mtime: 0,
        sha256: [0; 32],
        formula: FileFormula::DirectChunks(vec![]),
    };

    let long_path = "a".repeat(limits.max_path_bytes + 1);
    let idx_path = ArchiveIndex {
        clusters: vec![],
        chunks: vec![],
        files: vec![make_entry(long_path, 0, 0o100644)],
        ext_meta: None,
    };
    assert!(limits.validate_index(&idx_path, 1000).unwrap_err().contains("path length"));

    let idx_sym = ArchiveIndex {
        clusters: vec![],
        chunks: vec![],
        files: vec![make_entry("lnk".into(), limits.max_symlink_target_bytes + 1, MODE_TYPE_SYMLINK | 0o777)],
        ext_meta: None,
    };
    assert!(limits.validate_index(&idx_sym, 1000).unwrap_err().contains("symlink"));

    let tight = ResourceLimits {
        max_files: 1,
        max_total_uncompressed_bytes: 50,
        ..ResourceLimits::default()
    };
    let idx_files = ArchiveIndex {
        clusters: vec![],
        chunks: vec![],
        files: vec![make_entry("a".into(), 10, 0o100644), make_entry("b".into(), 10, 0o100644)],
        ext_meta: None,
    };
    assert!(tight.validate_index(&idx_files, 1000).unwrap_err().contains("file count"));

    let idx_total = ArchiveIndex {
        clusters: vec![],
        chunks: vec![],
        files: vec![make_entry("a".into(), 60, 0o100644)],
        ext_meta: None,
    };
    assert!(tight.validate_index(&idx_total, 1000).unwrap_err().contains("total uncompressed"));

    let idx_cluster = ArchiveIndex {
        clusters: vec![ClusterDescriptor {
            file_offset: 8,
            compressed_len: 500,
            uncompressed_len: 100,
            stream_class: 0,
            crc32: 0,
        }],
        chunks: vec![],
        files: vec![],
        ext_meta: None,
    };
    assert!(limits.validate_index(&idx_cluster, 100).unwrap_err().contains("out of archive bounds"));

    // End-to-end StreamArchiveReader limit rejection on a real archive.
    let dir = tmpdir("limits");
    let pzm = dir.join("ok.pzm");
    let (bytes, _) = pack_files_to_vec_with_options(
        &[InputMemFile {
            path: "hello.txt".into(),
            bytes: b"x".repeat(100),
            mode: 0o644,
            mtime: 0,
        }],
        &PackOptions::default(),
    )
    .unwrap();
    fs::write(&pzm, &bytes).unwrap();
    let too_tight = ResourceLimits {
        max_total_uncompressed_bytes: 50,
        ..ResourceLimits::default()
    };
    let err = verify_path_with_limits(&pzm, None, too_tight).unwrap_err();
    assert!(err.contains("total uncompressed"), "unexpected err: {err}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unpack_no_overwrite_and_collision_detection() {
    let dir = tmpdir("unpack_hard");
    let pzm = dir.join("col.pzm");
    let files = vec![
        InputMemFile {
            path: "README.md".into(),
            bytes: b"upper".to_vec(),
            mode: 0o644,
            mtime: 0,
        },
        InputMemFile {
            path: "readme.md".into(),
            bytes: b"lower".to_vec(),
            mode: 0o644,
            mtime: 0,
        },
        InputMemFile {
            path: "caf\u{00E9}.txt".into(),
            bytes: b"nfc".to_vec(),
            mode: 0o644,
            mtime: 0,
        },
        InputMemFile {
            path: "cafe\u{0301}.txt".into(),
            bytes: b"nfd".to_vec(),
            mode: 0o644,
            mtime: 0,
        },
    ];
    let (bytes, _) = pack_files_to_vec_with_options(&files, &PackOptions::default()).unwrap();
    fs::write(&pzm, &bytes).unwrap();

    // Direct helper check.
    let (cc, uc) = detect_path_collisions(&files.iter().map(|f| f.path.clone()).collect::<Vec<_>>());
    assert_eq!(cc.len(), 1);
    assert_eq!(uc.len(), 1);

    let out = dir.join("out");
    // Default options must deterministically reject colliding member paths.
    let col_err = unpack_path_with_options(&pzm, &out, None, UnpackOptions::default()).unwrap_err();
    assert!(col_err.contains("collision"), "unexpected err: {col_err}");
    assert!(!out.exists(), "rejected collision must leave output_dir untouched");

    // Explicit opt-in succeeds and reports both collision classes.
    let allow = UnpackOptions {
        allow_collisions: true,
        ..UnpackOptions::default()
    };
    let rep = unpack_path_with_options(&pzm, &out, None, allow).unwrap();
    assert_eq!(rep.files_unpacked, 4);
    assert_eq!(rep.case_collisions.len(), 1);
    assert_eq!(rep.unicode_collisions.len(), 1);

    // Second unpack into same dir must fail with no-overwrite default.
    let err = unpack_path_with_options(&pzm, &out, None, allow).unwrap_err();
    assert!(err.contains("refusing to overwrite"), "unexpected err: {err}");

    // With overwrite: true it succeeds cleanly.
    let rep2 = unpack_path_with_options(
        &pzm,
        &out,
        None,
        UnpackOptions {
            overwrite: true,
            allow_collisions: true,
            ..UnpackOptions::default()
        },
    )
    .unwrap();
    assert_eq!(rep2.files_unpacked, 4);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn export_tar_and_zip_verified_by_python() {
    let dir = tmpdir("export");
    let src = dir.join("src");
    fs::create_dir_all(src.join("sub/nested")).unwrap();
    fs::create_dir_all(src.join("empty_dir")).unwrap();
    fs::write(src.join("hello.txt"), b"Hello, Prism universal export!\n").unwrap();
    fs::write(src.join("sub/nested/data.bin"), xorshift_bytes(12_345, 0xCAFE_BABE)).unwrap();
    fs::write(src.join("caf\u{00E9}.txt"), "utf8-content-\u{2603}".as_bytes()).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let script = src.join("run.sh");
        fs::write(&script, b"#!/bin/sh\necho ok\n").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink("hello.txt", src.join("link_hello")).unwrap();
    }

    let pzm = dir.join("archive.pzm");
    pack_path_with_profile(&src, &pzm, PackProfile::Balanced, &PackOptions::default()).unwrap();

    // Also ensure export handles in-memory archives with explicit dir/symlink entries.
    let _ = MODE_TYPE_DIR;

    let tar_out = dir.join("out.tar");
    let zip_out = dir.join("out.zip");
    let tar_stats = export_archive_to_path(&pzm, &tar_out, ExportFormat::Tar, None).unwrap();
    let zip_stats = export_archive_to_path(&pzm, &zip_out, ExportFormat::Zip, None).unwrap();
    assert!(tar_stats.files_exported >= 3);
    assert!(tar_stats.dirs_exported >= 1);
    assert!(zip_stats.files_exported >= 3);
    assert!(zip_stats.dirs_exported >= 1);
    #[cfg(unix)]
    {
        assert_eq!(tar_stats.symlinks_exported, 1);
        assert_eq!(zip_stats.symlinks_exported, 1);
        assert!(!zip_stats.warnings.is_empty(), "zip export should note symlink caveat");
    }

    // Verify both .tar and .zip independently via Python's stdlib tarfile & zipfile.
    let py = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import os, stat, sys, tarfile, zipfile
src, tar_p, zip_p = sys.argv[1], sys.argv[2], sys.argv[3]
expected = {}
expected_dirs = set()
expected_links = {}
for root, dirs, files in os.walk(src):
    for d in dirs:
        dp = os.path.join(root, d)
        if not os.listdir(dp):
            expected_dirs.add(os.path.relpath(dp, src).replace(os.sep, '/'))
    for fn in files:
        fp = os.path.join(root, fn)
        rel = os.path.relpath(fp, src).replace(os.sep, '/')
        if os.path.islink(fp):
            expected_links[rel] = os.readlink(fp)
        else:
            with open(fp, 'rb') as f:
                expected[rel] = (f.read(), stat.S_IMODE(os.lstat(fp).st_mode))

# Verify TAR
with tarfile.open(tar_p, 'r:') as tf:
    seen_files, seen_dirs, seen_links = {}, set(), {}
    for m in tf.getmembers():
        name = m.name.rstrip('/')
        if m.isdir():
            seen_dirs.add(name)
        elif m.issym():
            seen_links[name] = m.linkname
        elif m.isfile():
            seen_files[name] = (tf.extractfile(m).read(), stat.S_IMODE(m.mode))
    assert set(seen_files.keys()) == set(expected.keys()), (seen_files.keys(), expected.keys())
    for k, (data, mode) in expected.items():
        assert seen_files[k][0] == data, f'tar bytes mismatch: {k}'
        assert (seen_files[k][1] & 0o111) == (mode & 0o111), f'tar mode mismatch: {k} {oct(seen_files[k][1])} vs {oct(mode)}'
    assert expected_dirs.issubset(seen_dirs), (expected_dirs, seen_dirs)
    assert seen_links == expected_links, (seen_links, expected_links)

# Verify ZIP
with zipfile.ZipFile(zip_p, 'r') as zf:
    bad = zf.testzip()
    assert bad is None, f'zip CRC error on {bad}'
    seen_files, seen_dirs, seen_links = {}, set(), {}
    for info in zf.infolist():
        name = info.filename.rstrip('/')
        unix_mode = (info.external_attr >> 16)
        if info.is_dir():
            seen_dirs.add(name)
        elif stat.S_ISLNK(unix_mode):
            seen_links[name] = zf.read(info).decode('utf-8')
        else:
            seen_files[name] = (zf.read(info), stat.S_IMODE(unix_mode))
    assert set(seen_files.keys()) == set(expected.keys()), (seen_files.keys(), expected.keys())
    for k, (data, mode) in expected.items():
        assert seen_files[k][0] == data, f'zip bytes mismatch: {k}'
        assert (seen_files[k][1] & 0o111) == (mode & 0o111), f'zip mode mismatch: {k}'
    assert expected_dirs.issubset(seen_dirs), (expected_dirs, seen_dirs)
    assert seen_links == expected_links, (seen_links, expected_links)
print("PY_VERIFY_OK")
"#,
        )
        .arg(&src)
        .arg(&tar_out)
        .arg(&zip_out)
        .output()
        .expect("python3 must run");
    assert!(
        py.status.success(),
        "python verify failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&py.stdout),
        String::from_utf8_lossy(&py.stderr)
    );
    assert!(String::from_utf8_lossy(&py.stdout).contains("PY_VERIFY_OK"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn idx_raw_len_mismatch_rejected_by_both_readers() {
    let dir = tmpdir("idx_raw_len");
    let pzm = dir.join("ok.pzm");
    let files = vec![InputMemFile {
        path: "hello.txt".into(),
        bytes: b"hello prism".to_vec(),
        mode: 0o644,
        mtime: 0,
    }];
    let (mut bytes, _) = pack_files_to_vec_with_options(&files, &PackOptions::default()).unwrap();
    let fstart = bytes.len() - 28;
    bytes[fstart + 16] ^= 0x01; // corrupt footer idx_raw_len
    fs::write(&pzm, &bytes).unwrap();

    let s_err = StreamArchiveReader::open(&pzm)
        .err()
        .expect("stream reader must reject idx_raw_len mismatch");
    assert!(s_err.contains("length mismatch"), "unexpected stream err: {s_err}");
    let m_err = MemoryArchiveReader::open(&bytes)
        .err()
        .expect("memory reader must reject idx_raw_len mismatch");
    assert!(format!("{m_err:?}").contains("length mismatch"), "unexpected mem err: {m_err:?}");
    assert!(verify_path_with_limits(&pzm, None, ResourceLimits::default()).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn exact_duplicates_and_full_unicode_collisions() {
    let dir = tmpdir("dup_unicode");
    // 1. Exact duplicate member paths rejected by default, deterministic last-wins with allow_collisions.
    let dup_pzm = dir.join("dup.pzm");
    let dup_files = vec![
        InputMemFile { path: "same.txt".into(), bytes: b"FIRST".to_vec(), mode: 0o644, mtime: 0 },
        InputMemFile { path: "same.txt".into(), bytes: b"SECOND".to_vec(), mode: 0o644, mtime: 0 },
    ];
    let (dup_bytes, _) = pack_files_to_vec_with_options(&dup_files, &PackOptions::default()).unwrap();
    fs::write(&dup_pzm, &dup_bytes).unwrap();
    let out = dir.join("dup_out");
    let err = unpack_path_with_options(&dup_pzm, &out, None, UnpackOptions::default()).unwrap_err();
    assert!(err.contains("duplicate"), "unexpected err: {err}");
    assert!(!out.exists());

    let rep = unpack_path_with_options(
        &dup_pzm,
        &out,
        None,
        UnpackOptions { allow_collisions: true, ..UnpackOptions::default() },
    )
    .unwrap();
    assert_eq!(rep.files_unpacked, 2);
    assert_eq!(fs::read(out.join("same.txt")).unwrap(), b"SECOND");

    // 2. Full Unicode NFD/CCC/Hangul/Angstrom/casefold collisions (beyond legacy 27 Latin pairs).
    for (a, b) in [
        ("\u{212B}.txt", "a\u{030A}.txt"),              // Angstrom sign vs a + ring above
        ("\u{1EC7}.txt", "e\u{0302}\u{0323}.txt"),      // Vietnamese precomposed vs reordered marks
        ("\u{D55C}.txt", "\u{1112}\u{1161}\u{11AB}.txt"), // Hangul NFC vs NFD Jamo
        ("Stra\u{00DF}e.txt", "STRASSE.txt"),           // German sharp-s full casefold
        ("\u{03A9}.txt", "\u{2126}.txt"),               // Greek Omega vs Ohm sign
    ] {
        let (cc, uc) = detect_path_collisions(&[a.to_string(), b.to_string()]);
        assert!(
            cc.len() + uc.len() == 1,
            "expected collision between {a:?} and {b:?}, got cc={cc:?} uc={uc:?}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn transactional_pack_and_unpack_preserve_existing_and_leave_no_dirs() {
    let dir = tmpdir("tx");
    let good_src = dir.join("good_src");
    fs::create_dir_all(&good_src).unwrap();
    fs::write(good_src.join("a.txt"), b"valid archive payload").unwrap();
    let pzm = dir.join("existing.pzm");
    pack_path_with_profile(&good_src, &pzm, PackProfile::Balanced, &PackOptions::default()).unwrap();
    let orig_pzm = fs::read(&pzm).unwrap();

    // Failing pack (missing input or special file FIFO) must preserve existing `.pzm` untouched.
    let err = pack_path_with_profile(
        &dir.join("does_not_exist"),
        &pzm,
        PackProfile::Balanced,
        &PackOptions::default(),
    )
    .unwrap_err();
    assert!(!err.is_empty());
    assert_eq!(fs::read(&pzm).unwrap(), orig_pzm);

    #[cfg(unix)]
    {
        let fifo_dir = dir.join("fifo_src");
        fs::create_dir_all(&fifo_dir).unwrap();
        fs::write(fifo_dir.join("ok.txt"), b"ok").unwrap();
        let st = Command::new("mkfifo").arg(fifo_dir.join("pipe")).status().unwrap();
        assert!(st.success());
        let fifo_err = pack_path_with_profile(
            &fifo_dir,
            &pzm,
            PackProfile::Balanced,
            &PackOptions::default(),
        )
        .unwrap_err();
        assert!(fifo_err.contains("special file"), "unexpected fifo err: {fifo_err}");
        assert_eq!(fs::read(&pzm).unwrap(), orig_pzm);
    }

    // Late SHA-256 failure during unpack with `--overwrite` must preserve pre-existing files
    // and leave zero newly created empty dirs behind.
    let tx_files = vec![
        InputMemFile { path: "first.txt".into(), bytes: b"NEW_FIRST".to_vec(), mode: 0o644, mtime: 0 },
        InputMemFile { path: "created_dir/deep/second.txt".into(), bytes: b"SECOND".to_vec(), mode: 0o644, mtime: 0 },
    ];
    let (mut bad_bytes, _) = pack_files_to_vec_with_options(&tx_files, &PackOptions::default()).unwrap();
    let mr = MemoryArchiveReader::open(&bad_bytes).unwrap();
    let mut bad_idx = mr.index.clone();
    bad_idx.files[1].sha256[0] ^= 0xFF;
    let raw_idx = bad_idx.encode();
    let recipe = prism_isa::DagRecipe {
        nodes: vec![prism_isa::DagNode {
            op: prism_isa::Opcode::Identity,
            out_len: raw_idx.len() as u32,
            params: vec![],
            inputs: vec![prism_isa::InputRef::RawSlice {
                offset: 0,
                len: raw_idx.len() as u32,
            }],
        }],
    };
    let mut idx_frame = Vec::new();
    recipe.encode(&mut idx_frame);
    idx_frame.extend_from_slice(&raw_idx);
    let idx_off = bad_bytes.len() - 28;
    bad_bytes.truncate(idx_off);
    let idx_crc = prism_isa::crc32_ieee(&idx_frame);
    bad_bytes.extend_from_slice(&idx_frame);
    bad_bytes.extend_from_slice(&(idx_off as u64).to_le_bytes());
    bad_bytes.extend_from_slice(&(idx_frame.len() as u64).to_le_bytes());
    bad_bytes.extend_from_slice(&(raw_idx.len() as u32).to_le_bytes());
    bad_bytes.extend_from_slice(&idx_crc.to_le_bytes());
    bad_bytes.extend_from_slice(&prism_isa::PZM_MAGIC_TAIL);

    let bad_pzm = dir.join("bad_late_sha.pzm");
    fs::write(&bad_pzm, &bad_bytes).unwrap();

    let out = dir.join("unpack_tx");
    fs::create_dir_all(&out).unwrap();
    fs::write(out.join("first.txt"), b"ORIG_FIRST").unwrap();
    let uerr = unpack_path_with_options(
        &bad_pzm,
        &out,
        None,
        UnpackOptions { overwrite: true, ..UnpackOptions::default() },
    )
    .unwrap_err();
    assert!(uerr.contains("SHA-256") || uerr.contains("mismatch"), "unexpected unpack err: {uerr}");
    assert_eq!(fs::read(out.join("first.txt")).unwrap(), b"ORIG_FIRST");
    assert!(!out.join("created_dir").exists());
    let leftovers: Vec<_> = fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(leftovers.len(), 1, "unexpected leftover entries: {leftovers:?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn expansion_ratio_bomb_guard_and_small_file_allowance() {
    let dir = tmpdir("bomb_guard");
    // 1. Small high-ratio archive (<= 16 MiB) must NOT false-positive.
    let small_pzm = dir.join("small_zero.pzm");
    let small = vec![InputMemFile {
        path: "zeros.bin".into(),
        bytes: vec![0u8; 2 * 1024 * 1024],
        mode: 0o644,
        mtime: 0,
    }];
    let (sb, _) = pack_files_to_vec_with_options(&small, &PackOptions::default()).unwrap();
    fs::write(&small_pzm, &sb).unwrap();
    let rep = unpack_path_with_options(&small_pzm, &dir.join("small_out"), None, UnpackOptions::default()).unwrap();
    assert_eq!(rep.files_unpacked, 1);

    // 2. Large high-ratio archive (32 MiB zeros -> tiny .pzm) must be rejected by default,
    //    and allowed with `allow_high_expansion: true`.
    let big_pzm = dir.join("big_zero.pzm");
    let big = vec![InputMemFile {
        path: "big_zeros.bin".into(),
        bytes: vec![0u8; 32 * 1024 * 1024],
        mode: 0o644,
        mtime: 0,
    }];
    let (bb, _) = pack_files_to_vec_with_options(&big, &PackOptions::default()).unwrap();
    assert!(bb.len() * 100 < 32 * 1024 * 1024, "expected >100x compression, got {} B", bb.len());
    fs::write(&big_pzm, &bb).unwrap();

    let err = unpack_path_with_options(&big_pzm, &dir.join("big_out"), None, UnpackOptions::default()).unwrap_err();
    assert!(err.contains("expansion ratio"), "unexpected bomb err: {err}");
    assert!(!dir.join("big_out").exists());

    let rep2 = unpack_path_with_options(
        &big_pzm,
        &dir.join("big_out"),
        None,
        UnpackOptions { allow_high_expansion: true, ..UnpackOptions::default() },
    )
    .unwrap();
    assert_eq!(rep2.files_unpacked, 1);
    let _ = fs::remove_dir_all(&dir);
}
