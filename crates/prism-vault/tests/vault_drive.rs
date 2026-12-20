#![forbid(unsafe_code)]

//! Tests for Prism Drive userspace VFS & working-tree transaction engine
//! (strictly on disposable temp fixtures under `target/w-vault/tmp/`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use prism_vault::{DriveConfig, DriveFaultPoint, EntryKind, PackCodec, PrismDrive, SparseExtent};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/w-vault/tmp/drive-tests");
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let p = base.join(format!(
            "{tag}-{}-{n}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn hot_cold_tiering_rename_sparse_symlink_and_version_restore() {
    let tmp = TempDir::new("lifecycle");
    let drive = PrismDrive::open_or_init(tmp.path(), DriveConfig::default()).unwrap();

    let doc_v1 = "Hello Prism Drive!\n".repeat(4000).into_bytes();
    drive.write_file("docs/readme.txt", &doc_v1).unwrap();
    assert!(matches!(drive.stat("docs/readme.txt").unwrap().kind, EntryKind::Hot { .. }));
    assert_eq!(drive.read_file("docs/readme.txt").unwrap(), doc_v1);

    // Sparse file: 16 MiB logical with only 2 small extents.
    let logical = 16 * 1024 * 1024u64;
    drive
        .write_sparse(
            "vm/disk.img",
            logical,
            vec![
                SparseExtent { offset: 0, data: vec![0x11; 4096] },
                SparseExtent { offset: 8 * 1024 * 1024, data: vec![0x22; 4096] },
            ],
        )
        .unwrap();
    assert_eq!(drive.read_range("vm/disk.img", 0, 4096).unwrap(), vec![0x11; 4096]);
    assert_eq!(drive.read_range("vm/disk.img", 4096, 4096).unwrap(), vec![0u8; 4096]);
    assert_eq!(
        drive.read_range("vm/disk.img", 8 * 1024 * 1024, 4096).unwrap(),
        vec![0x22; 4096]
    );
    let sr = drive.space_report().unwrap();
    assert!(sr.sparse_allocated_bytes == 8192);
    assert!(sr.hot_physical_bytes < logical / 100);

    // Virtualized symlink (no host symlink created).
    drive.write_symlink("docs/latest.txt", "readme.txt").unwrap();
    assert_eq!(drive.read_symlink("docs/latest.txt").unwrap(), "readme.txt");
    assert!(!tmp.path().join("hot/docs/latest.txt").exists());

    // Evict hot files to cold Vault backing store.
    let (s1, evicted) = drive.evict_cold("evict-1").unwrap();
    assert_eq!(evicted, 1);
    assert!(matches!(drive.stat("docs/readme.txt").unwrap().kind, EntryKind::Cold { .. }));
    assert!(!tmp.path().join("hot/docs/readme.txt").exists());

    // Transparent cold read & selective cold range read.
    assert_eq!(drive.read_file("docs/readme.txt").unwrap(), doc_v1);
    assert_eq!(drive.read_range("docs/readme.txt", 19, 19).unwrap(), &doc_v1[19..38]);

    // Rename cold file -> remains readable and preserves cold tier.
    drive.rename("docs/readme.txt", "docs/guide.txt").unwrap();
    assert_eq!(drive.read_file("docs/guide.txt").unwrap(), doc_v1);
    assert!(matches!(drive.stat("docs/guide.txt").unwrap().kind, EntryKind::Cold { .. }));

    // Overwrite with v2, checkpoint, then restore v1 from historical snapshot.
    drive.write_file("docs/readme.txt", b"version-2-short").unwrap();
    assert_eq!(drive.read_file("docs/readme.txt").unwrap(), b"version-2-short");
    let _s2 = drive.checkpoint("v2").unwrap();
    drive.restore_version("docs/readme.txt", &s1).unwrap();
    assert_eq!(drive.read_file("docs/readme.txt").unwrap(), doc_v1);

    // Traversal attack rejected.
    assert!(drive.write_file("../escape.txt", b"nope").is_err());
}

#[test]
fn drive_crash_recovery_and_concurrent_access() {
    let tmp = TempDir::new("crash_conc");
    let drive = PrismDrive::open_or_init(tmp.path(), DriveConfig::default()).unwrap();
    drive.write_file("base.txt", b"committed-v1").unwrap();

    for fp in [
        DriveFaultPoint::TornHotTempWrite,
        DriveFaultPoint::BeforeHotTempRename,
        DriveFaultPoint::AfterHotWriteBeforeJournal,
        DriveFaultPoint::TornJournalAppend,
    ] {
        let _ = drive.write_file_with_fault("base.txt", b"interrupted-v2", Some(fp));
    }
    drop(drive);

    // Reopen -> cleans torn WAL + temp files cleanly.
    let drive = Arc::new(PrismDrive::open_or_init(tmp.path(), DriveConfig::default()).unwrap());
    // Concurrent writers + readers across 4 threads.
    let mut handles = Vec::new();
    for t in 0..4u32 {
        let d = Arc::clone(&drive);
        handles.push(std::thread::spawn(move || {
            for i in 0..10u32 {
                let p = format!("t{t}/f{i}.txt");
                let body = format!("thread-{t}-iter-{i}").into_bytes();
                d.write_file(&p, &body).unwrap();
                assert_eq!(d.read_file(&p).unwrap(), body);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(drive.list().len(), 41);

    // Fault during eviction must preserve committed Vault snapshot and readability.
    let _ = drive.evict_cold_with_fault("ev-fault", Some(DriveFaultPoint::BeforeEvictUnlink));
    drop(drive);
    let recovered = PrismDrive::open_or_init(tmp.path(), DriveConfig::default()).unwrap();
    assert_eq!(recovered.read_file("t0/f0.txt").unwrap(), b"thread-0-iter-0");
}

#[test]
fn hot_file_read_overhead_measurement() {
    let tmp = TempDir::new("hot_perf");
    let raw_file = tmp.path().join("raw.bin");
    let data = vec![0x42u8; 256 * 1024];
    fs::write(&raw_file, &data).unwrap();

    let drive = PrismDrive::open_or_init(
        &tmp.path().join("drv"),
        DriveConfig {
            pack_codec: PackCodec::V7Auto,
            durable_hot_writes: false,
        },
    )
    .unwrap();
    drive.write_file("hot.bin", &data).unwrap();

    // Warm caches.
    for _ in 0..20 {
        assert_eq!(fs::read(&raw_file).unwrap().len(), data.len());
        assert_eq!(drive.read_file("hot.bin").unwrap().len(), data.len());
    }
    let iters = 200;
    let t0 = Instant::now();
    for _ in 0..iters {
        let b = fs::read(&raw_file).unwrap();
        std::hint::black_box(b);
    }
    let raw_us = t0.elapsed().as_micros() as f64 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        let b = drive.read_file("hot.bin").unwrap();
        std::hint::black_box(b);
    }
    let drv_us = t1.elapsed().as_micros() as f64 / iters as f64;
    let overhead_pct = ((drv_us - raw_us) / raw_us.max(0.001)) * 100.0;
    eprintln!(
        "PrismDrive hot 256KiB read: raw={raw_us:.1} us, drive={drv_us:.1} us, overhead={overhead_pct:+.1}%"
    );
    // Just verify it's healthy & fast (directional during parallel Phase 8A builds).
    assert!(drv_us < raw_us * 5.0 + 200.0);
}
