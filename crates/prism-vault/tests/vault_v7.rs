#![forbid(unsafe_code)]

//! Integration tests for `PV7P\x01` (`PZS\x07`) packs, mixed legacy/v7/ultra
//! snapshot chains, stat-cache hits/invalidation, and corruption handling.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_archive::StreamArchiveReader;
use prism_vault::{PackCodec, Vault, VaultConfig, VaultError};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "prism-vault-v7-{}-{tag}-{n}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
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

fn open_with(vdir: &Path, pack_codec: PackCodec, use_stat_cache: bool) -> Vault {
    Vault::init_with_config(
        vdir,
        VaultConfig {
            pack_codec,
            use_stat_cache,
            ..VaultConfig::default()
        },
    )
    .unwrap()
}

fn assert_dir_eq(src: &Path, dst: &Path) {
    let mut stack = vec![PathBuf::new()];
    while let Some(rel) = stack.pop() {
        let sdir = src.join(&rel);
        let ddir = dst.join(&rel);
        let mut s_names: Vec<_> = fs::read_dir(&sdir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        let mut d_names: Vec<_> = fs::read_dir(&ddir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        s_names.sort();
        d_names.sort();
        assert_eq!(s_names, d_names, "dir mismatch at {}", rel.display());
        for name in s_names {
            let child = rel.join(&name);
            let sp = src.join(&child);
            let dp = dst.join(&child);
            if sp.is_dir() {
                assert!(dp.is_dir());
                stack.push(child);
            } else {
                assert_eq!(
                    fs::read(&sp).unwrap(),
                    fs::read(&dp).unwrap(),
                    "file mismatch at {}",
                    child.display()
                );
            }
        }
    }
}

#[test]
fn mixed_legacy_v7_ultra_chain_roundtrip_rebuild_export_and_gc() {
    let tmp = TempDir::new("mixed");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(src.join("sub")).unwrap();

    fs::write(src.join("a.rs"), "pub fn alpha() -> u32 { 1 }\n".repeat(400)).unwrap();
    fs::write(src.join("b.md"), "# Notes\nSome repeated text block.\n".repeat(300)).unwrap();
    fs::write(src.join("sub/empty.txt"), b"").unwrap();
    let expected1 = tmp.path().join("exp1");
    fs::create_dir_all(expected1.join("sub")).unwrap();
    fs::write(expected1.join("a.rs"), fs::read(src.join("a.rs")).unwrap()).unwrap();
    fs::write(expected1.join("b.md"), fs::read(src.join("b.md")).unwrap()).unwrap();
    fs::write(expected1.join("sub/empty.txt"), b"").unwrap();

    // 1) Legacy PZM pack.
    let (s1, st1) = open_with(&vdir, PackCodec::LegacyPzm, true)
        .create_snapshot_with_stats(&src, "legacy-1")
        .unwrap();
    assert_eq!(st1.stat_cache_hits, 0);
    assert_eq!(st1.files_hashed, 3);

    // 2) Modify one file -> V7Auto pack (stat cache hits the other 2).
    fs::write(src.join("a.rs"), "pub fn alpha() -> u32 { 2 }\n".repeat(400)).unwrap();
    let expected2 = tmp.path().join("exp2");
    fs::create_dir_all(expected2.join("sub")).unwrap();
    fs::write(expected2.join("a.rs"), fs::read(src.join("a.rs")).unwrap()).unwrap();
    fs::write(expected2.join("b.md"), fs::read(src.join("b.md")).unwrap()).unwrap();
    fs::write(expected2.join("sub/empty.txt"), b"").unwrap();

    let (s2, st2) = open_with(&vdir, PackCodec::V7Auto, true)
        .create_snapshot_with_stats(&src, "v7-2")
        .unwrap();
    assert_eq!(st2.stat_cache_hits, 2);
    assert_eq!(st2.files_hashed, 1);

    // 3) Add a new file -> V7Ultra pack.
    fs::write(src.join("c.py"), "def f(x):\n    return x + 1\n".repeat(300)).unwrap();
    let (s3, st3) = open_with(&vdir, PackCodec::V7Ultra, true)
        .create_snapshot_with_stats(&src, "ultra-3")
        .unwrap();
    assert_eq!(st3.stat_cache_hits, 3);
    assert_eq!(st3.files_hashed, 1);

    // Verify s2 and s3 packs really use PV7P\x01 magic while s1 does not.
    let reader = open_with(&vdir, PackCodec::LegacyPzm, true);
    let m1 = reader.load_manifest_v2(&s1).unwrap();
    let m2 = reader.load_manifest_v2(&s2).unwrap();
    let m3 = reader.load_manifest_v2(&s3).unwrap();
    assert_ne!(
        &fs::read(vdir.join("packs").join(format!("{}.pzm", m1.pack_id))).unwrap()[..4],
        b"PV7P"
    );
    assert_eq!(
        &fs::read(vdir.join("packs").join(format!("{}.pzm", m2.pack_id))).unwrap()[..8],
        b"PV7P\x01\0\0\0"
    );
    assert_eq!(
        &fs::read(vdir.join("packs").join(format!("{}.pzm", m3.pack_id))).unwrap()[..8],
        b"PV7P\x01\0\0\0"
    );

    // 4) Unchanged V7Auto snapshot produces a valid empty 36-byte pack.
    let (s4, st4) = open_with(&vdir, PackCodec::V7Auto, true)
        .create_snapshot_with_stats(&src, "v7-noop")
        .unwrap();
    assert_eq!(st4.stat_cache_hits, 4);
    assert_eq!(st4.files_hashed, 0);
    assert_eq!(st4.new_chunks, 0);
    assert_eq!(st4.pack_bytes, 36);

    // 5) Legacy reader (default config) lists, verifies, restores, exports all 4 snapshots.
    assert_eq!(reader.list().unwrap().len(), 4);
    for sid in [&s1, &s2, &s3, &s4] {
        reader.verify_snapshot(sid).unwrap();
    }
    let r1 = tmp.path().join("r1");
    let r2 = tmp.path().join("r2");
    let r3 = tmp.path().join("r3");
    reader.restore(&s1, &r1).unwrap();
    reader.restore(&s2, &r2).unwrap();
    reader.restore(&s3, &r3).unwrap();
    assert_dir_eq(&expected1, &r1);
    assert_dir_eq(&expected2, &r2);
    assert_dir_eq(&src, &r3);

    // Offline export remains standard PZM\x01.
    let export_path = tmp.path().join("s3.pzm");
    reader.export_pzm(&s3, &export_path).unwrap();
    let exp = StreamArchiveReader::open(&export_path).unwrap();
    assert_eq!(exp.index.files.len(), 4);

    // Pin + GC sees all mixed packs cleanly.
    reader.pin(&s2, "keep").unwrap();
    let dg = reader.gc_dry_run_detailed().unwrap();
    assert!(dg.base.orphan_packs.is_empty());
    assert_eq!(dg.base.retained_packs.len(), 4);

    // Delete entire index/ (both chunks.idx and stat_cache.bin) -> full rebuild recovers everything.
    fs::remove_dir_all(vdir.join("index")).unwrap();
    let rb = reader.rebuild_index().unwrap();
    assert_eq!(rb.packs_scanned, 4);
    assert_eq!(rb.packs_skipped, 0);
    for sid in [&s1, &s2, &s3, &s4] {
        reader.verify_snapshot(sid).unwrap();
    }
    let r3b = tmp.path().join("r3b");
    reader.restore(&s3, &r3b).unwrap();
    assert_dir_eq(&src, &r3b);
}

#[test]
fn stat_cache_invalidation_no_cache_flag_and_verify_detects_corruption() {
    let tmp = TempDir::new("cache");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    fs::write(src.join("one.txt"), b"0123456789abcdef").unwrap();
    fs::write(src.join("two.txt"), b"unchanged-content").unwrap();

    let v = open_with(&vdir, PackCodec::V7Auto, true);
    let (s1, st1) = v.create_snapshot_with_stats(&src, "s1").unwrap();
    assert_eq!(st1.stat_cache_hits, 0);
    assert_eq!(st1.files_hashed, 2);

    // Same-size overwrite must invalidate stat cache via mtime/ctime.
    fs::write(src.join("one.txt"), b"fedcba9876543210").unwrap();
    let (s2, st2) = v.create_snapshot_with_stats(&src, "s2").unwrap();
    assert_eq!(st2.stat_cache_hits, 1);
    assert_eq!(st2.files_hashed, 1);
    let r2 = tmp.path().join("r2");
    v.restore(&s2, &r2).unwrap();
    assert_eq!(fs::read(r2.join("one.txt")).unwrap(), b"fedcba9876543210");

    // Permission change invalidates cache entry.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(src.join("two.txt"), fs::Permissions::from_mode(0o755)).unwrap();
        let (_s3, st3) = v.create_snapshot_with_stats(&src, "s3-chmod").unwrap();
        assert_eq!(st3.stat_cache_hits, 1);
        assert_eq!(st3.files_hashed, 1);
    }

    // --no-stat-cache forces full re-hash even when nothing changed.
    let v_nocache = open_with(&vdir, PackCodec::V7Auto, false);
    let (_s4, st4) = v_nocache.create_snapshot_with_stats(&src, "s4-nocache").unwrap();
    assert_eq!(st4.stat_cache_hits, 0);
    assert_eq!(st4.files_hashed, 2);

    // Corrupt stat_cache.bin degrades safely to full re-hash (no error).
    let cache_path = vdir.join("index").join("stat_cache.bin");
    assert!(cache_path.exists());
    let mut bad = fs::read(&cache_path).unwrap();
    bad[0] ^= 0xFF;
    fs::write(&cache_path, &bad).unwrap();
    let (_s5, st5) = v.create_snapshot_with_stats(&src, "s5-after-corrupt-cache").unwrap();
    assert_eq!(st5.stat_cache_hits, 0);
    assert_eq!(st5.files_hashed, 2);

    // Corrupt a byte inside s1's PV7P\x01 pack while stat_cache.bin is warm:
    // verify_snapshot MUST ignore stat cache and fail loudly.
    let m1 = v.load_manifest_v2(&s1).unwrap();
    let p1 = vdir.join("packs").join(format!("{}.pzm", m1.pack_id));
    let mut pbytes = fs::read(&p1).unwrap();
    let last = pbytes.len() - 1;
    pbytes[last] ^= 0x55;
    fs::write(&p1, &pbytes).unwrap();
    let err = v.verify_snapshot(&s1).unwrap_err();
    assert!(
        matches!(err, VaultError::Pack(_) | VaultError::ChecksumMismatch(_)),
        "expected pack/checksum error, got {err:?}"
    );
}

#[test]
fn hyphen_and_dir_prefix_siblings_sort_consistently_with_manifest() {
    let tmp = TempDir::new("prefix_sort");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(src.join("linux")).unwrap();
    fs::create_dir_all(src.join("linux-initial")).unwrap();
    fs::write(src.join("linux/a.txt"), b"dir").unwrap();
    fs::write(src.join("linux-initial/b.txt"), b"hyphen").unwrap();

    let v = open_with(&vdir, PackCodec::V7Auto, true);
    let s1 = v.create_snapshot(&src, "s1").unwrap();
    v.verify_snapshot(&s1).unwrap();
    // Second snapshot loads s1's manifest and must succeed cleanly.
    let s2 = v.create_snapshot(&src, "s2").unwrap();
    v.verify_snapshot(&s2).unwrap();
    let dst = tmp.path().join("restore");
    v.restore(&s2, &dst).unwrap();
    assert_dir_eq(&src, &dst);
}
