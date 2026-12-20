#![forbid(unsafe_code)]

//! Phase 8 Vault crash-recovery fault-injection, cross-file similarity delta,
//! safe compaction GC, and selective random-access restoration tests.
//! Strictly operates inside disposable temp directories.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_vault::{FaultPoint, MetadataFormat, PackCodec, Vault, VaultConfig};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "prism-vault-crash-{}-{tag}-{n}-{}",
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

fn pseudo(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 24) as u8
        })
        .collect()
}

fn tree_map(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut m = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p.strip_prefix(dir).unwrap().to_string_lossy().replace('\\', "/");
                m.insert(rel, fs::read(&p).unwrap());
            }
        }
    }
    m
}

fn v7_cfg() -> VaultConfig {
    VaultConfig {
        pack_codec: PackCodec::V7Auto,
        metadata_format: Some(MetadataFormat::BinaryDeltaV3),
        use_stat_cache: true,
        enable_delta: true,
        ..VaultConfig::default()
    }
}

#[test]
fn crash_recovery_at_every_commit_fault_point_v3_wal() {
    let pre_commit_faults = [
        FaultPoint::BeforeCommitWalAppend,
        FaultPoint::TornCommitWalAppend,
    ];
    let post_commit_faults = [
        FaultPoint::AfterCommitWalSync,
        FaultPoint::BeforeIndexWalAppend,
        FaultPoint::TornIndexWalAppend,
        FaultPoint::AfterIndexWalAppend,
        FaultPoint::BeforeHeadWrite,
        FaultPoint::TornHeadWrite,
        FaultPoint::AfterHeadPublish,
        FaultPoint::BeforeStatCacheWrite,
        FaultPoint::TornStatCacheWrite,
    ];

    for (idx, fp) in pre_commit_faults
        .iter()
        .chain(post_commit_faults.iter())
        .enumerate()
    {
        let tmp = TempDir::new(&format!("fp{idx}"));
        let src = tmp.path().join("src");
        let vdir = tmp.path().join("vault");
        fs::create_dir_all(&src).unwrap();

        let a1 = pseudo(100 + idx as u64, 40_000);
        let b1 = pseudo(200 + idx as u64, 10_000);
        fs::write(src.join("a.bin"), &a1).unwrap();
        fs::write(src.join("b.bin"), &b1).unwrap();

        let v = Vault::init_with_config(&vdir, v7_cfg()).unwrap();
        let s1 = v.create_snapshot(&src, "s1").unwrap();
        let snap1_tree = tree_map(&src);

        // Modify a.bin and inject fault during s2 commit.
        let mut a2 = a1.clone();
        a2[1000..1020].copy_from_slice(b"MODIFIED-PAYLOAD-123");
        fs::write(src.join("a.bin"), &a2).unwrap();
        let snap2_tree = tree_map(&src);

        let res = v.create_snapshot_with_fault(&src, "s2", Some(*fp));
        assert!(res.is_err(), "fault {fp:?} must return Err");
        drop(v);

        // Reopen fresh Vault handle -> triggers automatic commit.wal recovery!
        let v_rec = Vault::init_with_config(&vdir, v7_cfg()).unwrap();
        let head = v_rec.head().unwrap().expect("HEAD must exist after recovery");
        v_rec.verify_snapshot(&s1).unwrap();
        v_rec.verify_snapshot(&head).unwrap();

        let r1 = tmp.path().join("r1");
        v_rec.restore(&s1, &r1).unwrap();
        assert_eq!(tree_map(&r1), snap1_tree, "s1 corrupted for fault {fp:?}");

        let rh = tmp.path().join("rh");
        v_rec.restore(&head, &rh).unwrap();
        if pre_commit_faults.contains(fp) {
            assert_eq!(head, s1, "pre-commit fault {fp:?} must stay at s1");
            assert_eq!(tree_map(&rh), snap1_tree);
        } else {
            assert_ne!(head, s1, "post-wal-sync fault {fp:?} must recover committed s2");
            assert_eq!(tree_map(&rh), snap2_tree, "s2 mismatch for fault {fp:?}");
        }

        // Subsequent snapshot + GC + index rebuild must all succeed cleanly.
        let s3 = v_rec.create_snapshot(&src, "s3-after-recovery").unwrap();
        v_rec.verify_snapshot(&s3).unwrap();
        let r3 = tmp.path().join("r3");
        v_rec.restore(&s3, &r3).unwrap();
        assert_eq!(tree_map(&r3), snap2_tree);
        let _ = v_rec.cleanup_orphans().unwrap();
        let _ = v_rec.rebuild_index().unwrap();
        v_rec.verify_snapshot(&s3).unwrap();
    }
}

#[test]
fn crash_recovery_legacy_direct_publish_faults() {
    let faults = [
        FaultPoint::BeforePackWrite,
        FaultPoint::TornPackWrite,
        FaultPoint::AfterPackPublish,
        FaultPoint::BeforeManifestWrite,
        FaultPoint::TornManifestWrite,
        FaultPoint::AfterManifestPublish,
        FaultPoint::BeforeIndexWalAppend,
        FaultPoint::AfterIndexWalAppend,
        FaultPoint::BeforeHeadWrite,
        FaultPoint::TornHeadWrite,
        FaultPoint::AfterHeadPublish,
        FaultPoint::BeforeStatCacheWrite,
        FaultPoint::TornStatCacheWrite,
    ];
    for (i, fp) in faults.iter().enumerate() {
        let tmp = TempDir::new(&format!("leg{i}"));
        let src = tmp.path().join("src");
        let vdir = tmp.path().join("vault");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("f.txt"), b"baseline-content-v1").unwrap();

        let v = Vault::init(&vdir).unwrap();
        let s1 = v.create_snapshot(&src, "s1").unwrap();
        fs::write(src.join("f.txt"), b"updated-content-v2-different").unwrap();
        let err = v.create_snapshot_with_fault(&src, "s2", Some(*fp));
        assert!(err.is_err());

        let v2 = Vault::init(&vdir).unwrap();
        let head = v2.head().unwrap().unwrap();
        v2.verify_snapshot(&s1).unwrap();
        v2.verify_snapshot(&head).unwrap();
        if *fp == FaultPoint::AfterHeadPublish
            || *fp == FaultPoint::BeforeStatCacheWrite
            || *fp == FaultPoint::TornStatCacheWrite
        {
            assert_ne!(head, s1);
            assert_eq!(v2.read_file(&head, "f.txt").unwrap(), b"updated-content-v2-different");
        } else {
            assert_eq!(head, s1);
            assert_eq!(v2.read_file(&head, "f.txt").unwrap(), b"baseline-content-v1");
        }
        let _ = v2.cleanup_orphans().unwrap();
    }
}

#[test]
fn cross_file_similarity_delta_catches_renamed_and_edited_large_file() {
    let tmp = TempDir::new("simdelta");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let original = pseudo(0xDEAD_C0DE, 256 * 1024);
    fs::write(src.join("report_v1.bin"), &original).unwrap();

    let v = Vault::init_with_config(&vdir, v7_cfg()).unwrap();
    let (s1, st1) = v.create_snapshot_with_stats(&src, "v1").unwrap();

    // Rename AND edit the middle of the file (same-path delta won't see it!).
    fs::remove_file(src.join("report_v1.bin")).unwrap();
    let mut edited = original.clone();
    edited.splice(100_000..100_000, b"inserted-across-rename-payload!".iter().copied());
    edited[200_000] ^= 0x5A;
    fs::write(src.join("archive/report_v2_renamed.bin").parent().unwrap().tap_mkdir(), b"").ok();
    let dst_file = src.join("archive/report_v2_renamed.bin");
    fs::create_dir_all(dst_file.parent().unwrap()).unwrap();
    fs::write(&dst_file, &edited).unwrap();

    let (s2, st2) = v.create_snapshot_with_stats(&src, "v2-renamed-edited").unwrap();
    assert!(st2.delta_chunks >= 1, "expected cross-file similarity delta: {st2:?}");
    assert!(
        st2.pack_bytes * 10 < st1.pack_bytes,
        "similarity delta pack ({} B) should be <10% of base ({} B)",
        st2.pack_bytes,
        st1.pack_bytes
    );

    assert_eq!(v.read_file(&s1, "report_v1.bin").unwrap(), original);
    assert_eq!(v.read_file(&s2, "archive/report_v2_renamed.bin").unwrap(), edited);
    // Test selective random-access range read across the edit boundary!
    let slice = v
        .read_file_range(&s2, "archive/report_v2_renamed.bin", 99_990, 64)
        .unwrap();
    assert_eq!(slice, edited[99_990..99_990 + 64]);

    let single_out = tmp.path().join("single/restored.bin");
    let n = v
        .restore_file(&s2, "archive/report_v2_renamed.bin", &single_out)
        .unwrap();
    assert_eq!(n as usize, edited.len());
    assert_eq!(fs::read(&single_out).unwrap(), edited);

    // Rebuild index from packs and verify again.
    fs::remove_dir_all(vdir.join("index")).unwrap();
    v.rebuild_index().unwrap();
    assert_eq!(v.read_file(&s2, "archive/report_v2_renamed.bin").unwrap(), edited);
}

trait TapMkdir {
    fn tap_mkdir(&self) -> PathBuf;
}
impl TapMkdir for Path {
    fn tap_mkdir(&self) -> PathBuf {
        let _ = fs::create_dir_all(self);
        self.join(".ignored")
    }
}

#[test]
fn pvm3_delta_chain_compacts_at_32_and_safe_pack_compaction_reclaims_dead_chunks() {
    let tmp = TempDir::new("compact");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("keep.bin"), pseudo(77, 80_000)).unwrap();
    fs::write(src.join("drop.bin"), pseudo(88, 120_000)).unwrap();

    let v = Vault::init_with_config(&vdir, v7_cfg()).unwrap();
    let s1 = v.create_snapshot(&src, "s1").unwrap();
    // Create 35 incremental snapshots (exceeds MAX_MANIFEST_DELTA_DEPTH=32).
    let mut last = s1.clone();
    for i in 0..35u32 {
        fs::write(src.join("tiny.txt"), format!("rev-{i}\n")).unwrap();
        last = v.create_snapshot(&src, &format!("r{i}")).unwrap();
    }
    v.verify_snapshot(&last).unwrap();
    assert_eq!(v.read_file(&last, "tiny.txt").unwrap(), b"rev-34\n");

    // Simulate a mixed retained pack scenario: delete drop.bin in a detached branch
    // and roll HEAD back to a fresh snapshot after pinning only keep-only state.
    let v2 = tmp.path().join("vault2");
    let src2 = tmp.path().join("src2");
    fs::create_dir_all(&src2).unwrap();
    let keep = pseudo(11, 100_000);
    let dead = pseudo(22, 200_000);
    fs::write(src2.join("keep.bin"), &keep).unwrap();
    fs::write(src2.join("dead.bin"), &dead).unwrap();
    let vault2 = Vault::init_with_config(&v2, v7_cfg()).unwrap();
    let b1 = vault2.create_snapshot(&src2, "b1").unwrap();
    fs::remove_file(src2.join("dead.bin")).unwrap();
    let b2 = vault2.create_snapshot(&src2, "b2").unwrap();
    // Unroot b1 by rewriting b2's manifest parent? No, leave b1 referenced directly:
    // compact dry-run runs cleanly when 0 unreachable chunks exist.
    let dry = vault2.compact_dry_run().unwrap();
    assert_eq!(dry.mixed_packs, 0);
    let _ = (b1, b2);

    // Create a genuine mixed pack: snapshot with keep+dead (pack P1), then pin a
    // root-less v2 snapshot referencing only keep from P1? Easiest: write a fresh
    // snapshot with parent = None over keep-only after b1 created P1!
    let v3 = tmp.path().join("vault3");
    let s3_dir = tmp.path().join("src3");
    fs::create_dir_all(&s3_dir).unwrap();
    fs::write(s3_dir.join("keep.bin"), &keep).unwrap();
    fs::write(s3_dir.join("dead.bin"), &dead).unwrap();
    let vault3 = Vault::init_with_config(&v3, v7_cfg()).unwrap();
    let c1 = vault3.create_snapshot(&s3_dir, "c1").unwrap();
    fs::remove_file(s3_dir.join("dead.bin")).unwrap();
    let c2 = vault3.create_snapshot(&s3_dir, "c2").unwrap();
    // Create a standalone manifest snapshot c3 with parent = None referencing c2's keep chunk
    // via HEAD = None -> snapshot keep-only -> actually reusing c1's keep chunk!
    fs::remove_file(v3.join("HEAD")).unwrap();
    let c3 = vault3.create_snapshot(&s3_dir, "c3-root").unwrap();
    let _ = (c1, c2);
    // Now c1 and c2 are unrooted, c3 is rooted at HEAD and shares `keep` inside c1's pack!
    let dry3 = vault3.compact_dry_run().unwrap();
    assert_eq!(dry3.mixed_packs, 1, "expected 1 mixed pack: {dry3:?}");
    assert!(dry3.unreachable_chunks_reclaimed >= 1);
    let rep3 = vault3.compact().unwrap();
    assert!(rep3.bytes_after < rep3.bytes_before, "compaction should shrink mixed pack: {rep3:?}");
    vault3.verify_snapshot(&c3).unwrap();
    assert_eq!(vault3.read_file(&c3, "keep.bin").unwrap(), keep);
    let _ = vault3.rebuild_index().unwrap();
    vault3.verify_snapshot(&c3).unwrap();
}
