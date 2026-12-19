#![forbid(unsafe_code)]

//! v2 durability, recovery, legal hold, GC, corruption, offline export,
//! and v1 manifest backward-compatibility tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use prism_archive::{pack_files_to_vec_with_options, InputMemFile, PackOptions, StreamArchiveReader};
use prism_isa::{hex_sha256, sha256};
use prism_vault::{CdcConfig, SnapshotId, Vault, VaultConfig, VaultError};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "prism-vault-v2dur-{}-{tag}-{n}-{}",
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

fn pseudo_random(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u8
        })
        .collect()
}

fn compute_v1_id(manifest_bytes: &[u8]) -> SnapshotId {
    let mut buf = vec![0u8; 32];
    buf.extend_from_slice(manifest_bytes);
    SnapshotId(hex_sha256(&sha256(&buf)))
}

#[test]
fn index_loss_and_corruption_recover_fully_via_rebuild_index() {
    let tmp = TempDir::new("idxrec");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let cfg = CdcConfig {
        min_chunk: 512,
        avg_chunk: 2048,
        max_chunk: 8192,
    };
    let vault = Vault::init_with_config(
        &vdir,
        VaultConfig {
            cdc: cfg,
            ..VaultConfig::default()
        },
    )
    .unwrap();

    let mut big = pseudo_random(0x7777, 128 * 1024);
    fs::write(src.join("big.bin"), &big).unwrap();
    let (v1, s1) = vault.create_snapshot_with_stats(&src, "v1").unwrap();

    big[64 * 1024] ^= 0xFF;
    fs::write(src.join("big.bin"), &big).unwrap();
    let (v2, _s2) = vault.create_snapshot_with_stats(&src, "v2").unwrap();

    // 1) Delete entire index/ directory.
    let idx_dir = vdir.join("index");
    assert!(idx_dir.join("chunks.idx").exists());
    fs::remove_dir_all(&idx_dir).unwrap();
    assert!(!idx_dir.exists());

    // Add a corrupt unreferenced orphan pack to ensure rebuild_index skips it safely.
    let bad_orphan = vdir.join("packs").join(format!("{}.pzm", "f".repeat(64)));
    fs::write(&bad_orphan, b"corrupt crash leftover").unwrap();

    let rb = vault.rebuild_index().unwrap();
    assert!(rb.packs_scanned >= 2);
    assert_eq!(rb.packs_skipped, 1);
    assert!(rb.chunks_indexed >= s1.new_chunks);
    assert!(idx_dir.join("chunks.idx").exists());

    let r2 = tmp.path().join("r2");
    vault.restore(&v2, &r2).unwrap();
    assert_eq!(fs::read(r2.join("big.bin")).unwrap(), big);

    // 2) Corrupt index/chunks.idx -> reads must fail loudly with CorruptIndex.
    let idx_file = idx_dir.join("chunks.idx");
    let mut raw_idx = fs::read(&idx_file).unwrap();
    raw_idx[0] ^= 0xAA;
    fs::write(&idx_file, &raw_idx).unwrap();
    let err = vault.restore(&v2, &tmp.path().join("r2-bad")).unwrap_err();
    assert!(
        matches!(err, VaultError::CorruptIndex(_)),
        "corrupt index must fail loudly with CorruptIndex, got {err:?}"
    );
    assert!(matches!(
        vault.gc_dry_run().unwrap_err(),
        VaultError::CorruptIndex(_)
    ));

    // Explicit rebuild recovers 100%.
    let rb2 = vault.rebuild_index().unwrap();
    assert_eq!(rb2.chunks_indexed, rb.chunks_indexed);
    let r1 = tmp.path().join("r1");
    vault.restore(&v1, &r1).unwrap();
    let got1 = fs::read(r1.join("big.bin")).unwrap();
    assert_eq!(got1.len(), big.len());
    assert_eq!(got1[64 * 1024], big[64 * 1024] ^ 0xFF);
}

#[test]
fn legal_hold_pins_protect_detached_snapshots_and_quarantine_gc() {
    let tmp = TempDir::new("pin_gc");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    let qdir = tmp.path().join("quarantine");
    fs::create_dir_all(&src).unwrap();

    let vault = Vault::init(&vdir).unwrap();
    let a = pseudo_random(10, 40_000);
    let b = pseudo_random(20, 40_000);
    let c = pseudo_random(30, 80_000);

    fs::write(src.join("a.bin"), &a).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();

    fs::write(src.join("b.bin"), &b).unwrap();
    let v2 = vault.create_snapshot(&src, "v2").unwrap();

    fs::write(src.join("c.bin"), &c).unwrap();
    let v3 = vault.create_snapshot(&src, "v3-held").unwrap();
    let v3_pack = vault.load_manifest_v2(&v3).unwrap().pack_id;
    let v3_pack_path = vdir.join("packs").join(format!("{v3_pack}.pzm"));
    let v3_manifest_path = vdir.join("manifests").join(format!("{}.manifest", v3.as_str()));

    // Pin v3 with a legal hold reason containing spaces/punctuation.
    vault.pin(&v3, "legal hold #42: audit 2026-Q4").unwrap();
    let pins = vault.pins().unwrap();
    assert_eq!(pins.len(), 1);
    assert_eq!(pins[0].snapshot_id, v3);
    assert_eq!(pins[0].reason, "legal hold #42: audit 2026-Q4");

    // Simulate HEAD rollback to v2 so v3 is no longer reachable from HEAD.
    fs::write(vdir.join("HEAD"), format!("{}\n", v2.as_str())).unwrap();
    assert_eq!(vault.list().unwrap().len(), 2);

    // Pinned v3 and its pack MUST be protected by GC.
    let dg = vault.gc_dry_run_detailed().unwrap();
    assert_eq!(dg.pinned_roots, vec![v3.clone()]);
    assert!(dg.base.orphan_packs.is_empty());
    assert!(dg.base.orphan_manifests.is_empty());
    vault.cleanup_orphans().unwrap();
    assert!(v3_pack_path.exists() && v3_manifest_path.exists());
    let rv3 = tmp.path().join("rv3");
    vault.restore(&v3, &rv3).unwrap();
    assert_eq!(fs::read(rv3.join("c.bin")).unwrap(), c);

    // Unpin v3 -> now v3's manifest and exclusive pack are GC-eligible.
    assert!(vault.unpin(&v3).unwrap());
    assert!(!vault.unpin(&v3).unwrap());
    let dg2 = vault.gc_dry_run_detailed().unwrap();
    assert_eq!(dg2.base.orphan_manifests, vec![v3_manifest_path.clone()]);
    assert_eq!(dg2.base.orphan_packs, vec![v3_pack_path.clone()]);
    assert!(dg2.orphan_pack_bytes > 0);

    // Quarantine moves orphans safely instead of deleting silently.
    let moved = vault.cleanup_orphans_to_quarantine(&qdir).unwrap();
    assert_eq!(moved.orphan_packs.len(), 1);
    assert!(!v3_pack_path.exists());
    assert!(!v3_manifest_path.exists());
    assert!(qdir.join("packs").join(format!("{v3_pack}.pzm")).exists());
    assert!(qdir.join("manifests").join(format!("{}.manifest", v3.as_str())).exists());

    // v1 and v2 remain 100% healthy and restorable.
    vault.verify_snapshot(&v1).unwrap();
    vault.verify_snapshot(&v2).unwrap();
}

#[test]
fn corrupt_chunk_and_corrupt_manifest_v2_are_hard_errors() {
    let tmp = TempDir::new("corruptv2");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let cfg = CdcConfig {
        min_chunk: 512,
        avg_chunk: 2048,
        max_chunk: 8192,
    };
    let vault = Vault::init_with_config(
        &vdir,
        VaultConfig {
            cdc: cfg,
            ..VaultConfig::default()
        },
    )
    .unwrap();

    let mut data = pseudo_random(0x8888, 64 * 1024);
    fs::write(src.join("a.bin"), &data).unwrap();
    let _v1 = vault.create_snapshot(&src, "v1").unwrap();

    data[32 * 1024] ^= 0x0F;
    fs::write(src.join("a.bin"), &data).unwrap();
    let v2 = vault.create_snapshot(&src, "v2").unwrap();

    // Tamper with a C chunk line in v2 manifest -> InvalidManifest.
    let mpath = vdir.join("manifests").join(format!("{}.manifest", v2.as_str()));
    let good_m = fs::read(&mpath).unwrap();
    // Stored compressed; tamper with the plain text form (also accepted).
    let plain_m = if good_m.starts_with(b"PVZ\x01") {
        prism_vm::execute_cluster_frame(&good_m[12..]).unwrap()
    } else {
        good_m.clone()
    };
    let mut bad_m = plain_m.clone();
    let pos = bad_m.windows(3).position(|w| w == b"\nC ").unwrap() + 3;
    bad_m[pos] = if bad_m[pos] == b'0' { b'1' } else { b'0' };
    fs::write(&mpath, &bad_m).unwrap();
    assert!(matches!(
        vault.load_manifest_v2(&v2).unwrap_err(),
        VaultError::InvalidManifest(_)
    ));
    assert!(vault.restore(&v2, &tmp.path().join("r-badm")).is_err());
    fs::write(&mpath, &good_m).unwrap();

    // Corrupt v2's incremental chunk pack -> restore fails, dest untouched.
    let v2_pack = vault.load_manifest_v2(&v2).unwrap().pack_id;
    let pack_path = vdir.join("packs").join(format!("{v2_pack}.pzm"));
    let mut pbytes = fs::read(&pack_path).unwrap();
    let mid = pbytes.len() / 2;
    pbytes[mid] ^= 0xFF;
    fs::write(&pack_path, &pbytes).unwrap();

    let dest = tmp.path().join("dest");
    fs::create_dir_all(&dest).unwrap();
    fs::write(dest.join("sentinel.txt"), b"keep-me").unwrap();
    assert!(vault.restore(&v2, &dest).is_err());
    assert!(!dest.join("a.bin").exists());
    assert_eq!(fs::read(dest.join("sentinel.txt")).unwrap(), b"keep-me");
}

#[test]
fn v1_manifest_backward_compatibility_and_mixed_chain() {
    let tmp = TempDir::new("v1compat");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(vdir.join("packs")).unwrap();
    fs::create_dir_all(vdir.join("manifests")).unwrap();

    // Synthesize a genuine PRISM_VAULT_MANIFEST_V1 vault with NO index/.
    let payload = pseudo_random(0x9999, 10_000);
    let file_sha = hex_sha256(&sha256(&payload));
    let (pack_bytes, _) = pack_files_to_vec_with_options(
        &[InputMemFile {
            path: "legacy.bin".to_string(),
            bytes: payload.clone(),
            mode: 0o644,
            mtime: 1_700_000_000,
        }],
        &PackOptions {
            level: 6,
            verify_after: true,
            passphrase: None,
            parity: false,
        },
    )
    .unwrap();
    let pack_id = hex_sha256(&sha256(&pack_bytes));
    fs::write(vdir.join("packs").join(format!("{pack_id}.pzm")), &pack_bytes).unwrap();

    let m_text = format!(
        "PRISM_VAULT_MANIFEST_V1\nparent -\nlabel legacy-v1\npack {pack_id}\nfiles 1\npacked_files 1\nF {file_sha} 420 {} 1700000000 {pack_id} legacy.bin legacy.bin\n",
        payload.len()
    );
    let m_bytes = m_text.into_bytes();
    let v1_id = compute_v1_id(&m_bytes);
    fs::write(
        vdir.join("manifests").join(format!("{}.manifest", v1_id.as_str())),
        &m_bytes,
    )
    .unwrap();
    fs::write(vdir.join("HEAD"), format!("{}\n", v1_id.as_str())).unwrap();

    let vault = Vault::init(&vdir).unwrap();
    assert_eq!(vault.head().unwrap(), Some(v1_id.clone()));
    assert_eq!(vault.load_manifest(&v1_id).unwrap().label, "legacy-v1");
    assert!(matches!(
        vault.load_manifest_v2(&v1_id).unwrap_err(),
        VaultError::Unsupported(_)
    ));

    // Verify, restore, export, pin, GC, and stats all work seamlessly on v1.
    let ver = vault.verify_snapshot(&v1_id).unwrap();
    assert_eq!(ver.files_checked, 1);
    let rv1 = tmp.path().join("rv1");
    vault.restore(&v1_id, &rv1).unwrap();
    assert_eq!(fs::read(rv1.join("legacy.bin")).unwrap(), payload);

    let exp = tmp.path().join("legacy-export.pzm");
    vault.export_snapshot(&v1_id, &exp).unwrap();
    let mut reader = StreamArchiveReader::open(&exp).unwrap();
    assert_eq!(reader.extract_file_by_index(0).unwrap(), payload);

    let st1 = vault.stats().unwrap();
    assert_eq!(st1.snapshot_count, 1);
    assert_eq!(st1.latest_logical_bytes, payload.len() as u64);

    // Create a v2 snapshot on top of the v1 parent (mixed chain!).
    let src = tmp.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("legacy.bin"), &payload).unwrap();
    fs::write(src.join("new.bin"), b"added in v2").unwrap();
    let v2_id = vault.create_snapshot(&src, "v2-on-v1").unwrap();
    assert_eq!(vault.list().unwrap().len(), 2);
    vault.verify_snapshot(&v2_id).unwrap();
    let rv2 = tmp.path().join("rv2");
    vault.restore(&v2_id, &rv2).unwrap();
    assert_eq!(fs::read(rv2.join("legacy.bin")).unwrap(), payload);
    assert_eq!(fs::read(rv2.join("new.bin")).unwrap(), b"added in v2");
}

#[test]
fn corrupt_peeled_recipe_pack_fails_hard_without_partial_restore() {
    let tmp = TempDir::new("corrupt_peel");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    // Build a valid gzip file with stored DEFLATE block.
    let body = pseudo_random(0x5555, 80_000);
    let mut gz = vec![0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255];
    let mut iter = body.chunks(65535).peekable();
    while let Some(chunk) = iter.next() {
        gz.push(if iter.peek().is_none() { 1 } else { 0 });
        let len = chunk.len() as u16;
        gz.extend_from_slice(&len.to_le_bytes());
        gz.extend_from_slice(&(!len).to_le_bytes());
        gz.extend_from_slice(chunk);
    }
    gz.extend_from_slice(&prism_isa::crc32_ieee(&body).to_le_bytes());
    gz.extend_from_slice(&(body.len() as u32).to_le_bytes());
    fs::write(src.join("payload.gz"), &gz).unwrap();

    let vault = Vault::init(&vdir).unwrap();
    let (v1, s1) = vault.create_snapshot_with_stats(&src, "v1").unwrap();
    assert_eq!(s1.peeled_files, 1);

    let pack_id = vault.load_manifest_v2(&v1).unwrap().pack_id;
    let pack_path = vdir.join("packs").join(format!("{pack_id}.pzm"));
    let mut raw = fs::read(&pack_path).unwrap();
    let pos = raw.len() / 2;
    raw[pos] ^= 0xFF;
    fs::write(&pack_path, &raw).unwrap();

    let dest = tmp.path().join("dest");
    fs::create_dir_all(&dest).unwrap();
    fs::write(dest.join("keep.txt"), b"safe").unwrap();
    assert!(vault.restore(&v1, &dest).is_err());
    assert!(!dest.join("payload.gz").exists());
    assert_eq!(fs::read(dest.join("keep.txt")).unwrap(), b"safe");
}

#[test]
fn offline_export_snapshot_verifies_after_vault_deleted() {
    let tmp = TempDir::new("export_offline");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let big = pseudo_random(0x4242, 300_000);
    let small = b"hello offline export\n".to_vec();
    fs::write(src.join("big.bin"), &big).unwrap();
    fs::write(src.join("note.txt"), &small).unwrap();

    let vault = Vault::init(&vdir).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();
    let exp = tmp.path().join("standalone.pzm");
    vault.export_snapshot(&v1, &exp).unwrap();
    drop(vault);

    // Completely remove the vault directory!
    fs::remove_dir_all(&vdir).unwrap();
    assert!(!vdir.exists());

    // Export must decode and match SHA-256 offline with zero vault state.
    let mut reader = StreamArchiveReader::open(&exp).unwrap();
    assert_eq!(reader.index.files.len(), 2);
    for (idx, fe) in reader.index.files.clone().iter().enumerate() {
        let got = reader.extract_file_by_index(idx).unwrap();
        assert_eq!(sha256(&got), fe.sha256);
        match fe.path.as_str() {
            "big.bin" => assert_eq!(got, big),
            "note.txt" => assert_eq!(got, small),
            other => panic!("unexpected exported path: {other}"),
        }
    }
}

#[test]
fn mutation_during_streaming_multichunk_snapshot_is_self_consistent() {
    let tmp = TempDir::new("stream_mutate");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let a = pseudo_random(0x1111, 200_000);
    let b = pseudo_random(0x2222, 200_000);
    fs::write(src.join("aaa.bin"), &a).unwrap();
    for i in 0..400 {
        fs::write(src.join(format!("filler-{i:04}.bin")), b"filler-data-1234567890").unwrap();
    }

    let vault = Vault::init(&vdir).unwrap();
    let base_src = tmp.path().join("base");
    fs::create_dir_all(&base_src).unwrap();
    fs::write(base_src.join("keep.txt"), b"ok").unwrap();
    let v0 = vault.create_snapshot(&base_src, "v0").unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let stop_m = stop.clone();
    let target = src.join("aaa.bin");
    let (ca, cb) = (a.clone(), b.clone());
    let mutator = std::thread::spawn(move || {
        let mut flip = false;
        while !stop_m.load(Ordering::SeqCst) {
            flip = !flip;
            let _ = fs::write(&target, if flip { &cb } else { &ca });
        }
    });

    let res = vault.create_snapshot(&src, "raced");
    stop.store(true, Ordering::SeqCst);
    mutator.join().unwrap();

    match res {
        Err(_) => assert_eq!(vault.head().unwrap(), Some(v0)),
        Ok(id) => {
            vault.verify_snapshot(&id).unwrap();
            let dest = tmp.path().join("r");
            vault.restore(&id, &dest).unwrap();
            let m = vault.load_manifest_v2(&id).unwrap();
            let ent = m.entries.iter().find(|e| e.path == "aaa.bin").unwrap();
            assert_eq!(
                hex_sha256(&sha256(&fs::read(dest.join("aaa.bin")).unwrap())),
                ent.sha256
            );
        }
    }
}
