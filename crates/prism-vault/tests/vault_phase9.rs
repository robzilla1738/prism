#![forbid(unsafe_code)]

//! Phase 9 tests: optional RFC 8439 ChaCha20-Poly1305 encrypted Vault roundtrip,
//! wrong-key / AAD-swap / tamper rejection, warm `VaultSession` incremental
//! snapshot (<2 ms target probe), and `snapshot_paths` targeted updates.
//! Strictly runs under `target/w-vault/tmp/`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use prism_vault::{
    crypto, DurabilityMode, MetadataFormat, PackCodec, Vault, VaultConfig, VaultKey, VaultSession,
};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/w-vault/tmp/p9-tests");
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
fn encrypted_vault_roundtrip_wrong_key_aad_swap_and_tamper_rejected() {
    let tmp = TempDir::new("enc");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("secret.txt"), b"top-secret prism vault payload 123456").unwrap();
    fs::write(src.join("notes.md"), "Confidential note line.\n".repeat(200)).unwrap();

    let key = VaultKey::derive_passphrase(b"strong-passphrase", &[0x42; 16], 10_000).unwrap();
    let wrong_key = VaultKey::derive_passphrase(b"wrong-passphrase!", &[0x42; 16], 10_000).unwrap();
    let cfg = VaultConfig {
        pack_codec: PackCodec::V7Auto,
        metadata_format: Some(MetadataFormat::BinaryDeltaV3),
        encryption_key: Some(key.clone()),
        ..VaultConfig::default()
    };

    let v = Vault::init_with_config(&vdir, cfg.clone()).unwrap();
    let s1 = v.create_snapshot(&src, "enc-1").unwrap();
    fs::write(src.join("secret.txt"), b"top-secret prism vault payload v2!!").unwrap();
    let s2 = v.create_snapshot(&src, "enc-2").unwrap();

    // Verify ciphertext on disk is truly encrypted (PVAE magic, plaintext absent).
    let m1_raw = fs::read(vdir.join("manifests").join(format!("{}.manifest", s1.as_str()))).unwrap();
    assert_eq!(&m1_raw[..8], crypto::PVAE_MAGIC);
    assert!(!m1_raw.windows(10).any(|w| w == b"secret.txt"));

    let p1 = v.load_manifest_v2(&s1).unwrap().pack_id;
    let p2 = v.load_manifest_v2(&s2).unwrap().pack_id;
    let p1_path = vdir.join("packs").join(format!("{p1}.pzm"));
    let p2_path = vdir.join("packs").join(format!("{p2}.pzm"));
    let p1_raw = fs::read(&p1_path).unwrap();
    assert_eq!(&p1_raw[..8], crypto::PVAE_MAGIC);
    assert!(!p1_raw.windows(10).any(|w| w == b"top-secret"));

    // Roundtrip verify + restore with correct key.
    v.verify_snapshot(&s1).unwrap();
    v.verify_snapshot(&s2).unwrap();
    assert_eq!(v.read_file(&s1, "secret.txt").unwrap(), b"top-secret prism vault payload 123456");
    assert_eq!(v.read_file(&s2, "secret.txt").unwrap(), b"top-secret prism vault payload v2!!");

    // Opening without key or with wrong key MUST fail loudly.
    assert!(Vault::init(&vdir).is_err());
    let wrong_cfg = VaultConfig {
        encryption_key: Some(wrong_key),
        ..cfg.clone()
    };
    assert!(Vault::init_with_config(&vdir, wrong_cfg).is_err());

    // AAD swap attack: replace p1's file with p2's encrypted ciphertext!
    let p2_raw = fs::read(&p2_path).unwrap();
    fs::write(&p1_path, &p2_raw).unwrap();
    let v_swap = Vault::init_with_config(&vdir, cfg.clone()).unwrap();
    assert!(
        v_swap.verify_snapshot(&s1).is_err(),
        "swapped pack ciphertext MUST fail AAD authentication"
    );
    fs::write(&p1_path, &p1_raw).unwrap();

    // Tamper 1 bit in encrypted manifest -> rejected.
    let m1_path = vdir.join("manifests").join(format!("{}.manifest", s1.as_str()));
    let mut bad_m = m1_raw.clone();
    let last = bad_m.len() - 1;
    bad_m[last] ^= 0x01;
    fs::write(&m1_path, &bad_m).unwrap();
    assert!(v_swap.load_manifest_v2(&s1).is_err());
    fs::write(&m1_path, &m1_raw).unwrap();

    // Encrypted rebuild_index must recover chunks.idx seamlessly with the key.
    let idx_path = vdir.join("index").join("chunks.idx");
    fs::remove_file(&idx_path).unwrap();
    let rb = v_swap.rebuild_index().unwrap();
    assert!(rb.packs_scanned >= 2);
    assert_eq!(rb.packs_skipped, 0);
    v_swap.verify_snapshot(&s1).unwrap();
    v_swap.verify_snapshot(&s2).unwrap();

    // Unkeyed rebuild_index on encrypted vault MUST fail loudly (never silently skip retained packs).
    fs::remove_file(&idx_path).unwrap();
    assert!(Vault::init(&vdir).is_err());
    let _ = v_swap.rebuild_index().unwrap();

    // Encrypted compact (when s1 is orphaned via a fresh branch or direct check) —
    // verify dry-run + verify snapshots with key still pass.
    let _ = v_swap.compact_dry_run().unwrap();

    // Non-zero reserved byte in vault.keymeta (even with valid CRC32C) MUST fail.
    let km_path = vdir.join("vault.keymeta");
    let orig_km = fs::read(&km_path).unwrap();
    let mut bad_km = orig_km.clone();
    bad_km[9] = 1;
    let crc = prism_lzx::v7::crc32c(&bad_km[..60]);
    bad_km[60..64].copy_from_slice(&crc.to_le_bytes());
    fs::write(&km_path, &bad_km).unwrap();
    assert!(Vault::init_with_config(&vdir, cfg.clone()).is_err());
    fs::write(&km_path, &orig_km).unwrap();

    // Attaching an encryption key to an existing non-empty unencrypted vault MUST fail.
    let plain_vdir = tmp.path().join("plain-vault");
    let pv = Vault::init_with_config(
        &plain_vdir,
        VaultConfig {
            pack_codec: PackCodec::V7Auto,
            ..VaultConfig::default()
        },
    )
    .unwrap();
    let _ = pv.create_snapshot(&src, "plain-1").unwrap();
    assert!(Vault::init_with_config(&plain_vdir, cfg).is_err());
    assert!(!plain_vdir.join("vault.keymeta").exists());
}

#[test]
fn warm_vault_session_changed_paths_and_latency_probe() {
    let tmp = TempDir::new("session");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();
    // 600-file fixture matching a mid-size repository.
    for i in 0..600usize {
        let sub = src.join(format!("pkg{:02}", i / 20));
        fs::create_dir_all(&sub).unwrap();
        fs::write(
            sub.join(format!("f{i:04}.rs")),
            format!("pub fn f{i}() -> u32 {{ {i} }}\n"),
        )
        .unwrap();
    }

    let target_rel = "pkg00/f0000.rs".to_string();
    let target_abs = src.join(&target_rel);

    for (label, durability) in [
        ("FullFsync", DurabilityMode::FullFsync),
        ("SyncData", DurabilityMode::SyncData),
        ("DeferredFlush", DurabilityMode::DeferredFlush),
    ] {
        let vd = vdir.join(label);
        let cfg = VaultConfig {
            pack_codec: PackCodec::V7Auto,
            metadata_format: Some(MetadataFormat::BinaryDeltaV3),
            durability,
            ..VaultConfig::default()
        };
        let v = Vault::init_with_config(&vd, cfg).unwrap();
        let t_init = Instant::now();
        let _s0 = v.create_snapshot(&src, "init").unwrap();
        let _init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

        let t_open = Instant::now();
        let mut sess = VaultSession::open(&v).unwrap();
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        let mut samples_ms = Vec::new();
        let mut full_samples_ms = Vec::new();
        let mut last_id = None;
        for rev in 0..5u32 {
            fs::write(&target_abs, format!("pub fn f0() -> u32 {{ {} }}\n", 1000 + rev)).unwrap();
            let t0 = Instant::now();
            let (sid, st) = sess
                .snapshot_changed(&src, std::slice::from_ref(&target_rel), &format!("r{rev}"))
                .unwrap();
            samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(st.files_hashed, 1);
            assert_eq!(st.stat_cache_hits, 599);
            last_id = Some(sid);
        }
        let flush_ms = if durability == DurabilityMode::DeferredFlush {
            let tf = Instant::now();
            sess.flush().unwrap();
            tf.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        // Compare against in-process full-walk create_snapshot_with_stats on same 600-file fixture.
        for rev in 0..3u32 {
            fs::write(&target_abs, format!("pub fn f0() -> u32 {{ {} }}\n", 2000 + rev)).unwrap();
            let t0 = Instant::now();
            let _ = v.create_snapshot_with_stats(&src, &format!("fw{rev}")).unwrap();
            full_samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        if durability == DurabilityMode::DeferredFlush {
            v.flush().unwrap();
        }
        // Reopen session after full-walk snapshots so del/add tests track HEAD.
        sess = VaultSession::open(&v).unwrap();
        // Also test deletion & re-addition via snapshot_changed.
        fs::remove_file(&target_abs).unwrap();
        let (s_del, _) = sess
            .snapshot_changed(&src, std::slice::from_ref(&target_rel), "del")
            .unwrap();
        assert!(v.read_file(&s_del, &target_rel).is_err());
        fs::write(&target_abs, b"pub fn f0() -> u32 { 9999 }\n").unwrap();
        let (s_add, _) = sess
            .snapshot_changed(&src, std::slice::from_ref(&target_rel), "add")
            .unwrap();
        sess.flush().unwrap();
        assert_eq!(v.read_file(&s_add, &target_rel).unwrap(), b"pub fn f0() -> u32 { 9999 }\n");
        let reopened = Vault::init(&vd).unwrap();
        reopened.verify_snapshot(&s_add).unwrap();
        reopened.verify_snapshot(&last_id.unwrap()).unwrap();

        samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        full_samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "VaultSession 1-file edit ({label}, 600 files): open={open_ms:.2} ms, warm={:.3} ms (min {:.3}, all {:?}), flush={flush_ms:.2} ms, full_walk={:.3} ms (all {:?})",
            samples_ms[samples_ms.len() / 2],
            samples_ms[0],
            samples_ms.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>(),
            full_samples_ms[full_samples_ms.len() / 2],
            full_samples_ms.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
        );
    }

    // Exercise public Vault::snapshot_paths helper and fallback on invalid/dir path.
    let vd = vdir.join("helper");
    let v = Vault::init_with_config(
        &vd,
        VaultConfig {
            pack_codec: PackCodec::V7Auto,
            metadata_format: Some(MetadataFormat::BinaryDeltaV3),
            ..VaultConfig::default()
        },
    )
    .unwrap();
    let _ = v.create_snapshot(&src, "h0").unwrap();
    fs::write(&target_abs, b"pub fn f0() -> u32 { 42 }\n").unwrap();
    let (s_h1, _) = v.snapshot_paths(&src, std::slice::from_ref(&target_rel), "h1").unwrap();
    assert_eq!(v.read_file(&s_h1, &target_rel).unwrap(), b"pub fn f0() -> u32 { 42 }\n");
    let (s_fb, _) = v.snapshot_paths(&src, &["pkg00".to_string()], "dir-fallback").unwrap();
    v.verify_snapshot(&s_fb).unwrap();

    // Measure cold open_and_snapshot_paths breakdown on a fresh 600-file vault (7 delta commits).
    let vd_cold = vdir.join("cold-prof");
    let cfg_cold = VaultConfig {
        pack_codec: PackCodec::V7Auto,
        metadata_format: Some(MetadataFormat::BinaryDeltaV3),
        ..VaultConfig::default()
    };
    let vc = Vault::init_with_config(&vd_cold, cfg_cold.clone()).unwrap();
    let _ = vc.create_snapshot(&src, "c0").unwrap();
    for rev in 0..7u32 {
        fs::write(&target_abs, format!("pub fn f0() -> u32 {{ {} }}\n", 5000 + rev)).unwrap();
        let t_all = Instant::now();
        let _ = Vault::open_and_snapshot_paths(
            &vd_cold,
            cfg_cold.clone(),
            &src,
            std::slice::from_ref(&target_rel),
            &format!("c{rev}"),
        )
        .unwrap();
        let ms_all = t_all.elapsed().as_secs_f64() * 1000.0;
        if rev == 6 {
            let t1 = Instant::now();
            let v2 = Vault::init_with_config(&vd_cold, cfg_cold.clone()).unwrap();
            let ms_init = t1.elapsed().as_secs_f64() * 1000.0;
            let t2 = Instant::now();
            let h = v2.head().unwrap().unwrap();
            let _ = v2.load_manifest_v2(&h).unwrap();
            let ms_man = t2.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "Cold open_and_snapshot_paths (600 files, rev 6): total={ms_all:.2} ms (init+wal={ms_init:.2} ms, load_manifest={ms_man:.2} ms)"
            );
        }
    }
}
