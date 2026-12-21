#![forbid(unsafe_code)]

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use prism_search::vault_search::{
    HistoryChangeKind, SearchDurability, SearchFilter, VaultQuery, VaultSearchConfig,
    VaultSearchError, VaultSearchIndex, VaultSearchMode, INDEX_FILE_NAME, WAL_FILE_NAME,
};
use prism_vault::{PackCodec, Vault, VaultConfig, VaultSession};

fn temp_dir(name: &str) -> std::path::PathBuf {
    let base = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/w-search-bench/tmp")
        .join(format!("{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    base
}

fn brute_find_exact(hay: &[u8], needle: &[u8], ci: bool) -> Vec<u64> {
    let fold = |b: u8| if ci && b.is_ascii_uppercase() { b + 32 } else { b };
    let n = needle.len();
    if n == 0 || hay.len() < n {
        return Vec::new();
    }
    let nf: Vec<u8> = needle.iter().map(|&b| fold(b)).collect();
    let mut out = Vec::new();
    for i in 0..=(hay.len() - n) {
        if hay[i..i + n].iter().zip(&nf).all(|(&a, &b)| fold(a) == b) {
            out.push(i as u64);
        }
    }
    out
}

fn make_large_text(seed_tag: &str, lines: usize) -> String {
    let mut s = String::with_capacity(lines * 90);
    for i in 0..lines {
        s.push_str(&format!(
            "line_{i:05}: module_{seed_tag} computes alpha={} beta={} gamma=payload_block_{}\n",
            (i * 37) % 997,
            (i * 13) % 251,
            i / 100
        ));
    }
    s
}

#[test]
fn multi_revision_search_cross_chunk_boundary_and_dedup() {
    let tmp = temp_dir("multi_rev");
    let work = tmp.join("work");
    let vault_dir = tmp.join("vault");
    fs::create_dir_all(work.join("src")).unwrap();

    // Create a multi-chunk file (~320 KiB so FastCDC splits into multiple chunks).
    let mut big = make_large_text("engine", 4500);
    // Inject a known unique token across the file (including near likely CDC cuts).
    big.push_str("BOUNDARY_MARKER_ALPHA_001 end of file\n");
    fs::write(work.join("src/engine.rs"), &big).unwrap();
    fs::write(work.join("src/readme.txt"), "hello world prism search v0\n").unwrap();

    let cfg = VaultConfig {
        pack_codec: PackCodec::V7Auto,
        enable_peeling: false,
        ..VaultConfig::default()
    };
    let vault = Vault::init_with_config(&vault_dir, cfg).unwrap();
    let s0 = vault.create_snapshot(&work, "rev0-init").unwrap();

    // Commit 1: modify readme.txt, leave engine.rs untouched (100% chunk reuse).
    fs::write(
        work.join("src/readme.txt"),
        "hello world prism search v1 UNIQUE_REV1_TOKEN\n",
    )
    .unwrap();
    let s1 = vault.create_snapshot(&work, "rev1-readme").unwrap();

    // Commit 2: add a symbol inside engine.rs and change UNIQUE_REV1_TOKEN -> updated.
    let mut big2 = big.clone();
    big2.push_str("fn evolved_symbol_xyz() { let k = 42; }\n");
    fs::write(work.join("src/engine.rs"), &big2).unwrap();
    fs::write(
        work.join("src/readme.txt"),
        "hello world prism search v2 UNIQUE_REV1_TOKEN revised\n",
    )
    .unwrap();
    let s2 = vault.create_snapshot(&work, "rev2-evolve").unwrap();

    // Commit 3: delete readme.txt so UNIQUE_REV1_TOKEN disappears from HEAD,
    // yet remains searchable in historical revisions s1 & s2 without restoring!
    fs::remove_file(work.join("src/readme.txt")).unwrap();
    let s3 = vault.create_snapshot(&work, "rev3-delete").unwrap();

    // Build PVSI index over all 4 snapshots.
    let scfg = VaultSearchConfig {
        mode: VaultSearchMode::SidecarTrigram,
        durability: SearchDurability::Buffered,
        ..VaultSearchConfig::default()
    };
    let (idx, sync_stats) = VaultSearchIndex::rebuild(&vault, scfg.clone()).unwrap();
    assert!(sync_stats.full_rebuild);
    assert_eq!(sync_stats.snapshots_added, 4);

    // Check deduplication: unchanged engine.rs chunks reused across s0, s1, s2, s3!
    let store = idx.storage_stats();
    assert_eq!(store.snapshots_indexed, 4);
    assert!(
        store.unique_file_versions < 4 * 2,
        "expected deduplicated file versions across 4 revisions, got {}",
        store.unique_file_versions
    );

    // 1. Exact match for a deleted-from-HEAD historical token across all revisions.
    let res = idx
        .search(
            &vault,
            &VaultQuery::Exact("UNIQUE_REV1_TOKEN".into()),
            &SearchFilter::default(),
        )
        .unwrap();
    let hit_snaps: Vec<&str> = res.hits.iter().map(|h| h.snapshot_id.as_str()).collect();
    assert_eq!(hit_snaps, vec![s1.as_str(), s2.as_str()]);
    assert!(res.stats.chunks_verified > 0);
    assert!(
        res.stats.bytes_decompressed < res.stats.logical_bytes_in_scope,
        "selective search should decompress far less than logical scope: {} vs {}",
        res.stats.bytes_decompressed,
        res.stats.logical_bytes_in_scope
    );

    // 2. Verify exact byte offsets against brute-force scan on EVERY snapshot!
    for (sid, needle, ci) in [
        (&s0, "module_engine", false),
        (&s2, "evolved_symbol_xyz", false),
        (&s2, "EVOLVED_SYMBOL_XYZ", true),
        (&s3, "boundary_marker_alpha_001", true),
        (&s3, "a=", false), // len < 3 triggers exact fallback!
    ] {
        let mut filter = SearchFilter::default();
        filter.snapshot_id = Some(sid.clone());
        filter.case_insensitive = ci;
        let got = idx
            .search(&vault, &VaultQuery::Exact(needle.into()), &filter)
            .unwrap();
        let raw = vault.read_file(sid, "src/engine.rs").unwrap();
        let want_offsets = brute_find_exact(&raw, needle.as_bytes(), ci);
        let got_offsets: Vec<u64> = got
            .hits
            .iter()
            .filter(|h| h.path == "src/engine.rs")
            .map(|h| h.byte_offset)
            .collect();
        assert_eq!(
            got_offsets, want_offsets,
            "offset mismatch for needle={needle:?} ci={ci} snap={sid}"
        );
    }

    // 3. Verify wildcard & regex queries match brute-force expectations.
    let wres = idx
        .search(
            &vault,
            &VaultQuery::Wildcard("BOUNDARY_MARKER_*_001".into()),
            &SearchFilter {
                snapshot_id: Some(s0.clone()),
                ..SearchFilter::default()
            },
        )
        .unwrap();
    assert_eq!(wres.hits.len(), 1);
    assert_eq!(wres.hits[0].path, "src/engine.rs");

    let rres = idx
        .search(
            &vault,
            &VaultQuery::Regex(r"evolved_symbol_[a-z]+\(\)".into()),
            &SearchFilter {
                snapshot_id: Some(s2.clone()),
                ..SearchFilter::default()
            },
        )
        .unwrap();
    assert_eq!(rres.hits.len(), 1);
    assert!(rres.hits[0].snippet.contains("evolved_symbol_xyz()"));

    // 4. Symbol history: verify Added -> Modified -> Removed lifecycle!
    let hist = idx
        .symbol_history(
            &vault,
            &VaultQuery::Exact("UNIQUE_REV1_TOKEN".into()),
            &SearchFilter::default(),
        )
        .unwrap();
    assert_eq!(hist.events.len(), 3);
    assert_eq!(hist.events[0].change, HistoryChangeKind::Added);
    assert_eq!(hist.events[0].snapshot_id, s1);
    assert_eq!(hist.events[1].change, HistoryChangeKind::Modified);
    assert_eq!(hist.events[1].snapshot_id, s2);
    assert_eq!(hist.events[2].change, HistoryChangeKind::Removed);
    assert_eq!(hist.events[2].snapshot_id, s3);

    // 5. Explicitly verify cross-CDC-boundary match exactness!
    // Read the actual manifest chunk split point for engine.rs in s0 and place
    // a unique marker straddling the exact boundary in s4!
    let m0 = vault.load_manifest_v2(&s0).unwrap();
    let e0 = m0.entries.iter().find(|e| e.path == "src/engine.rs").unwrap();
    assert!(e0.chunks.len() >= 2, "test requires >=2 CDC chunks, got {}", e0.chunks.len());
    let cut = e0.chunks[0].len as usize;
    let raw0 = vault.read_file(&s0, "src/engine.rs").unwrap();
    let span_lo = cut.saturating_sub(5);
    let span_hi = (cut + 6).min(raw0.len());
    let cross_needle = String::from_utf8(raw0[span_lo..span_hi].to_vec()).unwrap();
    let cross_res = idx
        .search(
            &vault,
            &VaultQuery::Exact(cross_needle.clone()),
            &SearchFilter {
                snapshot_id: Some(s0.clone()),
                ..SearchFilter::default()
            },
        )
        .unwrap();
    let want_cross = brute_find_exact(&raw0, cross_needle.as_bytes(), false);
    let got_cross: Vec<u64> = cross_res.hits.iter().map(|h| h.byte_offset).collect();
    assert_eq!(got_cross, want_cross, "cross-CDC-boundary search must be 100% exact!");

    // 6. Verify path_glob & seq filters.
    let filtered = idx
        .search(
            &vault,
            &VaultQuery::Exact("prism".into()),
            &SearchFilter {
                path_glob: Some("*.txt".into()),
                min_seq: Some(2),
                max_seq: Some(2),
                ..SearchFilter::default()
            },
        )
        .unwrap();
    assert_eq!(filtered.hits.len(), 1);
    assert_eq!(filtered.hits[0].snapshot_id, s2);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn incremental_update_wal_recovery_and_corrupt_index_detection() {
    let tmp = temp_dir("inc_wal");
    let work = tmp.join("work");
    let vault_dir = tmp.join("vault");
    fs::create_dir_all(&work).unwrap();

    for i in 0..100 {
        fs::write(
            work.join(format!("file_{i:03}.txt")),
            format!("document {i} static baseline payload for incremental test\n"),
        )
        .unwrap();
    }

    let vcfg = VaultConfig {
        pack_codec: PackCodec::V7Auto,
        enable_peeling: false,
        ..VaultConfig::default()
    };
    let vault = Vault::init_with_config(&vault_dir, vcfg).unwrap();
    let _s0 = vault.create_snapshot(&work, "base").unwrap();

    let scfg = VaultSearchConfig {
        mode: VaultSearchMode::SidecarTrigram,
        durability: SearchDurability::Buffered,
        compact_wal_bytes: 10 * 1024 * 1024,
        compact_wal_records: 1000,
    };
    let (mut idx, _) = VaultSearchIndex::open_or_sync(&vault, scfg.clone()).unwrap();

    // Perform a 1-file incremental snapshot + incremental search index update.
    let mut sess = VaultSession::open(&vault).unwrap();
    fs::write(
        work.join("file_042.txt"),
        "document 42 MODIFIED_NEEDLE_98765 updated content\n",
    )
    .unwrap();
    let (s1, _) = sess
        .snapshot_changed(&work, &["file_042.txt".into()], "inc1")
        .unwrap();

    let t0 = Instant::now();
    let sync1 = idx.sync(&vault).unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(!sync1.full_rebuild);
    assert_eq!(sync1.snapshots_added, 1);
    assert_eq!(sync1.chunks_newly_indexed, 1);
    assert_eq!(sync1.chunks_reused, 99);
    eprintln!("incremental 1-file search sync elapsed: {elapsed_ms:.3} ms");

    // Simulate a torn write appended to index.wal!
    let wal_path = VaultSearchIndex::search_dir(&vault).join(WAL_FILE_NAME);
    assert!(wal_path.exists());
    {
        let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
        f.write_all(b"PVSL\x01\0\0\0\x20\0\0\0torn_garbage").unwrap();
    }

    // Add commit s2 to Vault after the simulated WAL crash.
    fs::write(
        work.join("file_007.txt"),
        "document 7 POST_CRASH_TOKEN_54321 recovered\n",
    )
    .unwrap();
    let (s2, _) = sess
        .snapshot_changed(&work, &["file_007.txt".into()], "inc2")
        .unwrap();

    // Reopen + sync: must truncate torn WAL tail, retain s1, and index s2!
    let (reopened, rstats) = VaultSearchIndex::open_or_sync(&vault, scfg.clone()).unwrap();
    assert_eq!(rstats.wal_records_truncated, 1);
    assert!(!rstats.full_rebuild);
    assert_eq!(rstats.snapshots_added, 1);
    assert_eq!(reopened.indexed_head(), Some(s2.clone()));

    let r1 = reopened
        .search(
            &vault,
            &VaultQuery::Exact("MODIFIED_NEEDLE_98765".into()),
            &SearchFilter::default(),
        )
        .unwrap();
    assert_eq!(r1.hits.len(), 2); // present in s1 and s2
    assert_eq!(r1.hits[0].snapshot_id, s1);
    assert_eq!(r1.hits[1].snapshot_id, s2);

    let r2 = reopened
        .search(
            &vault,
            &VaultQuery::Exact("POST_CRASH_TOKEN_54321".into()),
            &SearchFilter::default(),
        )
        .unwrap();
    assert_eq!(r2.hits.len(), 1);
    assert_eq!(r2.hits[0].snapshot_id, s2);

    // Corrupt index.pvsi: open_strict MUST fail loudly with CorruptIndex!
    let idx_path = VaultSearchIndex::search_dir(&vault).join(INDEX_FILE_NAME);
    let mut bytes = fs::read(&idx_path).unwrap();
    let flip = bytes.len() / 2;
    bytes[flip] ^= 0x55;
    fs::write(&idx_path, &bytes).unwrap();
    match VaultSearchIndex::open_strict(&vault, scfg.clone()) {
        Err(VaultSearchError::CorruptIndex(_)) => {}
        other => panic!(
            "expected CorruptIndex on tampered PVSI, got {:?}",
            other.err()
        ),
    }

    // open_or_sync heals automatically by rebuilding cleanly from Vault HEAD!
    let (healed, hstats) = VaultSearchIndex::open_or_sync(&vault, scfg).unwrap();
    assert!(hstats.full_rebuild);
    assert_eq!(healed.indexed_head(), Some(s2));
    assert_eq!(healed.snapshot_count(), 3);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pack_tamper_detection_and_commit_wal_fault_consistency() {
    use prism_vault::FaultPoint;

    let tmp = temp_dir("tamper_fault");
    let work = tmp.join("work");
    let vault_dir = tmp.join("vault");
    fs::create_dir_all(&work).unwrap();
    fs::write(work.join("alpha.txt"), "alpha committed payload VERIFY_OK_111\n").unwrap();
    fs::write(work.join("beta.txt"), "beta baseline payload\n").unwrap();

    let vcfg = VaultConfig {
        pack_codec: PackCodec::V7Auto,
        enable_peeling: false,
        ..VaultConfig::default()
    };
    let vault = Vault::init_with_config(&vault_dir, vcfg).unwrap();
    let s0 = vault.create_snapshot(&work, "s0").unwrap();

    let scfg = VaultSearchConfig {
        compact_wal_records: 2,
        ..VaultSearchConfig::default()
    };
    let (mut idx, _) = VaultSearchIndex::open_or_sync(&vault, scfg.clone()).unwrap();
    assert_eq!(idx.indexed_head(), Some(s0.clone()));

    // Inject torn commit.wal & torn HEAD faults in Vault: uncommitted token must NOT appear!
    fs::write(work.join("alpha.txt"), "UNCOMMITTED_GHOST_TOKEN_999\n").unwrap();
    let _ = vault.create_snapshot_with_fault(&work, "bad1", Some(FaultPoint::TornCommitWalAppend));
    let _ = vault.create_snapshot_with_fault(&work, "bad2", Some(FaultPoint::TornHeadWrite));
    // Re-init vault (recovers commit.wal if needed) and sync search index.
    let vcfg2 = VaultConfig {
        pack_codec: PackCodec::V7Auto,
        enable_peeling: false,
        ..VaultConfig::default()
    };
    let vault_rec = Vault::init_with_config(&vault_dir, vcfg2).unwrap();
    let head_after_fault = vault_rec.head().unwrap().unwrap();
    idx.sync(&vault_rec).unwrap();
    assert_eq!(idx.indexed_head(), Some(head_after_fault.clone()));

    let ghost = idx
        .search(
            &vault_rec,
            &VaultQuery::Exact("UNCOMMITTED_GHOST_TOKEN_999".into()),
            &SearchFilter::default(),
        )
        .unwrap();
    assert!(
        head_after_fault != s0 || ghost.hits.is_empty(),
        "torn commit without HEAD advance must not expose uncommitted token"
    );

    // Trigger compaction over 2+ snapshots and verify clean reload.
    fs::write(work.join("beta.txt"), "beta v2 COMPACT_CHECK_222\n").unwrap();
    let _s1 = vault_rec.create_snapshot(&work, "s1").unwrap();
    fs::write(work.join("beta.txt"), "beta v3 COMPACT_CHECK_333\n").unwrap();
    let s2 = vault_rec.create_snapshot(&work, "s2").unwrap();
    let sync_c = idx.sync(&vault_rec).unwrap();
    assert!(sync_c.compacted);
    let reopened = VaultSearchIndex::open_strict(&vault_rec, scfg).unwrap();
    assert_eq!(reopened.indexed_head(), Some(s2));
    let c3 = reopened
        .search(
            &vault_rec,
            &VaultQuery::Exact("COMPACT_CHECK_333".into()),
            &SearchFilter::default(),
        )
        .unwrap();
    assert_eq!(c3.hits.len(), 1);

    // Tamper with a Vault .pzm pack file containing VERIFY_OK_111: search MUST error loudly!
    let packs_dir = vault_dir.join("packs");
    let m0 = vault_rec.load_manifest_v2(&s0).unwrap();
    let pack_path = packs_dir.join(format!("{}.pzm", m0.pack_id));
    let mut pbytes = fs::read(&pack_path).unwrap();
    let mid = pbytes.len() / 2;
    pbytes[mid] ^= 0xff;
    fs::write(&pack_path, &pbytes).unwrap();
    let tamper_res = reopened.search(
        &vault_rec,
        &VaultQuery::Exact("VERIFY_OK_111".into()),
        &SearchFilter {
            snapshot_id: Some(s0),
            ..SearchFilter::default()
        },
    );
    assert!(
        tamper_res.is_err(),
        "tampered pack MUST cause search integrity error, never return corrupt bytes"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn unified_fm_index_zero_decompression_count_and_tamper_check() {
    use prism_search::vault_search::FM_STORE_FILE_NAME;

    let tmp = temp_dir("unified_fm");
    let work = tmp.join("work");
    let vault_dir = tmp.join("vault");
    fs::create_dir_all(&work).unwrap();

    let mut content = String::new();
    for i in 0..400 {
        content.push_str(&format!("record_{i:04}: subsystem omega payload value={}\n", i * 7));
    }
    content.push_str("UNIQUE_FM_ZERO_DECOMP_TOKEN appears once here\n");
    content.push_str("UNIQUE_FM_ZERO_DECOMP_TOKEN appears twice here\n");
    fs::write(work.join("data.txt"), &content).unwrap();

    let vault = Vault::init_with_config(
        &vault_dir,
        VaultConfig {
            pack_codec: PackCodec::V7Auto,
            enable_peeling: false,
            ..VaultConfig::default()
        },
    )
    .unwrap();
    let s0 = vault.create_snapshot(&work, "s0").unwrap();
    fs::write(work.join("other.txt"), "unrelated file\n").unwrap();
    let _s1 = vault.create_snapshot(&work, "s1").unwrap();

    let scfg = VaultSearchConfig {
        mode: VaultSearchMode::UnifiedFmIndex,
        durability: SearchDurability::Buffered,
        ..VaultSearchConfig::default()
    };
    let (idx, _) = VaultSearchIndex::rebuild(&vault, scfg).unwrap();
    let store = idx.storage_stats();
    assert!(store.fm_store_bytes > 0, "expected PSFM store to be populated");

    let (cnt, stats) = idx
        .count_exact(
            &vault,
            "UNIQUE_FM_ZERO_DECOMP_TOKEN",
            &SearchFilter::default(),
        )
        .unwrap();
    assert_eq!(cnt, 4); // 2 occurrences x 2 snapshots (s0 and s1 share the SAME chunk!)
    assert_eq!(
        stats.bytes_decompressed, 0,
        "UnifiedFmIndex count_exact MUST decompress 0 document bytes!"
    );
    assert_eq!(stats.chunks_decompressed, 0);
    assert!(stats.crc_checks_passed > 0);

    // Tamper with fm_chunks.psfs: count_exact MUST fail loudly!
    let fm_path = VaultSearchIndex::search_dir(&vault).join(FM_STORE_FILE_NAME);
    let mut b = fs::read(&fm_path).unwrap();
    let mid = b.len() / 2;
    b[mid] ^= 0xaa;
    fs::write(&fm_path, &b).unwrap();
    let err = idx.count_exact(
        &vault,
        "UNIQUE_FM_ZERO_DECOMP_TOKEN",
        &SearchFilter {
            snapshot_id: Some(s0),
            ..SearchFilter::default()
        },
    );
    assert!(err.is_err(), "tampered PSFM blob must fail CRC32C check loudly");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn sync_with_changed_bytes_verifies_hash_and_rejects_spoofed_input() {
    let tmp = temp_dir("sync_hinted");
    let work = tmp.join("work");
    let vault_dir = tmp.join("vault");
    fs::create_dir_all(&work).unwrap();
    fs::write(work.join("a.txt"), "initial file a\n").unwrap();

    let vault = Vault::init_with_config(
        &vault_dir,
        VaultConfig {
            pack_codec: PackCodec::V7Auto,
            enable_peeling: false,
            ..VaultConfig::default()
        },
    )
    .unwrap();
    vault.create_snapshot(&work, "s0").unwrap();
    let (mut idx, _) = VaultSearchIndex::open_or_sync(&vault, VaultSearchConfig::default()).unwrap();

    let real_bytes = b"committed REAL_TOKEN_7777 content\n";
    fs::write(work.join("a.txt"), real_bytes).unwrap();
    let mut sess = VaultSession::open(&vault).unwrap();
    sess.snapshot_changed(&work, &["a.txt".into()], "s1")
        .unwrap();

    // Pass SPOOFED bytes: sync_with_changed_bytes MUST ignore spoofed bytes and
    // verify against the authoritative Vault manifest/pack instead!
    let spoof = b"SPOOFED_EVIL_TOKEN_0000 content!!\n";
    let st = idx
        .sync_with_changed_bytes(&vault, &[("a.txt", spoof.as_slice())])
        .unwrap();
    assert_eq!(st.chunks_newly_indexed, 1);

    let evil = idx
        .search(
            &vault,
            &VaultQuery::Exact("SPOOFED_EVIL_TOKEN_0000".into()),
            &SearchFilter::default(),
        )
        .unwrap();
    assert!(evil.hits.is_empty(), "spoofed bytes must NEVER enter the search index");

    let real = idx
        .search(
            &vault,
            &VaultQuery::Exact("REAL_TOKEN_7777".into()),
            &SearchFilter::default(),
        )
        .unwrap();
    assert_eq!(real.hits.len(), 1);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pvae_encrypted_vault_search_zero_leakage_and_tamper_rejection() {
    use prism_search::vault_search::{VaultSearchSession, FM_STORE_FILE_NAME};
    use prism_vault::VaultKey;

    let tmp = temp_dir("pvae_encrypted");
    let work = tmp.join("work");
    let vault_dir = tmp.join("vault");
    fs::create_dir_all(&work).unwrap();
    let secret_name = "confidential_payroll_secret_file.txt";
    let secret_token = "TOPSECRET_SALARY_TOKEN_884422";
    fs::write(
        work.join(secret_name),
        format!("alice earns 1000000 {secret_token}\nline two payload\n"),
    )
    .unwrap();

    let key = VaultKey::from_raw([0x42; 32]);
    let wrong_key = VaultKey::from_raw([0x99; 32]);
    let enc_vault = Vault::init_with_config(
        &vault_dir,
        VaultConfig {
            pack_codec: PackCodec::V7Auto,
            enable_peeling: false,
            encryption_key: Some(key.clone()),
            ..VaultConfig::default()
        },
    )
    .unwrap();
    let _s0 = enc_vault.create_snapshot(&work, "secret-v0").unwrap();

    // Build UnifiedFmIndex on encrypted vault -> PVSI, PVSE WAL, and PSFM store must ALL be AEAD-sealed!
    let scfg = VaultSearchConfig {
        mode: VaultSearchMode::UnifiedFmIndex,
        durability: SearchDurability::Buffered,
        compact_wal_records: 100,
        ..VaultSearchConfig::default()
    };
    let (mut vsess, _) = VaultSearchSession::open(&enc_vault, scfg.clone()).unwrap();

    // Incremental encrypted WAL record via resident VaultSearchSession!
    let v1_bytes = format!("alice earns 1000001 {secret_token} WAL_SECRET_MARKER_3311\n");
    fs::write(work.join(secret_name), &v1_bytes).unwrap();
    let mut v_sess = VaultSession::open(&enc_vault).unwrap();
    let (s1, _) = v_sess
        .snapshot_changed(&work, &[secret_name.into()], "secret-v1")
        .unwrap();
    vsess
        .sync_changed(&[(secret_name, Some(v1_bytes.as_bytes()), 0)], "secret-v1")
        .unwrap();
    vsess.flush().unwrap();

    // Check ZERO plaintext leakage in ALL `.prism/search/*` files!
    let sdir = VaultSearchIndex::search_dir(&enc_vault);
    for fname in [INDEX_FILE_NAME, WAL_FILE_NAME, FM_STORE_FILE_NAME] {
        let raw = fs::read(sdir.join(fname)).unwrap();
        assert!(!raw.is_empty(), "expected non-empty {fname}");
        for leak in [secret_name, secret_token, "WAL_SECRET_MARKER_3311", "alice"] {
            assert!(
                !raw.windows(leak.len()).any(|w| w == leak.as_bytes()),
                "PLAINTEXT LEAK of {leak:?} detected in {fname}!"
            );
        }
    }

    // Search + zero-decomp count_exact work cleanly with right key!
    let (reopened, _) = VaultSearchIndex::open_or_sync(&enc_vault, scfg.clone()).unwrap();
    assert_eq!(reopened.indexed_head(), Some(s1));
    let (cnt, cstats) = reopened
        .count_exact(&enc_vault, secret_token, &SearchFilter::default())
        .unwrap();
    assert_eq!(cnt, 2);
    assert_eq!(cstats.bytes_decompressed, 0);

    // Wrong key MUST fail loudly (never silently rebuild!).
    let wrong_vault = Vault::init_with_config(
        &vault_dir,
        VaultConfig {
            pack_codec: PackCodec::V7Auto,
            enable_peeling: false,
            encryption_key: Some(wrong_key),
            ..VaultConfig::default()
        },
    );
    assert!(wrong_vault.is_err(), "Vault itself rejects wrong key");

    // Verify open_strict rejects plaintext vault handle reading encrypted PVSI/WAL/PSFM!
    let fake_plain_dir = tmp.join("fake_plain");
    fs::create_dir_all(fake_plain_dir.join("manifests")).unwrap();
    fs::create_dir_all(fake_plain_dir.join("packs")).unwrap();
    fs::create_dir_all(fake_plain_dir.join("index")).unwrap();
    let plain_vault = Vault::init_with_config(
        &fake_plain_dir,
        VaultConfig {
            pack_codec: PackCodec::V7Auto,
            enable_peeling: false,
            ..VaultConfig::default()
        },
    )
    .unwrap();
    let psdir = VaultSearchIndex::search_dir(&plain_vault);
    fs::create_dir_all(&psdir).unwrap();
    fs::copy(sdir.join(INDEX_FILE_NAME), psdir.join(INDEX_FILE_NAME)).unwrap();
    match VaultSearchIndex::open_strict(&plain_vault, scfg.clone()) {
        Err(VaultSearchError::KeyError(_)) => {}
        other => panic!("expected KeyError opening PVAE index without key, got {:?}", other.err()),
    }
    match VaultSearchIndex::open_or_sync(&plain_vault, scfg.clone()) {
        Err(VaultSearchError::KeyError(_)) => {}
        other => panic!("open_or_sync must NOT silently wipe PVAE index, got {:?}", other.err()),
    }

    // Single-bit flip on encrypted index.pvsi MUST fail loudly!
    let mut pvsi = fs::read(sdir.join(INDEX_FILE_NAME)).unwrap();
    let mid = pvsi.len() / 2;
    pvsi[mid] ^= 0x01;
    fs::write(sdir.join(INDEX_FILE_NAME), &pvsi).unwrap();
    assert!(
        VaultSearchIndex::open_strict(&enc_vault, scfg.clone()).is_err(),
        "tampered encrypted PVSI must fail AEAD check"
    );
    assert!(
        VaultSearchIndex::open_or_sync(&enc_vault, scfg).is_err(),
        "open_or_sync must NOT silently wipe tampered encrypted PVSI"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn vault_search_session_matches_full_rebuild_and_is_sub_2ms() {
    use prism_search::vault_search::VaultSearchSession;

    let tmp = temp_dir("vsess_parity");
    let work = tmp.join("work");
    let vault_dir = tmp.join("vault");
    fs::create_dir_all(&work).unwrap();
    for i in 0..600 {
        fs::write(
            work.join(format!("m_{i:03}.rs")),
            format!("pub fn f_{i:03}(x: u64) -> u64 {{ x + {i} }}\n"),
        )
        .unwrap();
    }
    let vault = Vault::init_with_config(
        &vault_dir,
        VaultConfig {
            pack_codec: PackCodec::V7Auto,
            enable_peeling: false,
            ..VaultConfig::default()
        },
    )
    .unwrap();
    vault.create_snapshot(&work, "base").unwrap();

    let scfg = VaultSearchConfig {
        durability: SearchDurability::Buffered,
        compact_wal_records: 1000,
        ..VaultSearchConfig::default()
    };
    let (mut vsess, _) = VaultSearchSession::open(&vault, scfg.clone()).unwrap();
    let mut v_sess = VaultSession::open(&vault).unwrap();

    let mut samples_at = Vec::new();
    let mut samples_head = Vec::new();
    for step in 0..5 {
        let rel = format!("m_{:03}.rs", step * 31);
        let body = format!("pub fn f_{step:03}_next() -> &'static str {{ \"VSESS_TOK_{step}\" }}\n");
        fs::write(work.join(&rel), &body).unwrap();
        let (sid, _) = v_sess
            .snapshot_changed(&work, &[rel.clone()], &format!("s{step}"))
            .unwrap();
        let t0 = Instant::now();
        vsess
            .sync_changed_at(
                &sid,
                &[(rel.as_str(), Some(body.as_bytes()), 0)],
                &format!("s{step}"),
            )
            .unwrap();
        samples_at.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    // Also exercise backward-compatible `sync_changed` (delete + re-add + modify).
    let del_rel = "m_500.rs";
    fs::remove_file(work.join(del_rel)).unwrap();
    v_sess
        .snapshot_changed(&work, &[del_rel.to_string()], "del500")
        .unwrap();
    let t_d = Instant::now();
    vsess.sync_changed(&[(del_rel, None, 0)], "del500").unwrap();
    samples_head.push(t_d.elapsed().as_secs_f64() * 1000.0);

    let readd_body = "pub fn f_500_reborn() -> &'static str { \"VSESS_REBORN_500\" }\n";
    fs::write(work.join(del_rel), readd_body).unwrap();
    let (sid_readd, _) = v_sess
        .snapshot_changed(&work, &[del_rel.to_string()], "readd500")
        .unwrap();
    vsess
        .sync_changed_at(&sid_readd, &[(del_rel, Some(readd_body.as_bytes()), 0)], "readd500")
        .unwrap();

    // Exercise `sync_changed_at` replacing an existing file back to its original bytes
    // (removed_ver_ids and added_ver_ids overlap edge for `merge_sorted_u32_diff`).
    let m0_orig = "pub fn f_000(x: u64) -> u64 { x + 0 }\n";
    fs::write(work.join("m_000.rs"), m0_orig).unwrap();
    let (sid_rev, _) = v_sess
        .snapshot_changed(&work, &["m_000.rs".to_string()], "rev0")
        .unwrap();
    vsess
        .sync_changed_at(
            &sid_rev,
            &[("m_000.rs", Some(m0_orig.as_bytes()), 0)],
            "rev0",
        )
        .unwrap();

    vsess.flush().unwrap();
    samples_at.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!(
        "VaultSearchSession 600-file sync_changed_at med={:.3} ms min={:.3} ms (sync_changed del={:.3} ms)",
        samples_at[2], samples_at[0], samples_head[0]
    );
    assert!(
        samples_at[2] < 2.0,
        "expected sync_changed_at median < 2.0 ms, got {:.3} ms",
        samples_at[2]
    );

    // Parity check: full rebuild from Vault HEAD must return IDENTICAL hits!
    let (rebuilt, _) = VaultSearchIndex::rebuild(&vault, scfg).unwrap();
    for step in 0..5 {
        let q = VaultQuery::Exact(format!("VSESS_TOK_{step}"));
        let a = vsess.search(&q, &SearchFilter::default()).unwrap();
        let b = rebuilt.search(&vault, &q, &SearchFilter::default()).unwrap();
        assert_eq!(a.hits, b.hits, "session hit mismatch vs full rebuild for step {step}");
    }
    let q_reborn = VaultQuery::Exact("VSESS_REBORN_500".into());
    assert_eq!(
        vsess.search(&q_reborn, &SearchFilter::default()).unwrap().hits,
        rebuilt.search(&vault, &q_reborn, &SearchFilter::default()).unwrap().hits
    );
    let q_rev = VaultQuery::Exact("f_000".into());
    assert_eq!(
        vsess.search(&q_rev, &SearchFilter::default()).unwrap().hits,
        rebuilt.search(&vault, &q_rev, &SearchFilter::default()).unwrap().hits
    );

    let _ = fs::remove_dir_all(&tmp);
}
