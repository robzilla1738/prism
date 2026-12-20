#![forbid(unsafe_code)]

//! v2 FastCDC chunk-level deduplication tests:
//! - 1-byte edit on a 10 MiB file (physical delta ~= 1 chunk + manifest)
//! - insert/delete shift near the start of a multi-MiB file (re-sync reuse)
//! - rename & duplicate content on multi-chunk files (0 new chunk bytes)
//! - custom small CdcConfig for compact multi-chunk fixtures
//! - explicit VaultStats & SnapshotCreateStats accounting

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_vault::{CdcConfig, FileRepr, Vault, VaultConfig};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "prism-vault-v2chunk-{}-{tag}-{n}-{}",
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
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.push((s >> 32) as u8);
    }
    out
}

#[test]
fn one_byte_edit_in_10mib_file_only_packs_changed_chunk() {
    let tmp = TempDir::new("onebyte10m");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let size = 10 * 1024 * 1024;
    let mut data = pseudo_random(0x243F_6A88_85A3_08D3, size);
    fs::write(src.join("big.bin"), &data).unwrap();

    let vault = Vault::init(&vdir).unwrap();
    let (v1, s1) = vault.create_snapshot_with_stats(&src, "v1").unwrap();
    let m1 = vault.load_manifest_v2(&v1).unwrap();
    assert!(m1.entries[0].chunks.len() > 50, "expected many FastCDC chunks");
    assert_eq!(s1.peeled_files, 0);
    assert_eq!(s1.raw_chunked_files, 1);

    // Flip 1 single byte right in the middle of the 10 MiB file.
    let mid = size / 2;
    data[mid] ^= 0x01;
    fs::write(src.join("big.bin"), &data).unwrap();

    let (v2, s2) = vault.create_snapshot_with_stats(&src, "v2-1byte").unwrap();
    let m2 = vault.load_manifest_v2(&v2).unwrap();
    assert!(
        s2.new_chunks <= 2,
        "1-byte edit should introduce at most 2 chunks (usually 1), got {}",
        s2.new_chunks
    );
    assert!(
        s2.reused_chunks >= m2.entries[0].chunks.len() - 2,
        "expected nearly all chunks reused, got {} of {}",
        s2.reused_chunks,
        m2.entries[0].chunks.len()
    );
    let total_delta = s2.pack_bytes + s2.manifest_bytes;
    assert!(
        total_delta < (size as u64) / 20,
        "1-byte edit delta ({total_delta} B) must be < 5% of 10 MiB ({size} B)"
    );

    let st = vault.stats().unwrap();
    assert_eq!(st.snapshot_count, 2);
    assert_eq!(st.total_logical_bytes, 2 * size as u64);
    assert_eq!(st.latest_logical_bytes, size as u64);
    assert_eq!(st.incremental_bytes_added, s2.pack_bytes);
    assert_eq!(st.reused_chunks, s1.reused_chunks + s2.reused_chunks);
    assert_eq!(
        st.physical_bytes,
        st.pack_bytes
            + st.manifest_bytes
            + st.index_bytes
            + st.sim_index_bytes
            + st.stat_cache_bytes
            + st.wal_bytes
            + st.pins_bytes
            + fs::metadata(vdir.join("HEAD")).unwrap().len()
    );

    eprintln!(
        "1BYTE-10MIB: v1_pack={} B ({} chunks), v2_pack={} B (new={}, reused={}), v2_manifest={} B, total_physical={} B vs logical={} B",
        s1.pack_bytes,
        s1.new_chunks,
        s2.pack_bytes,
        s2.new_chunks,
        s2.reused_chunks,
        s2.manifest_bytes,
        st.physical_bytes,
        st.total_logical_bytes,
    );

    // Verify both v1 and v2 restore byte-identically.
    let r1 = tmp.path().join("r1");
    let r2 = tmp.path().join("r2");
    vault.restore(&v1, &r1).unwrap();
    vault.restore(&v2, &r2).unwrap();
    let got_v1 = fs::read(r1.join("big.bin")).unwrap();
    let got_v2 = fs::read(r2.join("big.bin")).unwrap();
    assert_eq!(got_v2, data);
    assert_eq!(got_v1[mid], data[mid] ^ 0x01);
    assert_eq!(got_v1.len(), size);
}

#[test]
fn insert_and_delete_near_start_resynchronizes_fastcdc() {
    let tmp = TempDir::new("shift");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let base = pseudo_random(0x1319_8A2E_0370_7344, 4 * 1024 * 1024);
    fs::write(src.join("stream.bin"), &base).unwrap();

    let vault = Vault::init(&vdir).unwrap();
    let (v1, s1) = vault.create_snapshot_with_stats(&src, "v1").unwrap();

    // Insert 37 bytes near the start (invalidates every fixed-size block!).
    let mut inserted = Vec::with_capacity(base.len() + 37);
    inserted.extend_from_slice(&base[..1024]);
    inserted.extend_from_slice(b"INSERTED-HEADER-SHIFT-0123456789-ABCD");
    inserted.extend_from_slice(&base[1024..]);
    fs::write(src.join("stream.bin"), &inserted).unwrap();

    let (v2, s2) = vault.create_snapshot_with_stats(&src, "v2-insert").unwrap();
    let m2 = vault.load_manifest_v2(&v2).unwrap();
    let total_chunks_v2 = m2.entries[0].chunks.len();
    assert!(
        s2.reused_chunks * 10 >= total_chunks_v2 * 9,
        "expected >=90% chunk reuse after 37B insert, got {}/{total_chunks_v2}",
        s2.reused_chunks
    );
    assert!(
        s2.pack_bytes < s1.pack_bytes / 10,
        "insert delta pack ({}) should be < 10% of v1 pack ({})",
        s2.pack_bytes,
        s1.pack_bytes
    );

    // Delete 113 bytes near the start.
    let mut deleted = Vec::with_capacity(base.len() - 113);
    deleted.extend_from_slice(&base[..500]);
    deleted.extend_from_slice(&base[613..]);
    fs::write(src.join("stream.bin"), &deleted).unwrap();

    let (v3, s3) = vault.create_snapshot_with_stats(&src, "v3-delete").unwrap();
    let m3 = vault.load_manifest_v2(&v3).unwrap();
    let total_chunks_v3 = m3.entries[0].chunks.len();
    assert!(
        s3.reused_chunks * 10 >= total_chunks_v3 * 9,
        "expected >=90% chunk reuse after 113B delete, got {}/{total_chunks_v3}",
        s3.reused_chunks
    );

    eprintln!(
        "SHIFT-4MIB: v1={} B ({} chunks), v2_insert={} B (new={}, reused={}), v3_delete={} B (new={}, reused={})",
        s1.pack_bytes,
        s1.new_chunks,
        s2.pack_bytes,
        s2.new_chunks,
        s2.reused_chunks,
        s3.pack_bytes,
        s3.new_chunks,
        s3.reused_chunks,
    );

    let r1 = tmp.path().join("r1");
    let r2 = tmp.path().join("r2");
    let r3 = tmp.path().join("r3");
    vault.restore(&v1, &r1).unwrap();
    vault.restore(&v2, &r2).unwrap();
    vault.restore(&v3, &r3).unwrap();
    assert_eq!(fs::read(r1.join("stream.bin")).unwrap(), base);
    assert_eq!(fs::read(r2.join("stream.bin")).unwrap(), inserted);
    assert_eq!(fs::read(r3.join("stream.bin")).unwrap(), deleted);
}

#[test]
fn multichunk_rename_and_duplicate_add_zero_new_chunks() {
    let tmp = TempDir::new("rendup");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let data = pseudo_random(0xA409_3822_299F_31D0, 1500 * 1024);
    fs::write(src.join("orig.bin"), &data).unwrap();

    let vault = Vault::init(&vdir).unwrap();
    let (v1, s1) = vault.create_snapshot_with_stats(&src, "v1").unwrap();
    assert!(s1.new_chunks > 10);

    // Rename + duplicate copy in same snapshot.
    fs::rename(src.join("orig.bin"), src.join("moved.bin")).unwrap();
    fs::write(src.join("copy.bin"), &data).unwrap();
    let (v2, s2) = vault.create_snapshot_with_stats(&src, "v2-ren-dup").unwrap();
    assert_eq!(s2.new_chunks, 0, "rename+duplicate must pack 0 new chunks");
    assert_eq!(s2.files_reused_whole, 2);
    assert!(s2.pack_bytes <= 64, "empty pack overhead should be tiny, got {}", s2.pack_bytes);

    let r2 = tmp.path().join("r2");
    vault.restore(&v2, &r2).unwrap();
    assert_eq!(fs::read(r2.join("moved.bin")).unwrap(), data);
    assert_eq!(fs::read(r2.join("copy.bin")).unwrap(), data);
    let _ = v1;
}

#[test]
fn custom_small_cdc_config_persisted_in_manifest() {
    let tmp = TempDir::new("smallcfg");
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
            enable_peeling: false,
            ..VaultConfig::default()
        },
    )
    .unwrap();

    let mut data = pseudo_random(0x082E_FA98_EC4E_6C89, 48 * 1024);
    fs::write(src.join("small.bin"), &data).unwrap();
    let (v1, s1) = vault.create_snapshot_with_stats(&src, "v1").unwrap();
    assert!(s1.new_chunks >= 8, "small CDC config should split 48 KiB into >=8 chunks, got {}", s1.new_chunks);

    let m1 = vault.load_manifest_v2(&v1).unwrap();
    assert_eq!(m1.cdc_config, cfg);
    assert!(!m1.peeling_enabled);
    assert!(matches!(m1.entries[0].repr, FileRepr::Raw));

    data[24 * 1024] ^= 0x80;
    fs::write(src.join("small.bin"), &data).unwrap();
    let (v2, s2) = vault.create_snapshot_with_stats(&src, "v2").unwrap();
    assert!(s2.new_chunks <= 2, "expected <=2 new chunks, got {}", s2.new_chunks);
    assert!(s2.reused_chunks >= s1.new_chunks - 2);

    let r2 = tmp.path().join("r2");
    vault.restore(&v2, &r2).unwrap();
    assert_eq!(fs::read(r2.join("small.bin")).unwrap(), data);
}
