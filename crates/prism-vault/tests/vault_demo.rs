#![forbid(unsafe_code)]

//! Demo + acceptance tests for prism-vault.
//!
//! Synthetic project: v1 has 20 files. v2 changes 2 files and renames 1
//! unchanged file. The v2 incremental pack must contain ONLY the 2 changed
//! files (checked through the pack's own index, not vault bookkeeping),
//! both snapshots must restore byte-identically (unchanged files come from
//! ancestor packs), and the v2 export must verify as a standalone .pzm.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_archive::{verify_archive_bytes, StreamArchiveReader};
use prism_vault::{SnapshotId, Vault, VaultConfig};

/// This demo checks the whole-chunk pack layout, so delta storage is off.
fn whole_chunk_vault(dir: &Path) -> Vault {
    Vault::init_with_config(dir, VaultConfig { enable_delta: false, ..VaultConfig::default() }).unwrap()
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "prism-vault-test-{}-{tag}-{n}-{}",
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

/// Deterministic, distinct, compressible content for file `i` at `version`.
fn file_bytes(i: usize, version: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let mut line = 0u32;
    while out.len() < 4096 {
        out.extend_from_slice(
            format!(
                "file-{i:02} version-{version} line-{line:04} value={}\n",
                (line * 31 + i as u32 * 7) % 997
            )
            .as_bytes(),
        );
        line += 1;
    }
    out.truncate(4096);
    out
}

fn rel_paths() -> Vec<String> {
    (0..20)
        .map(|i| {
            if i < 10 {
                format!("src/file{i:02}.txt")
            } else {
                format!("docs/deep/file{i:02}.txt")
            }
        })
        .collect()
}

fn write_v1(src: &Path) {
    for (i, rel) in rel_paths().iter().enumerate() {
        let p = src.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, file_bytes(i, 1)).unwrap();
    }
}

/// v2: change files 3 and 17; rename file 5 (unchanged) to a new path.
fn apply_v2(src: &Path) {
    fs::write(src.join("src/file03.txt"), file_bytes(3, 2)).unwrap();
    fs::write(src.join("docs/deep/file17.txt"), file_bytes(17, 2)).unwrap();
    fs::create_dir_all(src.join("renamed")).unwrap();
    fs::rename(
        src.join("src/file05.txt"),
        src.join("renamed/file05_moved.txt"),
    )
    .unwrap();
}

fn tree_map(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for ent in fs::read_dir(dir).unwrap() {
            let p = ent.unwrap().path();
            if p.is_dir() {
                walk(base, &p, out);
            } else {
                let rel = p
                    .strip_prefix(base)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(rel, fs::read(&p).unwrap());
            }
        }
    }
    let mut m = BTreeMap::new();
    if dir.exists() {
        walk(dir, dir, &mut m);
    }
    m
}

fn pack_index_paths(vault_root: &Path, pack_id: &str) -> Vec<String> {
    let r = StreamArchiveReader::open(&vault_root.join("packs").join(format!("{pack_id}.pzm")))
        .unwrap();
    let mut paths: Vec<String> = r.index.files.iter().map(|f| f.path.clone()).collect();
    paths.sort();
    paths
}

#[test]
fn demo_incremental_snapshot_restore_and_export() {
    let tmp = TempDir::new("demo");
    let src = tmp.path().join("project");
    let vault_dir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();
    write_v1(&src);
    let v1_tree = tree_map(&src);
    assert_eq!(v1_tree.len(), 20);
    let v1_raw: u64 = v1_tree.values().map(|v| v.len() as u64).sum();

    let vault = whole_chunk_vault(&vault_dir);
    assert!(vault.head().unwrap().is_none());
    assert!(vault.list().unwrap().is_empty());

    // ---- v1: everything is new -------------------------------------------
    let v1 = vault.create_snapshot(&src, "v1").unwrap();
    let infos = vault.list().unwrap();
    assert_eq!(infos.len(), 1);
    assert_eq!(infos[0].id, v1);
    assert_eq!(infos[0].file_count, 20);
    assert_eq!(infos[0].packed_files, 20);
    assert_eq!(infos[0].logical_bytes, v1_raw);
    let v1_pack_paths = pack_index_paths(&vault_dir, &infos[0].pack_id);
    assert_eq!(v1_pack_paths.len(), 20, "v1 pack must contain all 20 files");
    let v1_pack_bytes = infos[0].pack_bytes;
    assert!(v1_pack_bytes > 0);

    // Determinism: a fresh vault snapshotting the identical tree (same
    // mtimes, same label) must produce the identical snapshot id.
    let vault2_dir = tmp.path().join("vault2");
    let vault2 = Vault::init(&vault2_dir).unwrap();
    let v1_again = vault2.create_snapshot(&src, "v1").unwrap();
    assert_eq!(
        v1_again, v1,
        "snapshot id must be deterministic for identical input"
    );

    // ---- v2: 2 changed + 1 renamed-unchanged ------------------------------
    apply_v2(&src);
    let v2_tree = tree_map(&src);
    let v2 = vault.create_snapshot(&src, "v2").unwrap();
    assert_ne!(v2, v1);
    let infos = vault.list().unwrap();
    assert_eq!(infos.len(), 2);
    let info2 = &infos[1];
    assert_eq!(info2.parent, Some(v1.clone()));
    assert_eq!(info2.file_count, 20);
    assert_eq!(
        info2.packed_files, 2,
        "incremental pack must contain only the 2 changed files (rename reuses ancestor bytes)"
    );
    let v2_pack_paths = pack_index_paths(&vault_dir, &info2.pack_id);
    assert_eq!(
        v2_pack_paths,
        vec![
            "docs/deep/file17.txt".to_string(),
            "src/file03.txt".to_string()
        ],
        "v2 pack index must list exactly the changed files"
    );
    let v2_pack_bytes = info2.pack_bytes;

    // The renamed file's manifest entry must point into the v1 pack under
    // its old path — that is what makes restore fetch it from the ancestor.
    let m2 = vault.load_manifest(&v2).unwrap();
    let renamed = m2
        .entries
        .iter()
        .find(|e| e.path == "renamed/file05_moved.txt")
        .unwrap();
    assert_eq!(renamed.pack_id, infos[0].pack_id);
    assert_eq!(renamed.pack_path, "src/file05.txt");

    eprintln!(
        "DEMO v1: 20 files, {v1_raw} logical bytes -> pack {v1_pack_bytes} bytes; \
         v2 incremental pack: {} bytes (packed_files=2)",
        v2_pack_bytes
    );
    eprintln!(
        "DEMO incremental ratio: v2 pack is {:.1}% of v1 pack; stored payload total {} bytes vs {} logical",
        100.0 * v2_pack_bytes as f64 / v1_pack_bytes as f64,
        v1_pack_bytes + v2_pack_bytes,
        2 * v1_raw
    );
    assert!(
        v2_pack_bytes < v1_pack_bytes / 4,
        "2-file incremental pack ({v2_pack_bytes}) should be far smaller than full pack ({v1_pack_bytes})"
    );

    // ---- unchanged rescan packs (almost) nothing --------------------------
    let v2b = vault.create_snapshot(&src, "v2-unchanged").unwrap();
    let infos = vault.list().unwrap();
    assert_eq!(infos.len(), 3);
    let info3 = infos.last().unwrap();
    assert_eq!(info3.id, v2b);
    assert_eq!(
        info3.packed_files, 0,
        "unchanged rescan must pack zero files"
    );
    assert!(pack_index_paths(&vault_dir, &info3.pack_id).is_empty());
    eprintln!(
        "DEMO unchanged rescan pack: {} bytes (empty-pack overhead)",
        info3.pack_bytes
    );
    assert!(
        info3.pack_bytes < v2_pack_bytes,
        "empty incremental pack ({} bytes) must be smaller than the 2-file pack ({v2_pack_bytes})",
        info3.pack_bytes
    );

    // ---- restore v1 and v2 byte-identically -------------------------------
    let r1 = tmp.path().join("restore-v1");
    assert_eq!(vault.restore(&v1, &r1).unwrap(), 20);
    assert_eq!(tree_map(&r1), v1_tree, "v1 restore must be byte-identical");

    let r2 = tmp.path().join("restore-v2");
    assert_eq!(vault.restore(&v2, &r2).unwrap(), 20);
    assert_eq!(
        tree_map(&r2),
        v2_tree,
        "v2 restore (incl. ancestor-fetched files) must be byte-identical"
    );

    // ---- export v2 as a self-contained .pzm -------------------------------
    let export_path = tmp.path().join("export").join("v2.pzm");
    vault.export_pzm(&v2, &export_path).unwrap();
    let bytes = fs::read(&export_path).unwrap();
    assert_eq!(verify_archive_bytes(&bytes).unwrap(), 20);
    let mut reader = StreamArchiveReader::open(&export_path).unwrap();
    assert_eq!(
        reader.index.files.len(),
        20,
        "export must contain ALL files, standalone"
    );
    for (idx, fe) in reader.index.files.clone().iter().enumerate() {
        let got = reader.extract_file_by_index(idx).unwrap();
        assert_eq!(got, v2_tree[&fe.path], "export entry {} mismatch", fe.path);
    }
    eprintln!(
        "DEMO export v2.pzm: {} bytes, 20 files, verified standalone",
        bytes.len()
    );

    // HEAD points at the latest snapshot.
    assert_eq!(vault.head().unwrap(), Some(v2b));
}

#[test]
fn crash_orphans_are_listed_and_cleaned_without_touching_head() {
    let tmp = TempDir::new("crash");
    let src = tmp.path().join("project");
    let vault_dir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();
    write_v1(&src);
    let vault = Vault::init(&vault_dir).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();
    let head_before = fs::read_to_string(vault_dir.join("HEAD")).unwrap();

    // Simulate a crash after pack+manifest were written but before HEAD was
    // updated: an orphan pack, an orphan manifest, and a leftover temp file.
    let orphan_pack = vault_dir
        .join("packs")
        .join(format!("{}.pzm", "f".repeat(64)));
    fs::write(&orphan_pack, b"not a real pack (crash leftover)").unwrap();
    let orphan_manifest = vault_dir
        .join("manifests")
        .join(format!("{}.manifest", "e".repeat(64)));
    fs::write(&orphan_manifest, b"PRISM_VAULT_MANIFEST_V1\nparent -\n").unwrap();
    let stray_temp = vault_dir
        .join("manifests")
        .join("abc123.manifest.tmp-9999-deadbeef");
    fs::write(&stray_temp, b"partial").unwrap();

    // Previous HEAD is still fully readable and restorable.
    assert_eq!(
        fs::read_to_string(vault_dir.join("HEAD")).unwrap(),
        head_before
    );
    assert_eq!(vault.head().unwrap(), Some(v1.clone()));
    let restored = tmp.path().join("restored");
    vault.restore(&v1, &restored).unwrap();
    assert_eq!(tree_map(&restored).len(), 20);
    assert_eq!(
        vault.list().unwrap().len(),
        1,
        "orphans must not appear in list()"
    );

    // Dry run reports exactly the orphans and deletes nothing.
    let report = vault.gc_dry_run().unwrap();
    assert_eq!(report.orphan_packs, vec![orphan_pack.clone()]);
    assert_eq!(report.orphan_manifests, vec![orphan_manifest.clone()]);
    assert_eq!(report.orphan_temps, vec![stray_temp.clone()]);
    assert_eq!(report.retained_packs.len(), 1);
    assert!(orphan_pack.exists() && orphan_manifest.exists() && stray_temp.exists());

    // Cleanup removes only the orphans; HEAD snapshot still restores.
    let removed = vault.cleanup_orphans().unwrap();
    assert_eq!(removed.orphan_packs.len(), 1);
    assert!(!orphan_pack.exists() && !orphan_manifest.exists() && !stray_temp.exists());
    let restored2 = tmp.path().join("restored2");
    vault.restore(&v1, &restored2).unwrap();
    assert_eq!(tree_map(&restored2), tree_map(&restored));
    let after = vault.gc_dry_run().unwrap();
    assert!(
        after.orphan_packs.is_empty()
            && after.orphan_manifests.is_empty()
            && after.orphan_temps.is_empty()
    );
}

#[test]
fn empty_snapshot_and_error_paths() {
    let tmp = TempDir::new("empty");
    let src = tmp.path().join("empty-src");
    fs::create_dir_all(&src).unwrap();
    let vault_dir = tmp.path().join("vault");
    let vault = Vault::init(&vault_dir).unwrap();

    let id = vault.create_snapshot(&src, "empty").unwrap();
    let infos = vault.list().unwrap();
    assert_eq!(infos[0].file_count, 0);
    assert_eq!(infos[0].packed_files, 0);
    let dest = tmp.path().join("restored-empty");
    assert_eq!(vault.restore(&id, &dest).unwrap(), 0);
    assert!(dest.is_dir() && tree_map(&dest).is_empty());

    let export_path = tmp.path().join("empty.pzm");
    vault.export_pzm(&id, &export_path).unwrap();
    let reader = StreamArchiveReader::open(&export_path).unwrap();
    assert_eq!(reader.index.files.len(), 0);

    // Nonexistent snapshot / source are errors, not panics.
    let bogus: SnapshotId = "0".repeat(64).parse().unwrap();
    assert!(vault.restore(&bogus, &tmp.path().join("nope")).is_err());
    assert!(vault.load_manifest(&bogus).is_err());
    assert!(vault
        .create_snapshot(&tmp.path().join("missing-src"), "x")
        .is_err());
    assert!("not-hex".parse::<SnapshotId>().is_err());

    // Symlinks are rejected loudly instead of being silently dropped.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("target.txt", src.join("link.txt")).unwrap();
        assert!(vault.create_snapshot(&src, "with-symlink").is_err());
    }
}

#[test]
fn duplicate_content_and_mode_are_preserved() {
    let tmp = TempDir::new("dupmode");
    let src = tmp.path().join("project");
    fs::create_dir_all(src.join("a")).unwrap();
    fs::create_dir_all(src.join("b")).unwrap();
    let shared = file_bytes(9, 1);
    fs::write(src.join("a/same.txt"), &shared).unwrap();
    fs::write(src.join("b/copy of same.txt"), &shared).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(src.join("a/same.txt"), fs::Permissions::from_mode(0o755)).unwrap();
    }

    let vault_dir = tmp.path().join("vault");
    let vault = Vault::init(&vault_dir).unwrap();
    let id = vault.create_snapshot(&src, "dup").unwrap();
    let info = vault.list().unwrap();
    assert_eq!(info[0].file_count, 2);
    assert_eq!(
        info[0].packed_files, 1,
        "identical content within one snapshot is packed once"
    );
    assert_eq!(pack_index_paths(&vault_dir, &info[0].pack_id).len(), 1);

    let dest = tmp.path().join("restored");
    vault.restore(&id, &dest).unwrap();
    assert_eq!(tree_map(&dest), tree_map(&src));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(dest.join("a/same.txt"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o755, "executable bit must survive snapshot/restore");
    }
}
