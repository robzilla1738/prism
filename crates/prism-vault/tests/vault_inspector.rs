#![forbid(unsafe_code)]

//! Tests for Prism Inspector read-only OS-aware storage accounting.

use std::fs::{self, File};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_vault::{inspect_path, inspector, ArtifactKind, Vault};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "prism-inspector-{}-{tag}-{n}-{}",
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
fn inspector_accounts_hardlinks_duplicates_sparse_artifacts_and_never_mutates() {
    let tmp = TempDir::new("all");
    let root = tmp.path().join("workspace");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("target/debug")).unwrap();
    fs::create_dir_all(root.join("node_modules/pkg")).unwrap();
    fs::create_dir_all(root.join(".git/objects")).unwrap();

    let payload: Vec<u8> = (0..32_768u32).map(|i| (i * 13 % 251) as u8).collect();
    fs::write(root.join("src/orig.bin"), &payload).unwrap();
    // Exact duplicate (distinct inode).
    fs::write(root.join("src/dup_copy.bin"), &payload).unwrap();
    // Same-size different content (must NOT be grouped as duplicate).
    let mut diff = payload.clone();
    diff[16_000] ^= 0xFF;
    fs::write(root.join("src/same_size_diff.bin"), &diff).unwrap();

    // Hardlink (must NOT be double-counted in unique/physical OR flagged as duplicate).
    #[cfg(unix)]
    fs::hard_link(root.join("src/orig.bin"), root.join("src/orig_hardlink.bin")).unwrap();

    // Sparse file: 4 MiB logical, single 4 KiB write at end (no set_len so APFS creates a real hole).
    let sparse_path = root.join("src/sparse.img");
    {
        let mut f = File::create(&sparse_path).unwrap();
        f.seek(SeekFrom::Start(4 * 1024 * 1024 - 4096)).unwrap();
        f.write_all(&[0xABu8; 4096]).unwrap();
    }
    #[cfg(unix)]
    let fs_created_real_sparse_hole = {
        use std::os::unix::fs::MetadataExt;
        let m = fs::metadata(&sparse_path).unwrap();
        m.blocks().saturating_mul(512) < m.len()
    };

    // Build / dep / VCS directories.
    fs::write(root.join("target/debug/app"), vec![1u8; 16_384]).unwrap();
    fs::write(root.join("node_modules/pkg/index.js"), vec![2u8; 8_192]).unwrap();
    fs::write(root.join(".git/objects/pack"), vec![3u8; 4_096]).unwrap();

    let v = Vault::init(&vdir).unwrap();
    v.create_snapshot(&root.join(".git"), "meta").unwrap();

    let before_count = fs::read_dir(root.join("src")).unwrap().count();
    let rep = inspect_path(&root, Some(&vdir)).unwrap();
    let after_count = fs::read_dir(root.join("src")).unwrap().count();
    assert_eq!(before_count, after_count, "inspector must be strictly read-only");

    // Duplicate group has EXACTLY orig+dup_copy (or hardlink rep + dup_copy), NOT same_size_diff.
    assert_eq!(rep.duplicate_groups.len(), 1);
    assert_eq!(rep.duplicate_groups[0].paths.len(), 2);
    assert!(rep.duplicate_groups[0].paths.contains(&"src/dup_copy.bin".to_string()));
    assert!(!rep.duplicate_groups[0].paths.contains(&"src/same_size_diff.bin".to_string()));

    #[cfg(unix)]
    {
        assert_eq!(rep.hardlink_groups.len(), 1);
        assert_eq!(rep.hardlink_extra_links, 1);
        assert!(rep.apparent_logical_bytes > rep.unique_logical_bytes);
        if fs_created_real_sparse_hole {
            assert!(!rep.sparse_files.is_empty(), "expected sparse.img detection");
            assert!(rep.sparse_estimated_hole_bytes > 1024 * 1024);
        }
    }

    // Classified dirs: .git is non-reclaimable; target and node_modules are candidates.
    let git_dir = rep.classified_dirs.iter().find(|d| d.path == ".git").unwrap();
    assert_eq!(git_dir.kind, ArtifactKind::VcsHistory);
    assert!(!git_dir.candidate_reclaimable);
    assert!(rep.classified_dirs.iter().any(|d| d.path == "target" && d.candidate_reclaimable));
    assert!(rep.classified_dirs.iter().any(|d| d.path == "node_modules" && d.candidate_reclaimable));
    assert!(rep.vault_overhead.is_some());

    let table = inspector::format_table(&rep);
    assert!(table.contains("estimate only"));
    assert!(table.contains("review required"));
    let json = inspector::format_json(&rep);
    assert!(json.starts_with('{') && json.ends_with('}'));
    assert!(json.contains("\"read_only\":true"));
}
