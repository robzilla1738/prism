#![forbid(unsafe_code)]

//! Prism Inspector — OS-aware, read-only storage accounting engine.
//!
//! Reports logical file sizes, physical allocated bytes (`st_blocks * 512` on
//! Unix, deduplicated per `(st_dev, st_ino)`), hardlink sharing, sparse file
//! estimates, exact content duplicate groups (size pre-filter + head/tail fast
//! hash + full SHA-256 verification), build-artifact / dependency-cache
//! classification, and optional Vault snapshot overhead.
//!
//! Guarantees:
//! - Strictly read-only: NEVER deletes, moves, or mutates user files.
//! - NEVER reports potential reclaimable estimates as actual recovered space.
//! - Honest OS semantics notes (e.g., APFS clonefile/CoW shared extents cannot
//!   be distinguished by POSIX `stat()` alone).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use prism_isa::{hex_sha256, Sha256};

use crate::{Result, Vault, VaultError};

const QUICK_HASH_SAMPLE: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardlinkGroup {
    pub dev: u64,
    pub ino: u64,
    pub nlink: u64,
    pub paths: Vec<String>,
    pub allocated_bytes: u64,
    pub logical_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseFileInfo {
    pub path: String,
    pub logical_bytes: u64,
    pub allocated_bytes: u64,
    pub estimated_hole_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateGroup {
    pub sha256: String,
    pub logical_bytes_each: u64,
    pub allocated_bytes_each: u64,
    pub paths: Vec<String>,
    /// Potential reclaimable bytes if `(paths.len() - 1)` copies were removed.
    pub potential_reclaimable_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ArtifactKind {
    BuildArtifacts,
    DependencyCache,
    VcsHistory,
    CacheDir,
}

impl ArtifactKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ArtifactKind::BuildArtifacts => "build_artifacts",
            ArtifactKind::DependencyCache => "dependency_cache",
            ArtifactKind::VcsHistory => "vcs_history",
            ArtifactKind::CacheDir => "cache_dir",
        }
    }

    pub fn is_candidate_reclaimable(self) -> bool {
        !matches!(self, ArtifactKind::VcsHistory)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifiedDir {
    pub path: String,
    pub kind: ArtifactKind,
    pub allocated_bytes: u64,
    pub logical_bytes: u64,
    pub file_count: u64,
    pub candidate_reclaimable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultOverheadReport {
    pub vault_dir: String,
    pub snapshot_count: usize,
    pub logical_bytes_all_snapshots: u64,
    pub physical_bytes: u64,
    pub packs_bytes: u64,
    pub manifests_bytes: u64,
    pub index_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectionReport {
    pub root: String,
    pub os_notes: Vec<String>,
    pub files_scanned: u64,
    pub unique_inodes: u64,
    pub dirs_scanned: u64,
    pub symlinks_skipped: u64,
    /// Sum of `len()` across all directory entries (counts hardlinks multiple times).
    pub apparent_logical_bytes: u64,
    /// Sum of `len()` deduplicated by `(st_dev, st_ino)`.
    pub unique_logical_bytes: u64,
    /// Sum of `st_blocks * 512` (or `len()` on non-Unix) deduplicated by `(st_dev, st_ino)`.
    pub physical_allocated_bytes: u64,
    pub hardlink_groups: Vec<HardlinkGroup>,
    pub hardlink_extra_links: u64,
    pub hardlink_apparent_bytes_avoided: u64,
    pub sparse_files: Vec<SparseFileInfo>,
    pub sparse_estimated_hole_bytes: u64,
    pub duplicate_groups: Vec<DuplicateGroup>,
    /// Potential reclaimable estimate (NOT actual recovered space).
    pub duplicate_potential_reclaimable_bytes: u64,
    pub classified_dirs: Vec<ClassifiedDir>,
    /// Potential reclaimable bytes in build/dependency/cache dirs (review required).
    pub artifact_candidate_reclaimable_bytes: u64,
    /// Non-reclaimable bytes (unique user data + VCS history).
    pub non_reclaimable_allocated_bytes: u64,
    pub deleted_open_files_status: String,
    pub vault_overhead: Option<VaultOverheadReport>,
}

struct FileRecord {
    rel_path: String,
    abs_path: PathBuf,
    dev: u64,
    ino: u64,
    nlink: u64,
    logical_bytes: u64,
    allocated_bytes: u64,
}

fn stat_fields(meta: &fs::Metadata) -> (u64, u64, u64, u64, u64) {
    let logical = meta.len();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino(), meta.nlink(), logical, meta.blocks().saturating_mul(512))
    }
    #[cfg(not(unix))]
    {
        (0, 0, 1, logical, logical)
    }
}

fn classify_dir_name(name: &str) -> Option<ArtifactKind> {
    match name {
        ".git" | ".hg" | ".svn" => Some(ArtifactKind::VcsHistory),
        "node_modules" | ".venv" | "venv" | ".gradle" | ".cargo" => {
            Some(ArtifactKind::DependencyCache)
        }
        "target" | "dist" | "build" | ".next" | "DerivedData" | "out" => {
            Some(ArtifactKind::BuildArtifacts)
        }
        "__pycache__" | ".pytest_cache" | ".cache" | ".mypy_cache" | ".ruff_cache" => {
            Some(ArtifactKind::CacheDir)
        }
        _ => None,
    }
}

fn quick_hash(path: &Path, len: u64) -> Option<[u8; 32]> {
    let mut f = File::open(path).ok()?;
    let mut h = Sha256::new();
    h.update(&len.to_le_bytes());
    let mut buf = vec![0u8; QUICK_HASH_SAMPLE];
    let n1 = f.read(&mut buf).ok()?;
    h.update(&buf[..n1]);
    if len > QUICK_HASH_SAMPLE as u64 {
        let tail_off = len.saturating_sub(QUICK_HASH_SAMPLE as u64);
        if f.seek(SeekFrom::Start(tail_off)).is_ok() {
            let n2 = f.read(&mut buf).ok()?;
            h.update(&buf[..n2]);
        }
    }
    Some(h.finalize())
}

fn full_sha256(path: &Path) -> Option<[u8; 32]> {
    let mut f = File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 128 * 1024];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Some(h.finalize())
}

/// Inspect `root` read-only and compute accurate OS-aware storage accounting.
/// Never modifies or deletes any file.
pub fn inspect_path(root: &Path, vault_dir: Option<&Path>) -> Result<InspectionReport> {
    if !root.exists() {
        return Err(VaultError::InvalidPath(format!(
            "inspect path does not exist: {}",
            root.display()
        )));
    }
    let mut os_notes = vec![
        "Potential reclaimable bytes are estimates only — never actual recovered space.".to_string(),
        "Read-only scan: zero files modified or deleted.".to_string(),
    ];
    #[cfg(target_os = "macos")]
    os_notes.push(
        "macOS APFS: physical bytes use POSIX st_blocks*512 per unique (st_dev, st_ino); \
         APFS clonefile/CoW shared extents and transparent filesystem compression may reduce true disk usage below this upper bound."
            .to_string(),
    );
    #[cfg(target_os = "linux")]
    os_notes.push(
        "Linux: physical bytes use POSIX st_blocks*512 per unique (st_dev, st_ino); \
         reflink/CoW extents on btrfs/XFS may share blocks across distinct inodes."
            .to_string(),
    );
    #[cfg(not(unix))]
    os_notes.push(
        "Non-Unix platform: physical block and hardlink inode counts are approximated from logical file size."
            .to_string(),
    );

    let mut records: Vec<FileRecord> = Vec::new();
    let mut dirs_scanned = 0u64;
    let mut symlinks_skipped = 0u64;
    // (rel_path, kind) of classified directory roots (skip nesting inside .git/node_modules/target).
    let mut classified_acc: BTreeMap<String, (ArtifactKind, u64, u64, u64)> = BTreeMap::new();
    let mut stack: Vec<(PathBuf, Option<String>)> = vec![(root.to_path_buf(), None)];

    while let Some((dir, active_class_root)) = stack.pop() {
        dirs_scanned += 1;
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
        children.sort();
        for p in children {
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            let ft = meta.file_type();
            if ft.is_symlink() {
                symlinks_skipped += 1;
                continue;
            }
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            if ft.is_dir() {
                let next_class = if active_class_root.is_some() {
                    active_class_root.clone()
                } else if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    if let Some(kind) = classify_dir_name(name) {
                        classified_acc.entry(rel.clone()).or_insert((kind, 0, 0, 0));
                        Some(rel)
                    } else {
                        None
                    }
                } else {
                    None
                };
                stack.push((p, next_class));
            } else if ft.is_file() {
                let (dev, ino, nlink, logical_bytes, allocated_bytes) = stat_fields(&meta);
                if let Some(class_root) = &active_class_root {
                    if let Some(acc) = classified_acc.get_mut(class_root) {
                        acc.1 = acc.1.saturating_add(allocated_bytes);
                        acc.2 = acc.2.saturating_add(logical_bytes);
                        acc.3 += 1;
                    }
                }
                records.push(FileRecord {
                    rel_path: rel,
                    abs_path: p,
                    dev,
                    ino,
                    nlink,
                    logical_bytes,
                    allocated_bytes,
                });
            }
        }
    }

    records.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

    let mut apparent_logical_bytes = 0u64;
    let mut unique_logical_bytes = 0u64;
    let mut physical_allocated_bytes = 0u64;
    let mut by_inode: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
    let mut unique_reps: Vec<usize> = Vec::new();
    let mut sparse_files: Vec<SparseFileInfo> = Vec::new();
    let mut sparse_estimated_hole_bytes = 0u64;

    for (idx, rec) in records.iter().enumerate() {
        apparent_logical_bytes = apparent_logical_bytes.saturating_add(rec.logical_bytes);
        #[cfg(unix)]
        let key = (rec.dev, rec.ino);
        #[cfg(not(unix))]
        let key = (0u64, idx as u64);

        let entry = by_inode.entry(key).or_default();
        let is_first = entry.is_empty();
        entry.push(idx);
        if is_first {
            unique_logical_bytes = unique_logical_bytes.saturating_add(rec.logical_bytes);
            physical_allocated_bytes = physical_allocated_bytes.saturating_add(rec.allocated_bytes);
            unique_reps.push(idx);
            if rec.logical_bytes > 0 && rec.allocated_bytes < rec.logical_bytes {
                let hole = rec.logical_bytes - rec.allocated_bytes;
                sparse_estimated_hole_bytes = sparse_estimated_hole_bytes.saturating_add(hole);
                sparse_files.push(SparseFileInfo {
                    path: rec.rel_path.clone(),
                    logical_bytes: rec.logical_bytes,
                    allocated_bytes: rec.allocated_bytes,
                    estimated_hole_bytes: hole,
                });
            }
        }
    }
    sparse_files.sort_by(|a, b| b.estimated_hole_bytes.cmp(&a.estimated_hole_bytes));

    let mut hardlink_groups = Vec::new();
    let mut hardlink_extra_links = 0u64;
    let mut hardlink_apparent_bytes_avoided = 0u64;
    for (&(dev, ino), idxs) in &by_inode {
        if idxs.len() > 1 {
            let first = &records[idxs[0]];
            let extra = (idxs.len() - 1) as u64;
            hardlink_extra_links += extra;
            hardlink_apparent_bytes_avoided =
                hardlink_apparent_bytes_avoided.saturating_add(first.logical_bytes.saturating_mul(extra));
            let mut paths: Vec<String> = idxs.iter().map(|&i| records[i].rel_path.clone()).collect();
            paths.sort();
            hardlink_groups.push(HardlinkGroup {
                dev,
                ino,
                nlink: first.nlink,
                paths,
                allocated_bytes: first.allocated_bytes,
                logical_bytes: first.logical_bytes,
            });
        }
    }
    hardlink_groups.sort_by(|a, b| b.logical_bytes.cmp(&a.logical_bytes).then_with(|| a.paths.cmp(&b.paths)));

    // Exact duplicate content detection across distinct inodes:
    // size pre-filter -> 4 KiB head+tail quick hash -> full SHA-256 verification.
    let mut by_size: HashMap<u64, Vec<usize>> = HashMap::new();
    for &idx in &unique_reps {
        let r = &records[idx];
        if r.logical_bytes > 0 {
            by_size.entry(r.logical_bytes).or_default().push(idx);
        }
    }
    let mut duplicate_groups = Vec::new();
    let mut duplicate_potential_reclaimable_bytes = 0u64;
    for (size, idxs) in by_size {
        if idxs.len() < 2 {
            continue;
        }
        let mut by_quick: HashMap<[u8; 32], Vec<usize>> = HashMap::new();
        for idx in idxs {
            if let Some(qh) = quick_hash(&records[idx].abs_path, size) {
                by_quick.entry(qh).or_default().push(idx);
            }
        }
        for (_, qidxs) in by_quick {
            if qidxs.len() < 2 {
                continue;
            }
            let mut by_full: HashMap<[u8; 32], Vec<usize>> = HashMap::new();
            for idx in qidxs {
                if let Some(fh) = full_sha256(&records[idx].abs_path) {
                    by_full.entry(fh).or_default().push(idx);
                }
            }
            for (sha, fidxs) in by_full {
                if fidxs.len() < 2 {
                    continue;
                }
                let mut paths: Vec<String> = fidxs.iter().map(|&i| records[i].rel_path.clone()).collect();
                paths.sort();
                let alloc_each = records[fidxs[0]].allocated_bytes;
                let pot = alloc_each.saturating_mul((fidxs.len() - 1) as u64);
                duplicate_potential_reclaimable_bytes =
                    duplicate_potential_reclaimable_bytes.saturating_add(pot);
                duplicate_groups.push(DuplicateGroup {
                    sha256: hex_sha256(&sha),
                    logical_bytes_each: size,
                    allocated_bytes_each: alloc_each,
                    paths,
                    potential_reclaimable_bytes: pot,
                });
            }
        }
    }
    duplicate_groups.sort_by(|a, b| {
        b.potential_reclaimable_bytes
            .cmp(&a.potential_reclaimable_bytes)
            .then_with(|| a.paths.cmp(&b.paths))
    });

    let mut classified_dirs: Vec<ClassifiedDir> = classified_acc
        .into_iter()
        .map(|(path, (kind, allocated_bytes, logical_bytes, file_count))| ClassifiedDir {
            path,
            kind,
            allocated_bytes,
            logical_bytes,
            file_count,
            candidate_reclaimable: kind.is_candidate_reclaimable(),
        })
        .collect();
    classified_dirs.sort_by(|a, b| b.allocated_bytes.cmp(&a.allocated_bytes).then_with(|| a.path.cmp(&b.path)));
    let artifact_candidate_reclaimable_bytes: u64 = classified_dirs
        .iter()
        .filter(|d| d.candidate_reclaimable)
        .map(|d| d.allocated_bytes)
        .sum();

    // Avoid double-counting files that are both in a classified candidate dir and duplicated.
    let candidate_prefixes: Vec<&str> = classified_dirs
        .iter()
        .filter(|d| d.candidate_reclaimable)
        .map(|d| d.path.as_str())
        .collect();
    let mut non_reclaim_seen: HashSet<(u64, u64)> = HashSet::new();
    let mut dup_extra_paths: HashSet<&str> = HashSet::new();
    for g in &duplicate_groups {
        for p in g.paths.iter().skip(1) {
            dup_extra_paths.insert(p.as_str());
        }
    }
    let mut non_reclaimable_allocated_bytes = 0u64;
    for (_idx, rec) in records.iter().enumerate() {
        let in_candidate = candidate_prefixes
            .iter()
            .any(|pref| rec.rel_path == *pref || rec.rel_path.starts_with(&format!("{pref}/")));
        if in_candidate || dup_extra_paths.contains(rec.rel_path.as_str()) {
            continue;
        }
        #[cfg(unix)]
        let key = (rec.dev, rec.ino);
        #[cfg(not(unix))]
        let key = (0u64, _idx as u64);
        if non_reclaim_seen.insert(key) {
            non_reclaimable_allocated_bytes =
                non_reclaimable_allocated_bytes.saturating_add(rec.allocated_bytes);
        }
    }

    let deleted_open_files_status = deleted_open_files_note();

    let vault_overhead = vault_dir.and_then(|vd| {
        let v = Vault::init(vd).ok()?;
        let st = v.stats().ok()?;
        Some(VaultOverheadReport {
            vault_dir: vd.display().to_string(),
            snapshot_count: st.snapshot_count,
            logical_bytes_all_snapshots: st.total_logical_bytes,
            physical_bytes: st.physical_bytes,
            packs_bytes: st.pack_bytes,
            manifests_bytes: st.manifest_bytes,
            index_bytes: st.index_bytes,
        })
    });

    Ok(InspectionReport {
        root: root.display().to_string(),
        os_notes,
        files_scanned: records.len() as u64,
        unique_inodes: by_inode.len() as u64,
        dirs_scanned,
        symlinks_skipped,
        apparent_logical_bytes,
        unique_logical_bytes,
        physical_allocated_bytes,
        hardlink_groups,
        hardlink_extra_links,
        hardlink_apparent_bytes_avoided,
        sparse_files,
        sparse_estimated_hole_bytes,
        duplicate_groups,
        duplicate_potential_reclaimable_bytes,
        classified_dirs,
        artifact_candidate_reclaimable_bytes,
        non_reclaimable_allocated_bytes,
        deleted_open_files_status,
        vault_overhead,
    })
}

fn deleted_open_files_note() -> String {
    #[cfg(target_os = "linux")]
    {
        if Path::new("/proc").is_dir() {
            let mut count = 0usize;
            if let Ok(rd) = fs::read_dir("/proc") {
                for ent in rd.flatten() {
                    if !ent.file_name().to_string_lossy().bytes().all(|b| b.is_ascii_digit()) {
                        continue;
                    }
                    let fd_dir = ent.path().join("fd");
                    if let Ok(fds) = fs::read_dir(fd_dir) {
                        for fd in fds.flatten() {
                            if let Ok(target) = fs::read_link(fd.path()) {
                                if target.to_string_lossy().ends_with(" (deleted)") {
                                    count += 1;
                                }
                            }
                        }
                    }
                }
            }
            return format!("linux /proc readable-fd scan found {count} open deleted descriptor(s)");
        }
    }
    "unavailable without elevated lsof/proc access (not estimated)".to_string()
}

pub fn format_table(r: &InspectionReport) -> String {
    let mut out = String::new();
    out.push_str(&format!("Prism Inspector (read-only): {}\n", r.root));
    out.push_str(&format!(
        "  Files scanned: {} ({} unique inodes, {} dirs, {} symlinks skipped)\n",
        r.files_scanned, r.unique_inodes, r.dirs_scanned, r.symlinks_skipped
    ));
    out.push_str(&format!(
        "  Apparent logical:       {:>14} B\n",
        r.apparent_logical_bytes
    ));
    out.push_str(&format!(
        "  Unique logical (inode): {:>14} B\n",
        r.unique_logical_bytes
    ));
    out.push_str(&format!(
        "  Physical allocated:     {:>14} B  (st_blocks*512 per unique inode)\n",
        r.physical_allocated_bytes
    ));
    out.push_str(&format!(
        "  Hardlink sharing:       {} group(s), {} extra link(s), {} B apparent avoided\n",
        r.hardlink_groups.len(),
        r.hardlink_extra_links,
        r.hardlink_apparent_bytes_avoided
    ));
    out.push_str(&format!(
        "  Sparse files:           {} file(s), ~{} B estimated hole(s)\n",
        r.sparse_files.len(),
        r.sparse_estimated_hole_bytes
    ));
    out.push_str(&format!(
        "  Duplicate content:      {} group(s), {} B potential reclaimable (estimate only)\n",
        r.duplicate_groups.len(),
        r.duplicate_potential_reclaimable_bytes
    ));
    out.push_str(&format!(
        "  Build/cache candidates: {} dir(s), {} B potential reclaimable (review required)\n",
        r.classified_dirs.iter().filter(|d| d.candidate_reclaimable).count(),
        r.artifact_candidate_reclaimable_bytes
    ));
    out.push_str(&format!(
        "  Non-reclaimable alloc:  {:>14} B\n",
        r.non_reclaimable_allocated_bytes
    ));
    out.push_str(&format!(
        "  Deleted open files:     {}\n",
        r.deleted_open_files_status
    ));
    if let Some(vo) = &r.vault_overhead {
        out.push_str(&format!(
            "  Vault ({}): {} snapshots, {} B logical -> {} B physical (packs {} B, manifests {} B, index {} B)\n",
            vo.vault_dir,
            vo.snapshot_count,
            vo.logical_bytes_all_snapshots,
            vo.physical_bytes,
            vo.packs_bytes,
            vo.manifests_bytes,
            vo.index_bytes
        ));
    }
    if !r.classified_dirs.is_empty() {
        out.push_str("\nClassified directories:\n");
        out.push_str(&format!(
            "  {:<20} {:<12} {:>12} {:>8}  {}\n",
            "KIND", "RECLAIMABLE", "ALLOC (B)", "FILES", "PATH"
        ));
        for d in r.classified_dirs.iter().take(20) {
            out.push_str(&format!(
                "  {:<20} {:<12} {:>12} {:>8}  {}\n",
                d.kind.as_str(),
                if d.candidate_reclaimable { "candidate" } else { "no" },
                d.allocated_bytes,
                d.file_count,
                d.path
            ));
        }
    }
    if !r.duplicate_groups.is_empty() {
        out.push_str("\nTop exact duplicate groups (potential savings, NOT recovered):\n");
        for g in r.duplicate_groups.iter().take(10) {
            out.push_str(&format!(
                "  {} B x {} (potential {} B): {}\n",
                g.allocated_bytes_each,
                g.paths.len(),
                g.potential_reclaimable_bytes,
                g.paths.join(", ")
            ));
        }
    }
    out.push_str("\nNotes:\n");
    for n in &r.os_notes {
        out.push_str(&format!("  - {n}\n"));
    }
    out
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn json_str_list(items: &[String]) -> String {
    let mut s = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('"');
        s.push_str(&json_esc(item));
        s.push('"');
    }
    s.push(']');
    s
}

pub fn format_json(r: &InspectionReport) -> String {
    let mut hl = String::from("[");
    for (i, g) in r.hardlink_groups.iter().enumerate() {
        if i > 0 {
            hl.push(',');
        }
        hl.push_str(&format!(
            "{{\"dev\":{},\"ino\":{},\"nlink\":{},\"logical_bytes\":{},\"allocated_bytes\":{},\"paths\":{}}}",
            g.dev, g.ino, g.nlink, g.logical_bytes, g.allocated_bytes, json_str_list(&g.paths)
        ));
    }
    hl.push(']');

    let mut sp = String::from("[");
    for (i, s) in r.sparse_files.iter().enumerate() {
        if i > 0 {
            sp.push(',');
        }
        sp.push_str(&format!(
            "{{\"path\":\"{}\",\"logical_bytes\":{},\"allocated_bytes\":{},\"estimated_hole_bytes\":{}}}",
            json_esc(&s.path), s.logical_bytes, s.allocated_bytes, s.estimated_hole_bytes
        ));
    }
    sp.push(']');

    let mut dg = String::from("[");
    for (i, g) in r.duplicate_groups.iter().enumerate() {
        if i > 0 {
            dg.push(',');
        }
        dg.push_str(&format!(
            "{{\"sha256\":\"{}\",\"logical_bytes_each\":{},\"allocated_bytes_each\":{},\"potential_reclaimable_bytes\":{},\"paths\":{}}}",
            g.sha256, g.logical_bytes_each, g.allocated_bytes_each, g.potential_reclaimable_bytes, json_str_list(&g.paths)
        ));
    }
    dg.push(']');

    let mut cd = String::from("[");
    for (i, d) in r.classified_dirs.iter().enumerate() {
        if i > 0 {
            cd.push(',');
        }
        cd.push_str(&format!(
            "{{\"path\":\"{}\",\"kind\":\"{}\",\"allocated_bytes\":{},\"logical_bytes\":{},\"file_count\":{},\"candidate_reclaimable\":{}}}",
            json_esc(&d.path), d.kind.as_str(), d.allocated_bytes, d.logical_bytes, d.file_count, d.candidate_reclaimable
        ));
    }
    cd.push(']');

    let vo = match &r.vault_overhead {
        Some(v) => format!(
            "{{\"vault_dir\":\"{}\",\"snapshot_count\":{},\"logical_bytes_all_snapshots\":{},\"physical_bytes\":{},\"packs_bytes\":{},\"manifests_bytes\":{},\"index_bytes\":{}}}",
            json_esc(&v.vault_dir), v.snapshot_count, v.logical_bytes_all_snapshots, v.physical_bytes, v.packs_bytes, v.manifests_bytes, v.index_bytes
        ),
        None => "null".to_string(),
    };

    format!(
        "{{\"root\":\"{}\",\"read_only\":true,\"files_scanned\":{},\"unique_inodes\":{},\"dirs_scanned\":{},\"symlinks_skipped\":{},\"apparent_logical_bytes\":{},\"unique_logical_bytes\":{},\"physical_allocated_bytes\":{},\"hardlink_extra_links\":{},\"hardlink_apparent_bytes_avoided\":{},\"sparse_estimated_hole_bytes\":{},\"duplicate_potential_reclaimable_bytes\":{},\"artifact_candidate_reclaimable_bytes\":{},\"non_reclaimable_allocated_bytes\":{},\"deleted_open_files_status\":\"{}\",\"hardlink_groups\":{},\"sparse_files\":{},\"duplicate_groups\":{},\"classified_dirs\":{},\"vault_overhead\":{},\"os_notes\":{}}}",
        json_esc(&r.root),
        r.files_scanned,
        r.unique_inodes,
        r.dirs_scanned,
        r.symlinks_skipped,
        r.apparent_logical_bytes,
        r.unique_logical_bytes,
        r.physical_allocated_bytes,
        r.hardlink_extra_links,
        r.hardlink_apparent_bytes_avoided,
        r.sparse_estimated_hole_bytes,
        r.duplicate_potential_reclaimable_bytes,
        r.artifact_candidate_reclaimable_bytes,
        r.non_reclaimable_allocated_bytes,
        json_esc(&r.deleted_open_files_status),
        hl,
        sp,
        dg,
        cd,
        vo,
        json_str_list(&r.os_notes)
    )
}
