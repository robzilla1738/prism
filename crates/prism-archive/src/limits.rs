#![forbid(unsafe_code)]

use std::collections::HashMap;

use prism_vm::archive_reader::{ArchiveIndex, ClusterDescriptor};

/// Reserved AEAD frame identifier for the archive index frame (M-2).
///
/// Cluster IDs must strictly stay below this value so no cluster frame ever
/// shares a ChaCha20-Poly1305 nonce with the index frame.
pub const INDEX_FRAME_ID: u32 = 0xFFFF_FFFF;

/// Maximum compressed index frame size accepted by readers before allocating (128 MiB).
pub const MAX_INDEX_FRAME_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum declared/decoded raw index size accepted by readers (256 MiB).
pub const MAX_INDEX_RAW_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum number of file entries permitted in one archive index.
pub const MAX_ARCHIVE_FILES: usize = 1_000_000;
/// Maximum UTF-8 byte length of a single entry path.
pub const MAX_PATH_BYTES: usize = 4096;
/// Maximum byte length of a single symlink target.
pub const MAX_SYMLINK_TARGET_BYTES: u64 = 4096;
/// Maximum on-disk compressed cluster frame size (160 MiB).
pub const MAX_CLUSTER_COMP_BYTES: u64 = 160 * 1024 * 1024;
/// Maximum uncompressed cluster working-set size (128 MiB, matches DAG cap).
pub const MAX_CLUSTER_UNCOMP_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum parity stripe length (160 MiB).
pub const MAX_PARITY_STRIPE_BYTES: u64 = 160 * 1024 * 1024;
/// Default cap on summed declared uncompressed file sizes during open/verify/unpack (64 GiB).
pub const MAX_TOTAL_UNCOMPRESSED_BYTES: u64 = 64 * 1024 * 1024 * 1024;

/// Explicit bounded-resource limits enforced by archive readers and verifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceLimits {
    pub max_index_frame_bytes: u64,
    pub max_index_raw_bytes: u64,
    pub max_files: usize,
    pub max_path_bytes: usize,
    pub max_symlink_target_bytes: u64,
    pub max_cluster_comp_bytes: u64,
    pub max_cluster_uncomp_bytes: u64,
    pub max_parity_stripe_bytes: u64,
    pub max_total_uncompressed_bytes: u64,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_index_frame_bytes: MAX_INDEX_FRAME_BYTES,
            max_index_raw_bytes: MAX_INDEX_RAW_BYTES,
            max_files: MAX_ARCHIVE_FILES,
            max_path_bytes: MAX_PATH_BYTES,
            max_symlink_target_bytes: MAX_SYMLINK_TARGET_BYTES,
            max_cluster_comp_bytes: MAX_CLUSTER_COMP_BYTES,
            max_cluster_uncomp_bytes: MAX_CLUSTER_UNCOMP_BYTES,
            max_parity_stripe_bytes: MAX_PARITY_STRIPE_BYTES,
            max_total_uncompressed_bytes: MAX_TOTAL_UNCOMPRESSED_BYTES,
        }
    }
}

/// M-2 guard: refuse to assign a cluster id equal to (or beyond) `INDEX_FRAME_ID`.
#[inline]
pub fn check_cluster_id_available(next_cluster_id: u32) -> Result<(), String> {
    if next_cluster_id >= INDEX_FRAME_ID {
        return Err(format!(
            "resource limit: cluster count reached reserved INDEX_FRAME_ID ({:#010x})",
            INDEX_FRAME_ID
        ));
    }
    Ok(())
}

impl ResourceLimits {
    /// Validate footer-declared index frame lengths against `archive_len` before allocating.
    pub fn validate_index_frame_bounds(
        &self,
        archive_len: u64,
        idx_offset: u64,
        idx_comp_len: u64,
        idx_raw_len: u32,
    ) -> Result<(), String> {
        if archive_len < 36 {
            return Err("archive too small".into());
        }
        let data_end = archive_len - 28;
        if idx_comp_len == 0 {
            return Err("index frame length is zero".into());
        }
        if idx_comp_len > self.max_index_frame_bytes {
            return Err(format!(
                "resource limit: index frame compressed size {} B exceeds limit {} B",
                idx_comp_len, self.max_index_frame_bytes
            ));
        }
        if (idx_raw_len as u64) > self.max_index_raw_bytes {
            return Err(format!(
                "resource limit: index frame declared raw size {} B exceeds limit {} B",
                idx_raw_len, self.max_index_raw_bytes
            ));
        }
        let end = idx_offset
            .checked_add(idx_comp_len)
            .ok_or_else(|| "index frame offset+length overflow".to_string())?;
        if end > data_end {
            return Err("index frame out of bounds".into());
        }
        Ok(())
    }

    /// Validate a single cluster descriptor before allocating/seeking.
    pub fn validate_cluster_descriptor(
        &self,
        cluster_id: usize,
        cd: &ClusterDescriptor,
        archive_len: u64,
    ) -> Result<(), String> {
        let data_end = archive_len.saturating_sub(28);
        if (cd.compressed_len as u64) > self.max_cluster_comp_bytes {
            return Err(format!(
                "resource limit: cluster {} compressed size {} B exceeds limit {} B",
                cluster_id, cd.compressed_len, self.max_cluster_comp_bytes
            ));
        }
        if (cd.uncompressed_len as u64) > self.max_cluster_uncomp_bytes {
            return Err(format!(
                "resource limit: cluster {} uncompressed size {} B exceeds limit {} B",
                cluster_id, cd.uncompressed_len, self.max_cluster_uncomp_bytes
            ));
        }
        let end = cd
            .file_offset
            .checked_add(cd.compressed_len as u64)
            .ok_or_else(|| format!("cluster {} offset+length overflow", cluster_id))?;
        if end > data_end {
            return Err(format!("cluster {} frame out of archive bounds", cluster_id));
        }
        Ok(())
    }

    /// Validate a decoded archive index against file count, path/symlink lengths,
    /// total uncompressed bytes, and cluster frame bounds.
    pub fn validate_index(&self, index: &ArchiveIndex, archive_len: u64) -> Result<(), String> {
        if index.files.len() > self.max_files {
            return Err(format!(
                "resource limit: archive file count {} exceeds limit {}",
                index.files.len(),
                self.max_files
            ));
        }
        let mut total_uncomp: u64 = 0;
        for (i, f) in index.files.iter().enumerate() {
            if f.path.len() > self.max_path_bytes {
                return Err(format!(
                    "resource limit: entry {} path length {} B exceeds limit {} B",
                    i,
                    f.path.len(),
                    self.max_path_bytes
                ));
            }
            if (f.mode & crate::MODE_TYPE_MASK) == crate::MODE_TYPE_SYMLINK
                && f.original_size > self.max_symlink_target_bytes
            {
                return Err(format!(
                    "resource limit: symlink '{}' target length {} B exceeds limit {} B",
                    f.path, f.original_size, self.max_symlink_target_bytes
                ));
            }
            total_uncomp = total_uncomp
                .checked_add(f.original_size)
                .ok_or_else(|| "resource limit: total uncompressed bytes overflow".to_string())?;
            if total_uncomp > self.max_total_uncompressed_bytes {
                return Err(format!(
                    "resource limit: total uncompressed size {} B exceeds limit {} B",
                    total_uncomp, self.max_total_uncompressed_bytes
                ));
            }
        }
        if index.clusters.len() >= INDEX_FRAME_ID as usize {
            return Err(format!(
                "resource limit: cluster count {} reaches reserved INDEX_FRAME_ID ({:#010x})",
                index.clusters.len(),
                INDEX_FRAME_ID
            ));
        }
        for (cid, cd) in index.clusters.iter().enumerate() {
            self.validate_cluster_descriptor(cid, cd, archive_len)?;
        }
        Ok(())
    }
}

/// Options controlling hardened unpack behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnpackOptions {
    /// If `false` (default), refuse to overwrite pre-existing files or symlinks
    /// at destination paths. If `true`, replace existing files/symlinks.
    pub overwrite: bool,
}

impl Default for UnpackOptions {
    fn default() -> Self {
        Self { overwrite: false }
    }
}

/// Result and path-fidelity diagnostics returned by `unpack_path_with_options`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct UnpackReport {
    pub files_unpacked: usize,
    pub case_collisions: Vec<(String, String)>,
    pub unicode_collisions: Vec<(String, String)>,
}

/// Minimal zero-dependency Unicode folding helper for detecting NFC/NFD-style
/// collisions on common Latin combining marks and compatibility variants
/// (macOS HFS+/APFS vs Linux ext4 fidelity warnings).
fn unicode_collision_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        // Collapse common base + combining acute/grave/circumflex/tilde/diaeresis/ring/cedilla
        // sequences to their precomposed lowercase equivalent.
        if i + 1 < chars.len() {
            let next = chars[i + 1];
            let composed = match (ch.to_ascii_lowercase(), next) {
                ('a', '\u{0300}') => Some('à'),
                ('a', '\u{0301}') => Some('á'),
                ('a', '\u{0302}') => Some('â'),
                ('a', '\u{0303}') => Some('ã'),
                ('a', '\u{0308}') => Some('ä'),
                ('a', '\u{030A}') => Some('å'),
                ('c', '\u{0327}') => Some('ç'),
                ('e', '\u{0300}') => Some('è'),
                ('e', '\u{0301}') => Some('é'),
                ('e', '\u{0302}') => Some('ê'),
                ('e', '\u{0308}') => Some('ë'),
                ('i', '\u{0300}') => Some('ì'),
                ('i', '\u{0301}') => Some('í'),
                ('i', '\u{0302}') => Some('î'),
                ('i', '\u{0308}') => Some('ï'),
                ('n', '\u{0303}') => Some('ñ'),
                ('o', '\u{0300}') => Some('ò'),
                ('o', '\u{0301}') => Some('ó'),
                ('o', '\u{0302}') => Some('ô'),
                ('o', '\u{0303}') => Some('õ'),
                ('o', '\u{0308}') => Some('ö'),
                ('u', '\u{0300}') => Some('ù'),
                ('u', '\u{0301}') => Some('ú'),
                ('u', '\u{0302}') => Some('û'),
                ('u', '\u{0308}') => Some('ü'),
                ('y', '\u{0301}') => Some('ý'),
                ('y', '\u{0308}') => Some('ÿ'),
                _ => None,
            };
            if let Some(c) = composed {
                out.push(c);
                i += 2;
                continue;
            }
        }
        // Strip zero-width format chars and fold fullwidth ASCII forms.
        if matches!(ch, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}') {
            i += 1;
            continue;
        }
        let mapped = match ch {
            '\u{FF01}'..='\u{FF5E}' => char::from_u32(ch as u32 - 0xFEE0).unwrap_or(ch),
            '\u{00A0}' => ' ',
            other => other,
        };
        for lc in mapped.to_lowercase() {
            out.push(lc);
        }
        i += 1;
    }
    out
}

/// Detect case-insensitive and Unicode NFC/NFD/fullwidth path collisions among
/// normalized archive entry paths.
///
/// Returns `(case_collisions, unicode_collisions)` where each pair is
/// `(first_path, colliding_path)`. Pairs already reported as exact case
/// collisions are not duplicated in `unicode_collisions`.
pub fn detect_path_collisions(paths: &[String]) -> (Vec<(String, String)>, Vec<(String, String)>) {
    let mut seen_case: HashMap<String, &str> = HashMap::with_capacity(paths.len());
    let mut seen_unicode: HashMap<String, &str> = HashMap::with_capacity(paths.len());
    let mut case_collisions = Vec::new();
    let mut unicode_collisions = Vec::new();

    for path in paths {
        let lower = path.to_lowercase();
        let mut reported_case = false;
        if let Some(&first) = seen_case.get(&lower) {
            if first != path.as_str() {
                case_collisions.push((first.to_string(), path.clone()));
                reported_case = true;
            }
        } else {
            seen_case.insert(lower, path.as_str());
        }

        let ukey = unicode_collision_key(path);
        if let Some(&first) = seen_unicode.get(&ukey) {
            if first != path.as_str() && !reported_case {
                unicode_collisions.push((first.to_string(), path.clone()));
            }
        } else {
            seen_unicode.insert(ukey, path.as_str());
        }
    }

    (case_collisions, unicode_collisions)
}
