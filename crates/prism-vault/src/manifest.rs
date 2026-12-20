#![forbid(unsafe_code)]

//! Manifest v1 (`PRISM_VAULT_MANIFEST_V1`) and v2 (`PRISM_VAULT_MANIFEST_V2`)
//! deterministic serialization, parsing, path safety, and content IDs.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

use prism_isa::{hex_sha256, Sha256};

use crate::cdc::{CdcConfig, CDC_ALGO_ID};
use crate::{Manifest, ManifestEntry, Result, SnapshotId, VaultError};

pub(crate) const MANIFEST_V1_HEADER: &str = "PRISM_VAULT_MANIFEST_V1";
pub(crate) const MANIFEST_V2_HEADER: &str = "PRISM_VAULT_MANIFEST_V2";
pub(crate) const PACK_ID_V2_DOMAIN: &[u8] = b"prism-vault-pack-v2\0";
pub(crate) const PACK_ID_V7_DOMAIN: &[u8] = b"prism-vault-pack-v7\0";

/// Reference to one content-addressed chunk in exact stream order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRef {
    pub sha256: [u8; 32],
    pub len: u64,
}

/// Representation of a file inside a v2 manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileRepr {
    /// Raw file bytes split with FastCDC (0 chunks for a 0-byte file).
    Raw,
    /// Post-peel canonical streams + content-addressed `PVCR\x01` replay recipe.
    Peeled { recipe: ChunkRef },
}

/// One file entry in a v2 manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestV2Entry {
    pub path: String,
    pub sha256: String,
    pub mode: u32,
    pub size: u64,
    pub mtime: u64,
    pub repr: FileRepr,
    /// Representative pack id (for single-chunk raw files, the exact pack
    /// holding that chunk; for multi-chunk/peeled files, the first chunk's
    /// pack or this snapshot's own pack).
    pub pack_id: String,
    /// Representative pack entry path inside `pack_id`.
    pub pack_path: String,
    /// Ordered chunk references covering raw bytes (for `Raw`) or all
    /// canonical streams/gap/deflate-recipe chunks (for `Peeled`).
    pub chunks: Vec<ChunkRef>,
}

impl ManifestV2Entry {
    pub fn to_v1_compat(&self) -> ManifestEntry {
        ManifestEntry {
            path: self.path.clone(),
            sha256: self.sha256.clone(),
            mode: self.mode,
            size: self.size,
            mtime: self.mtime,
            pack_id: self.pack_id.clone(),
            pack_path: self.pack_path.clone(),
        }
    }

    pub fn is_peeled(&self) -> bool {
        matches!(self.repr, FileRepr::Peeled { .. })
    }
}

/// A parsed, id-verified v2 manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestV2 {
    pub parent: Option<SnapshotId>,
    pub label: String,
    pub pack_id: String,
    pub cdc_config: CdcConfig,
    pub peeling_enabled: bool,
    /// Number of new unique chunks physically written to this snapshot's pack.
    pub packed_chunks: usize,
    /// Number of distinct chunk hashes referenced by this snapshot.
    pub unique_chunks: usize,
    /// Chunk reference occurrences in this snapshot not packed in its pack.
    pub reused_chunks: usize,
    pub peeled_files: usize,
    pub raw_files: usize,
    pub entries: Vec<ManifestV2Entry>,
}

impl ManifestV2 {
    pub fn to_v1_compat(&self) -> Manifest {
        Manifest {
            parent: self.parent.clone(),
            label: self.label.clone(),
            pack_id: self.pack_id.clone(),
            packed_files: self.packed_chunks,
            entries: self.entries.iter().map(|e| e.to_v1_compat()).collect(),
        }
    }
}

pub(crate) enum ParsedManifest {
    V1(Manifest),
    V2(ManifestV2),
}

impl ParsedManifest {
    pub fn parent(&self) -> &Option<SnapshotId> {
        match self {
            ParsedManifest::V1(m) => &m.parent,
            ParsedManifest::V2(m) => &m.parent,
        }
    }

    pub fn pack_id(&self) -> &str {
        match self {
            ParsedManifest::V1(m) => &m.pack_id,
            ParsedManifest::V2(m) => &m.pack_id,
        }
    }

    pub fn to_v1_compat(&self) -> Manifest {
        match self {
            ParsedManifest::V1(m) => m.clone(),
            ParsedManifest::V2(m) => m.to_v1_compat(),
        }
    }
}

// ---------------------------------------------------------------------------
// Hex, percent-escaping, and path safety helpers
// ---------------------------------------------------------------------------

pub(crate) fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn decode_hex64(s: &str) -> Result<[u8; 32]> {
    if !is_hex64(s) {
        return Err(VaultError::InvalidManifest(format!(
            "not a hex64 digest: {s:?}"
        )));
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)
            .map_err(|_| VaultError::InvalidManifest(format!("bad hex in digest: {s:?}")))?;
    }
    Ok(out)
}

pub(crate) fn escape_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-' | b'/' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

pub(crate) fn unescape(s: &str) -> Result<Vec<u8>> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err(VaultError::InvalidManifest(format!(
                        "truncated % escape in {s:?}"
                    )));
                }
                let hi = (bytes[i + 1] as char)
                    .to_digit(16)
                    .ok_or_else(|| VaultError::InvalidManifest(format!("bad % escape in {s:?}")))?;
                let lo = (bytes[i + 2] as char)
                    .to_digit(16)
                    .ok_or_else(|| VaultError::InvalidManifest(format!("bad % escape in {s:?}")))?;
                out.push((hi * 16 + lo) as u8);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    Ok(out)
}

pub(crate) fn unescape_to_string(s: &str) -> Result<String> {
    let bytes = unescape(s)?;
    String::from_utf8(bytes)
        .map_err(|_| VaultError::InvalidManifest(format!("escaped field is not UTF-8: {s:?}")))
}

/// Validate a logical relative path from a manifest/scanned tree and return it
/// as a `PathBuf`. Rejects absolute paths, `..`, `.` components, empty paths,
/// and backslashes.
pub(crate) fn safe_rel_path(path: &str) -> Result<PathBuf> {
    if path.is_empty() {
        return Err(VaultError::InvalidPath("empty path".to_string()));
    }
    if path.contains('\\') || path.contains('\0') {
        return Err(VaultError::InvalidPath(format!(
            "path contains '\\' or NUL: {path:?}"
        )));
    }
    let p = Path::new(path);
    if p.is_absolute() {
        return Err(VaultError::InvalidPath(format!("absolute path: {path:?}")));
    }
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(VaultError::InvalidPath(format!(
                "unsafe component in path: {path:?}"
            )));
        }
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(VaultError::InvalidPath(format!(
                    "unsafe component in path: {path:?}"
                )))
            }
        }
    }
    Ok(p.to_path_buf())
}

// ---------------------------------------------------------------------------
// Content IDs
// ---------------------------------------------------------------------------

pub(crate) fn compute_snapshot_id(parent: &Option<SnapshotId>, manifest_bytes: &[u8]) -> SnapshotId {
    let parent_digest = match parent {
        Some(p) => decode_hex64(p.as_str()).unwrap_or([0u8; 32]),
        None => [0u8; 32],
    };
    let mut h = Sha256::new();
    h.update(&parent_digest);
    h.update(manifest_bytes);
    SnapshotId(hex_sha256(&h.finalize()))
}

pub(crate) fn compute_pack_id_v2(
    parent: &Option<SnapshotId>,
    packed: &[(String, [u8; 32])], // (pack_entry_path, chunk_digest)
) -> String {
    let parent_digest = match parent {
        Some(p) => decode_hex64(p.as_str()).unwrap_or([0u8; 32]),
        None => [0u8; 32],
    };
    let mut h = Sha256::new();
    h.update(PACK_ID_V2_DOMAIN);
    h.update(&parent_digest);
    for (path, digest) in packed {
        h.update(path.as_bytes());
        h.update(&[0u8]);
        h.update(digest);
    }
    hex_sha256(&h.finalize())
}

pub(crate) fn compute_pack_id_v7(
    parent: &Option<SnapshotId>,
    packed: &[(String, [u8; 32])],
    level: u8,
) -> String {
    let parent_digest = match parent {
        Some(p) => decode_hex64(p.as_str()).unwrap_or([0u8; 32]),
        None => [0u8; 32],
    };
    let mut h = Sha256::new();
    h.update(PACK_ID_V7_DOMAIN);
    h.update(&[level]);
    h.update(&parent_digest);
    for (path, digest) in packed {
        h.update(path.as_bytes());
        h.update(&[0u8]);
        h.update(digest);
    }
    hex_sha256(&h.finalize())
}

// ---------------------------------------------------------------------------
// Manifest v1 serialization & parsing (backward-compatible)
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) fn serialize_manifest_v1(m: &Manifest) -> Vec<u8> {
    let mut out = String::new();
    out.push_str(MANIFEST_V1_HEADER);
    out.push('\n');
    match &m.parent {
        Some(p) => out.push_str(&format!("parent {}\n", p.as_str())),
        None => out.push_str("parent -\n"),
    }
    if m.label.is_empty() {
        out.push_str("label -\n");
    } else {
        out.push_str(&format!("label {}\n", escape_bytes(m.label.as_bytes())));
    }
    out.push_str(&format!("pack {}\n", m.pack_id));
    out.push_str(&format!("files {}\n", m.entries.len()));
    out.push_str(&format!("packed_files {}\n", m.packed_files));
    for e in &m.entries {
        out.push_str(&format!(
            "F {} {} {} {} {} {} {}\n",
            e.sha256,
            e.mode,
            e.size,
            e.mtime,
            e.pack_id,
            escape_bytes(e.pack_path.as_bytes()),
            escape_bytes(e.path.as_bytes()),
        ));
    }
    out.into_bytes()
}

pub(crate) fn parse_manifest_v1(bytes: &[u8]) -> Result<Manifest> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| VaultError::InvalidManifest("manifest is not UTF-8".to_string()))?;
    let lines: Vec<&str> = text.lines().collect();
    let bad = |msg: &str| VaultError::InvalidManifest(msg.to_string());
    if lines.len() < 6 || lines[0] != MANIFEST_V1_HEADER {
        return Err(bad("missing PRISM_VAULT_MANIFEST_V1 header"));
    }
    let field = |idx: usize, name: &str| -> Result<&str> {
        let line = lines
            .get(idx)
            .ok_or_else(|| bad(&format!("missing {name} line")))?;
        line.strip_prefix(name)
            .and_then(|r| r.strip_prefix(' '))
            .ok_or_else(|| bad(&format!("malformed {name} line: {line:?}")))
    };
    let parent_raw = field(1, "parent")?;
    let parent = if parent_raw == "-" {
        None
    } else if is_hex64(parent_raw) {
        Some(SnapshotId(parent_raw.to_ascii_lowercase()))
    } else {
        return Err(bad(&format!("bad parent id: {parent_raw:?}")));
    };
    let label_raw = field(2, "label")?;
    let label = if label_raw == "-" {
        String::new()
    } else {
        unescape_to_string(label_raw)?
    };
    let pack_id = field(3, "pack")?.to_ascii_lowercase();
    if !is_hex64(&pack_id) {
        return Err(bad("bad pack id in header"));
    }
    let parse_count = |idx: usize, name: &str| -> Result<usize> {
        let raw = field(idx, name)?;
        raw.parse::<usize>()
            .map_err(|_| bad(&format!("bad {name} count: {raw:?}")))
    };
    let file_count = parse_count(4, "files")?;
    let packed_files = parse_count(5, "packed_files")?;
    if lines.len() != 6 + file_count {
        return Err(bad(&format!(
            "line count {} does not match files {file_count}",
            lines.len()
        )));
    }
    let mut entries = Vec::with_capacity(file_count);
    let mut seen_paths = HashSet::new();
    let mut prev_path: Option<String> = None;
    for line in &lines[6..] {
        let parts: Vec<&str> = line.split(' ').collect();
        if parts.len() != 8 || parts[0] != "F" {
            return Err(bad(&format!("malformed F line: {line:?}")));
        }
        let sha = parts[1].to_ascii_lowercase();
        if !is_hex64(&sha) {
            return Err(bad(&format!("bad file sha256: {:?}", parts[1])));
        }
        let mode: u32 = parts[2]
            .parse()
            .map_err(|_| bad(&format!("bad mode: {:?}", parts[2])))?;
        let size: u64 = parts[3]
            .parse()
            .map_err(|_| bad(&format!("bad size: {:?}", parts[3])))?;
        let mtime: u64 = parts[4]
            .parse()
            .map_err(|_| bad(&format!("bad mtime: {:?}", parts[4])))?;
        let entry_pack = parts[5].to_ascii_lowercase();
        if !is_hex64(&entry_pack) {
            return Err(bad(&format!("bad entry pack id: {:?}", parts[5])));
        }
        let pack_path = unescape_to_string(parts[6])?;
        let path = unescape_to_string(parts[7])?;
        safe_rel_path(&path)?;
        safe_rel_path(&pack_path)?;
        if !seen_paths.insert(path.clone()) {
            return Err(bad(&format!("duplicate path in manifest: {path:?}")));
        }
        if let Some(prev) = &prev_path {
            if path <= *prev {
                return Err(bad(&format!("entries not sorted by path at {path:?}")));
            }
        }
        prev_path = Some(path.clone());
        entries.push(ManifestEntry {
            path,
            sha256: sha,
            mode,
            size,
            mtime,
            pack_id: entry_pack,
            pack_path,
        });
    }
    Ok(Manifest {
        parent,
        label,
        pack_id,
        packed_files,
        entries,
    })
}

// ---------------------------------------------------------------------------
// Manifest v2 serialization & parsing
// ---------------------------------------------------------------------------

pub(crate) fn serialize_manifest_v2(m: &ManifestV2) -> Vec<u8> {
    let mut out = String::new();
    out.push_str(MANIFEST_V2_HEADER);
    out.push('\n');
    match &m.parent {
        Some(p) => out.push_str(&format!("parent {}\n", p.as_str())),
        None => out.push_str("parent -\n"),
    }
    if m.label.is_empty() {
        out.push_str("label -\n");
    } else {
        out.push_str(&format!("label {}\n", escape_bytes(m.label.as_bytes())));
    }
    out.push_str(&format!("pack {}\n", m.pack_id));
    out.push_str(&format!(
        "cdc {CDC_ALGO_ID} {} {} {}\n",
        m.cdc_config.min_chunk, m.cdc_config.avg_chunk, m.cdc_config.max_chunk
    ));
    out.push_str(&format!("peel {}\n", u8::from(m.peeling_enabled)));
    out.push_str(&format!("files {}\n", m.entries.len()));
    out.push_str(&format!("packed_chunks {}\n", m.packed_chunks));
    out.push_str(&format!("unique_chunks {}\n", m.unique_chunks));
    out.push_str(&format!("reused_chunks {}\n", m.reused_chunks));
    out.push_str(&format!("peeled_files {}\n", m.peeled_files));
    out.push_str(&format!("raw_files {}\n", m.raw_files));
    for e in &m.entries {
        let (repr_tag, recipe_sha, recipe_len) = match &e.repr {
            FileRepr::Raw => ("raw", "-".to_string(), 0u64),
            FileRepr::Peeled { recipe } => ("peel", hex_sha256(&recipe.sha256), recipe.len),
        };
        out.push_str(&format!(
            "F {} {} {} {} {} {} {} {} {} {} {}\n",
            e.sha256,
            e.mode,
            e.size,
            e.mtime,
            repr_tag,
            e.pack_id,
            escape_bytes(e.pack_path.as_bytes()),
            e.chunks.len(),
            recipe_sha,
            recipe_len,
            escape_bytes(e.path.as_bytes()),
        ));
        for c in &e.chunks {
            out.push_str(&format!("C {} {}\n", hex_sha256(&c.sha256), c.len));
        }
    }
    out.into_bytes()
}

pub(crate) fn parse_manifest_v2(bytes: &[u8]) -> Result<ManifestV2> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| VaultError::InvalidManifest("manifest is not UTF-8".to_string()))?;
    let lines: Vec<&str> = text.lines().collect();
    let bad = |msg: &str| VaultError::InvalidManifest(msg.to_string());
    if lines.len() < 12 || lines[0] != MANIFEST_V2_HEADER {
        return Err(bad("missing PRISM_VAULT_MANIFEST_V2 header"));
    }
    let field = |idx: usize, name: &str| -> Result<&str> {
        let line = lines
            .get(idx)
            .ok_or_else(|| bad(&format!("missing {name} line")))?;
        line.strip_prefix(name)
            .and_then(|r| r.strip_prefix(' '))
            .ok_or_else(|| bad(&format!("malformed {name} line: {line:?}")))
    };
    let parent_raw = field(1, "parent")?;
    let parent = if parent_raw == "-" {
        None
    } else if is_hex64(parent_raw) {
        Some(SnapshotId(parent_raw.to_ascii_lowercase()))
    } else {
        return Err(bad(&format!("bad parent id: {parent_raw:?}")));
    };
    let label_raw = field(2, "label")?;
    let label = if label_raw == "-" {
        String::new()
    } else {
        unescape_to_string(label_raw)?
    };
    let pack_id = field(3, "pack")?.to_ascii_lowercase();
    if !is_hex64(&pack_id) {
        return Err(bad("bad pack id in header"));
    }
    let cdc_parts: Vec<&str> = field(4, "cdc")?.split(' ').collect();
    if cdc_parts.len() != 4 || cdc_parts[0] != CDC_ALGO_ID {
        return Err(bad(&format!("unsupported cdc line: {:?}", lines[4])));
    }
    let cdc_config = CdcConfig {
        min_chunk: cdc_parts[1]
            .parse()
            .map_err(|_| bad("bad cdc min_chunk"))?,
        avg_chunk: cdc_parts[2]
            .parse()
            .map_err(|_| bad("bad cdc avg_chunk"))?,
        max_chunk: cdc_parts[3]
            .parse()
            .map_err(|_| bad("bad cdc max_chunk"))?,
    };
    cdc_config
        .validate()
        .map_err(|e| bad(&format!("invalid cdc config: {e}")))?;
    let peeling_enabled = match field(5, "peel")? {
        "0" => false,
        "1" => true,
        other => return Err(bad(&format!("bad peel flag: {other:?}"))),
    };
    let parse_count = |idx: usize, name: &str| -> Result<usize> {
        let raw = field(idx, name)?;
        raw.parse::<usize>()
            .map_err(|_| bad(&format!("bad {name} count: {raw:?}")))
    };
    let file_count = parse_count(6, "files")?;
    let packed_chunks = parse_count(7, "packed_chunks")?;
    let unique_chunks = parse_count(8, "unique_chunks")?;
    let reused_chunks = parse_count(9, "reused_chunks")?;
    let peeled_files = parse_count(10, "peeled_files")?;
    let raw_files = parse_count(11, "raw_files")?;

    let mut entries = Vec::with_capacity(file_count);
    let mut seen_paths = HashSet::new();
    let mut prev_path: Option<String> = None;
    let mut idx = 12usize;
    let mut actual_peeled = 0usize;
    let mut actual_raw = 0usize;

    for _ in 0..file_count {
        let line = lines
            .get(idx)
            .ok_or_else(|| bad("unexpected EOF reading F entry"))?;
        idx += 1;
        let parts: Vec<&str> = line.split(' ').collect();
        if parts.len() != 12 || parts[0] != "F" {
            return Err(bad(&format!("malformed v2 F line: {line:?}")));
        }
        let sha = parts[1].to_ascii_lowercase();
        if !is_hex64(&sha) {
            return Err(bad(&format!("bad file sha256: {:?}", parts[1])));
        }
        let mode: u32 = parts[2]
            .parse()
            .map_err(|_| bad(&format!("bad mode: {:?}", parts[2])))?;
        let size: u64 = parts[3]
            .parse()
            .map_err(|_| bad(&format!("bad size: {:?}", parts[3])))?;
        let mtime: u64 = parts[4]
            .parse()
            .map_err(|_| bad(&format!("bad mtime: {:?}", parts[4])))?;
        let repr_tag = parts[5];
        let entry_pack = parts[6].to_ascii_lowercase();
        if !is_hex64(&entry_pack) {
            return Err(bad(&format!("bad entry pack id: {:?}", parts[6])));
        }
        let pack_path = unescape_to_string(parts[7])?;
        let chunk_count: usize = parts[8]
            .parse()
            .map_err(|_| bad(&format!("bad chunk count: {:?}", parts[8])))?;
        let recipe_sha_raw = parts[9];
        let recipe_len: u64 = parts[10]
            .parse()
            .map_err(|_| bad(&format!("bad recipe len: {:?}", parts[10])))?;
        let path = unescape_to_string(parts[11])?;
        safe_rel_path(&path)?;
        safe_rel_path(&pack_path)?;
        if !seen_paths.insert(path.clone()) {
            return Err(bad(&format!("duplicate path in manifest: {path:?}")));
        }
        if let Some(prev) = &prev_path {
            if path <= *prev {
                return Err(bad(&format!("entries not sorted by path at {path:?}")));
            }
        }
        prev_path = Some(path.clone());

        let repr = match repr_tag {
            "raw" => {
                if recipe_sha_raw != "-" || recipe_len != 0 {
                    return Err(bad("raw entry must not carry a recipe"));
                }
                actual_raw += 1;
                FileRepr::Raw
            }
            "peel" => {
                if !is_hex64(recipe_sha_raw) || recipe_len == 0 {
                    return Err(bad("peel entry missing valid recipe ref"));
                }
                actual_peeled += 1;
                FileRepr::Peeled {
                    recipe: ChunkRef {
                        sha256: decode_hex64(&recipe_sha_raw.to_ascii_lowercase())?,
                        len: recipe_len,
                    },
                }
            }
            other => return Err(bad(&format!("unknown repr tag: {other:?}"))),
        };

        let mut chunks = Vec::with_capacity(chunk_count.min(4096));
        let mut raw_sum = 0u64;
        for _ in 0..chunk_count {
            let cline = lines
                .get(idx)
                .ok_or_else(|| bad("unexpected EOF reading C chunk ref"))?;
            idx += 1;
            let cparts: Vec<&str> = cline.split(' ').collect();
            if cparts.len() != 3 || cparts[0] != "C" {
                return Err(bad(&format!("malformed C line: {cline:?}")));
            }
            let csha = decode_hex64(&cparts[1].to_ascii_lowercase())?;
            let clen: u64 = cparts[2]
                .parse()
                .map_err(|_| bad(&format!("bad chunk len: {:?}", cparts[2])))?;
            raw_sum = raw_sum
                .checked_add(clen)
                .ok_or_else(|| bad("chunk length sum overflow"))?;
            chunks.push(ChunkRef {
                sha256: csha,
                len: clen,
            });
        }
        if matches!(repr, FileRepr::Raw) && raw_sum != size {
            return Err(bad(&format!(
                "raw chunk lengths sum ({raw_sum}) != file size ({size}) for {path:?}"
            )));
        }

        entries.push(ManifestV2Entry {
            path,
            sha256: sha,
            mode,
            size,
            mtime,
            repr,
            pack_id: entry_pack,
            pack_path,
            chunks,
        });
    }
    if idx != lines.len() {
        return Err(bad(&format!(
            "trailing lines in manifest v2 ({} > {idx})",
            lines.len()
        )));
    }
    if actual_peeled != peeled_files || actual_raw != raw_files {
        return Err(bad(
            "manifest v2 peeled_files/raw_files header mismatch",
        ));
    }
    Ok(ManifestV2 {
        parent,
        label,
        pack_id,
        cdc_config,
        peeling_enabled,
        packed_chunks,
        unique_chunks,
        reused_chunks,
        peeled_files,
        raw_files,
        entries,
    })
}

pub(crate) fn parse_manifest_any(bytes: &[u8]) -> Result<ParsedManifest> {
    let first_line = bytes
        .split(|&b| b == b'\n')
        .next()
        .and_then(|l| std::str::from_utf8(l).ok())
        .map(|s| s.trim_end_matches('\r'));
    match first_line {
        Some(MANIFEST_V1_HEADER) => Ok(ParsedManifest::V1(parse_manifest_v1(bytes)?)),
        Some(MANIFEST_V2_HEADER) => Ok(ParsedManifest::V2(parse_manifest_v2(bytes)?)),
        Some(other) => Err(VaultError::InvalidManifest(format!(
            "unknown manifest header: {other:?}"
        ))),
        None => Err(VaultError::InvalidManifest(
            "empty or non-UTF-8 manifest header".to_string(),
        )),
    }
}
