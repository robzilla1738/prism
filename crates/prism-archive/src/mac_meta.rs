#![forbid(unsafe_code)]

//! Faithful macOS/Unix metadata capture and restore without `unsafe` or external crates.
//!
//! Captures (and emits into the optional `PMX1` `ArchiveIndex` trailer only when present,
//! leaving plain portable `.pzm` archives byte-identical with `0` extra bytes):
//! - Full signed `(i64 sec, u32 nsec)` modification timestamps (incl. pre-1970 & symlinks)
//! - Non-empty directory modes, timestamps, and xattrs (restored bottom-up)
//! - Hardlink groups (`(st_dev, st_ino)` deduped; restored via `fs::hard_link`)
//! - Sparse file extent detection & hole-preserving restore (`set_len` + `seek`)
//! - Extended attributes (`com.apple.ResourceFork`, `FinderInfo`, `_kMDItemUserTags`, `user.*`),
//!   skipping transient OS `com.apple.provenance`
//! - Strict ACL detection under `--strict-mac-meta` (fails loudly instead of silently dropping)

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, SystemTime};

use prism_isa::Sha256;
use prism_vm::archive_reader::{ExtDirMeta, ExtFileMeta, ExtMetadataTable, ExtXattr, SparseExtent};

const SPARSE_CHUNK: usize = 4096;
const MAX_IN_MEM_SPARSE_BYTES: u64 = 256 * 1024 * 1024;

/// Convert Unix `(sec, nsec)` (including negative pre-1970 timestamps) to `SystemTime`.
pub fn unix_ns_to_system_time(sec: i64, nsec: u32) -> SystemTime {
    let n = (nsec.min(999_999_999)) as i128;
    let total = (sec as i128) * 1_000_000_000 + n;
    if total >= 0 {
        let s = (total / 1_000_000_000) as u64;
        let ns = (total % 1_000_000_000) as u32;
        SystemTime::UNIX_EPOCH + Duration::new(s, ns)
    } else {
        let abs = -total;
        let s = (abs / 1_000_000_000) as u64;
        let ns = (abs % 1_000_000_000) as u32;
        SystemTime::UNIX_EPOCH - Duration::new(s, ns)
    }
}

/// Read signed `(sec, nsec)` modification timestamp and POSIX mode from filesystem metadata.
pub fn metadata_mode_mtime_ns(md: &fs::Metadata) -> (u32, i64, u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let ns = (md.mtime_nsec().clamp(0, 999_999_999)) as u32;
        (md.mode(), md.mtime(), ns)
    }
    #[cfg(not(unix))]
    {
        let (sec, ns) = md
            .modified()
            .ok()
            .and_then(|t| match t.duration_since(SystemTime::UNIX_EPOCH) {
                Ok(d) => Some((d.as_secs() as i64, d.subsec_nanos())),
                Err(e) => {
                    let d = e.duration();
                    let ns = d.subsec_nanos();
                    if ns == 0 {
                        Some((-(d.as_secs() as i64), 0))
                    } else {
                        Some((-(d.as_secs() as i64) - 1, 1_000_000_000 - ns))
                    }
                }
            })
            .unwrap_or((0, 0));
        (0o100644, sec, ns)
    }
}

/// Stable `(st_dev, st_ino)` identity for hardlink deduplication on Unix when `nlink > 1`.
#[cfg(unix)]
pub fn hardlink_key(md: &fs::Metadata) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    if md.nlink() > 1 {
        Some((md.dev(), md.ino()))
    } else {
        None
    }
}

#[cfg(not(unix))]
pub fn hardlink_key(_md: &fs::Metadata) -> Option<(u64, u64)> {
    None
}

/// Return true if a regular file is physically sparse (`st_blocks * 512 < st_size`).
#[cfg(unix)]
pub fn is_likely_sparse(md: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    let len = md.len();
    len >= SPARSE_CHUNK as u64 && md.blocks().saturating_mul(512) < len
}

#[cfg(not(unix))]
pub fn is_likely_sparse(_md: &fs::Metadata) -> bool {
    false
}

/// Scan a sparse file in `4 KiB` blocks, producing `(logical_size, non_zero_extents, packed_data, logical_sha256)`.
/// Returns `None` if no significant zero hole is found (so ordinary dense files take the standard path).
pub fn read_sparse_extents(
    path: &Path,
    logical_size: u64,
) -> std::io::Result<Option<(Vec<SparseExtent>, Vec<u8>, [u8; 32])>> {
    let mut f = File::open(path)?;
    let mut buf = vec![0u8; SPARSE_CHUNK];
    let mut extents: Vec<SparseExtent> = Vec::new();
    let mut packed: Vec<u8> = Vec::new();
    let mut hasher = Sha256::new();
    let mut offset = 0u64;
    let mut total_zero_bytes = 0u64;

    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let slice = &buf[..n];
        hasher.update(slice);
        if slice.iter().all(|&b| b == 0) {
            total_zero_bytes += n as u64;
        } else {
            // Trim trailing zeros inside a partially populated block to save bytes.
            let mut end = n;
            while end > 0 && slice[end - 1] == 0 {
                end -= 1;
            }
            if let Some(last) = extents.last_mut() {
                if last.offset + last.len == offset {
                    last.len += end as u64;
                    packed.extend_from_slice(&slice[..end]);
                    offset += n as u64;
                    continue;
                }
            }
            extents.push(SparseExtent {
                offset,
                len: end as u64,
            });
            packed.extend_from_slice(&slice[..end]);
        }
        offset += n as u64;
    }

    if offset != logical_size || total_zero_bytes < SPARSE_CHUNK as u64 {
        return Ok(None);
    }
    Ok(Some((extents, packed, hasher.finalize())))
}

/// Expand concatenated extent payload back into full logical bytes (for `verify` / `cat` / in-memory eval).
pub fn expand_sparse_bytes(
    logical_size: u64,
    extents: &[SparseExtent],
    packed: &[u8],
) -> Result<Vec<u8>, String> {
    if logical_size > MAX_IN_MEM_SPARSE_BYTES {
        return Err("sparse logical size exceeds in-memory expansion cap (256 MiB)".to_string());
    }
    let size_usize = usize::try_from(logical_size).map_err(|_| "sparse logical size overflow")?;
    let mut out = vec![0u8; size_usize];
    let mut src = 0usize;
    for ex in extents {
        let off = usize::try_from(ex.offset).map_err(|_| "sparse extent offset overflow")?;
        let len = usize::try_from(ex.len).map_err(|_| "sparse extent len overflow")?;
        let dst_end = off.checked_add(len).ok_or("sparse extent overflow")?;
        let src_end = src.checked_add(len).ok_or("sparse data overflow")?;
        if dst_end > out.len() || src_end > packed.len() {
            return Err("sparse extent out of bounds".to_string());
        }
        out[off..dst_end].copy_from_slice(&packed[src..src_end]);
        src = src_end;
    }
    if src != packed.len() {
        return Err("sparse trailing bytes".to_string());
    }
    Ok(out)
}

/// Verify SHA-256 of sparse logical bytes without allocating the full logical buffer in RAM.
pub fn verify_sparse_sha256(
    logical_size: u64,
    extents: &[SparseExtent],
    packed: &[u8],
    expected_sha: &[u8; 32],
) -> Result<(), String> {
    let mut hasher = Sha256::new();
    let zeros = [0u8; 65536];
    let mut cur = 0u64;
    let mut src = 0usize;
    let feed_zeros = |h: &mut Sha256, mut rem: u64| {
        while rem > 0 {
            let take = rem.min(zeros.len() as u64) as usize;
            h.update(&zeros[..take]);
            rem -= take as u64;
        }
    };
    for ex in extents {
        if ex.offset < cur {
            return Err("unsorted sparse extents".to_string());
        }
        feed_zeros(&mut hasher, ex.offset - cur);
        let len = usize::try_from(ex.len).map_err(|_| "sparse extent len overflow")?;
        let src_end = src.checked_add(len).ok_or("sparse data overflow")?;
        if src_end > packed.len() || ex.offset.checked_add(ex.len).is_none_or(|e| e > logical_size) {
            return Err("sparse extent out of bounds".to_string());
        }
        hasher.update(&packed[src..src_end]);
        src = src_end;
        cur = ex.offset + ex.len;
    }
    if src != packed.len() {
        return Err("sparse trailing bytes".to_string());
    }
    feed_zeros(&mut hasher, logical_size - cur);
    if hasher.finalize() != *expected_sha {
        return Err("sparse SHA-256 mismatch".to_string());
    }
    Ok(())
}

/// Write a sparse file preserving zero holes on APFS/ext4/ZFS by writing non-zero extents
/// BEFORE calling `set_len(logical_size)` (APFS allocates full size if `ftruncate` runs first!).
pub fn write_sparse_file_with_metadata(
    path: &Path,
    logical_size: u64,
    extents: &[SparseExtent],
    packed: &[u8],
    mode: u32,
    mtime_sec: i64,
    mtime_nsec: u32,
    xattrs: &[ExtXattr],
) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| e.to_string())?;
    let mut src = 0usize;
    for ex in extents {
        let dst_end = ex
            .offset
            .checked_add(ex.len)
            .ok_or("sparse extent offset overflow")?;
        if dst_end > logical_size {
            return Err("sparse extent exceeds logical size".to_string());
        }
        let len = usize::try_from(ex.len).map_err(|_| "sparse extent length overflow")?;
        let end = src.checked_add(len).ok_or("sparse packed offset overflow")?;
        let slice = packed.get(src..end).ok_or("sparse packed data truncated")?;
        f.seek(SeekFrom::Start(ex.offset)).map_err(|e| e.to_string())?;
        f.write_all(slice).map_err(|e| e.to_string())?;
        src = end;
    }
    if src != packed.len() {
        return Err("sparse trailing bytes".to_string());
    }
    f.set_len(logical_size).map_err(|e| e.to_string())?;
    if !xattrs.is_empty() {
        f.flush().map_err(|e| e.to_string())?;
        write_xattrs(path, xattrs, false)?;
    }
    stamp_open_file(&f, mode, mtime_sec, mtime_nsec);
    Ok(())
}

/// Apply `(sec, nsec)` modification time and mode on an already-open file descriptor.
pub fn stamp_open_file(f: &File, mode: u32, mtime_sec: i64, mtime_nsec: u32) {
    if mtime_sec != 0 || mtime_nsec != 0 {
        let when = unix_ns_to_system_time(mtime_sec, mtime_nsec);
        let _ = f.set_times(fs::FileTimes::new().set_modified(when));
    }
    let perms = mode & 0o7777;
    if perms != 0 {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = f.set_permissions(fs::Permissions::from_mode(perms));
        }
    }
}

/// Set symlink mtime on macOS via `/usr/bin/touch -h` (pure safe Rust, no `unsafe` `lutimes`).
#[cfg(target_os = "macos")]
pub fn set_symlink_mtime(path: &Path, sec: i64, nsec: u32) {
    if sec == 0 && nsec == 0 {
        return;
    }
    // Format UTC `YYYYMMDDHHMM.SS` without external crates (Howard Hinnant civil_from_days).
    let days = sec.div_euclid(86_400);
    let secs_of_day = sec.rem_euclid(86_400);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    let stamp = format!("{year:04}{m:02}{d:02}{hour:02}{minute:02}.{second:02}");
    let _ = std::process::Command::new("/usr/bin/touch")
        .env("TZ", "UTC")
        .args(["-h", "-t", &stamp, "--"])
        .arg(path)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

#[cfg(not(target_os = "macos"))]
pub fn set_symlink_mtime(_path: &Path, _sec: i64, _nsec: u32) {}

fn decode_hex_bytes(s: &str) -> Option<Vec<u8>> {
    let mut clean: Vec<u8> = Vec::with_capacity(s.len());
    for b in s.bytes() {
        if !b.is_ascii_whitespace() {
            clean.push(b);
        }
    }
    if clean.len() % 2 != 0 {
        return None;
    }
    let hex_val = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(clean.len() / 2);
    for pair in clean.chunks_exact(2) {
        out.push((hex_val(pair[0])? << 4) | hex_val(pair[1])?);
    }
    Some(out)
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Skip volatile OS bookkeeping xattrs that APFS recreates/mutates per write.
fn is_transient_xattr(name: &str) -> bool {
    name == "com.apple.provenance"
}

/// Scan all xattrs under `root` in a single `/usr/bin/xattr -rs` call (zero per-file subprocesses
/// when a tree carries no xattrs!), then fetch raw bytes for each discovered `(rel_path, attr_name)`.
#[cfg(target_os = "macos")]
pub fn read_tree_xattrs(root: &Path, strict: bool) -> Result<HashMap<String, Vec<ExtXattr>>, String> {
    let mut map: HashMap<String, Vec<ExtXattr>> = HashMap::new();
    let out = std::process::Command::new("/usr/bin/xattr")
        .args(["-r", "-s", "--"])
        .arg(root)
        .output()
        .map_err(|e| format!("failed to run /usr/bin/xattr: {e}"))?;
    if !out.status.success() {
        let msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if strict {
            return Err(format!("--strict-mac-meta: /usr/bin/xattr failed: {msg}"));
        }
        eprintln!("warning: /usr/bin/xattr -rs failed on {}: {msg}", root.display());
        return Ok(map);
    }
    let root_canon = root.to_string_lossy();
    let root_prefix = format!("{}/", root_canon.trim_end_matches('/'));
    let listing = String::from_utf8_lossy(&out.stdout);
    let mut found: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let is_single_file = root.is_file();

    for line in listing.lines() {
        let Some((p_str, attr_raw)) = line.rsplit_once(": ") else {
            continue;
        };
        let attr = attr_raw.trim();
        if attr.is_empty() || is_transient_xattr(attr) {
            continue;
        }
        let rel = if is_single_file {
            root.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        } else if let Some(r) = p_str.strip_prefix(&root_prefix) {
            r.to_string()
        } else if p_str == root_canon.trim_end_matches('/') {
            // Root directory xattrs are not stored as relative child entries.
            continue;
        } else {
            continue;
        };
        found.entry(rel).or_default().push(attr.to_string());
    }

    for (rel, mut names) in found {
        names.sort();
        names.dedup();
        let disk_path = if is_single_file {
            root.to_path_buf()
        } else {
            root.join(&rel)
        };
        let is_sym = fs::symlink_metadata(&disk_path)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false);
        let mut attrs = Vec::with_capacity(names.len());
        for name in names {
            let val = if !is_sym && name == "com.apple.ResourceFork" {
                let rsrc_path = format!("{}/..namedfork/rsrc", disk_path.to_string_lossy());
                fs::read(&rsrc_path).or_else(|_| read_single_xattr_hex(&disk_path, &name, is_sym))?
            } else {
                read_single_xattr_hex(&disk_path, &name, is_sym)?
            };
            attrs.push(ExtXattr { name, value: val });
        }
        if !attrs.is_empty() {
            map.insert(rel, attrs);
        }
    }
    Ok(map)
}

#[cfg(target_os = "macos")]
fn read_single_xattr_hex(path: &Path, name: &str, is_symlink: bool) -> Result<Vec<u8>, String> {
    let mut cmd = std::process::Command::new("/usr/bin/xattr");
    cmd.arg("-p").arg("-x");
    if is_symlink {
        cmd.arg("-s");
    }
    let out = cmd
        .arg("--")
        .arg(name)
        .arg(path)
        .output()
        .map_err(|e| format!("xattr -px {name} failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "xattr -px {name} {} exited non-zero: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let hex_str = String::from_utf8_lossy(&out.stdout);
    decode_hex_bytes(&hex_str).ok_or_else(|| format!("invalid hex from xattr -px {name}"))
}

#[cfg(not(target_os = "macos"))]
pub fn read_tree_xattrs(_root: &Path, _strict: bool) -> Result<HashMap<String, Vec<ExtXattr>>, String> {
    Ok(HashMap::new())
}

/// Restore extended attributes on a file, directory, or symlink.
/// No-op (`0.00 ms`) when `xattrs` is empty.
#[cfg(target_os = "macos")]
pub fn write_xattrs(path: &Path, xattrs: &[ExtXattr], is_symlink: bool) -> Result<(), String> {
    if xattrs.is_empty() {
        return Ok(());
    }
    for xa in xattrs {
        if is_transient_xattr(&xa.name) {
            continue;
        }
        if !is_symlink && xa.name == "com.apple.ResourceFork" {
            let rsrc_path = format!("{}/..namedfork/rsrc", path.to_string_lossy());
            fs::write(&rsrc_path, &xa.value)
                .map_err(|e| format!("write ResourceFork {}: {e}", path.display()))?;
            continue;
        }
        let hex = encode_hex_lower(&xa.value);
        let mut cmd = std::process::Command::new("/usr/bin/xattr");
        cmd.arg("-w").arg("-x");
        if is_symlink {
            cmd.arg("-s");
        }
        let out = cmd
            .arg("--")
            .arg(&xa.name)
            .arg(&hex)
            .arg(path)
            .output()
            .map_err(|e| format!("xattr -wx {} failed: {e}", xa.name))?;
        if !out.status.success() {
            return Err(format!(
                "xattr -wx {} {} failed: {}",
                xa.name,
                path.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub fn write_xattrs(_path: &Path, _xattrs: &[ExtXattr], _is_symlink: bool) -> Result<(), String> {
    Ok(())
}

/// Detect any macOS ACLs (`+` in `ls -leR` mode string) for `--strict-mac-meta`.
#[cfg(target_os = "macos")]
pub fn detect_tree_acls(root: &Path) -> Result<Vec<String>, String> {
    let out = std::process::Command::new("/bin/ls")
        .args(["-leR", "--"])
        .arg(root)
        .output()
        .map_err(|e| format!("failed to run /bin/ls -leR: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ls -leR failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut hits = Vec::new();
    let mut cur_dir = root.to_string_lossy().into_owned();
    let mut last_path: Option<String> = None;
    let mut last_recorded = false;
    for line in text.lines() {
        if let Some(d) = line.strip_suffix(':') {
            cur_dir = d.to_string();
            last_path = None;
            continue;
        }
        if line.is_empty() || line.starts_with("total ") {
            continue;
        }
        if line.starts_with(' ') {
            // ACL ACE lines look like ` 0: group:everyone deny delete` (macOS suppresses `+` when `@` is shown).
            let trimmed = line.trim_start();
            let is_ace = trimmed
                .split_once(':')
                .is_some_and(|(num, _)| !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()));
            if is_ace && !last_recorded {
                if let Some(ref p) = last_path {
                    hits.push(p.clone());
                    last_recorded = true;
                }
            }
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(mode_col) = parts.next() else {
            continue;
        };
        let name = line.rsplit_once(' ').map(|(_, n)| n).unwrap_or(line);
        let full = format!("{cur_dir}/{name}");
        if mode_col.contains('+') {
            hits.push(full.clone());
            last_recorded = true;
        } else {
            last_recorded = false;
        }
        last_path = Some(full);
    }
    Ok(hits)
}

#[cfg(not(target_os = "macos"))]
pub fn detect_tree_acls(_root: &Path) -> Result<Vec<String>, String> {
    Ok(Vec::new())
}

/// Collect metadata for all non-empty subdirectories under `base` (excluding `base` itself).
pub fn collect_non_empty_dirs_sorted(
    base: &Path,
    cur: &Path,
    xattr_map: &HashMap<String, Vec<ExtXattr>>,
    out: &mut Vec<ExtDirMeta>,
) -> std::io::Result<()> {
    let md = fs::symlink_metadata(cur)?;
    if !md.file_type().is_dir() {
        return Ok(());
    }
    let mut entries: Vec<std::path::PathBuf> = Vec::new();
    for e in fs::read_dir(cur)? {
        entries.push(e?.path());
    }
    entries.sort();
    if cur != base && !entries.is_empty() {
        let rel = cur
            .strip_prefix(base)
            .unwrap_or(cur)
            .to_string_lossy()
            .replace('\\', "/");
        let (mode, mtime_sec, mtime_nsec) = metadata_mode_mtime_ns(&md);
        let xattrs = xattr_map.get(&rel).cloned().unwrap_or_default();
        out.push(ExtDirMeta {
            path: rel,
            mode,
            mtime_sec,
            mtime_nsec,
            xattrs,
        });
    }
    for p in entries {
        if fs::symlink_metadata(&p)?.file_type().is_dir() {
            collect_non_empty_dirs_sorted(base, &p, xattr_map, out)?;
        }
    }
    Ok(())
}

/// Stateful pack-time collector shared by `pack_path_inner` and `max_pack`.
pub struct ExtCollector {
    pub xattr_map: HashMap<String, Vec<ExtXattr>>,
    pub ext_dirs: Vec<ExtDirMeta>,
    pub seen_inodes: HashMap<(u64, u64), u32>,
    pub ext_files: Vec<ExtFileMeta>,
}

impl ExtCollector {
    pub fn scan(input: &Path, strict_mac_meta: bool) -> Result<Self, String> {
        if strict_mac_meta {
            let acls = detect_tree_acls(input)?;
            if !acls.is_empty() {
                return Err(format!(
                    "--strict-mac-meta: unsupported macOS ACL(s) detected (e.g. {:?}); refusing to drop silently",
                    acls[0]
                ));
            }
        }
        let xattr_map = read_tree_xattrs(input, strict_mac_meta)?;
        let mut ext_dirs = Vec::new();
        if input.is_dir() {
            collect_non_empty_dirs_sorted(input, input, &xattr_map, &mut ext_dirs)
                .map_err(|e| e.to_string())?;
        }
        Ok(Self {
            xattr_map,
            ext_dirs,
            seen_inodes: HashMap::new(),
            ext_files: Vec::new(),
        })
    }

    pub fn lookup_hardlink(&self, md: &fs::Metadata) -> Option<u32> {
        let key = hardlink_key(md)?;
        self.seen_inodes.get(&key).copied()
    }

    pub fn register_inode(&mut self, md: &fs::Metadata, file_idx: u32) {
        if let Some(key) = hardlink_key(md) {
            self.seen_inodes.entry(key).or_insert(file_idx);
        }
    }

    pub fn record_file(
        &mut self,
        file_idx: u32,
        rel: &str,
        mtime_sec: i64,
        mtime_nsec: u32,
        is_symlink: bool,
        hardlink_target_idx: Option<u32>,
        sparse: Option<(u64, Vec<SparseExtent>)>,
    ) {
        let mtime_ns = if mtime_sec < 0 || mtime_nsec != 0 || (is_symlink && mtime_sec != 0) {
            Some((mtime_sec, mtime_nsec))
        } else {
            None
        };
        let xattrs = self.xattr_map.remove(rel).unwrap_or_default();
        let ef = ExtFileMeta {
            file_idx,
            mtime_ns,
            hardlink_target_idx,
            sparse,
            xattrs,
        };
        if !ef.is_empty() {
            self.ext_files.push(ef);
        }
    }

    pub fn has_data(&self) -> bool {
        !self.ext_files.is_empty() || !self.ext_dirs.is_empty()
    }

    pub fn into_table(mut self) -> Option<ExtMetadataTable> {
        if !self.has_data() {
            return None;
        }
        self.ext_files.sort_by_key(|f| f.file_idx);
        // Apply non-empty dir metadata bottom-up (deepest paths first) on unpack.
        self.ext_dirs.sort_by(|a, b| b.path.len().cmp(&a.path.len()).then_with(|| a.path.cmp(&b.path)));
        Some(ExtMetadataTable {
            files: self.ext_files,
            dirs: self.ext_dirs,
        })
    }
}

/// Public check invoked by `--strict-mac-meta` before packing any profile.
pub fn check_strict_mac_meta(input: &Path) -> Result<(), String> {
    let acls = detect_tree_acls(input)?;
    if !acls.is_empty() {
        return Err(format!(
            "--strict-mac-meta: unsupported macOS ACL(s) detected (e.g. {:?}); refusing to drop silently",
            acls[0]
        ));
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_guards_reject_overflow_and_oom() {
        assert!(expand_sparse_bytes(300 * 1024 * 1024, &[], &[]).is_err());
        assert!(expand_sparse_bytes(
            64,
            &[SparseExtent { offset: 60, len: 8 }],
            &[0u8; 8]
        )
        .is_err());
        let ok = expand_sparse_bytes(
            16,
            &[SparseExtent { offset: 4, len: 3 }],
            b"abc",
        )
        .unwrap();
        assert_eq!(&ok[4..7], b"abc");
        assert!(ok[..4].iter().chain(&ok[7..]).all(|&b| b == 0));

        let dir = std::env::temp_dir().join(format!("prism_sparse_guard_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("bad.bin");
        assert!(write_sparse_file_with_metadata(
            &p,
            16,
            &[SparseExtent { offset: 1, len: u64::MAX }],
            b"x",
            0o644,
            0,
            0,
            &[]
        )
        .is_err());
        assert!(write_sparse_file_with_metadata(
            &p,
            16,
            &[SparseExtent { offset: 12, len: 8 }],
            b"12345678",
            0o644,
            0,
            0,
            &[]
        )
        .is_err());
        assert!(write_sparse_file_with_metadata(
            &p,
            16,
            &[SparseExtent { offset: 0, len: 2 }],
            b"123",
            0o644,
            0,
            0,
            &[]
        )
        .is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn dash_prefixed_xattr_name_roundtrips_safely() {
        let dir = std::env::temp_dir().join(format!("prism_dash_xa_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("item.txt");
        fs::write(&file, b"hello").unwrap();
        let xa = vec![ExtXattr {
            name: "-r".to_string(),
            value: b"dash_payload".to_vec(),
        }];
        write_xattrs(&file, &xa, false).expect("write dash-prefixed xattr");
        let scanned = read_tree_xattrs(&dir, true).expect("read dash-prefixed xattr");
        let got = scanned.get("item.txt").expect("item.txt xattrs present");
        assert!(got.iter().any(|e| e.name == "-r" && e.value == b"dash_payload"));
        let _ = fs::remove_dir_all(&dir);
    }
}