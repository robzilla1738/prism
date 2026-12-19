#![forbid(unsafe_code)]

//! Clean-room, zero-dependency exporters from `.pzm` archives to universal
//! POSIX ustar `.tar` (with PAX extended headers when needed for long paths,
//! long link targets, or post-2242 mtimes) and stored (method 0) `.zip` with
//! IEEE CRC-32 checksums and explicit Zip32 4 GiB / 65535-entry limit checks.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use prism_isa::crc32_ieee;

use crate::{
    classify_entry, validated_rel_path, EntryKind, StreamArchiveReader, MODE_TYPE_DIR,
    MODE_TYPE_REGULAR, MODE_TYPE_SYMLINK,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Tar,
    Zip,
}

impl ExportFormat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Tar => "tar",
            Self::Zip => "zip",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tar" | "ustar" => Some(Self::Tar),
            "zip" => Some(Self::Zip),
            _ => None,
        }
    }

    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "tar" => Some(Self::Tar),
            "zip" => Some(Self::Zip),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportStats {
    pub format: ExportFormat,
    pub entries_exported: usize,
    pub files_exported: usize,
    pub dirs_exported: usize,
    pub symlinks_exported: usize,
    pub bytes_written: u64,
    pub warnings: Vec<String>,
}

/// Export a `.pzm` archive on disk to `.tar` or `.zip`, cleaning up partial
/// output if verification or writing fails.
pub fn export_archive_to_path(
    pzm_path: &Path,
    output_path: &Path,
    format: ExportFormat,
    passphrase: Option<&[u8]>,
) -> Result<ExportStats, String> {
    let mut reader = StreamArchiveReader::open_with_passphrase(pzm_path, passphrase)?;
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let res = (|| -> Result<ExportStats, String> {
        let file = File::create(output_path).map_err(|e| e.to_string())?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        let stats = match format {
            ExportFormat::Tar => export_archive_to_tar(&mut reader, &mut writer)?,
            ExportFormat::Zip => export_archive_to_zip(&mut reader, &mut writer)?,
        };
        writer.flush().map_err(|e| e.to_string())?;
        Ok(stats)
    })();
    if res.is_err() {
        let _ = fs::remove_file(output_path);
    }
    res
}

// ---------------------------------------------------------------------------
// POSIX ustar TAR writer (with PAX extended header fallback)
// ---------------------------------------------------------------------------

fn write_octal_field(field: &mut [u8], value: u64) {
    let width = field.len() - 1;
    let max_val = if width >= 21 {
        u64::MAX
    } else {
        (1u64 << (width * 3)) - 1
    };
    let v = value.min(max_val);
    let formatted = format!("{:0width$o}", v, width = width);
    field[..width].copy_from_slice(formatted.as_bytes());
    field[width] = 0;
}

fn split_ustar_path(path: &str) -> Option<(&str, &str)> {
    if path.len() <= 100 {
        return Some(("", path));
    }
    // Search for a '/' split where prefix <= 155 and name <= 100 bytes.
    let bytes = path.as_bytes();
    let max_prefix = 155.min(bytes.len());
    for pos in (1..=max_prefix).rev() {
        if bytes[pos] == b'/' {
            let prefix = &path[..pos];
            let name = &path[pos + 1..];
            if !name.is_empty() && name.len() <= 100 && prefix.len() <= 155 {
                return Some((prefix, name));
            }
        }
    }
    None
}

fn build_pax_record(key: &str, value: &[u8]) -> Vec<u8> {
    // "<len> <key>=<value>\n", where <len> counts the decimal digits of <len> too.
    let rest_len = 1 + key.len() + 1 + value.len() + 1;
    let mut total = rest_len + 1;
    loop {
        let digits = total.to_string().len();
        let next = digits + rest_len;
        if next == total {
            break;
        }
        total = next;
    }
    let mut rec = Vec::with_capacity(total);
    rec.extend_from_slice(total.to_string().as_bytes());
    rec.push(b' ');
    rec.extend_from_slice(key.as_bytes());
    rec.push(b'=');
    rec.extend_from_slice(value);
    rec.push(b'\n');
    rec
}

fn finalize_tar_header(hdr: &mut [u8; 512]) {
    hdr[148..156].fill(b' ');
    let sum: u32 = hdr.iter().map(|&b| b as u32).sum();
    let csum = format!("{:06o}\0 ", sum);
    hdr[148..156].copy_from_slice(csum.as_bytes());
}

fn write_tar_pad<W: Write>(writer: &mut W, data_len: u64) -> Result<u64, String> {
    let rem = (data_len % 512) as usize;
    if rem == 0 {
        return Ok(0);
    }
    let pad = 512 - rem;
    let zeros = [0u8; 512];
    writer.write_all(&zeros[..pad]).map_err(|e| e.to_string())?;
    Ok(pad as u64)
}

fn write_pax_header<W: Write>(
    writer: &mut W,
    pax_data: &[u8],
    mtime: u64,
    seq: usize,
) -> Result<u64, String> {
    let mut hdr = [0u8; 512];
    let pax_name = format!("PaxHeaders/{}", seq);
    let nlen = pax_name.len().min(100);
    hdr[..nlen].copy_from_slice(&pax_name.as_bytes()[..nlen]);
    write_octal_field(&mut hdr[100..108], 0o644);
    write_octal_field(&mut hdr[108..116], 0);
    write_octal_field(&mut hdr[116..124], 0);
    write_octal_field(&mut hdr[124..136], pax_data.len() as u64);
    write_octal_field(&mut hdr[136..148], mtime.min(0o77_777_777_777));
    hdr[156] = b'x';
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");
    finalize_tar_header(&mut hdr);

    writer.write_all(&hdr).map_err(|e| e.to_string())?;
    writer.write_all(pax_data).map_err(|e| e.to_string())?;
    let pad = write_tar_pad(writer, pax_data.len() as u64)?;
    Ok(512 + pax_data.len() as u64 + pad)
}

pub fn export_archive_to_tar<W: Write>(
    reader: &mut StreamArchiveReader,
    writer: &mut W,
) -> Result<ExportStats, String> {
    let mut bytes_written: u64 = 0;
    let mut files_exported = 0usize;
    let mut dirs_exported = 0usize;
    let mut symlinks_exported = 0usize;
    let warnings = Vec::new();
    let count = reader.index.files.len();

    for idx in 0..count {
        let (raw_path, mode, mtime) = {
            let e = &reader.index.files[idx];
            (e.path.clone(), e.mode, e.mtime)
        };
        let rel = validated_rel_path(&raw_path)?;
        let kind = classify_entry(&raw_path, mode);
        let mut tar_path = rel.to_string_lossy().replace('\\', "/");
        if kind == EntryKind::Dir && !tar_path.ends_with('/') {
            tar_path.push('/');
        }

        let (typeflag, file_size, payload_opt, link_bytes) = match kind {
            EntryKind::Dir => (b'5', 0u64, None, Vec::new()),
            EntryKind::Symlink => {
                let target = reader.extract_file_by_index(idx)?;
                (b'2', 0u64, None, target)
            }
            EntryKind::Regular => {
                let data = reader.extract_file_by_index(idx)?;
                (b'0', data.len() as u64, Some(data), Vec::new())
            }
        };

        let mut pax_data = Vec::new();
        let (prefix, name) = match split_ustar_path(&tar_path) {
            Some(pair) => pair,
            None => {
                pax_data.extend_from_slice(&build_pax_record("path", tar_path.as_bytes()));
                let fallback_end = tar_path.len().min(100);
                ("", &tar_path[..fallback_end])
            }
        };
        if !link_bytes.is_empty() && link_bytes.len() > 100 {
            pax_data.extend_from_slice(&build_pax_record("linkpath", &link_bytes));
        }
        if mtime > 0o77_777_777_777 {
            pax_data.extend_from_slice(&build_pax_record("mtime", mtime.to_string().as_bytes()));
        }
        if file_size > 0o77_777_777_777 {
            pax_data.extend_from_slice(&build_pax_record("size", file_size.to_string().as_bytes()));
        }

        if !pax_data.is_empty() {
            bytes_written += write_pax_header(writer, &pax_data, mtime, idx)?;
        }

        let mut hdr = [0u8; 512];
        let name_bytes = name.as_bytes();
        let ncopy = name_bytes.len().min(100);
        hdr[..ncopy].copy_from_slice(&name_bytes[..ncopy]);
        let perm_mode = match kind {
            EntryKind::Dir => {
                let p = mode & 0o7777;
                if p == 0 { 0o755 } else { p }
            }
            EntryKind::Symlink => {
                let p = mode & 0o777;
                if p == 0 { 0o777 } else { p }
            }
            EntryKind::Regular => {
                let p = mode & 0o7777;
                if p == 0 { 0o644 } else { p }
            }
        };
        write_octal_field(&mut hdr[100..108], perm_mode as u64);
        write_octal_field(&mut hdr[108..116], 0);
        write_octal_field(&mut hdr[116..124], 0);
        write_octal_field(&mut hdr[124..136], file_size.min(0o77_777_777_777));
        write_octal_field(&mut hdr[136..148], mtime.min(0o77_777_777_777));
        hdr[156] = typeflag;
        if !link_bytes.is_empty() {
            let lcopy = link_bytes.len().min(100);
            hdr[157..157 + lcopy].copy_from_slice(&link_bytes[..lcopy]);
        }
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        if !prefix.is_empty() {
            let pbytes = prefix.as_bytes();
            let pcopy = pbytes.len().min(155);
            hdr[345..345 + pcopy].copy_from_slice(&pbytes[..pcopy]);
        }
        finalize_tar_header(&mut hdr);

        writer.write_all(&hdr).map_err(|e| e.to_string())?;
        bytes_written += 512;

        if let Some(data) = payload_opt {
            writer.write_all(&data).map_err(|e| e.to_string())?;
            bytes_written += data.len() as u64;
            bytes_written += write_tar_pad(writer, data.len() as u64)?;
            files_exported += 1;
        } else if kind == EntryKind::Dir {
            dirs_exported += 1;
        } else if kind == EntryKind::Symlink {
            symlinks_exported += 1;
        }
    }

    // Two 512-byte zero blocks mark end-of-archive.
    let eof = [0u8; 1024];
    writer.write_all(&eof).map_err(|e| e.to_string())?;
    bytes_written += 1024;

    Ok(ExportStats {
        format: ExportFormat::Tar,
        entries_exported: count,
        files_exported,
        dirs_exported,
        symlinks_exported,
        bytes_written,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Stored (method 0) ZIP writer with IEEE CRC-32 + explicit Zip32 limit checks
// ---------------------------------------------------------------------------

/// Convert Unix epoch seconds to MS-DOS `(dos_time, dos_date)` clamped to
/// 1980-01-01 00:00:00 .. 2107-12-31 23:59:58.
fn unix_to_dos_datetime(secs: u64) -> (u16, u16) {
    // Civil date conversion (Howard Hinnant's algorithm) — pure integer, zero deps.
    if secs == 0 {
        // Default: 1980-01-01 00:00:00
        return (0, (1 << 5) | 1);
    }
    let days = (secs / 86_400) as i64;
    let sod = (secs % 86_400) as u32;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }

    if y < 1980 {
        return (0, (1 << 5) | 1);
    }
    if y > 2107 {
        let dos_time = (23u16 << 11) | (59 << 5) | 29;
        let dos_date = ((2107 - 1980) << 9) | (12 << 5) | 31;
        return (dos_time, dos_date);
    }
    let hour = (sod / 3600) as u16;
    let minute = ((sod % 3600) / 60) as u16;
    let second = ((sod % 60) / 2) as u16;
    let dos_time = (hour << 11) | (minute << 5) | second;
    let dos_date = (((y - 1980) as u16) << 9) | ((m as u16) << 5) | (d as u16);
    (dos_time, dos_date)
}

struct ZipCentralEntry {
    name: Vec<u8>,
    flags: u16,
    dos_time: u16,
    dos_date: u16,
    crc32: u32,
    size: u32,
    external_attr: u32,
    local_header_offset: u32,
}

pub fn export_archive_to_zip<W: Write>(
    reader: &mut StreamArchiveReader,
    writer: &mut W,
) -> Result<ExportStats, String> {
    let count = reader.index.files.len();
    if count > u16::MAX as usize {
        return Err(format!(
            "ZIP export limit: {} entries exceeds Zip32 maximum of {} entries (use --format tar)",
            count,
            u16::MAX
        ));
    }

    let mut offset: u64 = 0;
    let mut cd_entries: Vec<ZipCentralEntry> = Vec::with_capacity(count);
    let mut files_exported = 0usize;
    let mut dirs_exported = 0usize;
    let mut symlinks_exported = 0usize;
    let mut warnings = Vec::new();
    let mut saw_symlink = false;

    for idx in 0..count {
        let (raw_path, mode, mtime, original_size) = {
            let e = &reader.index.files[idx];
            (e.path.clone(), e.mode, e.mtime, e.original_size)
        };
        let rel = validated_rel_path(&raw_path)?;
        let kind = classify_entry(&raw_path, mode);
        let mut zip_path = rel.to_string_lossy().replace('\\', "/");
        if kind == EntryKind::Dir && !zip_path.ends_with('/') {
            zip_path.push('/');
        }
        let name_bytes = zip_path.into_bytes();
        if name_bytes.len() > u16::MAX as usize {
            return Err(format!(
                "ZIP export limit: entry path length {} exceeds 65535 bytes",
                name_bytes.len()
            ));
        }

        if original_size > u32::MAX as u64 {
            return Err(format!(
                "ZIP export limit: entry '{}' ({} B) exceeds Zip32 4 GiB limit (use --format tar)",
                raw_path, original_size
            ));
        }
        if offset > u32::MAX as u64 {
            return Err(
                "ZIP export limit: archive offset exceeds Zip32 4 GiB limit (use --format tar)"
                    .to_string(),
            );
        }

        let payload: Vec<u8> = match kind {
            EntryKind::Dir => Vec::new(),
            EntryKind::Symlink => {
                saw_symlink = true;
                reader.extract_file_by_index(idx)?
            }
            EntryKind::Regular => reader.extract_file_by_index(idx)?,
        };
        if payload.len() as u64 > u32::MAX as u64 {
            return Err(format!(
                "ZIP export limit: entry '{}' ({} B) exceeds Zip32 4 GiB limit (use --format tar)",
                raw_path,
                payload.len()
            ));
        }

        let size = payload.len() as u32;
        let crc = crc32_ieee(&payload);
        let (dos_time, dos_date) = unix_to_dos_datetime(mtime);
        let flags: u16 = if name_bytes.iter().any(|&b| b >= 0x80) {
            0x0800 // UTF-8 filename flag (Info-ZIP / APPNOTE Appendix D)
        } else {
            0
        };
        let unix_mode = match kind {
            EntryKind::Dir => MODE_TYPE_DIR | if mode & 0o7777 == 0 { 0o755 } else { mode & 0o7777 },
            EntryKind::Symlink => {
                MODE_TYPE_SYMLINK | if mode & 0o777 == 0 { 0o777 } else { mode & 0o777 }
            }
            EntryKind::Regular => {
                MODE_TYPE_REGULAR | if mode & 0o7777 == 0 { 0o644 } else { mode & 0o7777 }
            }
        };
        let external_attr = unix_mode << 16;

        let local_header_offset = offset as u32;
        let mut lfh = [0u8; 30];
        lfh[0..4].copy_from_slice(&0x0403_4B50u32.to_le_bytes());
        lfh[4..6].copy_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        lfh[6..8].copy_from_slice(&flags.to_le_bytes());
        lfh[8..10].copy_from_slice(&0u16.to_le_bytes()); // method 0: stored
        lfh[10..12].copy_from_slice(&dos_time.to_le_bytes());
        lfh[12..14].copy_from_slice(&dos_date.to_le_bytes());
        lfh[14..18].copy_from_slice(&crc.to_le_bytes());
        lfh[18..22].copy_from_slice(&size.to_le_bytes());
        lfh[22..26].copy_from_slice(&size.to_le_bytes());
        lfh[26..28].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        lfh[28..30].copy_from_slice(&0u16.to_le_bytes()); // extra len

        writer.write_all(&lfh).map_err(|e| e.to_string())?;
        writer.write_all(&name_bytes).map_err(|e| e.to_string())?;
        writer.write_all(&payload).map_err(|e| e.to_string())?;
        offset = offset
            .checked_add(30 + name_bytes.len() as u64 + payload.len() as u64)
            .ok_or_else(|| "ZIP export offset overflow".to_string())?;

        cd_entries.push(ZipCentralEntry {
            name: name_bytes,
            flags,
            dos_time,
            dos_date,
            crc32: crc,
            size,
            external_attr,
            local_header_offset,
        });

        match kind {
            EntryKind::Regular => files_exported += 1,
            EntryKind::Dir => dirs_exported += 1,
            EntryKind::Symlink => symlinks_exported += 1,
        }
    }

    if offset > u32::MAX as u64 {
        return Err(
            "ZIP export limit: central directory offset exceeds Zip32 4 GiB limit (use --format tar)"
                .to_string(),
        );
    }
    let cd_offset = offset as u32;
    let mut cd_size: u64 = 0;

    for e in &cd_entries {
        let mut cfh = [0u8; 46];
        cfh[0..4].copy_from_slice(&0x0201_4B50u32.to_le_bytes());
        cfh[4..6].copy_from_slice(&((3u16 << 8) | 20).to_le_bytes()); // Unix + 2.0
        cfh[6..8].copy_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        cfh[8..10].copy_from_slice(&e.flags.to_le_bytes());
        cfh[10..12].copy_from_slice(&0u16.to_le_bytes()); // method 0: stored
        cfh[12..14].copy_from_slice(&e.dos_time.to_le_bytes());
        cfh[14..16].copy_from_slice(&e.dos_date.to_le_bytes());
        cfh[16..20].copy_from_slice(&e.crc32.to_le_bytes());
        cfh[20..24].copy_from_slice(&e.size.to_le_bytes());
        cfh[24..28].copy_from_slice(&e.size.to_le_bytes());
        cfh[28..30].copy_from_slice(&(e.name.len() as u16).to_le_bytes());
        cfh[30..32].copy_from_slice(&0u16.to_le_bytes()); // extra len
        cfh[32..34].copy_from_slice(&0u16.to_le_bytes()); // comment len
        cfh[34..36].copy_from_slice(&0u16.to_le_bytes()); // disk start
        cfh[36..38].copy_from_slice(&0u16.to_le_bytes()); // internal attrs
        cfh[38..42].copy_from_slice(&e.external_attr.to_le_bytes());
        cfh[42..46].copy_from_slice(&e.local_header_offset.to_le_bytes());

        writer.write_all(&cfh).map_err(|e| e.to_string())?;
        writer.write_all(&e.name).map_err(|e| e.to_string())?;
        cd_size += 46 + e.name.len() as u64;
    }

    if cd_size > u32::MAX as u64 || offset + cd_size > u32::MAX as u64 {
        return Err(
            "ZIP export limit: central directory exceeds Zip32 4 GiB limit (use --format tar)"
                .to_string(),
        );
    }

    let mut eocd = [0u8; 22];
    eocd[0..4].copy_from_slice(&0x0605_4B50u32.to_le_bytes());
    eocd[4..6].copy_from_slice(&0u16.to_le_bytes());
    eocd[6..8].copy_from_slice(&0u16.to_le_bytes());
    eocd[8..10].copy_from_slice(&(cd_entries.len() as u16).to_le_bytes());
    eocd[10..12].copy_from_slice(&(cd_entries.len() as u16).to_le_bytes());
    eocd[12..16].copy_from_slice(&(cd_size as u32).to_le_bytes());
    eocd[16..20].copy_from_slice(&cd_offset.to_le_bytes());
    eocd[20..22].copy_from_slice(&0u16.to_le_bytes());
    writer.write_all(&eocd).map_err(|e| e.to_string())?;

    let bytes_written = offset + cd_size + 22;
    if saw_symlink {
        warnings.push(
            "symlinks stored with Unix mode 0120777 (Info-ZIP convention); some unzip tools restore them as plain text files (prefer --format tar for full POSIX fidelity)"
                .to_string(),
        );
    }

    Ok(ExportStats {
        format: ExportFormat::Zip,
        entries_exported: count,
        files_exported,
        dirs_exported,
        symlinks_exported,
        bytes_written,
        warnings,
    })
}
