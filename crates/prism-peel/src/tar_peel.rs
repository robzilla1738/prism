#![forbid(unsafe_code)]

#[derive(Debug)]
pub struct PeeledTarEntry {
    pub prefix_offset: u32,
    pub prefix_len: u32,
    pub inner_bytes: Vec<u8>,
    pub hint_ext: String,
}

#[derive(Debug)]
pub struct PeeledTarContainer {
    pub gap_blob: Vec<u8>,
    pub entries: Vec<PeeledTarEntry>,
    pub suffix_offset: u32,
    pub suffix_len: u32,
}

fn parse_tar_octal(field: &[u8]) -> Option<usize> {
    if !field.is_empty() && (field[0] & 0x80) != 0 {
        // GNU base-256 big-endian binary size encoding. checked_mul (not
        // checked_shl) rejects values that would silently wrap mod 2^64.
        let mut acc: usize = 0;
        for (idx, &b) in field.iter().enumerate() {
            let v = if idx == 0 { (b & 0x7F) as usize } else { b as usize };
            acc = acc.checked_mul(256)?.checked_add(v)?;
        }
        return Some(acc);
    }
    let trimmed = field
        .iter()
        .copied()
        .skip_while(|&b| b == b' ' || b == 0)
        .take_while(|&b| b >= b'0' && b <= b'7');
    let mut val: usize = 0;
    let mut saw_digit = false;
    for d in trimmed {
        saw_digit = true;
        val = val.checked_mul(8)?.checked_add((d - b'0') as usize)?;
    }
    if saw_digit {
        Some(val)
    } else {
        None
    }
}

fn verify_tar_header_checksum(hdr: &[u8]) -> bool {
    if hdr.len() != 512 {
        return false;
    }
    let stored = match parse_tar_octal(&hdr[148..156]) {
        Some(v) => match u32::try_from(v) {
            Ok(c) => c,
            Err(_) => return false,
        },
        None => return false,
    };
    let mut unsigned_sum: u32 = 0;
    let mut signed_sum: i32 = 0;
    for (i, &b) in hdr.iter().enumerate() {
        let eff = if (148..156).contains(&i) { b' ' } else { b };
        unsigned_sum += eff as u32;
        signed_sum += (eff as i8) as i32;
    }
    stored == unsigned_sum || (stored as i32) == signed_sum
}

/// Clean-room POSIX `ustar` / GNU `.tar` container peeler: validates 512-byte header checksums,
/// unwraps every regular file entry for recursive container peeling & global FastCDC deduplication,
/// and preserves all 512-byte headers, block padding, and EOF zero blocks for 100% SHA-256 reconstruction.
/// Non-regular records (directories, GNU longname `L`/`K`, POSIX pax `x`/`g` extended headers) are
/// not unwrapped: their header+data bytes stay verbatim in `gap_blob`, so pax records never split a file.
pub fn peel_tar_verified(tar: &[u8]) -> Option<PeeledTarContainer> {
    if tar.len() < 1024 || tar.len() > u32::MAX as usize || tar.len() % 512 != 0 {
        return None;
    }
    if !verify_tar_header_checksum(&tar[..512]) {
        return None;
    }

    let mut gap_blob = Vec::new();
    let mut entries = Vec::new();
    let mut prev_end = 0usize;
    let mut pos = 0usize;

    while pos + 512 <= tar.len() {
        let hdr = &tar[pos..pos + 512];
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        if !verify_tar_header_checksum(hdr) {
            return None;
        }
        // A blank size field means zero in ancient tars; overflow or garbage
        // digits in a checksummed header are corruption, not zero.
        let size = match parse_tar_octal(&hdr[124..136]) {
            Some(v) => v,
            None => {
                if hdr[124..136].iter().all(|&b| b == b' ' || b == 0) {
                    0
                } else {
                    return None;
                }
            }
        };
        let typeflag = hdr[156];
        let data_start = pos + 512;
        let data_end = data_start.checked_add(size)?;
        if data_end > tar.len() {
            return None;
        }
        let padded_end = data_end.checked_add(511)? & !511;
        if padded_end > tar.len() {
            return None;
        }

        let is_regular = typeflag == b'0' || typeflag == 0;
        if is_regular && size > 0 {
            let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
            let name_str = core::str::from_utf8(&hdr[..name_end]).unwrap_or("");
            let hint_ext = name_str
                .rsplit_once('.')
                .map(|(_, e)| e.to_ascii_lowercase())
                .unwrap_or_default();

            let prefix_offset = gap_blob.len() as u32;
            let prefix_len = (data_start - prev_end) as u32;
            gap_blob.extend_from_slice(&tar[prev_end..data_start]);

            entries.push(PeeledTarEntry {
                prefix_offset,
                prefix_len,
                inner_bytes: tar[data_start..data_end].to_vec(),
                hint_ext,
            });
            prev_end = data_end;
        }

        pos = padded_end;
    }

    if entries.is_empty() {
        return None;
    }

    let suffix_offset = gap_blob.len() as u32;
    let suffix_len = (tar.len() - prev_end) as u32;
    gap_blob.extend_from_slice(&tar[prev_end..]);

    Some(PeeledTarContainer {
        gap_blob,
        entries,
        suffix_offset,
        suffix_len,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_checksum(hdr: &mut [u8]) {
        hdr[148..156].fill(b' ');
        let sum: u32 = hdr.iter().map(|&b| b as u32).sum();
        hdr[148..154].copy_from_slice(format!("{sum:06o}").as_bytes());
        hdr[154] = 0;
        hdr[155] = b' ';
    }

    fn header(name: &str, size: usize, typeflag: u8) -> [u8; 512] {
        let mut hdr = [0u8; 512];
        hdr[..name.len()].copy_from_slice(name.as_bytes());
        hdr[124..135].copy_from_slice(format!("{size:011o}").as_bytes());
        hdr[156] = typeflag;
        hdr[257..262].copy_from_slice(b"ustar");
        write_checksum(&mut hdr);
        hdr
    }

    fn make_tar(records: &[(&str, &[u8], u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(name, data, typeflag) in records {
            out.extend_from_slice(&header(name, data.len(), typeflag));
            out.extend_from_slice(data);
            let pad = (512 - data.len() % 512) % 512;
            out.resize(out.len() + pad, 0);
        }
        out.resize(out.len() + 1024, 0);
        out
    }

    fn reconstruct(tar: &[u8], peeled: &PeeledTarContainer) -> Vec<u8> {
        let mut out = Vec::new();
        for entry in &peeled.entries {
            let start = entry.prefix_offset as usize;
            out.extend_from_slice(&peeled.gap_blob[start..start + entry.prefix_len as usize]);
            out.extend_from_slice(&entry.inner_bytes);
        }
        let (suffix_offset, suffix_len) = (peeled.suffix_offset as usize, peeled.suffix_len as usize);
        out.extend_from_slice(&peeled.gap_blob[suffix_offset..suffix_offset + suffix_len]);
        assert_eq!(out.len(), tar.len());
        out
    }

    #[test]
    fn regular_files_and_pax_records_roundtrip() {
        let tar = make_tar(&[
            ("snapshot/a.txt", b"hello tar", b'0'),
            ("snapshot/dir/b.bin", &[0u8, 1, 2, 3, 250], b'0'),
        ]);
        let peeled = peel_tar_verified(&tar).expect("tar peels");
        assert_eq!(peeled.entries.len(), 2);
        assert_eq!(peeled.entries[0].inner_bytes, b"hello tar");
        assert_eq!(peeled.entries[0].hint_ext, "txt");
        assert_eq!(peeled.entries[1].hint_ext, "bin");
        assert_eq!(reconstruct(&tar, &peeled), tar);

        // POSIX pax extended header: kept verbatim in the gap, file still unwrapped.
        let pax = make_tar(&[
            ("PaxHeaders/a.txt", b"30 path=snapshot/a.txt\n", b'x'),
            ("snapshot/a.txt", b"hello tar", b'0'),
        ]);
        let peeled = peel_tar_verified(&pax).expect("pax tar peels");
        assert_eq!(peeled.entries.len(), 1);
        assert_eq!(peeled.entries[0].inner_bytes, b"hello tar");
        assert_eq!(reconstruct(&pax, &peeled), pax);
    }

    #[test]
    fn truncations_and_size_overflows_never_panic() {
        let tar = make_tar(&[("a.txt", b"hello tar, hello tar, hello tar!", b'0')]);
        for cut in 0..tar.len() {
            let _ = peel_tar_verified(&tar[..cut]);
        }
        for pos in (0..tar.len()).step_by(7) {
            let mut bad = tar.clone();
            bad[pos] ^= 0xFF;
            let _ = peel_tar_verified(&bad);
        }

        // GNU base-256 size field of all 0xFF: value overflows usize.
        let mut overflow = tar.clone();
        overflow[124] = 0xFF;
        for b in &mut overflow[125..136] {
            *b = 0xFF;
        }
        write_checksum(&mut overflow[..512]);
        assert!(peel_tar_verified(&overflow).is_none());

        // Octal size far beyond the archive length.
        let mut huge = tar.clone();
        huge[124..135].copy_from_slice(b"77777777777");
        write_checksum(&mut huge[..512]);
        assert!(peel_tar_verified(&huge).is_none());
    }
}
