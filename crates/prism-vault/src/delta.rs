#![forbid(unsafe_code)]

//! Chunk-level delta encoding against an earlier revision (`PVDL\x01`).
//!
//! Content-defined chunking already deduplicates chunks that are byte-for-byte
//! unchanged. A chunk that changed by a few bytes (one paragraph inserted into
//! `word/document.xml`, one cell edited in a sheet, one line added to a source
//! file) is a brand-new chunk to CDC and would otherwise be stored in full.
//! Vault instead stores such a chunk as a small delta against a similar chunk
//! that an earlier snapshot already stored (its *base*), choosing the base
//! from the same path in the parent snapshot.
//!
//! Pack entry naming: a delta-stored chunk lives in a pack at
//! `deltas/<target_sha256_hex>.<base_sha256_hex>`. Both digests are therefore
//! visible to the index, GC and `rebuild_index` without reading the entry.
//!
//! Blob layout (all integers LEB128 varints):
//!
//! ```text
//! "PVDL\x01" | base_sha256[32] | base_len | target_len | ops...
//! op := insert_len | insert_bytes[insert_len] | copy_len | (copy_off if copy_len > 0)
//! ```
//!
//! Ops repeat until exactly `target_len` bytes are produced. Every copy must lie
//! inside the base. The reader always checks the reconstructed bytes against
//! the target SHA-256 from the chunk index, so a corrupt or hostile blob can
//! only fail loudly.

use prism_isa::{read_varint, write_varint};

pub(crate) const DELTA_MAGIC: &[u8; 5] = b"PVDL\x01";
pub(crate) const DELTA_PREFIX: &str = "deltas/";
/// Longest chain of deltas a reader may have to follow for one chunk. A new
/// chunk whose best base is already this deep is stored in full instead.
pub(crate) const MAX_DELTA_DEPTH: usize = 8;

const BLOCK: usize = 16;
const INDEX_STRIDE: usize = 4;
const MIN_MATCH: usize = 20;
const MIN_HASH_BITS: u32 = 10;
const MAX_HASH_BITS: u32 = 16;

/// Parse a pack path of the form `deltas/<target_hex>.<base_hex>`.
pub(crate) fn parse_delta_path(pack_path: &str) -> Option<([u8; 32], [u8; 32])> {
    let rest = pack_path.strip_prefix(DELTA_PREFIX)?;
    let (t, b) = rest.split_once('.')?;
    Some((parse_hex32(t)?, parse_hex32(b)?))
}

pub(crate) fn delta_path(target: &[u8; 32], base: &[u8; 32]) -> String {
    format!(
        "{DELTA_PREFIX}{}.{}",
        prism_isa::hex_sha256(target),
        prism_isa::hex_sha256(base)
    )
}

fn parse_hex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, pair) in s.as_bytes().chunks(2).enumerate() {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out[i] = (hi * 16 + lo) as u8;
    }
    // Only canonical lowercase hex is accepted, so one chunk has one path.
    if s.bytes().any(|c| c.is_ascii_uppercase()) {
        return None;
    }
    Some(out)
}

#[inline]
fn block_hash32(b: &[u8]) -> u32 {
    // FNV-1a over a fixed 16-byte block with a final avalanche.
    let mut h: u32 = 0x811C_9DC5;
    for &x in &b[..BLOCK] {
        h ^= x as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^ (h >> 15)
}

#[inline]
fn block_hash(b: &[u8], mask: u32) -> u32 {
    block_hash32(b) & mask
}

/// Encode `target` as a delta against `base`. Returns the full blob
/// (magic and header included).
pub(crate) fn encode_delta(base: &[u8], base_sha: &[u8; 32], target: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + target.len() / 8);
    out.extend_from_slice(DELTA_MAGIC);
    out.extend_from_slice(base_sha);
    write_varint(base.len() as u64, &mut out);
    write_varint(target.len() as u64, &mut out);

    // Dynamic table sizing avoids zeroing a 1 MiB array for small/medium chunks.
    let needed = (base.len() / 2).max(1 << MIN_HASH_BITS);
    let table_len = needed
        .next_power_of_two()
        .clamp(1 << MIN_HASH_BITS, 1 << MAX_HASH_BITS);
    let mask = (table_len - 1) as u32;
    let mut table: Vec<u32> = vec![u32::MAX; table_len];
    if base.len() >= BLOCK {
        let mut i = 0;
        while i + BLOCK <= base.len() {
            let slot = &mut table[block_hash(&base[i..], mask) as usize];
            if *slot == u32::MAX {
                *slot = i as u32;
            }
            i += INDEX_STRIDE;
        }
    }

    let mut lit_start = 0usize;
    let mut pos = 0usize;
    // Where the base would continue if the next bytes kept the alignment of
    // the previous copy (the common case right after an insertion or edit).
    let mut expect: Option<usize> = None;
    let emit = |out: &mut Vec<u8>, lits: &[u8], copy_len: usize, copy_off: usize| {
        write_varint(lits.len() as u64, out);
        out.extend_from_slice(lits);
        write_varint(copy_len as u64, out);
        if copy_len > 0 {
            write_varint(copy_off as u64, out);
        }
    };
    while pos + BLOCK <= target.len() && base.len() >= BLOCK {
        let aligned = expect
            .map(|e| e + (pos - lit_start))
            .filter(|&c| c + BLOCK <= base.len() && base[c..c + BLOCK] == target[pos..pos + BLOCK]);
        let cand = match aligned {
            Some(c) => c as u32,
            None => table[block_hash(&target[pos..], mask) as usize],
        };
        if cand != u32::MAX {
            let c = cand as usize;
            // Verify and extend forward.
            let mut f = 0usize;
            while c + f < base.len() && pos + f < target.len() && base[c + f] == target[pos + f] {
                f += 1;
            }
            if f >= BLOCK {
                // Extend backward into pending literals.
                let mut b = 0usize;
                while b < c && pos - b > lit_start && base[c - b - 1] == target[pos - b - 1] {
                    b += 1;
                }
                let m_start_t = pos - b;
                let m_start_b = c - b;
                let m_len = f + b;
                if m_len >= MIN_MATCH {
                    emit(&mut out, &target[lit_start..m_start_t], m_len, m_start_b);
                    pos = m_start_t + m_len;
                    lit_start = pos;
                    expect = Some(m_start_b + m_len);
                    continue;
                }
            }
        }
        pos += 1;
    }
    if lit_start < target.len() {
        emit(&mut out, &target[lit_start..], 0, 0);
    }
    out
}

/// Header of a delta blob, read without applying it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeltaHeader {
    pub base_sha: [u8; 32],
    pub base_len: u64,
    pub target_len: u64,
    pub ops_offset: usize,
}

pub(crate) fn parse_delta_header(blob: &[u8]) -> Result<DeltaHeader, String> {
    if blob.len() < DELTA_MAGIC.len() + 32 || &blob[..DELTA_MAGIC.len()] != DELTA_MAGIC {
        return Err("not a PVDL delta blob".into());
    }
    let mut base_sha = [0u8; 32];
    base_sha.copy_from_slice(&blob[5..37]);
    let mut cur = 37usize;
    let base_len = read_varint(blob, &mut cur).map_err(|e| e.to_string())?;
    let target_len = read_varint(blob, &mut cur).map_err(|e| e.to_string())?;
    Ok(DeltaHeader {
        base_sha,
        base_len,
        target_len,
        ops_offset: cur,
    })
}

/// Apply a delta blob to `base`. `max_target` bounds the output allocation.
pub(crate) fn apply_delta(blob: &[u8], base: &[u8], max_target: u64) -> Result<Vec<u8>, String> {
    let h = parse_delta_header(blob)?;
    if h.base_len != base.len() as u64 {
        return Err("delta base length mismatch".into());
    }
    if h.target_len > max_target {
        return Err("delta target length exceeds limit".into());
    }
    let target_len = usize::try_from(h.target_len).map_err(|_| "target length overflow")?;
    let mut out = Vec::with_capacity(target_len);
    let mut cur = h.ops_offset;
    while out.len() < target_len {
        let lit = read_varint(blob, &mut cur).map_err(|e| e.to_string())?;
        let lit = usize::try_from(lit).map_err(|_| "literal overflow")?;
        let end = cur.checked_add(lit).ok_or("literal overflow")?;
        if end > blob.len() || out.len() + lit > target_len {
            return Err("delta literal run out of bounds".into());
        }
        out.extend_from_slice(&blob[cur..end]);
        cur = end;
        let copy = read_varint(blob, &mut cur).map_err(|e| e.to_string())?;
        if copy > 0 {
            let off = read_varint(blob, &mut cur).map_err(|e| e.to_string())?;
            let copy = usize::try_from(copy).map_err(|_| "copy overflow")?;
            let off = usize::try_from(off).map_err(|_| "offset overflow")?;
            let src_end = off.checked_add(copy).ok_or("copy overflow")?;
            if src_end > base.len() || out.len() + copy > target_len {
                return Err("delta copy out of bounds".into());
            }
            out.extend_from_slice(&base[off..src_end]);
        } else if lit == 0 {
            return Err("empty delta op".into());
        }
    }
    if cur != blob.len() {
        return Err("trailing bytes after delta ops".into());
    }
    Ok(out)
}

/// Content-defined sketch for picking the most similar base: the set of
/// 16-byte-block hashes at positions where the hash has its low bits clear.
pub(crate) fn sketch(bytes: &[u8]) -> Vec<u32> {
    let mut v = Vec::new();
    if bytes.len() < BLOCK {
        return v;
    }
    for i in 0..=bytes.len() - BLOCK {
        let h = block_hash32(&bytes[i..]);
        if h & 0x1F == 0 {
            v.push(h);
        }
    }
    v.sort_unstable();
    v.dedup();
    v
}

/// Number of shared elements between two sorted, deduplicated sketches.
pub(crate) fn sketch_overlap(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                n += 1;
                i += 1;
                j += 1;
            }
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn roundtrip(base: &[u8], target: &[u8]) -> usize {
        let sha = prism_isa::sha256(base);
        let blob = encode_delta(base, &sha, target);
        let back = apply_delta(&blob, base, target.len() as u64).unwrap();
        assert_eq!(back, target);
        let h = parse_delta_header(&blob).unwrap();
        assert_eq!(h.base_sha, sha);
        blob.len()
    }

    #[test]
    fn identical_and_empty() {
        let base: Vec<u8> = (0..50_000u32).map(|i| (i * 7 % 251) as u8).collect();
        assert!(roundtrip(&base, &base) < 64);
        roundtrip(&base, &[]);
        roundtrip(&[], &base[..100]);
        roundtrip(&[], &[]);
        roundtrip(&base[..10], &base[..5]);
    }

    #[test]
    fn small_edit_is_small() {
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let base: Vec<u8> = (0..200_000).map(|_| (rng(&mut s) % 26 + 97) as u8).collect();
        let mut target = base.clone();
        target.splice(70_000..70_000, b"a brand new paragraph of text".iter().copied());
        target.drain(150_000..150_100);
        target[10] = b'!';
        let n = roundtrip(&base, &target);
        assert!(n < 300, "delta too large: {n}");
    }

    #[test]
    fn random_pairs_roundtrip() {
        let mut s = 0xDEAD_BEEF_u64;
        for _ in 0..200 {
            let bl = (rng(&mut s) % 5000) as usize;
            let base: Vec<u8> = (0..bl).map(|_| (rng(&mut s) % 4) as u8).collect();
            let mut target = base.clone();
            for _ in 0..(rng(&mut s) % 6) {
                let at = if target.is_empty() { 0 } else { (rng(&mut s) as usize) % target.len() };
                match rng(&mut s) % 3 {
                    0 => target.insert(at, rng(&mut s) as u8),
                    1 if !target.is_empty() => {
                        target.remove(at);
                    }
                    _ => target.extend((0..rng(&mut s) % 40).map(|_| rng(&mut s) as u8)),
                }
            }
            roundtrip(&base, &target);
        }
    }

    #[test]
    fn hostile_blobs_fail_cleanly() {
        let base = vec![7u8; 1000];
        let sha = prism_isa::sha256(&base);
        let good = encode_delta(&base, &sha, &[7u8; 900]);
        assert!(apply_delta(&good, &base[..999], 1 << 20).is_err());
        assert!(apply_delta(&good, &base, 10).is_err());
        assert!(apply_delta(b"PVDL\x01", &base, 1 << 20).is_err());
        for cut in 0..good.len() {
            let _ = apply_delta(&good[..cut], &base, 1 << 20);
        }
        let mut s = 99u64;
        for _ in 0..2000 {
            let mut m = good.clone();
            let at = (rng(&mut s) as usize) % m.len();
            m[at] = rng(&mut s) as u8;
            if let Ok(out) = apply_delta(&m, &base, 1 << 20) {
                assert!(out.len() <= 1 << 20);
            }
        }
        // Copy pointing past the base.
        let mut evil = Vec::new();
        evil.extend_from_slice(DELTA_MAGIC);
        evil.extend_from_slice(&sha);
        write_varint(1000, &mut evil);
        write_varint(10, &mut evil);
        write_varint(0, &mut evil);
        write_varint(10, &mut evil);
        write_varint(995, &mut evil);
        assert!(apply_delta(&evil, &base, 1 << 20).is_err());
    }

    #[test]
    fn delta_paths_parse_strictly() {
        let t = [0xABu8; 32];
        let b = [0x01u8; 32];
        let p = delta_path(&t, &b);
        assert_eq!(parse_delta_path(&p), Some((t, b)));
        assert_eq!(parse_delta_path(&p.to_uppercase()), None);
        assert_eq!(parse_delta_path("chunks/abc"), None);
        assert_eq!(parse_delta_path(&p[..p.len() - 1]), None);
    }

    #[test]
    fn sketch_prefers_similar() {
        let mut s = 42u64;
        let a: Vec<u8> = (0..60_000).map(|_| rng(&mut s) as u8).collect();
        let b: Vec<u8> = (0..60_000).map(|_| rng(&mut s) as u8).collect();
        let mut a2 = a.clone();
        a2[30_000] ^= 1;
        let sa = sketch(&a2);
        assert!(sketch_overlap(&sa, &sketch(&a)) > 10 * sketch_overlap(&sa, &sketch(&b)).max(1));
    }
}
