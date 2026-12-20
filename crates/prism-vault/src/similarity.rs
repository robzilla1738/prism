#![forbid(unsafe_code)]

//! Content-defined rolling superfeature similarity index (`index/sim.idx`).
//!
//! Enables cross-file, cross-rename, and cross-snapshot delta compression:
//! when a chunk misses exact SHA-256 deduplication, we extract `S = 3`
//! Odess/Finesse-style superfeatures from a single rolling Gear pass over the
//! chunk (`K = 9` affine max-hash features grouped 3×3) and look up matching
//! stored chunk digests across the entire vault.
//!
//! Format (`PVSM\x01\0\0\0`, little-endian, CRC32C-protected):
//! - Header: magic `[8]`, `count: u32 LE`
//! - Entries (`count`): `superfeature: u64 LE`, `chunk_sha256: [u8; 32]`
//! - Footer: `crc32c: u32 LE`
//!
//! Strictly a derived, rebuildable acceleration structure: deleting or
//! corrupting it degrades cleanly to exact dedup + same-path delta without
//! ever affecting correctness.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use prism_lzx::v7::crc32c;

use crate::{write_atomic, Result};

pub(crate) const SIM_INDEX_MAGIC: &[u8; 8] = b"PVSM\x01\0\0\0";
pub(crate) const SIM_INDEX_FILE: &str = "sim.idx";
/// Minimum chunk size indexed for cross-file similarity lookup.
pub(crate) const MIN_SIM_CHUNK_BYTES: usize = 4096;
/// Maximum entries kept in `sim.idx` (bounds disk/RAM footprint cleanly).
const MAX_SIM_ENTRIES: usize = 65_536;
const NUM_FEATURES: usize = 9;
pub(crate) const NUM_SUPERFEATURES: usize = 3;

/// Deterministic affine transform parameters `(a_i, b_i)` for Finesse features.
const AFFINE_PARAMS: [(u64, u64); NUM_FEATURES] = [
    (0x9E37_79B9_7F4A_7C15, 0x243F_6A88_85A3_08D3),
    (0xBF58_476D_1CE4_E5B9, 0x1319_8A2E_0370_7344),
    (0x94D0_49BB_1331_11EB, 0xA409_3822_299F_31D0),
    (0xD6E8_FEB8_6659_FD93, 0x082E_FA98_EC4E_6C89),
    (0xA076_1D64_78BD_642F, 0x4528_21E6_38D0_1377),
    (0xE703_7ED1_A0B4_28DB, 0xBE54_66CF_34E9_0C6C),
    (0x8EBC_6AF0_9C88_C6E3, 0xC0AC_29B7_C97C_50DD),
    (0x5899_65CC_7537_4CC3, 0x3F84_D5B5_B547_0917),
    (0x2D35_8DCC_AA6C_78A5, 0x9216_D5D9_8979_FB1B),
];

/// Fixed Gear table for rolling content-defined feature sampling.
const GEAR: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut s: u64 = 0x517C_C1B7_2722_0A95;
    let mut i = 0;
    while i < 256 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        table[i] = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        i += 1;
    }
    table
};

/// Compute `NUM_SUPERFEATURES` content-defined rolling superfeatures for `bytes`.
/// Single linear pass using a Gear mask to sample ~1 in 64 byte positions.
pub(crate) fn compute_superfeatures(bytes: &[u8]) -> Option<[u64; NUM_SUPERFEATURES]> {
    if bytes.len() < MIN_SIM_CHUNK_BYTES {
        return None;
    }
    let mut best = [0u64; NUM_FEATURES];
    let mut h: u64 = 0;
    let mut sampled = 0usize;
    // Gear mask selects ~1/64 rolling anchors for speed + shift invariance.
    const SAMPLE_MASK: u64 = 0x3F00_0000_0000_0000;
    for &b in bytes {
        h = (h << 1).wrapping_add(GEAR[b as usize]);
        if (h & SAMPLE_MASK) == 0 {
            sampled += 1;
            let hv = h ^ (h >> 33);
            for i in 0..NUM_FEATURES {
                let (a, c) = AFFINE_PARAMS[i];
                let feat = hv.wrapping_mul(a).wrapping_add(c);
                if feat > best[i] {
                    best[i] = feat;
                }
            }
        }
    }
    if sampled == 0 {
        return None;
    }
    let mut sf = [0u64; NUM_SUPERFEATURES];
    for g in 0..NUM_SUPERFEATURES {
        let mut x = 0xCBF2_9CE4_8422_2325u64 ^ (g as u64);
        for k in 0..3 {
            x ^= best[g * 3 + k];
            x = x.wrapping_mul(0x0100_0000_01B3);
        }
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        sf[g] = x ^ (x >> 31);
    }
    Some(sf)
}

/// Maps rolling superfeatures -> candidate chunk SHA-256 digest.
#[derive(Debug, Clone, Default)]
pub(crate) struct SimilarityIndex {
    map: HashMap<u64, [u8; 32]>,
}

impl SimilarityIndex {
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    pub(crate) fn insert_chunk(&mut self, bytes: &[u8], digest: [u8; 32]) -> bool {
        let Some(sfs) = compute_superfeatures(bytes) else {
            return false;
        };
        if self.map.len() >= MAX_SIM_ENTRIES {
            return false;
        }
        let mut inserted = false;
        for sf in sfs {
            if let std::collections::hash_map::Entry::Vacant(v) = self.map.entry(sf) {
                v.insert(digest);
                inserted = true;
            }
        }
        inserted
    }

    /// Return candidate base chunk digests matching `bytes` ordered by number
    /// of shared superfeatures (descending).
    pub(crate) fn lookup_candidates(&self, bytes: &[u8]) -> Vec<[u8; 32]> {
        let Some(sfs) = compute_superfeatures(bytes) else {
            return Vec::new();
        };
        let mut hits: Vec<([u8; 32], usize)> = Vec::with_capacity(NUM_SUPERFEATURES);
        for sf in sfs {
            if let Some(&cand) = self.map.get(&sf) {
                if let Some((_, count)) = hits.iter_mut().find(|(d, _)| *d == cand) {
                    *count += 1;
                } else {
                    hits.push((cand, 1));
                }
            }
        }
        hits.sort_by(|a, b| b.1.cmp(&a.1));
        hits.into_iter().map(|(d, _)| d).collect()
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut items: Vec<(u64, [u8; 32])> = self.map.iter().map(|(&k, &v)| (k, v)).collect();
        items.sort_unstable_by_key(|(k, _)| *k);
        let mut out = Vec::with_capacity(12 + items.len() * 40 + 4);
        out.extend_from_slice(SIM_INDEX_MAGIC);
        out.extend_from_slice(&(items.len() as u32).to_le_bytes());
        for (sf, d) in items {
            out.extend_from_slice(&sf.to_le_bytes());
            out.extend_from_slice(&d);
        }
        let crc = crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> std::result::Result<Self, String> {
        if bytes.len() < 16 || &bytes[..8] != SIM_INDEX_MAGIC {
            return Err("bad sim.idx magic or truncated".to_string());
        }
        let body_len = bytes.len() - 4;
        let body = &bytes[..body_len];
        let want_crc = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
        if crc32c(body) != want_crc {
            return Err("sim.idx CRC32C mismatch".to_string());
        }
        let count = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;
        if count > MAX_SIM_ENTRIES || 12 + count.saturating_mul(40) != body_len {
            return Err("sim.idx entry count mismatch".to_string());
        }
        let mut map = HashMap::with_capacity(count);
        let mut cur = 12usize;
        for _ in 0..count {
            let sf = u64::from_le_bytes(body[cur..cur + 8].try_into().unwrap());
            let mut d = [0u8; 32];
            d.copy_from_slice(&body[cur + 8..cur + 40]);
            cur += 40;
            map.insert(sf, d);
        }
        Ok(Self { map })
    }
}

pub(crate) fn sim_index_path(vault_root: &Path) -> PathBuf {
    vault_root.join(crate::index::INDEX_REL_DIR).join(SIM_INDEX_FILE)
}

pub(crate) fn sim_index_size(vault_root: &Path) -> u64 {
    fs::metadata(sim_index_path(vault_root))
        .map(|m| m.len())
        .unwrap_or(0)
}

/// Best-effort load: missing or corrupt `sim.idx` degrades cleanly to empty.
pub(crate) fn load_or_empty(vault_root: &Path) -> SimilarityIndex {
    let Ok(bytes) = fs::read(sim_index_path(vault_root)) else {
        return SimilarityIndex::default();
    };
    SimilarityIndex::decode(&bytes).unwrap_or_default()
}

pub(crate) fn save(vault_root: &Path, idx: &SimilarityIndex, durable: bool) -> Result<()> {
    let p = sim_index_path(vault_root);
    let encoded = idx.encode();
    if durable {
        write_atomic(&p, &encoded, "sim")
    } else {
        crate::metadata_v3::write_fast_atomic(&p, &encoded, "sim")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(seed: u64, len: usize) -> Vec<u8> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn superfeatures_find_edited_chunk_and_roundtrip() {
        let a = pseudo(0xABCD_1234, 65_536);
        let b = pseudo(0x5555_9999, 65_536);
        let mut a_edit = a.clone();
        a_edit.splice(20_000..20_000, b"small inserted line\n".iter().copied());
        a_edit[50_000] ^= 0x33;

        let mut idx = SimilarityIndex::default();
        idx.insert_chunk(&b, [0xBB; 32]);
        idx.insert_chunk(&a, [0xAA; 32]);

        let cands = idx.lookup_candidates(&a_edit);
        assert_eq!(cands.first().copied(), Some([0xAA; 32]));

        let mut enc = idx.encode();
        let dec = SimilarityIndex::decode(&enc).unwrap();
        assert_eq!(dec.lookup_candidates(&a_edit).first().copied(), Some([0xAA; 32]));
        enc[15] ^= 1;
        assert!(SimilarityIndex::decode(&enc).is_err());
    }

    #[test]
    fn small_chunks_ignored() {
        let small = vec![42u8; MIN_SIM_CHUNK_BYTES - 1];
        assert!(compute_superfeatures(&small).is_none());
    }
}
