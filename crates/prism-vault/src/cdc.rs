#![forbid(unsafe_code)]

//! Deterministic FastCDC gear-hash chunker with configurable bounds.
//!
//! Uses a fixed splitmix64/xorshift64* gear table matching `prism-archive`'s
//! seed (`0x9E37_79B9_7F4A_7C15`), so identical byte streams always produce
//! identical chunk boundaries across runs and platforms.

use std::io::Read;

/// Algorithm identifier recorded in `PRISM_VAULT_MANIFEST_V2` headers.
pub const CDC_ALGO_ID: &str = "fastcdc-gear-v1";

/// Default minimum chunk size (16 KiB).
pub const DEFAULT_MIN_CHUNK: usize = 16 * 1024;
/// Default target average chunk size (64 KiB).
pub const DEFAULT_AVG_CHUNK: usize = 64 * 1024;
/// Default maximum chunk size (256 KiB).
pub const DEFAULT_MAX_CHUNK: usize = 256 * 1024;

/// Fixed deterministic 256-entry gear-hash table.
const GEAR_TABLE: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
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

/// FastCDC boundary configuration.
///
/// `avg_chunk` must be a power of two in `[64, 1 << 30]`, with
/// `0 < min_chunk <= avg_chunk <= max_chunk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CdcConfig {
    pub min_chunk: usize,
    pub avg_chunk: usize,
    pub max_chunk: usize,
}

impl Default for CdcConfig {
    fn default() -> Self {
        Self {
            min_chunk: DEFAULT_MIN_CHUNK,
            avg_chunk: DEFAULT_AVG_CHUNK,
            max_chunk: DEFAULT_MAX_CHUNK,
        }
    }
}

impl CdcConfig {
    /// Validate configuration invariants.
    pub fn validate(self) -> Result<(), String> {
        if self.min_chunk == 0 {
            return Err("min_chunk must be > 0".to_string());
        }
        if !self.avg_chunk.is_power_of_two() {
            return Err(format!(
                "avg_chunk ({}) must be a power of two",
                self.avg_chunk
            ));
        }
        if self.avg_chunk < 64 || self.avg_chunk > (1 << 30) {
            return Err(format!(
                "avg_chunk ({}) must be in [64, 1<<30]",
                self.avg_chunk
            ));
        }
        if self.min_chunk > self.avg_chunk {
            return Err(format!(
                "min_chunk ({}) must be <= avg_chunk ({})",
                self.min_chunk, self.avg_chunk
            ));
        }
        if self.avg_chunk > self.max_chunk {
            return Err(format!(
                "avg_chunk ({}) must be <= max_chunk ({})",
                self.avg_chunk, self.max_chunk
            ));
        }
        Ok(())
    }

    /// Compute normalized FastCDC masks (`mask_s` stricter before `avg_chunk`,
    /// `mask_l` looser from `avg_chunk` to `max_chunk`), placed in bits 32..
    /// so every byte mixes cleanly through the left-shift register.
    #[inline]
    fn masks(self) -> (u64, u64) {
        let bits = self.avg_chunk.trailing_zeros();
        let s_bits = (bits + 1).min(32);
        let l_bits = bits.saturating_sub(1).max(1);
        let mask_s = ((1u64 << s_bits) - 1) << 32;
        let mask_l = ((1u64 << l_bits) - 1) << 32;
        (mask_s, mask_l)
    }
}

/// Find the end offset (relative to `0`) of the next chunk in `data`.
/// Assumes `!data.is_empty()` and `cfg` is validated.
#[inline]
fn next_cut(data: &[u8], cfg: CdcConfig) -> usize {
    let len = data.len();
    if len <= cfg.min_chunk {
        return len;
    }
    let (mask_s, mask_l) = cfg.masks();
    let max_end = cfg.max_chunk.min(len);
    let mid = cfg.avg_chunk.min(max_end);
    let mut h: u64 = 0;
    let mut pos = cfg.min_chunk;
    while pos < mid {
        h = (h << 1).wrapping_add(GEAR_TABLE[data[pos] as usize]);
        if (h & mask_s) == 0 {
            return pos;
        }
        pos += 1;
    }
    while pos < max_end {
        h = (h << 1).wrapping_add(GEAR_TABLE[data[pos] as usize]);
        if (h & mask_l) == 0 {
            return pos;
        }
        pos += 1;
    }
    max_end
}

/// Partition `data` into contiguous deterministic `[start, end)` chunk ranges.
/// Returns an empty vector for empty input.
pub fn fastcdc_ranges(data: &[u8], cfg: CdcConfig) -> Vec<(usize, usize)> {
    debug_assert!(cfg.validate().is_ok());
    if data.is_empty() {
        return Vec::new();
    }
    let mut ranges = Vec::with_capacity((data.len() / cfg.avg_chunk).max(1));
    let mut start = 0usize;
    while start < data.len() {
        let cut = next_cut(&data[start..], cfg);
        let end = start + cut;
        ranges.push((start, end));
        start = end;
    }
    ranges
}

/// Stream-chunk a reader with bounded memory, invoking `on_chunk` for each
/// chunk in exact order. Produces identical chunk boundaries to
/// [`fastcdc_ranges`] over the concatenated input bytes.
pub fn chunk_reader<R, F>(
    reader: &mut R,
    cfg: CdcConfig,
    mut on_chunk: F,
) -> std::io::Result<u64>
where
    R: Read,
    F: FnMut(&[u8]) -> std::io::Result<()>,
{
    debug_assert!(cfg.validate().is_ok());
    let buf_cap = cfg.max_chunk.saturating_mul(2).max(128 * 1024);
    let mut buf = vec![0u8; buf_cap];
    let mut filled = 0usize;
    let mut total: u64 = 0;
    let mut eof = false;

    loop {
        while !eof && filled < buf_cap {
            let n = reader.read(&mut buf[filled..])?;
            if n == 0 {
                eof = true;
                break;
            }
            filled += n;
        }

        let mut consumed = 0usize;
        while consumed < filled {
            let rem = filled - consumed;
            if !eof && rem < cfg.max_chunk {
                break;
            }
            let cut = next_cut(&buf[consumed..filled], cfg);
            on_chunk(&buf[consumed..consumed + cut])?;
            total += cut as u64;
            consumed += cut;
        }

        if consumed > 0 {
            buf.copy_within(consumed..filled, 0);
            filled -= consumed;
        }

        if eof {
            break;
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn pseudo_random(seed: u64, len: usize) -> Vec<u8> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u8
            })
            .collect()
    }

    #[test]
    fn ranges_cover_input_and_match_streaming() {
        let cfg = CdcConfig {
            min_chunk: 512,
            avg_chunk: 2048,
            max_chunk: 8192,
        };
        assert!(cfg.validate().is_ok());
        for len in [0usize, 1, 511, 512, 513, 2048, 8192, 50_000] {
            let data = pseudo_random(0x1234_5678 + len as u64, len);
            let ranges = fastcdc_ranges(&data, cfg);
            let mut cursor = 0usize;
            for &(s, e) in &ranges {
                assert_eq!(s, cursor);
                assert!(e > s);
                assert!(e - s <= cfg.max_chunk);
                if e < len {
                    assert!(e - s >= cfg.min_chunk);
                }
                cursor = e;
            }
            assert_eq!(cursor, len);

            let mut streamed = Vec::new();
            let total = chunk_reader(&mut Cursor::new(&data), cfg, |c| {
                streamed.push(c.to_vec());
                Ok(())
            })
            .unwrap();
            assert_eq!(total as usize, len);
            let expected: Vec<Vec<u8>> = ranges
                .iter()
                .map(|&(s, e)| data[s..e].to_vec())
                .collect();
            assert_eq!(streamed, expected);
        }
    }

    #[test]
    fn config_validation_rejects_invalid() {
        assert!(CdcConfig { min_chunk: 0, avg_chunk: 1024, max_chunk: 4096 }
            .validate()
            .is_err());
        assert!(CdcConfig { min_chunk: 512, avg_chunk: 1000, max_chunk: 4096 }
            .validate()
            .is_err());
        assert!(CdcConfig { min_chunk: 2048, avg_chunk: 1024, max_chunk: 4096 }
            .validate()
            .is_err());
        assert!(CdcConfig { min_chunk: 512, avg_chunk: 4096, max_chunk: 2048 }
            .validate()
            .is_err());
    }

    #[test]
    fn shift_resynchronizes_most_chunks() {
        let cfg = CdcConfig {
            min_chunk: 512,
            avg_chunk: 2048,
            max_chunk: 8192,
        };
        let a = pseudo_random(0xCAFE_BABE_DEAD_BEEF, 256 * 1024);
        let mut b = Vec::with_capacity(a.len() + 37);
        b.extend_from_slice(&a[..500]);
        b.extend_from_slice(b"inserted-bytes-near-start-0123456789!");
        b.extend_from_slice(&a[500..]);

        let ra = fastcdc_ranges(&a, cfg);
        let rb = fastcdc_ranges(&b, cfg);
        let set_a: std::collections::HashSet<&[u8]> =
            ra.iter().map(|&(s, e)| &a[s..e]).collect();
        let reused = rb.iter().filter(|&&(s, e)| set_a.contains(&b[s..e])).count();
        assert!(
            reused * 10 >= rb.len() * 9,
            "expected >=90% chunk reuse after small insert, got {reused}/{}",
            rb.len()
        );
    }
}
