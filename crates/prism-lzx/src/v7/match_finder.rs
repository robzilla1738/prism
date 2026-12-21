//! Pooled, base-offset-stamped match finders and SIMD match-length comparison.
//!
//! Includes:
//! - `count_simd`: NEON 16B / AVX2 32B / portable 8B common-prefix length.
//! - `DFast2`: zero-reset 8B long + 2-way 4B short hash table (Fast/Auto mode).
//! - `CompactBt4`: <=16 MiB prefetched binary tree + 2-slot `head3` + `head2`.
//! - `Ldm`: 4 MiB rolling hash covering 128+ MiB distances (Dense/Ultra mode).

/// Portable 8-byte XOR common-prefix length (reference implementation).
#[inline(always)]
pub fn count_portable(d: &[u8], a: usize, b: usize, limit: usize) -> usize {
    let max = limit.saturating_sub(b);
    let mut n = 0usize;
    while n + 8 <= max {
        let xa = u64::from_le_bytes(d[a + n..a + n + 8].try_into().unwrap());
        let xb = u64::from_le_bytes(d[b + n..b + n + 8].try_into().unwrap());
        let diff = xa ^ xb;
        if diff != 0 {
            return n + (diff.trailing_zeros() >> 3) as usize;
        }
        n += 8;
    }
    while n < max && d[a + n] == d[b + n] {
        n += 1;
    }
    n
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
unsafe fn count_neon(d: &[u8], a: usize, b: usize, limit: usize) -> usize {
    use core::arch::aarch64::{vceqq_u8, vld1q_u8, vminvq_u8};
    let max = limit.saturating_sub(b);
    let p = d.as_ptr();
    // Fast 8-byte XOR exit first: ~80% of LZ matches end within 8 bytes, where
    // NEON vminvq_u8 latency hurts compared to scalar u64 XOR + trailing_zeros.
    if max >= 8 {
        let xa = core::ptr::read_unaligned(p.add(a) as *const u64).to_le();
        let xb = core::ptr::read_unaligned(p.add(b) as *const u64).to_le();
        let diff = xa ^ xb;
        if diff != 0 {
            return (diff.trailing_zeros() >> 3) as usize;
        }
    } else {
        let mut n = 0usize;
        while n < max && *p.add(a + n) == *p.add(b + n) {
            n += 1;
        }
        return n;
    }
    let mut n = 8usize;
    while n + 16 <= max {
        // SAFETY: `a < b` and `b + n + 16 <= limit <= d.len()`.
        let va = vld1q_u8(p.add(a + n));
        let vb = vld1q_u8(p.add(b + n));
        if vminvq_u8(vceqq_u8(va, vb)) != 0xFF {
            let xa = core::ptr::read_unaligned(p.add(a + n) as *const u64).to_le();
            let xb = core::ptr::read_unaligned(p.add(b + n) as *const u64).to_le();
            let diff = xa ^ xb;
            if diff != 0 {
                return n + (diff.trailing_zeros() >> 3) as usize;
            }
            let xa2 = core::ptr::read_unaligned(p.add(a + n + 8) as *const u64).to_le();
            let xb2 = core::ptr::read_unaligned(p.add(b + n + 8) as *const u64).to_le();
            return n + 8 + ((xa2 ^ xb2).trailing_zeros() >> 3) as usize;
        }
        n += 16;
    }
    while n + 8 <= max {
        let xa = core::ptr::read_unaligned(p.add(a + n) as *const u64).to_le();
        let xb = core::ptr::read_unaligned(p.add(b + n) as *const u64).to_le();
        let diff = xa ^ xb;
        if diff != 0 {
            return n + (diff.trailing_zeros() >> 3) as usize;
        }
        n += 8;
    }
    while n < max && *p.add(a + n) == *p.add(b + n) {
        n += 1;
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_avx2(d: &[u8], a: usize, b: usize, limit: usize) -> usize {
    use core::arch::x86_64::{__m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};
    let max = limit.saturating_sub(b);
    let p = d.as_ptr();
    let mut n = 0usize;
    while n + 32 <= max {
        // SAFETY: `a < b` and `b + n + 32 <= limit <= d.len()`.
        let va = _mm256_loadu_si256(p.add(a + n) as *const __m256i);
        let vb = _mm256_loadu_si256(p.add(b + n) as *const __m256i);
        let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) as u32;
        if mask != u32::MAX {
            return n + (!mask).trailing_zeros() as usize;
        }
        n += 32;
    }
    while n + 8 <= max {
        let xa = core::ptr::read_unaligned(p.add(a + n) as *const u64).to_le();
        let xb = core::ptr::read_unaligned(p.add(b + n) as *const u64).to_le();
        let diff = xa ^ xb;
        if diff != 0 {
            return n + (diff.trailing_zeros() >> 3) as usize;
        }
        n += 8;
    }
    while n < max && *p.add(a + n) == *p.add(b + n) {
        n += 1;
    }
    n
}

/// SIMD-accelerated length of common prefix between `d[a..]` and `d[b..]` (`a < b`).
#[inline(always)]
pub fn count_simd(d: &[u8], a: usize, b: usize, limit: usize) -> usize {
    debug_assert!(a < b && limit <= d.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: bounds checked by caller (debug_assert + slice len invariant).
        if limit <= d.len() && a < b {
            return unsafe { count_neon(d, a, b, limit) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && limit <= d.len() && a < b {
            // SAFETY: AVX2 runtime-checked and bounds checked above.
            return unsafe { count_avx2(d, a, b, limit) };
        }
    }
    count_portable(d, a, b, limit)
}

#[inline(always)]
fn r32(d: &[u8], p: usize) -> u32 {
    debug_assert!(p + 4 <= d.len());
    // SAFETY: callers always clamp `p` strictly below `d.len() - 8`.
    unsafe { core::ptr::read_unaligned(d.as_ptr().add(p) as *const u32) }.to_le()
}

#[inline(always)]
fn r64(d: &[u8], p: usize) -> u64 {
    debug_assert!(p + 8 <= d.len());
    // SAFETY: callers always clamp `p` strictly below `d.len() - 8`.
    unsafe { core::ptr::read_unaligned(d.as_ptr().add(p) as *const u64) }.to_le()
}

const DF_STAMP_BITS: u32 = 24;
const DF_STAMP_MASK: u32 = (1u32 << DF_STAMP_BITS) - 1;
const DF_TAG_MASK: u32 = !DF_STAMP_MASK;
const DF_MAX_WIN: usize = 1usize << 22; // 4 MiB max search window for tagged u32 DFast2

#[inline(always)]
fn hash8_tag(v: u64, bits: u32) -> (usize, u32) {
    let h = v.wrapping_mul(0xCF1B_BCDC_BBA5_AA63);
    ((h >> (64 - bits)) as usize, ((h >> 12) as u32) & DF_TAG_MASK)
}

#[inline(always)]
fn hash5_tag(v: u64, bits: u32) -> (usize, u32) {
    // Mask low 40 bits so bits 32..63 all mix bytes 0..4; index (bits 46..64) and tag (bits 32..40) are disjoint.
    let h = (v & 0x0000_00FF_FFFF_FFFF).wrapping_mul(0x9E37_79B1_85EB_CA87);
    ((h >> (64 - bits)) as usize, ((h >> 8) as u32) & DF_TAG_MASK)
}

#[inline(always)]
fn hash8(v: u64, bits: u32) -> usize {
    (v.wrapping_mul(0xCF1B_BCDC_BBA5_AA63) >> (64 - bits)) as usize
}

#[inline(always)]
fn hash4(v: u32, bits: u32) -> usize {
    (v.wrapping_mul(0x9E37_79B1) >> (32 - bits)) as usize
}

#[inline(always)]
fn hash3(d: &[u8], p: usize, bits: u32) -> usize {
    let v = (d[p] as u32) | ((d[p + 1] as u32) << 8) | ((d[p + 2] as u32) << 16);
    (v.wrapping_mul(0x1E35_A7BD) >> (32 - bits)) as usize
}

#[inline(always)]
fn hash2(d: &[u8], p: usize) -> usize {
    ((d[p] as usize) << 8) | d[p + 1] as usize
}

#[inline(always)]
fn prefetch<T>(_ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(_ptr.cast(), core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) _ptr, options(readonly, nostack, preserves_flags));
    }
}

/// One LZ sequence emitted by match finders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LzSeq {
    pub ll: u32,
    pub ml: u32,
    pub dist: u32,
}

/// Compact 8-byte sequence emitted by `DFast2Tables::parse_raw`.
/// Values `>= u16::MAX` store `u16::MAX` and push the full `u32` to `ovf_ll` / `ovf_ml` in order.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RawSeq {
    pub dist: u32,
    pub ll: u16,
    pub ml: u16,
}

// ===========================================================================
// DFast2: Pooled Zero-Reset 8B Long + 2-Way 4B/5B Short Hash Table
// ===========================================================================

/// Reusable zero-reset hash tables for Fast/Auto mode using base-offset stamping.
///
/// Entries store `base + pos` (0 = empty). Advancing `base` between frames avoids
/// filling megabytes with sentinel values until `base` approaches `1 << 30`.
pub struct DFast2Tables {
    long: Vec<u32>,
    short: Vec<u32>,
    hl_bits: u32,
    hs_bits: u32,
    base: u32,
    end_st: u32,
    frame_min_st: u32,
}

impl DFast2Tables {
    fn table_bits(level: u8, input_len: usize, window_log: u8) -> (u32, u32) {
        if input_len <= 4 << 10 {
            (12, 11)
        } else if input_len <= 16 << 10 {
            (13, 12)
        } else if input_len <= 64 << 10 {
            (14, 13)
        } else if input_len <= 256 << 10 {
            (15, 14)
        } else if input_len <= 512 << 10 {
            (16, 15)
        } else if level <= 2 {
            (17, 16)
        } else if level <= 3 {
            (18, 16)
        } else {
            let hl = (window_log as u32).clamp(17, 19);
            (hl, hl.saturating_sub(1).max(16))
        }
    }

    pub fn for_level_size(level: u8, input_len: usize, window_log: u8) -> Self {
        let (hl_bits, hs_bits) = Self::table_bits(level, input_len, window_log);
        Self {
            long: vec![0u32; 1 << hl_bits],
            short: vec![0u32; 1 << hs_bits],
            hl_bits,
            hs_bits,
            base: 1,
            end_st: 1,
            frame_min_st: 1,
        }
    }

    /// Reuses existing allocations when `(hl_bits, hs_bits)` changes (O(1) stamp eviction in `prepare`).
    pub fn ensure_for_level_size(&mut self, level: u8, input_len: usize, window_log: u8) {
        let (hl_bits, hs_bits) = Self::table_bits(level, input_len, window_log);
        if self.hl_bits != hl_bits || self.hs_bits != hs_bits {
            if self.long.len() < (1 << hl_bits) {
                self.long.resize(1 << hl_bits, 0);
            }
            if self.short.len() < (1 << hs_bits) {
                self.short.resize(1 << hs_bits, 0);
            }
            self.hl_bits = hl_bits;
            self.hs_bits = hs_bits;
        }
    }

    pub fn is_poolable(&self) -> bool {
        self.long.len() >= (1 << 17) && self.short.len() >= (1 << 16)
    }

    #[inline]
    fn rebase_tagged(&mut self, drop: u32, floor: u32) {
        let hl_len = 1usize << self.hl_bits;
        let hs_len = 1usize << self.hs_bits;
        for e in &mut self.long[..hl_len] {
            let p = *e & DF_STAMP_MASK;
            *e = if p < floor { 0 } else { (*e & DF_TAG_MASK) | (p - drop) };
        }
        for e in &mut self.short[..hs_len] {
            let p = *e & DF_STAMP_MASK;
            *e = if p < floor { 0 } else { (*e & DF_TAG_MASK) | (p - drop) };
        }
        self.frame_min_st = self.frame_min_st.saturating_sub(drop).max(1);
    }

    pub fn prepare(&mut self, data_len: usize, window: usize) -> u32 {
        let win_eff = window.min(DF_MAX_WIN);
        let min_st = self.end_st.max((win_eff as u32).saturating_add(1));
        let first_need = data_len.min(256 * 1024).saturating_add(64);
        if (min_st as usize).saturating_add(first_need) > DF_STAMP_MASK as usize {
            self.long.fill(0);
            self.short.fill(0);
            let b = (win_eff as u32).saturating_add(1);
            self.base = b;
            self.frame_min_st = b;
            self.end_st = b.saturating_add(data_len.min(DF_STAMP_MASK as usize) as u32);
            return b;
        }
        self.base = min_st;
        self.frame_min_st = min_st;
        self.end_st = min_st.saturating_add(data_len as u32 + 64).min(DF_STAMP_MASK);
        min_st
    }

    /// Returns the `wrapping_add` stamp base for contiguous block `[bs..be]` in `encode_all`,
    /// rebasing tagged entries in place (preserving `window` history and 8-bit tags) near `2^24`.
    pub fn prepare_block(&mut self, bs: usize, be: usize, window: usize) -> u32 {
        let win_eff = window.min(DF_MAX_WIN);
        let cur_st = self.base.wrapping_add(bs as u32);
        let blen = be - bs;
        if (cur_st as usize).saturating_add(blen).saturating_add(64) > DF_STAMP_MASK as usize {
            let keep_min = (win_eff as u32).saturating_add(1);
            let drop = cur_st.saturating_sub(keep_min);
            let floor = self.frame_min_st.max(cur_st.saturating_sub(win_eff as u32));
            self.rebase_tagged(drop, floor);
            self.base = keep_min.wrapping_sub(bs as u32);
            self.end_st = keep_min.saturating_add(blen as u32).saturating_add(64);
        } else {
            let next_end = cur_st.saturating_add(blen as u32).saturating_add(64);
            if next_end > self.end_st {
                self.end_st = next_end;
            }
        }
        self.base
    }

    /// Ensures `self.base + buf_len + 64 <= 2^24 - 1` for sliding-window streaming while keeping live tags.
    pub fn ensure_stream(&mut self, buf_len: usize, window: usize) {
        let win_eff = window.min(DF_MAX_WIN);
        let keep_min = (win_eff as u32).saturating_add(1);
        if self.base < keep_min {
            self.reset_stream(win_eff);
            return;
        }
        if (self.base as usize).saturating_add(buf_len).saturating_add(64) > DF_STAMP_MASK as usize {
            let drop = self.base.saturating_sub(keep_min);
            let floor = self.frame_min_st.max(self.base);
            self.rebase_tagged(drop, floor);
            self.base = keep_min;
            self.end_st = keep_min.saturating_add(buf_len as u32).saturating_add(64);
        } else {
            let next_end = self.base.saturating_add(buf_len as u32).saturating_add(64);
            if next_end > self.end_st {
                self.end_st = next_end;
            }
        }
    }

    /// Advances the local-index origin by `drop` bytes after draining `win_buf[..drop]`.
    /// Entries older than `drop` automatically fall below `self.base` and are evicted in O(1).
    pub fn advance_origin(&mut self, drop: usize) {
        self.base = self.base.wrapping_add(drop as u32);
    }

    /// Resets stamped tables on a non-LZ history barrier.
    pub fn reset_stream(&mut self, window: usize) {
        let win_eff = window.min(DF_MAX_WIN);
        self.long.fill(0);
        self.short.fill(0);
        let b = (win_eff as u32).saturating_add(1);
        self.base = b;
        self.frame_min_st = b;
        self.end_st = b;
    }

    /// Returns the base stamp corresponding to `local_idx == 0` when `stream_mode` is active.
    #[inline(always)]
    pub fn stream_base(&self) -> u32 {
        self.base
    }

    /// Phase-invariant cross-block repeat probe & sparse indexer for locally incompressible blocks.
    ///
    /// Checks 16 evenly spaced 128-byte contiguous windows (`2,048` exact 8-byte checks covering all
    /// 128 alignment phases mod 128) against the live `window` history in `self.long`. If `>= 2`
    /// exact matches are found, returns `true` so the caller runs full `DFast2` instead of bailing
    /// out to `Raw`. Otherwise indexes every 128th byte of `[bs..be]` into `self.long` so future
    /// blocks within the `2 MiB` window catch unaligned duplicates referencing this block.
    pub fn probe_and_index_incompressible(
        &mut self,
        d: &[u8],
        bs: usize,
        be: usize,
        window: usize,
        base: u32,
    ) -> bool {
        let len = be.saturating_sub(bs);
        if len < 256 || be > d.len() {
            return false;
        }
        let win_eff = window.min(DF_MAX_WIN);
        let hl_bits = self.hl_bits;
        let hl = self.long.as_mut_ptr();
        let end_p = be.saturating_sub(8);
        let n_win = 16usize;
        let span = 128usize;
        let step_w = (end_p - bs).saturating_sub(span) / n_win.max(1);
        let mut hits = 0usize;
        if bs > 0 && step_w > 0 {
            for k in 0..n_win {
                let start = bs + k * step_w;
                let w_end = (start + span).min(end_p);
                for p in start..w_end {
                    let w = r64(d, p);
                    let (h, tag) = hash8_tag(w, hl_bits);
                    // SAFETY: `hash8_tag` masks to `hl_bits`, bounded by `self.long`.
                    let entry = unsafe { *hl.add(h) };
                    let st_pos = base.wrapping_add(p as u32);
                    let max_dist = p.min(win_eff) as u32;
                    let diff = (tag | st_pos).wrapping_sub(entry);
                    if diff.wrapping_sub(1) < max_dist {
                        let c = p - diff as usize;
                        if c < bs && r64(d, c) == w {
                            hits += 1;
                            if hits >= 2 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        let mut p = bs;
        while p < end_p {
            let w = r64(d, p);
            let (h, tag) = hash8_tag(w, hl_bits);
            let st_pos = base.wrapping_add(p as u32);
            // SAFETY: `hash8_tag` masks to `hl_bits`, bounded by `self.long`.
            unsafe { *hl.add(h) = st_pos | tag };
            p += 127; // prime coprime to DFast2 step 1..=16 so step=16 cannot stay out of phase!
        }
        false
    }

    /// Sliding-window double-fast parse writing raw literals directly and flushing 8-byte `RawSeq`
    /// via a 64-entry L1D stack buffer (`on_batch`), eliminating the 116 MiB `Vec<RawSeq>` roundtrip
    /// and avoiding register-spilling per-sequence callbacks.
    #[allow(clippy::too_many_arguments)]
    pub fn parse_raw_batched(
        &mut self,
        d: &[u8],
        bs: usize,
        be: usize,
        window: usize,
        base: u32,
        reps_in: [u32; 3],
        lits: &mut [u8],
        mut on_batch: impl FnMut(&[RawSeq], &[u8], Option<(u32, u32, u32)>),
    ) -> (usize, usize, [u32; 3], usize) {
        let ilimit = be.saturating_sub(9).min(d.len().saturating_sub(16));
        if ilimit < bs + 8 {
            return (0, 0, reps_in, bs);
        }
        debug_assert!(lits.len() >= (be - bs) + 32);
        let win_eff = window.min(DF_MAX_WIN);
        let hl_bits = self.hl_bits;
        let hs_bits = self.hs_bits;
        let hl = self.long.as_mut_ptr();
        let hs = self.short.as_mut_ptr();
        let dp = d.as_ptr();
        let dlen = d.len();
        let lp_base = lits.as_mut_ptr();
        let mut nl = 0usize;
        let mut rep0 = reps_in[0] as usize;
        let mut rep1 = reps_in[1] as usize;
        let rep2 = reps_in[2] as usize;
        let mut anchor = bs;
        let mut matched = 0usize;
        let mut batch = [RawSeq::default(); 64];
        let mut bn = 0usize;

        let ok_tag = |pos: usize, tag: u32, entry: u32| -> Option<usize> {
            let st_pos = base.wrapping_add(pos as u32);
            debug_assert!(st_pos >= 1 && st_pos <= DF_STAMP_MASK);
            let max_dist = pos.min(win_eff) as u32;
            let diff = (tag | st_pos).wrapping_sub(entry);
            if diff.wrapping_sub(1) < max_dist {
                Some(pos - diff as usize)
            } else {
                None
            }
        };

        let mut ip = bs + usize::from(bs == 0);
        'outer: while ip + 1 < ilimit {
            let mut step = 1usize;
            let mut ip1 = ip + step;
            let mut w = r64(d, ip);
            let (mut h_l, mut tag_l) = hash8_tag(w, hl_bits);
            // SAFETY: `hash8_tag`/`hash5_tag` mask to `hl_bits`/`hs_bits`, bounded by `self.long`/`self.short`.
            let mut il = unsafe { *hl.add(h_l) };
            let (mut h_s, mut tag_s) = hash5_tag(w, hs_bits);
            let mut is = unsafe { *hs.add(h_s) };
            let (mut ms, mut src, mut l);
            loop {
                let w1 = r64(d, ip1);
                let (h_l1, tag_l1) = hash8_tag(w1, hl_bits);
                let il1 = unsafe { *hl.add(h_l1) };
                let (h_s1, tag_s1) = hash5_tag(w1, hs_bits);
                let is1 = unsafe { *hs.add(h_s1) };
                let st = base.wrapping_add(ip as u32);
                debug_assert!(st >= 1 && st <= DF_STAMP_MASK);
                unsafe {
                    *hl.add(h_l) = st | tag_l;
                    *hs.add(h_s) = st | tag_s;
                }
                if step == 1 && rep0 > 0 && rep0 <= ip + 1 && r32(d, ip + 1 - rep0) == w1 as u32 {
                    ms = ip + 1;
                    src = ms - rep0;
                    l = 4 + count_simd(d, src + 4, ms + 4, be);
                    break;
                }
                if let Some(c) = ok_tag(ip, tag_l, il) {
                    if r64(d, c) == w {
                        ms = ip;
                        src = c;
                        l = 8 + count_simd(d, c + 8, ip + 8, be);
                        if l < 16 && step == 1 {
                            if let Some(c3) = ok_tag(ip + 1, tag_l1, il1) {
                                if r64(d, c3) == w1 {
                                    let l3 = 8 + count_simd(d, c3 + 8, ip + 9, be);
                                    if l3 >= l + 2 {
                                        let st1 = base.wrapping_add((ip + 1) as u32);
                                        unsafe { *hl.add(h_l1) = st1 | tag_l1 };
                                        ms = ip + 1;
                                        src = c3;
                                        l = l3;
                                    }
                                }
                            }
                        }
                        break;
                    }
                }
                if let Some(c) = ok_tag(ip, tag_s, is) {
                    if r32(d, c) == w as u32 && unsafe { *dp.add(c + 4) } == (w >> 32) as u8 {
                        let cand_l = 5 + count_simd(d, c + 5, ip + 5, be);
                        if cand_l < 12 {
                            let (h3, t3, m3) = if ip1 == ip + 1 {
                                (h_l1, tag_l1, il1)
                            } else {
                                let (hn, tn) = hash8_tag(r64(d, ip + 1), hl_bits);
                                (hn, tn, unsafe { *hl.add(hn) })
                            };
                            let st1 = base.wrapping_add((ip + 1) as u32);
                            unsafe { *hl.add(h3) = st1 | t3 };
                            if let Some(c3) = ok_tag(ip + 1, t3, m3) {
                                if r64(d, c3) == r64(d, ip + 1) {
                                    ms = ip + 1;
                                    src = c3;
                                    l = 8 + count_simd(d, c3 + 8, ip + 9, be);
                                    break;
                                }
                            }
                        }
                        ms = ip;
                        src = c;
                        l = cand_l;
                        break;
                    }
                }
                step = (1 + ((ip - anchor) >> 7)).min(16);
                ip = ip1;
                ip1 += step;
                w = w1;
                h_l = h_l1;
                tag_l = tag_l1;
                il = il1;
                h_s = h_s1;
                tag_s = tag_s1;
                is = is1;
                if ip1 >= ilimit {
                    break 'outer;
                }
            }
            while ms > anchor && src > 0 && d[ms - 1] == d[src - 1] {
                ms -= 1;
                src -= 1;
                l += 1;
            }
            let ll = ms - anchor;
            if ll > 0 {
                // SAFETY: `lits.len() >= (be - bs) + 32`, `nl + ll <= be - bs`, and `anchor + 16 <= dlen` checked.
                unsafe {
                    if ll <= 16 && anchor + 16 <= dlen {
                        core::ptr::copy_nonoverlapping(dp.add(anchor), lp_base.add(nl), 16);
                    } else {
                        core::ptr::copy_nonoverlapping(dp.add(anchor), lp_base.add(nl), ll);
                    }
                }
                nl += ll;
            }
            let dist = ms - src;
            if dist != rep0 {
                rep1 = rep0;
                rep0 = dist;
            }
            matched += l;
            if ll < u16::MAX as usize && l < u16::MAX as usize {
                batch[bn] = RawSeq { dist: dist as u32, ll: ll as u16, ml: l as u16 };
                bn += 1;
                if bn == 64 {
                    on_batch(&batch, &lits[..nl], None);
                    bn = 0;
                }
            } else {
                if bn > 0 {
                    on_batch(&batch[..bn], &lits[..nl], None);
                    bn = 0;
                }
                on_batch(&[], &lits[..nl], Some((ll as u32, l as u32, dist as u32)));
            }

            let mut next_ip = ms + l;
            anchor = next_ip;
            if l >= 128 {
                let end_m = next_ip.min(ilimit);
                let mut mp = (ms + 32) & !31usize;
                while mp + 8 < end_m {
                    let wm = r64(d, mp);
                    let mv = base.wrapping_add(mp as u32);
                    let (mhl, mtl) = hash8_tag(wm, hl_bits);
                    unsafe { *hl.add(mhl) = mv | mtl };
                    mp += 32;
                }
            }
            if next_ip < ilimit {
                if l >= 5 {
                    let p = ms + 2;
                    let wp = r64(d, p);
                    let pv = base.wrapping_add(p as u32);
                    let (phl, ptl) = hash8_tag(wp, hl_bits);
                    let (phs, pts) = hash5_tag(wp, hs_bits);
                    unsafe {
                        *hl.add(phl) = pv | ptl;
                        *hs.add(phs) = pv | pts;
                    }
                }
                let q = next_ip - 2;
                let wq = r64(d, q);
                let qv = base.wrapping_add(q as u32);
                let (qhl, qtl) = hash8_tag(wq, hl_bits);
                let q1 = next_ip - 1;
                let wq1 = r64(d, q1);
                let q1v = base.wrapping_add(q1 as u32);
                let (q1hs, q1ts) = hash5_tag(wq1, hs_bits);
                unsafe {
                    *hl.add(qhl) = qv | qtl;
                    *hs.add(q1hs) = q1v | q1ts;
                }
                while next_ip < ilimit && rep1 > 0 && rep1 <= next_ip && r32(d, next_ip) == r32(d, next_ip - rep1) {
                    let rl = 4 + count_simd(d, next_ip - rep1 + 4, next_ip + 4, be);
                    core::mem::swap(&mut rep0, &mut rep1);
                    let wn = r64(d, next_ip);
                    let nv = base.wrapping_add(next_ip as u32);
                    let (nhl, ntl) = hash8_tag(wn, hl_bits);
                    let (nhs, nts) = hash5_tag(wn, hs_bits);
                    unsafe {
                        *hl.add(nhl) = nv | ntl;
                        *hs.add(nhs) = nv | nts;
                    }
                    matched += rl;
                    if rl < u16::MAX as usize {
                        batch[bn] = RawSeq { dist: rep0 as u32, ll: 0, ml: rl as u16 };
                        bn += 1;
                        if bn == 64 {
                            on_batch(&batch, &lits[..nl], None);
                            bn = 0;
                        }
                    } else {
                        if bn > 0 {
                            on_batch(&batch[..bn], &lits[..nl], None);
                            bn = 0;
                        }
                        on_batch(&[], &lits[..nl], Some((0, rl as u32, rep0 as u32)));
                    }
                    next_ip += rl;
                    anchor = next_ip;
                }
            }
            ip = next_ip;
        }
        if bn > 0 {
            on_batch(&batch[..bn], &lits[..nl], None);
        }
        (matched, nl, [rep0 as u32, rep1 as u32, rep2 as u32], anchor)
    }

    /// Pipelined double-fast parse calling `on_seq(lit_start, ll, ml, dist)` inline (zero `Vec<LzSeq>` roundtrip).
    /// Returns `(matched_bytes, updated_reps)`.
    #[inline]
    pub fn parse_fused(
        &mut self,
        d: &[u8],
        bs: usize,
        be: usize,
        window: usize,
        reps_in: [u32; 3],
        mut on_seq: impl FnMut(usize, u32, u32, u32),
    ) -> (usize, [u32; 3]) {
        let ilimit = be.saturating_sub(9).min(d.len().saturating_sub(16));
        if ilimit < bs + 8 {
            return (0, reps_in);
        }
        let win_eff = window.min(DF_MAX_WIN);
        let base = self.prepare_block(bs, be, win_eff);
        let hl_bits = self.hl_bits;
        let hs_bits = self.hs_bits;
        let hl = &mut self.long;
        let hs = &mut self.short;
        let mut rep0 = reps_in[0] as usize;
        let mut rep1 = reps_in[1] as usize;
        let rep2 = reps_in[2] as usize;
        let mut anchor = bs;
        let mut matched = 0usize;

        let ok_tag = |pos: usize, tag: u32, entry: u32| -> Option<usize> {
            let st_pos = base.wrapping_add(pos as u32);
            let max_dist = pos.min(win_eff) as u32;
            let diff = (tag | st_pos).wrapping_sub(entry);
            if diff.wrapping_sub(1) < max_dist {
                Some(pos - diff as usize)
            } else {
                None
            }
        };

        let mut ip = bs + usize::from(bs == 0);
        'outer: while ip + 1 < ilimit {
            let mut step = 1usize;
            let mut ip1 = ip + step;
            let mut w = r64(d, ip);
            let (mut h_l, mut tag_l) = hash8_tag(w, hl_bits);
            let mut il = unsafe { *hl.get_unchecked(h_l) };
            let (mut ms, mut src, mut l);
            loop {
                let w1 = r64(d, ip1);
                let (h_l1, tag_l1) = hash8_tag(w1, hl_bits);
                let il1 = unsafe { *hl.get_unchecked(h_l1) };
                let st = base.wrapping_add(ip as u32);
                unsafe {
                    *hl.get_unchecked_mut(h_l) = st | tag_l;
                }
                let (h_s, tag_s) = hash5_tag(w, hs_bits);
                let is = unsafe { *hs.get_unchecked(h_s) };
                unsafe { *hs.get_unchecked_mut(h_s) = st | tag_s };
                if rep0 > 0 && rep0 <= ip + 1 && r32(d, ip + 1 - rep0) == r32(d, ip + 1) {
                    ms = ip + 1;
                    src = ms - rep0;
                    l = 4 + count_simd(d, src + 4, ms + 4, be);
                    break;
                }
                if let Some(c) = ok_tag(ip, tag_l, il) {
                    if r64(d, c) == w {
                        ms = ip;
                        src = c;
                        l = 8 + count_simd(d, c + 8, ip + 8, be);
                        break;
                    }
                }
                if let Some(c) = ok_tag(ip, tag_s, is) {
                    if r32(d, c) == w as u32 && unsafe { *d.get_unchecked(c + 4) } == (w >> 32) as u8 {
                        let cand_l = 5 + count_simd(d, c + 5, ip + 5, be);
                        let (h3, t3, m3) = if ip1 == ip + 1 {
                            (h_l1, tag_l1, il1)
                        } else {
                            let (hn, tn) = hash8_tag(r64(d, ip + 1), hl_bits);
                            (hn, tn, unsafe { *hl.get_unchecked(hn) })
                        };
                        unsafe { *hl.get_unchecked_mut(h3) = base.wrapping_add((ip + 1) as u32) | t3 };
                        if let Some(c3) = ok_tag(ip + 1, t3, m3) {
                            if r64(d, c3) == r64(d, ip + 1) {
                                ms = ip + 1;
                                src = c3;
                                l = 8 + count_simd(d, c3 + 8, ip + 9, be);
                                break;
                            }
                        }
                        ms = ip;
                        src = c;
                        l = cand_l;
                        break;
                    }
                }
                step = (1 + ((ip - anchor) >> 7)).min(16);
                ip = ip1;
                ip1 += step;
                w = w1;
                h_l = h_l1;
                tag_l = tag_l1;
                il = il1;
                if ip1 >= ilimit {
                    break 'outer;
                }
            }
            while ms > anchor && src > 0 && d[ms - 1] == d[src - 1] {
                ms -= 1;
                src -= 1;
                l += 1;
            }
            let dist = ms - src;
            if dist != rep0 {
                rep1 = rep0;
                rep0 = dist;
            }
            matched += l;
            on_seq(anchor, (ms - anchor) as u32, l as u32, dist as u32);
            let mut next_ip = ms + l;
            anchor = next_ip;
            if next_ip < ilimit {
                if l >= 128 {
                    let end_m = next_ip.min(ilimit);
                    let mut mp = (ms + 32) & !31usize;
                    while mp + 8 < end_m {
                        let wm = r64(d, mp);
                        let mv = base.wrapping_add(mp as u32);
                        let (mhl, mtl) = hash8_tag(wm, hl_bits);
                        unsafe { *hl.get_unchecked_mut(mhl) = mv | mtl };
                        mp += 32;
                    }
                }
                let p = ms + 2;
                let wp = r64(d, p);
                let pv = base.wrapping_add(p as u32);
                let (phl, ptl) = hash8_tag(wp, hl_bits);
                let (phs, pts) = hash5_tag(wp, hs_bits);
                unsafe {
                    *hl.get_unchecked_mut(phl) = pv | ptl;
                    *hs.get_unchecked_mut(phs) = pv | pts;
                }
                let q = next_ip - 2;
                let wq = r64(d, q);
                let qv = base.wrapping_add(q as u32);
                let (qhl, qtl) = hash8_tag(wq, hl_bits);
                let q1 = next_ip - 1;
                let wq1 = r64(d, q1);
                let q1v = base.wrapping_add(q1 as u32);
                let (q1hs, q1ts) = hash5_tag(wq1, hs_bits);
                unsafe {
                    *hl.get_unchecked_mut(qhl) = qv | qtl;
                    *hs.get_unchecked_mut(q1hs) = q1v | q1ts;
                }
                while next_ip < ilimit && rep1 > 0 && rep1 <= next_ip && r32(d, next_ip) == r32(d, next_ip - rep1) {
                    let rl = 4 + count_simd(d, next_ip - rep1 + 4, next_ip + 4, be);
                    core::mem::swap(&mut rep0, &mut rep1);
                    let wn = r64(d, next_ip);
                    let nv = base.wrapping_add(next_ip as u32);
                    let (nhl, ntl) = hash8_tag(wn, hl_bits);
                    let (nhs, nts) = hash5_tag(wn, hs_bits);
                    unsafe {
                        *hl.get_unchecked_mut(nhl) = nv | ntl;
                        *hs.get_unchecked_mut(nhs) = nv | nts;
                    }
                    matched += rl;
                    on_seq(next_ip, 0, rl as u32, rep0 as u32);
                    next_ip += rl;
                    anchor = next_ip;
                }
            }
            ip = next_ip;
        }
        (matched, [rep0 as u32, rep1 as u32, rep2 as u32])
    }

    /// Pipelined double-fast parse collecting into `seqs` (delegates to `parse_fused`).
    pub fn parse(
        &mut self,
        d: &[u8],
        bs: usize,
        be: usize,
        window: usize,
        reps_in: [u32; 3],
        _lazy1: bool,
        seqs: &mut Vec<LzSeq>,
    ) -> (usize, [u32; 3]) {
        seqs.clear();
        self.parse_fused(d, bs, be, window, reps_in, |_a, ll, ml, dist| {
            seqs.push(LzSeq { ll, ml, dist });
        })
    }
}

/// Quick O(1) fast-hash compressibility probe over a slice (up to 16 KiB).
/// Returns estimated match ratio in per-mille (`0..=1000`).
pub fn quick_match_permille(slice: &[u8]) -> u32 {
    let n = slice.len().min(16 * 1024);
    if n < 64 {
        return 0;
    }
    let mut ht = [0u32; 2048];
    let mut matched = 0usize;
    let mut ip = 0usize;
    let limit = n - 8;
    while ip < limit {
        let w = r32(slice, ip);
        let h = hash4(w, 11);
        let prev = ht[h] as usize;
        ht[h] = (ip + 1) as u32;
        if prev != 0 {
            let c = prev - 1;
            if ip > c && r32(slice, c) == w {
                let ml = 4 + count_simd(slice, c + 4, ip + 4, n);
                matched += ml;
                ip += ml;
                continue;
            }
        }
        ip += 2;
    }
    ((matched * 1000) / n) as u32
}

// ===========================================================================
// CompactBt4 + 2-slot head3 + head2 + 4 MiB LDM (Dense/Ultra Mode)
// ===========================================================================

const NIL: u32 = u32::MAX;
const BT_HASH4_BITS: u32 = 20; // 4 MiB
const BT_HASH3_BITS: u32 = 17; // 1 MiB (2-slot)
const LDM_BITS: u32 = 20; // 4 MiB (1M entries covering 128 MiB!)
const LDM_MIN_MATCH: usize = 32;
const LDM_WINDOW: usize = 128 * 1024 * 1024;

pub struct DenseMatcher {
    window: usize,
    bt_mask: usize,
    depth: u32,
    nice: usize,
    head4: Vec<u32>,
    head3: Vec<[u32; 2]>,
    head2: Vec<u32>,
    son: Vec<u32>,
    ldm: Vec<u32>,
    next: usize,
    ldm_next: usize,
    ldm_roll: u64,
    ldm_enabled: bool,
}

impl DenseMatcher {
    pub fn new(input_len: usize, window_log: u8, depth: u32, nice: usize) -> Self {
        let max_w = 1usize << window_log.clamp(10, 27);
        // Cap binary-tree ring at 2^23 entries (8 MiB window, 64 MiB son array) so
        // 8+ MiB HTML/JS/CSS files get full-window BT4 matching instead of 2 MiB cutoff.
        let bt_log = (window_log as u32).min(23).min(
            (usize::BITS - input_len.max(1024).saturating_sub(1).leading_zeros()).max(10),
        );
        let bt_size = 1usize << bt_log;
        let ldm_enabled = input_len > bt_size && max_w > bt_size;
        Self {
            window: (max_w - 64).min(LDM_WINDOW - 64),
            bt_mask: bt_size - 1,
            depth,
            nice,
            head4: vec![NIL; 1 << BT_HASH4_BITS],
            head3: vec![[NIL; 2]; 1 << BT_HASH3_BITS],
            head2: vec![NIL; 1 << 16],
            son: vec![NIL; 2 * bt_size],
            ldm: if ldm_enabled { vec![NIL; 1 << LDM_BITS] } else { Vec::new() },
            next: 0,
            ldm_next: 0,
            ldm_roll: 0,
            ldm_enabled,
        }
    }

    pub fn jump_to(&mut self, pos: usize) {
        if pos > self.next {
            self.next = pos;
        }
        if pos > self.ldm_next {
            self.ldm_next = pos;
        }
    }

    pub fn skip_to(&mut self, d: &[u8], target: usize) {
        let lim = target.min(d.len().saturating_sub(4));
        let dlen = d.len();
        let mut tmp = Vec::new();
        while self.next < lim {
            let p = self.next;
            self.collect_at(d, p, dlen, false, &mut tmp);
        }
    }

    /// Inserts `pos` into `head2`, `head3` (2-slot), `CompactBt4`, and optional `Ldm`.
    /// When `collect`, fills `out` with `(len, dist)` candidates of strictly increasing length.
    pub fn collect_at(&mut self, d: &[u8], pos: usize, match_cap: usize, collect: bool, out: &mut Vec<(u32, u32)>) {
        self.next = pos + 1;
        if collect {
            out.clear();
        }
        if pos + 4 > d.len() {
            return;
        }
        let limit = d.len();
        let out_cap = match_cap.saturating_sub(pos);
        let match_end = match_cap.min(d.len());
        let mut best_len = 1usize;

        // Optional 2-byte match strictly for dist <= 1024 (dense HTML/JSON/UTF-8).
        let h2 = hash2(d, pos);
        let c2 = self.head2[h2];
        self.head2[h2] = pos as u32;
        if collect && c2 != NIL {
            let c2 = c2 as usize;
            let dist = pos - c2;
            if dist > 0 && dist <= 1024 && d[c2] == d[pos] && d[c2 + 1] == d[pos + 1] {
                out.push((2, dist as u32));
                best_len = 2;
            }
        }

        // 2-slot 3-byte hash table (short distances <= 32 KiB).
        let h3 = hash3(d, pos, BT_HASH3_BITS);
        let [c3a, c3b] = self.head3[h3];
        self.head3[h3] = [pos as u32, c3a];
        let h3_lim = match_end.min(pos.saturating_add(self.nice));
        if collect {
            for c3 in [c3a, c3b] {
                if c3 != NIL {
                    let c3 = c3 as usize;
                    let dist = pos - c3;
                    if dist > 0 && dist <= self.window && dist <= 32768 {
                        let mut l = count_simd(d, c3, pos, h3_lim);
                        if l >= self.nice && pos + l < match_end {
                            l += count_simd(d, c3 + l, pos + l, match_end);
                        }
                        if l >= 3 && l > best_len {
                            out.push((l as u32, dist as u32));
                            best_len = l;
                            if best_len >= out_cap {
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Long-distance rolling hash (4 MiB table covering 128 MiB).
        if self.ldm_enabled && pos + LDM_MIN_MATCH <= d.len() {
            if pos % 16 == 0 || pos >= self.ldm_next {
                let sig = hash8(r64(d, pos), LDM_BITS) ^ hash8(r64(d, pos + 16), LDM_BITS);
                let slot = sig & ((1 << LDM_BITS) - 1);
                let cl = self.ldm[slot];
                self.ldm[slot] = pos as u32;
                self.ldm_next = pos + 16;
                if collect && cl != NIL && best_len < out_cap {
                    let c = cl as usize;
                    let dist = pos - c;
                    if dist > self.bt_mask && dist <= self.window {
                        let l = count_simd(d, c, pos, match_end);
                        if l >= LDM_MIN_MATCH && l > best_len {
                            out.push((l as u32, dist as u32));
                            best_len = l;
                        }
                    }
                }
            }
            let _ = self.ldm_roll;
        }

        // Compact BT4 (<= 16 MiB ring, prefetched child nodes + candidate text).
        let bt_win = self.window.min(self.bt_mask);
        let h4 = hash4(r32(d, pos), BT_HASH4_BITS);
        let mut cur = self.head4[h4];
        self.head4[h4] = pos as u32;
        let mask = self.bt_mask;
        let mut p0 = (pos & mask) * 2 + 1;
        let mut p1 = (pos & mask) * 2;
        let (mut len0, mut len1) = (0usize, 0usize);
        let mut depth = self.depth;
        let nice = self.nice;
        let bt_limit = limit.min(pos.saturating_add(nice));
        let dp = d.as_ptr();
        loop {
            if cur == NIL || depth == 0 || pos.saturating_sub(cur as usize) > bt_win {
                self.son[p0] = NIL;
                self.son[p1] = NIL;
                break;
            }
            depth -= 1;
            let c = cur as usize;
            let pair = (c & mask) * 2;
            prefetch(self.son.as_ptr().wrapping_add(pair));
            prefetch(dp.wrapping_add(c));
            let mut len = len0.min(len1);
            debug_assert_eq!(&d[c..c + len], &d[pos..pos + len], "bt prefix invariant broke: c={c} pos={pos} len0={len0} len1={len1}");
            len += count_simd(d, c + len, pos + len, bt_limit);
            if len >= nice || pos + len >= limit {
                if collect && best_len < out_cap {
                    let mut full = len;
                    if full >= nice && pos + full < match_end {
                        full += count_simd(d, c + full, pos + full, match_end);
                    }
                    let rep_len = full.min(out_cap);
                    if rep_len >= 3 && rep_len > best_len {
                        out.push((rep_len as u32, (pos - c) as u32));
                    }
                }
                self.son[p1] = self.son[pair];
                self.son[p0] = self.son[pair + 1];
                break;
            }
            if collect {
                let rep_len = len.min(out_cap);
                if rep_len >= 3 && rep_len > best_len {
                    best_len = rep_len;
                    out.push((rep_len as u32, (pos - c) as u32));
                }
            }
            if d[c + len] < d[pos + len] {
                self.son[p1] = cur;
                p1 = pair + 1;
                cur = self.son[p1];
                len1 = len;
            } else {
                self.son[p0] = cur;
                p0 = pair;
                cur = self.son[p0];
                len0 = len;
            }
        }
    }
}
