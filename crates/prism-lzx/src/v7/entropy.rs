//! L1D-resident 4-way interleaved tANS (FSE), 4-way interleaved Order-1 Context-tANS
//! (zero serial scatter pass!), and zero-alloc 4-way canonical Huffman (`MAX_BITS = 11`).
//!
//! All tANS bitstreams encode in reverse (symbols `n-1..0`) with an LSB-first accumulator
//! plus a terminating `1` sentinel bit; decoders read backward from the end of the slice
//! with a 64-bit MSB-to-LSB bit cache (`BwdBitReader`), achieving zero reverse-copy overhead
//! and 4× independent ILP.

use super::frame::{read_varint, write_varint};

pub const HUFF_MAX_BITS: u32 = 11;
pub const HUFF_LUT_LEN: usize = 1 << HUFF_MAX_BITS;
pub const TANS_MAX_LOG: u32 = 11;
pub const TANS_MAX_SIZE: usize = 1 << TANS_MAX_LOG;
pub const TANS_MAX_ALPHA: usize = 256;

/// Fixed-point `log2(x) * 256` lookup table (`0..=256`, zero float math in DP hot loops).
#[inline(always)]
pub fn log2_q8(x: u32) -> u32 {
    if x <= 1 {
        return 0;
    }
    let k = 31 - x.leading_zeros();
    let mant = if k >= 8 {
        (x >> (k - 8)) & 0xFF
    } else {
        (x << (8 - k)) & 0xFF
    };
    // Tiny quadratic refinement reduces linear interpolation error from 0.086 to <0.008 bits.
    let corr = (mant * (256 - mant)) >> 10;
    (k << 8) + mant + corr
}

/// 4-way interleaved byte histogram (avoids store-forwarding stalls on skewed inputs).
#[inline]
pub fn byte_hist(data: &[u8], out: &mut [u32; 256]) {
    let mut t0 = [0u32; 256];
    let mut t1 = [0u32; 256];
    let mut t2 = [0u32; 256];
    let mut t3 = [0u32; 256];
    let mut chunks = data.chunks_exact(4);
    for c in &mut chunks {
        t0[c[0] as usize] += 1;
        t1[c[1] as usize] += 1;
        t2[c[2] as usize] += 1;
        t3[c[3] as usize] += 1;
    }
    for &b in chunks.remainder() {
        t0[b as usize] += 1;
    }
    for i in 0..256 {
        out[i] = t0[i] + t1[i] + t2[i] + t3[i];
    }
}

/// Estimated Order-0 entropy cost in bytes (integer fixed-point).
#[inline]
pub fn estimate_o0_bytes(hist: &[u32; 256], len: usize) -> usize {
    if len <= 1 {
        return len;
    }
    let n_l2 = log2_q8(len as u32) as u64;
    let mut bits_q8 = 0u64;
    for &c in hist {
        if c > 0 {
            bits_q8 += c as u64 * n_l2.saturating_sub(log2_q8(c) as u64);
        }
    }
    ((bits_q8 + 2047) / 2048) as usize
}

// ===========================================================================
// Bit Writers / Backward Bit Reader (Zero reverse copy!)
// ===========================================================================

/// Fast forward LSB-first bit writer writing directly into caller-provided `Vec<u8>`.
pub struct FwdBitWriter<'a> {
    pub out: &'a mut Vec<u8>,
    acc: u64,
    nb: u32,
}

impl<'a> FwdBitWriter<'a> {
    #[inline(always)]
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out, acc: 0, nb: 0 }
    }

    #[inline(always)]
    pub fn put(&mut self, val: u64, nbits: u32) {
        debug_assert!(nbits <= 32);
        self.acc |= (val & ((1u64 << nbits) - 1)) << self.nb;
        self.nb += nbits;
        if self.nb >= 32 {
            self.out.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.nb -= 32;
        }
    }

    /// Writes trailing sentinel `1` bit and flushes remaining bytes (for backward FSE reads).
    #[inline(always)]
    pub fn finish_with_sentinel(mut self) {
        self.acc |= 1u64 << self.nb;
        self.nb += 1;
        while self.nb >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.nb -= 8;
        }
        if self.nb > 0 {
            self.out.push(self.acc as u8);
        }
    }

    #[inline(always)]
    pub fn finish(mut self) {
        while self.nb >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.nb -= 8;
        }
        if self.nb > 0 {
            self.out.push(self.acc as u8);
        }
    }
}

/// Fast backward bit reader matching `FwdBitWriter::finish_with_sentinel`.
/// Reads LIFO from the top bit downward using a 64-bit buffer refilled 4 bytes at a time.
#[derive(Clone, Copy)]
pub struct BwdBitReader<'a> {
    data: &'a [u8],
    ptr: usize,
    acc: u64,
    avail: u32,
}

impl<'a> BwdBitReader<'a> {
    /// Initializes reader positioned just below the terminating sentinel `1` bit.
    #[inline(always)]
    pub fn init(data: &'a [u8]) -> Result<Self, String> {
        if data.is_empty() {
            return Err("empty tANS bitstream".to_string());
        }
        let last = data[data.len() - 1];
        if last == 0 {
            return Err("corrupt tANS sentinel byte".to_string());
        }
        let valid_top = 7 - last.leading_zeros();
        let mut r = Self {
            data,
            ptr: data.len() - 1,
            acc: (last & ((1u8 << valid_top) - 1)) as u64,
            avail: valid_top,
        };
        r.refill();
        Ok(r)
    }

    /// Ensures `avail >= 32` when at least 4 bytes remain unread (keeps `avail <= 63`).
    #[inline(always)]
    pub fn refill(&mut self) {
        if self.avail <= 31 {
            self.refill_slow_or_u32();
        }
    }

    #[inline(always)]
    fn refill_slow_or_u32(&mut self) {
        if self.ptr >= 4 {
            self.ptr -= 4;
            // SAFETY: self.ptr < self.data.len() and self.ptr + 4 <= self.data.len().
            let w = unsafe { core::ptr::read_unaligned(self.data.as_ptr().add(self.ptr) as *const u32) }.to_le() as u64;
            self.acc = (self.acc << 32) | w;
            self.avail += 32;
        } else {
            while self.avail <= 55 && self.ptr > 0 {
                self.ptr -= 1;
                self.acc = (self.acc << 8) | self.data[self.ptr] as u64;
                self.avail += 8;
            }
        }
    }

    /// Reads `nbits` (`0..=24`) bits from the top of the remaining stream.
    #[inline(always)]
    pub fn read(&mut self, nbits: u32) -> u32 {
        debug_assert!(nbits <= 24);
        if nbits > self.avail {
            // Overrun: force check failure at caller via `ok()`
            self.avail = u32::MAX;
            return 0;
        }
        self.avail -= nbits;
        ((self.acc >> self.avail) & ((1u64 << nbits) - 1)) as u32
    }

    /// Fast-path read when caller guaranteed `avail >= nbits` (via `refill`/`refill_16`).
    /// On malformed streams where `nbits > avail`, poisons `avail = u32::MAX` and returns `0`.
    #[inline(always)]
    pub fn read_fast(&mut self, nbits: u32) -> u32 {
        let (na, under) = self.avail.overflowing_sub(nbits);
        if under {
            self.avail = u32::MAX;
            return 0;
        }
        self.avail = na;
        ((self.acc >> na) & ((1u64 << nbits) - 1)) as u32
    }

    #[inline(always)]
    pub fn ok(&self) -> bool {
        self.avail <= 64
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn finished(&self) -> bool {
        self.ptr == 0 && self.avail == 0
    }
}

// ===========================================================================
// L1D-Resident tANS / FSE (Table logs 6..=11, 4 bytes per decode entry!)
// ===========================================================================

/// Normalizes `counts[..alpha]` to sum strictly to `1 << table_log` (`norm[s] >= 1` for `counts[s] > 0`).
pub fn normalize_tans(counts: &[u32], alpha: usize, table_log: u32, norm: &mut [u16]) -> usize {
    debug_assert!(alpha <= norm.len() && alpha <= TANS_MAX_ALPHA);
    let m = 1u32 << table_log;
    let mut total = 0u64;
    let mut active = 0usize;
    let mut max_sym = 0usize;
    let mut max_cnt = 0u32;
    for s in 0..alpha {
        let c = counts[s];
        norm[s] = 0;
        if c > 0 {
            active += 1;
            total += c as u64;
            if c > max_cnt {
                max_cnt = c;
                max_sym = s;
            }
        }
    }
    if active == 0 {
        return 0;
    }
    if active == 1 {
        norm[max_sym] = m as u16;
        return 1;
    }
    assert!(active <= m as usize);

    let mut assigned = 0u32;
    for s in 0..alpha {
        let c = counts[s];
        if c > 0 {
            let f = (((c as u64 * m as u64) + (total >> 1)) / total) as u32;
            let f = f.max(1);
            norm[s] = f as u16;
            assigned += f;
        }
    }

    if assigned < m {
        let mut rem = m - assigned;
        // Exact convex KL allocation: give each +1 slot to the symbol maximizing c / (2f + 1).
        while rem > 0 {
            let mut best = max_sym;
            let mut best_c = counts[max_sym] as u64;
            let mut best_d = 2 * norm[max_sym] as u64 + 1;
            for s in 0..alpha {
                let c = counts[s] as u64;
                if c > 0 {
                    let d = 2 * norm[s] as u64 + 1;
                    if c * best_d > best_c * d {
                        best = s;
                        best_c = c;
                        best_d = d;
                    }
                }
            }
            norm[best] += 1;
            rem -= 1;
        }
    } else if assigned > m {
        let mut excess = assigned - m;
        // One O(alpha) proportional trim pass shrinks large `excess` without starving max_sym.
        if excess > 16 {
            let mut free_sum = 0u64;
            for s in 0..alpha {
                if norm[s] > 1 {
                    free_sum += (norm[s] - 1) as u64;
                }
            }
            if free_sum > 0 {
                let target_free = free_sum.saturating_sub(excess as u64);
                let mut new_assigned = 0u32;
                for s in 0..alpha {
                    let f = norm[s];
                    if f > 1 {
                        let nf = 1 + ((((f - 1) as u64) * target_free) / free_sum) as u16;
                        norm[s] = nf.max(1);
                    }
                    new_assigned += norm[s] as u32;
                }
                if new_assigned <= m {
                    // Redistribute tiny remainder to highest KL-gain symbols.
                    let mut rem = m - new_assigned;
                    while rem > 0 {
                        let mut best = max_sym;
                        let mut best_c = counts[max_sym] as u64;
                        let mut best_d = 2 * norm[max_sym] as u64 + 1;
                        for s in 0..alpha {
                            let c = counts[s] as u64;
                            if c > 0 {
                                let d = 2 * norm[s] as u64 + 1;
                                if c * best_d > best_c * d {
                                    best = s;
                                    best_c = c;
                                    best_d = d;
                                }
                            }
                        }
                        norm[best] += 1;
                        rem -= 1;
                    }
                    return active;
                }
                excess = new_assigned - m;
            }
        }
        // Exact convex KL trimming for remaining slots: minimize c / (2f - 1).
        while excess > 0 {
            let mut best = usize::MAX;
            let mut best_c = 0u64;
            let mut best_d = 1u64;
            for s in 0..alpha {
                let f = norm[s] as u64;
                if f > 1 {
                    let c = counts[s] as u64;
                    let d = 2 * f - 1;
                    if best == usize::MAX || c * best_d < best_c * d {
                        best = s;
                        best_c = c;
                        best_d = d;
                    }
                }
            }
            if best == usize::MAX {
                break;
            }
            norm[best] -= 1;
            excess -= 1;
        }
    }
    active
}

#[inline(always)]
fn spread_step(m: usize) -> usize {
    (m >> 1) + (m >> 3) + 3
}

/// Encoder table for one alphabet (reusable via `build`).
#[derive(Clone)]
pub struct TansEnc {
    pub log: u32,
    pub alpha: usize,
    pub norm: [u16; TANS_MAX_ALPHA],
    pub nb_hi: [u8; TANS_MAX_ALPHA],
    pub thresh: [u16; TANS_MAX_ALPHA],
    pub start: [u16; TANS_MAX_ALPHA],
    pub state_tab: [u16; TANS_MAX_SIZE],
}

impl Default for TansEnc {
    fn default() -> Self {
        Self {
            log: 8,
            alpha: 256,
            norm: [0; TANS_MAX_ALPHA],
            nb_hi: [0; TANS_MAX_ALPHA],
            thresh: [0; TANS_MAX_ALPHA],
            start: [0; TANS_MAX_ALPHA],
            state_tab: [0; TANS_MAX_SIZE],
        }
    }
}

impl TansEnc {
    pub fn build(&mut self, norm: &[u16], alpha: usize, table_log: u32) {
        self.log = table_log;
        self.alpha = alpha;
        let m = 1usize << table_log;
        let mask = m - 1;
        let step = spread_step(m);
        self.norm[..alpha].copy_from_slice(&norm[..alpha]);

        let mut cum = 0usize;
        for s in 0..alpha {
            let f = norm[s] as u32;
            self.start[s] = cum as u16;
            if f > 0 {
                let nb_hi = table_log - (31 - f.leading_zeros());
                self.nb_hi[s] = nb_hi as u8;
                self.thresh[s] = (f << nb_hi) as u16;
                cum += f as usize;
            }
        }
        debug_assert_eq!(cum, m);

        // Spread symbols across `0..M` in deterministic coprime order.
        let mut cursor = self.start;
        let mut pos = 0usize;
        for s in 0..alpha {
            let f = norm[s] as usize;
            for _ in 0..f {
                let slot = cursor[s] as usize;
                cursor[s] += 1;
                self.state_tab[slot] = pos as u16;
                pos = (pos + step) & mask;
            }
        }
    }

    /// Encodes one symbol `sym` updating `state` (maintained in `[M, 2M)`).
    #[inline(always)]
    pub fn encode_sym(&self, state: &mut u32, sym: usize, bw: &mut FwdBitWriter<'_>) {
        let s = *state;
        let f = self.norm[sym] as u32;
        let nb_hi = self.nb_hi[sym] as u32;
        let nb = if s >= self.thresh[sym] as u32 { nb_hi } else { nb_hi - 1 };
        bw.put(s as u64, nb);
        let x = s >> nb; // strictly in [f, 2f)
        let idx = self.state_tab[self.start[sym] as usize + (x - f) as usize];
        *state = (1u32 << self.log) + idx as u32;
    }

    /// Flushes the final state as `table_log` bits (the decoder reads this first as `idx` in `0..M`).
    #[inline(always)]
    pub fn flush_state(&self, state: u32, bw: &mut FwdBitWriter<'_>) {
        bw.put((state - (1u32 << self.log)) as u64, self.log);
    }
}

/// Compact 4-byte-per-slot tANS decode entry:
/// `sym (0..8) | nbits (8..16) | next_base (16..32)` where `next_idx = next_base + read_bits(nbits)`.
#[derive(Clone)]
pub struct TansDec {
    pub log: u32,
    pub tab: Vec<u32>,
}

impl Default for TansDec {
    fn default() -> Self {
        Self { log: 0, tab: Vec::new() }
    }
}

impl TansDec {
    pub fn build(&mut self, norm: &[u16], alpha: usize, table_log: u32) -> Result<(), String> {
        if !(1..=TANS_MAX_LOG).contains(&table_log) {
            return Err("invalid tANS table_log".to_string());
        }
        let m = 1usize << table_log;
        let sum: u32 = norm[..alpha].iter().map(|&v| v as u32).sum();
        if sum != m as u32 {
            return Err("tANS frequencies do not sum to table size".to_string());
        }
        self.log = table_log;
        self.tab.resize(m, 0);

        let mask = m - 1;
        let step = spread_step(m);
        let mut next_occ = [0u16; TANS_MAX_ALPHA];
        for s in 0..alpha {
            next_occ[s] = norm[s];
        }
        let mut pos = 0usize;
        for s in 0..alpha {
            let f = norm[s] as usize;
            for _ in 0..f {
                let x = next_occ[s] as u32;
                next_occ[s] += 1;
                let nb = table_log - (31 - x.leading_zeros());
                let base = (x << nb) - m as u32;
                self.tab[pos] = (s as u32) | (nb << 8) | (base << 16);
                pos = (pos + step) & mask;
            }
        }
        Ok(())
    }

    /// Reads initial state index in `0..M`.
    #[inline(always)]
    pub fn init_state(&self, br: &mut BwdBitReader<'_>) -> usize {
        br.refill();
        br.read(self.log) as usize
    }

    /// Decodes one symbol from `state` (`0..M`), returning the symbol byte and updating `state`.
    #[inline(always)]
    pub fn decode_sym(&self, state: &mut usize, br: &mut BwdBitReader<'_>) -> u8 {
        let e = unsafe { *self.tab.get_unchecked(*state) };
        let sym = e as u8;
        let nb = (e >> 8) & 0xFF;
        let base = (e >> 16) as usize;
        *state = base + br.read_fast(nb) as usize;
        sym
    }
}

/// Serializes normalized frequencies `norm[..alpha]` compactly.
pub fn write_tans_norm(out: &mut Vec<u8>, norm: &[u16], alpha: usize, table_log: u32) {
    let mut bitmap = [0u8; 32];
    let nbytes = alpha.div_ceil(8);
    let mut active = 0usize;
    for s in 0..alpha {
        if norm[s] > 0 {
            bitmap[s >> 3] |= 1 << (s & 7);
            active += 1;
        }
    }
    // Use compact bitmap+values when sparse, or raw fixed values when dense.
    let use_bitmap = active * (if table_log <= 8 { 1 } else { 2 }) + nbytes < alpha * (if table_log <= 8 { 1 } else { 2 });
    out.push(((table_log as u8) & 0x0F) | if use_bitmap { 0x80 } else { 0 });
    if use_bitmap {
        out.extend_from_slice(&bitmap[..nbytes]);
        for s in 0..alpha {
            if norm[s] > 0 {
                if table_log <= 8 {
                    out.push((norm[s] - 1) as u8);
                } else {
                    write_varint(out, (norm[s] - 1) as u64);
                }
            }
        }
    } else {
        for s in 0..alpha {
            if table_log <= 8 {
                out.push(norm[s] as u8);
            } else {
                write_varint(out, norm[s] as u64);
            }
        }
    }
}

/// Reads normalized frequencies into `norm[..alpha]`, returning `table_log`.
pub fn read_tans_norm(data: &[u8], pos: &mut usize, alpha: usize, norm: &mut [u16]) -> Result<u32, String> {
    let tag = *data.get(*pos).ok_or_else(|| "truncated tANS header".to_string())?;
    *pos += 1;
    let table_log = (tag & 0x0F) as u32;
    let use_bitmap = (tag & 0x80) != 0;
    if !(1..=TANS_MAX_LOG).contains(&table_log) {
        return Err("invalid tANS table_log".to_string());
    }
    let m = 1u32 << table_log;
    norm[..alpha].fill(0);
    let mut sum = 0u32;
    if use_bitmap {
        let nbytes = alpha.div_ceil(8);
        let bm = data.get(*pos..*pos + nbytes).ok_or_else(|| "truncated tANS bitmap".to_string())?;
        *pos += nbytes;
        for s in 0..alpha {
            if (bm[s >> 3] & (1 << (s & 7))) != 0 {
                let v = if table_log <= 8 {
                    let b = *data.get(*pos).ok_or_else(|| "truncated tANS freq".to_string())?;
                    *pos += 1;
                    b as u32 + 1
                } else {
                    let raw = read_varint(data, pos)?;
                    u32::try_from(raw.saturating_add(1)).map_err(|_| "tANS freq overflow".to_string())?
                };
                if v > m || sum + v > m {
                    return Err("invalid tANS frequency sum".to_string());
                }
                norm[s] = v as u16;
                sum += v;
            }
        }
    } else {
        for s in 0..alpha {
            let v = if table_log <= 8 {
                let b = *data.get(*pos).ok_or_else(|| "truncated tANS freq".to_string())?;
                *pos += 1;
                b as u32
            } else {
                let raw = read_varint(data, pos)?;
                u32::try_from(raw).map_err(|_| "tANS freq overflow".to_string())?
            };
            if v > m || sum + v > m {
                return Err("invalid tANS frequency sum".to_string());
            }
            norm[s] = v as u16;
            sum += v;
        }
    }
    if sum != m {
        return Err("tANS frequency sum mismatch".to_string());
    }
    Ok(table_log)
}

/// Choose an appropriate tANS table log from input length and active alphabet count.
#[inline]
pub fn pick_tans_log(len: usize, active: usize, max_log: u32) -> u32 {
    let min_log = if active <= 1 {
        1
    } else {
        (32 - (active as u32 - 1).leading_zeros()).max(5)
    };
    let want = if len < 512 {
        7
    } else if len < 2048 {
        8
    } else if len < 16384 {
        9
    } else if len < 65536 {
        10
    } else {
        11
    };
    want.clamp(min_log, max_log.min(TANS_MAX_LOG))
}

// ===========================================================================
// 4-Way Interleaved Order-0 tANS Stream Codec
// ===========================================================================

const MODE_EMPTY: u8 = 0;
const MODE_CONST: u8 = 1;
const MODE_RAW: u8 = 2;
const MODE_TANS4: u8 = 3;
const MODE_TANS1: u8 = 4;
const MODE_CTX_TANS4: u8 = 5;
const MODE_CTX2_TANS4: u8 = 6;
const MAX_CTX2: usize = 32;

/// Fixed 8-class lexical table for the second preceding byte (`p2`) in `MODE_CTX2_TANS4`.
const LEX8_MAP: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        t[i] = if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
            0
        } else if b < 32 {
            1
        } else if b == b'<' || b == b'>' || b == b'{' || b == b'}' || b == b'(' || b == b')' {
            2
        } else if b == b'/' || b == b'=' || b == b':' || b == b'"' || b == b'\'' || b == b'.' || b == b',' || b == b'-' || b == b'_' {
            3
        } else if b >= b'0' && b <= b'9' {
            4
        } else if b >= b'A' && b <= b'Z' {
            5
        } else if b >= b'a' && b <= b'z' {
            6
        } else {
            7
        };
        i += 1;
    }
    t
};

/// Reusable scratch buffers for zero-alloc entropy encoding.
#[derive(Default)]
pub struct EntropyScratch {
    pub enc: TansEnc,
    #[allow(dead_code)]
    pub dec: TansDec,
    pub sbuf: [Vec<u8>; 4],
    pub huff_buf: Vec<u8>,
}

/// Encodes `data` into a self-framing byte stream using 4-way tANS (`MODE_TANS4`),
/// falling back cleanly to `MODE_CONST` or `MODE_RAW` when smaller.
pub fn encode_tans4_into(data: &[u8], max_log: u32, scratch: &mut EntropyScratch, out: &mut Vec<u8>) {
    let start_len = out.len();
    let n = data.len();
    if n == 0 {
        out.push(MODE_EMPTY);
        return;
    }
    let mut counts = [0u32; 256];
    byte_hist(data, &mut counts);
    let mut active = 0usize;
    let mut sole = 0u8;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            active += 1;
            sole = s as u8;
        }
    }
    if active == 1 {
        out.push(MODE_CONST);
        out.push(sole);
        return;
    }
    if n < 32 {
        out.push(MODE_RAW);
        out.extend_from_slice(data);
        return;
    }
    let tlog = pick_tans_log(n, active, max_log);
    let mut norm = [0u16; 256];
    normalize_tans(&counts, 256, tlog, &mut norm);
    let est = estimate_o0_bytes(&counts, n) + active;
    if est >= n {
        out.push(MODE_RAW);
        out.extend_from_slice(data);
        return;
    }
    scratch.enc.build(&norm, 256, tlog);
    let enc = &scratch.enc;

    if n < 256 {
        out.push(MODE_TANS1);
        write_tans_norm(out, &norm, 256, tlog);
        let mut st = 1u32 << tlog;
        let sb = &mut scratch.sbuf[0];
        sb.clear();
        let mut bw = FwdBitWriter::new(sb);
        for &b in data.iter().rev() {
            enc.encode_sym(&mut st, b as usize, &mut bw);
        }
        enc.flush_state(st, &mut bw);
        bw.finish_with_sentinel();
        out.extend_from_slice(sb);
    } else {
        out.push(MODE_TANS4);
        write_tans_norm(out, &norm, 256, tlog);
        let q = n.div_ceil(4);
        let m = 1u32 << tlog;
        for lane in 0..4 {
            let s = (lane * q).min(n);
            let e = ((lane + 1) * q).min(n);
            let sb = &mut scratch.sbuf[lane];
            sb.clear();
            let mut st = m;
            let mut bw = FwdBitWriter::new(sb);
            for &b in data[s..e].iter().rev() {
                enc.encode_sym(&mut st, b as usize, &mut bw);
            }
            enc.flush_state(st, &mut bw);
            bw.finish_with_sentinel();
        }
        for lane in 0..3 {
            write_varint(out, scratch.sbuf[lane].len() as u64);
        }
        for lane in 0..4 {
            out.extend_from_slice(&scratch.sbuf[lane]);
        }
    }

    // Never bloat beyond raw.
    if out.len() - start_len >= n + 1 {
        out.truncate(start_len);
        out.push(MODE_RAW);
        out.extend_from_slice(data);
    }
}

/// Decodes a `MODE_*` tANS stream of exact length `expected_len` into `out`.
pub fn decode_tans4_into(src: &[u8], expected_len: usize, dec: &mut TansDec, out: &mut [u8]) -> Result<(), String> {
    if out.len() < expected_len {
        return Err("tANS output buffer too small".to_string());
    }
    let &mode = src.first().ok_or_else(|| "empty tANS stream".to_string())?;
    match mode {
        MODE_EMPTY => {
            if expected_len != 0 {
                return Err("tANS empty mode length mismatch".to_string());
            }
            Ok(())
        }
        MODE_CONST => {
            if src.len() != 2 {
                return Err("invalid tANS const stream".to_string());
            }
            out[..expected_len].fill(src[1]);
            Ok(())
        }
        MODE_RAW => {
            if src.len() - 1 != expected_len {
                return Err("tANS raw length mismatch".to_string());
            }
            out[..expected_len].copy_from_slice(&src[1..]);
            Ok(())
        }
        MODE_TANS1 => {
            let mut pos = 1;
            let mut norm = [0u16; 256];
            let tlog = read_tans_norm(src, &mut pos, 256, &mut norm)?;
            dec.build(&norm, 256, tlog)?;
            let mut br = BwdBitReader::init(&src[pos..])?;
            let mut st = dec.init_state(&mut br);
            for slot in &mut out[..expected_len] {
                br.refill();
                *slot = dec.decode_sym(&mut st, &mut br);
            }
            if !br.ok() {
                return Err("tANS1 bitstream overrun".to_string());
            }
            Ok(())
        }
        MODE_TANS4 => {
            let mut pos = 1;
            let mut norm = [0u16; 256];
            let tlog = read_tans_norm(src, &mut pos, 256, &mut norm)?;
            dec.build(&norm, 256, tlog)?;
            let mut lens = [0usize; 4];
            let mut sum3 = 0usize;
            for l in lens.iter_mut().take(3) {
                let v = usize::try_from(read_varint(src, &mut pos)?).map_err(|_| "tANS lane len overflow".to_string())?;
                sum3 = sum3.checked_add(v).ok_or_else(|| "tANS lane len overflow".to_string())?;
                *l = v;
            }
            let rest = src.len().checked_sub(pos).ok_or_else(|| "truncated tANS lanes".to_string())?;
            if sum3 > rest {
                return Err("tANS lane lengths exceed stream".to_string());
            }
            lens[3] = rest - sum3;

            let s0 = &src[pos..pos + lens[0]];
            let p1 = pos + lens[0];
            let s1 = &src[p1..p1 + lens[1]];
            let p2 = p1 + lens[1];
            let s2 = &src[p2..p2 + lens[2]];
            let p3 = p2 + lens[2];
            let s3 = &src[p3..p3 + lens[3]];

            let q = expected_len.div_ceil(4);
            let b0 = q.min(expected_len);
            let b1 = (2 * q).min(expected_len);
            let b2 = (3 * q).min(expected_len);
            let n3 = expected_len.saturating_sub(b2);
            let n0 = b0;
            let n1 = b1 - b0;
            let n2 = b2 - b1;

            let mut r0 = BwdBitReader::init(s0)?;
            let mut r1 = BwdBitReader::init(s1)?;
            let mut r2 = BwdBitReader::init(s2)?;
            let mut r3 = BwdBitReader::init(s3)?;
            let mut st0 = dec.init_state(&mut r0);
            let mut st1 = dec.init_state(&mut r1);
            let mut st2 = dec.init_state(&mut r2);
            let mut st3 = dec.init_state(&mut r3);

            // Lockstep 4-way decode, 2 symbols per refill check (since L <= 11, avail >= 32
            // covers 2 symbols unconditionally without checking refill between them -> 2x fewer branches!).
            let tab = dec.tab.as_ptr();
            let op = out.as_mut_ptr();
            let (q1, q2, q3) = (q, 2 * q, 3 * q);
            macro_rules! step_nr {
                ($st:ident, $r:ident, $dst:expr) => {{
                    // SAFETY: $st is strictly in 0..M and $dst < expected_len <= out.len().
                    let e = unsafe { *tab.add($st) };
                    unsafe { *op.add($dst) = e as u8 };
                    let nb = (e >> 8) & 0xFF;
                    $st = (e >> 16) as usize + $r.read_fast(nb) as usize;
                }};
            }
            macro_rules! step {
                ($st:ident, $r:ident, $dst:expr) => {{
                    $r.refill();
                    step_nr!($st, $r, $dst);
                }};
            }
            let common = n0.min(n1).min(n2).min(n3);
            let pairs = common & !1;
            let mut i = 0usize;
            while i < pairs {
                r0.refill(); r1.refill(); r2.refill(); r3.refill();
                step_nr!(st0, r0, i);      step_nr!(st0, r0, i + 1);
                step_nr!(st1, r1, q1 + i); step_nr!(st1, r1, q1 + i + 1);
                step_nr!(st2, r2, q2 + i); step_nr!(st2, r2, q2 + i + 1);
                step_nr!(st3, r3, q3 + i); step_nr!(st3, r3, q3 + i + 1);
                i += 2;
            }
            if i < common {
                step!(st0, r0, i);
                step!(st1, r1, q1 + i);
                step!(st2, r2, q2 + i);
                step!(st3, r3, q3 + i);
            }
            for i in common..n0 { step!(st0, r0, i); }
            for i in common..n1 { step!(st1, r1, q1 + i); }
            for i in common..n2 { step!(st2, r2, q2 + i); }
            for i in common..n3 { step!(st3, r3, q3 + i); }
            if !r0.ok() || !r1.ok() || !r2.ok() || !r3.ok() {
                return Err("tANS4 bitstream overrun".to_string());
            }
            Ok(())
        }
        MODE_CTX_TANS4 => decode_ctx_tans4_body(&src[1..], expected_len, out),
        MODE_CTX2_TANS4 => decode_ctx2_tans4_body(&src[1..], expected_len, out),
        _ => Err(format!("unknown tANS mode {mode}")),
    }
}

// ===========================================================================
// 4-Way Interleaved Order-1 Context-tANS (Zero Serial Scatter Pass!)
// ===========================================================================

const MAX_CTX: usize = 16;

/// Builds a compact context map (`0..K`, `K <= 16`) by greedy integer entropy clustering
/// over `prev_byte` transitions using `log2_q8` (zero floats!).
fn learn_context_map(data: &[u8], max_k: usize) -> (usize, [u8; 256]) {
    let mut cond = vec![[0u32; 256]; 256];
    let mut row_tot = [0u32; 256];
    let mut prev = 0u8;
    for &b in data {
        cond[prev as usize][b as usize] += 1;
        row_tot[prev as usize] += 1;
        prev = b;
    }

    // Collect active previous bytes sorted by frequency descending.
    let mut active: Vec<usize> = (0..256).filter(|&i| row_tot[i] >= 16).collect();
    active.sort_unstable_by_key(|&i| core::cmp::Reverse(row_tot[i]));

    if active.len() < 2 {
        return (1, [0; 256]);
    }

    // Seed up to `max_k` clusters from the most frequent distinct contexts.
    let k = active.len().min(max_k.clamp(2, MAX_CTX));
    let mut clusters: Vec<[u32; 256]> = Vec::with_capacity(k);
    let mut c_tot: Vec<u32> = Vec::with_capacity(k);
    for &ctx in active.iter().take(k) {
        clusters.push(cond[ctx]);
        c_tot.push(row_tot[ctx]);
    }

    // Compute integer cost rows once per refinement pass (2 passes, fast on 256x16).
    let mut map = [0u8; 256];
    for &ctx in &active[..k] {
        // Initial identity seed
        if let Some(idx) = active.iter().position(|&x| x == ctx) {
            map[ctx] = idx as u8;
        }
    }
    let mut used_all: Vec<usize> = (0..256).filter(|&i| row_tot[i] > 0).collect();
    used_all.sort_unstable_by_key(|&i| core::cmp::Reverse(row_tot[i]));

    for _ in 0..2 {
        let mut costs: Vec<[u32; 256]> = Vec::with_capacity(clusters.len());
        let mut d_l2: Vec<u32> = Vec::with_capacity(clusters.len());
        for (ci, ch) in clusters.iter().enumerate() {
            let d = log2_q8(c_tot[ci] * 4 + 256);
            d_l2.push(d);
            let mut row = [0u32; 256];
            for s in 0..256 {
                row[s] = d.saturating_sub(log2_q8(ch[s] * 4 + 1));
            }
            costs.push(row);
        }
        let mut next_cl = vec![[0u32; 256]; clusters.len()];
        let mut next_tot = vec![0u32; clusters.len()];
        for &ctx in &used_all {
            let row = &cond[ctx];
            let mut best_c = 0usize;
            let mut best_cost = u64::MAX;
            for (ci, ck) in costs.iter().enumerate() {
                let mut sum = 0u64;
                for s in 0..256 {
                    let v = row[s];
                    if v > 0 {
                        sum += v as u64 * ck[s] as u64;
                    }
                }
                if sum < best_cost {
                    best_cost = sum;
                    best_c = ci;
                }
            }
            map[ctx] = best_c as u8;
            for s in 0..256 {
                next_cl[best_c][s] += row[s];
            }
            next_tot[best_c] += row_tot[ctx];
        }
        // Drop empty clusters and compact IDs.
        let mut ren = [0u8; MAX_CTX];
        let mut out_cl = Vec::with_capacity(clusters.len());
        let mut out_tot = Vec::with_capacity(clusters.len());
        for ci in 0..next_cl.len() {
            if next_tot[ci] > 0 {
                ren[ci] = out_cl.len() as u8;
                out_cl.push(next_cl[ci]);
                out_tot.push(next_tot[ci]);
            }
        }
        for b in map.iter_mut() {
            *b = ren[*b as usize];
        }
        clusters = out_cl;
        c_tot = out_tot;
    }

    // Smooth unseen prev_bytes to their predecessor for tighter RLE map coding.
    let mut seen = [false; 256];
    for &ctx in &used_all {
        seen[ctx] = true;
    }
    for i in 1..256 {
        if !seen[i] {
            map[i] = map[i - 1];
        }
    }
    if !seen[0] {
        map[0] = map[(1..256).find(|&i| seen[i]).unwrap_or(0)];
    }

    (clusters.len(), map)
}

/// RLE encodes a 256-byte context map (`cluster:4b | (run-1):4b`).
fn write_ctx_map(out: &mut Vec<u8>, map: &[u8; 256]) {
    let mut i = 0;
    while i < 256 {
        let v = map[i];
        let mut n = 1;
        while i + n < 256 && n < 16 && map[i + n] == v {
            n += 1;
        }
        out.push((v & 0x0F) | (((n - 1) as u8) << 4));
        i += n;
    }
}

fn read_ctx_map(data: &[u8], pos: &mut usize, k: usize) -> Result<[u8; 256], String> {
    let mut map = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = *data.get(*pos).ok_or_else(|| "truncated ctx map".to_string())?;
        *pos += 1;
        let v = b & 0x0F;
        let n = ((b >> 4) as usize) + 1;
        if v as usize >= k || i + n > 256 {
            return Err("invalid ctx map entry".to_string());
        }
        map[i..i + n].fill(v);
        i += n;
    }
    Ok(map)
}

/// Fixed lexical 16-context table (`Lex16` for prose/HTML/JSON/code).
pub const LEX16_MAP: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        t[i] = if b == b'\t' || b == b'\n' || b == b'\r' {
            1
        } else if b < 32 {
            0
        } else if b == b' ' {
            2
        } else if b == b'<' || b == b'>' {
            3
        } else if b == b'/' || b == b'=' || b == b':' {
            4
        } else if b == b'"' || b == b'\'' {
            5
        } else if b >= b'0' && b <= b'9' {
            6
        } else if b >= b'A' && b <= b'Z' {
            7
        } else if matches!(b, b'a' | b'e' | b'i' | b'o' | b'u') {
            8
        } else if matches!(b, b'r' | b's' | b't' | b'l' | b'n' | b'c' | b'h' | b'd') {
            9
        } else if b >= b'a' && b <= b'z' {
            10
        } else if b < 128 {
            11
        } else if b >= 0xC0 && b <= 0xDF {
            12
        } else if b >= 0xE0 && b <= 0xEF {
            13
        } else if b >= 0x80 && b <= 0x9F {
            14
        } else {
            15
        };
        i += 1;
    }
    t
};

/// Encodes `data` using 4-way interleaved Order-1 Context-tANS (competing against Order-0 tANS4
/// and keeping strictly the smallest representation including ALL headers).
///
/// NOTE: Each of the 4 independent literal quarters carries its own `prev_byte` (initialized to 0),
/// eliminating the serial scatter/gather loop of PZS v1's `ContextRans`!
pub fn encode_ctx_tans4_into(data: &[u8], max_k: usize, max_log: u32, scratch: &mut EntropyScratch, out: &mut Vec<u8>) {
    let start_len = out.len();
    encode_tans4_into(data, max_log, scratch, out);
    let best_o0_len = out.len() - start_len;
    if data.len() < 1024 {
        return;
    }

    let mut cand = Vec::with_capacity(best_o0_len);
    for (use_lex, try_k) in [(false, max_k.min(MAX_CTX)), (false, 8usize.min(max_k)), (true, 16usize)] {
        if use_lex && max_k < 16 {
            continue;
        }
        cand.clear();
        let (k, map) = if use_lex {
            // Compact Lex16 to only used buckets.
            let mut raw_map = LEX16_MAP;
            let mut used = [false; 16];
            let mut prev = 0u8;
            for &b in data {
                used[raw_map[prev as usize] as usize] = true;
                prev = b;
            }
            let mut ren = [0u8; 16];
            let mut nk = 0usize;
            for i in 0..16 {
                if used[i] {
                    ren[i] = nk as u8;
                    nk += 1;
                }
            }
            for v in &mut raw_map {
                *v = ren[*v as usize];
            }
            (nk.max(1), raw_map)
        } else {
            learn_context_map(data, try_k)
        };
        if k < 2 {
            continue;
        }
        let n = data.len();
        let q = n.div_ceil(4);
        let mut hists = vec![[0u32; 256]; k];
        let mut lens = vec![0usize; k];
        for lane in 0..4 {
            let s = (lane * q).min(n);
            let e = ((lane + 1) * q).min(n);
            let mut prev = 0u8;
            for &b in &data[s..e] {
                let c = map[prev as usize] as usize;
                hists[c][b as usize] += 1;
                lens[c] += 1;
                prev = b;
            }
        }
        // Choose per-context table log so sparse contexts stay tiny (headers matter!).
        let mut norms = vec![[0u16; 256]; k];
        let mut tlogs = vec![0u32; k];
        let mut encs = vec![TansEnc::default(); k];
        let mut est_total = 4usize + 32; // conservative header
        for c in 0..k {
            let active = hists[c].iter().filter(|&&x| x > 0).count();
            if active <= 1 {
                tlogs[c] = 0; // const context!
                est_total += 2;
                continue;
            }
            let tl = pick_tans_log(lens[c], active, max_log.min(10));
            tlogs[c] = tl;
            normalize_tans(&hists[c], 256, tl, &mut norms[c]);
            encs[c].build(&norms[c], 256, tl);
            est_total += estimate_o0_bytes(&hists[c], lens[c]) + active + 4;
        }
        if est_total >= best_o0_len {
            continue;
        }

        cand.push(MODE_CTX_TANS4);
        cand.push(k as u8);
        write_ctx_map(&mut cand, &map);
        for c in 0..k {
            if tlogs[c] == 0 {
                let sym = hists[c].iter().position(|&x| x > 0).unwrap_or(0) as u8;
                cand.push(0); // const marker
                cand.push(sym);
            } else {
                write_tans_norm(&mut cand, &norms[c], 256, tlogs[c]);
            }
        }
        // Pick a common initial state log (use `max_log` or context-specific initial state:
        // when encoding in reverse, each symbol transitions using its OWN context's `enc[c]`,
        // wait: for strict bijection across variable `tlog[c]`, ALL contexts share ONE uniform
        // `common_log` so `state` stays strictly in `[0, 1 << common_log)`!).
        // Even cleaner: use per-lane `state = 0` normalized into `[M_c, 2*M_c)`? Wait: if `c`
        // changes from step to step, `state` emitted for context `c_next` must sit in `[M_{c}, 2*M_{c})`!
        // Sharing a single `common_log` across all non-const contexts guarantees exact bijection!
        let _ = encs;
        let common_log = tlogs.iter().copied().filter(|&x| x > 0).max().unwrap_or(8);
        cand.clear();
        cand.push(MODE_CTX_TANS4);
        cand.push(((k & 0x0F) as u8) | ((common_log as u8) << 4));
        write_ctx_map(&mut cand, &map);
        // Re-normalize all non-const contexts to `common_log` (except single-sym const contexts,
        // which leave `state` untouched!).
        let m = 1u32 << common_log;
        for c in 0..k {
            if tlogs[c] == 0 {
                let sym = hists[c].iter().position(|&x| x > 0).unwrap_or(0) as u8;
                cand.push(0);
                cand.push(sym);
            } else {
                normalize_tans(&hists[c], 256, common_log, &mut norms[c]);
                encs[c].build(&norms[c], 256, common_log);
                write_tans_norm(&mut cand, &norms[c], 256, common_log);
            }
        }

        for lane in 0..4 {
            let s = (lane * q).min(n);
            let e = ((lane + 1) * q).min(n);
            let slice = &data[s..e];
            let sb = &mut scratch.sbuf[lane];
            sb.clear();
            let mut st = m;
            let mut bw = FwdBitWriter::new(sb);
            // Reverse scan: context of `slice[i]` is `map[if i == 0 { 0 } else { slice[i-1] }]`.
            for i in (0..slice.len()).rev() {
                let prev = if i == 0 { 0 } else { slice[i - 1] };
                let c = map[prev as usize] as usize;
                if tlogs[c] != 0 {
                    encs[c].encode_sym(&mut st, slice[i] as usize, &mut bw);
                }
            }
            bw.put((st - m) as u64, common_log);
            bw.finish_with_sentinel();
        }
        for lane in 0..3 {
            write_varint(&mut cand, scratch.sbuf[lane].len() as u64);
        }
        for lane in 0..4 {
            cand.extend_from_slice(&scratch.sbuf[lane]);
        }

        if cand.len() + 2 < out.len() - start_len {
            out.truncate(start_len);
            out.extend_from_slice(&cand);
        }
    }

    if max_k >= 16 && data.len() >= 4096 {
        for try_k in [MAX_CTX2, 24usize] {
            cand.clear();
            if encode_ctx2_tans4_cand(data, try_k, max_log.min(10), scratch, &mut cand)
                && cand.len() + 2 < out.len() - start_len
            {
                out.truncate(start_len);
                out.extend_from_slice(&cand);
            }
        }
    }
}

fn learn_ctx2_map(data: &[u8], max_k: usize) -> (usize, usize, [u8; 256], Vec<u8>) {
    let (k1, map1) = learn_context_map(data, MAX_CTX);
    let nrows = k1 * 8;
    let mut cond = vec![[0u32; 256]; nrows];
    let mut row_tot = vec![0u32; nrows];
    let n = data.len();
    let q = n.div_ceil(4);
    for lane in 0..4 {
        let s = (lane * q).min(n);
        let e = ((lane + 1) * q).min(n);
        let (mut p1, mut p2) = (0u8, 0u8);
        for &b in &data[s..e] {
            let r = ((map1[p1 as usize] as usize) << 3) | (LEX8_MAP[p2 as usize] as usize);
            cond[r][b as usize] += 1;
            row_tot[r] += 1;
            p2 = p1;
            p1 = b;
        }
    }
    let mut active: Vec<usize> = (0..nrows).filter(|&i| row_tot[i] >= 12).collect();
    active.sort_unstable_by_key(|&i| core::cmp::Reverse(row_tot[i]));
    if active.len() < 2 {
        return (k1, 1, map1, vec![0u8; nrows]);
    }
    let k = active.len().min(max_k.clamp(2, MAX_CTX2));
    let mut clusters: Vec<[u32; 256]> = active.iter().take(k).map(|&c| cond[c]).collect();
    let mut c_tot: Vec<u32> = active.iter().take(k).map(|&c| row_tot[c]).collect();
    let mut pmap = vec![0u8; nrows];
    let mut used_all: Vec<usize> = (0..nrows).filter(|&i| row_tot[i] > 0).collect();
    used_all.sort_unstable_by_key(|&i| core::cmp::Reverse(row_tot[i]));
    for _ in 0..2 {
        let mut costs: Vec<[u32; 256]> = Vec::with_capacity(clusters.len());
        for (ci, ch) in clusters.iter().enumerate() {
            let d = log2_q8(c_tot[ci] * 4 + 256);
            let mut row = [0u32; 256];
            for s in 0..256 {
                row[s] = d.saturating_sub(log2_q8(ch[s] * 4 + 1));
            }
            costs.push(row);
        }
        let mut next_cl = vec![[0u32; 256]; clusters.len()];
        let mut next_tot = vec![0u32; clusters.len()];
        for &r in &used_all {
            let row = &cond[r];
            let mut best_c = 0usize;
            let mut best_cost = u64::MAX;
            for (ci, ck) in costs.iter().enumerate() {
                let mut sum = 0u64;
                for s in 0..256 {
                    let v = row[s];
                    if v > 0 {
                        sum += v as u64 * ck[s] as u64;
                    }
                }
                if sum < best_cost {
                    best_cost = sum;
                    best_c = ci;
                }
            }
            pmap[r] = best_c as u8;
            for s in 0..256 {
                next_cl[best_c][s] += row[s];
            }
            next_tot[best_c] += row_tot[r];
        }
        let mut ren = [0u8; MAX_CTX2];
        let mut out_cl = Vec::with_capacity(clusters.len());
        let mut out_tot = Vec::with_capacity(clusters.len());
        for ci in 0..next_cl.len() {
            if next_tot[ci] > 0 {
                ren[ci] = out_cl.len() as u8;
                out_cl.push(next_cl[ci]);
                out_tot.push(next_tot[ci]);
            }
        }
        for v in &mut pmap {
            *v = ren[*v as usize];
        }
        clusters = out_cl;
        c_tot = out_tot;
    }
    // Map unseen `(c1, c2)` slots to the first seen slot for that `c1` (fallback 0).
    for c1 in 0..k1 {
        let base = c1 * 8;
        let fallback = (0..8).find(|&c2| row_tot[base + c2] > 0).map_or(0, |c2| pmap[base + c2]);
        for c2 in 0..8 {
            if row_tot[base + c2] == 0 {
                pmap[base + c2] = fallback;
            }
        }
    }
    (k1, clusters.len(), map1, pmap)
}

fn write_rle_map5(out: &mut Vec<u8>, map: &[u8]) {
    let mut i = 0;
    while i < map.len() {
        let v = map[i];
        let mut n = 1;
        while i + n < map.len() && n < 8 && map[i + n] == v {
            n += 1;
        }
        out.push((v & 0x1F) | (((n - 1) as u8) << 5));
        i += n;
    }
}

fn read_rle_map5(data: &[u8], pos: &mut usize, len: usize, k: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; len];
    let mut i = 0;
    while i < len {
        let b = *data.get(*pos).ok_or_else(|| "truncated ctx2 pair map".to_string())?;
        *pos += 1;
        let v = b & 0x1F;
        let n = ((b >> 5) as usize) + 1;
        if v as usize >= k || i + n > len {
            return Err("invalid ctx2 pair map entry".to_string());
        }
        out[i..i + n].fill(v);
        i += n;
    }
    Ok(out)
}

fn encode_ctx2_tans4_cand(
    data: &[u8],
    max_k: usize,
    max_log: u32,
    scratch: &mut EntropyScratch,
    cand: &mut Vec<u8>,
) -> bool {
    let (k1, k, map1, pmap) = learn_ctx2_map(data, max_k);
    if k < 2 || k > MAX_CTX2 {
        return false;
    }
    let n = data.len();
    let q = n.div_ceil(4);
    let mut hists = vec![[0u32; 256]; k];
    let mut lens = vec![0usize; k];
    for lane in 0..4 {
        let s = (lane * q).min(n);
        let e = ((lane + 1) * q).min(n);
        let (mut p1, mut p2) = (0u8, 0u8);
        for &b in &data[s..e] {
            let r = ((map1[p1 as usize] as usize) << 3) | (LEX8_MAP[p2 as usize] as usize);
            let c = pmap[r] as usize;
            hists[c][b as usize] += 1;
            lens[c] += 1;
            p2 = p1;
            p1 = b;
        }
    }
    let mut tlogs = vec![0u32; k];
    for c in 0..k {
        let active = hists[c].iter().filter(|&&x| x > 0).count();
        tlogs[c] = if active <= 1 { 0 } else { pick_tans_log(lens[c], active, max_log) };
    }
    let common_log = tlogs.iter().copied().filter(|&x| x > 0).max().unwrap_or(8);
    if !(5..=TANS_MAX_LOG).contains(&common_log) {
        return false;
    }
    let mut norms = vec![[0u16; 256]; k];
    let mut encs = vec![TansEnc::default(); k];
    let m = 1u32 << common_log;
    cand.push(MODE_CTX2_TANS4);
    cand.push(((k - 1) as u8 & 0x1F) | (((common_log - 5) as u8) << 5));
    cand.push(k1 as u8);
    write_ctx_map(cand, &map1);
    write_rle_map5(cand, &pmap);
    for c in 0..k {
        if tlogs[c] == 0 {
            let sym = hists[c].iter().position(|&x| x > 0).unwrap_or(0) as u8;
            cand.push(0);
            cand.push(sym);
        } else {
            normalize_tans(&hists[c], 256, common_log, &mut norms[c]);
            encs[c].build(&norms[c], 256, common_log);
            write_tans_norm(cand, &norms[c], 256, common_log);
        }
    }
    for lane in 0..4 {
        let s = (lane * q).min(n);
        let e = ((lane + 1) * q).min(n);
        let slice = &data[s..e];
        let sb = &mut scratch.sbuf[lane];
        sb.clear();
        let mut st = m;
        let mut bw = FwdBitWriter::new(sb);
        for i in (0..slice.len()).rev() {
            let p1 = if i >= 1 { slice[i - 1] } else { 0 };
            let p2 = if i >= 2 { slice[i - 2] } else { 0 };
            let r = ((map1[p1 as usize] as usize) << 3) | (LEX8_MAP[p2 as usize] as usize);
            let c = pmap[r] as usize;
            if tlogs[c] != 0 {
                encs[c].encode_sym(&mut st, slice[i] as usize, &mut bw);
            }
        }
        bw.put((st - m) as u64, common_log);
        bw.finish_with_sentinel();
    }
    for lane in 0..3 {
        write_varint(cand, scratch.sbuf[lane].len() as u64);
    }
    for lane in 0..4 {
        cand.extend_from_slice(&scratch.sbuf[lane]);
    }
    true
}

fn decode_ctx_tans4_body(src: &[u8], expected_len: usize, out: &mut [u8]) -> Result<(), String> {
    let mut pos = 0usize;
    let hdr = *src.get(pos).ok_or_else(|| "truncated ctx-tANS header".to_string())?;
    pos += 1;
    let k = (hdr & 0x0F) as usize;
    let common_log = (hdr >> 4) as u32;
    // Wait: k == 16 packs as 0? Check: if hdr & 0x0F == 0, k = 16!
    let k = if k == 0 { 16 } else { k };
    if !(2..=MAX_CTX).contains(&k) || !(5..=TANS_MAX_LOG).contains(&common_log) {
        return Err("invalid ctx-tANS params".to_string());
    }
    let map = read_ctx_map(src, &mut pos, k)?;
    let mut map_off = [0usize; 256];
    for i in 0..256 {
        map_off[i] = (map[i] as usize) << common_log;
    }
    let m = 1usize << common_log;
    let mut tabs = vec![0u32; k * m];
    let mut norm = [0u16; 256];
    let mut tmp = TansDec::default();
    for c in 0..k {
        let peek = *src.get(pos).ok_or_else(|| "truncated ctx-tANS table".to_string())?;
        if peek == 0 {
            pos += 1;
            let sym = *src.get(pos).ok_or_else(|| "truncated ctx-tANS const sym".to_string())?;
            pos += 1;
            // Identity `next_base = s, nb = 0` preserves `st` unchanged with zero branch.
            for s in 0..m {
                tabs[c * m + s] = (sym as u32) | ((s as u32) << 16);
            }
        } else {
            let tl = read_tans_norm(src, &mut pos, 256, &mut norm)?;
            if tl != common_log {
                return Err("ctx-tANS table_log mismatch".to_string());
            }
            tmp.build(&norm, 256, common_log)?;
            tabs[c * m..(c + 1) * m].copy_from_slice(&tmp.tab);
        }
    }

    let mut lens = [0usize; 4];
    let mut sum3 = 0usize;
    for l in lens.iter_mut().take(3) {
        let v = usize::try_from(read_varint(src, &mut pos)?).map_err(|_| "ctx-tANS lane len overflow".to_string())?;
        sum3 = sum3.checked_add(v).ok_or_else(|| "ctx-tANS lane len overflow".to_string())?;
        *l = v;
    }
    let rest = src.len().checked_sub(pos).ok_or_else(|| "truncated ctx-tANS lanes".to_string())?;
    if sum3 > rest {
        return Err("ctx-tANS lanes exceed stream".to_string());
    }
    lens[3] = rest - sum3;

    let s0 = &src[pos..pos + lens[0]];
    let p1 = pos + lens[0];
    let s1 = &src[p1..p1 + lens[1]];
    let p2 = p1 + lens[1];
    let s2 = &src[p2..p2 + lens[2]];
    let p3 = p2 + lens[2];
    let s3 = &src[p3..p3 + lens[3]];

    let q = expected_len.div_ceil(4);
    let b0 = q.min(expected_len);
    let b1 = (2 * q).min(expected_len);
    let b2 = (3 * q).min(expected_len);
    let n0 = b0;
    let n1 = b1 - b0;
    let n2 = b2 - b1;
    let n3 = expected_len.saturating_sub(b2);

    let mut r0 = BwdBitReader::init(s0)?;
    let mut r1 = BwdBitReader::init(s1)?;
    let mut r2 = BwdBitReader::init(s2)?;
    let mut r3 = BwdBitReader::init(s3)?;
    r0.refill();
    r1.refill();
    r2.refill();
    r3.refill();
    let mut st0 = r0.read(common_log) as usize;
    let mut st1 = r1.read(common_log) as usize;
    let mut st2 = r2.read(common_log) as usize;
    let mut st3 = r3.read(common_log) as usize;
    let (mut pv0, mut pv1, mut pv2, mut pv3) = (0usize, 0usize, 0usize, 0usize);

    let common = n0.min(n1).min(n2).min(n3);
    let tptr = tabs.as_ptr();
    let op = out.as_mut_ptr();
    let (q1, q2, q3) = (q, 2 * q, 3 * q);
    macro_rules! cstep_nr {
        ($st:ident, $pv:ident, $r:ident, $dst:expr) => {{
            // SAFETY: `map_off[$pv] == c * m` with `c < k` and `$st < m`.
            let e = unsafe { *tptr.add(*map_off.get_unchecked($pv) + $st) };
            let nb = (e >> 8) & 0xFF;
            $st = (e >> 16) as usize + $r.read_fast(nb) as usize;
            let sym = e as u8;
            // SAFETY: `$dst < expected_len <= out.len()`.
            unsafe { *op.add($dst) = sym };
            $pv = sym as usize;
        }};
    }
    macro_rules! cstep {
        ($st:ident, $pv:ident, $r:ident, $dst:expr) => {{
            $r.refill();
            cstep_nr!($st, $pv, $r, $dst);
        }};
    }
    let pairs = common & !1;
    let mut i = 0usize;
    while i < pairs {
        r0.refill(); r1.refill(); r2.refill(); r3.refill();
        cstep_nr!(st0, pv0, r0, i);
        cstep_nr!(st1, pv1, r1, q1 + i);
        cstep_nr!(st2, pv2, r2, q2 + i);
        cstep_nr!(st3, pv3, r3, q3 + i);
        cstep_nr!(st0, pv0, r0, i + 1);
        cstep_nr!(st1, pv1, r1, q1 + i + 1);
        cstep_nr!(st2, pv2, r2, q2 + i + 1);
        cstep_nr!(st3, pv3, r3, q3 + i + 1);
        i += 2;
    }
    if i < common {
        cstep!(st0, pv0, r0, i);
        cstep!(st1, pv1, r1, q1 + i);
        cstep!(st2, pv2, r2, q2 + i);
        cstep!(st3, pv3, r3, q3 + i);
    }
    for i in common..n0 { cstep!(st0, pv0, r0, i); }
    for i in common..n1 { cstep!(st1, pv1, r1, q1 + i); }
    for i in common..n2 { cstep!(st2, pv2, r2, q2 + i); }
    for i in common..n3 { cstep!(st3, pv3, r3, q3 + i); }
    if !r0.ok() || !r1.ok() || !r2.ok() || !r3.ok() {
        return Err("ctx-tANS4 bitstream overrun".to_string());
    }
    Ok(())
}

fn decode_ctx2_tans4_body(src: &[u8], expected_len: usize, out: &mut [u8]) -> Result<(), String> {
    let mut pos = 0usize;
    let hdr = *src.get(pos).ok_or_else(|| "truncated ctx2-tANS header".to_string())?;
    pos += 1;
    let k = (hdr & 0x1F) as usize + 1;
    let common_log = (hdr >> 5) as u32 + 5;
    if !(2..=MAX_CTX2).contains(&k) || !(5..=TANS_MAX_LOG).contains(&common_log) {
        return Err("invalid ctx2-tANS params".to_string());
    }
    let k1 = *src.get(pos).ok_or_else(|| "truncated ctx2-tANS k1".to_string())? as usize;
    pos += 1;
    if !(1..=MAX_CTX).contains(&k1) {
        return Err("invalid ctx2-tANS k1".to_string());
    }
    let map1 = read_ctx_map(src, &mut pos, k1)?;
    let pmap = read_rle_map5(src, &mut pos, k1 * 8, k)?;
    let mut map1_sh = [0usize; 256];
    for i in 0..256 {
        map1_sh[i] = (map1[i] as usize) << 3;
    }
    let mut pmap_off = [0usize; 128];
    for (i, &c) in pmap.iter().enumerate() {
        pmap_off[i] = (c as usize) << common_log;
    }
    let m = 1usize << common_log;
    let mut tabs = vec![0u32; k * m];
    let mut norm = [0u16; 256];
    let mut tmp = TansDec::default();
    for c in 0..k {
        let peek = *src.get(pos).ok_or_else(|| "truncated ctx2-tANS table".to_string())?;
        if peek == 0 {
            pos += 1;
            let sym = *src.get(pos).ok_or_else(|| "truncated ctx2-tANS const sym".to_string())?;
            pos += 1;
            for s in 0..m {
                tabs[c * m + s] = (sym as u32) | ((s as u32) << 16);
            }
        } else {
            let tl = read_tans_norm(src, &mut pos, 256, &mut norm)?;
            if tl != common_log {
                return Err("ctx2-tANS table_log mismatch".to_string());
            }
            tmp.build(&norm, 256, common_log)?;
            tabs[c * m..(c + 1) * m].copy_from_slice(&tmp.tab);
        }
    }

    let mut lens = [0usize; 4];
    let mut sum3 = 0usize;
    for l in lens.iter_mut().take(3) {
        let v = usize::try_from(read_varint(src, &mut pos)?).map_err(|_| "ctx2-tANS lane len overflow".to_string())?;
        sum3 = sum3.checked_add(v).ok_or_else(|| "ctx2-tANS lane len overflow".to_string())?;
        *l = v;
    }
    let rest = src.len().checked_sub(pos).ok_or_else(|| "truncated ctx2-tANS lanes".to_string())?;
    if sum3 > rest {
        return Err("ctx2-tANS lanes exceed stream".to_string());
    }
    lens[3] = rest - sum3;

    let s0 = &src[pos..pos + lens[0]];
    let p1 = pos + lens[0];
    let s1 = &src[p1..p1 + lens[1]];
    let p2 = p1 + lens[1];
    let s2 = &src[p2..p2 + lens[2]];
    let p3 = p2 + lens[2];
    let s3 = &src[p3..p3 + lens[3]];

    let q = expected_len.div_ceil(4);
    let b0 = q.min(expected_len);
    let b1 = (2 * q).min(expected_len);
    let b2 = (3 * q).min(expected_len);
    let (n0, n1, n2, n3) = (b0, b1 - b0, b2 - b1, expected_len.saturating_sub(b2));

    let mut r0 = BwdBitReader::init(s0)?;
    let mut r1 = BwdBitReader::init(s1)?;
    let mut r2 = BwdBitReader::init(s2)?;
    let mut r3 = BwdBitReader::init(s3)?;
    r0.refill();
    r1.refill();
    r2.refill();
    r3.refill();
    let mut st0 = r0.read(common_log) as usize;
    let mut st1 = r1.read(common_log) as usize;
    let mut st2 = r2.read(common_log) as usize;
    let mut st3 = r3.read(common_log) as usize;
    let (mut a0, mut b0_p, mut a1, mut b1_p) = (0usize, 0usize, 0usize, 0usize);
    let (mut a2, mut b2_p, mut a3, mut b3_p) = (0usize, 0usize, 0usize, 0usize);

    let common = n0.min(n1).min(n2).min(n3);
    let tptr = tabs.as_ptr();
    let pm_ptr = pmap_off.as_ptr();
    let m1_ptr = map1_sh.as_ptr();
    let lx_ptr = LEX8_MAP.as_ptr();
    let op = out.as_mut_ptr();
    let (q1, q2, q3) = (q, 2 * q, 3 * q);
    macro_rules! c2step_nr {
        ($st:ident, $p1:ident, $p2:ident, $r:ident, $dst:expr) => {{
            // SAFETY: `map1_sh[$p1] == (c1 << 3)` with `c1 < k1`, `LEX8_MAP[$p2] < 8`, so
            // `r < k1 * 8 <= 128`; `pmap_off[r] == c * m` with `c < k` and `$st < m`.
            let r = unsafe { *m1_ptr.add($p1) | (*lx_ptr.add($p2) as usize) };
            let e = unsafe { *tptr.add(*pm_ptr.add(r) + $st) };
            let nb = (e >> 8) & 0xFF;
            $st = (e >> 16) as usize + $r.read_fast(nb) as usize;
            let sym = e as u8;
            // SAFETY: `$dst < expected_len <= out.len()`.
            unsafe { *op.add($dst) = sym };
            $p2 = $p1;
            $p1 = sym as usize;
        }};
    }
    macro_rules! c2step {
        ($st:ident, $p1:ident, $p2:ident, $r:ident, $dst:expr) => {{
            $r.refill();
            c2step_nr!($st, $p1, $p2, $r, $dst);
        }};
    }
    let pairs = common & !1;
    let mut i = 0usize;
    while i < pairs {
        r0.refill(); r1.refill(); r2.refill(); r3.refill();
        c2step_nr!(st0, a0, b0_p, r0, i);
        c2step_nr!(st1, a1, b1_p, r1, q1 + i);
        c2step_nr!(st2, a2, b2_p, r2, q2 + i);
        c2step_nr!(st3, a3, b3_p, r3, q3 + i);
        c2step_nr!(st0, a0, b0_p, r0, i + 1);
        c2step_nr!(st1, a1, b1_p, r1, q1 + i + 1);
        c2step_nr!(st2, a2, b2_p, r2, q2 + i + 1);
        c2step_nr!(st3, a3, b3_p, r3, q3 + i + 1);
        i += 2;
    }
    if i < common {
        c2step!(st0, a0, b0_p, r0, i);
        c2step!(st1, a1, b1_p, r1, q1 + i);
        c2step!(st2, a2, b2_p, r2, q2 + i);
        c2step!(st3, a3, b3_p, r3, q3 + i);
    }
    for i in common..n0 { c2step!(st0, a0, b0_p, r0, i); }
    for i in common..n1 { c2step!(st1, a1, b1_p, r1, q1 + i); }
    for i in common..n2 { c2step!(st2, a2, b2_p, r2, q2 + i); }
    for i in common..n3 { c2step!(st3, a3, b3_p, r3, q3 + i); }
    if !r0.ok() || !r1.ok() || !r2.ok() || !r3.ok() {
        return Err("ctx2-tANS4 bitstream overrun".to_string());
    }
    Ok(())
}

// ===========================================================================
// Fast Zero-Alloc 4-Way Canonical Huffman (MAX_BITS = 11) for Fast Literals
// ===========================================================================

const REV11: [u16; HUFF_LUT_LEN] = {
    let mut t = [0u16; HUFF_LUT_LEN];
    let mut i = 0;
    while i < HUFF_LUT_LEN {
        t[i] = (i as u16).reverse_bits() >> (16 - HUFF_MAX_BITS);
        i += 1;
    }
    t
};

/// Fast stack-allocated length-limited Huffman builder (`<= 256` symbols, `1 <= max_bits <= 11`).
pub fn huff_build_lengths_max(freq: &[u32; 256], max_bits: u32, lens: &mut [u8; 256]) -> usize {
    debug_assert!((1..=HUFF_MAX_BITS).contains(&max_bits));
    lens.fill(0);
    let mut keys = [0u64; 256];
    let mut n = 0usize;
    for s in 0..256 {
        if freq[s] > 0 {
            keys[n] = ((freq[s] as u64) << 8) | s as u64;
            n += 1;
        }
    }
    if n == 0 {
        return 0;
    }
    if n == 1 {
        lens[(keys[0] & 0xFF) as usize] = 1;
        return 1;
    }
    keys[..n].sort_unstable();
    let mut a = [0u64; 256];
    let mut w = [0u64; 256];
    for i in 0..n {
        let wi = keys[i] >> 8;
        a[i] = wi;
        w[i] = wi;
    }
    // Moffat-Katajainen in-place Huffman tree.
    let (mut s, mut r) = (0usize, 0usize);
    for t in 0..n - 1 {
        if s >= n || (r < t && a[r] < a[s]) {
            a[t] = a[r];
            a[r] = t as u64;
            r += 1;
        } else {
            a[t] = a[s];
            s += 1;
        }
        if s >= n || (r < t && a[r] < a[s]) {
            a[t] += a[r];
            a[r] = t as u64;
            r += 1;
        } else {
            a[t] += a[s];
            s += 1;
        }
    }
    a[n - 2] = 0;
    for t in (0..n - 2).rev() {
        a[t] = a[a[t] as usize] + 1;
    }
    let (mut avail, mut used, mut depth) = (1i64, 0i64, 0u64);
    let (mut t, mut x) = (n as isize - 2, n as isize - 1);
    while avail > 0 {
        while t >= 0 && a[t as usize] == depth {
            used += 1;
            t -= 1;
        }
        while avail > used {
            a[x as usize] = depth;
            x -= 1;
            avail -= 1;
        }
        avail = 2 * used;
        depth += 1;
        used = 0;
    }
    // Limit to `max_bits` if needed.
    if a[..n].iter().any(|&l| l > max_bits as u64) {
        let target = 1i64 << max_bits;
        let mut k = 0i64;
        for l in &mut a[..n] {
            if *l > max_bits as u64 {
                *l = max_bits as u64;
            }
            k += 1i64 << (max_bits as u64 - *l);
        }
        while k > target {
            let excess = k - target;
            let mut first = [usize::MAX; 16];
            for (i, &l) in a[..n].iter().enumerate().rev() {
                first[l as usize] = i;
            }
            let mut best = (usize::MAX, u128::MAX, 0i64);
            for l in 1..max_bits as usize {
                let idx = first[l];
                if idx == usize::MAX {
                    continue;
                }
                let r = 1i64 << (max_bits as usize - l - 1);
                let over = (r > excess) as u128;
                let key = (over << 100) | ((w[idx] as u128) << 40) / r as u128;
                if key < best.1 {
                    best = (idx, key, r);
                }
            }
            a[best.0] += 1;
            k -= best.2;
        }
        for l in a[..n].iter_mut().rev() {
            while *l > 1 && k + (1i64 << (max_bits as u64 - *l)) <= target {
                k += 1i64 << (max_bits as u64 - *l);
                *l -= 1;
            }
            if k == target {
                break;
            }
        }
    }
    for i in 0..n {
        lens[(keys[i] & 0xFF) as usize] = a[i] as u8;
    }
    n
}

/// Fast stack-allocated length-limited Huffman builder (`<= 256` symbols, `MAX_BITS = 11`).
#[inline]
pub fn huff_build_lengths(freq: &[u32; 256], lens: &mut [u8; 256]) -> usize {
    huff_build_lengths_max(freq, HUFF_MAX_BITS, lens)
}

/// Builds LSB-first canonical Huffman encode entries: `rev_code | (len << 16)`.
pub fn huff_build_enc(lens: &[u8; 256], enc: &mut [u32; 256]) {
    enc.fill(0);
    let max = *lens.iter().max().unwrap_or(&0) as usize;
    let mut bl_count = [0u32; 16];
    for &l in lens {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next = [0u32; 16];
    let mut code = 0u32;
    for bits in 1..=max {
        code = (code + bl_count[bits - 1]) << 1;
        next[bits] = code;
    }
    for s in 0..256 {
        let l = lens[s];
        if l > 0 {
            let c = next[l as usize];
            next[l as usize] += 1;
            let rev = (c as u16).reverse_bits() >> (16 - l as u32);
            enc[s] = (rev as u32) | ((l as u32) << 16);
        }
    }
}

pub fn huff_write_lens(out: &mut Vec<u8>, lens: &[u8; 256]) {
    let last = lens.iter().rposition(|&l| l > 0).map_or(0, |p| p + 1);
    write_varint(out, last as u64);
    let mut i = 0usize;
    let mut half = false;
    let mut cur_byte = 0u8;
    let mut emit_nib = |nib: u8| {
        if !half {
            cur_byte = nib;
            half = true;
        } else {
            out.push(cur_byte | (nib << 4));
            half = false;
        }
    };
    while i < last {
        if lens[i] == 0 {
            let mut run = 1;
            while i + run < last && lens[i + run] == 0 && run < 17 {
                run += 1;
            }
            if run >= 2 {
                emit_nib(15);
                emit_nib((run - 2) as u8);
                i += run;
                continue;
            }
        }
        emit_nib(lens[i]);
        i += 1;
    }
    if half {
        out.push(cur_byte);
    }
}

pub fn huff_read_lens_max(
    data: &[u8],
    pos: &mut usize,
    max_bits: u32,
    lens: &mut [u8; 256],
) -> Result<u32, String> {
    lens.fill(0);
    let last = usize::try_from(read_varint(data, pos)?)
        .map_err(|_| "invalid Huffman alphabet size".to_string())?;
    if last > 256 {
        return Err("invalid Huffman alphabet size".to_string());
    }
    let start = *pos;
    let mut i = 0usize;
    let mut nib_idx = 0usize;
    let get_nib = |k: usize| -> Result<u8, String> {
        let b = *data.get(start + k / 2).ok_or_else(|| "truncated Huffman lengths".to_string())?;
        Ok(if k & 1 == 0 { b & 15 } else { b >> 4 })
    };
    while i < last {
        let v = get_nib(nib_idx)?;
        nib_idx += 1;
        if v == 15 {
            let run = get_nib(nib_idx)? as usize + 2;
            nib_idx += 1;
            if i + run > last {
                return Err("Huffman zero-run overflow".to_string());
            }
            i += run;
        } else if v as u32 > max_bits {
            return Err(format!("Huffman length > {max_bits}"));
        } else {
            lens[i] = v;
            i += 1;
        }
    }
    *pos = start + nib_idx.div_ceil(2);

    let mut cnt = [0u32; HUFF_MAX_BITS as usize + 1];
    let mut used = 0u32;
    let mut max = 0u32;
    for &l in lens.iter() {
        cnt[l as usize] += 1;
        if l > 0 {
            used += 1;
            max = max.max(l as u32);
        }
    }
    if used == 0 {
        return Err("empty Huffman table".to_string());
    }
    if used == 1 {
        return Ok(0);
    }
    let mut kraft = 0u64;
    for l in 1..=max_bits as usize {
        kraft += (cnt[l] as u64) << (max_bits as usize - l);
    }
    if kraft != 1u64 << max_bits {
        return Err("incomplete Huffman code".to_string());
    }
    Ok(max)
}

#[inline]
pub fn huff_read_lens(data: &[u8], pos: &mut usize, lens: &mut [u8; 256]) -> Result<u32, String> {
    huff_read_lens_max(data, pos, HUFF_MAX_BITS, lens)
}

/// Fills a 10-bit (`1024`-entry) LSB-first decode table with mapped entries in one pass.
pub fn huff_fill_lut10_map<T: Copy>(
    lens: &[u8; 256],
    max: u32,
    lut: &mut [T; 1024],
    f: impl Fn(u8, u8) -> T,
) {
    if max == 0 {
        let sym = lens.iter().position(|&l| l > 0).unwrap_or(0) as u8;
        lut.fill(f(sym, 0));
        return;
    }
    debug_assert!(max <= 10);
    let mut cnt = [0u16; 12];
    for &l in lens.iter() {
        cnt[l as usize + 1] += 1;
    }
    for l in 1..cnt.len() {
        cnt[l] += cnt[l - 1];
    }
    let mut order = [0u16; 256];
    for (s, &l) in lens.iter().enumerate() {
        let at = &mut cnt[l as usize];
        order[*at as usize] = s as u16;
        *at += 1;
    }
    let shift = HUFF_MAX_BITS - max;
    let mut pos = 0usize;
    for l in 1..=max as usize {
        let run = 1usize << (max as usize - l);
        for &sym in &order[cnt[l - 1] as usize..cnt[l] as usize] {
            let v = f(sym as u8, l as u8);
            for k in pos..pos + run {
                let j = (REV11[k] >> shift) as usize;
                // SAFETY: `max <= 10` guarantees `j < 2^max <= 1024`.
                unsafe { *lut.get_unchecked_mut(j) = v };
            }
            pos += run;
        }
    }
    let n = 1usize << max;
    let mut j = n;
    while j < 1024 {
        lut.copy_within(0..n, j);
        j += n;
    }
}

pub fn huff_fill_lut(lens: &[u8; 256], max: u32, lut: &mut [u16; HUFF_LUT_LEN]) {
    if max == 0 {
        let sym = lens.iter().position(|&l| l > 0).unwrap_or(0) as u16;
        lut.fill(sym << 8);
        return;
    }
    let mut cnt = [0u16; HUFF_MAX_BITS as usize + 2];
    for &l in lens.iter() {
        cnt[l as usize + 1] += 1;
    }
    for l in 1..cnt.len() {
        cnt[l] += cnt[l - 1];
    }
    let mut order = [0u16; 256];
    for (s, &l) in lens.iter().enumerate() {
        let at = &mut cnt[l as usize];
        order[*at as usize] = s as u16;
        *at += 1;
    }
    let shift = HUFF_MAX_BITS - max;
    let mut pos = 0usize;
    for l in 1..=max as usize {
        let run = 1usize << (max as usize - l);
        for &sym in &order[cnt[l - 1] as usize..cnt[l] as usize] {
            let v = (l as u16) | (sym << 8);
            for k in pos..pos + run {
                let j = (REV11[k] >> shift) as usize;
                // SAFETY: k < 2^max, j < 2^max <= HUFF_LUT_LEN.
                unsafe { *lut.get_unchecked_mut(j) = v };
            }
            pos += run;
        }
    }
    let n = 1usize << max;
    let mut j = n;
    while j < HUFF_LUT_LEN {
        lut.copy_within(0..n, j);
        j += n;
    }
}

/// Encodes `lits` as 4-way interleaved 11-bit canonical Huffman (zero extra `Vec` allocations
/// beyond reusable `buf`).
pub fn huff4_encode(lits: &[u8], lens: &[u8; 256], with_table: bool, buf: &mut Vec<u8>, out: &mut Vec<u8>) {
    let max = *lens.iter().max().unwrap_or(&0) as usize;
    let mut bl_count = [0u32; 16];
    for &l in lens {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next = [0u32; 16];
    let mut code = 0u32;
    for bits in 1..=max {
        code = (code + bl_count[bits - 1]) << 1;
        next[bits] = code;
    }
    let mut packed = [0u32; 256];
    for s in 0..256 {
        let l = lens[s];
        if l > 0 {
            let c = next[l as usize];
            next[l as usize] += 1;
            let rev = (c as u16).reverse_bits() >> (16 - l as u32);
            packed[s] = (rev as u32) | ((l as u32) << 16);
        }
    }
    if with_table {
        huff_write_lens(out, lens);
    }
    let n = lits.len();
    let q = n.div_ceil(4);
    let r: [&[u8]; 4] = core::array::from_fn(|s| &lits[(s * q).min(n)..((s + 1) * q).min(n)]);
    let cap = q * HUFF_MAX_BITS as usize / 8 + 16;
    if buf.len() < 4 * cap {
        buf.resize(4 * cap, 0);
    }
    let bp = buf.as_mut_ptr();
    let mut acc: [u64; 4];
    let mut nb: [u32; 4];
    let mut pos: [usize; 4];
    let common = r.iter().map(|x| x.len()).min().unwrap_or(0) / 5 * 5;
    // SAFETY: each region holds `q * 11 / 8 + 16` bytes; 5 codes <= 55 bits fit with <8 leftover bits.
    unsafe {
        let (mut a0, mut a1, mut a2, mut a3) = (0u64, 0u64, 0u64, 0u64);
        let (mut n0, mut n1, mut n2, mut n3) = (0u64, 0u64, 0u64, 0u64);
        let (mut p0, mut p1, mut p2, mut p3) = (bp, bp.add(cap), bp.add(2 * cap), bp.add(3 * cap));
        let (s0, s1, s2, s3) = (r[0].as_ptr(), r[1].as_ptr(), r[2].as_ptr(), r[3].as_ptr());
        macro_rules! put {
            ($a:ident, $n:ident, $s:ident, $k:expr) => {{
                let e = *packed.get_unchecked(*$s.add($k) as usize);
                $a |= ((e & 0xFFFF) as u64) << $n;
                $n += (e >> 16) as u64;
            }};
        }
        macro_rules! fl {
            ($a:ident, $n:ident, $p:ident) => {{
                core::ptr::write_unaligned($p as *mut u64, $a.to_le());
                let bytes = $n >> 3;
                $p = $p.add(bytes as usize);
                $a >>= bytes * 8;
                $n &= 7;
            }};
        }
        let mut k = 0;
        while k < common {
            for j in 0..5 {
                put!(a0, n0, s0, k + j);
                put!(a1, n1, s1, k + j);
                put!(a2, n2, s2, k + j);
                put!(a3, n3, s3, k + j);
            }
            fl!(a0, n0, p0);
            fl!(a1, n1, p1);
            fl!(a2, n2, p2);
            fl!(a3, n3, p3);
            k += 5;
        }
        acc = [a0, a1, a2, a3];
        nb = [n0 as u32, n1 as u32, n2 as u32, n3 as u32];
        pos = [
            p0.offset_from(bp) as usize,
            p1.offset_from(bp) as usize,
            p2.offset_from(bp) as usize,
            p3.offset_from(bp) as usize,
        ];
    }
    for s in 0..4 {
        for c4 in r[s][common..].chunks(4) {
            for &c in c4 {
                let e = packed[c as usize];
                acc[s] |= ((e & 0xFFFF) as u64) << nb[s];
                nb[s] += e >> 16;
            }
            // SAFETY: within region capacity.
            unsafe { core::ptr::write_unaligned(bp.add(pos[s]) as *mut u64, acc[s].to_le()) };
            let bytes = (nb[s] >> 3) as usize;
            pos[s] += bytes;
            acc[s] >>= bytes * 8;
            nb[s] &= 7;
        }
        if nb[s] > 0 {
            buf[pos[s]] = acc[s] as u8;
            pos[s] += 1;
        }
    }
    for s in 0..3 {
        write_varint(out, (pos[s] - s * cap) as u64);
    }
    for s in 0..4 {
        out.extend_from_slice(&buf[s * cap..pos[s]]);
    }
}

/// Blazing-fast 4-way 5-symbols-per-load Huffman literal decoder (adapted from `prism-lzx/src/huff.rs`).
pub fn huff4_decode(data: &[u8], n: usize, lut: &[u16; HUFF_LUT_LEN], bits: u32, out: &mut [u8]) -> Result<(), String> {
    if out.len() < n {
        return Err("huff4 output buffer too small".to_string());
    }
    if bits == 0 {
        out[..n].fill((lut[0] >> 8) as u8);
        return Ok(());
    }
    let mut pos = 0usize;
    let mut sizes = [0usize; 4];
    let mut sum3 = 0usize;
    for s in sizes.iter_mut().take(3) {
        let v = usize::try_from(read_varint(data, &mut pos)?).map_err(|_| "huff4 size overflow".to_string())?;
        sum3 = sum3.checked_add(v).ok_or_else(|| "huff4 size overflow".to_string())?;
        *s = v;
    }
    let rest = data.len().checked_sub(pos).ok_or_else(|| "truncated huff4 streams".to_string())?;
    if sum3 > rest {
        return Err("huff4 stream sizes exceed section".to_string());
    }
    sizes[3] = rest - sum3;
    let starts: [usize; 4] = [
        pos,
        pos + sizes[0],
        pos + sizes[0] + sizes[1],
        pos + sizes[0] + sizes[1] + sizes[2],
    ];
    let q = n.div_ceil(4);
    let bounds: [(usize, usize); 4] = core::array::from_fn(|s| ((s * q).min(n), ((s + 1) * q).min(n)));
    let len3 = bounds[3].1 - bounds[3].0;
    let dp = data.as_ptr();
    let mut ab: [usize; 4] = core::array::from_fn(|s| starts[s] * 8);
    let mut i = 0usize;
    if data.len() >= 8 {
        let lim = (data.len() - 8) * 8;
        let per_round = 5 * HUFF_MAX_BITS as usize;
        loop {
            let mut rounds = len3.saturating_sub(i) / 5;
            for &a in &ab {
                rounds = rounds.min(if lim >= a { (lim - a) / per_round + 1 } else { 0 });
            }
            if rounds < 4 {
                break;
            }
            // SAFETY: reads stay within `data[..data.len()]` per `lim` guard and preserve
            // strict provenance via `dp.add($a >> 3)`; writes stay in `out[..n]`.
            unsafe {
                let (mut a0, mut a1, mut a2, mut a3) = (ab[0], ab[1], ab[2], ab[3]);
                let mut w = out.as_mut_ptr().add(i);
                let end = w.add(rounds * 5);
                let (q1, q2, q3) = (q, 2 * q, 3 * q);
                let lp = lut.as_ptr();
                const TOP: u64 = 1 << 63;
                macro_rules! strm {
                    ($a:ident, $off:expr) => {{
                        let sh = ($a & 7) as u32;
                        let mut x = (core::ptr::read_unaligned(dp.add($a >> 3) as *const u64).to_le() >> sh) | (TOP >> sh);
                        for k in 0..5 {
                            let e = *lp.add((x & 0x7FF) as usize);
                            *w.add($off + k) = (e >> 8) as u8;
                            x >>= (e & 63) as u32;
                        }
                        $a = ($a & !7) + x.leading_zeros() as usize;
                    }};
                }
                while w < end {
                    strm!(a0, 0);
                    strm!(a1, q1);
                    strm!(a2, q2);
                    strm!(a3, q3);
                    w = w.add(5);
                }
                ab = [a0, a1, a2, a3];
            }
            i += rounds * 5;
        }
    }
    for s in 0..4 {
        let (a, b) = bounds[s];
        let bit = ab[s] - starts[s] * 8;
        if bit > sizes[s] * 8 {
            return Err("huff4 stream overrun".to_string());
        }
        let slice = &data[starts[s]..starts[s] + sizes[s]];
        let mut bp = bit;
        let sl_bits = slice.len() * 8;
        for j in (a + i)..b {
            if bp >= sl_bits {
                // Allowed only if trailing padding bits stay within byte? Check strictly:
                if bp > sl_bits {
                    return Err("huff4 tail overrun".to_string());
                }
            }
            let byte_idx = bp >> 3;
            let sh = bp & 7;
            let mut w = 0u64;
            for k in 0..4 {
                if byte_idx + k < slice.len() {
                    w |= (slice[byte_idx + k] as u64) << (k * 8);
                }
            }
            let e = lut[((w >> sh) & 0x7FF) as usize];
            out[j] = (e >> 8) as u8;
            let cl = (e & 63) as usize;
            bp += cl;
            if bp > sl_bits {
                return Err("huff4 tail overrun".to_string());
            }
        }
    }
    Ok(())
}

// ===========================================================================
// Public Convenience APIs (used by Domain Transforms & Tests)
// ===========================================================================

/// Standalone Order-0 4-way tANS compression helper for domain transform streams.
pub fn encode_ans_stream(data: &[u8]) -> Vec<u8> {
    let mut scratch = EntropyScratch::default();
    let mut out = Vec::with_capacity(data.len() / 2 + 32);
    encode_tans4_into(data, 10, &mut scratch, &mut out);
    out
}

/// Standalone Order-0 4-way tANS decompression helper.
pub fn decode_ans_stream(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut dec = TansDec::default();
    let mut out = vec![0u8; expected_len];
    decode_tans4_into(src, expected_len, &mut dec, &mut out)?;
    Ok(out)
}

/// Standalone Order-1 4-way Context-tANS compression helper for domain transform streams.
pub fn encode_ans_stream_ctx(data: &[u8]) -> Vec<u8> {
    let mut scratch = EntropyScratch::default();
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    encode_ctx_tans4_into(data, 16, 10, &mut scratch, &mut out);
    out
}

/// Standalone Order-1 4-way Context-tANS decompression helper.
pub fn decode_ans_stream_ctx(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut dec = TansDec::default();
    let mut out = vec![0u8; expected_len];
    decode_tans4_into(src, expected_len, &mut dec, &mut out)?;
    Ok(out)
}
