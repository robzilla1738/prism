#![forbid(unsafe_code)]

//! `Opcode::DctAdaptive` (`0x14`): adaptive binary arithmetic coding of a
//! quantized 8x8 DCT coefficient grid (one JPEG component).
//!
//! The grid layout is the same as `DctSpatial`: `blocks_h * blocks_w` blocks
//! in raster order, each block 64 little-endian `i16` coefficients in JPEG
//! zigzag order (index 0 is DC).
//!
//! Model, per block (in the spirit of Lepton/packJPG, written from scratch):
//! 1. the 7x7 interior coefficients: a non-zero count (6-bit tree, context =
//!    neighbours' counts), then each coefficient in zigzag order as zero
//!    flag, unary exponent, sign and mantissa bits. Contexts mix the position,
//!    non-zeros left, the same coefficient in the N/W/NW blocks and the
//!    already-coded coefficients above and to the left inside the block;
//! 2. the top row and left column ("edges"): a 3-bit count, then each
//!    coefficient with a context built from a prediction that makes the
//!    dequantized 1-D DCT of this block and its north (or west) neighbour
//!    agree at their shared pixel boundary;
//! 3. DC, predicted the same way from both edges and coded as a residual.
//!
//! The quantization table (zigzag order) is part of the node parameters.
//!
//! Probabilities are 16-bit, adapt with a count-based learning rate, and are
//! coded with an LZMA-style carry-less range coder. Decoding is total: any
//! byte string decodes to *some* grid or a clean error, never a panic.

use alloc::vec;
use alloc::vec::Vec;
use prism_isa::IsaError;

/// Stream format version byte (first byte of the coded stream).
const FORMAT_V1: u8 = 1;
const MAX_EXP: usize = 16; // magnitudes up to 65535 (covers every i16)

// ---------------------------------------------------------------------------
// Adaptive bit model + range coder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Bit {
    p0: u16, // P(bit == 0) in 1/65536 units
    n: u8,
}

const RATE: [u8; 24] = [
    1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7,
];
const RATE_LIMIT: u8 = (RATE.len() - 1) as u8;

impl Bit {
    const NEW: Bit = Bit { p0: 32768, n: 0 };

    #[inline]
    fn update(&mut self, bit: u32) {
        let shift = RATE[self.n as usize];
        if self.n < RATE_LIMIT {
            self.n += 1;
        }
        let p = self.p0 as i32;
        let np = if bit == 0 {
            p + ((65536 - p) >> shift)
        } else {
            p - (p >> shift)
        };
        self.p0 = np.clamp(64, 65536 - 64) as u16;
    }
}

struct Encoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl Encoder {
    fn new() -> Self {
        Self {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
            out: Vec::new(),
        }
    }

    #[inline]
    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    #[inline]
    fn put(&mut self, m: &mut Bit, bit: u32) {
        let bound = (self.range >> 16) * m.p0 as u32;
        if bit == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        m.update(bit);
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.shift_low();
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> Decoder<'a> {
    fn new(buf: &'a [u8]) -> Self {
        let mut d = Self {
            buf,
            pos: 0,
            range: 0xFFFF_FFFF,
            code: 0,
        };
        for _ in 0..5 {
            d.code = (d.code << 8) | d.next_byte() as u32;
        }
        d
    }

    #[inline]
    fn next_byte(&mut self) -> u8 {
        let b = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    #[inline]
    fn get(&mut self, m: &mut Bit) -> u32 {
        let bound = (self.range >> 16) * m.p0 as u32;
        let bit = if self.code < bound {
            self.range = bound;
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            1
        };
        m.update(bit);
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next_byte() as u32;
        }
        bit
    }

    /// Bytes consumed beyond the end of the input (a clean stream reads at
    /// most the 4 flush bytes it wrote).
    fn overrun(&self) -> usize {
        self.pos.saturating_sub(self.buf.len())
    }
}

/// Shared encode/decode interface so the model is written once.
trait Coder {
    fn bit(&mut self, m: &mut Bit, bit: u32) -> u32;
}

impl Coder for Encoder {
    #[inline]
    fn bit(&mut self, m: &mut Bit, bit: u32) -> u32 {
        self.put(m, bit);
        bit
    }
}

impl Coder for Decoder<'_> {
    #[inline]
    fn bit(&mut self, m: &mut Bit, _bit: u32) -> u32 {
        self.get(m)
    }
}

// ---------------------------------------------------------------------------
// Context model
// ---------------------------------------------------------------------------

const NZ_BUCKETS: usize = 11;
const MAG_BUCKETS: usize = 8;
const KGROUPS: usize = 10;
const DC_CTX: usize = 6;

#[inline]
fn nz_bucket(n: usize) -> usize {
    match n {
        0..=4 => n,
        5..=6 => 5,
        7..=9 => 6,
        10..=14 => 7,
        15..=21 => 8,
        22..=31 => 9,
        _ => 10,
    }
}

#[inline]
fn mag_bucket(m: u32) -> usize {
    match m {
        0 => 0,
        1 => 1,
        2 => 2,
        3..=4 => 3,
        5..=8 => 4,
        9..=16 => 5,
        17..=40 => 6,
        _ => 7,
    }
}

#[inline]
fn pred_bucket(p: u64) -> usize {
    match p {
        0 => 0,
        1 => 1,
        2 => 2,
        3..=4 => 3,
        5..=8 => 4,
        9..=16 => 5,
        17..=32 => 6,
        33..=64 => 7,
        65..=128 => 8,
        129..=256 => 9,
        _ => 10,
    }
}

#[inline]
fn kgroup(k: usize) -> usize {
    match k {
        0 => 0,
        1..=2 => 1,
        3..=5 => 2,
        6..=9 => 3,
        10..=14 => 4,
        15..=20 => 5,
        21..=27 => 6,
        28..=35 => 7,
        36..=48 => 8,
        _ => 9,
    }
}

/// Binarized signed integer: zero flag, unary exponent, sign, mantissa.
struct NumModel {
    exp: Vec<Bit>,     // [ctx][MAX_EXP]
    mant_hi: Vec<Bit>, // [ctx][MAX_EXP] first mantissa bit
    mant_lo: Vec<Bit>, // [MAX_EXP][MAX_EXP] remaining mantissa bits by position
}

impl NumModel {
    fn new(ctxs: usize) -> Self {
        Self {
            exp: vec![Bit::NEW; ctxs * MAX_EXP],
            mant_hi: vec![Bit::NEW; ctxs * MAX_EXP],
            mant_lo: vec![Bit::NEW; MAX_EXP * MAX_EXP],
        }
    }

    /// Code `mag >= 1` (exponent + mantissa). Returns the magnitude.
    #[inline]
    fn code_mag<C: Coder>(&mut self, c: &mut C, ctx: usize, mag: u32) -> Result<u32, IsaError> {
        let e = 32 - mag.leading_zeros() as usize; // 1..=16 when encoding
        let mut got_e = 1usize;
        while got_e < MAX_EXP {
            let more = (e > got_e) as u32;
            if c.bit(&mut self.exp[ctx * MAX_EXP + got_e - 1], more) == 0 {
                break;
            }
            got_e += 1;
        }
        if got_e == 1 {
            return Ok(1);
        }
        // Mantissa: bits got_e-2 .. 0 below the implicit top bit.
        let mut v = 1u32;
        let top = got_e - 2;
        for b in (0..=top).rev() {
            let want = (mag >> b) & 1;
            let m = if b == top {
                &mut self.mant_hi[ctx * MAX_EXP + got_e - 1]
            } else {
                &mut self.mant_lo[(got_e - 1) * MAX_EXP + b]
            };
            v = (v << 1) | c.bit(m, want);
        }
        Ok(v)
    }
}


/// Zigzag index of natural position `row * 8 + col`.
const NAT2ZZ: [u8; 64] = [
    0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43, 9, 11,
    18, 24, 31, 40, 44, 53, 10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60, 21, 34,
    37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63,
];

/// 1-D DCT basis `a(u) * cos((2x+1) u pi / 16)` scaled by 2^13, at x = 0, 1, 6, 7.
const A0: [i64; 8] = [5793, 8035, 7568, 6811, 5793, 4551, 3135, 1598];
const A1: [i64; 8] = [5793, 6811, 3135, -1598, -5793, -8035, -7568, -4551];
const A6: [i64; 8] = [5793, -6811, 3135, 1598, -5793, 8035, -7568, 4551];
const A7: [i64; 8] = [5793, -8035, 7568, -6811, 5793, -4551, 3135, -1598];

#[inline]
fn zz(r: usize, c: usize) -> usize {
    NAT2ZZ[r * 8 + c] as usize
}

#[inline]
fn div_round(n: i64, d: i64) -> i64 {
    if d == 0 {
        return 0;
    }
    if (n >= 0) == (d > 0) {
        (n + d / 2) / d
    } else {
        (n - d / 2) / d
    }
}

/// Interior (row >= 1, col >= 1) positions in zigzag order.
fn interior_order() -> [u8; 49] {
    let mut out = [0u8; 49];
    let mut n = 0;
    for k in 1..64u8 {
        let nat = NAT2ZZ.iter().position(|&z| z == k).unwrap_or(0);
        if nat / 8 >= 1 && nat % 8 >= 1 {
            out[n] = k;
            n += 1;
        }
    }
    out
}

const PB: usize = 12; // prediction-magnitude buckets (11) + "no neighbour"
const EDGE_ZERO: usize = 2 * 7 * 7 * PB;

struct Model {
    nz_int: Vec<Bit>,  // [NZ_BUCKETS][64] tree
    nz_edge: Vec<Bit>, // [2][NZ_BUCKETS][9][8] tree
    zero: Vec<Bit>,    // [49][NZ_BUCKETS][MAG_BUCKETS]
    sign: Vec<Bit>,    // [63][3][3]
    ac: NumModel,      // ctx = kgroup * MAG_BUCKETS + mag
    ezero: Vec<Bit>,   // [2][7 pos][7 left][PB]
    esign: Vec<Bit>,   // [2][7][PB][3]
    edge: NumModel,    // ctx = [2][7][PB]
    dc_zero: Vec<Bit>, // [DC_CTX]
    dc_sign: Vec<Bit>, // [DC_CTX][3]
    dc: NumModel,      // ctx = DC_CTX
}

impl Model {
    fn new() -> Self {
        Self {
            nz_int: vec![Bit::NEW; NZ_BUCKETS * 64],
            nz_edge: vec![Bit::NEW; 2 * NZ_BUCKETS * 9 * 8],
            zero: vec![Bit::NEW; 49 * NZ_BUCKETS * MAG_BUCKETS * 3],
            sign: vec![Bit::NEW; 63 * 9],
            ac: NumModel::new(KGROUPS * MAG_BUCKETS * 4),
            ezero: vec![Bit::NEW; EDGE_ZERO],
            esign: vec![Bit::NEW; 2 * 7 * PB * 3],
            edge: NumModel::new(2 * 7 * PB * 16),
            dc_zero: vec![Bit::NEW; DC_CTX],
            dc_sign: vec![Bit::NEW; DC_CTX * 3],
            dc: NumModel::new(DC_CTX),
        }
    }
}

#[inline]
fn sgn3(v: i64) -> usize {
    match v {
        0 => 0,
        x if x > 0 => 1,
        _ => 2,
    }
}

/// Boundary weights: neighbour side and current side of a block edge.
struct Edges {
    nb: [i64; 8],
    cb: [i64; 8],
}

impl Edges {
    fn new() -> Self {
        let mut nb = [0i64; 8];
        let mut cb = [0i64; 8];
        for u in 0..8 {
            // Extrapolate each side half a pixel to the shared boundary.
            nb[u] = A7[u] + (A7[u] - A6[u]) / 2;
            cb[u] = A0[u] - (A1[u] - A0[u]) / 2;
        }
        Self { nb, cb }
    }
}

/// Code a block-edge count (`0..=7`) with a 3-bit tree.
#[inline]
fn code_count3<C: Coder>(c: &mut C, bits: &mut [Bit], want: usize) -> usize {
    let mut node = 1usize;
    for b in (0..3).rev() {
        let got = c.bit(&mut bits[node], ((want >> b) & 1) as u32);
        node = (node << 1) | got as usize;
    }
    node - 8
}

/// Run the model over the grid. When `C` is the encoder, `grid` holds the
/// input; when it is the decoder, `grid` is filled in place.
fn run_model<C: Coder>(
    c: &mut C,
    grid: &mut [i16],
    bw: usize,
    bh: usize,
    quant: &[u16; 64],
) -> Result<(), IsaError> {
    let mut m = Model::new();
    let ed = Edges::new();
    let inner = interior_order();
    let q: [i64; 64] = core::array::from_fn(|i| quant[i].max(1) as i64);
    let mut nzi = vec![0u8; bw * bh];
    let mut nzt = vec![0u8; bw * bh];
    let mut nzl = vec![0u8; bw * bh];
    let g = |grid: &[i16], base: usize, r: usize, cc: usize| grid[base + zz(r, cc)] as i64;

    for by in 0..bh {
        for bx in 0..bw {
            let bi = by * bw + bx;
            let base = bi * 64;
            let has_n = by > 0;
            let has_w = bx > 0;
            let nb = if has_n { (bi - bw) * 64 } else { 0 };
            let wb = if has_w { (bi - 1) * 64 } else { 0 };
            let nwb = if has_n && has_w { (bi - bw - 1) * 64 } else { 0 };

            // 1. Interior non-zero count.
            let actual = inner.iter().filter(|&&k| grid[base + k as usize] != 0).count();
            let pred_nz = match (has_n, has_w) {
                (true, true) => (nzi[bi - bw] as usize + nzi[bi - 1] as usize + 1) / 2,
                (true, false) => nzi[bi - bw] as usize,
                (false, true) => nzi[bi - 1] as usize,
                (false, false) => 0,
            };
            let nctx = nz_bucket(pred_nz) * 64;
            let mut node = 1usize;
            for b in (0..6).rev() {
                let got = c.bit(&mut m.nz_int[nctx + node], ((actual >> b) & 1) as u32);
                node = (node << 1) | got as usize;
            }
            let nz = node - 64;
            if nz > 49 {
                return Err(IsaError::CorruptStream("DctAdaptive interior count > 49"));
            }
            nzi[bi] = nz as u8;

            // 2. Interior coefficients in zigzag order.
            let mut left = nz;
            for (idx, &kk) in inner.iter().enumerate() {
                let k = kk as usize;
                if left == 0 {
                    grid[base + k] = 0;
                    continue;
                }
                let a = if has_n { grid[nb + k].unsigned_abs() as u32 } else { 0 };
                let b = if has_w { grid[wb + k].unsigned_abs() as u32 } else { 0 };
                let d = if has_n && has_w { grid[nwb + k].unsigned_abs() as u32 } else { 0 };
                let pm = match (has_n, has_w) {
                    (true, true) => (2 * a + 2 * b + d + 2) / 5,
                    (true, false) => a,
                    (false, true) => b,
                    (false, false) => 0,
                };
                let mb = mag_bucket(pm);
                let v = grid[base + k];
                let nat = NAT2ZZ.iter().position(|&z| z as usize == k).unwrap_or(9);
                let (r0, c0) = (nat / 8, nat % 8);
                let mut ib = 0u32;
                if c0 >= 2 {
                    ib += grid[base + zz(r0, c0 - 1)].unsigned_abs() as u32;
                }
                if r0 >= 2 {
                    ib += grid[base + zz(r0 - 1, c0)].unsigned_abs() as u32;
                }
                let ibb = (ib as usize).min(2);
                let nonzero = if left == 49 - idx {
                    1
                } else {
                    let zi = ((idx * NZ_BUCKETS + nz_bucket(left)) * MAG_BUCKETS + mb) * 3 + ibb;
                    c.bit(&mut m.zero[zi], (v != 0) as u32)
                };
                if nonzero == 0 {
                    grid[base + k] = 0;
                    continue;
                }
                left -= 1;
                let ibm = match ib {
                    0 => 0,
                    1..=2 => 1,
                    3..=6 => 2,
                    _ => 3,
                };
                let mag = m.ac.code_mag(c, (kgroup(k) * MAG_BUCKETS + mb) * 4 + ibm, v.unsigned_abs() as u32)?;
                let sn = if has_n { sgn3(grid[nb + k] as i64) } else { 0 };
                let sw = if has_w { sgn3(grid[wb + k] as i64) } else { 0 };
                let neg = c.bit(&mut m.sign[(k - 1) * 9 + sn * 3 + sw], (v < 0) as u32);
                let val = if neg == 1 { -(mag as i32) } else { mag as i32 };
                grid[base + k] = i16::try_from(val)
                    .map_err(|_| IsaError::CorruptStream("DctAdaptive AC out of range"))?;
            }
            if left > 0 {
                return Err(IsaError::CorruptStream("DctAdaptive interior count overrun"));
            }

            // 3. Edges: top row (row 0, predicted from N) then left column
            //    (col 0, predicted from W).
            for e in 0..2usize {
                let avail = if e == 0 { has_n } else { has_w };
                let other = if e == 0 { nb } else { wb };
                let pos_zz = |i: usize| if e == 0 { zz(0, i) } else { zz(i, 0) };
                let actual = (1..8).filter(|&i| grid[base + pos_zz(i)] != 0).count();
                let neigh_cnt = if avail {
                    if e == 0 { nzt[bi - bw] as usize } else { nzl[bi - 1] as usize }
                } else {
                    8
                };
                let tb = ((e * NZ_BUCKETS + nz_bucket(nz)) * 9 + neigh_cnt) * 8;
                let cnt = code_count3(c, &mut m.nz_edge[tb..tb + 8], actual);
                if e == 0 {
                    nzt[bi] = cnt as u8;
                } else {
                    nzl[bi] = cnt as u8;
                }
                let mut left = cnt;
                for i in 1..8 {
                    let k = pos_zz(i);
                    if left == 0 {
                        grid[base + k] = 0;
                        continue;
                    }
                    let (pred, pb) = if avail {
                        let mut sum = 0i64;
                        for j in 0..8 {
                            let (rn, cn) = if e == 0 { (j, i) } else { (i, j) };
                            sum += g(grid, other, rn, cn) * q[zz(rn, cn)] * ed.nb[j];
                            if j >= 1 {
                                sum -= g(grid, base, rn, cn) * q[zz(rn, cn)] * ed.cb[j];
                            }
                        }
                        let p = div_round(sum, ed.cb[0] * q[k]);
                        (p, pred_bucket(p.unsigned_abs()))
                    } else {
                        (0, PB - 1)
                    };
                    let v = grid[base + k];
                    let nonzero = if left == 8 - i {
                        1
                    } else {
                        let zi = ((e * 7 + (i - 1)) * 7 + (left - 1)) * PB + pb;
                        c.bit(&mut m.ezero[zi], (v != 0) as u32)
                    };
                    if nonzero == 0 {
                        grid[base + k] = 0;
                        continue;
                    }
                    left -= 1;
                    let ctx = (e * 7 + (i - 1)) * PB + pb;
                    let om = if avail { grid[other + k].unsigned_abs() } else { 0 };
                    let omb = match om { 0 => 0, 1..=2 => 1, 3..=8 => 2, _ => 3 };
                    let (ia, ip) = if e == 0 { (zz(1, i), zz(0, i - 1)) } else { (zz(i, 1), zz(i - 1, 0)) };
                    let mut ib = grid[base + ia].unsigned_abs() as u32;
                    if i >= 2 {
                        ib += grid[base + ip].unsigned_abs() as u32;
                    }
                    let ibm = match ib { 0 => 0, 1..=2 => 1, 3..=8 => 2, _ => 3 };
                    let mag = m.edge.code_mag(c, (ctx * 4 + omb) * 4 + ibm, v.unsigned_abs() as u32)?;
                    let neg = c.bit(&mut m.esign[ctx * 3 + sgn3(pred)], (v < 0) as u32);
                    let val = if neg == 1 { -(mag as i32) } else { mag as i32 };
                    grid[base + k] = i16::try_from(val)
                        .map_err(|_| IsaError::CorruptStream("DctAdaptive edge out of range"))?;
                }
                if left > 0 {
                    return Err(IsaError::CorruptStream("DctAdaptive edge count overrun"));
                }
            }

            // 4. DC from both edges.
            let dc_from = |grid: &[i16], e: usize| -> i64 {
                let other = if e == 0 { nb } else { wb };
                let mut sum = 0i64;
                for j in 0..8 {
                    let (r, cc) = if e == 0 { (j, 0) } else { (0, j) };
                    sum += g(grid, other, r, cc) * q[zz(r, cc)] * ed.nb[j];
                    if j >= 1 {
                        sum -= g(grid, base, r, cc) * q[zz(r, cc)] * ed.cb[j];
                    }
                }
                div_round(sum, ed.cb[0] * q[0])
            };
            let (pred, dctx) = match (has_n, has_w) {
                (true, true) => {
                    let pn = dc_from(grid, 0);
                    let pw = dc_from(grid, 1);
                    let d = (pn - pw).unsigned_abs();
                    let ctx = match d {
                        0..=1 => 0,
                        2..=3 => 1,
                        4..=8 => 2,
                        9..=20 => 3,
                        _ => 4,
                    };
                    ((pn + pw) / 2, ctx)
                }
                (true, false) => (dc_from(grid, 0), 5),
                (false, true) => (dc_from(grid, 1), 5),
                (false, false) => (0, 5),
            };
            let pred = pred.clamp(-32768, 32767) as i32;
            let r = (grid[base] as i32 - pred) as i16 as i32;
            let nonzero = c.bit(&mut m.dc_zero[dctx], (r != 0) as u32);
            let res = if nonzero == 0 {
                0
            } else {
                let mag = m.dc.code_mag(c, dctx, r.unsigned_abs())? as i32;
                let neg = c.bit(&mut m.dc_sign[dctx * 3], (r < 0) as u32);
                if neg == 1 {
                    -mag
                } else {
                    mag
                }
            };
            if res.unsigned_abs() > 32768 {
                return Err(IsaError::CorruptStream("DctAdaptive DC residual out of range"));
            }
            grid[base] = (pred + res) as i16;
        }
    }
    Ok(())
}

/// Encode a `blocks_w x blocks_h` grid (`128 * blocks` LE bytes). Returns
/// `None` when the grid has a value outside the coder's range or a bad size.
pub fn dct_adaptive_encode(
    grid_le: &[u8],
    blocks_w: usize,
    blocks_h: usize,
    quant: &[u16; 64],
) -> Option<Vec<u8>> {
    let blocks = blocks_w.checked_mul(blocks_h)?;
    if blocks == 0 || grid_le.len() != blocks.checked_mul(128)? {
        return None;
    }
    let mut grid: Vec<i16> = grid_le
        .chunks_exact(2)
        .map(|p| i16::from_le_bytes([p[0], p[1]]))
        .collect();
    let mut enc = Encoder::new();
    let check = grid.clone();
    run_model(&mut enc, &mut grid, blocks_w, blocks_h, quant).ok()?;
    if grid != check {
        return None;
    }
    let mut out = Vec::with_capacity(enc.out.len() + 16);
    out.push(FORMAT_V1);
    out.extend_from_slice(&enc.finish());
    Some(out)
}

/// Decode a stream produced by [`dct_adaptive_encode`].
pub fn dct_adaptive_decode(
    coded: &[u8],
    blocks_w: usize,
    blocks_h: usize,
    quant: &[u16; 64],
    expected_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let blocks = blocks_w
        .checked_mul(blocks_h)
        .ok_or(IsaError::CorruptStream("DctAdaptive block dims overflow"))?;
    if blocks == 0 || Some(expected_len) != blocks.checked_mul(128) {
        return Err(IsaError::CorruptStream("DctAdaptive expected_len != blocks * 128"));
    }
    match coded.first() {
        Some(&FORMAT_V1) => {}
        _ => return Err(IsaError::CorruptStream("DctAdaptive unknown stream version")),
    }
    let mut dec = Decoder::new(&coded[1..]);
    let mut grid = vec![0i16; blocks * 64];
    run_model(&mut dec, &mut grid, blocks_w, blocks_h, quant)?;
    if dec.overrun() > 4 {
        return Err(IsaError::UnexpectedEof);
    }
    let mut out = vec![0u8; expected_len];
    for (slot, &v) in out.chunks_exact_mut(2).zip(grid.iter()) {
        slot.copy_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: [u16; 64] = {
        let mut q = [0u16; 64];
        let mut i = 0;
        while i < 64 {
            q[i] = 2 + (i as u16) * 3 / 2;
            i += 1;
        }
        q
    };

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    fn synth_grid(bw: usize, bh: usize, seed: u64, spikes: bool) -> Vec<u8> {
        let mut s = seed;
        let mut g = vec![0i16; bw * bh * 64];
        for b in 0..bw * bh {
            g[b * 64] = (lcg(&mut s) % 400) as i16 - 200;
            for k in 1..64 {
                let r = lcg(&mut s) % 1000;
                if r < 300 / (k as u32) + 5 {
                    let mag = 1 + (lcg(&mut s) % (40 / (k as u32 / 4 + 1) + 1)) as i16;
                    g[b * 64 + k] = if lcg(&mut s) & 1 == 0 { mag } else { -mag };
                }
            }
            if spikes && b % 7 == 3 {
                g[b * 64 + 5] = 32767;
                g[b * 64 + 63] = -32767;
                g[b * 64] = if b % 2 == 0 { 32767 } else { -32768 };
                g[b * 64 + 9] = -32768;
            }
        }
        g.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn roundtrip_shapes_and_extremes() {
        for &(bw, bh, spikes) in &[(1, 1, false), (1, 9, true), (13, 1, true), (17, 11, false), (16, 12, true)] {
            for seed in 0..3u64 {
                let g = synth_grid(bw, bh, seed * 31 + bw as u64, spikes);
                let coded = dct_adaptive_encode(&g, bw, bh, &Q).expect("encode");
                let back = dct_adaptive_decode(&coded, bw, bh, &Q, g.len()).expect("decode");
                assert_eq!(back, g, "bw={bw} bh={bh} seed={seed}");
            }
        }
    }

    #[test]
    fn all_zero_and_full_blocks() {
        let bw = 5;
        let bh = 4;
        let zeros = vec![0u8; bw * bh * 128];
        let c = dct_adaptive_encode(&zeros, bw, bh, &Q).unwrap();
        assert!(c.len() < 16);
        assert_eq!(dct_adaptive_decode(&c, bw, bh, &Q, zeros.len()).unwrap(), zeros);
        let full: Vec<u8> = (0..bw * bh * 64)
            .flat_map(|i| (((i % 7) as i16) - 3 + if i % 7 == 3 { 1 } else { 0 }).to_le_bytes())
            .collect();
        let c = dct_adaptive_encode(&full, bw, bh, &Q).unwrap();
        assert_eq!(dct_adaptive_decode(&c, bw, bh, &Q, full.len()).unwrap(), full);
    }

    #[test]
    fn i16_extremes_roundtrip_and_bad_sizes_fail() {
        let mut g = vec![0u8; 128];
        g[0..2].copy_from_slice(&i16::MIN.to_le_bytes());
        g[2..4].copy_from_slice(&i16::MIN.to_le_bytes());
        g[126..128].copy_from_slice(&i16::MAX.to_le_bytes());
        let c = dct_adaptive_encode(&g, 1, 1, &Q).unwrap();
        assert_eq!(dct_adaptive_decode(&c, 1, 1, &Q, 128).unwrap(), g);
        assert!(dct_adaptive_encode(&g, 2, 1, &Q).is_none());
        assert!(dct_adaptive_decode(&[1, 0, 0], 1, 1, &Q, 64).is_err());
        assert!(dct_adaptive_decode(&[9, 0, 0], 1, 1, &Q, 128).is_err());
        assert!(dct_adaptive_decode(&[], 1, 1, &Q, 128).is_err());
    }

    #[test]
    fn hostile_streams_never_panic() {
        let g = synth_grid(9, 7, 77, true);
        let coded = dct_adaptive_encode(&g, 9, 7, &Q).unwrap();
        let mut s = 5u64;
        for _ in 0..400 {
            let mut f = coded.clone();
            let i = 1 + (lcg(&mut s) as usize) % (f.len() - 1);
            f[i] ^= 1 << (lcg(&mut s) % 8);
            let _ = dct_adaptive_decode(&f, 9, 7, &Q, g.len());
            let cut = (lcg(&mut s) as usize) % f.len();
            let _ = dct_adaptive_decode(&f[..cut], 9, 7, &Q, g.len());
        }
        for len in 0..64 {
            let junk: Vec<u8> = (0..len).map(|i| (i * 37 + 1) as u8).collect();
            let mut j = vec![1u8];
            j.extend_from_slice(&junk);
            let _ = dct_adaptive_decode(&j, 9, 7, &Q, g.len());
        }
    }
}
