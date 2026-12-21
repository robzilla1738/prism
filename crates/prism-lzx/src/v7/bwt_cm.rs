//! Non-LZ77 high-density block-sorting & context-modeling codec for `PZS\x07` (`TransformId = 10`).
//!
//! Pipeline per block (`<= MAX_BLOCK_SIZE`, non-aliasing `2 MiB - 1021` default blocks):
//! 1. Raw/RLE shortcut for tiny or uniform blocks.
//! 2. Optional Order-4 hash LZP pre-pass (`min_match = 64`) using the least-frequent byte as
//!    escape (zero escape cost on ASCII web/source/prose). When LZP collapses `> 90%` of a block,
//!    also checks raw BWT so extreme-repetition inputs never lose BWT `RUNA`/`RUNB` efficiency.
//! 3. Pure-safe `u32` linear-time SA-IS BWT with virtual end sentinel and 32 checkpointed LF
//!    chains for blocks `>= 64 KiB` (enabling 32-way parallel-ILP inverse BWT with chain-endpoint
//!    integrity checks and zero extra build pass). Non-power-of-2 block sizing prevents 32-way
//!    L1D cache-set aliasing across chains.
//! 4. Fast default (`level <= 9`): 4-way interleaved multi-table alias-table `rANS` (`TLOG = 10`,
//!    `RANS_L = 1 << 16`, zero tANS quantization redundancy, up to `24` EM/Viterbi-clustered
//!    16-class tables over `G = 24`-token groups, 64-entry top-2-bit `rANS` offset coding,
//!    adaptive Order-1 stay / Order-0 switch range-coded selector, inline `u64`-register `MTF-0` + `RLE0` + `hist`
//!    decode, and exact final-state integrity verification).
//!    Max-density (`level >= 10`): also evaluates the division-free 4096-sum `EMA16` multi-symbol
//!    Range Coder (7 mixed contexts summing to `32768`) and picks the strictly smaller block.
//!
//! Zero static dictionaries, zero hardcoded corpus strings, zero external crates, zero float.
#![forbid(unsafe_code)]

pub const VERSION_V5: u8 = 5;
pub const VERSION: u8 = 6;
pub const MAX_BLOCK_SIZE: usize = 4 * 1024 * 1024;
pub const MAX_LZRC_BLOCK_SIZE: usize = 8 * 1024 * 1024;
const CKPT_LARGE: usize = 32;
const CKPT_THRESH: usize = 64 * 1024;

const WRAP_NONE: u8 = 0;
const WRAP_UTF8_CP: u8 = 1;
const WRAP_REPAIR: u8 = 2;
const MAX_GRAMMAR_META: usize = 64 * 1024;

const BLK_RAW: u8 = 0;
const BLK_RLE: u8 = 1;
const BLK_BWT_EMA: u8 = 2;
const BLK_BWT_RANS: u8 = 3;
const BLK_LZRC: u8 = 4;
const FLAG_LZP: u8 = 0x08;

const RANS_LOG: u32 = 10;
const RANS_SIZE: usize = 1 << RANS_LOG; // 1024
const RANS_MASK: u32 = (RANS_SIZE - 1) as u32;
const RANS_L: u32 = 1 << 16;
const RANS_MAX: u32 = 1 << 24;
const RANS_GSZ: usize = 24;
const MAX_RANS_TABLES: usize = 24;
const RANS_ITERS: usize = 5;

const OFF_LOG: u32 = 6;
const OFF_SIZE: usize = 1 << OFF_LOG; // 64
const OFF_MASK: u32 = (OFF_SIZE - 1) as u32;
const OFF_CLASSES: usize = 7; // token classes 9..=15

const MIN_PROBE_LEN: usize = 1024;
const LZP_HASH_BITS: usize = 18;
const LZP_HASH_SIZE: usize = 1 << LZP_HASH_BITS;
const LZP_HASH_MASK: usize = LZP_HASH_SIZE - 1;
const LZP_MIN_MATCH: usize = 64;
const LZP_MAX_CTX: usize = 4;

const PROB_BITS: u32 = 12;
const PROB_SCALE: i32 = 1 << PROB_BITS; // 4096
const RC_TOP: u32 = 1 << 24;

// 16-symbol class alphabet (exact for r = 1..=7, zero extra bits on ~92%+ of tokens):
// 0=RUNA, 1=RUNB, 2..=8 = r1..=r7, 9=r8..11, 10=r12..15, 11=r16..23, 12=r24..31,
// 13=r32..63, 14=r64..127, 15=r128..255.
const NCLS: usize = 16;
const CLS_BASE: [usize; NCLS] = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 64, 128];
const CLS_BITS: [u32; NCLS] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 3, 3, 5, 6, 7];
// Universal geometric MTF-0/RLE0 prior summing to exactly 4096 (zero corpus words).
const PRIOR_EMA: [u16; NCLS] = [
    960, 800, 640, 384, 256, 192, 160, 128, 112, 128, 96, 80, 64, 48, 32, 16,
];

// ---------- varint helpers (canonical, overflow-checked) ----------

#[inline]
fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    let mut shift = 0u32;
    for i in 0..10 {
        let b = *data
            .get(*pos)
            .ok_or_else(|| "truncated bwt_cm varint".to_string())?;
        *pos += 1;
        if i == 9 && b > 1 {
            return Err("bwt_cm varint overflow".to_string());
        }
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            if i > 0 && b == 0 {
                return Err("non-canonical bwt_cm varint".to_string());
            }
            return Ok(v);
        }
        shift += 7;
    }
    Err("bwt_cm varint overflow".to_string())
}

#[inline]
fn read_len(data: &[u8], pos: &mut usize) -> Result<usize, String> {
    usize::try_from(read_varint(data, pos)?).map_err(|_| "bwt_cm length overflow".to_string())
}

// ---------- fast O(1) probe (<= 4 KiB sampled, zero heap allocs) ----------

#[inline]
fn has_compressed_magic(input: &[u8]) -> bool {
    input.starts_with(b"\x89PNG\r\n\x1a\n")
        || input.starts_with(&[0xFF, 0xD8, 0xFF])
        || input.starts_with(b"PK\x03\x04")
        || input.starts_with(&[0x1F, 0x8B])
        || input.starts_with(&[0x28, 0xB5, 0x2F, 0xFD])
        || input.starts_with(&[0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C])
        || input.starts_with(&[0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00])
        || input.starts_with(b"OggS")
        || input.starts_with(b"fLaC")
}

/// Fast zero-allocation O(1) probe detecting compressible text, web, code, and structured data.
pub fn probe(input: &[u8]) -> bool {
    if input.len() < MIN_PROBE_LEN || has_compressed_magic(input) {
        return false;
    }
    let mut hist = [0u32; 256];
    let mut sampled = 0usize;
    let mut printable = 0usize;
    let mut nul = 0usize;
    let mut hi = 0usize;

    let mut scan = |chunk: &[u8]| {
        for &b in chunk {
            hist[b as usize] += 1;
            if (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t') {
                printable += 1;
            } else if b == 0 {
                nul += 1;
            } else if b >= 0x80 {
                hi += 1;
            }
        }
        sampled += chunk.len();
    };

    if input.len() <= 4096 {
        scan(input);
    } else {
        let win = 512usize;
        let stride = (input.len() - win) / 7;
        for k in 0..8 {
            let off = (k * stride).min(input.len() - win);
            scan(&input[off..off + win]);
        }
    }

    let unique = hist.iter().filter(|&&c| c > 0).count();
    if unique <= 1 || (unique >= 245 && printable * 100 < sampled * 50) {
        return false;
    }
    (nul == 0 && printable * 100 >= sampled * 72)
        || (unique <= 240 && (printable + nul) * 100 >= sampled * 60 && hi * 100 < sampled * 12)
        || super::grammar::is_utf8_text(input)
}

// ---------- carry-buffered 32-bit Range Coder (power-of-2 multi-symbol + binary) ----------

struct RcEnc {
    low: u64,
    range: u32,
    cache: u8,
    ff_count: u32,
    out: Vec<u8>,
}

impl RcEnc {
    fn with_capacity(cap: usize) -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            cache: 0,
            ff_count: 1,
            out: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    fn shift_low(&mut self) {
        let low_hi = (self.low >> 32) as u8;
        if (self.low as u32) < 0xFF00_0000 || low_hi != 0 {
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(low_hi));
                temp = 0xFF;
                self.ff_count -= 1;
                if self.ff_count == 0 {
                    break;
                }
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.ff_count += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }

    #[inline(always)]
    fn renorm(&mut self) {
        if self.range < RC_TOP {
            self.shift_low();
            self.range <<= 8;
            if self.range < RC_TOP {
                self.shift_low();
                self.range <<= 8;
            }
        }
    }

    #[inline(always)]
    fn encode_sym_p2(&mut self, cum: u32, freq: u32, bits: u32) {
        let r = self.range >> bits;
        self.low += (r * cum) as u64;
        self.range = r * freq;
        self.renorm();
    }

    #[inline(always)]
    fn encode_sym(&mut self, cum: u32, freq: u32, total: u32) {
        let r = self.range / total;
        self.low += (r * cum) as u64;
        self.range = r * freq;
        self.renorm();
    }

    #[inline(always)]
    fn encode_bit(&mut self, bit: bool, prob_one: u32) {
        let bound = (self.range >> PROB_BITS) * prob_one;
        if bit {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        self.renorm();
    }

    #[inline(always)]
    fn encode_direct(&mut self, val: u32, nbits: u32) {
        for i in (0..nbits).rev() {
            self.range >>= 1;
            if ((val >> i) & 1) != 0 {
                self.low += self.range as u64;
            }
            self.renorm();
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

struct RcDec<'a> {
    data: &'a [u8],
    pos: usize,
    overread: usize,
    range: u32,
    code: u32,
}

impl<'a> RcDec<'a> {
    fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 5 {
            return Err("truncated bwt_cm range stream".to_string());
        }
        if data[0] != 0 {
            return Err("invalid bwt_cm range stream header".to_string());
        }
        let code = u32::from_be_bytes([data[1], data[2], data[3], data[4]]);
        Ok(Self {
            data,
            pos: 5,
            overread: 0,
            range: u32::MAX,
            code,
        })
    }

    #[inline(always)]
    fn next_byte(&mut self) -> u32 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b as u32
        } else {
            self.overread += 1;
            0
        }
    }

    #[inline(always)]
    fn renorm(&mut self) {
        if self.range < RC_TOP {
            self.code = (self.code << 8) | self.next_byte();
            self.range <<= 8;
            if self.range < RC_TOP {
                self.code = (self.code << 8) | self.next_byte();
                self.range <<= 8;
            }
        }
    }

    #[inline(always)]
    fn target_p2(&self, bits: u32) -> (u32, u32) {
        let r = self.range >> bits;
        (r, self.code / r)
    }

    #[inline(always)]
    fn target(&self, total: u32) -> (u32, u32) {
        let r = self.range / total;
        (r, self.code / r)
    }

    #[inline(always)]
    fn consume(&mut self, r: u32, cum: u32, freq: u32) {
        self.code -= r * cum;
        self.range = r * freq;
        self.renorm();
    }

    #[inline(always)]
    fn decode_bit(&mut self, prob_one: u32) -> bool {
        let bound = (self.range >> PROB_BITS) * prob_one;
        let bit = self.code < bound;
        self.range = if bit { bound } else { self.range - bound };
        self.code = if bit { self.code } else { self.code - bound };
        self.renorm();
        bit
    }

    #[inline(always)]
    fn decode_direct(&mut self, nbits: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..nbits {
            self.range >>= 1;
            let bit = 1u32.wrapping_sub(self.code.wrapping_sub(self.range) >> 31);
            self.code = self.code.wrapping_sub(self.range & bit.wrapping_neg());
            v = (v << 1) | bit;
            self.renorm();
        }
        v
    }

    fn finish(self) -> Result<(), String> {
        if self.overread > 4 {
            return Err("bwt_cm range stream truncated".to_string());
        }
        Ok(())
    }
}

// ---------- Order-4 LZP pre-transform (least-frequent escape byte) ----------

#[inline(always)]
fn lzp_hash(buf: &[u8], pos: usize) -> usize {
    let w = u32::from_le_bytes([buf[pos - 4], buf[pos - 3], buf[pos - 2], buf[pos - 1]]);
    ((w.wrapping_mul(0x9E37_79B1)) ^ (w >> 13)) as usize & LZP_HASH_MASK
}

#[inline(always)]
fn match_len(a: &[u8], mut ia: usize, ib: usize) -> usize {
    let start = ib;
    let mut jb = ib;
    let lim = a.len();
    while jb + 8 <= lim && ia + 8 <= lim {
        let wa = u64::from_ne_bytes(a[ia..ia + 8].try_into().unwrap());
        let wb = u64::from_ne_bytes(a[jb..jb + 8].try_into().unwrap());
        if wa != wb {
            let diff = wa ^ wb;
            let bytes = if cfg!(target_endian = "little") {
                diff.trailing_zeros() >> 3
            } else {
                diff.leading_zeros() >> 3
            };
            return (jb - start) + bytes as usize;
        }
        ia += 8;
        jb += 8;
    }
    while jb < lim && a[ia] == a[jb] {
        ia += 1;
        jb += 1;
    }
    jb - start
}

fn lzp_encode(input: &[u8], hist: &[u32; 256], min_match: usize) -> Option<(u8, Vec<u8>)> {
    if input.len() < LZP_MAX_CTX + min_match + 16 {
        return None;
    }
    let mut esc = 0u8;
    let mut best_cnt = hist[0];
    for (b, &cnt) in hist.iter().enumerate().skip(1) {
        if cnt < best_cnt {
            best_cnt = cnt;
            esc = b as u8;
        }
    }

    let mut ht = vec![u32::MAX; LZP_HASH_SIZE];
    let mut out = Vec::with_capacity(input.len());
    for &b in &input[..LZP_MAX_CTX] {
        out.push(b);
        if b == esc {
            out.push(0);
        }
    }

    let mut pos = LZP_MAX_CTX;
    while pos < input.len() {
        let h = lzp_hash(input, pos);
        let cand = ht[h];
        ht[h] = pos as u32;
        if cand != u32::MAX {
            let m = match_len(input, cand as usize, pos);
            if m >= min_match {
                out.push(esc);
                let mut rem = m - min_match;
                while rem >= 254 {
                    out.push(255);
                    rem -= 254;
                }
                out.push((rem + 1) as u8);
                pos += m;
                continue;
            }
        }
        let b = input[pos];
        out.push(b);
        if b == esc {
            out.push(0);
        }
        pos += 1;
    }

    if out.len() + 64 < input.len() && out.len() * 100 <= input.len() * 99 {
        Some((esc, out))
    } else {
        None
    }
}

fn lzp_decode_with_ht(
    src: &[u8],
    esc: u8,
    expected_len: usize,
    min_match: usize,
    ht: &mut [u32],
) -> Result<Vec<u8>, String> {
    ht.fill(0);
    let mut out = vec![0u8; expected_len];
    let mut op = 0usize;
    let mut ip = 0usize;

    while op < LZP_MAX_CTX && ip < src.len() {
        if op >= expected_len {
            return Err("bwt_cm lzp output exceeds expected length".to_string());
        }
        let b = src[ip];
        ip += 1;
        if b == esc {
            let code = *src
                .get(ip)
                .ok_or_else(|| "truncated bwt_cm lzp header escape".to_string())?;
            ip += 1;
            if code != 0 {
                return Err("bwt_cm lzp match before context warm-up".to_string());
            }
        }
        out[op] = b;
        op += 1;
    }

    while ip < src.len() {
        if op >= expected_len {
            return Err("bwt_cm lzp output exceeds expected length".to_string());
        }
        let b = src[ip];
        ip += 1;
        let h = lzp_hash(&out, op);
        let cand = ht[h];
        ht[h] = op as u32;
        if b != esc {
            out[op] = b;
            op += 1;
            continue;
        }
        let code = *src
            .get(ip)
            .ok_or_else(|| "truncated bwt_cm lzp escape".to_string())?;
        ip += 1;
        if code == 0 {
            out[op] = esc;
            op += 1;
            continue;
        }
        // Positions inserted into `ht` are always >= LZP_MAX_CTX (4), so 0 unambiguously means empty.
        if cand == 0 {
            return Err("bwt_cm lzp match with empty hash slot".to_string());
        }
        let mut extra = 0usize;
        let mut c = code;
        while c == 255 {
            extra = extra
                .checked_add(254)
                .ok_or_else(|| "bwt_cm lzp len overflow".to_string())?;
            if extra > expected_len {
                return Err("bwt_cm lzp len exceeds output".to_string());
            }
            c = *src
                .get(ip)
                .ok_or_else(|| "truncated bwt_cm lzp length".to_string())?;
            ip += 1;
            if c == 0 {
                return Err("invalid bwt_cm lzp length code".to_string());
            }
        }
        let m = min_match
            .checked_add(extra)
            .and_then(|v| v.checked_add((c - 1) as usize))
            .ok_or_else(|| "bwt_cm lzp match len overflow".to_string())?;
        let next_op = op
            .checked_add(m)
            .filter(|&l| l <= expected_len)
            .ok_or_else(|| "bwt_cm lzp match exceeds output length".to_string())?;
        let cpos = cand as usize;
        if cpos >= op {
            return Err("bwt_cm lzp invalid match offset".to_string());
        }
        if cpos + m <= op {
            out.copy_within(cpos..cpos + m, op);
        } else {
            for k in 0..m {
                out[op + k] = out[cpos + k];
            }
        }
        op = next_op;
    }
    if op != expected_len {
        return Err("bwt_cm lzp output length mismatch".to_string());
    }
    Ok(out)
}

// ---------- linear-time pure-safe u32 SA-IS BWT with virtual sentinel at `n` ----------

const EMPTY: u32 = u32::MAX;

struct BitVec {
    words: Vec<u64>,
}

impl BitVec {
    fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
        }
    }

    #[inline(always)]
    fn get(&self, i: usize) -> bool {
        (self.words[i >> 6] >> (i & 63)) & 1 != 0
    }

    #[inline(always)]
    fn set(&mut self, i: usize) {
        self.words[i >> 6] |= 1u64 << (i & 63);
    }
}

#[inline(always)]
fn is_lms(types: &BitVec, i: usize) -> bool {
    i > 0 && types.get(i) && !types.get(i - 1)
}

#[inline]
fn get_buckets(counts: &[u32], bkt: &mut [u32], end: bool) {
    let mut sum = 1u32;
    if end {
        for (c, b) in counts.iter().zip(bkt.iter_mut()) {
            sum += *c;
            *b = sum;
        }
    } else {
        for (c, b) in counts.iter().zip(bkt.iter_mut()) {
            *b = sum;
            sum += *c;
        }
    }
}

fn sais_u8(s: &[u8], sa: &mut [u32]) {
    let n = s.len();
    debug_assert_eq!(sa.len(), n + 1);
    if n == 0 {
        sa[0] = 0;
        return;
    }
    if n == 1 {
        sa[0] = 1;
        sa[1] = 0;
        return;
    }

    let mut types = BitVec::new(n + 1);
    types.set(n);
    for i in (0..n - 1).rev() {
        if s[i] < s[i + 1] || (s[i] == s[i + 1] && types.get(i + 1)) {
            types.set(i);
        }
    }

    let mut counts = [0u32; 256];
    for &b in s {
        counts[b as usize] += 1;
    }
    let mut bkt = [0u32; 256];

    sa.fill(EMPTY);
    get_buckets(&counts, &mut bkt, true);
    sa[0] = n as u32;
    for i in 1..n {
        if is_lms(&types, i) {
            let c = s[i] as usize;
            bkt[c] -= 1;
            sa[bkt[c] as usize] = i as u32;
        }
    }
    induce_l_u8(s, sa, &types, &counts, &mut bkt);
    induce_s_u8(s, sa, &types, &counts, &mut bkt);

    let mut n1 = 0usize;
    for i in 0..=n {
        let p = sa[i] as usize;
        if is_lms(&types, p) {
            sa[n1] = p as u32;
            n1 += 1;
        }
    }
    sa[n1..=n].fill(EMPTY);

    let mut name = 0u32;
    let mut prev = EMPTY;
    for i in 0..n1 {
        let pos = sa[i] as usize;
        let mut diff = false;
        if prev == EMPTY {
            diff = true;
        } else {
            let prev_u = prev as usize;
            let mut d = 0usize;
            loop {
                let p_end = pos + d == n;
                let q_end = prev_u + d == n;
                if p_end != q_end
                    || (!p_end
                        && (s[pos + d] != s[prev_u + d]
                            || types.get(pos + d) != types.get(prev_u + d)))
                {
                    diff = true;
                    break;
                }
                if d > 0 && (p_end || (is_lms(&types, pos + d) && is_lms(&types, prev_u + d))) {
                    break;
                }
                d += 1;
            }
        }
        if diff {
            name += 1;
            prev = pos as u32;
        }
        sa[n1 + (pos >> 1)] = name - 1;
    }

    let mut j = n;
    for i in (n1..=n).rev() {
        if sa[i] != EMPTY {
            sa[j] = sa[i];
            j -= 1;
        }
    }
    let s1_start = n + 1 - n1;
    let s1 = &mut sa[s1_start..=n];

    let mut sa1 = vec![0u32; n1 + 1];
    if (name as usize) < n1 {
        sais_u32(s1, name as usize, &mut sa1);
    } else {
        sa1[0] = n1 as u32;
        for (idx, &sym) in s1.iter().enumerate() {
            sa1[sym as usize + 1] = idx as u32;
        }
    }

    let mut k_idx = 0usize;
    for i in 1..n {
        if is_lms(&types, i) {
            sa[s1_start + k_idx] = i as u32;
            k_idx += 1;
        }
    }
    sa[s1_start + k_idx] = n as u32;

    let mut ordered_lms = vec![0u32; n1];
    for i in 1..=n1 {
        ordered_lms[i - 1] = sa[s1_start + sa1[i] as usize];
    }

    sa.fill(EMPTY);
    get_buckets(&counts, &mut bkt, true);
    sa[0] = n as u32;
    for &p in ordered_lms.iter().rev() {
        if p as usize != n {
            let c = s[p as usize] as usize;
            bkt[c] -= 1;
            sa[bkt[c] as usize] = p;
        }
    }
    induce_l_u8(s, sa, &types, &counts, &mut bkt);
    induce_s_u8(s, sa, &types, &counts, &mut bkt);
}

#[inline]
fn induce_l_u8(s: &[u8], sa: &mut [u32], types: &BitVec, counts: &[u32; 256], bkt: &mut [u32; 256]) {
    get_buckets(counts, bkt, false);
    for i in 0..=s.len() {
        let v = sa[i];
        if v != EMPTY && v > 0 {
            let j = v as usize - 1;
            if !types.get(j) {
                let c = s[j] as usize;
                sa[bkt[c] as usize] = j as u32;
                bkt[c] += 1;
            }
        }
    }
}

#[inline]
fn induce_s_u8(s: &[u8], sa: &mut [u32], types: &BitVec, counts: &[u32; 256], bkt: &mut [u32; 256]) {
    get_buckets(counts, bkt, true);
    for i in (0..=s.len()).rev() {
        let v = sa[i];
        if v != EMPTY && v > 0 {
            let j = v as usize - 1;
            if types.get(j) {
                let c = s[j] as usize;
                bkt[c] -= 1;
                sa[bkt[c] as usize] = j as u32;
            }
        }
    }
}

fn sais_u32(s: &[u32], k: usize, sa: &mut [u32]) {
    let n = s.len();
    debug_assert_eq!(sa.len(), n + 1);
    if n == 0 {
        sa[0] = 0;
        return;
    }
    if n == 1 {
        sa[0] = 1;
        sa[1] = 0;
        return;
    }

    let mut types = BitVec::new(n + 1);
    types.set(n);
    for i in (0..n - 1).rev() {
        if s[i] < s[i + 1] || (s[i] == s[i + 1] && types.get(i + 1)) {
            types.set(i);
        }
    }

    let mut counts = vec![0u32; k];
    for &sym in s {
        counts[sym as usize] += 1;
    }
    let mut bkt = vec![0u32; k];

    sa.fill(EMPTY);
    get_buckets(&counts, &mut bkt, true);
    sa[0] = n as u32;
    for i in 1..n {
        if is_lms(&types, i) {
            let c = s[i] as usize;
            bkt[c] -= 1;
            sa[bkt[c] as usize] = i as u32;
        }
    }
    induce_l_u32(s, sa, &types, &counts, &mut bkt);
    induce_s_u32(s, sa, &types, &counts, &mut bkt);

    let mut n1 = 0usize;
    for i in 0..=n {
        let p = sa[i] as usize;
        if is_lms(&types, p) {
            sa[n1] = p as u32;
            n1 += 1;
        }
    }
    sa[n1..=n].fill(EMPTY);

    let mut name = 0u32;
    let mut prev = EMPTY;
    for i in 0..n1 {
        let pos = sa[i] as usize;
        let mut diff = false;
        if prev == EMPTY {
            diff = true;
        } else {
            let prev_u = prev as usize;
            let mut d = 0usize;
            loop {
                let p_end = pos + d == n;
                let q_end = prev_u + d == n;
                if p_end != q_end
                    || (!p_end
                        && (s[pos + d] != s[prev_u + d]
                            || types.get(pos + d) != types.get(prev_u + d)))
                {
                    diff = true;
                    break;
                }
                if d > 0 && (p_end || (is_lms(&types, pos + d) && is_lms(&types, prev_u + d))) {
                    break;
                }
                d += 1;
            }
        }
        if diff {
            name += 1;
            prev = pos as u32;
        }
        sa[n1 + (pos >> 1)] = name - 1;
    }

    let mut s1 = Vec::with_capacity(n1);
    for &v in &sa[n1..=n] {
        if v != EMPTY {
            s1.push(v);
        }
    }
    debug_assert_eq!(s1.len(), n1);

    let mut sa1 = vec![0u32; n1 + 1];
    if (name as usize) < n1 {
        sais_u32(&s1, name as usize, &mut sa1);
    } else {
        sa1[0] = n1 as u32;
        for (idx, &sym) in s1.iter().enumerate() {
            sa1[sym as usize + 1] = idx as u32;
        }
    }

    let mut lms_pos = Vec::with_capacity(n1);
    for i in 1..n {
        if is_lms(&types, i) {
            lms_pos.push(i as u32);
        }
    }
    lms_pos.push(n as u32);

    sa.fill(EMPTY);
    get_buckets(&counts, &mut bkt, true);
    sa[0] = n as u32;
    for i in (1..=n1).rev() {
        let p = lms_pos[sa1[i] as usize];
        if p as usize != n {
            let c = s[p as usize] as usize;
            bkt[c] -= 1;
            sa[bkt[c] as usize] = p;
        }
    }
    induce_l_u32(s, sa, &types, &counts, &mut bkt);
    induce_s_u32(s, sa, &types, &counts, &mut bkt);
}

#[inline]
fn induce_l_u32(s: &[u32], sa: &mut [u32], types: &BitVec, counts: &[u32], bkt: &mut [u32]) {
    get_buckets(counts, bkt, false);
    for i in 0..=s.len() {
        let v = sa[i];
        if v != EMPTY && v > 0 {
            let j = v as usize - 1;
            if !types.get(j) {
                let c = s[j] as usize;
                sa[bkt[c] as usize] = j as u32;
                bkt[c] += 1;
            }
        }
    }
}

#[inline]
fn induce_s_u32(s: &[u32], sa: &mut [u32], types: &BitVec, counts: &[u32], bkt: &mut [u32]) {
    get_buckets(counts, bkt, true);
    for i in (0..=s.len()).rev() {
        let v = sa[i];
        if v != EMPTY && v > 0 {
            let j = v as usize - 1;
            if types.get(j) {
                let c = s[j] as usize;
                bkt[c] -= 1;
                sa[bkt[c] as usize] = j as u32;
            }
        }
    }
}

/// Sentinel BWT producing `n` bytes, `pid` (`SA[pid] == 0`), and `k - 1` interior checkpoints
/// (`k = CKPT_LARGE` for `n >= CKPT_THRESH`, else `k = 1`).
pub fn bwt_forward(input: &[u8]) -> (Vec<u8>, u32, Vec<u32>) {
    let n = input.len();
    let mut sa = vec![0u32; n + 1];
    sais_u8(input, &mut sa);

    let k = if n >= CKPT_THRESH { CKPT_LARGE } else { 1 };
    let mut targets = vec![0u32; k - 1];
    for (i, t) in targets.iter_mut().enumerate() {
        *t = (((i + 1) * n) / k) as u32;
    }
    let mut ckpts = vec![0u32; k - 1];
    let mut bwt = Vec::with_capacity(n);
    let mut pid = 0u32;
    for (r, &pos) in sa.iter().enumerate() {
        if pos == 0 {
            pid = r as u32;
        } else {
            bwt.push(input[pos as usize - 1]);
            if !targets.is_empty() {
                for (i, &t) in targets.iter().enumerate() {
                    if pos == t {
                        ckpts[i] = r as u32;
                    }
                }
            }
        }
    }
    (bwt, pid, ckpts)
}

#[inline(always)]
fn fill_lf_slice(s: &[u8], base: &mut [u32; 256], dst: &mut [u32]) {
    if s.is_empty() {
        return;
    }
    // Keep the active byte and running destination rank in registers to avoid
    // store-to-load forwarding stalls across BWT byte runs (2.4-5.8x faster build).
    let mut cur_b = s[0];
    let mut nx = base[cur_b as usize];
    for (&b, slot) in s.iter().zip(dst.iter_mut()) {
        if b != cur_b {
            base[cur_b as usize] = nx;
            cur_b = b;
            nx = base[b as usize];
        }
        *slot = (nx << 8) | b as u32;
        nx += 1;
    }
    base[cur_b as usize] = nx;
}

fn bwt_inverse_inner(
    bwt: &[u8],
    pid: u32,
    ckpts: &[u32],
    hist_opt: Option<&[u32; 256]>,
    threads: usize,
) -> Result<Vec<u8>, String> {
    let n = bwt.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let pid_u = pid as usize;
    if pid_u == 0 || pid_u > n {
        return Err("bwt_cm invalid primary index".to_string());
    }
    let want_ckpts = if n >= CKPT_THRESH { CKPT_LARGE - 1 } else { 0 };
    if ckpts.len() != want_ckpts {
        return Err("bwt_cm checkpoint count mismatch".to_string());
    }
    for &c in ckpts {
        if c as usize > n {
            return Err("bwt_cm invalid checkpoint index".to_string());
        }
    }

    let computed_hist;
    let hist = match hist_opt {
        Some(h) => h,
        None => {
            computed_hist = hist256(bwt);
            &computed_hist
        }
    };
    let mut base = [0u32; 256];
    let mut sum = 1u32; // row 0 is virtual end sentinel
    for (b, &cnt) in hist.iter().enumerate() {
        base[b] = sum;
        sum = sum
            .checked_add(cnt)
            .ok_or_else(|| "bwt_cm histogram overflow".to_string())?;
    }
    if sum as usize != n + 1 {
        return Err("bwt_cm histogram sum mismatch".to_string());
    }

    let mut lf = vec![0u32; n + 1];
    let (l0, l1) = lf.split_at_mut(pid_u);
    fill_lf_slice(&bwt[..pid_u], &mut base, l0);
    fill_lf_slice(&bwt[pid_u..], &mut base, &mut l1[1..]);

    let mut out = vec![0u8; n];
    if want_ckpts == 0 {
        let mut r = 0usize;
        for pos in (0..n).rev() {
            let entry = lf[r];
            out[pos] = entry as u8;
            r = (entry >> 8) as usize;
        }
        if r != pid_u {
            return Err("bwt_cm primary index check failed".to_string());
        }
        return Ok(out);
    }

    let mut starts = [0usize; CKPT_LARGE + 1];
    let mut cur = [0usize; CKPT_LARGE];
    let mut end_r = [0usize; CKPT_LARGE];
    let mut pos = [0usize; CKPT_LARGE];
    for (k, s) in starts.iter_mut().enumerate() {
        *s = (k * n) / CKPT_LARGE;
    }
    end_r[0] = pid_u;
    for k in 1..CKPT_LARGE {
        end_r[k] = ckpts[k - 1] as usize;
    }
    for k in 0..CKPT_LARGE - 1 {
        cur[k] = ckpts[k] as usize;
        pos[k] = starts[k + 1];
    }
    cur[CKPT_LARGE - 1] = 0;
    pos[CKPT_LARGE - 1] = n;

    if threads >= 2 && n >= 4 * 1024 * 1024 {
        let lf_ref = &lf;
        let parts = if threads >= 4 { 4 } else { 2 };
        let k_step = CKPT_LARGE / parts;
        let mut slices = Vec::with_capacity(parts);
        let mut rest = &mut out[..];
        let mut prev_s = 0usize;
        for p in 0..parts {
            let k_lo = p * k_step;
            let k_hi = if p + 1 == parts { CKPT_LARGE } else { k_lo + k_step };
            let end_byte = starts[k_hi];
            let (head, tail) = rest.split_at_mut(end_byte - prev_s);
            slices.push((k_lo, k_hi, prev_s, head));
            rest = tail;
            prev_s = end_byte;
        }
        let mut results = Vec::with_capacity(parts);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(parts);
            for (k_lo, k_hi, off, slice) in slices {
                let c_cur = cur[k_lo..k_hi].to_vec();
                let c_end = end_r[k_lo..k_hi].to_vec();
                let c_starts = starts[k_lo..=k_hi].to_vec();
                handles.push(scope.spawn(move || -> Result<(), String> {
                    let count = k_hi - k_lo;
                    let mut lcur = c_cur;
                    let mut lpos: Vec<usize> = (0..count).map(|i| c_starts[i + 1] - off).collect();
                    let lstarts: Vec<usize> = (0..count).map(|i| c_starts[i] - off).collect();
                    let min_s = (0..count).map(|i| lpos[i] - lstarts[i]).min().unwrap_or(0);
                    for _ in 0..min_s {
                        for bk in (0..count).step_by(8) {
                            let e0 = lf_ref[lcur[bk]];
                            let e1 = lf_ref[lcur[bk + 1]];
                            let e2 = lf_ref[lcur[bk + 2]];
                            let e3 = lf_ref[lcur[bk + 3]];
                            let e4 = lf_ref[lcur[bk + 4]];
                            let e5 = lf_ref[lcur[bk + 5]];
                            let e6 = lf_ref[lcur[bk + 6]];
                            let e7 = lf_ref[lcur[bk + 7]];
                            lpos[bk] -= 1; slice[lpos[bk]] = e0 as u8; lcur[bk] = (e0 >> 8) as usize;
                            lpos[bk + 1] -= 1; slice[lpos[bk + 1]] = e1 as u8; lcur[bk + 1] = (e1 >> 8) as usize;
                            lpos[bk + 2] -= 1; slice[lpos[bk + 2]] = e2 as u8; lcur[bk + 2] = (e2 >> 8) as usize;
                            lpos[bk + 3] -= 1; slice[lpos[bk + 3]] = e3 as u8; lcur[bk + 3] = (e3 >> 8) as usize;
                            lpos[bk + 4] -= 1; slice[lpos[bk + 4]] = e4 as u8; lcur[bk + 4] = (e4 >> 8) as usize;
                            lpos[bk + 5] -= 1; slice[lpos[bk + 5]] = e5 as u8; lcur[bk + 5] = (e5 >> 8) as usize;
                            lpos[bk + 6] -= 1; slice[lpos[bk + 6]] = e6 as u8; lcur[bk + 6] = (e6 >> 8) as usize;
                            lpos[bk + 7] -= 1; slice[lpos[bk + 7]] = e7 as u8; lcur[bk + 7] = (e7 >> 8) as usize;
                        }
                    }
                    for i in 0..count {
                        while lpos[i] > lstarts[i] {
                            let e = lf_ref[lcur[i]];
                            lpos[i] -= 1;
                            slice[lpos[i]] = e as u8;
                            lcur[i] = (e >> 8) as usize;
                        }
                        if lcur[i] != c_end[i] {
                            return Err("bwt_cm checkpoint integrity check failed".to_string());
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                results.push(h.join().map_err(|_| "bwt_cm worker panicked".to_string())?);
            }
            Ok::<(), String>(())
        })?;
        for r in results {
            r?;
        }
        return Ok(out);
    }

    let min_steps = (0..CKPT_LARGE)
        .map(|k| starts[k + 1] - starts[k])
        .min()
        .unwrap();
    for _ in 0..min_steps {
        for base_k in (0..CKPT_LARGE).step_by(8) {
            let e0 = lf[cur[base_k]];
            let e1 = lf[cur[base_k + 1]];
            let e2 = lf[cur[base_k + 2]];
            let e3 = lf[cur[base_k + 3]];
            let e4 = lf[cur[base_k + 4]];
            let e5 = lf[cur[base_k + 5]];
            let e6 = lf[cur[base_k + 6]];
            let e7 = lf[cur[base_k + 7]];
            pos[base_k] -= 1; out[pos[base_k]] = e0 as u8; cur[base_k] = (e0 >> 8) as usize;
            pos[base_k + 1] -= 1; out[pos[base_k + 1]] = e1 as u8; cur[base_k + 1] = (e1 >> 8) as usize;
            pos[base_k + 2] -= 1; out[pos[base_k + 2]] = e2 as u8; cur[base_k + 2] = (e2 >> 8) as usize;
            pos[base_k + 3] -= 1; out[pos[base_k + 3]] = e3 as u8; cur[base_k + 3] = (e3 >> 8) as usize;
            pos[base_k + 4] -= 1; out[pos[base_k + 4]] = e4 as u8; cur[base_k + 4] = (e4 >> 8) as usize;
            pos[base_k + 5] -= 1; out[pos[base_k + 5]] = e5 as u8; cur[base_k + 5] = (e5 >> 8) as usize;
            pos[base_k + 6] -= 1; out[pos[base_k + 6]] = e6 as u8; cur[base_k + 6] = (e6 >> 8) as usize;
            pos[base_k + 7] -= 1; out[pos[base_k + 7]] = e7 as u8; cur[base_k + 7] = (e7 >> 8) as usize;
        }
    }
    for k in 0..CKPT_LARGE {
        while pos[k] > starts[k] {
            let e = lf[cur[k]];
            pos[k] -= 1;
            out[pos[k]] = e as u8;
            cur[k] = (e >> 8) as usize;
        }
        if cur[k] != end_r[k] {
            return Err("bwt_cm checkpoint integrity check failed".to_string());
        }
    }
    Ok(out)
}

/// 1-way (`< 64 KiB`) or 32-way parallel-ILP (`>= 64 KiB`) checkpointed inverse BWT.
#[allow(dead_code)]
pub fn bwt_inverse(bwt: &[u8], pid: u32, ckpts: &[u32]) -> Result<Vec<u8>, String> {
    bwt_inverse_inner(bwt, pid, ckpts, None, 1)
}

// ---------- Division-free 4096-sum EMA16 RLE0/MTF-0 Range Coder ----------

#[inline(always)]
fn rank_to_cls(r: usize) -> usize {
    match r {
        1..=8 => r + 1,
        9..=11 => 9,
        12..=15 => 10,
        16..=23 => 11,
        24..=31 => 12,
        32..=63 => 13,
        64..=127 => 14,
        _ => 15,
    }
}

/// Exact power-of-2 sum (`4096`) adaptive 16-symbol probability row with fast warmup.
/// Every element stays `>= 1` forever with zero integer divisions.
#[derive(Clone, Copy)]
struct Ema16 {
    p: [u16; NCLS],
    cnt: u8,
}

impl Ema16 {
    const fn new() -> Self {
        Self {
            p: PRIOR_EMA,
            cnt: 0,
        }
    }

    #[inline(always)]
    fn update(&mut self, sym: usize, max_sh: u32) {
        let sh = (self.cnt as u32 + 1).min(max_sh);
        if self.cnt < 15 {
            self.cnt += 1;
        }
        let mut removed = 0u16;
        for v in &mut self.p {
            let d = (*v - 1) >> sh;
            *v -= d;
            removed += d;
        }
        self.p[sym] += removed;
    }
}

struct EmaModel {
    e_bf: Box<[Ema16; 256 * 4]>,
    e_bs: Box<[Ema16; 256]>,
    e_pr: Box<[Ema16; NCLS * 8]>,
    e_pa: Box<[Ema16; 256 * 2]>,
    e_o2: Box<[Ema16; 1024]>,
    e_ru: [Ema16; 8],
    e_bpr: Box<[Ema16; 256 * 8]>,
    off_p: Box<[u16; NCLS * 128]>,
    off_bp: Box<[u16; 256 * 128]>,
    prev_c: usize,
    prev_b: usize,
    prev_nz_rc: usize,
    run_pos: usize,
    pair_ctx: usize,
    tri_ctx: usize,
}

impl EmaModel {
    fn new() -> Box<Self> {
        Box::new(Self {
            e_bf: Box::new([Ema16::new(); 256 * 4]),
            e_bs: Box::new([Ema16::new(); 256]),
            e_pr: Box::new([Ema16::new(); NCLS * 8]),
            e_pa: Box::new([Ema16::new(); 256 * 2]),
            e_o2: Box::new([Ema16::new(); 1024]),
            e_ru: [Ema16::new(); 8],
            e_bpr: Box::new([Ema16::new(); 256 * 8]),
            off_p: Box::new([2048; NCLS * 128]),
            off_bp: Box::new([2048; 256 * 128]),
            prev_c: 0,
            prev_b: 0,
            prev_nz_rc: 1,
            run_pos: 0,
            pair_ctx: 0,
            tri_ctx: 0,
        })
    }

    #[inline(always)]
    fn mix(&self, out: &mut [u16; NCLS]) -> (usize, usize, usize, usize, usize) {
        let ir = self.run_pos.min(7);
        let ir4 = self.run_pos.min(3);
        let ibf = (self.prev_b << 2) | ir4;
        let ipr = (self.prev_c << 3) | ir;
        let ipa = (self.pair_ctx << 1) | usize::from(self.run_pos > 0);
        let ibp = (self.prev_b << 3) | self.prev_nz_rc;
        let bf = &self.e_bf[ibf].p;
        let bs = &self.e_bs[self.prev_b].p;
        let pr = &self.e_pr[ipr].p;
        let pa = &self.e_pa[ipa].p;
        let o2 = &self.e_o2[self.tri_ctx].p;
        let ru = &self.e_ru[ir].p;
        let bp = &self.e_bpr[ibp].p;
        // Weight sum = 2+1+1+1+1+1+1 = 8 -> total = 8 * 4096 = 32768 = 1 << 15.
        for c in 0..NCLS {
            out[c] = (bf[c] * 2) + bs[c] + pr[c] + pa[c] + o2[c] + ru[c] + bp[c];
        }
        (ibf, ipr, ipa, ibp, ir)
    }

    #[inline(always)]
    fn update_tok(&mut self, tok: usize, ibf: usize, ipr: usize, ipa: usize, ibp: usize, ir: usize) {
        self.e_bf[ibf].update(tok, 3);
        self.e_bs[self.prev_b].update(tok, 5);
        self.e_pr[ipr].update(tok, 3);
        self.e_pa[ipa].update(tok, 3);
        self.e_o2[self.tri_ctx].update(tok, 3);
        self.e_ru[ir].update(tok, 5);
        self.e_bpr[ibp].update(tok, 5);
        self.prev_c = tok;
    }

    #[inline(always)]
    fn step_nonzero(&mut self, b: u8, r: usize, mtf: &[u8; 256]) {
        let m0 = mtf[0] as usize;
        let m1 = mtf[1] as usize;
        let m2 = mtf[2] as usize;
        self.pair_ctx = (m0.wrapping_mul(31) ^ m1) & 255;
        self.tri_ctx = (m0.wrapping_mul(131) ^ m1.wrapping_mul(31) ^ m2) & 1023;
        self.prev_b = b as usize;
        self.prev_nz_rc = r.min(7);
        self.run_pos = 0;
    }

    #[inline(always)]
    fn update_off_prob(&mut self, i0: usize, i1: usize, bit: bool) {
        let p0 = self.off_p[i0] as i32;
        self.off_p[i0] = (p0 + if bit { (PROB_SCALE - p0) >> 4 } else { -(p0 >> 4) })
            .clamp(1, PROB_SCALE - 1) as u16;
        let p1 = self.off_bp[i1] as i32;
        self.off_bp[i1] = (p1 + if bit { (PROB_SCALE - p1) >> 4 } else { -(p1 >> 4) })
            .clamp(1, PROB_SCALE - 1) as u16;
    }
}

fn init_mtf(present: &[u8; 32], alpha: usize) -> Result<[u8; 256], String> {
    let mut mtf = [0u8; 256];
    let mut len = 0usize;
    for b in 0..256 {
        if (present[b >> 3] >> (b & 7)) & 1 != 0 {
            mtf[len] = b as u8;
            len += 1;
        }
    }
    if len != alpha {
        return Err("bwt_cm alphabet bitmap mismatch".to_string());
    }
    Ok(mtf)
}

fn ema_encode_bwt(bwt: &[u8], present: &[u8; 32], alpha: usize) -> Vec<u8> {
    let mut mtf = init_mtf(present, alpha).expect("valid present bitmap");
    let mut pos = [0u8; 256];
    for (idx, &b) in mtf[..alpha].iter().enumerate() {
        pos[b as usize] = idx as u8;
    }

    let mut rc = RcEnc::with_capacity(bwt.len() / 2 + 64);
    let mut model = EmaModel::new();
    let mut mix_buf = [0u16; NCLS];
    let mut zrun = 0usize;

    let flush_zrun = |zrun: &mut usize, model: &mut EmaModel, rc: &mut RcEnc, mix_buf: &mut [u16; NCLS]| {
        let mut n = *zrun;
        *zrun = 0;
        while n > 0 {
            n -= 1;
            let tok = n & 1; // bijective RUNA=0, RUNB=1
            n >>= 1;
            let (ibf, ipr, ipa, ibp, ir) = model.mix(mix_buf);
            let mut cum = 0u32;
            for &w in &mix_buf[..tok] {
                cum += w as u32;
            }
            rc.encode_sym_p2(cum, mix_buf[tok] as u32, 15);
            model.update_tok(tok, ibf, ipr, ipa, ibp, ir);
            model.run_pos = (model.run_pos + 1).min(7);
        }
    };

    for &b in bwt {
        let r = pos[b as usize] as usize;
        if r == 0 {
            zrun += 1;
            continue;
        }
        if zrun > 0 {
            flush_zrun(&mut zrun, &mut model, &mut rc, &mut mix_buf);
        }
        let tok = rank_to_cls(r);
        let (ibf, ipr, ipa, ibp, ir) = model.mix(&mut mix_buf);
        let mut cum = 0u32;
        for &w in &mix_buf[..tok] {
            cum += w as u32;
        }
        rc.encode_sym_p2(cum, mix_buf[tok] as u32, 15);
        model.update_tok(tok, ibf, ipr, ipa, ibp, ir);

        let bits = CLS_BITS[tok];
        if bits > 0 {
            let off = r - CLS_BASE[tok];
            let mut node = 1usize;
            for bi in (0..bits).rev() {
                let bit = ((off >> bi) & 1) != 0;
                let i0 = (tok << 7) | node;
                let i1 = (model.prev_b << 7) | node;
                let p = ((model.off_p[i0] as u32 + model.off_bp[i1] as u32) >> 1)
                    .clamp(1, (PROB_SCALE - 1) as u32);
                rc.encode_bit(bit, p);
                model.update_off_prob(i0, i1, bit);
                node = (node << 1) | bit as usize;
            }
        }
        for j in (0..r).rev() {
            let sym = mtf[j];
            mtf[j + 1] = sym;
            pos[sym as usize] = (j + 1) as u8;
        }
        mtf[0] = b;
        pos[b as usize] = 0;
        model.step_nonzero(b, r, &mtf);
    }
    if zrun > 0 {
        flush_zrun(&mut zrun, &mut model, &mut rc, &mut mix_buf);
    }

    rc.finish()
}

fn ema_decode_bwt(src: &[u8], out_len: usize, present: &[u8; 32], alpha: usize) -> Result<Vec<u8>, String> {
    if !(2..=256).contains(&alpha) {
        return Err("bwt_cm invalid alphabet size".to_string());
    }
    let mut mtf = init_mtf(present, alpha)?;
    let mut rc = RcDec::new(src)?;
    let mut model = EmaModel::new();
    let mut mix_buf = [0u16; NCLS];
    let mut bwt = Vec::with_capacity(out_len.min(src.len().saturating_mul(64).max(64 * 1024)));

    let mut run_pow = 0u32;
    let mut run_acc = 0usize;

    while bwt.len() + run_acc < out_len {
        let (ibf, ipr, ipa, ibp, ir) = model.mix(&mut mix_buf);
        let (r_step, tgt) = rc.target_p2(15);
        let mut cum = 0u32;
        let mut tok = NCLS - 1;
        for (c, &w) in mix_buf.iter().enumerate() {
            let next = cum + w as u32;
            if tgt < next {
                tok = c;
                break;
            }
            cum = next;
        }
        rc.consume(r_step, cum, mix_buf[tok] as u32);
        if rc.overread > 4 {
            return Err("bwt_cm range stream truncated".to_string());
        }
        model.update_tok(tok, ibf, ipr, ipa, ibp, ir);

        if tok < 2 {
            if run_pow >= 24 {
                return Err("bwt_cm zero-run exponent overflow".to_string());
            }
            let inc = (tok + 1) << run_pow;
            run_acc = run_acc
                .checked_add(inc)
                .filter(|&s| bwt.len() + s <= out_len)
                .ok_or_else(|| "bwt_cm zero-run exceeds block length".to_string())?;
            run_pow += 1;
            model.run_pos = (model.run_pos + 1).min(7);
            continue;
        }

        if run_acc > 0 {
            bwt.resize(bwt.len() + run_acc, mtf[0]);
            run_acc = 0;
            run_pow = 0;
        }
        let bits = CLS_BITS[tok];
        let mut off = 0usize;
        if bits > 0 {
            let mut node = 1usize;
            for _ in 0..bits {
                let i0 = (tok << 7) | node;
                let i1 = (model.prev_b << 7) | node;
                let p = ((model.off_p[i0] as u32 + model.off_bp[i1] as u32) >> 1)
                    .clamp(1, (PROB_SCALE - 1) as u32);
                let bit = rc.decode_bit(p);
                model.update_off_prob(i0, i1, bit);
                node = (node << 1) | bit as usize;
                off = (off << 1) | bit as usize;
            }
            if rc.overread > 4 {
                return Err("bwt_cm range stream truncated".to_string());
            }
        }
        let r = CLS_BASE[tok] + off;
        if r >= alpha {
            return Err("bwt_cm decoded rank out of alphabet bounds".to_string());
        }
        let b = mtf[r];
        mtf.copy_within(0..r, 1);
        mtf[0] = b;
        bwt.push(b);
        model.step_nonzero(b, r, &mtf);
    }

    if run_acc > 0 {
        bwt.resize(bwt.len() + run_acc, mtf[0]);
    }
    if bwt.len() != out_len {
        return Err("bwt_cm decoded BWT length mismatch".to_string());
    }
    rc.finish()?;
    Ok(bwt)
}

// ---------- 4-way interleaved multi-table alias-table rANS over RLE0/MTF-0 ----------

// Pure-integer Q8 log2 approximation (bit-identical across architectures, zero float).
#[inline]
fn log2_q8(x: u32) -> u32 {
    const MANT: [u16; 17] = [
        0, 22, 44, 63, 82, 100, 118, 134, 150, 165, 179, 193, 207, 220, 232, 244, 256,
    ];
    if x <= 1 {
        return 0;
    }
    let e = 31 - x.leading_zeros();
    let (idx, frac) = if e >= 4 {
        let sh = e - 4;
        let idx = ((x >> sh) & 15) as usize;
        let mask = (1u32 << sh) - 1;
        let f = if sh == 0 {
            0
        } else {
            ((x & mask) << 8) >> sh
        };
        (idx, f)
    } else {
        (((x << (4 - e)) & 15) as usize, 0)
    };
    let lo = MANT[idx] as u32;
    let hi = MANT[idx + 1] as u32;
    (e << 8) + lo + (((hi - lo) * frac) >> 8)
}

#[inline(always)]
fn normalize_rans(row: &[u32; NCLS], norm: &mut [u16; NCLS]) {
    let tot: u64 = row.iter().map(|&c| c as u64).sum();
    if tot == 0 {
        norm.fill(0);
        norm[0] = RANS_SIZE as u16;
        return;
    }
    let mut sum = 0i32;
    let mut max_i = 0usize;
    let mut max_v = 0u16;
    for s in 0..NCLS {
        let v = if row[s] == 0 {
            0
        } else {
            (((row[s] as u64 * RANS_SIZE as u64) + tot / 2) / tot).max(1) as u16
        };
        norm[s] = v;
        sum += v as i32;
        if v > max_v {
            max_v = v;
            max_i = s;
        }
    }
    while sum > RANS_SIZE as i32 {
        let mut bi = 0usize;
        let mut bv = 1u16;
        for s in 0..NCLS {
            if norm[s] > bv {
                bv = norm[s];
                bi = s;
            }
        }
        let take = (bv as i32 - 1).min(sum - RANS_SIZE as i32).max(1);
        norm[bi] -= take as u16;
        sum -= take;
    }
    if sum < RANS_SIZE as i32 {
        norm[max_i] += (RANS_SIZE as i32 - sum) as u16;
    }
}

fn build_rans_dec(norm: &[u16; NCLS], out: &mut [u32; RANS_SIZE]) {
    let mut cum = 0usize;
    for (s, &f_u16) in norm.iter().enumerate() {
        let f = f_u16 as usize;
        let ob = CLS_BITS[s];
        for bias in 0..f {
            // Pack: [25..28: ob] [21..25: s] [11..21: bias] [0..11: f (1..=1024)]
            out[cum + bias] = (ob << 25) | ((s as u32) << 21) | ((bias as u32) << 11) | (f as u32);
        }
        cum += f;
    }
}

#[inline(always)]
fn rans_renorm(st: &mut u32, data: &[u8], pos: &mut usize) -> bool {
    if *st < RANS_L {
        if *pos >= data.len() {
            return false;
        }
        *st = (*st << 8) | data[*pos] as u32;
        *pos += 1;
        if *st < RANS_L {
            if *pos >= data.len() {
                return false;
            }
            *st = (*st << 8) | data[*pos] as u32;
            *pos += 1;
        }
    }
    true
}

#[inline(always)]
fn normalize_off4(row: &[u32; 4]) -> [u16; 4] {
    let tot: u64 = row.iter().map(|&c| c as u64).sum();
    if tot == 0 {
        return [OFF_SIZE as u16, 0, 0, 0];
    }
    let mut norm = [0u16; 4];
    let mut sum = 0i32;
    let mut max_i = 0usize;
    let mut max_v = 0u16;
    for s in 0..4 {
        let v = if row[s] == 0 {
            0
        } else {
            (((row[s] as u64 * OFF_SIZE as u64) + tot / 2) / tot).max(1) as u16
        };
        norm[s] = v;
        sum += v as i32;
        if v > max_v {
            max_v = v;
            max_i = s;
        }
    }
    while sum > OFF_SIZE as i32 {
        let mut bi = 0usize;
        let mut bv = 1u16;
        for s in 0..4 {
            if norm[s] > bv {
                bv = norm[s];
                bi = s;
            }
        }
        let take = (bv as i32 - 1).min(sum - OFF_SIZE as i32).max(1);
        norm[bi] -= take as u16;
        sum -= take;
    }
    if sum < OFF_SIZE as i32 {
        norm[max_i] += (OFF_SIZE as i32 - sum) as u16;
    }
    norm
}

#[inline(always)]
fn build_off_dec(norm: &[u16; 4], out: &mut [u16; OFF_SIZE]) {
    let mut cum = 0usize;
    for (hi, &f_u16) in norm.iter().enumerate() {
        let f = f_u16 as usize;
        for bias in 0..f {
            // Pack: [13..15: hi (0..4)] [7..13: bias (0..64)] [0..7: f (1..=64)]
            out[cum + bias] = ((hi as u16) << 13) | ((bias as u16) << 7) | (f as u16);
        }
        cum += f;
    }
}

#[derive(Clone, Copy)]
struct SelFreq {
    p: [u16; MAX_RANS_TABLES],
    cnt: u8,
}

impl SelFreq {
    fn uniform(nt: usize) -> Self {
        let mut p = [0u16; MAX_RANS_TABLES];
        let base = (PROB_SCALE as usize / nt) as u16;
        let rem = (PROB_SCALE as usize % nt) as u16;
        for (i, slot) in p[..nt].iter_mut().enumerate() {
            *slot = base + u16::from(i < rem as usize);
        }
        Self { p, cnt: 0 }
    }

    #[inline(always)]
    fn update(&mut self, sym: usize, nt: usize) {
        let sh = (self.cnt as u32 + 1).min(5);
        if self.cnt < 15 {
            self.cnt += 1;
        }
        let mut removed = 0u16;
        for v in &mut self.p[..nt] {
            let d = (*v - 1) >> sh;
            *v -= d;
            removed += d;
        }
        self.p[sym] += removed;
    }
}

fn encode_sel_stream(sel: &[u8], nt: usize) -> Vec<u8> {
    if nt <= 1 || sel.is_empty() {
        return Vec::new();
    }
    let mut rc = RcEnc::with_capacity(sel.len() / 2 + 16);
    rc.out.push(sel[0]);
    let mut same_p = [3072u16; MAX_RANS_TABLES];
    let mut chg = SelFreq::uniform(nt);
    let mut prev = sel[0] as usize;
    for &cur_b in &sel[1..] {
        let cur = cur_b as usize;
        let same = cur == prev;
        let sp = same_p[prev] as u32;
        rc.encode_bit(same, sp);
        let spi = sp as i32;
        same_p[prev] = (spi + if same { (PROB_SCALE - spi) >> 3 } else { -(spi >> 3) })
            .clamp(1, PROB_SCALE - 1) as u16;
        if !same {
            let row = &chg.p;
            let total = (PROB_SCALE as u32) - row[prev] as u32;
            let mut cum = 0u32;
            for (s, &w) in row[..cur].iter().enumerate() {
                if s != prev {
                    cum += w as u32;
                }
            }
            rc.encode_sym(cum, row[cur] as u32, total);
            chg.update(cur, nt);
            prev = cur;
        }
    }
    rc.finish()
}

fn decode_sel_stream(src: &[u8], ng: usize, nt: usize) -> Result<Vec<u8>, String> {
    if ng == 0 {
        return Ok(Vec::new());
    }
    if nt == 1 {
        return Ok(vec![0u8; ng]);
    }
    let first = *src
        .first()
        .ok_or_else(|| "bwt_cm truncated rans selector stream".to_string())?;
    if first as usize >= nt {
        return Err("bwt_cm invalid initial rans selector".to_string());
    }
    let mut sel = Vec::with_capacity(ng);
    sel.push(first);
    if ng == 1 {
        if src.len() != 1 {
            return Err("bwt_cm trailing bytes in rans selector stream".to_string());
        }
        return Ok(sel);
    }
    let mut rc = RcDec::new(&src[1..])?;
    let mut same_p = [3072u16; MAX_RANS_TABLES];
    let mut chg = SelFreq::uniform(nt);
    let mut prev = first as usize;
    for _ in 1..ng {
        let sp = same_p[prev] as u32;
        let same = rc.decode_bit(sp);
        let spi = sp as i32;
        same_p[prev] = (spi + if same { (PROB_SCALE - spi) >> 3 } else { -(spi >> 3) })
            .clamp(1, PROB_SCALE - 1) as u16;
        if !same {
            let row = &chg.p;
            let total = (PROB_SCALE as u32) - row[prev] as u32;
            let (r_step, tgt) = rc.target(total);
            let mut cum = 0u32;
            let mut cur = nt;
            for (s, &w) in row[..nt].iter().enumerate() {
                if s == prev {
                    continue;
                }
                let next = cum + w as u32;
                if tgt < next {
                    cur = s;
                    break;
                }
                cum = next;
            }
            if cur >= nt {
                return Err("bwt_cm invalid rans selector symbol".to_string());
            }
            rc.consume(r_step, cum, row[cur] as u32);
            chg.update(cur, nt);
            prev = cur;
        }
        if rc.overread > 4 {
            return Err("bwt_cm rans selector stream truncated".to_string());
        }
        sel.push(prev as u8);
    }
    rc.finish()?;
    Ok(sel)
}

fn write_rans_norm(out: &mut Vec<u8>, norm: &[u16; NCLS]) {
    let mut mask = 0u16;
    let mut last = 0usize;
    for (s, &v) in norm.iter().enumerate() {
        if v > 0 {
            mask |= 1u16 << s;
            last = s;
        }
    }
    out.extend_from_slice(&mask.to_le_bytes());
    for (s, &v) in norm.iter().enumerate() {
        if v > 0 && s != last {
            write_varint(out, (v - 1) as u64);
        }
    }
}

fn read_rans_norm(data: &[u8], pos: &mut usize) -> Result<[u16; NCLS], String> {
    let end = pos
        .checked_add(2)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| "truncated bwt_cm rans table mask".to_string())?;
    let mask = u16::from_le_bytes([data[*pos], data[*pos + 1]]);
    *pos = end;
    if mask == 0 {
        return Err("empty bwt_cm rans table mask".to_string());
    }
    let last = 15 - mask.leading_zeros() as usize;
    let mut norm = [0u16; NCLS];
    let mut sum = 0usize;
    for (s, slot) in norm.iter_mut().enumerate() {
        if (mask >> s) & 1 == 0 {
            continue;
        }
        if s == last {
            if sum >= RANS_SIZE {
                return Err("bwt_cm rans norm sum overflow".to_string());
            }
            *slot = (RANS_SIZE - sum) as u16;
            sum = RANS_SIZE;
        } else {
            let v = read_varint(data, pos)?;
            if v >= RANS_SIZE as u64 {
                return Err("bwt_cm rans norm entry overflow".to_string());
            }
            let freq = (v as usize) + 1;
            sum = sum
                .checked_add(freq)
                .filter(|&x| x < RANS_SIZE)
                .ok_or_else(|| "bwt_cm rans norm sum overflow".to_string())?;
            *slot = freq as u16;
        }
    }
    if sum != RANS_SIZE {
        return Err("bwt_cm rans norm sum mismatch".to_string());
    }
    Ok(norm)
}

fn rans_encode_with_nt(
    toks: &[u8],
    offs: &[u8],
    g_hist: &[[u16; NCLS]],
    nt: usize,
) -> Vec<u8> {
    let n = toks.len();
    let ng = g_hist.len();
    let mut sel = vec![0u8; ng];
    let mut cnts = vec![[0u32; NCLS]; nt];
    let mut cost_q8 = vec![[2048u16; NCLS]; nt];

    let update_costs = |cnts: &mut [[u32; NCLS]], cost_q8: &mut [[u16; NCLS]], sel: &[u8], k: usize| {
        cnts[..k].fill([0; NCLS]);
        for (gi, gh) in g_hist.iter().enumerate() {
            let dst = &mut cnts[sel[gi] as usize];
            for s in 0..NCLS {
                dst[s] += gh[s] as u32;
            }
        }
        for t in 0..k {
            let tot2: u32 = cnts[t].iter().map(|&v| v * 2 + 1).sum();
            let log_tot = log2_q8(tot2);
            for s in 0..NCLS {
                let c2 = cnts[t][s] * 2 + 1;
                cost_q8[t][s] = log_tot.saturating_sub(log2_q8(c2)).clamp(4, 11 * 256) as u16;
            }
        }
    };

    // Pure-integer binary-splitting (LBG) init: split highest-cost cluster on max-variance symbol.
    let mut cur_nt = 1usize;
    let mut cl_g: Vec<usize> = Vec::with_capacity(ng);
    while cur_nt < nt {
        update_costs(&mut cnts, &mut cost_q8, &sel, cur_nt);
        let mut cls_cost = [0u64; MAX_RANS_TABLES];
        for (gi, gh) in g_hist.iter().enumerate() {
            let t = sel[gi] as usize;
            let ct = &cost_q8[t];
            let mut sum = 0u64;
            for s in 0..NCLS {
                sum += gh[s] as u64 * ct[s] as u64;
            }
            cls_cost[t] += sum;
        }
        let split_t = (0..cur_nt).max_by_key(|&t| cls_cost[t]).unwrap_or(0);
        cl_g.clear();
        for (gi, &st) in sel.iter().enumerate() {
            if st as usize == split_t {
                cl_g.push(gi);
            }
        }
        if cl_g.len() < 2 {
            break;
        }
        let cl_len = cl_g.len() as u64;
        let mut best_s = 0usize;
        let mut best_var = 0u64;
        let mut best_sum = 0u64;
        for s in 0..NCLS {
            let mut sum = 0u64;
            let mut sum_sq = 0u64;
            for &gi in &cl_g {
                let v = g_hist[gi][s] as u64;
                sum += v;
                sum_sq += v * v;
            }
            // Var * N^2 = N * sum_sq - sum^2 (exact integer, zero float!).
            let var_n2 = (cl_len * sum_sq).saturating_sub(sum * sum);
            if var_n2 > best_var {
                best_var = var_n2;
                best_s = s;
                best_sum = sum;
            }
        }
        if best_var == 0 {
            break;
        }
        let mut moved = false;
        for &gi in &cl_g {
            if (g_hist[gi][best_s] as u64) * cl_len > best_sum {
                sel[gi] = cur_nt as u8;
                moved = true;
            }
        }
        if !moved {
            break;
        }
        cur_nt += 1;
        for _ in 0..2 {
            update_costs(&mut cnts, &mut cost_q8, &sel, cur_nt);
            for (gi, gh) in g_hist.iter().enumerate() {
                let mut best_t = 0usize;
                let mut best_c = u32::MAX;
                for (t, ct) in cost_q8[..cur_nt].iter().enumerate() {
                    let mut sum = 0u32;
                    for s in 0..NCLS {
                        sum += gh[s] as u32 * ct[s] as u32;
                    }
                    if sum < best_c {
                        best_c = sum;
                        best_t = t;
                    }
                }
                sel[gi] = best_t as u8;
            }
        }
    }
    let nt = cur_nt;

    let mut dp_prev = vec![0u64; nt];
    let mut dp_cur = vec![0u64; nt];
    let mut back = vec![0u8; ng * nt];
    let lambda = if nt >= 24 {
        1150u64
    } else if nt >= 16 {
        1050u64
    } else {
        750u64
    };

    for iter in 0..RANS_ITERS {
        update_costs(&mut cnts, &mut cost_q8, &sel, nt);
        if iter + 1 < RANS_ITERS && nt > 1 && ng > 1 {
            for t in 0..nt {
                let mut sum = 0u64;
                for s in 0..NCLS {
                    sum += g_hist[0][s] as u64 * cost_q8[t][s] as u64;
                }
                dp_prev[t] = sum;
            }
            for gi in 1..ng {
                let mut min_p = u64::MAX;
                let mut arg_min = 0usize;
                for (pt, &dv) in dp_prev.iter().enumerate() {
                    if dv < min_p {
                        min_p = dv;
                        arg_min = pt;
                    }
                }
                let sw = min_p.saturating_add(lambda);
                let gh = &g_hist[gi];
                let brow = &mut back[gi * nt..(gi + 1) * nt];
                for t in 0..nt {
                    let (base_c, bp) = if dp_prev[t] <= sw {
                        (dp_prev[t], t)
                    } else {
                        (sw, arg_min)
                    };
                    let ct = &cost_q8[t];
                    let mut sum = base_c;
                    for s in 0..NCLS {
                        sum += gh[s] as u64 * ct[s] as u64;
                    }
                    dp_cur[t] = sum;
                    brow[t] = bp as u8;
                }
                std::mem::swap(&mut dp_prev, &mut dp_cur);
            }
            let mut bt = (0..nt).min_by_key(|&t| dp_prev[t]).unwrap_or(0);
            sel[ng - 1] = bt as u8;
            for gi in (1..ng).rev() {
                bt = back[gi * nt + bt] as usize;
                sel[gi - 1] = bt as u8;
            }
        }
    }

    let mut norms = vec![[0u16; NCLS]; nt];
    let mut cums = vec![[0u16; NCLS]; nt];
    for t in 0..nt {
        normalize_rans(&cnts[t], &mut norms[t]);
        let mut c = 0u16;
        for s in 0..NCLS {
            cums[t][s] = c;
            c += norms[t][s];
        }
    }

    let mut off_cnts = [[0u32; 4]; OFF_CLASSES];
    for (&tok, &off) in toks.iter().zip(offs.iter()) {
        let s = tok as usize;
        if s >= 9 {
            let lo_bits = CLS_BITS[s] - 2;
            let hi = ((off as usize) >> lo_bits) & 3;
            off_cnts[s - 9][hi] += 1;
        }
    }
    let mut off_norms = [[0u16; 4]; OFF_CLASSES];
    let mut off_cums = [[0u16; 4]; OFF_CLASSES];
    for k in 0..OFF_CLASSES {
        let nr = normalize_off4(&off_cnts[k]);
        off_norms[k] = nr;
        let mut c = 0u16;
        for j in 0..4 {
            off_cums[k][j] = c;
            c += nr[j];
        }
    }

    // Encode reverse order so decoder reads forward byte-aligned stream with zero BitReader.
    let mut st = [RANS_L; 4];
    let mut stream = Vec::with_capacity(n / 2 + 64);
    for i in (0..n).rev() {
        let s = toks[i] as usize;
        let lane = i & 3;
        let mut x = st[lane];
        if s >= 9 {
            let lo_bits = CLS_BITS[s] - 2;
            let off = offs[i] as u32;
            if lo_bits > 0 {
                let off_lim = RANS_MAX >> lo_bits;
                while x >= off_lim {
                    stream.push(x as u8);
                    x >>= 8;
                }
                x = (x << lo_bits) | (off & ((1u32 << lo_bits) - 1));
            }
            let hi = ((off >> lo_bits) & 3) as usize;
            let of = off_norms[s - 9][hi] as u32;
            let ox_lim = of << 18; // ((RANS_L >> OFF_LOG) * of) << 8 == of << 18
            while x >= ox_lim {
                stream.push(x as u8);
                x >>= 8;
            }
            x = ((x / of) << OFF_LOG) + (x % of) + off_cums[s - 9][hi] as u32;
        }
        let tid = sel[i / RANS_GSZ] as usize;
        let f = norms[tid][s] as u32;
        let x_lim = f << 14; // ((RANS_L >> RANS_LOG) * f) << 8 == f << 14
        while x >= x_lim {
            stream.push(x as u8);
            x >>= 8;
        }
        st[lane] = ((x / f) << RANS_LOG) + (x % f) + cums[tid][s] as u32;
    }
    stream.reverse();
    let sel_bytes = encode_sel_stream(&sel, nt);

    let mut out = Vec::with_capacity(64 + nt * 18 + sel_bytes.len() + stream.len());
    write_varint(&mut out, n as u64);
    out.push(nt as u8);
    for norm in &norms {
        write_rans_norm(&mut out, norm);
    }
    for nr in &off_norms {
        out.push(nr[0] as u8);
        out.push(nr[1] as u8);
        out.push(nr[2] as u8);
    }
    write_varint(&mut out, sel_bytes.len() as u64);
    out.extend_from_slice(&sel_bytes);
    for &s in &st {
        // 24-bit initial state per lane (always in [RANS_L, RANS_MAX)).
        out.push(s as u8);
        out.push((s >> 8) as u8);
        out.push((s >> 16) as u8);
    }
    write_varint(&mut out, stream.len() as u64);
    out.extend_from_slice(&stream);
    out
}

fn rans_encode_bwt(bwt: &[u8], present: &[u8; 32], alpha: usize) -> Vec<u8> {
    let mut mtf = init_mtf(present, alpha).expect("valid present bitmap");
    let mut pos = [0u8; 256];
    for (idx, &b) in mtf[..alpha].iter().enumerate() {
        pos[b as usize] = idx as u8;
    }
    let mut toks = Vec::with_capacity(bwt.len() / 2 + 16);
    let mut offs = Vec::with_capacity(bwt.len() / 2 + 16);
    let mut zrun = 0usize;
    for &b in bwt {
        let r = pos[b as usize] as usize;
        if r == 0 {
            zrun += 1;
            continue;
        }
        if zrun > 0 {
            let mut n = zrun;
            zrun = 0;
            while n > 0 {
                n -= 1;
                toks.push((n & 1) as u8);
                offs.push(0);
                n >>= 1;
            }
        }
        let tok = rank_to_cls(r);
        toks.push(tok as u8);
        offs.push((r - CLS_BASE[tok]) as u8);
        for j in (0..r).rev() {
            let sym = mtf[j];
            mtf[j + 1] = sym;
            pos[sym as usize] = (j + 1) as u8;
        }
        mtf[0] = b;
        pos[b as usize] = 0;
    }
    if zrun > 0 {
        let mut n = zrun;
        while n > 0 {
            n -= 1;
            toks.push((n & 1) as u8);
            offs.push(0);
            n >>= 1;
        }
    }

    let ng = toks.len().div_ceil(RANS_GSZ);
    let mut g_hist = vec![[0u16; NCLS]; ng];
    for (gi, ch) in toks.chunks(RANS_GSZ).enumerate() {
        for &t in ch {
            g_hist[gi][t as usize] += 1;
        }
    }

    if ng < 4 {
        rans_encode_with_nt(&toks, &offs, &g_hist, 1)
    } else if ng < 32 {
        rans_encode_with_nt(&toks, &offs, &g_hist, 4)
    } else if ng < 2000 {
        let a = rans_encode_with_nt(&toks, &offs, &g_hist, 8);
        let b = rans_encode_with_nt(&toks, &offs, &g_hist, 16);
        if b.len() < a.len() { b } else { a }
    } else if ng <= 6000 {
        let a = rans_encode_with_nt(&toks, &offs, &g_hist, 16);
        let b = rans_encode_with_nt(&toks, &offs, &g_hist, 24);
        if b.len() < a.len() { b } else { a }
    } else {
        rans_encode_with_nt(&toks, &offs, &g_hist, 24)
    }
}

fn rans_decode_bwt(
    src: &[u8],
    out_len: usize,
    present: &[u8; 32],
    alpha: usize,
) -> Result<(Vec<u8>, [u32; 256]), String> {
    if !(2..=256).contains(&alpha) {
        return Err("bwt_cm invalid alphabet size".to_string());
    }
    let mut pos = 0usize;
    let n_toks = read_len(src, &mut pos)?;
    if n_toks == 0 || n_toks > out_len {
        return Err("bwt_cm rans token count out of range".to_string());
    }
    let nt = *src
        .get(pos)
        .ok_or_else(|| "truncated bwt_cm rans table count".to_string())? as usize;
    pos += 1;
    if !(1..=MAX_RANS_TABLES).contains(&nt) {
        return Err("bwt_cm invalid rans table count".to_string());
    }
    let mut dt = vec![[0u32; RANS_SIZE]; nt];
    for tab in &mut dt {
        let norm = read_rans_norm(src, &mut pos)?;
        build_rans_dec(&norm, tab);
    }

    let off_end = pos
        .checked_add(OFF_CLASSES * 3)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| "truncated bwt_cm rans offset tables".to_string())?;
    let mut off_lut = [[0u16; OFF_SIZE]; OFF_CLASSES];
    for (k, lut) in off_lut.iter_mut().enumerate() {
        let b = pos + k * 3;
        let v0 = src[b] as u16;
        let v1 = src[b + 1] as u16;
        let v2 = src[b + 2] as u16;
        let sum3 = v0.saturating_add(v1).saturating_add(v2);
        if sum3 > OFF_SIZE as u16 {
            return Err("bwt_cm rans offset norm overflow".to_string());
        }
        let norm = [v0, v1, v2, OFF_SIZE as u16 - sum3];
        build_off_dec(&norm, lut);
    }
    pos = off_end;

    let ng = n_toks.div_ceil(RANS_GSZ);
    let sel_len = read_len(src, &mut pos)?;
    let sel_end = pos
        .checked_add(sel_len)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| "truncated bwt_cm rans selector payload".to_string())?;
    let sel = decode_sel_stream(&src[pos..sel_end], ng, nt)?;
    pos = sel_end;

    let hdr_end = pos
        .checked_add(12)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| "truncated bwt_cm rans state header".to_string())?;
    let mut st = [0u32; 4];
    for (i, slot) in st.iter_mut().enumerate() {
        let base = pos + i * 3;
        let v = (src[base] as u32) | ((src[base + 1] as u32) << 8) | ((src[base + 2] as u32) << 16);
        if !(RANS_L..RANS_MAX).contains(&v) {
            return Err("bwt_cm rans initial state out of range".to_string());
        }
        *slot = v;
    }
    pos = hdr_end;

    let stream_len = read_len(src, &mut pos)?;
    let stream_end = pos
        .checked_add(stream_len)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| "truncated bwt_cm rans bitstream".to_string())?;
    let stream = &src[pos..stream_end];
    pos = stream_end;
    if pos != src.len() {
        return Err("trailing bytes in bwt_cm rans payload".to_string());
    }

#[inline(always)]
fn rans_renorm_bl(st: &mut u32, stream: &[u8], sp: &mut usize) {
    let nb = u32::from(*st < RANS_L) + u32::from(*st < (RANS_L >> 8));
    let w = u16::from_be_bytes([stream[*sp], stream[*sp + 1]]) as u32;
    *st = (*st << (nb << 3)) | (w >> ((2 - nb) << 3));
    *sp += nb as usize;
}

const MTF_LO128: [u128; 16] = {
    let mut t = [0u128; 16];
    let mut r = 1usize;
    while r < 16 {
        t[r] = (1u128 << (r * 8)) - 1;
        r += 1;
    }
    t
};

const MTF_HI128: [u128; 16] = {
    let mut t = [0u128; 16];
    let mut r = 0usize;
    while r < 15 {
        t[r] = !0u128 << ((r + 1) * 8);
        r += 1;
    }
    t
};

    let mut mtf = init_mtf(present, alpha)?;
    let mut m128 = u128::from_le_bytes(mtf[..16].try_into().unwrap());
    let mut hist = [0u32; 256];
    let mut sp = 0usize;
    let mut bwt = vec![0u8; out_len];
    let mut op = 0usize;
    let mut rp = 0u32;
    let mut i = 0usize;
    let mut gi = 0usize;
    let mut toks = [0u16; RANS_GSZ]; // 0=RUNA, 1=RUNB, 2..=256 = rank 1..=255

    while i < n_toks {
        let g_len = (n_toks - i).min(RANS_GSZ);
        let tab = &dt[sel[gi] as usize];
        gi += 1;
        let mut ti = 0usize;
        // Stage A: 4-way alias-table rANS decode into L1-resident `toks[..g_len]`.
        // Worst case is 6 input bytes per token (sym + off + lo renorm), so `sp + 24 <= stream.len()`
        // guarantees branchless 2-byte reads stay in bounds for an entire 4-tuple.
        while ti + 4 <= g_len && sp + 24 <= stream.len() {
            let e0 = tab[(st[0] & RANS_MASK) as usize];
            let e1 = tab[(st[1] & RANS_MASK) as usize];
            let e2 = tab[(st[2] & RANS_MASK) as usize];
            let e3 = tab[(st[3] & RANS_MASK) as usize];
            st[0] = (e0 & 0x7FF) * (st[0] >> RANS_LOG) + ((e0 >> 11) & 0x3FF);
            st[1] = (e1 & 0x7FF) * (st[1] >> RANS_LOG) + ((e1 >> 11) & 0x3FF);
            st[2] = (e2 & 0x7FF) * (st[2] >> RANS_LOG) + ((e2 >> 11) & 0x3FF);
            st[3] = (e3 & 0x7FF) * (st[3] >> RANS_LOG) + ((e3 >> 11) & 0x3FF);
            let s0 = ((e0 >> 21) & 0xF) as usize;
            let s1 = ((e1 >> 21) & 0xF) as usize;
            let s2 = ((e2 >> 21) & 0xF) as usize;
            let s3 = ((e3 >> 21) & 0xF) as usize;
            // Unrolled per-lane decode eliminates the 45-58% mispredicting all-lanes `s < 9` quad branch.
            macro_rules! fin_lane {
                ($k:expr, $e:expr, $s:expr) => {{
                    rans_renorm_bl(&mut st[$k], stream, &mut sp);
                    let mut tk = $s as u16;
                    if $s >= 9 {
                        let oe = off_lut[$s - 9][(st[$k] & OFF_MASK) as usize];
                        st[$k] = (oe & 0x7F) as u32 * (st[$k] >> OFF_LOG) + ((oe >> 7) & 0x3F) as u32;
                        rans_renorm_bl(&mut st[$k], stream, &mut sp);
                        let hi = (oe >> 13) as usize;
                        let lo_bits = ($e >> 25) - 2;
                        let lo = if lo_bits > 0 {
                            let lv = (st[$k] & ((1u32 << lo_bits) - 1)) as usize;
                            st[$k] >>= lo_bits;
                            rans_renorm_bl(&mut st[$k], stream, &mut sp);
                            lv
                        } else {
                            0
                        };
                        tk = (CLS_BASE[$s] + ((hi << lo_bits) | lo) + 1) as u16;
                    }
                    toks[ti + $k] = tk;
                }};
            }
            fin_lane!(0, e0, s0);
            fin_lane!(1, e1, s1);
            fin_lane!(2, e2, s2);
            fin_lane!(3, e3, s3);
            ti += 4;
        }
        while ti < g_len {
            let lane = ti & 3;
            let e = tab[(st[lane] & RANS_MASK) as usize];
            st[lane] = (e & 0x7FF) * (st[lane] >> RANS_LOG) + ((e >> 11) & 0x3FF);
            if !rans_renorm(&mut st[lane], stream, &mut sp) {
                return Err("bwt_cm rans stream truncated".to_string());
            }
            let s = ((e >> 21) & 0xF) as usize;
            toks[ti] = if s < 9 {
                s as u16
            } else {
                let oe = off_lut[s - 9][(st[lane] & OFF_MASK) as usize];
                st[lane] = (oe & 0x7F) as u32 * (st[lane] >> OFF_LOG) + ((oe >> 7) & 0x3F) as u32;
                if !rans_renorm(&mut st[lane], stream, &mut sp) {
                    return Err("bwt_cm rans stream truncated".to_string());
                }
                let hi = (oe >> 13) as usize;
                let lo_bits = (e >> 25) - 2;
                let lo = if lo_bits > 0 {
                    let lv = (st[lane] & ((1u32 << lo_bits) - 1)) as usize;
                    st[lane] >>= lo_bits;
                    if !rans_renorm(&mut st[lane], stream, &mut sp) {
                        return Err("bwt_cm rans stream truncated".to_string());
                    }
                    lv
                } else {
                    0
                };
                (CLS_BASE[s] + ((hi << lo_bits) | lo) + 1) as u16
            };
            ti += 1;
        }

        // Stage B: branchless `u128` MTF-0 (ranks 0..16 in two registers) + RLE0 + fused hist.
        for &tok in &toks[..g_len] {
            let t = tok as usize;
            if t < 2 {
                if rp >= 24 {
                    return Err("bwt_cm zero-run exponent overflow".to_string());
                }
                let cnt = (t + 1) << rp;
                if cnt > out_len - op {
                    return Err("bwt_cm zero-run exceeds block length".to_string());
                }
                let b0 = m128 as u8;
                if cnt <= 8 && op + 8 <= out_len {
                    let rep = (b0 as u64).wrapping_mul(0x0101_0101_0101_0101);
                    bwt[op..op + 8].copy_from_slice(&rep.to_le_bytes());
                } else {
                    bwt[op..op + cnt].fill(b0);
                }
                hist[b0 as usize] += cnt as u32;
                op += cnt;
                rp += 1;
                continue;
            }
            rp = 0;
            let r = t - 1;
            if r >= alpha {
                return Err("bwt_cm decoded rank out of alphabet bounds".to_string());
            }
            let b = if r < 16 {
                let b = (m128 >> (r << 3)) as u8;
                m128 = (m128 & MTF_HI128[r]) | ((m128 & MTF_LO128[r]) << 8) | b as u128;
                b
            } else {
                let b = mtf[r];
                let spill = (m128 >> 120) as u8;
                if r > 16 {
                    mtf.copy_within(16..r, 17);
                }
                mtf[16] = spill;
                m128 = (m128 << 8) | b as u128;
                b
            };
            if op >= out_len {
                return Err("bwt_cm rans output overflow".to_string());
            }
            bwt[op] = b;
            hist[b as usize] += 1;
            op += 1;
        }
        i += g_len;
    }

    if sp != stream.len() || st != [RANS_L; 4] {
        return Err("bwt_cm rans final state check failed".to_string());
    }
    if op != out_len {
        return Err("bwt_cm decoded BWT length mismatch".to_string());
    }
    Ok((bwt, hist))
}

// ---------- Optimal-parsed range-coded LZ block codec (BLK_LZRC, zero static dicts) ----------

// Pure-integer q6 bit-price LUT indexed by prob >> 5 (0..128): -log2(p/4096) * 64.
const LZRC_PRICE_Q6: [u16; 128] = {
    let mut t = [0u16; 128];
    let mut i = 0usize;
    while i < 128 {
        let p = (i * 32 + 16) as u32;
        let msb = 31 - p.leading_zeros();
        let frac = if msb >= 6 {
            (p >> (msb - 6)) & 63
        } else {
            (p << (6 - msb)) & 63
        };
        let corr = (frac * (64 - frac)) >> 8;
        let lq6 = msb * 64 + frac + corr;
        t[i] = (12 * 64 - lq6) as u16;
        i += 1;
    }
    t
};

const LZRC_MAX_LEN: usize = 273;
const LZRC_OPT: usize = 1024;
const LZRC_WIN: usize = MAX_BLOCK_SIZE;

#[inline(always)]
fn lzrc_price_bit(p: u16, bit: bool) -> u32 {
    let idx = if bit { p >> 5 } else { (4096 - p) >> 5 } as usize;
    LZRC_PRICE_Q6[idx.min(127)] as u32
}

#[inline(always)]
fn lzrc_pos_slot(d0: usize) -> usize {
    if d0 < 4 {
        d0
    } else {
        let fb = 63 - d0.leading_zeros() as usize;
        ((fb << 1) + ((d0 >> (fb - 1)) & 1)).min(63)
    }
}

#[inline(always)]
fn lzrc_ns_lit(s: usize) -> usize {
    if s < 4 {
        0
    } else if s < 10 {
        s - 3
    } else {
        s - 6
    }
}

#[inline(always)]
fn lzrc_ns_match(s: usize) -> usize {
    if s < 7 { 7 } else { 10 }
}

#[inline(always)]
fn lzrc_ns_rep(s: usize) -> usize {
    if s < 7 { 8 } else { 11 }
}

#[inline(always)]
fn lzrc_ns_srep(s: usize) -> usize {
    if s < 7 { 9 } else { 11 }
}

struct LzrcProbs {
    is_match: [u16; 12 * 4],
    is_rep: [u16; 12],
    is_rep_g0: [u16; 12],
    is_rep_g1: [u16; 12],
    is_rep_g2: [u16; 12],
    is_rep0_long: [u16; 12 * 4],
    lit: Vec<u16>,
    pos_slot: [u16; 4 * 64],
    spec: [u16; 128],
    align: [u16; 16],
    mc: [u16; 4],
    ml: [u16; 2 * 4 * 8],
    mm: [u16; 2 * 4 * 8],
    mh: [u16; 2 * 256],
}

impl LzrcProbs {
    fn new() -> Self {
        Self {
            is_match: [2048; 48],
            is_rep: [2048; 12],
            is_rep_g0: [2048; 12],
            is_rep_g1: [2048; 12],
            is_rep_g2: [2048; 12],
            is_rep0_long: [2048; 48],
            lit: vec![2048; 8 * 768],
            pos_slot: [2048; 256],
            spec: [2048; 128],
            align: [2048; 16],
            mc: [2048; 4],
            ml: [2048; 64],
            mm: [2048; 64],
            mh: [2048; 512],
        }
    }
}

#[inline(always)]
fn lzrc_enc_bit(rc: &mut RcEnc, p: &mut u16, bit: bool, sh: u32) {
    let pv = *p as u32;
    rc.encode_bit(bit, pv);
    *p = if bit {
        (pv + ((4096 - pv) >> sh)) as u16
    } else {
        (pv - (pv >> sh)) as u16
    };
}

#[inline(always)]
fn lzrc_dec_bit(rc: &mut RcDec<'_>, p: &mut u16, sh: u32) -> bool {
    let pv = *p as u32;
    let bit = rc.decode_bit(pv);
    *p = if bit {
        (pv + ((4096 - pv) >> sh)) as u16
    } else {
        (pv - (pv >> sh)) as u16
    };
    bit
}

#[inline(always)]
fn lzrc_p_tree(probs: &[u16], val: usize, nbits: u32) -> u32 {
    let mut m = 1usize;
    let mut c = 0u32;
    for i in (0..nbits).rev() {
        let b = ((val >> i) & 1) != 0;
        c += lzrc_price_bit(probs[m], b);
        m = (m << 1) | usize::from(b);
    }
    c
}

#[inline(always)]
fn lzrc_p_rtree(probs: &[u16], val: usize, nbits: u32) -> u32 {
    let mut m = 1usize;
    let mut c = 0u32;
    for i in 0..nbits {
        let b = ((val >> i) & 1) != 0;
        c += lzrc_price_bit(probs[m], b);
        m = (m << 1) | usize::from(b);
    }
    c
}

#[inline(always)]
fn lzrc_enc_tree(rc: &mut RcEnc, probs: &mut [u16], val: usize, nbits: u32, sh: u32) {
    let mut m = 1usize;
    for i in (0..nbits).rev() {
        let b = ((val >> i) & 1) != 0;
        lzrc_enc_bit(rc, &mut probs[m], b, sh);
        m = (m << 1) | usize::from(b);
    }
}

#[inline(always)]
fn lzrc_enc_rtree(rc: &mut RcEnc, probs: &mut [u16], val: usize, nbits: u32, sh: u32) {
    let mut m = 1usize;
    for i in 0..nbits {
        let b = ((val >> i) & 1) != 0;
        lzrc_enc_bit(rc, &mut probs[m], b, sh);
        m = (m << 1) | usize::from(b);
    }
}

#[inline(always)]
fn lzrc_dec_tree(rc: &mut RcDec<'_>, probs: &mut [u16], nbits: u32, sh: u32) -> usize {
    let mut m = 1usize;
    for _ in 0..nbits {
        let b = lzrc_dec_bit(rc, &mut probs[m], sh);
        m = (m << 1) | usize::from(b);
    }
    m - (1 << nbits)
}

#[inline(always)]
fn lzrc_dec_rtree(rc: &mut RcDec<'_>, probs: &mut [u16], nbits: u32, sh: u32) -> usize {
    let mut m = 1usize;
    let mut v = 0usize;
    for i in 0..nbits {
        let b = lzrc_dec_bit(rc, &mut probs[m], sh);
        m = (m << 1) | usize::from(b);
        v |= usize::from(b) << i;
    }
    v
}

struct LzrcPriceCache {
    len_rel: [[u32; LZRC_MAX_LEN + 1]; 8],
    slot_p: [[u32; 64]; 4],
    align_p: [u32; 16],
    // Indexed by [slot - 4][rem] to avoid overlap between adjacent slots' (base - slot) offsets.
    spec_p: [[u32; 32]; 10],
}

impl LzrcPriceCache {
    fn new() -> Self {
        Self {
            len_rel: [[0; LZRC_MAX_LEN + 1]; 8],
            slot_p: [[0; 64]; 4],
            align_p: [0; 16],
            spec_p: [[0; 32]; 10],
        }
    }

    fn refresh(&mut self, pr: &LzrcProbs) {
        for ir in 0..2 {
            let p_lo = lzrc_price_bit(pr.mc[ir * 2], false);
            let p_mid = lzrc_price_bit(pr.mc[ir * 2], true) + lzrc_price_bit(pr.mc[ir * 2 + 1], false);
            let p_hi = lzrc_price_bit(pr.mc[ir * 2], true) + lzrc_price_bit(pr.mc[ir * 2 + 1], true);
            let mut hi = [0u32; 256];
            let mh = &pr.mh[ir * 256..][..256];
            for (l, slot) in hi.iter_mut().enumerate() {
                *slot = p_hi + lzrc_p_tree(mh, l, 8);
            }
            for ps in 0..4 {
                let row = &mut self.len_rel[ir * 4 + ps];
                let ml = &pr.ml[(ir * 4 + ps) * 8..][..8];
                let mm = &pr.mm[(ir * 4 + ps) * 8..][..8];
                for l in 0..8 {
                    row[l + 2] = p_lo + lzrc_p_tree(ml, l, 3);
                    row[l + 10] = p_mid + lzrc_p_tree(mm, l, 3);
                }
                row[18..=LZRC_MAX_LEN].copy_from_slice(&hi);
            }
        }
        for lctx in 0..4 {
            let tab = pr.ps_tbl(lctx);
            for s in 0..64 {
                self.slot_p[lctx][s] = lzrc_p_tree(tab, s, 6);
            }
        }
        for (r, slot) in self.align_p.iter_mut().enumerate() {
            *slot = lzrc_p_rtree(&pr.align, r, 4);
        }
        for s in 4..14usize {
            let fbits = (s >> 1) - 1;
            let base = (2 | (s & 1)) << fbits;
            let sp = &pr.spec[(base - s)..];
            for rem in 0..(1usize << fbits) {
                self.spec_p[s - 4][rem] = lzrc_p_rtree(sp, rem, fbits as u32);
            }
        }
    }

    #[inline(always)]
    fn price_dist(&self, dist: usize, lctx: usize) -> u32 {
        let d0 = dist - 1;
        let slot = lzrc_pos_slot(d0);
        let mut c = self.slot_p[lctx][slot];
        if slot >= 4 {
            let fbits = (slot >> 1) - 1;
            let base = (2 | (slot & 1)) << fbits;
            let rem = d0 - base;
            if slot < 14 {
                c += self.spec_p[slot - 4][rem];
            } else {
                c += ((fbits - 4) as u32) * 64 + self.align_p[rem & 15];
            }
        }
        c
    }
}

impl LzrcProbs {
    #[inline(always)]
    fn ps_tbl(&self, lctx: usize) -> &[u16] {
        &self.pos_slot[lctx * 64..][..64]
    }
}

#[inline(always)]
fn lzrc_price_lit(pr: &LzrcProbs, state: usize, prev: u8, b: u8, mb: u8) -> u32 {
    let sub = ((prev >> 5) as usize) * 768;
    let mut sym = 1usize;
    let mut c = 0u32;
    if state < 7 {
        for i in (0..8).rev() {
            let bit = ((b >> i) & 1) != 0;
            c += lzrc_price_bit(pr.lit[sub + sym], bit);
            sym = (sym << 1) | usize::from(bit);
        }
    } else {
        let mut matched = true;
        for i in (0..8).rev() {
            let bit = ((b >> i) & 1) != 0;
            if matched {
                let mbit = ((mb >> i) & 1) as usize;
                c += lzrc_price_bit(pr.lit[sub + ((1 + mbit) << 8) + sym], bit);
                if bit != (mbit != 0) {
                    matched = false;
                }
            } else {
                c += lzrc_price_bit(pr.lit[sub + sym], bit);
            }
            sym = (sym << 1) | usize::from(bit);
        }
    }
    c
}

fn lzrc_emit_op(
    rc: &mut RcEnc,
    pr: &mut LzrcProbs,
    input: &[u8],
    pos: usize,
    len: usize,
    dist: usize,
    rep_i: i8,
    state: &mut usize,
    rep: &mut [usize; 4],
    sh: u32,
) {
    let ps = pos & 3;
    if rep_i == -2 {
        lzrc_enc_bit(rc, &mut pr.is_match[*state * 4 + ps], false, sh);
        let prev = if pos > 0 { input[pos - 1] } else { 0 };
        let sub = ((prev >> 5) as usize) * 768;
        let b = input[pos];
        if *state < 7 {
            lzrc_enc_tree(rc, &mut pr.lit[sub..sub + 256], b as usize, 8, sh);
        } else {
            let mb = if pos >= rep[0] { input[pos - rep[0]] } else { 0 };
            let mut sym = 1usize;
            let mut matched = true;
            for i in (0..8).rev() {
                let bit = ((b >> i) & 1) != 0;
                if matched {
                    let mbit = ((mb >> i) & 1) as usize;
                    lzrc_enc_bit(rc, &mut pr.lit[sub + ((1 + mbit) << 8) + sym], bit, sh);
                    if bit != (mbit != 0) {
                        matched = false;
                    }
                } else {
                    lzrc_enc_bit(rc, &mut pr.lit[sub + sym], bit, sh);
                }
                sym = (sym << 1) | usize::from(bit);
            }
        }
        *state = lzrc_ns_lit(*state);
    } else if rep_i >= 0 && len == 1 {
        lzrc_enc_bit(rc, &mut pr.is_match[*state * 4 + ps], true, sh);
        lzrc_enc_bit(rc, &mut pr.is_rep[*state], true, sh);
        lzrc_enc_bit(rc, &mut pr.is_rep_g0[*state], false, sh);
        lzrc_enc_bit(rc, &mut pr.is_rep0_long[*state * 4 + ps], false, sh);
        *state = lzrc_ns_srep(*state);
    } else if rep_i >= 0 {
        lzrc_enc_bit(rc, &mut pr.is_match[*state * 4 + ps], true, sh);
        lzrc_enc_bit(rc, &mut pr.is_rep[*state], true, sh);
        match rep_i {
            0 => {
                lzrc_enc_bit(rc, &mut pr.is_rep_g0[*state], false, sh);
                lzrc_enc_bit(rc, &mut pr.is_rep0_long[*state * 4 + ps], true, sh);
            }
            1 => {
                lzrc_enc_bit(rc, &mut pr.is_rep_g0[*state], true, sh);
                lzrc_enc_bit(rc, &mut pr.is_rep_g1[*state], false, sh);
                let d = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
            }
            2 => {
                lzrc_enc_bit(rc, &mut pr.is_rep_g0[*state], true, sh);
                lzrc_enc_bit(rc, &mut pr.is_rep_g1[*state], true, sh);
                lzrc_enc_bit(rc, &mut pr.is_rep_g2[*state], false, sh);
                let d = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
            }
            _ => {
                lzrc_enc_bit(rc, &mut pr.is_rep_g0[*state], true, sh);
                lzrc_enc_bit(rc, &mut pr.is_rep_g1[*state], true, sh);
                lzrc_enc_bit(rc, &mut pr.is_rep_g2[*state], true, sh);
                let d = rep[3];
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
            }
        }
        let l = len - 2;
        if l < 8 {
            lzrc_enc_bit(rc, &mut pr.mc[2], false, sh);
            lzrc_enc_tree(rc, &mut pr.ml[(4 + ps) * 8..][..8], l, 3, sh);
        } else if l < 16 {
            lzrc_enc_bit(rc, &mut pr.mc[2], true, sh);
            lzrc_enc_bit(rc, &mut pr.mc[3], false, sh);
            lzrc_enc_tree(rc, &mut pr.mm[(4 + ps) * 8..][..8], l - 8, 3, sh);
        } else {
            lzrc_enc_bit(rc, &mut pr.mc[2], true, sh);
            lzrc_enc_bit(rc, &mut pr.mc[3], true, sh);
            lzrc_enc_tree(rc, &mut pr.mh[256..512], l - 16, 8, sh);
        }
        *state = lzrc_ns_rep(*state);
    } else {
        lzrc_enc_bit(rc, &mut pr.is_match[*state * 4 + ps], true, sh);
        lzrc_enc_bit(rc, &mut pr.is_rep[*state], false, sh);
        rep[3] = rep[2];
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = dist;
        let l = len - 2;
        if l < 8 {
            lzrc_enc_bit(rc, &mut pr.mc[0], false, sh);
            lzrc_enc_tree(rc, &mut pr.ml[ps * 8..][..8], l, 3, sh);
        } else if l < 16 {
            lzrc_enc_bit(rc, &mut pr.mc[0], true, sh);
            lzrc_enc_bit(rc, &mut pr.mc[1], false, sh);
            lzrc_enc_tree(rc, &mut pr.mm[ps * 8..][..8], l - 8, 3, sh);
        } else {
            lzrc_enc_bit(rc, &mut pr.mc[0], true, sh);
            lzrc_enc_bit(rc, &mut pr.mc[1], true, sh);
            lzrc_enc_tree(rc, &mut pr.mh[..256], l - 16, 8, sh);
        }
        let lctx = l.min(3);
        let d0 = dist - 1;
        let slot = lzrc_pos_slot(d0);
        lzrc_enc_tree(rc, &mut pr.pos_slot[lctx * 64..][..64], slot, 6, sh);
        if slot >= 4 {
            let fbits = (slot >> 1) - 1;
            let base = (2 | (slot & 1)) << fbits;
            let rem = d0 - base;
            if slot < 14 {
                lzrc_enc_rtree(rc, &mut pr.spec[(base - slot)..], rem, fbits as u32, sh);
            } else {
                rc.encode_direct((rem >> 4) as u32, (fbits - 4) as u32);
                lzrc_enc_rtree(rc, &mut pr.align, rem & 15, 4, sh);
            }
        }
        *state = lzrc_ns_match(*state);
    }
}

#[inline(always)]
fn lzrc_match_len(inp: &[u8], a: usize, b: usize, lim: usize) -> usize {
    let mut m = 0usize;
    while m + 8 <= lim {
        let wa = u64::from_le_bytes(inp[a + m..a + m + 8].try_into().unwrap());
        let wb = u64::from_le_bytes(inp[b + m..b + m + 8].try_into().unwrap());
        if wa != wb {
            return m + ((wa ^ wb).trailing_zeros() >> 3) as usize;
        }
        m += 8;
    }
    while m < lim && inp[a + m] == inp[b + m] {
        m += 1;
    }
    m
}

fn lzrc_encode(input: &[u8], depth: usize, fast_mode: bool) -> Vec<u8> {
    let n = input.len();
    let sh = if n < 128 * 1024 { 4u32 } else { 5u32 };
    let fast_skip = if fast_mode { 48usize } else { 64usize };
    let depth3 = if n <= 128 * 1024 { (depth / 3).max(8) } else { 6 };
    let d3_cap = if n <= 128 * 1024 { 24usize } else { 12usize };
    let h4_bits = ((usize::BITS - n.max(256).leading_zeros()) + 2).clamp(10, 20);
    let h3_bits = ((usize::BITS - n.max(256).leading_zeros()) + 1).clamp(10, 17);
    let h4_sh = 32 - h4_bits;
    let h3_sh = 32 - h3_bits;
    let mut head4 = vec![u32::MAX; 1 << h4_bits];
    let mut head3 = vec![u32::MAX; 1 << h3_bits];
    let mut chain3 = vec![u32::MAX; n];
    let mut head2 = vec![u32::MAX; 1 << 16];
    // Binary-tree match finder (BT4): left = son[pos * 2], right = son[pos * 2 + 1].
    let mut son = vec![u32::MAX; n * 2];
    let mut pr = LzrcProbs::new();
    let mut pc = LzrcPriceCache::new();
    let mut rc = RcEnc::with_capacity(n / 3 + 64);
    let mut rep = [1usize; 4];
    let mut state = 0usize;

    #[derive(Clone, Copy)]
    struct Node {
        price: u32,
        prev: u16,
        dist: u32,
        rep_i: i8,
        state: u8,
        reps: [u32; 4],
    }
    let mut dp = vec![
        Node {
            price: u32::MAX / 2,
            prev: 0,
            dist: 0,
            rep_i: -1,
            state: 0,
            reps: [1; 4],
        };
        LZRC_OPT + LZRC_MAX_LEN + 4
    ];
    let mut matches: Vec<(usize, usize)> = Vec::with_capacity(64);
    let mut ops: Vec<(u16, u32, i8)> = Vec::with_capacity(LZRC_OPT);
    let mut pos = 0usize;
    let mut last_ins = 0usize;

    while pos < n {
        pc.refresh(&pr);
        let lim_blk = (n - pos).min(LZRC_OPT);
        for d in &mut dp[..=lim_blk] {
            d.price = u32::MAX / 2;
        }
        dp[0] = Node {
            price: 0,
            prev: 0,
            dist: 0,
            rep_i: -1,
            state: state as u8,
            reps: [rep[0] as u32, rep[1] as u32, rep[2] as u32, rep[3] as u32],
        };
        let mut dp_end = lim_blk;
        let mut p = 0usize;
        let mut tail_op: Option<(usize, usize, i8)> = None;
        while p < dp_end {
            if dp[p].price >= u32::MAX / 2 {
                p += 1;
                continue;
            }
            let gp = pos + p;
            while last_ins < gp {
                if last_ins + 3 <= n {
                    let w = (input[last_ins] as u32)
                        | ((input[last_ins + 1] as u32) << 8)
                        | ((input[last_ins + 2] as u32) << 16);
                    let h = (w.wrapping_mul(0x9E37_79B1) >> h3_sh) as usize;
                    chain3[last_ins] = head3[h];
                    head3[h] = last_ins as u32;
                }
                if last_ins + 2 <= n {
                    let hh = u16::from_le_bytes([input[last_ins], input[last_ins + 1]]) as usize;
                    head2[hh] = last_ins as u32;
                }
                last_ins += 1;
            }
            let st = dp[p].state as usize;
            let reps = dp[p].reps;
            let ps = gp & 3;
            let base_p = dp[p].price;
            let prev_b = if gp > 0 { input[gp - 1] } else { 0 };
            let mb = if gp >= reps[0] as usize {
                input[gp - reps[0] as usize]
            } else {
                0
            };

            let p_lit_m = lzrc_price_bit(pr.is_match[st * 4 + ps], false);
            let lc = base_p + p_lit_m + lzrc_price_lit(&pr, st, prev_b, input[gp], mb);
            if lc < dp[p + 1].price {
                dp[p + 1] = Node {
                    price: lc,
                    prev: p as u16,
                    dist: 0,
                    rep_i: -2,
                    state: lzrc_ns_lit(st) as u8,
                    reps,
                };
            }
            let p_m = lzrc_price_bit(pr.is_match[st * 4 + ps], true);
            let p_r = p_m + lzrc_price_bit(pr.is_rep[st], true);
            if gp >= reps[0] as usize && input[gp] == mb {
                let c = base_p
                    + p_r
                    + lzrc_price_bit(pr.is_rep_g0[st], false)
                    + lzrc_price_bit(pr.is_rep0_long[st * 4 + ps], false);
                if c < dp[p + 1].price {
                    dp[p + 1] = Node {
                        price: c,
                        prev: p as u16,
                        dist: reps[0],
                        rep_i: 0,
                        state: lzrc_ns_srep(st) as u8,
                        reps,
                    };
                }
            }
            let mlim = (n - gp).min(LZRC_MAX_LEN);
            let mut max_rep = 0usize;
            let rep_lp = &pc.len_rel[4 + ps];
            for (ri, &d_u32) in reps.iter().enumerate() {
                let d = d_u32 as usize;
                if d > gp {
                    continue;
                }
                let m = lzrc_match_len(input, gp - d, gp, mlim);
                if m < 2 {
                    continue;
                }
                if m > max_rep {
                    max_rep = m;
                }
                if m >= fast_skip && p == 0 {
                    dp_end = 0;
                    tail_op = Some((m, d, ri as i8));
                    break;
                }
                let rh = match ri {
                    0 => {
                        p_r + lzrc_price_bit(pr.is_rep_g0[st], false)
                            + lzrc_price_bit(pr.is_rep0_long[st * 4 + ps], true)
                    }
                    1 => {
                        p_r + lzrc_price_bit(pr.is_rep_g0[st], true)
                            + lzrc_price_bit(pr.is_rep_g1[st], false)
                    }
                    2 => {
                        p_r + lzrc_price_bit(pr.is_rep_g0[st], true)
                            + lzrc_price_bit(pr.is_rep_g1[st], true)
                            + lzrc_price_bit(pr.is_rep_g2[st], false)
                    }
                    _ => {
                        p_r + lzrc_price_bit(pr.is_rep_g0[st], true)
                            + lzrc_price_bit(pr.is_rep_g1[st], true)
                            + lzrc_price_bit(pr.is_rep_g2[st], true)
                    }
                };
                let mut nr = reps;
                if ri == 1 {
                    nr[1] = nr[0];
                    nr[0] = d_u32;
                } else if ri == 2 {
                    nr[2] = nr[1];
                    nr[1] = nr[0];
                    nr[0] = d_u32;
                } else if ri == 3 {
                    nr[3] = nr[2];
                    nr[2] = nr[1];
                    nr[1] = nr[0];
                    nr[0] = d_u32;
                }
                let nst = lzrc_ns_rep(st) as u8;
                let max_t = m.min(dp_end - p);
                for l in 2..=max_t {
                    if fast_mode && max_t > 24 && l > 18 && l + 1 < max_t {
                        continue;
                    }
                    let c = base_p + rh + rep_lp[l];
                    if c < dp[p + l].price {
                        dp[p + l] = Node {
                            price: c,
                            prev: p as u16,
                            dist: d_u32,
                            rep_i: ri as i8,
                            state: nst,
                            reps: nr,
                        };
                    }
                }
            }
            if tail_op.is_some() {
                break;
            }
            if max_rep < fast_skip && mlim >= 2 {
                matches.clear();
                let mut best_l = 1usize;
                let hh2 = u16::from_le_bytes([input[gp], input[gp + 1]]) as usize;
                let c2 = head2[hh2];
                if c2 != u32::MAX && gp - c2 as usize <= 65536 {
                    let cu = c2 as usize;
                    let m = lzrc_match_len(input, cu, gp, mlim);
                    if m > best_l {
                        matches.push((m, gp - cu));
                        best_l = m;
                    }
                }
                if mlim >= 3 && best_l < d3_cap {
                    let w3 = (input[gp] as u32)
                        | ((input[gp + 1] as u32) << 8)
                        | ((input[gp + 2] as u32) << 16);
                    let h = (w3.wrapping_mul(0x9E37_79B1) >> h3_sh) as usize;
                    let mut cur = head3[h];
                    let mut stp = 0usize;
                    while cur != u32::MAX && stp < depth3 {
                        let c = cur as usize;
                        let d = gp - c;
                        if d > 262_144 {
                            break;
                        }
                        let chk = best_l.min(mlim - 1);
                        if input[c + chk] == input[gp + chk] {
                            let m = lzrc_match_len(input, c, gp, mlim);
                            if m > best_l {
                                matches.push((m, d));
                                best_l = m;
                                if m >= LZRC_MAX_LEN {
                                    break;
                                }
                            }
                        }
                        cur = chain3[c];
                        stp += 1;
                    }
                }
                if mlim >= 4 && best_l < mlim && last_ins == gp {
                    let w4 = u32::from_le_bytes(input[gp..gp + 4].try_into().unwrap());
                    let h = (w4.wrapping_mul(0x9E37_79B1) >> h4_sh) as usize;
                    let mut cur = head4[h];
                    head4[h] = gp as u32;
                    let mut ptr0 = gp * 2;
                    let mut ptr1 = gp * 2 + 1;
                    let mut len0 = 0usize;
                    let mut len1 = 0usize;
                    let mut rem_d = depth;
                    loop {
                        if cur == u32::MAX || rem_d == 0 || gp - (cur as usize) > LZRC_WIN {
                            son[ptr0] = u32::MAX;
                            son[ptr1] = u32::MAX;
                            break;
                        }
                        rem_d -= 1;
                        let cu = cur as usize;
                        let mut l = len0.min(len1);
                        l += lzrc_match_len(input, cu + l, gp + l, mlim - l);
                        if l > best_l {
                            matches.push((l, gp - cu));
                            best_l = l;
                            if l >= mlim {
                                son[ptr1] = son[cu * 2 + 1];
                                son[ptr0] = son[cu * 2];
                                break;
                            }
                        }
                        if input[cu + l] < input[gp + l] {
                            son[ptr0] = cur;
                            ptr0 = cu * 2 + 1;
                            cur = son[ptr0];
                            len0 = l;
                        } else {
                            son[ptr1] = cur;
                            ptr1 = cu * 2;
                            cur = son[ptr1];
                            len1 = l;
                        }
                    }
                    let w3 = (input[gp] as u32)
                        | ((input[gp + 1] as u32) << 8)
                        | ((input[gp + 2] as u32) << 16);
                    let h = (w3.wrapping_mul(0x9E37_79B1) >> h3_sh) as usize;
                    chain3[gp] = head3[h];
                    head3[h] = gp as u32;
                    head2[hh2] = gp as u32;
                    last_ins = gp + 1;
                }
                if p == 0 && best_l >= fast_skip {
                    if let Some(&(ml, md)) = matches.last() {
                        dp_end = 0;
                        tail_op = Some((ml, md, -1));
                        break;
                    }
                }
                if !matches.is_empty() {
                    let mh = p_m + lzrc_price_bit(pr.is_rep[st], false);
                    let m_lp = &pc.len_rel[ps];
                    let nst = lzrc_ns_match(st) as u8;
                    let base_r = [0u32, reps[0], reps[1], reps[2]];
                    let mut prev_l = 1usize;
                    for &(mlen, md) in &matches {
                        let mut nrr = base_r;
                        nrr[0] = md as u32;
                        let max_t = mlen.min(dp_end - p);
                        let d_price_3 = mh + pc.price_dist(md, 3);
                        for l in (prev_l + 1).max(2)..=max_t {
                            if fast_mode && max_t > 24 && l > 18 && l + 1 < max_t {
                                continue;
                            }
                            let d_price = if l < 5 {
                                mh + pc.price_dist(md, l - 2)
                            } else {
                                d_price_3
                            };
                            let c = base_p + m_lp[l] + d_price;
                            if c < dp[p + l].price {
                                dp[p + l] = Node {
                                    price: c,
                                    prev: p as u16,
                                    dist: md as u32,
                                    rep_i: -1,
                                    state: nst,
                                    reps: nrr,
                                };
                            }
                        }
                        prev_l = mlen;
                    }
                }
            }
            p += 1;
        }
        ops.clear();
        let mut cur = dp_end;
        while cur > 0 {
            let nd = dp[cur];
            ops.push(((cur - nd.prev as usize) as u16, nd.dist, nd.rep_i));
            cur = nd.prev as usize;
        }
        ops.reverse();
        for &(len_u, dist, rep_i) in &ops {
            let len = len_u as usize;
            lzrc_emit_op(
                &mut rc,
                &mut pr,
                input,
                pos,
                len,
                dist as usize,
                rep_i,
                &mut state,
                &mut rep,
                sh,
            );
            pos += len;
        }
        if let Some((ml, md, ri)) = tail_op {
            lzrc_emit_op(&mut rc, &mut pr, input, pos, ml, md, ri, &mut state, &mut rep, sh);
            pos += ml;
        }
    }
    rc.finish()
}

fn lzrc_decode(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let sh = if expected_len < 128 * 1024 { 4u32 } else { 5u32 };
    let mut pr = LzrcProbs::new();
    let mut rc = RcDec::new(src)?;
    let mut out = vec![0u8; expected_len];
    let mut rep = [1usize; 4];
    let mut state = 0usize;
    let mut pos = 0usize;
    let safe_lim = src.len().saturating_sub(64);

    // Local-register mispredict-free fast path (max 62 bytes renorm/op for fbits <= 22: 2+2+4+16+12+18+8).
    {
        let mut range = rc.range;
        let mut code = rc.code;
        let mut rpos = rc.pos;
        let data = rc.data;
        macro_rules! dbit {
            ($prob:expr) => {{
                let pv = $prob as u32;
                let bound = (range >> PROB_BITS) * pv;
                let is_one = code < bound;
                let nr = if is_one { bound } else { range - bound };
                let nc = if is_one { code } else { code - bound };
                $prob = (if is_one {
                    pv + ((4096 - pv) >> sh)
                } else {
                    pv - (pv >> sh)
                }) as u16;
                if nr < RC_TOP {
                    let b0 = data[rpos] as u32;
                    rpos += 1;
                    let mut c1 = (nc << 8) | b0;
                    let mut r1 = nr << 8;
                    if r1 < RC_TOP {
                        let b1 = data[rpos] as u32;
                        rpos += 1;
                        c1 = (c1 << 8) | b1;
                        r1 <<= 8;
                    }
                    code = c1;
                    range = r1;
                } else {
                    code = nc;
                    range = nr;
                }
                usize::from(is_one)
            }};
        }
        macro_rules! ddir {
            ($nbits:expr) => {{
                let mut v = 0usize;
                for _ in 0..$nbits {
                    let r = range >> 1;
                    let is_ge = code >= r;
                    let c = if is_ge { code - r } else { code };
                    v = (v << 1) | usize::from(is_ge);
                    if r < RC_TOP {
                        let b0 = data[rpos] as u32;
                        rpos += 1;
                        code = (c << 8) | b0;
                        range = r << 8;
                    } else {
                        code = c;
                        range = r;
                    }
                }
                v
            }};
        }
        while pos < expected_len && rpos < safe_lim {
            let ps = pos & 3;
            if dbit!(pr.is_match[state * 4 + ps]) == 0 {
                let prev = if pos > 0 { out[pos - 1] } else { 0 };
                let sub = ((prev >> 5) as usize) * 768;
                let lit = &mut pr.lit[sub..sub + 768];
                let sym = if state < 7 {
                    let mut m = 1usize;
                    m = (m << 1) | dbit!(lit[m]);
                    m = (m << 1) | dbit!(lit[m]);
                    m = (m << 1) | dbit!(lit[m]);
                    m = (m << 1) | dbit!(lit[m]);
                    m = (m << 1) | dbit!(lit[m]);
                    m = (m << 1) | dbit!(lit[m]);
                    m = (m << 1) | dbit!(lit[m]);
                    m = (m << 1) | dbit!(lit[m]);
                    m - 256
                } else {
                    let mb = if pos >= rep[0] { out[pos - rep[0]] } else { 0 };
                    let mut m = 1usize;
                    let mut matched = true;
                    for i in (0..8).rev() {
                        let b = if matched {
                            let mbit = ((mb >> i) & 1) as usize;
                            let bit = dbit!(lit[((1 + mbit) << 8) + m]);
                            if bit != mbit {
                                matched = false;
                            }
                            bit
                        } else {
                            dbit!(lit[m])
                        };
                        m = (m << 1) | b;
                    }
                    m - 256
                };
                out[pos] = sym as u8;
                pos += 1;
                state = lzrc_ns_lit(state);
            } else {
                let len = if dbit!(pr.is_rep[state]) != 0 {
                    if dbit!(pr.is_rep_g0[state]) == 0 {
                        if dbit!(pr.is_rep0_long[state * 4 + ps]) == 0 {
                            if rep[0] == 0 || rep[0] > pos {
                                return Err("bwt_cm lzrc invalid short rep0".to_string());
                            }
                            out[pos] = out[pos - rep[0]];
                            pos += 1;
                            state = lzrc_ns_srep(state);
                            continue;
                        }
                    } else if dbit!(pr.is_rep_g1[state]) == 0 {
                        rep.swap(0, 1);
                    } else if dbit!(pr.is_rep_g2[state]) == 0 {
                        let d = rep[2];
                        rep[2] = rep[1];
                        rep[1] = rep[0];
                        rep[0] = d;
                    } else {
                        let d = rep[3];
                        rep[3] = rep[2];
                        rep[2] = rep[1];
                        rep[1] = rep[0];
                        rep[0] = d;
                    }
                    let l = if dbit!(pr.mc[2]) == 0 {
                        let mut m = 1usize;
                        let t = &mut pr.ml[(4 + ps) * 8..][..8];
                        m = (m << 1) | dbit!(t[m]);
                        m = (m << 1) | dbit!(t[m]);
                        m = (m << 1) | dbit!(t[m]);
                        m - 8
                    } else if dbit!(pr.mc[3]) == 0 {
                        let mut m = 1usize;
                        let t = &mut pr.mm[(4 + ps) * 8..][..8];
                        m = (m << 1) | dbit!(t[m]);
                        m = (m << 1) | dbit!(t[m]);
                        m = (m << 1) | dbit!(t[m]);
                        m
                    } else {
                        let mut m = 1usize;
                        let t = &mut pr.mh[256..512];
                        for _ in 0..8 {
                            m = (m << 1) | dbit!(t[m]);
                        }
                        16 + m - 256
                    };
                    state = lzrc_ns_rep(state);
                    l + 2
                } else {
                    let l = if dbit!(pr.mc[0]) == 0 {
                        let mut m = 1usize;
                        let t = &mut pr.ml[ps * 8..][..8];
                        m = (m << 1) | dbit!(t[m]);
                        m = (m << 1) | dbit!(t[m]);
                        m = (m << 1) | dbit!(t[m]);
                        m - 8
                    } else if dbit!(pr.mc[1]) == 0 {
                        let mut m = 1usize;
                        let t = &mut pr.mm[ps * 8..][..8];
                        m = (m << 1) | dbit!(t[m]);
                        m = (m << 1) | dbit!(t[m]);
                        m = (m << 1) | dbit!(t[m]);
                        m
                    } else {
                        let mut m = 1usize;
                        let t = &mut pr.mh[..256];
                        for _ in 0..8 {
                            m = (m << 1) | dbit!(t[m]);
                        }
                        16 + m - 256
                    };
                    let lctx = l.min(3);
                    let mut m = 1usize;
                    let t = &mut pr.pos_slot[lctx * 64..][..64];
                    m = (m << 1) | dbit!(t[m]);
                    m = (m << 1) | dbit!(t[m]);
                    m = (m << 1) | dbit!(t[m]);
                    m = (m << 1) | dbit!(t[m]);
                    m = (m << 1) | dbit!(t[m]);
                    m = (m << 1) | dbit!(t[m]);
                    let slot = m - 64;
                    let d0 = if slot < 4 {
                        slot
                    } else {
                        let fbits = (slot >> 1) - 1;
                        if fbits > 22 {
                            return Err("bwt_cm lzrc distance exceeds MAX_LZRC_BLOCK_SIZE".to_string());
                        }
                        let base = (2 | (slot & 1)) << fbits;
                        let rem = if slot < 14 {
                            let mut m = 1usize;
                            let mut v = 0usize;
                            let sp = &mut pr.spec[(base - slot)..];
                            for i in 0..fbits {
                                let b = dbit!(sp[m]);
                                m = (m << 1) | b;
                                v |= b << i;
                            }
                            v
                        } else {
                            let hi = ddir!((fbits - 4) as u32) << 4;
                            let mut m = 1usize;
                            let mut v = 0usize;
                            let b0 = dbit!(pr.align[m]); m = (m << 1) | b0; v |= b0;
                            let b1 = dbit!(pr.align[m]); m = (m << 1) | b1; v |= b1 << 1;
                            let b2 = dbit!(pr.align[m]); m = (m << 1) | b2; v |= b2 << 2;
                            let b3 = dbit!(pr.align[m]); v |= b3 << 3;
                            hi | v
                        };
                        base + rem
                    };
                    let dist = d0
                        .checked_add(1)
                        .ok_or_else(|| "bwt_cm lzrc dist overflow".to_string())?;
                    rep[3] = rep[2];
                    rep[2] = rep[1];
                    rep[1] = rep[0];
                    rep[0] = dist;
                    state = lzrc_ns_match(state);
                    l + 2
                };
                let d = rep[0];
                let next_pos = pos
                    .checked_add(len)
                    .filter(|&np| np <= expected_len)
                    .ok_or_else(|| "bwt_cm lzrc match exceeds output".to_string())?;
                if d == 0 || d > pos {
                    return Err("bwt_cm lzrc invalid match distance".to_string());
                }
                if d >= len {
                    out.copy_within(pos - d..pos - d + len, pos);
                } else {
                    for k in 0..len {
                        out[pos + k] = out[pos - d + k];
                    }
                }
                pos = next_pos;
            }
        }
        rc.range = range;
        rc.code = code;
        rc.pos = rpos;
    }

    while pos < expected_len {
        let ps = pos & 3;
        if !lzrc_dec_bit(&mut rc, &mut pr.is_match[state * 4 + ps], sh) {
            let prev = if pos > 0 { out[pos - 1] } else { 0 };
            let sub = ((prev >> 5) as usize) * 768;
            let sym = if state < 7 {
                lzrc_dec_tree(&mut rc, &mut pr.lit[sub..sub + 256], 8, sh)
            } else {
                let mb = if pos >= rep[0] { out[pos - rep[0]] } else { 0 };
                let mut m = 1usize;
                let mut matched = true;
                for i in (0..8).rev() {
                    let bit = if matched {
                        let mbit = ((mb >> i) & 1) as usize;
                        let b = lzrc_dec_bit(&mut rc, &mut pr.lit[sub + ((1 + mbit) << 8) + m], sh);
                        if b != (mbit != 0) {
                            matched = false;
                        }
                        b
                    } else {
                        lzrc_dec_bit(&mut rc, &mut pr.lit[sub + m], sh)
                    };
                    m = (m << 1) | usize::from(bit);
                }
                m - 256
            };
            out[pos] = sym as u8;
            pos += 1;
            state = lzrc_ns_lit(state);
        } else {
            let len = if lzrc_dec_bit(&mut rc, &mut pr.is_rep[state], sh) {
                if !lzrc_dec_bit(&mut rc, &mut pr.is_rep_g0[state], sh) {
                    if !lzrc_dec_bit(&mut rc, &mut pr.is_rep0_long[state * 4 + ps], sh) {
                        if rep[0] == 0 || rep[0] > pos {
                            return Err("bwt_cm lzrc invalid short rep0".to_string());
                        }
                        out[pos] = out[pos - rep[0]];
                        pos += 1;
                        state = lzrc_ns_srep(state);
                        if rc.overread > 4 {
                            return Err("bwt_cm lzrc stream truncated".to_string());
                        }
                        continue;
                    }
                } else if !lzrc_dec_bit(&mut rc, &mut pr.is_rep_g1[state], sh) {
                    let d = rep[1];
                    rep[1] = rep[0];
                    rep[0] = d;
                } else if !lzrc_dec_bit(&mut rc, &mut pr.is_rep_g2[state], sh) {
                    let d = rep[2];
                    rep[2] = rep[1];
                    rep[1] = rep[0];
                    rep[0] = d;
                } else {
                    let d = rep[3];
                    rep[3] = rep[2];
                    rep[2] = rep[1];
                    rep[1] = rep[0];
                    rep[0] = d;
                }
                let l = if !lzrc_dec_bit(&mut rc, &mut pr.mc[2], sh) {
                    lzrc_dec_tree(&mut rc, &mut pr.ml[(4 + ps) * 8..][..8], 3, sh)
                } else if !lzrc_dec_bit(&mut rc, &mut pr.mc[3], sh) {
                    8 + lzrc_dec_tree(&mut rc, &mut pr.mm[(4 + ps) * 8..][..8], 3, sh)
                } else {
                    16 + lzrc_dec_tree(&mut rc, &mut pr.mh[256..512], 8, sh)
                };
                state = lzrc_ns_rep(state);
                l + 2
            } else {
                let l = if !lzrc_dec_bit(&mut rc, &mut pr.mc[0], sh) {
                    lzrc_dec_tree(&mut rc, &mut pr.ml[ps * 8..][..8], 3, sh)
                } else if !lzrc_dec_bit(&mut rc, &mut pr.mc[1], sh) {
                    8 + lzrc_dec_tree(&mut rc, &mut pr.mm[ps * 8..][..8], 3, sh)
                } else {
                    16 + lzrc_dec_tree(&mut rc, &mut pr.mh[..256], 8, sh)
                };
                let lctx = l.min(3);
                let slot = lzrc_dec_tree(&mut rc, &mut pr.pos_slot[lctx * 64..][..64], 6, sh);
                let d0 = if slot < 4 {
                    slot
                } else {
                    let fbits = (slot >> 1) - 1;
                    let base = (2 | (slot & 1)) << fbits;
                    let rem = if slot < 14 {
                        lzrc_dec_rtree(&mut rc, &mut pr.spec[(base - slot)..], fbits as u32, sh)
                    } else {
                        ((rc.decode_direct((fbits - 4) as u32) as usize) << 4)
                            | lzrc_dec_rtree(&mut rc, &mut pr.align, 4, sh)
                    };
                    base + rem
                };
                let dist = d0
                    .checked_add(1)
                    .ok_or_else(|| "bwt_cm lzrc dist overflow".to_string())?;
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = dist;
                state = lzrc_ns_match(state);
                l + 2
            };
            let d = rep[0];
            let next_pos = pos
                .checked_add(len)
                .filter(|&np| np <= expected_len)
                .ok_or_else(|| "bwt_cm lzrc match exceeds output".to_string())?;
            if d == 0 || d > pos {
                return Err("bwt_cm lzrc invalid match distance".to_string());
            }
            if d >= len {
                out.copy_within(pos - d..pos - d + len, pos);
            } else {
                for k in 0..len {
                    out[pos + k] = out[pos - d + k];
                }
            }
            pos = next_pos;
        }
        if rc.overread > 4 {
            return Err("bwt_cm lzrc stream truncated".to_string());
        }
    }
    rc.finish()?;
    Ok(out)
}

/// Fast zero-alloc check for significant 12-byte exact repeat density (`>= 12%` matched bytes
/// across sampled 32 KiB windows). Separates logs, minified JS/CSS, and template HTML (where
/// `BLK_LZRC` beats MTF-0 BWT) from prose/multilingual text (where BWT dominates).
fn has_mid_lz_density(block: &[u8]) -> bool {
    if block.len() < 4096 {
        return false;
    }
    let mut ht = [u32::MAX; 4096];
    let mut matched = 0usize;
    let mut scanned = 0usize;
    let starts: &[usize] = if block.len() <= 64 * 1024 {
        &[0]
    } else {
        &[0, block.len() / 2 - 16 * 1024]
    };
    let slice_len = block.len().min(32 * 1024);
    for &st in starts {
        ht.fill(u32::MAX);
        let chunk = &block[st..st + slice_len];
        let mut i = 0usize;
        while i + 12 <= chunk.len() {
            let w = u32::from_le_bytes([chunk[i], chunk[i + 1], chunk[i + 2], chunk[i + 3]]);
            let h = ((w.wrapping_mul(0x9E37_79B1)) >> 20) as usize;
            let cand = ht[h];
            ht[h] = i as u32;
            if cand != u32::MAX {
                let c = cand as usize;
                if chunk[c..c + 12] == chunk[i..i + 12] {
                    let mut m = 12usize;
                    while i + m < chunk.len() && chunk[c + m] == chunk[i + m] && m < 128 {
                        m += 1;
                    }
                    matched += m;
                    i += m;
                    continue;
                }
            }
            i += 1;
        }
        scanned += chunk.len();
    }
    scanned > 0 && matched * 100 >= scanned * 12
}

// ---------- block codec & public API ----------

#[inline]
fn hist256(data: &[u8]) -> [u32; 256] {
    let mut h0 = [0u32; 256];
    let mut h1 = [0u32; 256];
    let mut h2 = [0u32; 256];
    let mut h3 = [0u32; 256];
    let mut chunks = data.chunks_exact(4);
    for c in &mut chunks {
        h0[c[0] as usize] += 1;
        h1[c[1] as usize] += 1;
        h2[c[2] as usize] += 1;
        h3[c[3] as usize] += 1;
    }
    for &b in chunks.remainder() {
        h0[b as usize] += 1;
    }
    let mut out = [0u32; 256];
    for i in 0..256 {
        out[i] = h0[i] + h1[i] + h2[i] + h3[i];
    }
    out
}

fn encode_bwt_stage(
    raw_len: usize,
    use_lzp: bool,
    esc: u8,
    stage: &[u8],
    stage_hist: &[u32; 256],
    try_ema: bool,
) -> Vec<u8> {
    let mut present = [0u8; 32];
    let mut alpha = 0usize;
    for (b, &cnt) in stage_hist.iter().enumerate() {
        if cnt > 0 {
            present[b >> 3] |= 1u8 << (b & 7);
            alpha += 1;
        }
    }
    let mut blk = Vec::with_capacity(stage.len() / 2 + 128);
    if alpha == 1 {
        blk.push(BLK_RLE | if use_lzp { FLAG_LZP } else { 0 });
        write_varint(&mut blk, raw_len as u64);
        if use_lzp {
            blk.push(esc);
            write_varint(&mut blk, stage.len() as u64);
        }
        blk.push(stage[0]);
        return blk;
    }

    let (bwt, pid, ckpts) = bwt_forward(stage);
    let rans_bytes = rans_encode_bwt(&bwt, &present, alpha);
    // Evaluate continuous 7-context EMA16 at L10+, on small/medium stages (beats rANS header
    // and static 1/1024-floor cost on CSS/JSON/logs/code), and on strongly collapsed stages.
    let run_ema = try_ema
        || stage.len() <= 512 * 1024
        || rans_bytes.len() * 8 < raw_len;
    let (kind, body) = if run_ema {
        let ema_bytes = ema_encode_bwt(&bwt, &present, alpha);
        // At L9 (`!try_ema`), keep fast 4-way rANS unless EMA16 saves >= 6% (avoids ~5x dec slowdown for 1-2%).
        let pick_ema = if try_ema {
            ema_bytes.len() < rans_bytes.len()
        } else {
            ema_bytes.len() * 100 <= rans_bytes.len() * 94
        };
        if pick_ema {
            (BLK_BWT_EMA, ema_bytes)
        } else {
            (BLK_BWT_RANS, rans_bytes)
        }
    } else {
        (BLK_BWT_RANS, rans_bytes)
    };
    blk.push(kind | if use_lzp { FLAG_LZP } else { 0 });
    write_varint(&mut blk, raw_len as u64);
    if use_lzp {
        blk.push(esc);
        write_varint(&mut blk, stage.len() as u64);
    }
    write_varint(&mut blk, pid as u64);
    for &c in &ckpts {
        write_varint(&mut blk, c as u64);
    }
    blk.extend_from_slice(&present);
    write_varint(&mut blk, body.len() as u64);
    blk.extend_from_slice(&body);
    blk
}

fn encode_block(block: &[u8], level: u8, allow_lzrc: bool, prev_lzrc: bool, out: &mut Vec<u8>) -> bool {
    if block.len() <= 64 {
        out.push(BLK_RAW);
        write_varint(out, block.len() as u64);
        out.extend_from_slice(block);
        return false;
    }
    let hist = hist256(block);
    if hist.iter().filter(|&&c| c > 0).count() == 1 {
        out.push(BLK_RLE);
        write_varint(out, block.len() as u64);
        out.push(block[0]);
        return false;
    }

    let try_ema = level >= 10;
    let lzp_res = lzp_encode(block, &hist, LZP_MIN_MATCH);
    let mut best = match &lzp_res {
        Some((esc, buf)) => {
            let sh = hist256(buf);
            let cand = encode_bwt_stage(block.len(), true, *esc, buf, &sh, try_ema);
            // Extreme LZP collapse (>90%) can hurt BWT RUNA/RUNB on highly repetitive structured files.
            if buf.len() * 10 < block.len() {
                let raw_cand = encode_bwt_stage(block.len(), false, 0, block, &hist, try_ema);
                if raw_cand.len() < cand.len() { raw_cand } else { cand }
            } else {
                cand
            }
        }
        None => encode_bwt_stage(block.len(), false, 0, block, &hist, try_ema),
    };

    let mut chose_lzrc = false;
    if allow_lzrc
        && level >= 9
        && (level >= 10
            || prev_lzrc
            || block.len() <= 256 * 1024
            || (block.len() <= MAX_BLOCK_SIZE && has_mid_lz_density(block)))
    {
        let depth = if level >= 10 { 64 } else { 32 };
        let lz_body = lzrc_encode(block, depth, level < 10);
        let mut lz_blk = Vec::with_capacity(lz_body.len() + 16);
        lz_blk.push(BLK_LZRC);
        write_varint(&mut lz_blk, block.len() as u64);
        write_varint(&mut lz_blk, lz_body.len() as u64);
        lz_blk.extend_from_slice(&lz_body);
        if lz_blk.len() < best.len() {
            best = lz_blk;
            chose_lzrc = true;
        }
    }

    if best.len() < block.len() {
        out.append(&mut best);
        chose_lzrc
    } else {
        out.push(BLK_RAW);
        write_varint(out, block.len() as u64);
        out.extend_from_slice(block);
        false
    }
}

fn block_size_for_level(level: u8) -> usize {
    // Non-power-of-2 sizes prevent 32-way L1D cache-set aliasing across inverse-BWT chains.
    match level {
        0..=6 => 1024 * 1024 - 1021,
        7..=9 => 2 * 1024 * 1024 - 1021,
        _ => MAX_BLOCK_SIZE - 1021,
    }
}

fn encode_stream(input: &[u8], level: u8, wrap: u8, meta: &[u8], allow_lzrc: bool) -> Vec<u8> {
    let bsize = if level >= 9
        && input.len() > 2 * 1024 * 1024 - 1021
        && (input.len() <= MAX_BLOCK_SIZE - 1021 || (allow_lzrc && has_mid_lz_density(input)))
    {
        // Keep ~2.1-4.0 MiB single-file assets and LZ-dense multi-MB streams (e.g. GeoJSON) in 4 MiB blocks.
        MAX_BLOCK_SIZE - 1021
    } else {
        block_size_for_level(level)
    };
    let mut out = Vec::with_capacity(input.len() / 2 + meta.len() + 64);
    out.push(VERSION_V5);
    out.push(wrap);
    if wrap != WRAP_NONE {
        write_varint(&mut out, meta.len() as u64);
        out.extend_from_slice(meta);
        write_varint(&mut out, input.len() as u64);
    }
    write_varint(&mut out, input.len().div_ceil(bsize) as u64);
    let mut prev_lzrc = false;
    for chunk in input.chunks(bsize) {
        prev_lzrc = encode_block(chunk, level, allow_lzrc, prev_lzrc, &mut out);
    }
    out
}

/// Compresses `input` into a standalone `bwt_cm` payload (without outer frame `raw_len` varint).
/// Returns `None` if `input` is empty or does not shrink strictly below `input.len()`.
pub fn compress(input: &[u8], level: u8) -> Option<Vec<u8>> {
    if input.is_empty() {
        return None;
    }

    let mut best: Option<Vec<u8>> = None;
    let mut utf8_wrapped = false;
    if super::grammar::is_utf8_text(input) {
        if let Some(super::grammar::MODE_UTF8_CP) = super::grammar::probe(input) {
            utf8_wrapped = true;
            if let Some((tr, meta)) = super::grammar::utf8_cp_forward(input) {
                let cand = encode_stream(&tr, level, WRAP_UTF8_CP, &meta, false);
                if best.as_ref().is_none_or(|b| cand.len() < b.len()) {
                    best = Some(cand);
                }
            }
        }
    }

    let try_lzrc_single = level >= 9
        && input.len() > MAX_BLOCK_SIZE - 1021
        && input.len() <= MAX_LZRC_BLOCK_SIZE
        && has_mid_lz_density(input);
    let need_raw = best.is_none()
        || input.len() <= 1024 * 1024
        || level >= 10
        || has_mid_lz_density(input);
    if need_raw {
        // For 4..=8 MiB LZ-dense inputs, evaluate a single v6 BLK_LZRC block once (eliminates
        // the 4 MiB split cliff while keeping BWT blocks <= 4 MiB and avoiding duplicate lzrc_encode).
        let cand = encode_stream(input, level, WRAP_NONE, &[], !try_lzrc_single);
        let bwt_only_len = cand.len();
        if best.as_ref().is_none_or(|b| bwt_only_len < b.len()) {
            best = Some(cand);
        }
        if try_lzrc_single {
            let depth = if level >= 10 { 64 } else { 32 };
            let body = lzrc_encode(input, depth, level < 10);
            let mut single = Vec::with_capacity(body.len() + 32);
            single.push(VERSION);
            single.push(WRAP_NONE);
            single.push(1);
            single.push(BLK_LZRC);
            write_varint(&mut single, input.len() as u64);
            write_varint(&mut single, body.len() as u64);
            single.extend_from_slice(&body);
            let single_len = single.len();
            if best.as_ref().is_none_or(|b| single_len < b.len()) {
                best = Some(single);
            }
            // If 4 MiB BWT-only was competitive with single-block 8 MiB LZRC, also evaluate
            // the 4 MiB hybrid stream so mixed text+repetitive inputs never regress.
            if bwt_only_len * 9 <= single_len * 10 {
                let hyb = encode_stream(input, level, WRAP_NONE, &[], true);
                if best.as_ref().is_none_or(|b| hyb.len() < b.len()) {
                    best = Some(hyb);
                }
            }
        }
    }

    if level >= 9 && input.len() >= 128 * 1024 && !utf8_wrapped {
        if let Some((tr, meta)) = super::grammar::repair_forward(input, 180) {
            if tr.len() * 100 <= input.len() * 68 {
                let cand = encode_stream(&tr, level, WRAP_REPAIR, &meta, false);
                if best.as_ref().is_none_or(|b| cand.len() < b.len()) {
                    best = Some(cand);
                }
            }
        }
    }

    let out = best?;
    // At L9 (`level <= 9`), decline high-entropy outputs (>= 65% ratio) where BWT/LZRC
    // decodes at ~40-60 MB/s and LzDense is both far faster and often smaller (e.g. sparse TIFF/WAV).
    let max_out = if level <= 9 && input.len() >= 8 * 1024 {
        (input.len() * 65) / 100
    } else {
        input.len()
    };
    if out.len() < max_out {
        Some(out)
    } else {
        None
    }
}

enum ParsedBlock<'a> {
    Raw(&'a [u8]),
    Rle {
        raw_len: usize,
        use_lzp: bool,
        esc: u8,
        stage_len: usize,
        byte: u8,
    },
    Lzrc {
        raw_len: usize,
        body: &'a [u8],
    },
    Bwt {
        kind: u8,
        raw_len: usize,
        use_lzp: bool,
        esc: u8,
        stage_len: usize,
        pid: u32,
        ckpts: Vec<u32>,
        present: [u8; 32],
        alpha: usize,
        body: &'a [u8],
    },
}

struct ParsedStream<'a> {
    wrap: u8,
    meta: &'a [u8],
    tr_len: usize,
    blocks: Vec<ParsedBlock<'a>>,
}

fn parse_stream(payload: &[u8], expected_len: usize) -> Result<ParsedStream<'_>, String> {
    if payload.len() < 2 {
        return Err("truncated bwt_cm header".to_string());
    }
    let ver = payload[0];
    if ver != VERSION_V5 && ver != VERSION {
        return Err(format!("unsupported bwt_cm version {ver}"));
    }
    let wrap = payload[1];
    let mut pos = 2usize;
    let (meta, tr_len) = match wrap {
        WRAP_NONE => (&[][..], expected_len),
        WRAP_UTF8_CP | WRAP_REPAIR => {
            let meta_len = read_len(payload, &mut pos)?;
            if meta_len == 0 || meta_len > MAX_GRAMMAR_META {
                return Err("bwt_cm grammar meta length out of range".to_string());
            }
            let meta_end = pos
                .checked_add(meta_len)
                .filter(|&e| e <= payload.len())
                .ok_or_else(|| "truncated bwt_cm grammar meta".to_string())?;
            let meta = &payload[pos..meta_end];
            if meta[0] != wrap {
                return Err("bwt_cm grammar meta mode mismatch".to_string());
            }
            pos = meta_end;
            let tl = read_len(payload, &mut pos)?;
            if tl > expected_len {
                return Err("bwt_cm grammar transformed len exceeds expected".to_string());
            }
            (meta, tl)
        }
        _ => return Err(format!("unknown bwt_cm wrap mode {wrap}")),
    };

    let nblocks = read_len(payload, &mut pos)?;
    if nblocks == 0 || nblocks > tr_len.max(1) {
        return Err("invalid bwt_cm block count".to_string());
    }

    let mut blocks = Vec::with_capacity(nblocks.min(payload.len()));
    let mut total_raw = 0usize;
    for _ in 0..nblocks {
        let tag = *payload
            .get(pos)
            .ok_or_else(|| "truncated bwt_cm block tag".to_string())?;
        pos += 1;
        let kind = tag & 0x07;
        let use_lzp = (tag & FLAG_LZP) != 0;
        if tag & !0x0F != 0 {
            return Err(format!("unknown bwt_cm block flags 0x{tag:02x}"));
        }

        let raw_len = read_len(payload, &mut pos)?;
        let max_blk = if ver == VERSION && kind == BLK_LZRC {
            MAX_LZRC_BLOCK_SIZE
        } else {
            MAX_BLOCK_SIZE
        };
        if raw_len > max_blk {
            return Err("bwt_cm block exceeds MAX_BLOCK_SIZE".to_string());
        }
        let rem = tr_len.saturating_sub(total_raw);
        if raw_len > rem {
            return Err("bwt_cm block exceeds expected output length".to_string());
        }
        total_raw += raw_len;

        match kind {
            BLK_RAW => {
                if use_lzp {
                    return Err("invalid lzp flag on raw bwt_cm block".to_string());
                }
                let end = pos
                    .checked_add(raw_len)
                    .filter(|&e| e <= payload.len())
                    .ok_or_else(|| "truncated raw bwt_cm block".to_string())?;
                blocks.push(ParsedBlock::Raw(&payload[pos..end]));
                pos = end;
            }
            BLK_RLE => {
                let (esc, stage_len) = if use_lzp {
                    let e = *payload
                        .get(pos)
                        .ok_or_else(|| "truncated bwt_cm rle lzp esc".to_string())?;
                    pos += 1;
                    let sl = read_len(payload, &mut pos)?;
                    if sl > MAX_BLOCK_SIZE {
                        return Err("bwt_cm rle lzp stage exceeds MAX_BLOCK_SIZE".to_string());
                    }
                    (e, sl)
                } else {
                    (0u8, raw_len)
                };
                let byte = *payload
                    .get(pos)
                    .ok_or_else(|| "truncated bwt_cm rle byte".to_string())?;
                pos += 1;
                blocks.push(ParsedBlock::Rle {
                    raw_len,
                    use_lzp,
                    esc,
                    stage_len,
                    byte,
                });
            }
            BLK_LZRC => {
                if use_lzp || raw_len == 0 {
                    return Err("invalid bwt_cm lzrc block header".to_string());
                }
                let body_len = read_len(payload, &mut pos)?;
                let body_end = pos
                    .checked_add(body_len)
                    .filter(|&e| e <= payload.len())
                    .ok_or_else(|| "truncated bwt_cm lzrc payload".to_string())?;
                blocks.push(ParsedBlock::Lzrc {
                    raw_len,
                    body: &payload[pos..body_end],
                });
                pos = body_end;
            }
            BLK_BWT_EMA | BLK_BWT_RANS => {
                let (esc, stage_len) = if use_lzp {
                    let e = *payload
                        .get(pos)
                        .ok_or_else(|| "truncated bwt_cm lzp esc".to_string())?;
                    pos += 1;
                    let sl = read_len(payload, &mut pos)?;
                    if sl == 0 || sl > MAX_BLOCK_SIZE {
                        return Err("bwt_cm lzp stage length out of range".to_string());
                    }
                    (e, sl)
                } else {
                    (0u8, raw_len)
                };
                if stage_len == 0 {
                    return Err("empty bwt_cm block".to_string());
                }
                let pid = u32::try_from(read_varint(payload, &mut pos)?)
                    .map_err(|_| "bwt_cm pid overflow".to_string())?;
                let n_ckpts = if stage_len >= CKPT_THRESH { CKPT_LARGE - 1 } else { 0 };
                let mut ckpts = Vec::with_capacity(n_ckpts);
                for _ in 0..n_ckpts {
                    let c = u32::try_from(read_varint(payload, &mut pos)?)
                        .map_err(|_| "bwt_cm checkpoint overflow".to_string())?;
                    ckpts.push(c);
                }
                let p_end = pos
                    .checked_add(32)
                    .filter(|&e| e <= payload.len())
                    .ok_or_else(|| "truncated bwt_cm alphabet bitmap".to_string())?;
                let mut present = [0u8; 32];
                present.copy_from_slice(&payload[pos..p_end]);
                pos = p_end;
                let alpha: usize = present.iter().map(|b| b.count_ones() as usize).sum();
                let body_len = read_len(payload, &mut pos)?;
                let body_end = pos
                    .checked_add(body_len)
                    .filter(|&e| e <= payload.len())
                    .ok_or_else(|| "truncated bwt_cm entropy payload".to_string())?;
                let body = &payload[pos..body_end];
                pos = body_end;
                blocks.push(ParsedBlock::Bwt {
                    kind,
                    raw_len,
                    use_lzp,
                    esc,
                    stage_len,
                    pid,
                    ckpts,
                    present,
                    alpha,
                    body,
                });
            }
            _ => return Err(format!("unknown bwt_cm block kind {kind}")),
        }
    }

    if pos != payload.len() {
        return Err("trailing bytes in bwt_cm payload".to_string());
    }
    if total_raw != tr_len {
        return Err("bwt_cm decoded length mismatch".to_string());
    }
    Ok(ParsedStream {
        wrap,
        meta,
        tr_len,
        blocks,
    })
}

fn decode_parsed_block(
    blk: &ParsedBlock<'_>,
    ht: &mut Option<Vec<u32>>,
    bwt_threads: usize,
) -> Result<Vec<u8>, String> {
    match blk {
        ParsedBlock::Raw(data) => Ok(data.to_vec()),
        ParsedBlock::Rle {
            raw_len,
            use_lzp,
            esc,
            stage_len,
            byte,
        } => {
            if *use_lzp {
                let stage = vec![*byte; *stage_len];
                let h = ht.get_or_insert_with(|| vec![0u32; LZP_HASH_SIZE]);
                lzp_decode_with_ht(&stage, *esc, *raw_len, LZP_MIN_MATCH, h)
            } else {
                Ok(vec![*byte; *raw_len])
            }
        }
        ParsedBlock::Lzrc { raw_len, body } => lzrc_decode(body, *raw_len),
        ParsedBlock::Bwt {
            kind,
            raw_len,
            use_lzp,
            esc,
            stage_len,
            pid,
            ckpts,
            present,
            alpha,
            body,
        } => {
            let (bwt, hist_opt) = if *kind == BLK_BWT_RANS {
                let (b, h) = rans_decode_bwt(body, *stage_len, present, *alpha)?;
                (b, Some(h))
            } else {
                (ema_decode_bwt(body, *stage_len, present, *alpha)?, None)
            };
            let stage = bwt_inverse_inner(&bwt, *pid, ckpts, hist_opt.as_ref(), bwt_threads)?;
            if *use_lzp {
                let h = ht.get_or_insert_with(|| vec![0u32; LZP_HASH_SIZE]);
                lzp_decode_with_ht(&stage, *esc, *raw_len, LZP_MIN_MATCH, h)
            } else {
                Ok(stage)
            }
        }
    }
}

/// Decompresses a `bwt_cm` payload (single-threaded) with strict bounds, canonical-varint, and checkpoint checks.
pub fn decompress(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let stream = parse_stream(payload, expected_len)?;
    let mut out = Vec::with_capacity(
        stream
            .tr_len
            .min(payload.len().saturating_mul(32).max(64 * 1024)),
    );
    let mut ht = None;
    for blk in &stream.blocks {
        let dec = decode_parsed_block(blk, &mut ht, 1)?;
        out.extend_from_slice(&dec);
    }
    if out.len() != stream.tr_len {
        return Err("bwt_cm decoded length mismatch".to_string());
    }
    if stream.wrap != WRAP_NONE {
        return super::grammar::inverse(&out, stream.meta, expected_len);
    }
    Ok(out)
}

/// Opt-in multi-threaded decompression across independent blocks (`nblocks >= 2`) or
/// across the 32 independent inverse-BWT checkpoint chains on large single-block payloads.
#[allow(dead_code)]
pub fn decompress_mt(payload: &[u8], expected_len: usize, threads: usize) -> Result<Vec<u8>, String> {
    if threads <= 1 || expected_len < 128 * 1024 {
        return decompress(payload, expected_len);
    }
    let stream = parse_stream(payload, expected_len)?;
    let tr = if stream.blocks.len() == 1 {
        let mut ht = None;
        decode_parsed_block(&stream.blocks[0], &mut ht, threads.min(4))?
    } else {
        let nworkers = threads.min(stream.blocks.len()).min(8);
        let mut results: Vec<Result<Vec<u8>, String>> = Vec::with_capacity(stream.blocks.len());
        let chunk_size = stream.blocks.len().div_ceil(nworkers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(nworkers);
            for slice in stream.blocks.chunks(chunk_size) {
                handles.push(scope.spawn(move || -> Result<Vec<Vec<u8>>, String> {
                    let mut ht = None;
                    let mut out_parts = Vec::with_capacity(slice.len());
                    for blk in slice {
                        out_parts.push(decode_parsed_block(blk, &mut ht, 1)?);
                    }
                    Ok(out_parts)
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(parts)) => {
                        for p in parts {
                            results.push(Ok(p));
                        }
                    }
                    Ok(Err(e)) => results.push(Err(e)),
                    Err(_) => results.push(Err("bwt_cm worker panicked".to_string())),
                }
            }
        });
        let mut buf = Vec::with_capacity(stream.tr_len);
        for r in results {
            buf.extend_from_slice(&r?);
        }
        buf
    };
    if tr.len() != stream.tr_len {
        return Err("bwt_cm decoded length mismatch".to_string());
    }
    if stream.wrap != WRAP_NONE {
        return super::grammar::inverse(&tr, stream.meta, expected_len);
    }
    Ok(tr)
}
