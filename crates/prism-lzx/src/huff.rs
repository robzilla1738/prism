//! Length-limited canonical Huffman codes, table serialization, and
//! table-driven decoding (single and 4-way interleaved streams).

use crate::bits::{BitReader, BitWriter};
use crate::Error;

pub const MAX_BITS: u32 = 11;

/// Optimal length-limited code lengths (package-merge). Symbols with zero
/// frequency get length 0. With exactly one used symbol it gets length 1.
/// Limits Huffman lengths (given for leaves sorted by ascending weight `w`,
/// so `a` is non-increasing) to `m` bits and keeps the code complete: clamp,
/// then repeatedly lengthen the code that buys back Kraft space most
/// cheaply (weight per unit of space), then shorten the most frequent codes
/// into any room left over.
fn limit_lengths(a: &mut [u64], w: &[u64], m: u32) {
    let target = 1i64 << m;
    let mut k = 0i64;
    for l in a.iter_mut() {
        if *l > m as u64 {
            *l = m as u64;
        }
        k += 1i64 << (m as u64 - *l);
    }
    while k > target {
        let excess = k - target;
        // first (least frequent) index of each length run
        let mut first = [usize::MAX; 32];
        for (i, &l) in a.iter().enumerate().rev() {
            first[l as usize] = i;
        }
        let mut best: Option<(usize, u128, i64)> = None;
        for l in 1..m as usize {
            let i = first[l];
            if i == usize::MAX {
                continue;
            }
            let r = 1i64 << (m as usize - l - 1);
            // prefer moves that do not overshoot; among them the cheapest
            // weight per unit of space recovered
            let over = (r > excess) as u128;
            let key = (over << 100) | ((w[i] as u128) << 40) / r as u128;
            if best.map_or(true, |(_, bk, _)| key < bk) {
                best = Some((i, key, r));
            }
        }
        let (i, _, r) = best.expect("a length below the limit exists");
        a[i] += 1;
        k -= r;
    }
    for l in a.iter_mut().rev() {
        while *l > 1 && k + (1i64 << (m as u64 - *l)) <= target {
            k += 1i64 << (m as u64 - *l);
            *l -= 1;
        }
        if k == target {
            break;
        }
    }
}

/// Package-merge reference, kept for tests.
#[cfg(test)]
pub fn build_lengths_pm(freq: &[u32], max_len: u32) -> Vec<u8> {
    build_lengths_impl(freq, max_len, true)
}

pub fn build_lengths(freq: &[u32], max_len: u32) -> Vec<u8> {
    build_lengths_impl(freq, max_len, false)
}

fn build_lengths_impl(freq: &[u32], max_len: u32, force_pm: bool) -> Vec<u8> {
    let n = freq.len();
    let mut lens = vec![0u8; n];
    // sorted by (frequency, symbol) as one packed key, which sorts faster
    // than pairs
    let mut keys: Vec<u64> = freq.iter().enumerate().filter(|(_, &f)| f > 0).map(|(i, &f)| (f as u64) << 32 | i as u64).collect();
    if keys.is_empty() {
        return lens;
    }
    if keys.len() == 1 {
        lens[keys[0] as u32 as usize] = 1;
        return lens;
    }
    assert!(keys.len() <= (1usize << max_len));
    keys.sort_unstable();
    let leaves: Vec<(u64, usize)> = keys.iter().map(|&k| (k >> 32, k as u32 as usize)).collect();
    // plain Huffman (Moffat-Katajainen, in place), then a fast length
    // limit when a code is too long
    if !force_pm {
        let n = leaves.len();
        let mut a: Vec<u64> = leaves.iter().map(|&(w, _)| w).collect();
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
        if !a.iter().all(|&l| l <= max_len as u64) {
            let w: Vec<u64> = leaves.iter().map(|&(w, _)| w).collect();
            limit_lengths(&mut a, &w, max_len);
        }
        for (i, &(_, sym)) in leaves.iter().enumerate() {
            lens[sym] = a[i] as u8;
        }
        return lens;
    }
    // nodes: leaf (sym) or package (two children)
    #[derive(Clone, Copy)]
    enum Node {
        Leaf(usize),
        Pack(u32, u32),
    }
    let mut nodes: Vec<Node> = leaves.iter().map(|&(_, s)| Node::Leaf(s)).collect();
    let leaf_items: Vec<(u64, u32)> = leaves.iter().enumerate().map(|(i, &(w, _))| (w, i as u32)).collect();
    let mut cur = leaf_items.clone();
    for _ in 1..max_len {
        let mut packs = Vec::with_capacity(cur.len() / 2);
        let mut i = 0;
        while i + 1 < cur.len() {
            let id = nodes.len() as u32;
            nodes.push(Node::Pack(cur[i].1, cur[i + 1].1));
            packs.push((cur[i].0 + cur[i + 1].0, id));
            i += 2;
        }
        // merge leaf_items and packs
        let mut merged = Vec::with_capacity(leaf_items.len() + packs.len());
        let (mut a, mut b) = (0, 0);
        while a < leaf_items.len() || b < packs.len() {
            if b >= packs.len() || (a < leaf_items.len() && leaf_items[a].0 <= packs[b].0) {
                merged.push(leaf_items[a]);
                a += 1;
            } else {
                merged.push(packs[b]);
                b += 1;
            }
        }
        cur = merged;
    }
    let take = 2 * leaves.len() - 2;
    let mut stack: Vec<u32> = Vec::new();
    for item in cur.iter().take(take) {
        stack.push(item.1);
        while let Some(id) = stack.pop() {
            match nodes[id as usize] {
                Node::Leaf(s) => lens[s] += 1,
                Node::Pack(l, r) => {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
    }
    lens
}

/// Canonical codes, bit-reversed for LSB-first output.
pub fn canonical_codes(lens: &[u8]) -> Vec<u16> {
    let max = *lens.iter().max().unwrap_or(&0) as usize;
    let mut bl_count = vec![0u32; max + 1];
    for &l in lens {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next = vec![0u32; max + 2];
    let mut code = 0u32;
    for bits in 1..=max {
        code = (code + bl_count[bits - 1]) << 1;
        next[bits] = code;
    }
    let mut codes = vec![0u16; lens.len()];
    for (s, &l) in lens.iter().enumerate() {
        if l > 0 {
            let c = next[l as usize];
            next[l as usize] += 1;
            codes[s] = (c as u16).reverse_bits() >> (16 - l as u32);
        }
    }
    codes
}

/// Writes code lengths for an alphabet of `alpha` symbols.
/// Format: count of symbols up to the last nonzero length (byte, or 0 + 2 bytes for
/// > 255), then lengths as nibbles with a zero-run escape (nibble 15 + count nibble).
pub fn write_lengths(out: &mut Vec<u8>, lens: &[u8]) {
    // both forms are tried and the shorter one kept
    let mut a = Vec::new();
    write_lengths_nib(&mut a, lens);
    let mut b = Vec::new();
    write_lengths_cl(&mut b, lens);
    out.extend_from_slice(if b.len() < a.len() { &b } else { &a });
}

/// Marker in place of the symbol count: the lengths follow in the
/// Huffman-coded form of `write_lengths_cl`. It is above every alphabet,
/// so a nibble-form count can never equal it.
const CL_MARK: u64 = 511;
/// Code-length alphabet: 0..=11 a length, 12 the previous length again
/// 3 to 6 times (2 extra bits), 13 a zero run of 3 to 10 (3 bits), 14 a
/// zero run of 11 to 138 (7 bits).
const CL_ALPHA: usize = 15;
const CL_MAX: u32 = 7;
/// Order in which the code-length code's lengths are sent; trailing zeros
/// are left off.
const CL_ORDER: [u8; CL_ALPHA] = [0, 13, 14, 12, 7, 6, 8, 5, 9, 4, 10, 3, 11, 2, 1];

/// Canonical codes (MSB-first values) for `lens`.
fn canon_codes(lens: &[u8]) -> Vec<u32> {
    let mut count = [0u32; 16];
    for &l in lens {
        count[l as usize] += 1;
    }
    count[0] = 0;
    let mut next = [0u32; 16];
    let mut code = 0u32;
    for l in 1..16 {
        code = (code + count[l - 1]) << 1;
        next[l] = code;
    }
    lens.iter()
        .map(|&l| {
            if l == 0 {
                0
            } else {
                let c = next[l as usize];
                next[l as usize] += 1;
                c
            }
        })
        .collect()
}

/// Lengths as a Huffman-coded run-length stream (as in Deflate):
/// varint CL_MARK, varint symbol count, then bits: 4 for how many
/// code-length lengths follow, 3 each, then the coded lengths.
fn write_lengths_cl(out: &mut Vec<u8>, lens: &[u8]) {
    let last = lens.iter().rposition(|&l| l > 0).map(|p| p + 1).unwrap_or(0);
    crate::write_varint(out, CL_MARK);
    crate::write_varint(out, last as u64);
    // (symbol, extra bits, extra value)
    let mut syms: Vec<(u8, u32, u32)> = Vec::new();
    let mut i = 0;
    while i < last {
        let l = lens[i];
        let mut run = 1;
        while i + run < last && lens[i + run] == l {
            run += 1;
        }
        if l == 0 && run >= 3 {
            let mut r = run;
            while r >= 3 {
                if r >= 11 {
                    let t = r.min(138);
                    syms.push((14, 7, (t - 11) as u32));
                    r -= t;
                } else {
                    let t = r.min(10);
                    syms.push((13, 3, (t - 3) as u32));
                    r -= t;
                }
            }
            for _ in 0..r {
                syms.push((0, 0, 0));
            }
        } else if l != 0 && run >= 4 {
            syms.push((l, 0, 0));
            let mut r = run - 1;
            while r >= 3 {
                let t = r.min(6);
                syms.push((12, 2, (t - 3) as u32));
                r -= t;
            }
            for _ in 0..r {
                syms.push((l, 0, 0));
            }
        } else {
            for _ in 0..run {
                syms.push((l, 0, 0));
            }
        }
        i += run;
    }
    let mut h = [0u32; CL_ALPHA];
    for s in &syms {
        h[s.0 as usize] += 1;
    }
    let cl = if syms.is_empty() { vec![0u8; CL_ALPHA] } else { build_lengths(&h, CL_MAX) };
    let codes = canon_codes(&cl);
    let ncl = CL_ORDER.iter().rposition(|&s| cl[s as usize] > 0).map(|p| p + 1).unwrap_or(0);
    let mut acc = 0u64;
    let mut n = 0u32;
    let mut put = |out: &mut Vec<u8>, v: u32, b: u32| {
        acc |= (v as u64) << n;
        n += b;
        while n >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            n -= 8;
        }
    };
    put(out, ncl as u32, 4);
    for &s in &CL_ORDER[..ncl] {
        put(out, cl[s as usize] as u32, 3);
    }
    for &(s, eb, ev) in &syms {
        let l = cl[s as usize] as u32;
        let c = codes[s as usize];
        // MSB of the code first, one bit at a time
        for k in (0..l).rev() {
            put(out, (c >> k) & 1, 1);
        }
        if eb > 0 {
            put(out, ev, eb);
        }
    }
    if n > 0 {
        out.push(acc as u8);
    }
}

fn read_lengths_cl(data: &[u8], pos: &mut usize, alpha: usize) -> Result<Vec<u8>, Error> {
    let last = crate::read_varint(data, pos)? as usize;
    if last > alpha {
        return Err(Error::Corrupt("huffman alphabet"));
    }
    let start = *pos;
    let mut bit = 0usize;
    let mut get = |b: u32| -> Result<u32, Error> {
        let mut v = 0u32;
        for k in 0..b {
            let byte = *data.get(start + (bit >> 3)).ok_or(Error::Corrupt("huffman lengths"))?;
            v |= (((byte >> (bit & 7)) & 1) as u32) << k;
            bit += 1;
        }
        Ok(v)
    };
    let ncl = get(4)? as usize;
    let mut cl = [0u8; CL_ALPHA];
    for &s in &CL_ORDER[..ncl] {
        cl[s as usize] = get(3)? as u8;
    }
    // canonical decode: first code and first index per length
    let mut count = [0u32; 8];
    for &l in &cl {
        count[l as usize] += 1;
    }
    count[0] = 0;
    let mut kraft = 0u32;
    for l in 1..8 {
        kraft += count[l] << (CL_MAX as usize - l);
    }
    if last > 0 && (kraft == 0 || kraft > 1 << CL_MAX) {
        return Err(Error::Corrupt("code-length code"));
    }
    let mut sorted: Vec<u8> = Vec::with_capacity(CL_ALPHA);
    for l in 1..8u8 {
        for s in 0..CL_ALPHA {
            if cl[s] == l {
                sorted.push(s as u8);
            }
        }
    }
    let mut lens = vec![0u8; alpha];
    let mut i = 0usize;
    let mut prev = 0u8;
    while i < last {
        // walk the canonical code one bit at a time
        let (mut code, mut first, mut idx) = (0u32, 0u32, 0u32);
        let mut sym = None;
        for l in 1..8 {
            code |= get(1)?;
            let c = count[l];
            if code < first + c {
                sym = Some(sorted[(idx + code - first) as usize]);
                break;
            }
            idx += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        let s = sym.ok_or(Error::Corrupt("code-length code"))?;
        match s {
            0..=11 => {
                lens[i] = s;
                prev = s;
                i += 1;
            }
            12 => {
                let r = get(2)? as usize + 3;
                if prev == 0 || i + r > last {
                    return Err(Error::Corrupt("huffman length run"));
                }
                lens[i..i + r].fill(prev);
                i += r;
            }
            _ => {
                let r = if s == 13 { get(3)? as usize + 3 } else { get(7)? as usize + 11 };
                if i + r > last {
                    return Err(Error::Corrupt("huffman zero run"));
                }
                i += r;
                prev = 0;
            }
        }
    }
    *pos = start + bit.div_ceil(8);
    Ok(lens)
}

fn write_lengths_nib(out: &mut Vec<u8>, lens: &[u8]) {
    let last = lens.iter().rposition(|&l| l > 0).map(|p| p + 1).unwrap_or(0);
    crate::write_varint(out, last as u64);
    let mut nibs: Vec<u8> = Vec::with_capacity(last);
    let mut i = 0;
    while i < last {
        if lens[i] == 0 {
            let mut run = 1;
            while i + run < last && lens[i + run] == 0 && run < 17 {
                run += 1;
            }
            if run >= 2 {
                nibs.push(15);
                nibs.push((run - 2) as u8);
                i += run;
                continue;
            }
        }
        nibs.push(lens[i]);
        i += 1;
    }
    for pair in nibs.chunks(2) {
        let lo = pair[0];
        let hi = if pair.len() > 1 { pair[1] } else { 0 };
        out.push(lo | (hi << 4));
    }
}

pub fn read_lengths(data: &[u8], pos: &mut usize, alpha: usize) -> Result<Vec<u8>, Error> {
    let last = crate::read_varint(data, pos)?;
    if last == CL_MARK {
        return read_lengths_cl(data, pos, alpha);
    }
    let last = last as usize;
    if last > alpha {
        return Err(Error::Corrupt("huffman alphabet"));
    }
    let mut lens = vec![0u8; alpha];
    let mut i = 0;
    let mut nib_idx = 0usize;
    let start = *pos;
    let get_nib = |k: usize| -> Result<u8, Error> {
        let b = *data.get(start + k / 2).ok_or(Error::Corrupt("huffman lengths"))?;
        Ok(if k & 1 == 0 { b & 15 } else { b >> 4 })
    };
    while i < last {
        let v = get_nib(nib_idx)?;
        nib_idx += 1;
        if v == 15 {
            let run = get_nib(nib_idx)? as usize + 2;
            nib_idx += 1;
            if i + run > last {
                return Err(Error::Corrupt("huffman zero run"));
            }
            i += run;
        } else {
            if v as u32 > MAX_BITS {
                return Err(Error::Corrupt("huffman length"));
            }
            lens[i] = v;
            i += 1;
        }
    }
    *pos = start + (nib_idx + 1) / 2;
    Ok(lens)
}

/// Literal decode table: entry = length | (symbol << 8), always 2^MAX_BITS entries.
/// for alphabets up to 256.
pub struct DecTable {
    pub lut: Vec<u16>,
    pub bits: u32,
}

impl DecTable {
    pub fn new(lens: &[u8]) -> Result<DecTable, Error> {
        let max = check_lengths(lens)?;
        // always the full 11-bit table, so the literal loop can mask with a
        // constant; shorter codes simply repeat
        let mut lut = vec![0u16; 1 << MAX_BITS];
        fill_table(lens, max, &mut lut, |s, l| l as u16 | (s as u16) << 8);
        Ok(DecTable { lut, bits: max })
    }

    /// Rebuilds the table in place for new code lengths, keeping its storage.
    pub fn rebuild(&mut self, lens: &[u8]) -> Result<(), Error> {
        let max = check_lengths(lens)?;
        if max == 0 {
            self.lut.fill(0);
        }
        fill_table(lens, max, &mut self.lut, |s, l| l as u16 | (s as u16) << 8);
        self.bits = max;
        Ok(())
    }
}

/// Checks that `lens` (each at most MAX_BITS) is a complete prefix code or a
/// single symbol, and returns its longest length: 0 for a single symbol,
/// which is coded with zero bits.
pub fn check_lengths(lens: &[u8]) -> Result<u32, Error> {
    let mut cnt = [0u32; MAX_BITS as usize + 1];
    for &l in lens {
        if l as u32 > MAX_BITS {
            return Err(Error::Corrupt("huffman length"));
        }
        cnt[l as usize] += 1;
    }
    let used = lens.len() as u32 - cnt[0];
    if used == 0 {
        return Err(Error::Corrupt("empty huffman table"));
    }
    if used == 1 {
        return Ok(0);
    }
    let mut kraft = 0u64;
    let mut max = 0;
    for l in 1..=MAX_BITS as usize {
        kraft += (cnt[l] as u64) << (MAX_BITS as usize - l);
        if cnt[l] > 0 {
            max = l as u32;
        }
    }
    if kraft != 1u64 << MAX_BITS {
        return Err(Error::Corrupt("huffman not complete"));
    }
    Ok(max)
}

/// Fills `dst` with the LSB-first decode table of `lens`, as checked by
/// `check_lengths` (which gave `max`): entry i holds `f(sym, len)` for the
/// symbol whose code is the low `len` bits of i. `dst.len()` must be a power
/// of two of at least `1 << max`; a larger table repeats. A single-symbol
/// code fills every entry with `f(sym, 0)`.
pub fn fill_table<T: Copy>(lens: &[u8], max: u32, dst: &mut [T], f: impl Fn(usize, u8) -> T) {
    debug_assert!(dst.len().is_power_of_two() && dst.len() >= 1 << max);
    if max == 0 {
        if let Some(s) = lens.iter().position(|&l| l > 0) {
            dst.fill(f(s, 0));
        }
        return;
    }
    // Canonical codes in (length, symbol) order fill the table read
    // MSB-first from the start, each symbol a run of 2^(max - len) slots;
    // the LSB-first table is that one with its index bit-reversed. Building
    // it this way keeps every loop's trip count fixed per length, which the
    // branch predictor follows (the per-symbol strided fill it replaces
    // missed about once a symbol).
    const MAXA: usize = 512;
    assert!(lens.len() <= MAXA);
    let mut cnt = [0u16; MAX_BITS as usize + 2];
    for &l in lens {
        cnt[l as usize + 1] += 1;
    }
    for l in 1..cnt.len() {
        cnt[l] += cnt[l - 1];
    }
    // cnt[l] is now where bucket l starts
    let mut order = [0u16; MAXA];
    for (sym, &l) in lens.iter().enumerate() {
        let at = &mut cnt[l as usize];
        order[*at as usize] = sym as u16;
        *at += 1;
    }
    // after the scatter cnt[l] is where bucket l ends, so bucket l spans
    // cnt[l - 1]..cnt[l]
    let shift = MAX_BITS - max;
    let mut pos = 0u32;
    for l in 1..=max as usize {
        let run = 1u32 << (max as usize - l);
        for &sym in &order[cnt[l - 1] as usize..cnt[l] as usize] {
            let v = f(sym as usize, l as u8);
            for k in pos..pos + run {
                let j = (REV[k as usize] >> shift) as usize;
                // SAFETY: k < 2^max (the code is complete) so j < 2^max <= len
                unsafe { *dst.get_unchecked_mut(j) = v };
            }
            pos += run;
        }
    }
    debug_assert_eq!(pos, 1 << max);
    let n = 1usize << max;
    let mut j = n;
    while j < dst.len() {
        dst.copy_within(0..n, j);
        j += n;
    }
}

/// Bit reversal of every MAX_BITS-bit index.
static REV: [u16; 1 << MAX_BITS] = {
    let mut t = [0u16; 1 << MAX_BITS];
    let mut i = 0;
    while i < t.len() {
        t[i] = ((i as u16).reverse_bits() >> (16 - MAX_BITS)) as u16;
        i += 1;
    }
    t
};

/// Encoder-side table.
pub struct EncTable {
    pub codes: Vec<u16>,
    pub lens: Vec<u8>,
    pub(crate) packed: Vec<u32>,
}

impl EncTable {
    pub fn from_lengths(lens: Vec<u8>) -> EncTable {
        let used = lens.iter().filter(|&&l| l > 0).count();
        let mut codes = canonical_codes(&lens);
        let mut lens = lens;
        if used == 1 {
            // single symbol: emitted with zero bits
            for (i, l) in lens.iter_mut().enumerate() {
                if *l > 0 {
                    *l = 0;
                    codes[i] = 0;
                }
            }
        }
        let packed = codes.iter().zip(&lens).map(|(&c, &l)| c as u32 | (l as u32) << 16).collect();
        EncTable { codes, lens, packed }
    }
    /// Adds the code for `sym` without flushing (see `BitWriter::add`).
    #[inline(always)]
    pub fn add(&self, w: &mut BitWriter, sym: usize) {
        let e = self.packed[sym];
        w.add((e & 0xffff) as u64, e >> 16);
    }
    #[inline(always)]
    pub fn put(&self, w: &mut BitWriter, sym: usize) {
        let e = self.packed[sym];
        w.put((e & 0xffff) as u64, e >> 16);
    }
}

/// Encodes a byte buffer as 4 Huffman streams: the table (if asked), then
/// the sizes of the first three streams, then the four streams. `buf` is
/// scratch space reused between calls.
#[inline(always)]
pub fn encode_literals_4(out: &mut Vec<u8>, lits: &[u8], lens: &[u8], with_table: bool, buf: &mut Vec<u8>) {
    let table = EncTable::from_lengths(lens.to_vec());
    if with_table {
        write_lengths(out, lens);
    }
    let packed: &[u32; 256] = table.packed[..256].try_into().unwrap();
    let n = lits.len();
    let q = (n + 3) / 4;
    let r: [&[u8]; 4] = core::array::from_fn(|s| &lits[(s * q).min(n)..((s + 1) * q).min(n)]);
    // each stream gets at most q * 11 bits plus one 8-byte store of slack
    let cap = q * MAX_BITS as usize / 8 + 16;
    if buf.len() < 4 * cap {
        buf.resize(4 * cap, 0);
    }
    let bp = buf.as_mut_ptr();
    let mut acc = [0u64; 4];
    let mut nb = [0u32; 4];
    let mut pos: [usize; 4] = [0, cap, 2 * cap, 3 * cap];
    // The four streams are coded side by side, five symbols at a time, so
    // their bit accumulators form independent dependency chains. Codes are
    // at most 11 bits, so five (55) fit beside the < 8 bits left by a flush.
    let common = r.iter().map(|x| x.len()).min().unwrap() / 5 * 5;
    // SAFETY: each stream writes at most (common/5 rounds) * 8 bytes of
    // stores, each at most 7 bytes past its last full byte, inside its
    // cap-byte region; the reads are below `common` in every stream
    unsafe { enc4_fast(packed, [r[0].as_ptr(), r[1].as_ptr(), r[2].as_ptr(), r[3].as_ptr()], common, bp, &mut pos, &mut acc, &mut nb) };
    let k = common;
    for s in 0..4 {
        for c4 in r[s][k..].chunks(4) {
            for &c in c4 {
                let e = packed[c as usize];
                acc[s] |= ((e & 0xffff) as u64) << nb[s];
                nb[s] += e >> 16;
            }
            // SAFETY: as above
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
        crate::write_varint(out, (pos[s] - s * cap) as u64);
    }
    for s in 0..4 {
        out.extend_from_slice(&buf[s * cap..pos[s]]);
    }
}

/// Hot loop of `encode_literals_4`: `n` symbols (a multiple of 5) from each
/// of the four streams, five per stream between flushes.
///
/// SAFETY: each `src[s]` must have `n` readable bytes and each stream's
/// region at `bp + pos[s]` room for n * 11 / 8 + 8 bytes.
#[inline(always)]
unsafe fn enc4_fast(packed: &[u32; 256], src: [*const u8; 4], n: usize, bp: *mut u8, pos: &mut [usize; 4], acc: &mut [u64; 4], nb: &mut [u32; 4]) {
    let (mut a0, mut a1, mut a2, mut a3) = (acc[0], acc[1], acc[2], acc[3]);
    let (mut n0, mut n1, mut n2, mut n3) = (nb[0] as u64, nb[1] as u64, nb[2] as u64, nb[3] as u64);
    let (mut p0, mut p1, mut p2, mut p3) = (bp.add(pos[0]), bp.add(pos[1]), bp.add(pos[2]), bp.add(pos[3]));
    let (s0, s1, s2, s3) = (src[0], src[1], src[2], src[3]);
    macro_rules! put {
        ($a:ident, $n:ident, $s:ident, $k:expr) => {{
            let e = *packed.get_unchecked(*$s.add($k) as usize);
            $a |= ((e & 0xffff) as u64) << $n;
            $n += (e >> 16) as u64;
        }};
    }
    macro_rules! flush {
        ($a:ident, $n:ident, $p:ident) => {{
            core::ptr::write_unaligned($p as *mut u64, $a.to_le());
            let bytes = $n >> 3;
            $p = $p.add(bytes as usize);
            $a >>= bytes * 8;
            $n &= 7;
        }};
    }
    let mut k = 0;
    while k < n {
        for j in 0..5 {
            put!(a0, n0, s0, k + j);
            put!(a1, n1, s1, k + j);
            put!(a2, n2, s2, k + j);
            put!(a3, n3, s3, k + j);
        }
        flush!(a0, n0, p0);
        flush!(a1, n1, p1);
        flush!(a2, n2, p2);
        flush!(a3, n3, p3);
        k += 5;
    }
    *acc = [a0, a1, a2, a3];
    *nb = [n0 as u32, n1 as u32, n2 as u32, n3 as u32];
    pos[0] = p0.offset_from(bp) as usize;
    pos[1] = p1.offset_from(bp) as usize;
    pos[2] = p2.offset_from(bp) as usize;
    pos[3] = p3.offset_from(bp) as usize;
}

/// Symbols each stream decodes per 64-bit read in the fast loop (5 x 11 bits
/// fits in the 57 bits a read guarantees after the sub-byte shift).
const LIT_PER: usize = 5;

/// Hot loop of `decode_literals_4`: `rounds` rounds of LIT_PER symbols for
/// each of the four streams. `ab[s]` is the absolute bit address (byte
/// address * 8 + bit) of stream s; stream s writes to `w + s*q`.
/// Kept out of line so its few live values stay in registers.
///
/// SAFETY: every read at (ab>>3) for the rounds run must have 8 readable
/// bytes, `lut` must hold 2048 entries and the outputs `rounds*LIT_PER`
/// bytes at each of the four output offsets.
#[inline(always)]
unsafe fn lit4_fast(lut: *const u16, w: *mut u8, q: usize, rounds: usize, ab: &mut [usize; 4]) {
    let (mut a0, mut a1, mut a2, mut a3) = (ab[0], ab[1], ab[2], ab[3]);
    let mut w = w;
    let end = w.add(rounds * LIT_PER);
    let (q1, q2, q3) = (q, 2 * q, 3 * q);
    const TOP: u64 = 1 << 63;
    macro_rules! stream {
        ($a:ident, $off:expr) => {{
            let sh = ($a & 7) as u32;
            // marker bit just above the valid bits: lzcnt then counts the
            // sub-byte shift plus every bit consumed below
            let mut x = (core::ptr::read_unaligned(($a >> 3) as *const u64).to_le() >> sh) | (TOP >> sh);
            for k in 0..LIT_PER {
                // length in the low byte: the shift takes the entry as is
                // (shift counts are masked to 6 bits), keeping the symbol
                // extraction off the dependency chain
                let e = *lut.add((x & 0x7ff) as usize);
                *w.add($off + k) = (e >> 8) as u8;
                x >>= (e & 63) as u32;
            }
            $a = ($a & !7) + x.leading_zeros() as usize;
        }};
    }
    while w < end {
        stream!(a0, 0);
        stream!(a1, q1);
        stream!(a2, q2);
        stream!(a3, q3);
        w = w.add(LIT_PER);
    }
    *ab = [a0, a1, a2, a3];
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
#[inline(never)]
unsafe fn lit4_fast_bmi2(lut: *const u16, w: *mut u8, q: usize, rounds: usize, ab: &mut [usize; 4]) {
    lit4_fast(lut, w, q, rounds, ab)
}

#[inline(never)]
unsafe fn lit4_fast_base(lut: *const u16, w: *mut u8, q: usize, rounds: usize, ab: &mut [usize; 4]) {
    lit4_fast(lut, w, q, rounds, ab)
}

#[inline(always)]
pub fn decode_literals_4<const BMI: bool>(data: &[u8], pos: &mut usize, n: usize, out: &mut [u8], t: &DecTable) -> Result<(), Error> {
    if out.len() < n {
        return Err(Error::Corrupt("literal buffer"));
    }
    let mut sizes = [0usize; 4];
    for s in sizes.iter_mut().take(3) {
        *s = crate::read_varint(data, pos)? as usize;
    }
    let total3: usize = sizes[0].checked_add(sizes[1]).and_then(|v| v.checked_add(sizes[2])).ok_or(Error::Corrupt("lit sizes"))?;
    let rest = data.len().checked_sub(*pos).ok_or(Error::Corrupt("lit sizes"))?;
    if total3 > rest {
        return Err(Error::Corrupt("lit sizes"));
    }
    // the fourth stream takes what the caller says the section holds; we
    // cannot know the section end here, so the caller passes `data` cut to it.
    sizes[3] = rest - total3;
    let mut starts = [0usize; 4];
    let mut p = *pos;
    for s in 0..4 {
        starts[s] = p;
        p += sizes[s];
    }
    *pos = p;
    let q = (n + 3) / 4;
    let bounds: [(usize, usize); 4] = core::array::from_fn(|s| ((s * q).min(n), ((s + 1) * q).min(n)));
    if t.bits == 0 {
        out[..n].fill((t.lut[0] >> 8) as u8);
        return Ok(());
    }
    debug_assert!(t.lut.len() == 1 << MAX_BITS);
    let len3 = bounds[3].1 - bounds[3].0;
    let dp = data.as_ptr() as usize;
    let dl = data.len();
    let mut i = 0usize; // symbols done in each stream
    let mut ab: [usize; 4] = core::array::from_fn(|s| (dp + starts[s]) * 8);
    if dl >= 8 && t.lut.len() == 1 << MAX_BITS {
        // run the fast loop in batches: each batch takes as many rounds as
        // every stream can run with 8 readable bytes at each read, assuming
        // the worst case of LIT_PER * MAX_BITS bits a round; real codes are
        // shorter, so a few batches cover nearly all of the stream
        let lim = (dp + dl - 8) * 8;
        let per_round = LIT_PER * MAX_BITS as usize;
        loop {
            let mut rounds = (len3 - i) / LIT_PER;
            for &a in &ab {
                rounds = rounds.min(if lim >= a { (lim - a) / per_round + 1 } else { 0 });
            }
            if rounds < 4 {
                break;
            }
            // SAFETY: reads stay within data by the bound above; stream s
            // writes s*q + [i, i + rounds*LIT_PER), below s*q + len3 <= n.
            let w = unsafe { out.as_mut_ptr().add(i) };
            #[cfg(target_arch = "x86_64")]
            if BMI {
                // SAFETY: BMI is set only on CPUs with these features
                unsafe { lit4_fast_bmi2(t.lut.as_ptr(), w, q, rounds, &mut ab) };
            } else {
                unsafe { lit4_fast_base(t.lut.as_ptr(), w, q, rounds, &mut ab) };
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe { lit4_fast_base(t.lut.as_ptr(), w, q, rounds, &mut ab) };
            i += rounds * LIT_PER;
        }
    }
    let lut = &t.lut[..];
    for s in 0..4 {
        let (a, b) = bounds[s];
        let bit = ab[s] - (dp + starts[s]) * 8;
        if bit > sizes[s] * 8 {
            return Err(Error::Corrupt("literal stream overrun"));
        }
        let mut r = BitReader::at(&data[starts[s]..starts[s] + sizes[s]], bit);
        let mut j = a + i;
        while j < b {
            r.refill();
            let e = lut[(r.acc & 0x7ff) as usize];
            out[j] = (e >> 8) as u8;
            r.consume((e & 63) as u32);
            j += 1;
        }
        if !r.in_bounds() {
            return Err(Error::Corrupt("literal stream overrun"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cost(f: &[u32], l: &[u8]) -> u64 {
        f.iter().zip(l).map(|(&a, &b)| a as u64 * b as u64).sum()
    }

    /// The fast path must match package-merge exactly in total cost and
    /// produce a complete prefix code within the limit.
    #[test]
    fn fast_lengths_are_optimal() {
        let mut seed = 12345u64;
        for case in 0..2000 {
            let n = 2 + case % 255;
            let f: Vec<u32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r = (seed >> 33) as u32;
                    if r % 7 == 0 { 0 } else { 1 + (r % (1 + (case as u32 % 4000))) }
                })
                .collect();
            if f.iter().filter(|&&x| x > 0).count() < 2 {
                continue;
            }
            for &lim in &[11u32, 15] {
                let l = build_lengths(&f, lim);
                assert!(l.iter().all(|&x| (x as u32) <= lim));
                let max = *l.iter().max().unwrap() as u32;
                let k: u64 = l.iter().filter(|&&x| x > 0).map(|&x| 1u64 << (max - x as u32)).sum();
                assert_eq!(k, 1u64 << max, "incomplete code");
                // reference: package-merge only
                let r = package_merge_ref(&f, lim);
                assert_eq!(cost(&f, &build_lengths_pm(&f, lim)), cost(&f, &r));
                // the fast limit stays within 1% of optimal
                assert!(cost(&f, &l) * 100 <= cost(&f, &r) * 101, "case {case}");
            }
        }
    }

    fn package_merge_ref(freq: &[u32], max_len: u32) -> Vec<u8> {
        // tiny independent package-merge for testing
        let mut items: Vec<(u64, Vec<usize>)> = freq.iter().enumerate().filter(|(_, &f)| f > 0).map(|(i, &f)| (f as u64, vec![i])).collect();
        items.sort();
        let leaves = items.clone();
        let mut cur = items;
        for _ in 1..max_len {
            let mut packs = Vec::new();
            let mut i = 0;
            while i + 1 < cur.len() {
                let mut v = cur[i].1.clone();
                v.extend(cur[i + 1].1.iter());
                packs.push((cur[i].0 + cur[i + 1].0, v));
                i += 2;
            }
            let mut m = leaves.clone();
            m.extend(packs);
            m.sort_by_key(|x| x.0);
            cur = m;
        }
        let mut lens = vec![0u8; freq.len()];
        for it in cur.iter().take(2 * leaves.len() - 2) {
            for &s in &it.1 {
                lens[s] += 1;
            }
        }
        lens
    }
}
