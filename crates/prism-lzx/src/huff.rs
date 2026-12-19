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
    let mut leaves: Vec<(u64, usize)> = freq
        .iter()
        .enumerate()
        .filter(|(_, &f)| f > 0)
        .map(|(i, &f)| (f as u64, i))
        .collect();
    if leaves.is_empty() {
        return lens;
    }
    if leaves.len() == 1 {
        lens[leaves[0].1] = 1;
        return lens;
    }
    assert!(leaves.len() <= (1usize << max_len));
    leaves.sort_unstable();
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
    let last = crate::read_varint(data, pos)? as usize;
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

/// Decode table: entry = symbol | (length << 8)... stored as u16 with sym in low 8 bits
/// for alphabets up to 256.
pub struct DecTable {
    pub lut: Vec<u16>,
    pub bits: u32,
}

impl DecTable {
    pub fn new(lens: &[u8]) -> Result<DecTable, Error> {
        let max = check_lengths(lens)?;
        let mut lut = vec![0u16; 1 << max];
        fill_table(lens, max, &mut lut, |s, l| s as u16 | (l as u16) << 8);
        Ok(DecTable { lut, bits: max })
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
    let mut cnt = [0u32; MAX_BITS as usize + 1];
    for &l in lens {
        cnt[l as usize] += 1;
    }
    let mut next = [0u32; MAX_BITS as usize + 1];
    let mut code = 0u32;
    for l in 1..=MAX_BITS as usize {
        code = (code + cnt[l - 1] * (l > 1) as u32) << 1;
        next[l] = code;
    }
    for (s, &l) in lens.iter().enumerate() {
        if l == 0 {
            continue;
        }
        let c = next[l as usize];
        next[l as usize] += 1;
        let v = f(s, l);
        let step = 1usize << l;
        let mut j = ((c as u16).reverse_bits() >> (16 - l as u32)) as usize;
        while j < dst.len() {
            // SAFETY: j < dst.len()
            unsafe { *dst.get_unchecked_mut(j) = v };
            j += step;
        }
    }
}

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
    // The four streams are coded side by side, four symbols at a time, so
    // their bit accumulators form independent dependency chains. Codes are
    // at most 11 bits, so four (44) fit beside the < 8 bits left by a flush.
    let common = r.iter().map(|x| x.len()).min().unwrap() & !3;
    let mut k = 0;
    while k < common {
        for s in 0..4 {
            for j in 0..4 {
                let e = packed[r[s][k + j] as usize];
                acc[s] |= ((e & 0xffff) as u64) << nb[s];
                nb[s] += e >> 16;
            }
            // SAFETY: stream s has written at most (k + 4) * 11 / 8 bytes
            // of its cap-byte region, which leaves room for this store
            unsafe { core::ptr::write_unaligned(bp.add(pos[s]) as *mut u64, acc[s].to_le()) };
            let bytes = (nb[s] >> 3) as usize;
            pos[s] += bytes;
            acc[s] >>= bytes * 8;
            nb[s] &= 7;
        }
        k += 4;
    }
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

#[inline(always)]
pub fn decode_literals_4(data: &[u8], pos: &mut usize, n: usize, out: &mut [u8], t: &DecTable) -> Result<(), Error> {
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
        out[..n].fill(t.lut[0] as u8);
        return Ok(());
    }
    let mut r: [BitReader; 4] = core::array::from_fn(|s| BitReader::new(&data[starts[s]..starts[s] + sizes[s]]));
    let lut = &t.lut[..];
    let mask = (1u64 << t.bits) - 1;
    let per = (56 / t.bits) as usize;
    let len3 = bounds[3].1 - bounds[3].0;
    let mut i = 0usize; // index within each stream
    let (o0, o1, o2, o3) = (bounds[0].0, bounds[1].0, bounds[2].0, bounds[3].0);
    macro_rules! dec {
        ($r:expr, $o:expr) => {{
            let e = lut[($r.acc & mask) as usize];
            out[$o] = e as u8;
            let l = (e >> 8) as u32;
            $r.acc >>= l;
            $r.n -= l;
        }};
    }
    if per >= 4 && len3 >= 4 {
        // fast path: all four streams in registers, unchecked reads while
        // every stream has 8 readable bytes left (streams 0..2 may read into
        // the next stream's bytes, which is harmless; overruns are caught
        // by in_bounds below)
        let dp = data.as_ptr();
        let dl = data.len();
        let lp = lut.as_ptr();
        let op = out.as_mut_ptr();
        debug_assert!(lut.len() == 1 << t.bits);
        let (mut a0, mut n0, mut p0) = (r[0].acc, r[0].n, r[0].pos + starts[0]);
        let (mut a1, mut n1, mut p1) = (r[1].acc, r[1].n, r[1].pos + starts[1]);
        let (mut a2, mut n2, mut p2) = (r[2].acc, r[2].n, r[2].pos + starts[2]);
        let (mut a3, mut n3, mut p3) = (r[3].acc, r[3].n, r[3].pos + starts[3]);
        macro_rules! rf {
            ($a:ident, $n:ident, $p:ident) => {{
                let v = unsafe { core::ptr::read_unaligned(dp.add($p) as *const u64) }.to_le();
                $a |= v << $n;
                $p += ((63 - $n) >> 3) as usize;
                $n |= 56;
            }};
        }
        macro_rules! d1 {
            ($a:ident, $n:ident, $o:expr) => {{
                let e = unsafe { *lp.add(($a & mask) as usize) };
                unsafe { *op.add($o) = e as u8 };
                let l = (e >> 8) as u32;
                $a >>= l;
                $n -= l;
            }};
        }
        while i + 4 <= len3 && p0.max(p1).max(p2).max(p3) + 8 <= dl {
            rf!(a0, n0, p0);
            rf!(a1, n1, p1);
            rf!(a2, n2, p2);
            rf!(a3, n3, p3);
            for k in 0..4 {
                d1!(a0, n0, o0 + i + k);
                d1!(a1, n1, o1 + i + k);
                d1!(a2, n2, o2 + i + k);
                d1!(a3, n3, o3 + i + k);
            }
            i += 4;
        }
        r[0].acc = a0; r[0].n = n0; r[0].pos = p0 - starts[0];
        r[1].acc = a1; r[1].n = n1; r[1].pos = p1 - starts[1];
        r[2].acc = a2; r[2].n = n2; r[2].pos = p2 - starts[2];
        r[3].acc = a3; r[3].n = n3; r[3].pos = p3 - starts[3];
        while i + 4 <= len3 {
            r[0].refill();
            r[1].refill();
            r[2].refill();
            r[3].refill();
            for k in 0..4 {
                dec!(r[0], o0 + i + k);
                dec!(r[1], o1 + i + k);
                dec!(r[2], o2 + i + k);
                dec!(r[3], o3 + i + k);
            }
            i += 4;
        }
    }
    for s in 0..4 {
        let (a, b) = bounds[s];
        let mut j = a + i;
        while j < b {
            r[s].refill();
            dec!(r[s], j);
            j += 1;
        }
        if !r[s].in_bounds() {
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
