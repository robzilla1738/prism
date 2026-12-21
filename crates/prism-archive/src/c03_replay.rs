#![forbid(unsafe_code)]

//! `C03` — Cross-stream DEFLATE recipe columnarizer + persistent state-conditioned
//! adaptive multi-symbol range coder (`SURVIVES_PRELIMINARY_REVIEW` narrow delta).
//!
//! Splits concatenated `prism-peel` DEFLATE recipes in a `DeflateRecipes` cluster into:
//!   - `meta` (container headers, `profile_id` cluster, block headers, Huffman tables, trailers)
//!   - `hit_runs` (varints across all streams)
//!   - `tags` (`0..=4` coded by a persistent cross-stream Order-2 context-adaptive range coder
//!     conditioned on `(profile_cluster, prev_tag, hit_run_bucket)`!)
//!   - `len_diffs` (`tag == 1` zigzag length deltas)
//!   - `rank_lens` (`tag == 4` chain-rank/length bytes + extras)
//!   - `fallbacks` (`tag == 2/3` `(flag, len_m3, dist)` tuples)
//! Every byte is 100% bit-exact reversible and verified against `CRC32` by `PZX1`.

use prism_isa::{read_varint, write_varint, IsaError};

// ---------------------------------------------------------------------------
// Minimal Pure-Safe Integer Multi-Symbol Range Coder (5-symbol alphabet: 0..=4)
// ---------------------------------------------------------------------------

const RC_ALPHA: usize = 5;
const RC_TOP: u32 = 1 << 24;
const RC_MAX_TOTAL: u16 = 4096;
pub const C03_V3_MAGIC: [u8; 4] = *b"C03\x03";

#[derive(Clone, Copy)]
struct CtxModel<const N: usize> {
    freq: [u16; N],
    total: u16,
}

impl<const N: usize> CtxModel<N> {
    fn new() -> Self {
        Self {
            freq: [1; N],
            total: N as u16,
        }
    }

    fn cdf(&self, sym: usize) -> (u16, u16, u16) {
        let mut lo = 0u16;
        for f in &self.freq[..sym] {
            lo += *f;
        }
        (lo, self.freq[sym], self.total)
    }

    fn lookup(&self, target: u16) -> (usize, u16, u16) {
        let mut acc = 0u16;
        for s in 0..N {
            let f = self.freq[s];
            if target < acc + f {
                return (s, acc, f);
            }
            acc += f;
        }
        (N - 1, self.total - self.freq[N - 1], self.freq[N - 1])
    }

    fn update(&mut self, sym: usize) {
        self.freq[sym] += 8;
        self.total += 8;
        if self.total > RC_MAX_TOTAL {
            let mut sum = 0u16;
            for f in &mut self.freq {
                *f = (*f / 2).max(1);
                sum += *f;
            }
            self.total = sum;
        }
    }
}

type CtxModel5 = CtxModel<RC_ALPHA>;

struct RangeEnc {
    low: u64,
    range: u32,
    out: Vec<u8>,
    cache: u8,
    cache_size: u64,
    started: bool,
}

impl RangeEnc {
    fn new() -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            out: Vec::new(),
            cache: 0,
            cache_size: 0,
            started: false,
        }
    }

    fn shift_low(&mut self) {
        let low_hi = (self.low >> 32) as u8;
        let carry = (self.low as u32) < 0xFF00_0000 || low_hi != 0;
        if carry {
            if self.started {
                let mut temp = self.cache;
                loop {
                    self.out.push(temp.wrapping_add(low_hi));
                    temp = 0xFF;
                    self.cache_size -= 1;
                    if self.cache_size == 0 {
                        break;
                    }
                }
            }
            self.cache = (self.low >> 24) as u8;
            self.started = true;
            self.cache_size = 1;
        } else {
            self.cache_size += 1;
        }
        self.low = ((self.low as u32) << 8) as u64;
    }

    fn encode(&mut self, lo: u16, freq: u16, total: u16) {
        let step = self.range / total as u32;
        self.low += step as u64 * lo as u64;
        self.range = step * freq as u32;
        while self.range < RC_TOP {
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

struct RangeDec<'a> {
    data: &'a [u8],
    pos: usize,
    code: u32,
    range: u32,
}

impl<'a> RangeDec<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            pos: 0,
            code: 0,
            range: u32::MAX,
        };
        for _ in 0..4 {
            let b = d.next_byte();
            d.code = (d.code << 8) | b as u32;
        }
        d
    }

    fn next_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn decode<const N: usize>(&mut self, model: &CtxModel<N>) -> Result<usize, IsaError> {
        let step = self.range / model.total as u32;
        if step == 0 {
            return Err(IsaError::CorruptStream("C03 range coder underflow"));
        }
        let target = (self.code / step).min(model.total as u32 - 1) as u16;
        let (sym, lo, freq) = model.lookup(target);
        self.code -= step * lo as u32;
        self.range = step * freq as u32;
        while self.range < RC_TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next_byte() as u32;
        }
        Ok(sym)
    }
}

#[inline]
fn profile_bucket(pid: u8) -> usize {
    match pid {
        0 | 1 | 6 | 10 | 16 => 0,
        2 | 5 | 14 | 15 => 1,
        3 | 8 | 13 | 18 => 2,
        _ => 3, // 4, 7, 9, 11, 12, 17, 19, 20, 21
    }
}

#[inline]
fn hit_bucket(hr: u64) -> usize {
    match hr {
        0 => 0,
        1..=2 => 1,
        3..=7 => 2,
        _ => 3,
    }
}

#[inline]
fn ctx_idx(p_blk: usize, prev_tag: usize, prev_prev_tag: usize, hr: u64) -> usize {
    // 4 profile clusters * 6 prev_tag (0..=4, 5=start) * 4 hr_bucket = 96 contexts
    // (+ coarse blend on prev_prev_tag via parity -> 192 contexts).
    let pp = usize::from(prev_prev_tag == 0 || prev_prev_tag == 4);
    ((((p_blk * 6) + prev_tag) * 4) + hit_bucket(hr)) * 2 + pp
}

// ---------------------------------------------------------------------------
// Exact `prism-peel` DEFLATE Recipe Parser & Columnar Splitter
// ---------------------------------------------------------------------------

fn read_raw_varint(buf: &[u8], cur: &mut usize, out: &mut Vec<u8>) -> Option<u64> {
    let start = *cur;
    let v = read_varint(buf, cur).ok()?;
    out.extend_from_slice(&buf[start..*cur]);
    Some(v)
}

/// Persistent cross-stream adaptive range coding over extracted `(profile_id, tag, hit_run)` tuples.
fn rc_encode_tags(tuples: &[(u8, u8, u64)]) -> Vec<u8> {
    let mut models = [CtxModel5::new(); 192];
    let mut enc = RangeEnc::new();
    let mut prev = 5usize;
    let mut prev_prev = 5usize;
    for &(pid, tag, hr) in tuples {
        let ci = ctx_idx(profile_bucket(pid), prev, prev_prev, hr);
        let sym = (tag as usize).min(RC_ALPHA - 1);
        let (lo, freq, tot) = models[ci].cdf(sym);
        enc.encode(lo, freq, tot);
        models[ci].update(sym);
        prev_prev = prev;
        prev = sym;
    }
    enc.finish()
}

fn rc_decode_tags(encoded: &[u8], meta_tags: &[(u8, u64)]) -> Result<Vec<u8>, IsaError> {
    let mut models = [CtxModel5::new(); 192];
    let mut dec = RangeDec::new(encoded);
    let mut out = Vec::with_capacity(meta_tags.len());
    let mut prev = 5usize;
    let mut prev_prev = 5usize;
    for &(pid, hr) in meta_tags {
        let ci = ctx_idx(profile_bucket(pid), prev, prev_prev, hr);
        let sym = dec.decode(&models[ci])?;
        models[ci].update(sym);
        out.push(sym as u8);
        prev_prev = prev;
        prev = sym;
    }
    Ok(out)
}

/// Per-recipe pre-parsed token stream record collected at peel time by `max_pack.rs`
/// (exact token boundaries without guessing block ends!).
#[derive(Clone, Debug)]
pub struct TreeDeltaBlock {
    pub hlit: usize,
    pub hdist: usize,
    pub ll_d_deltas: Vec<u8>,
    pub exact_rle: u8,
    pub cl_deltas: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct C03RecipeTokens {
    pub meta: Vec<u8>,
    pub profile_id: u8,
    pub block_op_counts: Vec<usize>,
    pub hit_runs: Vec<u64>,
    pub tags: Vec<u8>,
    pub len_diffs: Vec<u8>,
    pub rank_lens: Vec<u8>,
    pub fallbacks: Vec<u8>,
    pub trailer: Vec<u8>,
    pub tree_blocks: Vec<TreeDeltaBlock>,
}

#[inline]
fn tree_ll_d_ctx(is_dist: bool, prev_val: u8, idx: usize) -> usize {
    (usize::from(is_dist) << 5)
        | (prev_val as usize & 15)
        | if prev_val == 0 && idx < 256 { 16 } else { 0 }
}

fn rc_encode_tree_blocks(blocks: &[&TreeDeltaBlock]) -> Vec<u8> {
    let mut m_lld = [CtxModel::<17>::new(); 64];
    let mut m_rle = [CtxModel::<2>::new(); 2];
    let mut m_cl = [CtxModel::<9>::new(); 8];
    let mut enc = RangeEnc::new();
    let mut prev_rle = 1usize;
    for blk in blocks {
        let mut pv = 0u8;
        for i in 0..blk.hlit {
            let sym = blk.ll_d_deltas[i] as usize;
            let ci = tree_ll_d_ctx(false, pv, i);
            let (lo, fr, tot) = m_lld[ci].cdf(sym);
            enc.encode(lo, fr, tot);
            m_lld[ci].update(sym);
            pv = blk.ll_d_deltas[i];
        }
        pv = 0;
        for i in 0..blk.hdist {
            let sym = blk.ll_d_deltas[blk.hlit + i] as usize;
            let ci = tree_ll_d_ctx(true, pv, i);
            let (lo, fr, tot) = m_lld[ci].cdf(sym);
            enc.encode(lo, fr, tot);
            m_lld[ci].update(sym);
            pv = blk.ll_d_deltas[blk.hlit + i];
        }
        let rsym = usize::from(blk.exact_rle != 0);
        let (lo, fr, tot) = m_rle[prev_rle].cdf(rsym);
        enc.encode(lo, fr, tot);
        m_rle[prev_rle].update(rsym);
        prev_rle = rsym;
        pv = 0;
        for &d in &blk.cl_deltas {
            let sym = d as usize;
            let ci = pv as usize & 7;
            let (lo, fr, tot) = m_cl[ci].cdf(sym);
            enc.encode(lo, fr, tot);
            m_cl[ci].update(sym);
            pv = d;
        }
    }
    enc.finish()
}

/// Convert an `env = 1/2/3` `prism-peel` recipe to an empirical-tree delta recipe
/// (`env = 6/7/8`) using `#261` §1's exact canonical Huffman + greedy CL-RLE predictor.
/// Returns `None` if no dynamic (`btype == 2`) block is present or on any parse/bound mismatch.
pub fn convert_recipe_to_c03_v3(recipe: &[u8], plaintext: &[u8]) -> Option<Vec<u8>> {
    use prism_vm::deflate_replay::{
        encode_dist_sym, encode_greedy_cl_rle, encode_len_sym, predict_huffman_lengths, CL_ORDER,
        DeflateToken,
    };
    let mut pred = Box::new(prism_vm::deflate_replay::ReferenceLzPredictor::new(0));
    let mut cur = 0usize;
    let mut out = Vec::with_capacity(recipe.len());
    let kind = *recipe.get(cur)?;
    cur += 1;
    if !(1..=3).contains(&kind) {
        return None;
    }
    out.push(kind + 5);
    match kind {
        1 => {}
        2 | 3 => {
            let hlen = usize::try_from(read_raw_varint(recipe, &mut cur, &mut out)?).ok()?;
            let hend = cur.checked_add(hlen)?;
            if hend > recipe.len() {
                return None;
            }
            out.extend_from_slice(&recipe[cur..hend]);
            cur = hend;
        }
        _ => return None,
    }
    let profile_id = *recipe.get(cur)?;
    if (profile_id as usize) >= prism_vm::deflate_replay::PREDICTOR_PROFILES.len() {
        return None;
    }
    cur += 1;
    out.push(profile_id);
    pred.reset(profile_id);
    let n_blocks = read_raw_varint(recipe, &mut cur, &mut out)? as usize;
    let mut converted_dyn = 0usize;

    for _ in 0..n_blocks {
        let bhdr = *recipe.get(cur)?;
        cur += 1;
        out.push(bhdr);
        let btype = (bhdr >> 1) & 3;
        let plain_len = read_raw_varint(recipe, &mut cur, &mut out)? as usize;
        let block_end = pred.pos().checked_add(plain_len)?;
        if block_end > plaintext.len() {
            return None;
        }
        if btype == 0 {
            if cur + 3 > recipe.len() {
                return None;
            }
            out.extend_from_slice(&recipe[cur..cur + 3]);
            cur += 3;
            pred.advance(plaintext, plain_len);
            continue;
        }
        if btype == 1 {
            let tok_start = cur;
            let mut pending_hits = read_varint(recipe, &mut cur).ok()? as usize;
            while pred.pos() < block_end {
                let g = pred.predict(plaintext, block_end);
                let step = if pending_hits > 0 {
                    pending_hits -= 1;
                    match g {
                        DeflateToken::Literal(_) => 1,
                        DeflateToken::Match { len, .. } => len as usize,
                    }
                } else {
                    let tag = *recipe.get(cur)?;
                    cur += 1;
                    let s = match tag {
                        0 => 1,
                        1 => {
                            let plen = match g {
                                DeflateToken::Match { len, .. } => len as i64,
                                _ => return None,
                            };
                            let len = (plen + prism_isa::zig_zag_decode(read_varint(recipe, &mut cur).ok()?)) as usize;
                            if !(3..=258).contains(&len) {
                                return None;
                            }
                            len
                        }
                        2 | 3 => {
                            let len_m3 = *recipe.get(cur)?;
                            cur += 1;
                            let _ = read_varint(recipe, &mut cur).ok()?;
                            len_m3 as usize + 3
                        }
                        4 => {
                            let packed = *recipe.get(cur)?;
                            cur += 1;
                            if (packed & 15) < 15 {
                                (packed & 15) as usize + 3
                            } else {
                                read_varint(recipe, &mut cur).ok()? as usize + 18
                            }
                        }
                        _ => return None,
                    };
                    if pred.pos() + s < block_end {
                        pending_hits = read_varint(recipe, &mut cur).ok()? as usize;
                    }
                    s
                };
                pred.advance(plaintext, step);
            }
            if pred.pos() != block_end {
                return None;
            }
            out.extend_from_slice(&recipe[tok_start..cur]);
            continue;
        }
        if btype != 2 || cur + 3 > recipe.len() {
            return None;
        }
        let hlit_m257 = recipe[cur];
        let hdist_m1 = recipe[cur + 1];
        let hclen_m4 = recipe[cur + 2];
        let hlit = hlit_m257 as usize + 257;
        let hdist = hdist_m1 as usize + 1;
        let hclen = hclen_m4 as usize + 4;
        cur += 3;
        if hlit > 286 || hdist > 32 || hclen > 19 || cur + hclen > recipe.len() {
            return None;
        }
        let mut cl_lens = [0u8; 19];
        for i in 0..hclen {
            let l = recipe[cur + i];
            if l > 7 {
                return None;
            }
            cl_lens[CL_ORDER[i]] = l;
        }
        cur += hclen;
        let n_rle = read_varint(recipe, &mut cur).ok()? as usize;
        let mut raw_rle_ops: Vec<(u8, u8)> = Vec::with_capacity(n_rle.min(512));
        let mut all_lens = vec![0u8; hlit + hdist];
        let mut all_len = 0usize;
        for _ in 0..n_rle {
            let sym = *recipe.get(cur)?;
            cur += 1;
            if sym >= 19 {
                return None;
            }
            let ex = match sym {
                0..=15 => {
                    if all_len >= all_lens.len() {
                        return None;
                    }
                    all_lens[all_len] = sym;
                    all_len += 1;
                    0
                }
                16 => {
                    let e = *recipe.get(cur)?;
                    cur += 1;
                    if all_len == 0 {
                        return None;
                    }
                    let prev = all_lens[all_len - 1];
                    let rep = 3 + e as usize;
                    if all_len + rep > all_lens.len() {
                        return None;
                    }
                    all_lens[all_len..all_len + rep].fill(prev);
                    all_len += rep;
                    e
                }
                17 => {
                    let e = *recipe.get(cur)?;
                    cur += 1;
                    let rep = 3 + e as usize;
                    if all_len + rep > all_lens.len() {
                        return None;
                    }
                    all_lens[all_len..all_len + rep].fill(0);
                    all_len += rep;
                    e
                }
                18 => {
                    let e = *recipe.get(cur)?;
                    cur += 1;
                    let rep = 11 + e as usize;
                    if all_len + rep > all_lens.len() {
                        return None;
                    }
                    all_lens[all_len..all_len + rep].fill(0);
                    all_len += rep;
                    e
                }
                _ => return None,
            };
            raw_rle_ops.push((sym, ex));
        }
        if all_len != all_lens.len() {
            return None;
        }
        let tok_start = cur;
        let mut freq_ll = [0u32; 286];
        freq_ll[256] = 1;
        let mut freq_d = [0u32; 32];
        let mut pending_hits = read_varint(recipe, &mut cur).ok()? as usize;
        while pred.pos() < block_end {
            let g = pred.predict(plaintext, block_end);
            let tok = if pending_hits > 0 {
                pending_hits -= 1;
                g
            } else {
                let tag = *recipe.get(cur)?;
                cur += 1;
                let actual = match tag {
                    0 => DeflateToken::Literal(plaintext[pred.pos()]),
                    1 => {
                        let (plen, pdist) = match g {
                            DeflateToken::Match { len, dist, .. } => (len as i64, dist),
                            _ => return None,
                        };
                        let len = (plen + prism_isa::zig_zag_decode(read_varint(recipe, &mut cur).ok()?)) as u16;
                        if !(3..=258).contains(&len) {
                            return None;
                        }
                        DeflateToken::Match { len, dist: pdist, alt_258: false }
                    }
                    2 | 3 => {
                        let len = *recipe.get(cur)? as u16 + 3;
                        cur += 1;
                        let dist = u16::try_from(read_varint(recipe, &mut cur).ok()?).ok()?.checked_add(1)?;
                        DeflateToken::Match { len, dist, alt_258: tag == 3 }
                    }
                    4 => {
                        let packed = *recipe.get(cur)?;
                        cur += 1;
                        let rank = packed >> 4;
                        let len_code = packed & 15;
                        let len = if len_code < 15 {
                            len_code as u16 + 3
                        } else {
                            u16::try_from(read_varint(recipe, &mut cur).ok()?).ok()?.checked_add(18)?
                        };
                        let dist = pred.dist_at_chain_rank(plaintext, rank).ok()?;
                        DeflateToken::Match { len, dist, alt_258: false }
                    }
                    _ => return None,
                };
                let step = match actual {
                    DeflateToken::Literal(_) => 1,
                    DeflateToken::Match { len, .. } => len as usize,
                };
                if pred.pos() + step < block_end {
                    pending_hits = read_varint(recipe, &mut cur).ok()? as usize;
                }
                actual
            };
            match tok {
                DeflateToken::Literal(b) => {
                    freq_ll[b as usize] += 1;
                    pred.advance(plaintext, 1);
                }
                DeflateToken::Match { len, dist, alt_258 } => {
                    let (lsym, _, _) = encode_len_sym(len, alt_258);
                    if lsym < hlit {
                        freq_ll[lsym] += 1;
                    }
                    let (dsym, _, _) = encode_dist_sym(dist);
                    if dsym < hdist {
                        freq_d[dsym] += 1;
                    }
                    pred.advance(plaintext, len as usize);
                }
            }
        }
        if pred.pos() != block_end {
            return None;
        }
        let tok_end = cur;

        let pred_ll = predict_huffman_lengths(&freq_ll[..hlit], 15);
        let pred_d = predict_huffman_lengths(&freq_d[..hdist], 15);
        out.push(hlit_m257);
        out.push(hdist_m1);
        out.push(hclen_m4);
        for i in 0..hlit {
            let act = all_lens[i];
            if act > 15 {
                return None;
            }
            out.push(if act == pred_ll[i] { 0 } else { act + 1 });
        }
        for i in 0..hdist {
            let act = all_lens[hlit + i];
            if act > 15 {
                return None;
            }
            out.push(if act == pred_d[i] { 0 } else { act + 1 });
        }
        let greedy = encode_greedy_cl_rle(&all_lens);
        let is_exact = greedy == raw_rle_ops;
        out.push(u8::from(is_exact));
        let use_ops: &[(u8, u8)] = if is_exact {
            &greedy
        } else {
            write_varint(raw_rle_ops.len() as u64, &mut out);
            for &(sym, ex) in &raw_rle_ops {
                out.push(sym);
                if sym >= 16 {
                    out.push(ex);
                }
            }
            &raw_rle_ops
        };
        let mut cl_freq = [0u32; 19];
        for &(sym, _) in use_ops {
            cl_freq[sym as usize] += 1;
        }
        let pred_cl = predict_huffman_lengths(&cl_freq, 7);
        for i in 0..hclen {
            let sym = CL_ORDER[i];
            let act = cl_lens[sym];
            out.push(if act == pred_cl[sym] { 0 } else { act + 1 });
        }
        out.extend_from_slice(&recipe[tok_start..tok_end]);
        converted_dyn += 1;
    }

    if converted_dyn == 0 {
        return None;
    }
    out.extend_from_slice(&recipe[cur..]);
    Some(out)
}

/// Parse one raw `prism-peel` recipe **with its exact plaintext** (exact block boundary!).
pub fn split_recipe_with_plaintext(recipe: &[u8], plaintext: &[u8]) -> Option<C03RecipeTokens> {
    let mut pred = Box::new(prism_vm::deflate_replay::ReferenceLzPredictor::new(0));
    let mut cur = 0usize;
    let mut meta = Vec::new();
    let kind = *recipe.get(cur)?;
    cur += 1;
    meta.push(kind);
    match kind {
        1 | 6 => {} // raw deflate (v2=1, v3 emp-tree=6)
        2 | 3 | 7 | 8 => {
            // zlib (2/7) or gzip (3/8): varint header length + raw header bytes
            let hlen = usize::try_from(read_raw_varint(recipe, &mut cur, &mut meta)?).ok()?;
            let hend = cur.checked_add(hlen)?;
            if hend > recipe.len() {
                return None;
            }
            meta.extend_from_slice(&recipe[cur..hend]);
            cur = hend;
        }
        _ => return None,
    }
    let emp_tree = kind >= 6;
    let profile_id = *recipe.get(cur)?;
    if (profile_id as usize) >= prism_vm::deflate_replay::PREDICTOR_PROFILES.len() {
        return None;
    }
    cur += 1;
    meta.push(profile_id);
    pred.reset(profile_id);
    let n_blocks = read_raw_varint(recipe, &mut cur, &mut meta)? as usize;

    let mut block_op_counts = Vec::with_capacity(n_blocks);
    let mut hit_runs = Vec::new();
    let mut tags = Vec::new();
    let mut len_diffs = Vec::new();
    let mut rank_lens = Vec::new();
    let mut fallbacks = Vec::new();
    let mut tree_blocks = Vec::new();

    for _ in 0..n_blocks {
        let bhdr = *recipe.get(cur)?;
        cur += 1;
        meta.push(bhdr);
        let btype = (bhdr >> 1) & 3;
        let plain_len = read_raw_varint(recipe, &mut cur, &mut meta)? as usize;
        let block_end = pred.pos().checked_add(plain_len)?;
        if block_end > plaintext.len() {
            return None;
        }
        if btype == 0 {
            if cur + 3 > recipe.len() {
                return None;
            }
            meta.extend_from_slice(&recipe[cur..cur + 3]);
            cur += 3;
            pred.advance(plaintext, plain_len);
            block_op_counts.push(0);
            continue;
        }
        if btype == 2 && emp_tree {
            if cur + 3 > recipe.len() {
                return None;
            }
            let hlit = recipe[cur] as usize + 257;
            let hdist = recipe[cur + 1] as usize + 1;
            let hclen = recipe[cur + 2] as usize + 4;
            meta.extend_from_slice(&recipe[cur..cur + 3]);
            cur += 3;
            let n_lld = hlit + hdist;
            if hlit > 286 || hdist > 32 || hclen > 19 || cur + n_lld >= recipe.len() {
                return None;
            }
            let ll_d_deltas = recipe[cur..cur + n_lld].to_vec();
            cur += n_lld;
            let exact_rle = recipe[cur];
            cur += 1;
            if exact_rle == 0 {
                let n_rle = read_raw_varint(recipe, &mut cur, &mut meta)? as usize;
                for _ in 0..n_rle {
                    let sym = *recipe.get(cur)?;
                    cur += 1;
                    meta.push(sym);
                    if sym >= 16 {
                        let ex = *recipe.get(cur)?;
                        cur += 1;
                        meta.push(ex);
                    }
                }
            } else if exact_rle != 1 {
                return None;
            }
            if cur + hclen > recipe.len() {
                return None;
            }
            let cl_deltas = recipe[cur..cur + hclen].to_vec();
            cur += hclen;
            tree_blocks.push(TreeDeltaBlock {
                hlit,
                hdist,
                ll_d_deltas,
                exact_rle,
                cl_deltas,
            });
        } else if btype == 2 {
            if cur + 3 > recipe.len() {
                return None;
            }
            let hclen_m4 = recipe[cur + 2] as usize;
            meta.extend_from_slice(&recipe[cur..cur + 3]);
            cur += 3;
            let cl_bytes = hclen_m4 + 4;
            if cur + cl_bytes > recipe.len() {
                return None;
            }
            meta.extend_from_slice(&recipe[cur..cur + cl_bytes]);
            cur += cl_bytes;
            let n_rle = read_raw_varint(recipe, &mut cur, &mut meta)? as usize;
            for _ in 0..n_rle {
                let sym = *recipe.get(cur)?;
                cur += 1;
                meta.push(sym);
                if sym >= 16 {
                    let ex = *recipe.get(cur)?;
                    cur += 1;
                    meta.push(ex);
                }
            }
        } else if btype != 1 {
            return None;
        }

        let mut ops = 0usize;
        if plain_len == 0 {
            let hr = read_varint(recipe, &mut cur).ok()?;
            if hr != 0 {
                return None;
            }
            block_op_counts.push(0);
            continue;
        }
        while pred.pos() < block_end {
            let hr = read_varint(recipe, &mut cur).ok()?;
            hit_runs.push(hr);
            for _ in 0..hr {
                let g = pred.predict(plaintext, block_end);
                let step = match g {
                    prism_vm::deflate_replay::DeflateToken::Literal(_) => 1,
                    prism_vm::deflate_replay::DeflateToken::Match { len, .. } => len as usize,
                };
                pred.advance(plaintext, step);
            }
            if pred.pos() >= block_end {
                tags.push(0xFF); // sentinel: block ended cleanly on hit run (no mismatch tag!)
                ops += 1;
                break;
            }
            let tag = *recipe.get(cur)?;
            cur += 1;
            tags.push(tag);
            ops += 1;
            match tag {
                0 => pred.advance(plaintext, 1),
                1 => {
                    let g = pred.predict(plaintext, block_end);
                    let plen = match g {
                        prism_vm::deflate_replay::DeflateToken::Match { len, .. } => len as i64,
                        _ => return None,
                    };
                    let start = cur;
                    let zz = read_varint(recipe, &mut cur).ok()?;
                    len_diffs.extend_from_slice(&recipe[start..cur]);
                    let diff = prism_isa::zig_zag_decode(zz);
                    let len = (plen + diff) as usize;
                    if !(3..=258).contains(&len) {
                        return None;
                    }
                    pred.advance(plaintext, len);
                }
                2 | 3 => {
                    let len_m3 = *recipe.get(cur)?;
                    cur += 1;
                    let start = cur;
                    let _dist_m1 = read_varint(recipe, &mut cur).ok()?;
                    fallbacks.push(tag - 2);
                    fallbacks.push(len_m3);
                    fallbacks.extend_from_slice(&recipe[start..cur]);
                    pred.advance(plaintext, len_m3 as usize + 3);
                }
                4 => {
                    let packed = *recipe.get(cur)?;
                    cur += 1;
                    rank_lens.push(packed);
                    let lm3 = packed & 15;
                    let len = if lm3 < 15 {
                        lm3 as usize + 3
                    } else {
                        let start = cur;
                        let ex = read_varint(recipe, &mut cur).ok()? as usize;
                        rank_lens.extend_from_slice(&recipe[start..cur]);
                        ex + 18
                    };
                    pred.advance(plaintext, len);
                }
                _ => return None,
            }
        }
        if pred.pos() != block_end {
            return None;
        }
        block_op_counts.push(ops);
    }

    let trailer = recipe[cur..].to_vec();
    Some(C03RecipeTokens {
        meta,
        profile_id,
        block_op_counts,
        hit_runs,
        tags,
        len_diffs,
        rank_lens,
        fallbacks,
        trailer,
        tree_blocks,
    })
}

/// Encode a cluster of pre-parsed `C03RecipeTokens` into a complete `PZX1` frame:
/// `[PZX1 hdr (13B)] [rc_len:u32le] [persistent_rc_tags] [PZS\x07(columns)]`.
pub fn encode_c03_parsed(
    raw_concat: &[u8],
    recipes: &[&C03RecipeTokens],
    encode_inner: impl FnOnce(&[u8]) -> Vec<u8>,
) -> Option<Vec<u8>> {
    if recipes.len() < 2 {
        return None;
    }
    let total_tags: usize = recipes
        .iter()
        .flat_map(|r| r.tags.iter())
        .filter(|&&t| t != 0xFF)
        .count();
    if total_tags < 32 {
        return None;
    }

    let mut tag_tuples = Vec::with_capacity(total_tags);
    let mut columns = Vec::with_capacity(raw_concat.len());
    write_varint(recipes.len() as u64, &mut columns);

    let mut all_meta = Vec::new();
    let mut all_hr = Vec::new();
    let mut all_end_flags = Vec::new();
    let mut all_ld = Vec::new();
    let mut all_rl = Vec::new();
    let mut all_fb = Vec::new();
    let mut all_tr = Vec::new();

    for r in recipes {
        write_varint(r.meta.len() as u64, &mut columns);
        write_varint(r.block_op_counts.len() as u64, &mut columns);
        for &oc in &r.block_op_counts {
            write_varint(oc as u64, &mut columns);
        }
        write_varint(r.trailer.len() as u64, &mut columns);
        all_meta.extend_from_slice(&r.meta);
        all_tr.extend_from_slice(&r.trailer);
        all_ld.extend_from_slice(&r.len_diffs);
        all_rl.extend_from_slice(&r.rank_lens);
        all_fb.extend_from_slice(&r.fallbacks);
        debug_assert_eq!(r.hit_runs.len(), r.tags.len());
        for (&hr, &tag) in r.hit_runs.iter().zip(r.tags.iter()) {
            write_varint(hr, &mut all_hr);
            if tag == 0xFF {
                all_end_flags.push(1u8);
            } else {
                all_end_flags.push(0u8);
                tag_tuples.push((r.profile_id, tag, hr));
            }
        }
    }

    let rc_tags = rc_encode_tags(&tag_tuples);
    let has_v3_trees = recipes.iter().any(|r| !r.tree_blocks.is_empty());
    let rc_tree = if has_v3_trees {
        let all_tb: Vec<&TreeDeltaBlock> =
            recipes.iter().flat_map(|r| r.tree_blocks.iter()).collect();
        Some(rc_encode_tree_blocks(&all_tb))
    } else {
        None
    };
    for slice in [&all_meta, &all_hr, &all_end_flags, &all_ld, &all_rl, &all_fb, &all_tr] {
        write_varint(slice.len() as u64, &mut columns);
    }
    for slice in [&all_meta, &all_hr, &all_end_flags, &all_ld, &all_rl, &all_fb, &all_tr] {
        columns.extend_from_slice(slice);
    }

    let inner_frame = encode_inner(&columns);
    let payload = if let Some(rt) = rc_tree {
        let mut p = Vec::with_capacity(4 + 4 + rc_tags.len() + 4 + rt.len() + inner_frame.len());
        p.extend_from_slice(&C03_V3_MAGIC);
        p.extend_from_slice(&(rc_tags.len() as u32).to_le_bytes());
        p.extend_from_slice(&rc_tags);
        p.extend_from_slice(&(rt.len() as u32).to_le_bytes());
        p.extend_from_slice(&rt);
        p.extend_from_slice(&inner_frame);
        p
    } else {
        let mut p = Vec::with_capacity(4 + rc_tags.len() + inner_frame.len());
        p.extend_from_slice(&(rc_tags.len() as u32).to_le_bytes());
        p.extend_from_slice(&rc_tags);
        p.extend_from_slice(&inner_frame);
        p
    };
    crate::xforms::wrap_pzx(crate::xforms::XFORM_C03_REPLAY, raw_concat, &payload)
}

/// Exact inverse of [`encode_c03_parsed`], invoked via `decode_pzx_with`.
/// Supports both `C03 v3` (`C03\x03` magic + persistent empirical-tree RC) and legacy `C03 v2`.
pub fn decode_c03_frame_with(
    payload: &[u8],
    orig_len: usize,
    decode_inner: impl FnOnce(&[u8]) -> Result<Vec<u8>, IsaError>,
) -> Result<Vec<u8>, IsaError> {
    if payload.starts_with(&C03_V3_MAGIC) {
        let mut off = 4usize;
        if off + 4 > payload.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let rc_len = u32::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
        ]) as usize;
        off += 4;
        if off.checked_add(rc_len).is_none_or(|e| e + 4 > payload.len()) {
            return Err(IsaError::CorruptStream("C03 v3 rc_len out of bounds"));
        }
        let rc_tags = &payload[off..off + rc_len];
        off += rc_len;
        let tree_len = u32::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
        ]) as usize;
        off += 4;
        if off.checked_add(tree_len).is_none_or(|e| e > payload.len()) {
            return Err(IsaError::CorruptStream("C03 v3 tree_len out of bounds"));
        }
        let rc_tree = &payload[off..off + tree_len];
        off += tree_len;
        let columns = decode_inner(&payload[off..])?;
        return decode_c03_columns(columns.as_slice(), rc_tags, Some(rc_tree), orig_len);
    }
    if payload.len() < 4 {
        return Err(IsaError::UnexpectedEof);
    }
    let rc_len = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    if 4usize.checked_add(rc_len).is_none_or(|e| e > payload.len()) {
        return Err(IsaError::CorruptStream("C03 rc_len out of bounds"));
    }
    let rc_tags = &payload[4..4 + rc_len];
    let columns = decode_inner(&payload[4 + rc_len..])?;
    decode_c03_columns(columns.as_slice(), rc_tags, None, orig_len)
}

fn decode_c03_columns(
    columns: &[u8],
    rc_tags: &[u8],
    rc_tree: Option<&[u8]>,
    orig_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let mut cur = 0usize;
    let n_recipes = usize::try_from(read_varint(columns, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("C03 n_recipes overflow"))?;
    let mut r_specs: Vec<(usize, Vec<usize>, usize)> = Vec::with_capacity(n_recipes.min(65536));
    for _ in 0..n_recipes {
        let meta_len = usize::try_from(read_varint(columns, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("C03 meta_len overflow"))?;
        let n_blk = usize::try_from(read_varint(columns, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("C03 n_blk overflow"))?;
        let mut ops = Vec::with_capacity(n_blk.min(4096));
        for _ in 0..n_blk {
            let oc = usize::try_from(read_varint(columns, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("C03 op count overflow"))?;
            ops.push(oc);
        }
        let tr_len = usize::try_from(read_varint(columns, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("C03 trailer_len overflow"))?;
        r_specs.push((meta_len, ops, tr_len));
    }

    let mut slens = [0usize; 7];
    for slot in &mut slens {
        *slot = usize::try_from(read_varint(columns, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("C03 slice len overflow"))?;
    }
    let mut slices = [&[][..]; 7];
    for (i, &l) in slens.iter().enumerate() {
        let end = cur.checked_add(l).ok_or(IsaError::UnexpectedEof)?;
        if end > columns.len() {
            return Err(IsaError::UnexpectedEof);
        }
        slices[i] = &columns[cur..end];
        cur = end;
    }
    if cur != columns.len() {
        return Err(IsaError::CorruptStream("C03 trailing bytes in columns"));
    }

    let [all_meta, all_hr, all_end_flags, all_ld, all_rl, all_fb, all_tr] = slices;

    // First walk metadata + hit_runs + end_flags to reconstruct exact `(profile_id, hr)` contexts for RC!
    let mut mp = 0usize;
    let mut hp = 0usize;
    let mut ep = 0usize;
    let mut tp = 0usize;
    let mut tag_ctx = Vec::new();
    let mut recipe_pids = Vec::with_capacity(n_recipes);

    for (meta_len, ops, _tr_len) in &r_specs {
        let mend = mp.checked_add(*meta_len).ok_or(IsaError::UnexpectedEof)?;
        if mend > all_meta.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let meta = &all_meta[mp..mend];
        mp = mend;
        // Extract profile_id from meta header.
        let mut mc = 0usize;
        let kind = *meta.get(mc).ok_or(IsaError::UnexpectedEof)?;
        mc += 1;
        match kind {
            1 | 6 => {}
            2 | 3 | 7 | 8 => {
                let hlen = usize::try_from(read_varint(meta, &mut mc)?)
                    .map_err(|_| IsaError::CorruptStream("C03 hdr len overflow"))?;
                mc = mc.checked_add(hlen).ok_or(IsaError::UnexpectedEof)?;
            }
            _ => return Err(IsaError::CorruptStream("C03 bad recipe kind")),
        }
        let pid = *meta.get(mc).ok_or(IsaError::UnexpectedEof)?;
        recipe_pids.push(pid);

        for &oc in ops {
            for _ in 0..oc {
                let hr = read_varint(all_hr, &mut hp)?;
                let is_end = *all_end_flags.get(ep).ok_or(IsaError::UnexpectedEof)?;
                ep += 1;
                if is_end == 0 {
                    tag_ctx.push((pid, hr));
                }
            }
        }
    }
    let decoded_tags = rc_decode_tags(rc_tags, &tag_ctx)?;
    let mut tree_dec = rc_tree.map(RangeDec::new);
    let mut m_lld = [CtxModel::<17>::new(); 64];
    let mut m_rle = [CtxModel::<2>::new(); 2];
    let mut m_cl = [CtxModel::<9>::new(); 8];
    let mut prev_rle = 1usize;

    // Second pass: rebuild exact concatenated `prism-peel` recipes byte-for-byte!
    let mut out = Vec::with_capacity(orig_len);
    mp = 0;
    hp = 0;
    ep = 0;
    let mut lp = 0usize;
    let mut rp = 0usize;
    let mut fp = 0usize;
    let mut trp = 0usize;

    for (ri, (meta_len, ops, tr_len)) in r_specs.into_iter().enumerate() {
        let mend = mp.checked_add(meta_len).ok_or(IsaError::UnexpectedEof)?;
        if mend > all_meta.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let meta = &all_meta[mp..mend];
        mp = mend;
        let mut mc = 0usize;
        let kind = *meta.get(mc).ok_or(IsaError::UnexpectedEof)?;
        let emp_tree = kind >= 6;
        out.push(kind);
        mc += 1;
        match kind {
            1 | 6 => {}
            2 | 3 | 7 | 8 => {
                let hstart = mc;
                let hlen = usize::try_from(read_varint(meta, &mut mc)?)
                    .map_err(|_| IsaError::CorruptStream("C03 hdr len overflow"))?;
                let hend = mc.checked_add(hlen).ok_or(IsaError::UnexpectedEof)?;
                if hend > meta.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                out.extend_from_slice(&meta[hstart..hend]);
                mc = hend;
            }
            _ => return Err(IsaError::CorruptStream("C03 bad kind")),
        }
        out.push(*meta.get(mc).ok_or(IsaError::UnexpectedEof)?); // profile_id
        mc += 1;
        let _ = recipe_pids[ri];
        let nb_start = mc;
        let n_blk = read_varint(meta, &mut mc)? as usize;
        out.extend_from_slice(&meta[nb_start..mc]);
        if n_blk != ops.len() {
            return Err(IsaError::CorruptStream("C03 block count mismatch"));
        }
        for oc in ops {
            let bhdr = *meta.get(mc).ok_or(IsaError::UnexpectedEof)?;
            out.push(bhdr);
            mc += 1;
            let btype = (bhdr >> 1) & 3;
            let pl_start = mc;
            let plain_len = read_varint(meta, &mut mc)? as usize;
            out.extend_from_slice(&meta[pl_start..mc]);
            if btype == 0 {
                if mc + 3 > meta.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                out.extend_from_slice(&meta[mc..mc + 3]);
                mc += 3;
                continue;
            }
            if btype == 2 && emp_tree {
                let tdec = tree_dec
                    .as_mut()
                    .ok_or(IsaError::CorruptStream("C03 v3 missing tree RC stream"))?;
                if mc + 3 > meta.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let hlit = meta[mc] as usize + 257;
                let hdist = meta[mc + 1] as usize + 1;
                let hclen = meta[mc + 2] as usize + 4;
                out.extend_from_slice(&meta[mc..mc + 3]);
                mc += 3;
                if hlit > 286 || hdist > 32 || hclen > 19 {
                    return Err(IsaError::CorruptStream("C03 v3 invalid dynamic counts"));
                }
                let mut pv = 0u8;
                for i in 0..hlit {
                    let ci = tree_ll_d_ctx(false, pv, i);
                    let sym = tdec.decode(&m_lld[ci])?;
                    m_lld[ci].update(sym);
                    out.push(sym as u8);
                    pv = sym as u8;
                }
                pv = 0;
                for i in 0..hdist {
                    let ci = tree_ll_d_ctx(true, pv, i);
                    let sym = tdec.decode(&m_lld[ci])?;
                    m_lld[ci].update(sym);
                    out.push(sym as u8);
                    pv = sym as u8;
                }
                let exact_rle = tdec.decode(&m_rle[prev_rle])?;
                m_rle[prev_rle].update(exact_rle);
                prev_rle = exact_rle;
                out.push(exact_rle as u8);
                if exact_rle == 0 {
                    let nr_start = mc;
                    let n_rle = read_varint(meta, &mut mc)? as usize;
                    out.extend_from_slice(&meta[nr_start..mc]);
                    for _ in 0..n_rle {
                        let sym = *meta.get(mc).ok_or(IsaError::UnexpectedEof)?;
                        out.push(sym);
                        mc += 1;
                        if sym >= 16 {
                            let ex = *meta.get(mc).ok_or(IsaError::UnexpectedEof)?;
                            out.push(ex);
                            mc += 1;
                        }
                    }
                }
                pv = 0;
                for _ in 0..hclen {
                    let ci = pv as usize & 7;
                    let sym = tdec.decode(&m_cl[ci])?;
                    m_cl[ci].update(sym);
                    out.push(sym as u8);
                    pv = sym as u8;
                }
            } else if btype == 2 {
                if mc + 3 > meta.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let hclen_m4 = meta[mc + 2] as usize;
                out.extend_from_slice(&meta[mc..mc + 3]);
                mc += 3;
                let cl_b = hclen_m4 + 4;
                if mc + cl_b > meta.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                out.extend_from_slice(&meta[mc..mc + cl_b]);
                mc += cl_b;
                let nr_start = mc;
                let n_rle = read_varint(meta, &mut mc)? as usize;
                out.extend_from_slice(&meta[nr_start..mc]);
                for _ in 0..n_rle {
                    let sym = *meta.get(mc).ok_or(IsaError::UnexpectedEof)?;
                    out.push(sym);
                    mc += 1;
                    if sym >= 16 {
                        let ex = *meta.get(mc).ok_or(IsaError::UnexpectedEof)?;
                        out.push(ex);
                        mc += 1;
                    }
                }
            }
            if plain_len == 0 && oc == 0 {
                write_varint(0, &mut out);
                continue;
            }
            for _ in 0..oc {
                let hr = read_varint(all_hr, &mut hp)?;
                write_varint(hr, &mut out);
                let is_end = *all_end_flags.get(ep).ok_or(IsaError::UnexpectedEof)?;
                ep += 1;
                if is_end != 0 {
                    continue;
                }
                let tag = *decoded_tags.get(tp).ok_or(IsaError::UnexpectedEof)?;
                tp += 1;
                out.push(tag);
                match tag {
                    0 => {}
                    1 => {
                        let s0 = lp;
                        let _ = read_varint(all_ld, &mut lp)?;
                        out.extend_from_slice(&all_ld[s0..lp]);
                    }
                    2 | 3 => {
                        let fb = all_fb.get(fp..fp.checked_add(2).ok_or(IsaError::UnexpectedEof)?)
                            .ok_or(IsaError::UnexpectedEof)?;
                        let flag = fb[0];
                        let len_m3 = fb[1];
                        fp += 2;
                        if flag != (tag - 2) {
                            return Err(IsaError::CorruptStream("C03 fallback tag mismatch"));
                        }
                        out.push(len_m3);
                        let s0 = fp;
                        let _ = read_varint(all_fb, &mut fp)?;
                        out.extend_from_slice(&all_fb[s0..fp]);
                    }
                    4 => {
                        let packed = *all_rl.get(rp).ok_or(IsaError::UnexpectedEof)?;
                        rp += 1;
                        out.push(packed);
                        if (packed & 15) == 15 {
                            let s0 = rp;
                            let _ = read_varint(all_rl, &mut rp)?;
                            out.extend_from_slice(&all_rl[s0..rp]);
                        }
                    }
                    _ => return Err(IsaError::CorruptStream("C03 invalid decoded tag")),
                }
            }
        }
        let trend = trp.checked_add(tr_len).ok_or(IsaError::UnexpectedEof)?;
        if mc != meta.len() || trend > all_tr.len() {
            return Err(IsaError::CorruptStream("C03 meta/trailer boundary mismatch"));
        }
        out.extend_from_slice(&all_tr[trp..trend]);
        trp = trend;
    }
    if mp != all_meta.len()
        || hp != all_hr.len()
        || ep != all_end_flags.len()
        || tp != decoded_tags.len()
        || lp != all_ld.len()
        || rp != all_rl.len()
        || fp != all_fb.len()
        || trp != all_tr.len()
    {
        return Err(IsaError::CorruptStream("C03 leftover stream bytes"));
    }
    Ok(out)
}
