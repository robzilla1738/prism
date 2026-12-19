//! Optimal parser: binary-tree match finder plus a forward dynamic program
//! over each block, priced with statistics from the previous block.

use crate::enc::{count, Params, Seq};
use crate::seq;

const NIL: u32 = u32::MAX;
const SCALE: u32 = 256; // price units per bit

pub struct OptState<'a> {
    d: &'a [u8],
    window: usize,
    depth: u32,
    nice: usize,
    passes: u32,
    head: Vec<u32>,
    head3: Vec<u32>,
    son: Vec<u32>,
    bt_mask: usize,
    next: usize,
    stats: Option<Stats>,
    // scratch
    nodes: Vec<Node>,
    matches: Vec<(u32, u32)>,
    mcache_off: Vec<u32>,
    mcache: Vec<(u32, u32)>,
}

#[derive(Clone)]
struct Stats {
    lit: [u32; 256],
    ll: [u32; seq::LL_ALPHA],
    ml: [u32; seq::ML_ALPHA],
    of: [u32; seq::OF_ALPHA],
    al: [u32; 16],
}

struct Prices {
    lit: [u32; 256],
    ll: Vec<u32>,  // by literal length up to LL_CAP
    ml: Vec<u32>,  // by match length up to ML_CAP
    llc: [u32; seq::LL_ALPHA],
    mlc: [u32; seq::ML_ALPHA],
    of: [u32; seq::OF_ALPHA],
    al: [u32; 16],
}

const LL_CAP: usize = 4096;
const JUMP_MIN: usize = 128;
const LIT_PRIOR: f64 = 1.0;
const ML_CAP: usize = 4096;

fn sym_prices<const N: usize>(f: &[u32; N]) -> [u32; N] {
    let total: u64 = f.iter().map(|&x| x as u64 + 1).sum::<u64>();
    let mut p = [0u32; N];
    for i in 0..N {
        let pr = (f[i] as f64 + 1.0) / total as f64;
        p[i] = ((-pr.log2()) * SCALE as f64) as u32;
    }
    p
}

impl Stats {
    fn from_block(lits: &[u8], seqs: &[(u32, u32, u32)], aligns: &[u8]) -> Stats {
        let mut s = Stats { lit: [0; 256], ll: [0; seq::LL_ALPHA], ml: [0; seq::ML_ALPHA], of: [0; seq::OF_ALPHA], al: [0; 16] };
        for &b in lits {
            s.lit[b as usize] += 1;
        }
        for &a in aligns {
            s.al[a as usize] += 1;
        }
        for &(llc, mlc, ofc) in seqs {
            s.ll[llc as usize] += 1;
            s.ml[mlc as usize] += 1;
            s.of[ofc as usize] += 1;
        }
        s
    }
    fn initial(block: &[u8]) -> Stats {
        let mut s = Stats { lit: [0; 256], ll: [0; seq::LL_ALPHA], ml: [0; seq::ML_ALPHA], of: [0; seq::OF_ALPHA], al: [0; 16] };
        for &b in block {
            s.lit[b as usize] += 1;
        }
        // rough priors: short literal runs, short matches, a mix of offsets
        for c in 0..seq::LL_ALPHA {
            s.ll[c] = if c < 4 { 400 } else if c < 16 { 100 } else { 8 };
        }
        for c in 0..seq::ML_ALPHA {
            s.ml[c] = if c < 8 { 300 } else if c < 32 { 50 } else { 6 };
        }
        for c in 0..seq::OF_ALPHA {
            s.of[c] = if c == 0 { 400 } else if c < 3 { 100 } else if c < 50 { 30 } else { 2 };
        }
        s.al = [10; 16];
        s
    }
    fn prices(&self) -> Prices {
        let lit = sym_prices(&self.lit);
        let llc = sym_prices(&self.ll);
        let mlc = sym_prices(&self.ml);
        let of = sym_prices(&self.of);
        let al = sym_prices(&self.al);
        let ll = (0..=LL_CAP)
            .map(|l| {
                let (c, eb, _) = seq::ll_code(l as u32);
                llc[c as usize] + eb * SCALE
            })
            .collect();
        let ml = (0..=ML_CAP)
            .map(|m| {
                if m < seq::MIN_MATCH as usize {
                    return u32::MAX / 4;
                }
                let (c, eb, _) = seq::ml_code(m as u32);
                mlc[c as usize] + eb * SCALE
            })
            .collect();
        Prices { lit, ll, ml, llc, mlc, of, al }
    }
}

impl Prices {
    #[inline(always)]
    fn ll(&self, l: usize) -> u32 {
        if l <= LL_CAP {
            self.ll[l]
        } else {
            let (c, eb, _) = seq::ll_code(l as u32);
            self.llc[c as usize] + eb * SCALE
        }
    }
    #[inline(always)]
    fn ml(&self, m: usize) -> u32 {
        if m <= ML_CAP {
            self.ml[m]
        } else {
            let (c, eb, _) = seq::ml_code(m as u32);
            self.mlc[c as usize] + eb * SCALE
        }
    }
    #[inline(always)]
    fn of_dist(&self, dist: u32) -> u32 {
        let (c, eb, v) = seq::of_code_dist(dist);
        if eb >= seq::ALIGN_BITS {
            self.of[c as usize] + (eb - 4) * SCALE + self.al[(v & 15) as usize]
        } else {
            self.of[c as usize] + eb * SCALE
        }
    }
}

#[derive(Clone, Copy)]
struct Node {
    price: u32,
    litlen: u32,
    // how we got here: ml == 0 means a literal from pos-1
    ml: u32,
    dist: u32,
    reps: [u32; 3],
}

const UNREACHED: u32 = u32::MAX;

#[inline(always)]
fn h4(d: &[u8], p: usize, bits: u32) -> usize {
    let v = u32::from_le_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]]);
    (v.wrapping_mul(2654435761) >> (32 - bits)) as usize
}
#[inline(always)]
fn h3(d: &[u8], p: usize, bits: u32) -> usize {
    let v = (d[p] as u32) | (d[p + 1] as u32) << 8 | (d[p + 2] as u32) << 16;
    (v.wrapping_mul(2654435761) >> (32 - bits)) as usize
}

const HASH4_BITS: u32 = 20;
const HASH3_BITS: u32 = 16;

impl<'a> OptState<'a> {
    pub fn new(d: &'a [u8], p: Params) -> Self {
        let (depth, nice, passes) = match p.level {
            13..=14 => (8, 96, 1),
            15..=16 => (16, 128, 1),
            17 => (32, 192, 1),
            18 => (64, 256, 2),
            19 => (128, 300, 2),
            _ => (512, 1000, 3),
        };
        let bt_log = (p.window_log as u32).min(26);
        let bt_size = 1usize << bt_log;
        let window = ((1usize << p.window_log) - 64).min(bt_size - 64);
        OptState {
            d,
            window,
            depth,
            nice,
            passes,
            head: vec![NIL; 1 << HASH4_BITS],
            head3: vec![NIL; 1 << HASH3_BITS],
            son: vec![NIL; 2 * bt_size],
            bt_mask: bt_size - 1,
            next: 0,
            stats: None,
            nodes: Vec::new(),
            matches: Vec::new(),
            mcache_off: Vec::new(),
            mcache: Vec::new(),
        }
    }

    pub fn skip_to(&mut self, p: usize) {
        while self.next < p {
            let n = self.next;
            self.bt(n, false);
        }
    }

    /// Inserts `pos` into the tree; if `collect`, fills self.matches with
    /// (len, dist) of strictly increasing length.
    fn bt(&mut self, pos: usize, collect: bool) {
        let d = self.d;
        self.next = pos + 1;
        if collect {
            self.matches.clear();
        }
        if pos + 4 > d.len() {
            return;
        }
        let limit = d.len();
        let mut best = 3usize; // only report lengths > best
        // 3-byte hash candidate (short matches the tree may miss)
        let hh3 = h3(d, pos, HASH3_BITS);
        let c3 = self.head3[hh3];
        self.head3[hh3] = pos as u32;
        if collect && c3 != NIL {
            let c3 = c3 as usize;
            let dist = pos - c3;
            if dist <= self.window && dist < 1 << 14 {
                let l = count(d, c3, pos, limit);
                if l >= 3 {
                    self.matches.push((l as u32, dist as u32));
                    best = l;
                }
            }
        }
        let hh = h4(d, pos, HASH4_BITS);
        let mut cur = self.head[hh];
        self.head[hh] = pos as u32;
        let mask = self.bt_mask;
        let mut p0 = (pos & mask) * 2 + 1; // right child slot (larger)
        let mut p1 = (pos & mask) * 2; // left child slot (smaller)
        let (mut len0, mut len1) = (0usize, 0usize);
        let mut depth = self.depth;
        let nice = self.nice;
        loop {
            if cur == NIL || depth == 0 || pos - cur as usize > self.window {
                self.son[p0] = NIL;
                self.son[p1] = NIL;
                break;
            }
            depth -= 1;
            let c = cur as usize;
            let pair = (c & mask) * 2;
            let mut len = len0.min(len1);
            len += count(d, c + len, pos + len, limit);
            if collect && len > best {
                best = len;
                self.matches.push((len as u32, (pos - c) as u32));
            }
            if len >= nice || pos + len >= limit {
                self.son[p1] = self.son[pair];
                self.son[p0] = self.son[pair + 1];
                break;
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

    pub fn parse(&mut self, bs: usize, be: usize, reps_in: &[u32; 3], seqs: &mut Vec<Seq>) {
        // catch the tree up to the block start
        self.skip_to(bs);
        if self.stats.is_none() {
            self.stats = Some(Stats::initial(&self.d[bs..be]));
        }
        // match lists are found once per block and reused across passes
        self.collect_matches(bs, be);
        for pass in 0..self.passes {
            let prices = self.stats.as_ref().unwrap().prices();
            seqs.clear();
            self.dp(bs, be, reps_in, &prices, seqs);
            // update stats from this parse (what the block coder will see)
            let mut st = self.stats_of(bs, be, reps_in, seqs);
            // Blend in the raw byte histogram so literal prices cannot collapse
            // onto the few rare bytes the last parse left as literals.
            let nl: u64 = st.lit.iter().map(|&x| x as u64).sum();
            let blk = &self.d[bs..be];
            let mut raw = [0u32; 256];
            for &b in blk { raw[b as usize] += 1; }
            let w = (nl.max(1) as f64 / blk.len() as f64) * LIT_PRIOR;
            for i in 0..256 { st.lit[i] += (raw[i] as f64 * w) as u32; }
            self.stats = Some(st);
            if pass + 1 < self.passes && be - bs < 4096 {
                break;
            }
        }
    }

    fn stats_of(&self, bs: usize, be: usize, reps_in: &[u32; 3], seqs: &[Seq]) -> Stats {
        let mut reps = *reps_in;
        let mut lits = Vec::new();
        let mut codes = Vec::with_capacity(seqs.len());
        let mut aligns = Vec::new();
        let mut p = bs;
        for s in seqs {
            lits.extend_from_slice(&self.d[p..p + s.ll as usize]);
            p += (s.ll + s.ml) as usize;
            let d = s.dist;
            let ofc = if d == reps[0] {
                0
            } else if d == reps[1] {
                reps[1] = reps[0];
                reps[0] = d;
                1
            } else if d == reps[2] {
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = d;
                2
            } else {
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = d;
                let (c, eb, v) = seq::of_code_dist(d);
                if eb >= seq::ALIGN_BITS {
                    aligns.push((v & 15) as u8);
                }
                c
            };
            codes.push((seq::ll_code(s.ll).0, seq::ml_code(s.ml).0, ofc));
        }
        lits.extend_from_slice(&self.d[p..be]);
        Stats::from_block(&lits, &codes, &aligns)
    }

    fn collect_matches(&mut self, bs: usize, be: usize) {
        let n = be - bs;
        self.mcache_off.clear();
        self.mcache.clear();
        self.mcache_off.reserve(n + 1);
        let ilimit = be.saturating_sub(4).min(self.d.len().saturating_sub(8));
        let mut pos = bs;
        let mut skip_until = bs;
        while pos < be {
            self.mcache_off.push(self.mcache.len() as u32);
            if pos < ilimit {
                if pos < skip_until {
                    // inside a long match: insert only
                    self.bt(pos, false);
                } else {
                    self.bt(pos, true);
                    let cap = be - pos;
                    let mut longest = 0;
                    for &(l, dd) in &self.matches {
                        let l = (l as usize).min(cap);
                        if l >= seq::MIN_MATCH as usize {
                            self.mcache.push((l as u32, dd));
                            longest = longest.max(l);
                        }
                    }
                    // No skipping inside long matches: the DP can land
                    // mid-match from an earlier jump and needs candidates
                    // there (skipping cost 30-50% on JSON).
                    let _ = longest;
                }
            } else if self.next <= pos {
                self.next = pos + 1;
            }
            pos += 1;
        }
        self.mcache_off.push(self.mcache.len() as u32);
    }

    fn dp(&mut self, bs: usize, be: usize, reps_in: &[u32; 3], pr: &Prices, seqs: &mut Vec<Seq>) {
        let d = self.d;
        let n = be - bs;
        self.nodes.clear();
        self.nodes.resize(n + 1, Node { price: UNREACHED, litlen: 0, ml: 0, dist: 0, reps: [0; 3] });
        let nodes = &mut self.nodes;
        nodes[0] = Node { price: pr.ll(0), litlen: 0, ml: 0, dist: 0, reps: *reps_in };
        let ilimit = be.saturating_sub(4).min(d.len().saturating_sub(8));
        let mut i = 0usize;
        while i < n {
            let cur = nodes[i];
            if cur.price == UNREACHED {
                i += 1;
                continue;
            }
            let pos = bs + i;
            // literal
            {
                let l = cur.litlen as usize;
                let p = cur.price + pr.lit[d[pos] as usize] + pr.ll(l + 1) - pr.ll(l);
                let nx = &mut nodes[i + 1];
                if p < nx.price {
                    *nx = Node { price: p, litlen: cur.litlen + 1, ml: 0, dist: 0, reps: cur.reps };
                }
            }
            if pos >= ilimit {
                i += 1;
                continue;
            }
            let base = cur.price + pr.ll(0);
            let cap = be - pos;
            // rep matches
            let mut best_rep_len = 0usize;
            for (ri, &r) in cur.reps.iter().enumerate() {
                let r = r as usize;
                if r == 0 || r > pos - 0 || (r > pos) {
                    continue;
                }
                if d[pos] != d[pos - r] || d[pos + 1] != d[pos - r + 1] || d[pos + 2] != d[pos - r + 2] {
                    continue;
                }
                let len = count(d, pos - r, pos, be).min(cap);
                if len < 3 {
                    continue;
                }
                let ofp = pr.of[ri];
                let reps_after = match ri {
                    0 => cur.reps,
                    1 => [cur.reps[1], cur.reps[0], cur.reps[2]],
                    _ => [cur.reps[2], cur.reps[0], cur.reps[1]],
                };
                let long = self.nice.max(JUMP_MIN);
                let top = len.min(long);
                let mut ml = if len > long { len } else { 3 };
                while ml <= len {
                    let p = base + ofp + pr.ml(ml);
                    let nx = &mut nodes[i + ml];
                    if p < nx.price {
                        *nx = Node { price: p, litlen: 0, ml: ml as u32, dist: r as u32, reps: reps_after };
                    }
                    if ml >= top && ml < len {
                        ml = len;
                    } else {
                        ml += 1;
                    }
                }
                best_rep_len = best_rep_len.max(len);
            }
            // normal matches
            let (a, b) = (self.mcache_off[i] as usize, self.mcache_off[i + 1] as usize);
            let mut prev = 2usize;
            for k in a..b {
                let (len, dist) = self.mcache[k];
                let len = len as usize;
                let ofp = if dist == cur.reps[0] {
                    pr.of[0]
                } else if dist == cur.reps[1] {
                    pr.of[1]
                } else if dist == cur.reps[2] {
                    pr.of[2]
                } else {
                    pr.of_dist(dist)
                };
                let reps_after = if dist == cur.reps[0] {
                    cur.reps
                } else if dist == cur.reps[1] {
                    [dist, cur.reps[0], cur.reps[2]]
                } else if dist == cur.reps[2] {
                    [dist, cur.reps[0], cur.reps[1]]
                } else {
                    [dist, cur.reps[0], cur.reps[1]]
                };
                let mut ml = prev + 1;
                if len > self.nice.max(JUMP_MIN) {
                    ml = len; // long match: only its full length
                }
                while ml <= len {
                    let p = base + ofp + pr.ml(ml);
                    let nx = &mut nodes[i + ml];
                    if p < nx.price {
                        *nx = Node { price: p, litlen: 0, ml: ml as u32, dist, reps: reps_after };
                    }
                    ml += 1;
                }
                prev = len;
            }
            let longest = prev.max(best_rep_len);
            if longest >= self.nice.max(JUMP_MIN) {
                // jump: positions inside a long match are not worth evaluating
                i += longest;
                continue;
            }
            i += 1;
        }
        // backtrack
        let mut path: Vec<(u32, u32, u32)> = Vec::new(); // (pos_end_index, ml, dist)
        let mut j = n;
        while j > 0 {
            let nd = nodes[j];
            if nd.ml == 0 {
                j -= 1;
            } else {
                path.push((j as u32, nd.ml, nd.dist));
                j -= nd.ml as usize;
            }
        }
        path.reverse();
        let mut anchor = 0usize;
        for &(end, ml, dist) in &path {
            let start = end as usize - ml as usize;
            seqs.push(Seq { ll: (start - anchor) as u32, ml, dist });
            anchor = end as usize;
        }
    }
}
