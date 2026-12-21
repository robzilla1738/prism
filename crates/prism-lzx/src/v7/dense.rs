//! Dense/Ultra `PZS\x07` block codec (`TransformId::LzDense = 2`).
//!
//! Structural upgrades targeting Brotli 11 & Zstd 19/22 size at 5-15× faster encode+decode:
//! - 16-entry short distance ring (`rep0..3`, `rep0±1..3`, `rep1±1..3`, Brotli-style cache).
//! - `min_match = 2` for rep/neighbor/near (`<= 1024`) distances.
//! - Optional 4-bit aligned offset low-bits FSE table (`al`, `L <= 6`) cutting `sext` on aligned data.
//! - Context-modeled `cmd | prev_cmd_ctx` (up to 4 contexts) and `of | (ll>0, ml)` (up to 8 contexts).
//! - Competing Order-1 literals: decoupled 4-way `ctx-tANS` vs true `prev_out_byte` inline `ctx-tANS`.
//! - `f64`-free integer-LUT (`log2_q8`) Order-1-priced multi-pass DP over `CompactBt4` + `Ldm`.
//! - Dynamic block splitting (32 KiB micro-chunks merged up to 1 MiB by entropy divergence).

use super::entropy::{
    byte_hist, decode_tans4_into, encode_ctx_tans4_into, log2_q8, normalize_tans, pick_tans_log,
    read_tans_norm, write_tans_norm, BwdBitReader, EntropyScratch, FwdBitWriter,
    TansDec, TansEnc, LEX16_MAP,
};
use super::fast::{build_base_tab, bucket_code, ll_class, CMD_ALPHA, CMD_ESC, LL_ALPHA, LL_CLASS};
use super::frame::{
    is_uniform, read_varint, write_block, write_raw_block, write_rle_block, write_varint,
    BLOCK_RAW_MAX, TransformId, V7Options,
};
use super::match_finder::{count_simd, DenseMatcher, LzSeq};

pub const DENSE_MIN_MATCH: u32 = 2;
pub const DENSE_ML_DIRECT: u32 = 32;
pub const DENSE_OF_SPECIAL: u32 = 16; // rep0..3, rep0±1..3, rep1±1..3
pub const DENSE_OF_DIRECT: u32 = 4;
pub const DENSE_ML_ALPHA: usize = 72;
pub const DENSE_OF_ALPHA: usize = 88;
pub const DENSE_AL_ALPHA: usize = 16;
pub const DENSE_MICRO_CHUNK: usize = 32 * 1024;
pub const DENSE_BLOCK_MAX: usize = 1024 * 1024;
const DENSE_LL_DIRECT: u32 = 16;
const MAX_LIT_CTX: usize = 16;
const CMD_CTXS: usize = 4;
const OF_CTXS: usize = 8;

/// Match-length classes shifted to cover `ml = 2..13` directly.
pub const DML_CLASS: [(u32, u8); 15] = [
    (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0),
    (10, 0), (11, 0), (12, 0), (13, 0), (14, 1), (16, 2), (20, 3),
];

#[inline(always)]
const fn dml_class(ml: u32) -> (u32, u32, u8) {
    if ml < 14 {
        (ml - 2, 0, 0)
    } else if ml < 16 {
        (12, ml - 14, 1)
    } else if ml < 20 {
        (13, ml - 16, 2)
    } else if ml < 28 {
        (14, ml - 20, 3)
    } else {
        (CMD_ESC, 0, 0)
    }
}

#[inline(always)]
fn ring_resolve(code: usize, reps: [u32; 4]) -> u32 {
    match code {
        0 => reps[0],
        1 => reps[1],
        2 => reps[2],
        3 => reps[3],
        4 => reps[0].saturating_sub(1).max(1),
        5 => reps[0].saturating_add(1),
        6 => reps[0].saturating_sub(2).max(1),
        7 => reps[0].saturating_add(2),
        8 => reps[0].saturating_sub(3).max(1),
        9 => reps[0].saturating_add(3),
        10 => reps[1].saturating_sub(1).max(1),
        11 => reps[1].saturating_add(1),
        12 => reps[1].saturating_sub(2).max(1),
        13 => reps[1].saturating_add(2),
        14 => reps[1].saturating_sub(3).max(1),
        _ => reps[1].saturating_add(3),
    }
}

#[inline(always)]
fn ring_update(reps: [u32; 4], dist: u32) -> [u32; 4] {
    if dist == reps[0] {
        reps
    } else if dist == reps[1] {
        [reps[1], reps[0], reps[2], reps[3]]
    } else if dist == reps[2] {
        [reps[2], reps[0], reps[1], reps[3]]
    } else if dist == reps[3] {
        [reps[3], reps[0], reps[1], reps[2]]
    } else {
        [dist, reps[0], reps[1], reps[2]]
    }
}

#[inline(always)]
fn ring_code(reps: [u32; 4], dist: u32) -> Option<u8> {
    if dist == reps[0] {
        Some(0)
    } else if dist == reps[1] {
        Some(1)
    } else if dist == reps[2] {
        Some(2)
    } else if dist == reps[3] {
        Some(3)
    } else if reps[0] > 1 && dist == reps[0] - 1 {
        Some(4)
    } else if dist == reps[0] + 1 {
        Some(5)
    } else if reps[0] > 2 && dist == reps[0] - 2 {
        Some(6)
    } else if dist == reps[0] + 2 {
        Some(7)
    } else if reps[0] > 3 && dist == reps[0] - 3 {
        Some(8)
    } else if dist == reps[0] + 3 {
        Some(9)
    } else if reps[1] > 1 && dist == reps[1] - 1 {
        Some(10)
    } else if dist == reps[1] + 1 {
        Some(11)
    } else if reps[1] > 2 && dist == reps[1] - 2 {
        Some(12)
    } else if dist == reps[1] + 2 {
        Some(13)
    } else if reps[1] > 3 && dist == reps[1] - 3 {
        Some(14)
    } else if dist == reps[1] + 3 {
        Some(15)
    } else {
        None
    }
}

#[inline(always)]
fn cmd_ctx_of(ll: u32, ml: u32) -> usize {
    (usize::from(ll > 0) << 1) | usize::from(ml >= 8)
}

#[inline(always)]
fn of_ctx_of(split_mode: u8, ll: u32, ml: u32) -> usize {
    match split_mode {
        1 => (ml.saturating_sub(2)).min(3) as usize,
        2 => (usize::from(ll > 0) << 2) | (ml.saturating_sub(2)).min(3) as usize,
        _ => 0,
    }
}

const SEQ_EMPTY: u8 = 0;
const SEQ_CONST: u8 = 1;
const SEQ_TANS: u8 = 2;

#[derive(Clone, Copy)]
struct DpNode {
    price: u32,
    litlen: u32,
    ml: u32,
    dist: u32,
    reps: [u32; 4],
}

struct DensePrices {
    lit_o1: Box<[[u32; 256]; 16]>,
    lit_map: [u8; 256],
    cmd: [u32; CMD_ALPHA],
    ll_est: Vec<u32>,
    ll_ext: Vec<u32>,
    ml_ext: Vec<u32>,
    llc: [u32; LL_ALPHA],
    mlc: [u32; DENSE_ML_ALPHA],
    lcl_marg: [u32; 16],
    of: [u32; DENSE_OF_ALPHA],
    al: [u32; DENSE_AL_ALPHA],
    use_al: bool,
}

impl Default for DensePrices {
    fn default() -> Self {
        Self {
            lit_o1: Box::new([[0u32; 256]; 16]),
            lit_map: LEX16_MAP,
            cmd: [1600; CMD_ALPHA],
            ll_est: Vec::new(),
            ll_ext: Vec::new(),
            ml_ext: Vec::new(),
            llc: [0; LL_ALPHA],
            mlc: [0; DENSE_ML_ALPHA],
            lcl_marg: [800; 16],
            of: [0; DENSE_OF_ALPHA],
            al: [1024; DENSE_AL_ALPHA], // 4.0 bits default
            use_al: false,
        }
    }
}

impl DensePrices {
    fn from_initial(block: &[u8]) -> Self {
        let mut h = [1u32; 256];
        let mut o1 = [[0u32; 256]; 16];
        let mut row_t = [0u32; 16];
        let mut prev = 0u8;
        for &b in block {
            h[b as usize] += 1;
            let c = LEX16_MAP[prev as usize] as usize;
            o1[c][b as usize] += 1;
            row_t[c] += 1;
            prev = b;
        }
        let mut p = Self::default();
        let gtot = block.len() as u32 + 256;
        let gdl = log2_q8(gtot);
        for c in 0..16 {
            let dl = log2_q8(row_t[c] + 64);
            for s in 0..256 {
                let o1p = dl.saturating_sub(log2_q8((o1[c][s] + (h[s] * 64) / gtot.max(1)).max(1)));
                let o0p = gdl.saturating_sub(log2_q8(h[s]));
                // Mildly conservative blend on pass 0 avoids exploding literal count before stats pass.
                p.lit_o1[c][s] = ((o1p + o0p) / 2).max(128);
            }
        }
        for lcl in 0..16 {
            p.lcl_marg[lcl] = match lcl {
                0 => 160,
                1..=3 => 820,
                4..=11 => 1150,
                12..=14 => 1300,
                _ => 1500,
            };
        }
        for lcl in 0..16 {
            for mcl in 0..16 {
                let mp = if mcl < 6 { 520 } else if mcl < 12 { 850 } else { 1150 };
                p.cmd[(lcl << 4) | mcl] = p.lcl_marg[lcl] + mp;
            }
        }
        p.llc.iter_mut().enumerate().for_each(|(i, v)| *v = if i < 24 { 700 } else { 1200 });
        p.mlc.iter_mut().enumerate().for_each(|(i, v)| *v = if i < 24 { 700 } else { 1200 });
        p.of.iter_mut().enumerate().for_each(|(i, v)| {
            *v = match i {
                0 => 256,
                1..=3 => 700,
                4..=9 => 900,
                10..=15 => 1050,
                _ => 1100,
            };
        });
        p.build_runs();
        p
    }

    fn from_stats(
        lit_o1_h: &[[u32; 256]; 16],
        lit_map: [u8; 256],
        lit_glob: &[u32; 256],
        cmd_h: &[u32; CMD_ALPHA],
        ll_h: &[u32; LL_ALPHA],
        ml_h: &[u32; DENSE_ML_ALPHA],
        of_h: &[u32; DENSE_OF_ALPHA],
        al_h: &[u32; DENSE_AL_ALPHA],
    ) -> Self {
        fn prices_of<const N: usize>(h: &[u32; N], out: &mut [u32; N]) {
            let sum: u32 = h.iter().map(|&c| c + 1).sum();
            let dl = log2_q8(sum);
            for i in 0..N {
                out[i] = dl.saturating_sub(log2_q8(h[i] + 1)).max(16);
            }
        }
        let mut p = Self::default();
        p.lit_map = lit_map;
        let gsum: u32 = lit_glob.iter().map(|&x| x + 1).sum();
        let gdl = log2_q8(gsum);
        for c in 0..16 {
            let rsum: u32 = lit_o1_h[c].iter().sum();
            if rsum < 32 {
                for s in 0..256 {
                    p.lit_o1[c][s] = gdl.saturating_sub(log2_q8(lit_glob[s] + 1)).max(64);
                }
            } else {
                let dl = log2_q8(rsum + 128);
                for s in 0..256 {
                    let g_prior = ((lit_glob[s] + 1) as u64 * 128 / gsum as u64) as u32;
                    let cnt = lit_o1_h[c][s] + g_prior;
                    p.lit_o1[c][s] = dl.saturating_sub(log2_q8(cnt.max(1))).max(64);
                }
            }
        }
        prices_of(cmd_h, &mut p.cmd);
        let mut lcl_h = [0u32; 16];
        for lcl in 0..16 {
            let mut s = 0u32;
            for mcl in 0..16 {
                s += cmd_h[(lcl << 4) | mcl];
            }
            lcl_h[lcl] = s;
        }
        prices_of(&lcl_h, &mut p.lcl_marg);
        prices_of(ll_h, &mut p.llc);
        prices_of(ml_h, &mut p.mlc);
        prices_of(of_h, &mut p.of);
        let al_tot: u32 = al_h.iter().sum();
        if al_tot >= 64 {
            prices_of(al_h, &mut p.al);
            let est_al = est_seq_cost(al_h, DENSE_AL_ALPHA);
            p.use_al = est_al + 16 < (al_tot as usize / 2);
        }
        p.build_runs();
        p
    }

    fn build_runs(&mut self) {
        self.ll_est.clear();
        self.ll_ext.clear();
        self.ll_est.reserve(2049);
        self.ll_ext.reserve(2049);
        for l in 0..=2048u32 {
            let (lcl, _, leb) = ll_class(l);
            let ext = if lcl == CMD_ESC {
                let (c, eb, _) = bucket_code(l, DENSE_LL_DIRECT);
                self.llc[c as usize] + eb as u32 * 256
            } else {
                leb as u32 * 256
            };
            self.ll_ext.push(ext);
            self.ll_est.push(self.lcl_marg[lcl as usize] + ext);
        }
        self.ml_ext.clear();
        self.ml_ext.reserve(2049);
        self.ml_ext.push(u32::MAX / 4);
        self.ml_ext.push(u32::MAX / 4);
        for m in 2..=2048u32 {
            let (mcl, _, meb) = dml_class(m);
            let ext = if mcl == CMD_ESC {
                let (c, eb, _) = bucket_code(m - DENSE_MIN_MATCH, DENSE_ML_DIRECT);
                self.mlc[c as usize] + eb as u32 * 256
            } else {
                meb as u32 * 256
            };
            self.ml_ext.push(ext);
        }
    }

    #[inline(always)]
    fn ll_est(&self, l: usize) -> u32 {
        if l <= 2048 {
            self.ll_est[l]
        } else {
            let (c, eb, _) = bucket_code(l as u32, DENSE_LL_DIRECT);
            self.lcl_marg[CMD_ESC as usize] + self.llc[c as usize] + eb as u32 * 256
        }
    }

    #[inline(always)]
    fn ll_ext(&self, l: usize) -> u32 {
        if l <= 2048 {
            self.ll_ext[l]
        } else {
            let (c, eb, _) = bucket_code(l as u32, DENSE_LL_DIRECT);
            self.llc[c as usize] + eb as u32 * 256
        }
    }

    #[inline(always)]
    fn ml_ext(&self, m: usize) -> u32 {
        if m <= 2048 {
            self.ml_ext[m]
        } else {
            let (mcl, _, meb) = dml_class(m as u32);
            if mcl == CMD_ESC {
                let (c, eb, _) = bucket_code(m as u32 - DENSE_MIN_MATCH, DENSE_ML_DIRECT);
                self.mlc[c as usize] + eb as u32 * 256
            } else {
                meb as u32 * 256
            }
        }
    }

    #[inline(always)]
    fn seq_cmd_ml(&self, l: usize, m: usize) -> u32 {
        let lcl = ll_class(l as u32).0 as usize;
        let mcl = dml_class(m as u32).0 as usize;
        self.cmd[(lcl << 4) | mcl] + self.ll_ext(l) + self.ml_ext(m)
    }

    #[inline(always)]
    fn of_dist(&self, dist: u32, reps: [u32; 4]) -> u32 {
        if let Some(rc) = ring_code(reps, dist) {
            self.of[rc as usize]
        } else {
            let (c, eb, v) = bucket_code(dist - 1, DENSE_OF_DIRECT);
            let extra = if self.use_al && eb >= 4 {
                (eb - 4) as u32 * 256 + self.al[(v & 15) as usize]
            } else {
                eb as u32 * 256
            };
            self.of[(c + DENSE_OF_SPECIAL) as usize] + extra
        }
    }
}

struct DenseSeq {
    cmd: u8,
    cmd_ctx: u8,
    llc: u8,
    mlc: u8,
    ofc: u8,
    of_ctx: u8,
    lleb: u8,
    mleb: u8,
    ofeb: u8,
    llv: u32,
    mlv: u32,
    ofv: u32,
}

fn write_table(out: &mut Vec<u8>, h: &[u32], alpha: usize, max_log: u32, enc: &mut TansEnc) -> (u8, u8) {
    let mut active = 0usize;
    let mut sole = 0u8;
    for s in 0..alpha {
        if h[s] > 0 {
            active += 1;
            sole = s as u8;
        }
    }
    if active == 0 {
        out.push(SEQ_EMPTY);
        return (SEQ_EMPTY, 0);
    }
    if active == 1 {
        out.push(SEQ_CONST);
        out.push(sole);
        return (SEQ_CONST, sole);
    }
    let total: usize = h[..alpha].iter().map(|&c| c as usize).sum();
    let tlog = pick_tans_log(total, active, max_log);
    let mut norm = [0u16; 256];
    normalize_tans(h, alpha, tlog, &mut norm);
    enc.build(&norm, alpha, tlog);
    out.push(SEQ_TANS);
    write_tans_norm(out, &norm, alpha, tlog);
    (SEQ_TANS, sole)
}

fn write_table_fixed_log(out: &mut Vec<u8>, h: &[u32], alpha: usize, fixed_log: u32, enc: &mut TansEnc) -> (u8, u8) {
    let mut active = 0usize;
    let mut sole = 0u8;
    for s in 0..alpha {
        if h[s] > 0 {
            active += 1;
            sole = s as u8;
        }
    }
    if active == 0 {
        out.push(SEQ_EMPTY);
        return (SEQ_EMPTY, 0);
    }
    if active == 1 {
        out.push(SEQ_CONST);
        out.push(sole);
        return (SEQ_CONST, sole);
    }
    let mut norm = [0u16; 256];
    normalize_tans(h, alpha, fixed_log, &mut norm);
    enc.build(&norm, alpha, fixed_log);
    out.push(SEQ_TANS);
    write_tans_norm(out, &norm, alpha, fixed_log);
    (SEQ_TANS, sole)
}

fn read_table(data: &[u8], pos: &mut usize, alpha: usize, dec: &mut TansDec) -> Result<(u8, u8), String> {
    let mode = *data.get(*pos).ok_or_else(|| "truncated dense seq table".to_string())?;
    *pos += 1;
    match mode {
        SEQ_EMPTY => Ok((SEQ_EMPTY, 0)),
        SEQ_CONST => {
            let s = *data.get(*pos).ok_or_else(|| "truncated dense seq const".to_string())?;
            *pos += 1;
            if s as usize >= alpha {
                return Err("dense seq const out of range".to_string());
            }
            Ok((SEQ_CONST, s))
        }
        SEQ_TANS => {
            let mut norm = [0u16; 256];
            let tlog = read_tans_norm(data, pos, alpha, &mut norm)?;
            dec.build(&norm, alpha, tlog)?;
            Ok((SEQ_TANS, 0))
        }
        _ => Err(format!("invalid dense seq mode {mode}")),
    }
}

/// Fast KL-divergence check deciding whether merging two micro-chunks pays off.
fn should_merge_hist(ha: &[u32; 256], na: usize, hb: &[u32; 256], nb: usize) -> bool {
    let mut hm = [0u32; 256];
    for i in 0..256 {
        hm[i] = ha[i] + hb[i];
    }
    let cost_a = est_bytes_hist(ha, na);
    let cost_b = est_bytes_hist(hb, nb);
    let cost_m = est_bytes_hist(&hm, na + nb);
    // Dense blocks carry ~1.0-1.8 KiB of ctx-tANS + cmd/of/al headers + rep resets.
    cost_m <= cost_a + cost_b + 1600
}

fn est_bytes_hist(h: &[u32; 256], n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let dl = log2_q8(n as u32) as u64;
    let mut bits = 0u64;
    for &c in h {
        if c > 0 {
            bits += c as u64 * dl.saturating_sub(log2_q8(c) as u64);
        }
    }
    (bits / 2048) as usize
}

fn est_seq_cost(h: &[u32], alpha: usize) -> usize {
    let total: u32 = h[..alpha].iter().sum();
    if total == 0 {
        return 1;
    }
    let dl = log2_q8(total) as u64;
    let mut bits = 0u64;
    let mut active = 0usize;
    for &c in &h[..alpha] {
        if c > 0 {
            active += 1;
            bits += c as u64 * dl.saturating_sub(log2_q8(c) as u64);
        }
    }
    (bits / 2048) as usize + active + 6
}

// ===========================================================================
// Inline `prev_out_byte` Order-1 Context-tANS Literals (True preceding byte!)
// ===========================================================================

fn learn_prev_map(lits: &[u8], ctx_bytes: &[u8], max_k: usize) -> (usize, [u8; 256]) {
    let mut cond = vec![[0u32; 256]; 256];
    let mut row_tot = [0u32; 256];
    for i in 0..lits.len() {
        let p = ctx_bytes[i] as usize;
        cond[p][lits[i] as usize] += 1;
        row_tot[p] += 1;
    }
    let mut active: Vec<usize> = (0..256).filter(|&i| row_tot[i] >= 12).collect();
    active.sort_unstable_by_key(|&i| core::cmp::Reverse(row_tot[i]));
    if active.len() < 2 {
        return (1, [0; 256]);
    }
    let k = active.len().min(max_k.clamp(2, MAX_LIT_CTX));
    let mut clusters: Vec<[u32; 256]> = active.iter().take(k).map(|&c| cond[c]).collect();
    let mut c_tot: Vec<u32> = active.iter().take(k).map(|&c| row_tot[c]).collect();
    let mut map = [0u8; 256];
    let mut used_all: Vec<usize> = (0..256).filter(|&i| row_tot[i] > 0).collect();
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
        let mut ren = [0u8; MAX_LIT_CTX];
        let mut out_cl = Vec::with_capacity(clusters.len());
        let mut out_tot = Vec::with_capacity(clusters.len());
        for ci in 0..next_cl.len() {
            if next_tot[ci] > 0 {
                ren[ci] = out_cl.len() as u8;
                out_cl.push(next_cl[ci]);
                out_tot.push(next_tot[ci]);
            }
        }
        for b in &mut map {
            *b = ren[*b as usize];
        }
        clusters = out_cl;
        c_tot = out_tot;
    }
    let mut seen = [false; 256];
    for &c in &used_all {
        seen[c] = true;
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
        let b = *data.get(*pos).ok_or_else(|| "truncated dense lit ctx map".to_string())?;
        *pos += 1;
        let v = b & 0x0F;
        let n = ((b >> 4) as usize) + 1;
        if v as usize >= k || i + n > 256 {
            return Err("invalid dense lit ctx map".to_string());
        }
        map[i..i + n].fill(v);
        i += n;
    }
    Ok(map)
}

fn encode_lit_prev(lits: &[u8], ctx_bytes: &[u8], max_k: usize, max_log: u32, out: &mut Vec<u8>) -> bool {
    if lits.len() < 512 {
        return false;
    }
    let mut best: Option<Vec<u8>> = None;
    let mut encs: Vec<TansEnc> = (0..MAX_LIT_CTX).map(|_| TansEnc::default()).collect();
    let mut cand = Vec::with_capacity(lits.len());
    let mut stream = Vec::with_capacity(lits.len());
    for mode in 0..3 {
        let (k, map) = match mode {
            0 => learn_prev_map(lits, ctx_bytes, max_k.min(MAX_LIT_CTX)),
            1 => learn_prev_map(lits, ctx_bytes, max_k.min(8)),
            _ => {
                let mut used = [false; 16];
                for &p in ctx_bytes {
                    used[LEX16_MAP[p as usize] as usize] = true;
                }
                let mut ren = [0u8; 16];
                let mut nk = 0usize;
                for i in 0..16 {
                    if used[i] {
                        ren[i] = nk as u8;
                        nk += 1;
                    }
                }
                let mut m = [0u8; 256];
                for i in 0..256 {
                    m[i] = ren[LEX16_MAP[i] as usize];
                }
                (nk, m)
            }
        };
        if k < 2 {
            continue;
        }
        let mut h = vec![[0u32; 256]; k];
        for i in 0..lits.len() {
            h[map[ctx_bytes[i] as usize] as usize][lits[i] as usize] += 1;
        }
        let max_act = h.iter().map(|r| r.iter().filter(|&&c| c > 0).count()).max().unwrap_or(1);
        let tlog = pick_tans_log(lits.len() / k, max_act, max_log);
        cand.clear();
        cand.push(k as u8);
        cand.push(tlog as u8);
        write_ctx_map(&mut cand, &map);
        let mut modes = [SEQ_EMPTY; MAX_LIT_CTX];
        for c in 0..k {
            let (m, _) = write_table_fixed_log(&mut cand, &h[c], 256, tlog, &mut encs[c]);
            modes[c] = m;
        }
        stream.clear();
        {
            let mut bw = FwdBitWriter::new(&mut stream);
            let mut st = 1u32 << tlog;
            for i in (0..lits.len()).rev() {
                let c = map[ctx_bytes[i] as usize] as usize;
                if modes[c] == SEQ_TANS {
                    encs[c].encode_sym(&mut st, lits[i] as usize, &mut bw);
                }
            }
            if modes[..k].contains(&SEQ_TANS) {
                bw.put((st - (1u32 << tlog)) as u64, tlog);
            }
            bw.finish_with_sentinel();
        }
        cand.extend_from_slice(&stream);
        if best.as_ref().is_none_or(|b| cand.len() < b.len()) {
            best = Some(cand.clone());
        }
    }
    if let Some(b) = best {
        out.clear();
        out.extend_from_slice(&b);
        true
    } else {
        false
    }
}

struct InlineLitDec {
    log: u32,
    map: [u8; 256],
    tmp: TansDec,
    flat: Vec<u32>,
}

impl Default for InlineLitDec {
    fn default() -> Self {
        Self {
            log: 0,
            map: [0; 256],
            tmp: TansDec::default(),
            flat: Vec::new(),
        }
    }
}

impl InlineLitDec {
    fn load<'a>(&mut self, data: &'a [u8]) -> Result<(BwdBitReader<'a>, usize), String> {
        let mut pos = 0usize;
        let k = *data.get(pos).ok_or_else(|| "truncated dense lit k".to_string())? as usize;
        pos += 1;
        let log = *data.get(pos).ok_or_else(|| "truncated dense lit log".to_string())? as u32;
        pos += 1;
        if !(2..=MAX_LIT_CTX).contains(&k) || !(1..=10).contains(&log) {
            return Err("invalid dense inline lit header".to_string());
        }
        let map = read_ctx_map(data, &mut pos, k)?;
        self.log = log;
        self.map = map;
        let m = 1usize << log;
        if self.flat.len() < k * m {
            self.flat.resize(k * m, 0);
        }
        let mut any_tans = false;
        for c in 0..k {
            let (mode, s) = read_table(data, &mut pos, 256, &mut self.tmp)?;
            let base = c * m;
            if mode == SEQ_TANS {
                if self.tmp.log != log {
                    return Err("dense inline lit log mismatch".to_string());
                }
                self.flat[base..base + m].copy_from_slice(&self.tmp.tab[..m]);
                any_tans = true;
            } else {
                // Identity `next_base = i, nb = 0` preserves `st` with zero branch.
                for i in 0..m {
                    self.flat[base + i] = (s as u32) | ((i as u32) << 16);
                }
            }
        }
        let mut br = BwdBitReader::init(&data[pos..])?;
        let st = if any_tans {
            br.refill();
            br.read(log) as usize
        } else {
            0
        };
        Ok((br, st))
    }

    #[inline(always)]
    unsafe fn decode_one_flat(
        flat_p: *const u32,
        map: &[u8; 256],
        log: u32,
        prev: u8,
        st: &mut usize,
        br: &mut BwdBitReader<'_>,
    ) -> u8 {
        br.refill();
        let c = *map.get_unchecked(prev as usize) as usize;
        let e = *flat_p.add((c << log) + *st);
        let nb = (e >> 8) & 0xFF;
        *st = (e >> 16) as usize + br.read_fast(nb) as usize;
        e as u8
    }
}

pub struct DenseEncoder {
    opts: V7Options,
    win_buf: Vec<u8>,
    stream_matcher: Option<DenseMatcher>,
    entropy: EntropyScratch,
    reps: [u32; 4],
    lits: Vec<u8>,
    lit_ctx: Vec<u8>,
    seqs: Vec<LzSeq>,
    nodes: Vec<DpNode>,
    mcache_off: Vec<u32>,
    mcache: Vec<(u32, u32)>,
    tmp_matches: Vec<(u32, u32)>,
    encoded: Vec<DenseSeq>,
    sa: Vec<u8>,
    sb: Vec<u8>,
    sext: Vec<u8>,
    t_cmd: [TansEnc; CMD_CTXS],
    t_ll: TansEnc,
    t_ml: TansEnc,
    t_of: [TansEnc; OF_CTXS],
    t_al: TansEnc,
}

impl DenseEncoder {
    pub fn new(opts: V7Options) -> Self {
        Self {
            opts,
            win_buf: Vec::new(),
            stream_matcher: None,
            entropy: EntropyScratch::default(),
            reps: [1, 4, 8, 16],
            lits: Vec::with_capacity(DENSE_BLOCK_MAX),
            lit_ctx: Vec::with_capacity(DENSE_BLOCK_MAX),
            seqs: Vec::with_capacity(DENSE_BLOCK_MAX / 4),
            nodes: Vec::new(),
            mcache_off: Vec::new(),
            mcache: Vec::new(),
            tmp_matches: Vec::new(),
            encoded: Vec::new(),
            sa: Vec::new(),
            sb: Vec::new(),
            sext: Vec::new(),
            t_cmd: core::array::from_fn(|_| TansEnc::default()),
            t_ll: TansEnc::default(),
            t_ml: TansEnc::default(),
            t_of: core::array::from_fn(|_| TansEnc::default()),
            t_al: TansEnc::default(),
        }
    }

    pub fn encode_all(&mut self, data: &[u8], out: &mut Vec<u8>) {
        if data.is_empty() {
            write_raw_block(out, &[], true);
            return;
        }
        let (depth, nice, passes) = match self.opts.level {
            10..=14 => (16, 128, 1),
            15..=16 => (32, 192, 2),
            17..=19 => (64, 256, 3),
            _ => (128, 512, 3),
        };
        let mut matcher = DenseMatcher::new(data.len(), self.opts.window_log, depth, nice);
        self.reps = [1, 4, 8, 16];

        // Dynamic block splitting across 32 KiB micro-chunks up to DENSE_BLOCK_MAX (1 MiB).
        let mut bs = 0usize;
        let mut block_body = Vec::with_capacity(DENSE_BLOCK_MAX / 2 + 256);
        while bs < data.len() {
            let mut be = (bs + DENSE_MICRO_CHUNK).min(data.len());
            let mut h_cur = [0u32; 256];
            byte_hist(&data[bs..be], &mut h_cur);
            while be < data.len() && be - bs < DENSE_BLOCK_MAX {
                let ne = (be + DENSE_MICRO_CHUNK).min(data.len());
                let mut h_next = [0u32; 256];
                byte_hist(&data[be..ne], &mut h_next);
                if should_merge_hist(&h_cur, be - bs, &h_next, ne - be) {
                    for i in 0..256 {
                        h_cur[i] += h_next[i];
                    }
                    be = ne;
                } else {
                    break;
                }
            }
            let last = be == data.len();
            let raw = &data[bs..be];
            if let Some(b) = is_uniform(raw) {
                write_rle_block(out, raw.len(), b, last);
                matcher.skip_to(data, be);
                bs = be;
                continue;
            }
            block_body.clear();
            let saved_reps = self.reps;
            if self.encode_block(data, bs, be, &mut matcher, passes, &mut block_body)
                && block_body.len() < raw.len()
            {
                write_block(out, TransformId::LzDense, last, &block_body);
            } else {
                self.reps = saved_reps;
                write_raw_block(out, raw, last);
            }
            bs = be;
        }
    }

    pub fn reset_stream_history(&mut self) {
        self.win_buf.clear();
        self.stream_matcher = None;
    }

    pub fn encode_streaming_chunk(&mut self, chunk: &[u8], last: bool, out: &mut Vec<u8>) {
        // Bounded rolling sliding window (up to 4 MiB for streaming Dense/Ultra parity with file mode).
        let win_cap = (1usize << self.opts.window_log).min(4 * 1024 * 1024);
        if self.win_buf.len() > win_cap.saturating_mul(2) {
            let drop = self.win_buf.len() - win_cap;
            self.win_buf.drain(..drop);
            self.stream_matcher = None;
        }
        let bs = self.win_buf.len();
        self.win_buf.extend_from_slice(chunk);
        let be = self.win_buf.len();
        let win_data = core::mem::take(&mut self.win_buf);
        let (depth, nice, passes) = match self.opts.level {
            10..=14 => (16, 128, 1),
            15..=16 => (32, 192, 2),
            17..=19 => (64, 256, 3),
            _ => (128, 512, 3),
        };
        let mut matcher = self
            .stream_matcher
            .take()
            .unwrap_or_else(|| DenseMatcher::new(win_cap.max(be), self.opts.window_log.min(22), depth, nice));
        let saved_reps = self.reps;
        let mut body = Vec::with_capacity(chunk.len() / 2 + 256);
        let ok = self.encode_block(&win_data, bs, be, &mut matcher, passes, &mut body)
            && body.len() < chunk.len();
        self.win_buf = win_data;
        if ok {
            self.stream_matcher = Some(matcher);
            write_block(out, TransformId::LzDense, last, &body);
        } else {
            self.reps = saved_reps;
            self.reset_stream_history();
            write_raw_block(out, chunk, last);
        }
    }

    fn collect_block(&mut self, d: &[u8], bs: usize, be: usize, matcher: &mut DenseMatcher) {
        matcher.skip_to(d, bs);
        let n = be - bs;
        self.mcache_off.clear();
        self.mcache.clear();
        self.mcache_off.reserve(n + 1);
        let ilimit = be.saturating_sub(2).min(d.len().saturating_sub(4));
        let mut pos = bs;
        while pos < be {
            self.mcache_off.push(self.mcache.len() as u32);
            if pos < ilimit {
                matcher.collect_at(d, pos, be, true, &mut self.tmp_matches);
                let mut max_l = 0usize;
                for &(l, dist) in &self.tmp_matches {
                    let l = (l as usize).min(be - pos);
                    if l >= DENSE_MIN_MATCH as usize {
                        self.mcache.push((l as u32, dist));
                        max_l = max_l.max(l);
                    }
                }
                if max_l >= 512 {
                    // Match `dp_pass`'s `longest >= 512` jump so long periodic/repeated runs
                    // stay O(N) instead of scanning megabytes at every interior byte.
                    let skip_end = (pos + max_l).min(be);
                    let cur_off = self.mcache.len() as u32;
                    let extra = skip_end - pos - 1;
                    self.mcache_off.resize(self.mcache_off.len() + extra, cur_off);
                    let tail_start = skip_end.saturating_sub(64).max(pos + 1);
                    if tail_start > pos + 1 {
                        matcher.jump_to(tail_start);
                    }
                    matcher.skip_to(d, skip_end);
                    pos = skip_end;
                    continue;
                }
            }
            pos += 1;
        }
        self.mcache_off.push(self.mcache.len() as u32);
    }

    fn dp_pass(&mut self, d: &[u8], bs: usize, be: usize, window: usize, pr: &DensePrices) {
        let n = be - bs;
        self.nodes.clear();
        self.nodes.resize(
            n + 1,
            DpNode { price: u32::MAX, litlen: 0, ml: 0, dist: 0, reps: [0; 4] },
        );
        self.nodes[0] = DpNode { price: pr.ll_est(0), litlen: 0, ml: 0, dist: 0, reps: self.reps };

        let mut i = 0usize;
        while i < n {
            let cur = self.nodes[i];
            if cur.price == u32::MAX {
                i += 1;
                continue;
            }
            let pos = bs + i;
            let cap = be - pos;

            // Literal transition priced by learned Order-1 `pr.lit_map[prev_byte]` + marginal `ll_est`.
            {
                let prev = if pos == bs { 0 } else { d[pos - 1] };
                let l = cur.litlen as usize;
                let lp = pr.lit_o1[pr.lit_map[prev as usize] as usize][d[pos] as usize];
                let p = cur
                    .price
                    .saturating_add(lp)
                    .saturating_add(pr.ll_est(l + 1))
                    .saturating_sub(pr.ll_est(l));
                let nx = &mut self.nodes[i + 1];
                if p < nx.price {
                    *nx = DpNode { price: p, litlen: cur.litlen + 1, ml: 0, dist: 0, reps: cur.reps };
                }
            }

            if cap < 2 {
                i += 1;
                continue;
            }
            // Exact telescoping base: remove open `ll_est(cur.litlen)` and open next run `ll_est(0)`.
            let l_cur = cur.litlen as usize;
            let base = cur.price.saturating_sub(pr.ll_est(l_cur)).saturating_add(pr.ll_est(0));
            let mut longest = 0usize;

            // All 16 short-distance ring entries (rep0..3, rep0±1..3, rep1±1..3), min_match = 2!
            let mut seen_r = [0u32; DENSE_OF_SPECIAL as usize];
            let mut seen_n = 0usize;
            let mut best_ring_len = 0usize;
            for code in 0..DENSE_OF_SPECIAL as usize {
                if code >= 4 && best_ring_len >= 128 {
                    break;
                }
                let r = ring_resolve(code, cur.reps);
                if r == 0 || r as usize > pos || r as usize > window || seen_r[..seen_n].contains(&r) {
                    continue;
                }
                let ru = r as usize;
                if d[pos] != d[pos - ru] || d[pos + 1] != d[pos - ru + 1] {
                    continue;
                }
                seen_r[seen_n] = r;
                seen_n += 1;
                let len = (2 + count_simd(d, pos - ru + 2, pos + 2, be)).min(cap);
                let ofp = pr.of[code];
                let nr = ring_update(cur.reps, r);
                if len >= 256 {
                    let p = base.saturating_add(ofp).saturating_add(pr.seq_cmd_ml(l_cur, len));
                    let nx = &mut self.nodes[i + len];
                    if p < nx.price {
                        *nx = DpNode { price: p, litlen: 0, ml: len as u32, dist: r, reps: nr };
                    }
                } else if len <= 24 {
                    for ml in 2..=len {
                        let p = base.saturating_add(ofp).saturating_add(pr.seq_cmd_ml(l_cur, ml));
                        let nx = &mut self.nodes[i + ml];
                        if p < nx.price {
                            *nx = DpNode { price: p, litlen: 0, ml: ml as u32, dist: r, reps: nr };
                        }
                    }
                } else {
                    for &ml in &[2usize, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 20, 24, 28, 32, 48, 64, 96, 128] {
                        if ml >= len - 2 {
                            break;
                        }
                        let p = base.saturating_add(ofp).saturating_add(pr.seq_cmd_ml(l_cur, ml));
                        let nx = &mut self.nodes[i + ml];
                        if p < nx.price {
                            *nx = DpNode { price: p, litlen: 0, ml: ml as u32, dist: r, reps: nr };
                        }
                    }
                    for ml in (len - 2)..=len {
                        let p = base.saturating_add(ofp).saturating_add(pr.seq_cmd_ml(l_cur, ml));
                        let nx = &mut self.nodes[i + ml];
                        if p < nx.price {
                            *nx = DpNode { price: p, litlen: 0, ml: ml as u32, dist: r, reps: nr };
                        }
                    }
                }
                longest = longest.max(len);
                best_ring_len = best_ring_len.max(len);
                if len >= 256 && code == 0 {
                    break;
                }
            }

            // Normal match candidates from CompactBt4 + head3 + head2 + Ldm.
            let (a, b) = (self.mcache_off[i] as usize, self.mcache_off[i + 1] as usize);
            let mut prev_l = 1usize;
            for k in a..b {
                let (len, dist) = self.mcache[k];
                let len = len as usize;
                if ring_code(cur.reps, dist).is_some() {
                    prev_l = len;
                    continue;
                }
                let ofp = pr.of_dist(dist, cur.reps);
                let nr = ring_update(cur.reps, dist);
                if len >= 256 {
                    let p = base.saturating_add(ofp).saturating_add(pr.seq_cmd_ml(l_cur, len));
                    let nx = &mut self.nodes[i + len];
                    if p < nx.price {
                        *nx = DpNode { price: p, litlen: 0, ml: len as u32, dist, reps: nr };
                    }
                } else {
                    let start_ml = (prev_l + 1).max(2);
                    if len <= start_ml + 24 {
                        for ml in start_ml..=len {
                            let p = base.saturating_add(ofp).saturating_add(pr.seq_cmd_ml(l_cur, ml));
                            let nx = &mut self.nodes[i + ml];
                            if p < nx.price {
                                *nx = DpNode { price: p, litlen: 0, ml: ml as u32, dist, reps: nr };
                            }
                        }
                    } else {
                        for ml in start_ml..=(start_ml + 12).min(len - 3) {
                            let p = base.saturating_add(ofp).saturating_add(pr.seq_cmd_ml(l_cur, ml));
                            let nx = &mut self.nodes[i + ml];
                            if p < nx.price {
                                *nx = DpNode { price: p, litlen: 0, ml: ml as u32, dist, reps: nr };
                            }
                        }
                        for &ml in &[16usize, 20, 24, 28, 32, 48, 64, 96, 128] {
                            if ml > start_ml + 12 && ml < len - 2 {
                                let p = base.saturating_add(ofp).saturating_add(pr.seq_cmd_ml(l_cur, ml));
                                let nx = &mut self.nodes[i + ml];
                                if p < nx.price {
                                    *nx = DpNode { price: p, litlen: 0, ml: ml as u32, dist, reps: nr };
                                }
                            }
                        }
                        for ml in (len - 2)..=len {
                            let p = base.saturating_add(ofp).saturating_add(pr.seq_cmd_ml(l_cur, ml));
                            let nx = &mut self.nodes[i + ml];
                            if p < nx.price {
                                *nx = DpNode { price: p, litlen: 0, ml: ml as u32, dist, reps: nr };
                            }
                        }
                    }
                }
                prev_l = len;
                longest = longest.max(len);
            }

            if longest >= 512 {
                i += longest;
            } else {
                i += 1;
            }
        }

        // Backtrack optimal path.
        self.seqs.clear();
        let mut rev: Vec<(u32, u32, u32)> = Vec::new();
        let mut j = n;
        while j > 0 {
            let nd = self.nodes[j];
            if nd.ml == 0 {
                j -= 1;
            } else {
                rev.push((j as u32, nd.ml, nd.dist));
                j -= nd.ml as usize;
            }
        }
        rev.reverse();
        let mut anchor = 0usize;
        for &(end, ml, dist) in &rev {
            let start = end as usize - ml as usize;
            self.seqs.push(LzSeq { ll: (start - anchor) as u32, ml, dist });
            anchor = end as usize;
        }
    }

    fn write_cmd_section(&mut self, out: &mut Vec<u8>, hcmd: &[[u32; CMD_ALPHA]; CMD_CTXS]) -> (u8, [u8; CMD_CTXS], u32) {
        let mut hcmd2 = [[0u32; CMD_ALPHA]; 2];
        let mut hcmd_all = [0u32; CMD_ALPHA];
        for c in 0..CMD_CTXS {
            let m2 = c >> 1; // 0 = prev_ll == 0, 1 = prev_ll > 0
            for s in 0..CMD_ALPHA {
                hcmd2[m2][s] += hcmd[c][s];
                hcmd_all[s] += hcmd[c][s];
            }
        }
        let cost1 = est_seq_cost(&hcmd_all, CMD_ALPHA);
        let cost2: usize = (0..2).map(|c| est_seq_cost(&hcmd2[c], CMD_ALPHA)).sum();
        let cost4: usize = (0..CMD_CTXS).map(|c| est_seq_cost(&hcmd[c], CMD_ALPHA)).sum();
        let mode: u8 = if cost4 + 96 < cost2 && cost4 + 144 < cost1 {
            2
        } else if cost2 + 48 < cost1 {
            1
        } else {
            0
        };
        let mut modes = [SEQ_EMPTY; CMD_CTXS];
        if mode == 0 {
            out.push(0);
            let (m, _) = write_table(out, &hcmd_all, CMD_ALPHA, 10, &mut self.t_cmd[0]);
            modes[0] = m;
            return (0, modes, self.t_cmd[0].log);
        }
        let nctx = if mode == 2 { CMD_CTXS } else { 2 };
        let src: &[[u32; CMD_ALPHA]] = if mode == 2 { &hcmd[..] } else { &hcmd2[..] };
        let max_active = (0..nctx)
            .map(|c| src[c].iter().filter(|&&x| x > 0).count())
            .max()
            .unwrap_or(0);
        let total: usize = hcmd_all.iter().map(|&x| x as usize).sum();
        let common_log = pick_tans_log(total / nctx, max_active, 10);
        out.push(mode);
        out.push(common_log as u8);
        for c in 0..nctx {
            let (m, _) = write_table_fixed_log(out, &src[c], CMD_ALPHA, common_log, &mut self.t_cmd[c]);
            modes[c] = m;
        }
        (mode, modes, common_log)
    }

    fn write_offset_section(&mut self, out: &mut Vec<u8>, hof8: &[[u32; DENSE_OF_ALPHA]; OF_CTXS]) -> (u8, [u8; OF_CTXS], u32) {
        let mut hof4 = [[0u32; DENSE_OF_ALPHA]; 4];
        let mut hof_all = [0u32; DENSE_OF_ALPHA];
        for c in 0..OF_CTXS {
            let m4 = c & 3;
            for s in 0..DENSE_OF_ALPHA {
                hof4[m4][s] += hof8[c][s];
                hof_all[s] += hof8[c][s];
            }
        }
        let cost1 = est_seq_cost(&hof_all, DENSE_OF_ALPHA);
        let cost4: usize = (0..4).map(|c| est_seq_cost(&hof4[c], DENSE_OF_ALPHA)).sum();
        let cost8: usize = (0..OF_CTXS).map(|c| est_seq_cost(&hof8[c], DENSE_OF_ALPHA)).sum();
        let mode: u8 = if cost8 + 64 < cost4 && cost8 + 112 < cost1 {
            2
        } else if cost4 + 48 < cost1 {
            1
        } else {
            0
        };
        let mut modes = [SEQ_EMPTY; OF_CTXS];
        if mode == 0 {
            out.push(0);
            let (m, _) = write_table(out, &hof_all, DENSE_OF_ALPHA, 9, &mut self.t_of[0]);
            modes[0] = m;
            return (0, modes, self.t_of[0].log);
        }
        let nctx = if mode == 2 { OF_CTXS } else { 4 };
        let src: &[[u32; DENSE_OF_ALPHA]] = if mode == 2 { &hof8[..] } else { &hof4[..] };
        let max_active = (0..nctx)
            .map(|c| src[c].iter().filter(|&&x| x > 0).count())
            .max()
            .unwrap_or(0);
        let total: usize = hof_all.iter().map(|&x| x as usize).sum();
        let common_log = pick_tans_log(total / nctx, max_active, 9);
        out.push(mode);
        out.push(common_log as u8);
        for c in 0..nctx {
            let (m, _) = write_table_fixed_log(out, &src[c], DENSE_OF_ALPHA, common_log, &mut self.t_of[c]);
            modes[c] = m;
        }
        (mode, modes, common_log)
    }

    fn encode_block(
        &mut self,
        d: &[u8],
        bs: usize,
        be: usize,
        matcher: &mut DenseMatcher,
        passes: u32,
        out: &mut Vec<u8>,
    ) -> bool {
        let raw_len = be - bs;
        self.collect_block(d, bs, be, matcher);

        let window = 1usize << self.opts.window_log;
        let mut prices = DensePrices::from_initial(&d[bs..be]);
        for pass in 0..passes {
            self.dp_pass(d, bs, be, window, &prices);
            if pass + 1 < passes && raw_len >= 4096 {
                self.lits.clear();
                self.lit_ctx.clear();
                let mut cmd_h = [0u32; CMD_ALPHA];
                let mut ll_h = [0u32; LL_ALPHA];
                let mut ml_h = [0u32; DENSE_ML_ALPHA];
                let mut of_h = [0u32; DENSE_OF_ALPHA];
                let mut al_h = [0u32; DENSE_AL_ALPHA];
                let mut r = self.reps;
                let mut p = bs;
                for s in &self.seqs {
                    for k in 0..s.ll as usize {
                        let idx = p + k;
                        self.lit_ctx.push(if idx == bs { 0 } else { d[idx - 1] });
                        self.lits.push(d[idx]);
                    }
                    p += (s.ll + s.ml) as usize;
                    let lcl = ll_class(s.ll).0;
                    let mcl = dml_class(s.ml).0;
                    cmd_h[((lcl << 4) | mcl) as usize] += 1;
                    if lcl == CMD_ESC {
                        ll_h[bucket_code(s.ll, DENSE_LL_DIRECT).0 as usize] += 1;
                    }
                    if mcl == CMD_ESC {
                        ml_h[bucket_code(s.ml - DENSE_MIN_MATCH, DENSE_ML_DIRECT).0 as usize] += 1;
                    }
                    if let Some(rc) = ring_code(r, s.dist) {
                        of_h[rc as usize] += 1;
                    } else {
                        let (c, eb, v) = bucket_code(s.dist - 1, DENSE_OF_DIRECT);
                        of_h[(c + DENSE_OF_SPECIAL) as usize] += 1;
                        if eb >= 4 {
                            al_h[(v & 15) as usize] += 1;
                        }
                    }
                    r = ring_update(r, s.dist);
                }
                for idx in p..be {
                    self.lit_ctx.push(if idx == bs { 0 } else { d[idx - 1] });
                    self.lits.push(d[idx]);
                }
                let (k_lit, lit_map) = if self.lits.len() >= 1024 {
                    learn_prev_map(&self.lits, &self.lit_ctx, MAX_LIT_CTX)
                } else {
                    (0, LEX16_MAP)
                };
                let lit_map = if k_lit >= 2 { lit_map } else { LEX16_MAP };
                let mut lit_o1 = [[0u32; 256]; 16];
                let mut lit_glob = [0u32; 256];
                for i in 0..self.lits.len() {
                    let b = self.lits[i] as usize;
                    lit_o1[lit_map[self.lit_ctx[i] as usize] as usize][b] += 1;
                    lit_glob[b] += 1;
                }
                prices = DensePrices::from_stats(&lit_o1, lit_map, &lit_glob, &cmd_h, &ll_h, &ml_h, &of_h, &al_h);
            }
        }

        write_varint(out, raw_len as u64);

        // Gather literals AND true preceding uncompressed bytes (`d[idx - 1]`).
        self.lits.clear();
        self.lit_ctx.clear();
        let mut p = bs;
        for s in &self.seqs {
            let ll = s.ll as usize;
            for k in 0..ll {
                let idx = p + k;
                self.lits.push(d[idx]);
                self.lit_ctx.push(if idx == bs { 0 } else { d[idx - 1] });
            }
            p += ll + s.ml as usize;
        }
        for idx in p..be {
            self.lits.push(d[idx]);
            self.lit_ctx.push(if idx == bs { 0 } else { d[idx - 1] });
        }

        // Compete decoupled 4-way Order-1 `ctx-tANS` vs true `prev_out_byte` inline `ctx-tANS`.
        // At `level <= 17` (`v7:ultra` / L9), prefer 4-way interleaved Order-1 for ~3x faster decode.
        let nl = self.lits.len();
        write_varint(out, nl as u64);
        if nl > 0 {
            let mut lsec0 = Vec::with_capacity(nl / 2 + 128);
            let max_k = if self.opts.level >= 17 { 16 } else { 8 };
            encode_ctx_tans4_into(&self.lits, max_k, 10, &mut self.entropy, &mut lsec0);
            let mut lsec1 = Vec::new();
            let use_inline = self.opts.level >= 18
                && nl >= 512
                && encode_lit_prev(&self.lits, &self.lit_ctx, max_k, 10, &mut lsec1)
                && lsec1.len() + 4 < lsec0.len();
            if use_inline {
                out.push(1);
                write_varint(out, lsec1.len() as u64);
                out.extend_from_slice(&lsec1);
            } else {
                out.push(0);
                write_varint(out, lsec0.len() as u64);
                out.extend_from_slice(&lsec0);
            }
        }

        let nseq = self.seqs.len();
        #[cfg(debug_assertions)]
        {
            let mut op = bs;
            for s in &self.seqs {
                op += s.ll as usize;
                let ml = s.ml as usize;
                let dist = s.dist as usize;
                debug_assert!(dist > 0 && dist <= op && dist <= window);
                for k in 0..ml {
                    debug_assert_eq!(d[op + k], d[op - dist + k], "bad seq at op={op} k={k} dist={dist} ml={ml}");
                }
                op += ml;
            }
        }
        write_varint(out, nseq as u64);
        if nseq == 0 {
            return out.len() < raw_len;
        }

        let mut hcmd = [[0u32; CMD_ALPHA]; CMD_CTXS];
        let mut hll = [0u32; LL_ALPHA];
        let mut hml = [0u32; DENSE_ML_ALPHA];
        let mut hof8 = [[0u32; DENSE_OF_ALPHA]; OF_CTXS];
        let mut hal = [0u32; DENSE_AL_ALPHA];
        let mut hal_tot = 0usize;
        let mut r = self.reps;
        let mut cmd_ctx = 0usize;
        self.encoded.clear();
        for s in &self.seqs {
            let (lcl, mut llv, mut lleb) = ll_class(s.ll);
            let mut llc = 0u8;
            if lcl == CMD_ESC {
                let (c, eb, v) = bucket_code(s.ll, DENSE_LL_DIRECT);
                llc = c as u8;
                lleb = eb;
                llv = v;
                hll[c as usize] += 1;
            }
            let (mcl, mut mlv, mut mleb) = dml_class(s.ml);
            let mut mlc = 0u8;
            if mcl == CMD_ESC {
                let (c, eb, v) = bucket_code(s.ml - DENSE_MIN_MATCH, DENSE_ML_DIRECT);
                mlc = c as u8;
                mleb = eb;
                mlv = v;
                hml[c as usize] += 1;
            }
            let cmd = ((lcl << 4) | mcl) as u8;
            hcmd[cmd_ctx][cmd as usize] += 1;
            let of_ctx = of_ctx_of(2, s.ll, s.ml);
            let (ofc, ofeb, ofv) = if let Some(rc) = ring_code(r, s.dist) {
                (rc, 0u8, 0u32)
            } else {
                let (c, eb, v) = bucket_code(s.dist - 1, DENSE_OF_DIRECT);
                if eb >= 4 {
                    hal[(v & 15) as usize] += 1;
                    hal_tot += 1;
                }
                ((c + DENSE_OF_SPECIAL) as u8, eb, v)
            };
            r = ring_update(r, s.dist);
            hof8[of_ctx][ofc as usize] += 1;
            self.encoded.push(DenseSeq {
                cmd,
                cmd_ctx: cmd_ctx as u8,
                llc,
                mlc,
                ofc,
                of_ctx: of_ctx as u8,
                lleb,
                mleb,
                ofeb,
                llv,
                mlv,
                ofv,
            });
            cmd_ctx = cmd_ctx_of(s.ll, s.ml);
        }
        self.reps = r;

        let (cmd_mode, mcmd, cmd_log) = self.write_cmd_section(out, &hcmd);
        let (mll, _) = write_table(out, &hll, LL_ALPHA, 7, &mut self.t_ll);
        let (mml, _) = write_table(out, &hml, DENSE_ML_ALPHA, 7, &mut self.t_ml);
        let (of_mode, mof, of_log) = self.write_offset_section(out, &hof8);
        let use_al = hal_tot >= 32 && est_seq_cost(&hal, DENSE_AL_ALPHA) + 4 < (hal_tot / 2);
        let mut mal = SEQ_EMPTY;
        if use_al {
            out.push(1);
            mal = write_table(out, &hal, DENSE_AL_ALPHA, 6, &mut self.t_al).0;
        } else {
            out.push(0);
        }

        self.sa.clear();
        self.sb.clear();
        self.sext.clear();
        {
            let mut bwa = FwdBitWriter::new(&mut self.sa);
            let mut bwb = FwdBitWriter::new(&mut self.sb);
            let mut st_cmd = 1u32 << cmd_log;
            let mut st_ll = 1u32 << self.t_ll.log;
            let mut st_ml = 1u32 << self.t_ml.log;
            let mut st_of = 1u32 << of_log;
            let mut st_al = 1u32 << self.t_al.log;
            for e in self.encoded.iter().rev() {
                if (e.cmd >> 4) == CMD_ESC as u8 && mll == SEQ_TANS {
                    self.t_ll.encode_sym(&mut st_ll, e.llc as usize, &mut bwa);
                }
                let cc = match cmd_mode {
                    2 => e.cmd_ctx as usize,
                    1 => (e.cmd_ctx >> 1) as usize,
                    _ => 0,
                };
                if mcmd[cc] == SEQ_TANS {
                    self.t_cmd[cc].encode_sym(&mut st_cmd, e.cmd as usize, &mut bwa);
                }
                if use_al && e.ofeb >= 4 && mal == SEQ_TANS {
                    self.t_al.encode_sym(&mut st_al, (e.ofv & 15) as usize, &mut bwb);
                }
                let oc = match of_mode {
                    2 => e.of_ctx as usize,
                    1 => (e.of_ctx & 3) as usize,
                    _ => 0,
                };
                if mof[oc] == SEQ_TANS {
                    self.t_of[oc].encode_sym(&mut st_of, e.ofc as usize, &mut bwb);
                }
                if (e.cmd & 15) == CMD_ESC as u8 && mml == SEQ_TANS {
                    self.t_ml.encode_sym(&mut st_ml, e.mlc as usize, &mut bwb);
                }
            }
            let any_cmd_tans = match cmd_mode {
                2 => mcmd.contains(&SEQ_TANS),
                1 => mcmd[..2].contains(&SEQ_TANS),
                _ => mcmd[0] == SEQ_TANS,
            };
            if any_cmd_tans {
                bwa.put((st_cmd - (1u32 << cmd_log)) as u64, cmd_log);
            }
            if mll == SEQ_TANS {
                self.t_ll.flush_state(st_ll, &mut bwa);
            }
            if use_al && mal == SEQ_TANS {
                self.t_al.flush_state(st_al, &mut bwb);
            }
            if mml == SEQ_TANS {
                self.t_ml.flush_state(st_ml, &mut bwb);
            }
            let any_of_tans = match of_mode {
                2 => mof.contains(&SEQ_TANS),
                1 => mof[..4].contains(&SEQ_TANS),
                _ => mof[0] == SEQ_TANS,
            };
            if any_of_tans {
                bwb.put((st_of - (1u32 << of_log)) as u64, of_log);
            }
            bwa.finish_with_sentinel();
            bwb.finish_with_sentinel();
        }
        {
            let mut bwe = FwdBitWriter::new(&mut self.sext);
            for e in &self.encoded {
                if e.lleb > 0 {
                    bwe.put(e.llv as u64, e.lleb as u32);
                }
                if e.mleb > 0 {
                    bwe.put(e.mlv as u64, e.mleb as u32);
                }
                if e.ofeb > 0 {
                    if use_al && e.ofeb >= 4 {
                        if e.ofeb > 4 {
                            bwe.put((e.ofv >> 4) as u64, (e.ofeb - 4) as u32);
                        }
                    } else {
                        bwe.put(e.ofv as u64, e.ofeb as u32);
                    }
                }
            }
            bwe.finish();
        }

        write_varint(out, self.sa.len() as u64);
        write_varint(out, self.sb.len() as u64);
        out.extend_from_slice(&self.sa);
        out.extend_from_slice(&self.sb);
        out.extend_from_slice(&self.sext);
        out.len() < raw_len
    }
}

#[inline(always)]
fn pack_dcmd_entry(cmd: u8, nb: u8, next_base: u16) -> u64 {
    let lcl = (cmd >> 4) as usize;
    let mcl = (cmd & 15) as usize;
    let (lb, leb) = if lcl == CMD_ESC as usize {
        (0xFFu64, 0u64)
    } else {
        (LL_CLASS[lcl].0 as u64, LL_CLASS[lcl].1 as u64)
    };
    let (mb, meb) = if mcl == CMD_ESC as usize {
        (0xFFu64, 0u64)
    } else {
        (DML_CLASS[mcl].0 as u64, DML_CLASS[mcl].1 as u64)
    };
    lb | (mb << 8) | (leb << 16) | (meb << 20) | ((nb as u64) << 24) | ((next_base as u64) << 32)
}

#[inline(always)]
fn pack_dof_entry(ofc: u8, nb: u8, next_base: u16, of_base: &[(u32, u8)]) -> u64 {
    let (b, eb) = if (ofc as u32) < DENSE_OF_SPECIAL {
        (ofc as u64, 0xFFu64)
    } else if let Some(&(bb, be)) = of_base.get(ofc as usize) {
        if bb == u32::MAX {
            (u32::MAX as u64, 0xFEu64)
        } else {
            (bb as u64, be as u64)
        }
    } else {
        (u32::MAX as u64, 0xFEu64)
    };
    b | (eb << 32) | ((nb as u64) << 40) | ((next_base as u64) << 48)
}

pub struct DenseDecoder {
    reps: [u32; 4],
    lits: Vec<u8>,
    tans_tmp: TansDec,
    lit_dec: InlineLitDec,
    t_cmd: [TansDec; CMD_CTXS],
    t_ll: TansDec,
    t_ml: TansDec,
    t_of: [TansDec; OF_CTXS],
    t_al: TansDec,
    cmd_fused: Vec<[u64; 1024]>,
    of_fused: Vec<[u64; 1024]>,
    ll_base: Vec<(u32, u8)>,
    ml_base: Vec<(u32, u8)>,
    of_base: Vec<(u32, u8)>,
}

impl Default for DenseDecoder {
    fn default() -> Self {
        let mut of_base = vec![(0u32, 0u8); DENSE_OF_SPECIAL as usize];
        of_base.extend(build_base_tab(DENSE_OF_DIRECT, DENSE_OF_ALPHA - DENSE_OF_SPECIAL as usize));
        Self {
            reps: [1, 4, 8, 16],
            lits: Vec::new(),
            tans_tmp: TansDec::default(),
            lit_dec: InlineLitDec::default(),
            t_cmd: core::array::from_fn(|_| TansDec::default()),
            t_ll: TansDec::default(),
            t_ml: TansDec::default(),
            t_of: core::array::from_fn(|_| TansDec::default()),
            t_al: TansDec::default(),
            cmd_fused: vec![[0u64; 1024]; CMD_CTXS],
            of_fused: vec![[0u64; 1024]; OF_CTXS],
            ll_base: build_base_tab(DENSE_LL_DIRECT, LL_ALPHA),
            ml_base: build_base_tab(DENSE_ML_DIRECT, DENSE_ML_ALPHA),
            of_base,
        }
    }
}

impl DenseDecoder {
    #[allow(dead_code)]
    pub fn reset_state(&mut self) {
        self.reps = [1, 4, 8, 16];
    }

    pub fn decode_block(
        &mut self,
        body: &[u8],
        out: &mut Vec<u8>,
        window: usize,
        budget: usize,
    ) -> Result<(), String> {
        let mut pos = 0usize;
        let raw_len = usize::try_from(read_varint(body, &mut pos)?)
            .map_err(|_| "dense raw_len overflow".to_string())?;
        if raw_len > BLOCK_RAW_MAX || raw_len > budget {
            return Err("dense block exceeds output budget".to_string());
        }
        let nl = usize::try_from(read_varint(body, &mut pos)?)
            .map_err(|_| "dense nlit overflow".to_string())?;
        if nl > raw_len {
            return Err("dense nlit exceeds raw_len".to_string());
        }

        let mut lit_inline = false;
        let mut lit_slice: &[u8] = &[];
        if nl > 0 {
            let lfmt = *body.get(pos).ok_or_else(|| "truncated dense lit fmt".to_string())?;
            pos += 1;
            let lsec_len = usize::try_from(read_varint(body, &mut pos)?)
                .map_err(|_| "dense lsec overflow".to_string())?;
            let end = pos
                .checked_add(lsec_len)
                .filter(|&e| e <= body.len())
                .ok_or_else(|| "truncated dense lsec".to_string())?;
            match lfmt {
                0 => {
                    if self.lits.len() < nl + 32 {
                        self.lits.resize(nl + 32, 0);
                    }
                    decode_tans4_into(&body[pos..end], nl, &mut self.tans_tmp, &mut self.lits[..nl])?;
                }
                1 => {
                    lit_inline = true;
                    lit_slice = &body[pos..end];
                }
                _ => return Err(format!("invalid dense lit fmt {lfmt}")),
            }
            pos = end;
        }
        let (mut br_lit, mut st_lit) = if lit_inline {
            let (br, st) = self.lit_dec.load(lit_slice)?;
            (Some(br), st)
        } else {
            (None, 0)
        };

        let nseq = usize::try_from(read_varint(body, &mut pos)?)
            .map_err(|_| "dense nseq overflow".to_string())?;
        let base_out = out.len();
        if nseq == 0 {
            if nl != raw_len {
                return Err("dense lit-only length mismatch".to_string());
            }
            if let Some(ref mut br) = br_lit {
                out.reserve(nl);
                let flat_p = self.lit_dec.flat.as_ptr();
                let mut prev = 0u8;
                for _ in 0..nl {
                    // SAFETY: `self.lit_dec.flat` holds `k * (1 << log)` validated entries; `st_lit < (1 << log)`.
                    let b = unsafe {
                        InlineLitDec::decode_one_flat(flat_p, &self.lit_dec.map, self.lit_dec.log, prev, &mut st_lit, br)
                    };
                    out.push(b);
                    prev = b;
                }
                if !br.ok() {
                    return Err("dense inline lit overrun".to_string());
                }
            } else {
                out.extend_from_slice(&self.lits[..nl]);
            }
            return Ok(());
        }

        let cmd_mode = *body.get(pos).ok_or_else(|| "truncated dense cmd flag".to_string())?;
        pos += 1;
        let mut mcmd = [SEQ_EMPTY; CMD_CTXS];
        let mut c_cmd = [0u8; CMD_CTXS];
        let cmd_log: u32;
        match cmd_mode {
            0 => {
                let (m, s) = read_table(body, &mut pos, CMD_ALPHA, &mut self.t_cmd[0])?;
                mcmd[0] = m;
                c_cmd[0] = s;
                cmd_log = self.t_cmd[0].log;
            }
            1 | 2 => {
                let nctx = if cmd_mode == 2 { CMD_CTXS } else { 2 };
                cmd_log = *body.get(pos).ok_or_else(|| "truncated dense cmd log".to_string())? as u32;
                pos += 1;
                if !(1..=10).contains(&cmd_log) {
                    return Err("invalid dense cmd log".to_string());
                }
                for c in 0..nctx {
                    let (m, s) = read_table(body, &mut pos, CMD_ALPHA, &mut self.t_cmd[c])?;
                    if m == SEQ_TANS && self.t_cmd[c].log != cmd_log {
                        return Err("dense split cmd table_log mismatch".to_string());
                    }
                    mcmd[c] = m;
                    c_cmd[c] = s;
                }
            }
            _ => return Err(format!("invalid dense cmd_mode {cmd_mode}")),
        }
        let (mll, c_ll) = read_table(body, &mut pos, LL_ALPHA, &mut self.t_ll)?;
        let (mml, c_ml) = read_table(body, &mut pos, DENSE_ML_ALPHA, &mut self.t_ml)?;
        let of_mode = *body.get(pos).ok_or_else(|| "truncated dense of mode".to_string())?;
        pos += 1;
        let mut mof = [SEQ_EMPTY; OF_CTXS];
        let mut c_of = [0u8; OF_CTXS];
        let of_log: u32;
        match of_mode {
            0 => {
                let (m, s) = read_table(body, &mut pos, DENSE_OF_ALPHA, &mut self.t_of[0])?;
                mof[0] = m;
                c_of[0] = s;
                of_log = self.t_of[0].log;
            }
            1 | 2 => {
                let nctx = if of_mode == 2 { OF_CTXS } else { 4 };
                of_log = *body.get(pos).ok_or_else(|| "truncated dense of log".to_string())? as u32;
                pos += 1;
                if !(1..=10).contains(&of_log) {
                    return Err("invalid dense of log".to_string());
                }
                for c in 0..nctx {
                    let (m, s) = read_table(body, &mut pos, DENSE_OF_ALPHA, &mut self.t_of[c])?;
                    if m == SEQ_TANS && self.t_of[c].log != of_log {
                        return Err("dense split of table_log mismatch".to_string());
                    }
                    mof[c] = m;
                    c_of[c] = s;
                }
            }
            _ => return Err(format!("invalid dense of_mode {of_mode}")),
        }
        let al_flag = *body.get(pos).ok_or_else(|| "truncated dense al flag".to_string())?;
        pos += 1;
        let use_al = al_flag != 0;
        let (mal, c_al) = if use_al {
            let (m, s) = read_table(body, &mut pos, DENSE_AL_ALPHA, &mut self.t_al)?;
            if m == SEQ_TANS && self.t_al.log > 6 {
                return Err("dense al table_log > 6".to_string());
            }
            (m, s)
        } else {
            (SEQ_EMPTY, 0)
        };

        let la = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "dense la overflow".to_string())?;
        let lb = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "dense lb overflow".to_string())?;
        let rest = body.len().checked_sub(pos).ok_or_else(|| "truncated dense seq streams".to_string())?;
        if la > rest || lb > rest - la {
            return Err("dense seq stream sizes exceed block".to_string());
        }
        let sa = &body[pos..pos + la];
        let sb = &body[pos + la..pos + la + lb];
        let sext = &body[pos + la + lb..];

        let mut bra = BwdBitReader::init(sa)?;
        let mut brb = BwdBitReader::init(sb)?;
        let sext_ptr = sext.as_ptr();
        let sext_len = sext.len();
        let mut eb_pos = 0usize;

        if cmd_log > 10 || of_log > 10 {
            return Err("dense table_log > 10".to_string());
        }
        let n_cmd = match cmd_mode { 2 => CMD_CTXS, 1 => 2, _ => 1 };
        for c in 0..n_cmd {
            if mcmd[c] == SEQ_TANS {
                let m = 1usize << self.t_cmd[c].log;
                for i in 0..m {
                    let e = self.t_cmd[c].tab[i];
                    self.cmd_fused[c][i] = pack_dcmd_entry(e as u8, ((e >> 8) & 0xFF) as u8, (e >> 16) as u16);
                }
            } else {
                // Identity `next_base = i, nb = 0` preserves `st_cmd` across `SEQ_CONST` contexts.
                for i in 0..1024 {
                    self.cmd_fused[c][i] = pack_dcmd_entry(c_cmd[c], 0, i as u16);
                }
            }
        }
        let n_of = match of_mode { 2 => OF_CTXS, 1 => 4, _ => 1 };
        for c in 0..n_of {
            if mof[c] == SEQ_TANS {
                let m = 1usize << self.t_of[c].log;
                for i in 0..m {
                    let e = self.t_of[c].tab[i];
                    self.of_fused[c][i] = pack_dof_entry(e as u8, ((e >> 8) & 0xFF) as u8, (e >> 16) as u16, &self.of_base);
                }
            } else {
                // Identity `next_base = i, nb = 0` preserves `st_of` across `SEQ_CONST` contexts.
                for i in 0..1024 {
                    self.of_fused[c][i] = pack_dof_entry(c_of[c], 0, i as u16, &self.of_base);
                }
            }
        }

        let mut st_ll = if mll == SEQ_TANS { self.t_ll.init_state(&mut bra) } else { 0 };
        let any_cmd_tans = match cmd_mode {
            2 => mcmd.contains(&SEQ_TANS),
            1 => mcmd[..2].contains(&SEQ_TANS),
            _ => mcmd[0] == SEQ_TANS,
        };
        let mut st_cmd = if any_cmd_tans {
            bra.refill();
            bra.read(cmd_log) as usize
        } else {
            0
        };
        let any_of_tans = match of_mode {
            2 => mof.contains(&SEQ_TANS),
            1 => mof[..4].contains(&SEQ_TANS),
            _ => mof[0] == SEQ_TANS,
        };
        let mut st_of = if any_of_tans {
            brb.refill();
            brb.read(of_log) as usize
        } else {
            0
        };
        let mut st_ml = if mml == SEQ_TANS { self.t_ml.init_state(&mut brb) } else { 0 };
        let mut st_al = if use_al && mal == SEQ_TANS { self.t_al.init_state(&mut brb) } else { 0 };

        let need = base_out + raw_len;
        if out.capacity() < need + 64 {
            out.reserve(need + 64 - out.len());
        }
        let out_ptr = out.as_mut_ptr();
        let lit_ptr = self.lits.as_ptr();
        let mut op = base_out;
        let end_op = base_out + raw_len;
        let mut lp = 0usize;
        let mut r = self.reps;
        let mut cmd_ctx = 0usize;

        let sext_lim = sext_len.saturating_sub(8) * 8;
        let sext_has_pad = sext_len >= 8;
        let cmd_fused_p = self.cmd_fused.as_ptr();
        let of_fused_p = self.of_fused.as_ptr();
        let ll_base = &self.ll_base;
        let ml_base = &self.ml_base;
        let flat_lit_p = self.lit_dec.flat.as_ptr();
        let lit_log = self.lit_dec.log;
        let lit_map = &self.lit_dec.map;
        let mut prev_b = 0u8;

        #[inline(always)]
        fn read_eb(ptr: *const u8, len: usize, lim: usize, has_pad: bool, bit_pos: &mut usize, k: u32) -> u32 {
            if k == 0 {
                return 0;
            }
            let bp = *bit_pos;
            *bit_pos = bp.saturating_add(k as usize);
            if has_pad && bp <= lim {
                // SAFETY: `has_pad` (`len >= 8`) and `bp <= (len - 8) * 8` guarantees `(bp >> 3) + 8 <= len`.
                let w = unsafe { core::ptr::read_unaligned(ptr.add(bp >> 3) as *const u64) }.to_le();
                ((w >> (bp & 7)) & ((1u64 << k) - 1)) as u32
            } else {
                let byte_idx = bp >> 3;
                let mut acc = 0u64;
                let n = len.saturating_sub(byte_idx).min(8);
                for i in 0..n {
                    // SAFETY: `byte_idx + i < len`.
                    acc |= (unsafe { *ptr.add(byte_idx + i) } as u64) << (i * 8);
                }
                ((acc >> (bp & 7)) & ((1u64 << k) - 1)) as u32
            }
        }

        macro_rules! run_loop {
            ($inline:literal) => {
                for _ in 0..nseq {
                    bra.refill();
                    brb.refill();
                    let cc = match cmd_mode {
                        2 => cmd_ctx,
                        1 => cmd_ctx >> 1,
                        _ => 0,
                    };
                    // SAFETY: `cc < n_cmd` and `st_cmd < (1 << cmd_log) <= 1024`.
                    let ce = unsafe { *(*cmd_fused_p.add(cc)).get_unchecked(st_cmd) };
                    let c_nb = ((ce >> 24) & 0xFF) as u32;
                    st_cmd = (ce >> 32) as usize + bra.read_fast(c_nb) as usize;
                    let lb = (ce & 0xFF) as u32;
                    let mb = ((ce >> 8) & 0xFF) as u32;
                    let ll = if lb != 0xFF {
                        let leb = ((ce >> 16) & 0xF) as u32;
                        lb as usize + read_eb(sext_ptr, sext_len, sext_lim, sext_has_pad, &mut eb_pos, leb) as usize
                    } else {
                        let lc = if mll == SEQ_TANS {
                            self.t_ll.decode_sym(&mut st_ll, &mut bra) as usize
                        } else {
                            c_ll as usize
                        };
                        let (b, eb) = ll_base.get(lc).copied().ok_or_else(|| "bad dense ll code".to_string())?;
                        b as usize + read_eb(sext_ptr, sext_len, sext_lim, sext_has_pad, &mut eb_pos, eb as u32) as usize
                    };
                    let ml = if mb != 0xFF {
                        let meb = ((ce >> 20) & 0xF) as u32;
                        mb as usize + read_eb(sext_ptr, sext_len, sext_lim, sext_has_pad, &mut eb_pos, meb) as usize
                    } else {
                        let mc = if mml == SEQ_TANS {
                            self.t_ml.decode_sym(&mut st_ml, &mut brb) as usize
                        } else {
                            c_ml as usize
                        };
                        let (b, eb) = ml_base.get(mc).copied().ok_or_else(|| "bad dense ml code".to_string())?;
                        DENSE_MIN_MATCH as usize + b as usize + read_eb(sext_ptr, sext_len, sext_lim, sext_has_pad, &mut eb_pos, eb as u32) as usize
                    };
                    let oc = of_ctx_of(of_mode, ll as u32, ml as u32);
                    // SAFETY: `oc < n_of` and `st_of < (1 << of_log) <= 1024`.
                    let oe = unsafe { *(*of_fused_p.add(oc)).get_unchecked(st_of) };
                    let o_nb = ((oe >> 40) & 0xFF) as u32;
                    st_of = (oe >> 48) as usize + brb.read_fast(o_nb) as usize;
                    let o_eb = ((oe >> 32) & 0xFF) as u32;
                    let o_base = oe as u32;
                    let off = if o_eb < 0xFE {
                        let extra = if o_eb > 0 {
                            if use_al && o_eb >= 4 {
                                let lo = if mal == SEQ_TANS {
                                    self.t_al.decode_sym(&mut st_al, &mut brb) as u32
                                } else {
                                    c_al as u32
                                };
                                let hi = read_eb(sext_ptr, sext_len, sext_lim, sext_has_pad, &mut eb_pos, o_eb - 4);
                                (hi << 4) | lo
                            } else {
                                read_eb(sext_ptr, sext_len, sext_lim, sext_has_pad, &mut eb_pos, o_eb)
                            }
                        } else {
                            0
                        };
                        let d = o_base.saturating_add(extra).saturating_add(1);
                        r = ring_update(r, d);
                        d as usize
                    } else if o_eb == 0xFF {
                        let d = ring_resolve(o_base as usize, r);
                        r = ring_update(r, d);
                        d as usize
                    } else {
                        return Err("invalid dense offset".to_string());
                    };
                    cmd_ctx = cmd_ctx_of(ll as u32, ml as u32);

                    let rem = end_op - op;
                    if lp + ll > nl || ll > rem || ml > rem - ll || off == 0 || off > op + ll || off > window {
                        return Err("dense sequence out of bounds".to_string());
                    }
                    // SAFETY: bounds checked above, capacity >= end_op + 64, `lits.len() >= nl + 32`.
                    unsafe {
                        let d = out_ptr.add(op);
                        if $inline {
                            let br = br_lit.as_mut().unwrap_unchecked();
                            let mut pb = prev_b;
                            for k in 0..ll {
                                let b = InlineLitDec::decode_one_flat(flat_lit_p, lit_map, lit_log, pb, &mut st_lit, br);
                                *d.add(k) = b;
                                pb = b;
                            }
                        } else {
                            let s = lit_ptr.add(lp);
                            core::ptr::copy_nonoverlapping(s, d, 16);
                            if ll > 16 {
                                let mut k = 16;
                                while k < ll {
                                    core::ptr::copy_nonoverlapping(s.add(k), d.add(k), 16);
                                    k += 16;
                                }
                            }
                        }
                        let dm = d.add(ll);
                        let src = dm.sub(off);
                        if off >= 16 {
                            core::ptr::copy_nonoverlapping(src, dm, 16);
                            if ml > 16 {
                                let mut k = 16;
                                while k < ml {
                                    core::ptr::copy_nonoverlapping(src.add(k), dm.add(k), 16);
                                    k += 16;
                                }
                            }
                        } else if off >= 8 {
                            core::ptr::copy_nonoverlapping(src, dm, 8);
                            if ml > 8 {
                                let mut k = 8;
                                while k < ml {
                                    core::ptr::copy_nonoverlapping(src.add(k), dm.add(k), 8);
                                    k += 8;
                                }
                            }
                        } else {
                            const INC: [usize; 8] = [0, 1, 2, 1, 4, 4, 4, 4];
                            const SUB: [usize; 8] = [8, 8, 8, 7, 8, 9, 10, 11];
                            *dm = *src;
                            if ml > 1 { *dm.add(1) = *src.add(1); }
                            if ml > 2 { *dm.add(2) = *src.add(2); }
                            if ml > 3 { *dm.add(3) = *src.add(3); }
                            if ml > 4 {
                                let m = src.add(INC[off]);
                                core::ptr::copy_nonoverlapping(m, dm.add(4), 4);
                                if ml > 8 {
                                    let m = m.add(8).sub(SUB[off]);
                                    core::ptr::copy_nonoverlapping(m, dm.add(8), 8);
                                    let mut k = 16;
                                    while k < ml {
                                        core::ptr::copy_nonoverlapping(m.add(k - 8), dm.add(k), 8);
                                        k += 8;
                                    }
                                }
                            }
                        }
                        if $inline && ml > 0 {
                            prev_b = *dm.add(ml - 1);
                        }
                    }
                    op += ll + ml;
                    lp += ll;
                }
            };
        }
        if br_lit.is_some() {
            run_loop!(true);
        } else {
            run_loop!(false);
        }
        if !bra.ok() || !brb.ok() {
            return Err("dense sequence bitstream overrun".to_string());
        }
        let rest_lit = nl - lp;
        if op + rest_lit != end_op {
            return Err("dense block length mismatch".to_string());
        }
        // SAFETY: verified above.
        unsafe {
            if let Some(ref mut br) = br_lit {
                let mut pb = prev_b;
                for k in 0..rest_lit {
                    let b = InlineLitDec::decode_one_flat(flat_lit_p, lit_map, lit_log, pb, &mut st_lit, br);
                    *out_ptr.add(op + k) = b;
                    pb = b;
                }
                if !br.ok() {
                    return Err("dense inline lit overrun".to_string());
                }
            } else {
                core::ptr::copy_nonoverlapping(lit_ptr.add(lp), out_ptr.add(op), rest_lit);
            }
            out.set_len(end_op);
        }
        self.reps = r;
        Ok(())
    }
}
