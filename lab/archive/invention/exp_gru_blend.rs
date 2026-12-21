#![forbid(unsafe_code)]
//! Quick Cycle 4 probe: Does an online zero-pretrained H=48 Byte-GRU actually beat/improve
//! a strong byte-level order-0..4 PPMC baseline when log-linearly blended?
use std::collections::HashMap;
use std::env;
use std::fs;
struct Rng(u32);
impl Rng { fn f(&mut self, s: f32) -> f32 { let mut x = self.0; x ^= x<<13; x ^= x>>17; x ^= x<<5; self.0 = x; ((x as f64 / u32::MAX as f64) as f32 * 2.0 - 1.0) * s } }
#[inline(always)] fn sig(x: f32) -> f32 { 1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp()) }

fn eval_file(data: &[u8], h: usize, lr: f32) -> (f64, f64, f64, f64) {
    let v = 256usize;
    let mut rng = Rng(0xC4B1E);
    let sc = (1.0 / (h as f32).sqrt()) * 0.5;
    let mut emb = vec![0.0f32; v * h]; for w in &mut emb { *w = rng.f(sc); }
    let mut wz = vec![0.0f32; h * h]; let mut wr = vec![0.0f32; h * h]; let mut wc = vec![0.0f32; h * h];
    for w in wz.iter_mut().chain(wr.iter_mut()).chain(wc.iter_mut()) { *w = rng.f(sc); }
    let mut bz = vec![0.0f32; h]; let mut br = vec![0.0f32; h]; let mut bc = vec![0.0f32; h];
    let mut wo = vec![0.0f32; h * v]; for w in &mut wo { *w = rng.f(sc * 0.25); }
    let mut bo = vec![0.0f32; v];
    let mut bo_sq = vec![1e-4f32; v]; let mut emb_sq = vec![1e-4f32; v * h];
    let mut st = vec![0.0f32; h]; let mut sp = vec![0.0f32; h];
    let mut x = vec![0.0f32; h]; let mut z = vec![0.0f32; h]; let mut r = vec![0.0f32; h];
    let mut rh = vec![0.0f32; h]; let mut c = vec![0.0f32; h];
    let mut logits = vec![0.0f32; v]; let mut probs = vec![0.0f32; v];
    let mut dh = vec![0.0f32; h]; let mut drh = vec![0.0f32; h];
    let mut dhp = vec![0.0f32; h]; let mut prev_b = 0usize;
    // PPMC orders 0..=4
    let mut tbls: [HashMap<u64, HashMap<u8, u32>>; 5] = Default::default();
    let (mut b_nn, mut b_ppm, mut b_lin, mut b_log) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (i, &tb_u8) in data.iter().enumerate() {
        let tb = tb_u8 as usize;
        // GRU forward
        let eo = prev_b * h;
        for j in 0..h { x[j] = emb[eo + j]; }
        for j in 0..h {
            let mut sz = bz[j] + x[j]; let mut sr = br[j] + x[j]; let ro = j * h;
            for k in 0..h { sz += wz[ro+k]*st[k]; sr += wr[ro+k]*st[k]; }
            z[j] = sig(sz); r[j] = sig(sr); rh[j] = r[j]*st[k_dummy(st.len(), j)];
        }
        sp.copy_from_slice(&st);
        for j in 0..h {
            let mut scv = bc[j] + x[j]; let ro = j * h;
            for k in 0..h { scv += wc[ro+k]*rh[k]; }
            c[j] = scv.tanh(); st[j] = (1.0 - z[j])*sp[j] + z[j]*c[j];
        }
        let mut mx = f32::NEG_INFINITY;
        for o in 0..v { let mut s = bo[o]; let ro = o*h; for j in 0..h { s += wo[ro+j]*st[j]; } logits[o] = s; if s > mx { mx = s; } }
        let mut se = 0.0f32; for o in 0..v { let e = (logits[o]-mx).exp(); probs[o] = e; se += e; }
        let inv = 1.0/se; for o in 0..v { probs[o] *= inv; }
        // PPMC full 256-way distro
        let mut p_ppm = [0.0f64; 256];
        let mut excl = [false; 256]; let mut n_excl = 0usize; let mut pe = 1.0f64;
        for ord in (0..=4).rev() {
            if i < ord { continue; }
            let mut key = 0u64; for k in (i-ord)..i { key = (key<<8)|data[k] as u64; }
            if let Some(m) = tbls[ord].get(&key) {
                let mut d = 0u32; let mut tot = 0u32;
                for (&sy, &cn) in m { if !excl[sy as usize] { d += 1; tot += cn; } }
                if d == 0 { continue; }
                let den = (tot + d) as f64;
                for (&sy, &cn) in m { if !excl[sy as usize] { p_ppm[sy as usize] += pe * (cn as f64 / den); excl[sy as usize] = true; n_excl += 1; } }
                pe *= d as f64 / den;
            }
        }
        let rem = pe / (256 - n_excl).max(1) as f64;
        for o in 0..256 { if !excl[o] { p_ppm[o] += rem; } }
        let p_n = (probs[tb] as f64).max(1e-7);
        let p_p = p_ppm[tb].max(1e-7);
        b_nn += -p_n.log2(); b_ppm += -p_p.log2();
        b_lin += -(0.28 * p_n + 0.72 * p_p).max(1e-7).log2();
        // Normalized log-linear (0.30 GRU + 0.70 PPMC)!
        let mut lz = 0.0f64; let mut lt = 0.0f64;
        for o in 0..256 { let q = (probs[o] as f64).max(1e-7).powf(0.30) * p_ppm[o].max(1e-7).powf(0.70); lz += q; if o == tb { lt = q; } }
        b_log += -(lt / lz).max(1e-7).log2();
        // Update PPMC
        for ord in 0..=4 { if i >= ord { let mut key = 0u64; for k in (i-ord)..i { key = (key<<8)|data[k] as u64; } *tbls[ord].entry(key).or_default().entry(tb_u8).or_insert(0) += 1; } }
        // GRU 1-step backward
        dh.fill(0.0);
        for o in 0..v {
            let g = probs[o] - if o == tb { 1.0 } else { 0.0 };
            bo_sq[o] = 0.99*bo_sq[o] + 0.01*g*g; bo[o] -= (lr*2.0)*g/(bo_sq[o].sqrt()+0.01);
            let ro = o*h; for j in 0..h { dh[j] += wo[ro+j]*g; wo[ro+j] -= lr*g*st[j]; }
        }
        let gn: f32 = dh.iter().map(|v| v*v).sum(); if gn > 9.0 { let s = 3.0/gn.sqrt(); for v in &mut dh { *v *= s; } }
        dhp.fill(0.0); drh.fill(0.0);
        for j in 0..h {
            let dz = dh[j]*(c[j]-sp[j])*z[j]*(1.0-z[j]);
            let dc = dh[j]*z[j]*(1.0-c[j]*c[j]);
            bz[j] -= lr*dz; bc[j] -= lr*dc; let ro = j*h;
            for k in 0..h { drh[k] += wc[ro+k]*dc; wz[ro+k] -= lr*dz*sp[k]; wc[ro+k] -= lr*dc*rh[k]; }
            let gx = dz + dc; let ei = eo+j; emb_sq[ei] = 0.99*emb_sq[ei]+0.01*gx*gx; emb[ei] -= (lr*2.0)*gx/(emb_sq[ei].sqrt()+0.01);
        }
        for j in 0..h {
            let dr = drh[j]*sp[j]*r[j]*(1.0-r[j]); br[j] -= lr*dr; let ro = j*h;
            for k in 0..h { wr[ro+k] -= lr*dr*sp[k]; }
            let ei = eo+j; emb_sq[ei] = 0.99*emb_sq[ei]+0.01*dr*dr; emb[ei] -= (lr*2.0)*dr/(emb_sq[ei].sqrt()+0.01);
        }
        prev_b = tb;
    }
    (b_nn/8.0, b_ppm/8.0, b_lin/8.0, b_log/8.0)
}
#[inline(always)] fn k_dummy(_n: usize, j: usize) -> usize { j }
fn main() {
    for fp in env::args().skip(1) {
        let d = fs::read(&fp).unwrap();
        let (bn, bp, bl, blo) = eval_file(&d, 48, 0.04);
        let nm = fp.rsplit('/').next().unwrap_or(&fp);
        println!("{:20} GRU={:6.1} | PPMC4={:6.1} | lin={:6.1} ({:+.1}) | log={:6.1} ({:+.1})", nm, bn, bp, bl, bl-bp, blo, blo-bp);
    }
}
