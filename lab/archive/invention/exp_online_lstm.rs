#![forbid(unsafe_code)]
//! Quick Cycle 4 diagnostic (#290): How many bytes does a clean-room ZERO-PRETRAINED
//! online byte-level GRU/LSTM (pure safe Rust, deterministic f32, initialized symmetrically
//! from a tiny LCG seed) save on 16 KiB dev_all4_10fam files — standalone AND blended with
//! order-1..4? (Tests whether online neural sequence modeling explains the PAQ8PX/cmix gap!)

use std::env;
use std::fs;
use std::time::Instant;

// Deterministic xorshift32
struct Rng(u32);
impl Rng {
    fn next_f32(&mut self, scale: f32) -> f32 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        self.0 = x;
        ((x as f64 / u32::MAX as f64) as f32 * 2.0 - 1.0) * scale
    }
}

#[inline(always)] fn sig(x: f32) -> f32 { 1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp()) }

/// Online Byte-Level GRU with input embedding + factorized Adam/SGD update at EVERY byte!
/// Uses full 256-way softmax (V=256) trained online via cross-entropy gradient!
fn run_online_gru(data: &[u8], hdim: usize, lr: f32, use_bptt: bool) -> (f64, f64, f64) {
    let v = 256usize;
    let mut rng = Rng(0xC0DEC4);
    let sc = (1.0 / (hdim as f32).sqrt()) * 0.5;
    // Embedding for prev byte: V x H
    let mut emb = vec![0.0f32; v * hdim];
    for w in &mut emb { *w = rng.next_f32(sc); }
    // GRU weights: z, r, c gates: (h_prev -> H) each
    let mut wz = vec![0.0f32; hdim * hdim];
    let mut wr = vec![0.0f32; hdim * hdim];
    let mut wc = vec![0.0f32; hdim * hdim];
    for w in wz.iter_mut().chain(wr.iter_mut()).chain(wc.iter_mut()) { *w = rng.next_f32(sc); }
    let mut bz = vec![0.0f32; hdim];
    let mut br = vec![0.0f32; hdim];
    let mut bc = vec![0.0f32; hdim];
    // Output: H -> V + unigram bias bv[V]
    let mut wo = vec![0.0f32; hdim * v];
    for w in &mut wo { *w = rng.next_f32(sc * 0.25); }
    let mut bo = vec![0.0f32; v];
    // Also a simple online byte o1 count table for instant hybrid blend check!
    let mut o1 = vec![0u32; 256 * 256];
    let mut o1_tot = vec![0u32; 256];

    let mut h = vec![0.0f32; hdim];
    let mut h_prev = vec![0.0f32; hdim];
    let mut h_prev2 = vec![0.0f32; hdim];
    let mut x_in = vec![0.0f32; hdim];
    let mut z = vec![0.0f32; hdim];
    let mut r = vec![0.0f32; hdim];
    let mut rh = vec![0.0f32; hdim];
    let mut c = vec![0.0f32; hdim];
    let mut logits = vec![0.0f32; v];
    let mut probs = vec![0.0f32; v];
    let mut dh = vec![0.0f32; hdim];
    let mut dz = vec![0.0f32; hdim];
    let mut dr = vec![0.0f32; hdim];
    let mut dc = vec![0.0f32; hdim];
    let mut d_rh = vec![0.0f32; hdim];
    // Also RMSprop accumulator for wo/bo/emb/gates (huge convergence speed on 16 KiB!)
    let mut bo_sq = vec![1e-4f32; v];
    let mut g_emb_sq = vec![1e-4f32; v * hdim];
    let mut prev_b = 0usize;
    let mut prev_z = vec![0.0f32; hdim];
    let mut prev_r = vec![0.0f32; hdim];
    let mut prev_c = vec![0.0f32; hdim];
    let mut prev_x = vec![0.0f32; hdim];
    let mut prev_rh = vec![0.0f32; hdim];
    let mut prev_pb = 0usize;
    let mut has_prev = false;

    let mut bits_nn = 0.0f64;
    let mut bits_blend = 0.0f64;
    let t0 = Instant::now();
    for &tb_u8 in data {
        let tb = tb_u8 as usize;
        // Forward
        let e_off = prev_b * hdim;
        for j in 0..hdim { x_in[j] = emb[e_off + j]; }
        for j in 0..hdim {
            let mut sz = bz[j] + x_in[j];
            let mut sr = br[j] + x_in[j];
            let ro = j * hdim;
            for k in 0..hdim {
                let hp = h[k];
                sz += wz[ro + k] * hp;
                sr += wr[ro + k] * hp;
            }
            z[j] = sig(sz);
            r[j] = sig(sr);
            rh[j] = r[j] * h[j];
        }
        h_prev.copy_from_slice(&h);
        for j in 0..hdim {
            let mut sc_v = bc[j] + x_in[j];
            let ro = j * hdim;
            for k in 0..hdim { sc_v += wc[ro + k] * rh[k]; }
            c[j] = sc_v.tanh();
            h[j] = (1.0 - z[j]) * h_prev[j] + z[j] * c[j];
        }
        let mut mx = f32::NEG_INFINITY;
        for o in 0..v {
            let mut s = bo[o];
            let ro = o * hdim;
            for j in 0..hdim { s += wo[ro + j] * h[j]; }
            logits[o] = s;
            if s > mx { mx = s; }
        }
        let mut sum_e = 0.0f32;
        for o in 0..v {
            let e = (logits[o] - mx).exp();
            probs[o] = e;
            sum_e += e;
        }
        let inv = 1.0 / sum_e;
        for o in 0..v { probs[o] *= inv; }
        let p_nn = (probs[tb] as f64).max(1e-7);
        bits_nn += -p_nn.log2();

        // Simple blend w/ online Laplace o1 just for reference
        let c1 = o1[prev_b * 256 + tb] as f64;
        let t1 = o1_tot[prev_b] as f64;
        let p_o1 = (c1 + 0.15) / (t1 + 38.4);
        bits_blend += -(0.65 * p_nn + 0.35 * p_o1).max(1e-7).log2();
        o1[prev_b * 256 + tb] += 1;
        o1_tot[prev_b] += 1;

        // Backward (dL/dlogits = probs - one_hot(tb))
        dh.fill(0.0);
        for o in 0..v {
            let g = probs[o] - if o == tb { 1.0 } else { 0.0 };
            let ro = o * hdim;
            bo_sq[o] = 0.99 * bo_sq[o] + 0.01 * g * g;
            let lr_bo = (lr * 2.0) / (bo_sq[o].sqrt() + 0.01);
            bo[o] -= lr_bo * g;
            for j in 0..hdim {
                dh[j] += wo[ro + j] * g;
                wo[ro + j] -= lr * g * h[j];
            }
        }
        // Clip gradient
        let mut gnorm = 0.0f32;
        for &g in &dh { gnorm += g * g; }
        if gnorm > 9.0 { let s = 3.0 / gnorm.sqrt(); for g in &mut dh { *g *= s; } }

        // 1-step backprop into GRU
        let mut dh_prev = vec![0.0f32; hdim];
        d_rh.fill(0.0);
        for j in 0..hdim {
            dz[j] = dh[j] * (c[j] - h_prev[j]) * z[j] * (1.0 - z[j]);
            dc[j] = dh[j] * z[j] * (1.0 - c[j] * c[j]);
            dh_prev[j] += dh[j] * (1.0 - z[j]);
            bz[j] -= lr * dz[j];
            bc[j] -= lr * dc[j];
            let ro = j * hdim;
            for k in 0..hdim {
                dh_prev[k] += wz[ro + j.min(0) + k] * dz[j];
                d_rh[k] += wc[ro + k] * dc[j];
                wz[ro + k] -= lr * dz[j] * h_prev[k];
                wc[ro + k] -= lr * dc[j] * rh[k];
            }
        }
        for j in 0..hdim {
            dr[j] = d_rh[j] * h_prev[j] * r[j] * (1.0 - r[j]);
            dh_prev[j] += d_rh[j] * r[j];
            br[j] -= lr * dr[j];
            let ro = j * hdim;
            for k in 0..hdim {
                dh_prev[k] += wr[ro + k] * dr[j];
                wr[ro + k] -= lr * dr[j] * h_prev[k];
            }
            let gx = dz[j] + dr[j] + dc[j];
            let ei = e_off + j;
            g_emb_sq[ei] = 0.99 * g_emb_sq[ei] + 0.01 * gx * gx;
            emb[ei] -= (lr * 2.0) * gx / (g_emb_sq[ei].sqrt() + 0.01);
        }
        // Optional 2nd-step BPTT (cheap!)
        if use_bptt && has_prev {
            let mut d_prh = vec![0.0f32; hdim];
            for j in 0..hdim {
                let dzz = dh_prev[j] * (prev_c[j] - h_prev2[j]) * prev_z[j] * (1.0 - prev_z[j]);
                let dcc = dh_prev[j] * prev_z[j] * (1.0 - prev_c[j] * prev_c[j]);
                let ro = j * hdim;
                for k in 0..hdim {
                    d_prh[k] += wc[ro + k] * dcc;
                    wz[ro + k] -= lr * 0.5 * dzz * h_prev2[k];
                    wc[ro + k] -= lr * 0.5 * dcc * prev_rh[k];
                }
                let gxx = dzz + dcc;
                emb[prev_pb * hdim + j] -= lr * 0.5 * gxx;
            }
            for j in 0..hdim {
                let drr = d_prh[j] * h_prev2[j] * prev_r[j] * (1.0 - prev_r[j]);
                let ro = j * hdim;
                for k in 0..hdim { wr[ro + k] -= lr * 0.5 * drr * h_prev2[k]; }
                emb[prev_pb * hdim + j] -= lr * 0.5 * drr;
            }
        }
        h_prev2.copy_from_slice(&h_prev);
        prev_z.copy_from_slice(&z);
        prev_r.copy_from_slice(&r);
        prev_c.copy_from_slice(&c);
        prev_x.copy_from_slice(&x_in);
        prev_rh.copy_from_slice(&rh);
        prev_pb = prev_b;
        has_prev = true;
        prev_b = tb;
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (bits_nn / 8.0, bits_blend / 8.0, ms)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let hdim: usize = args[1].parse().unwrap();
    let lr: f32 = args[2].parse().unwrap();
    let bptt = args[3] == "1";
    for fp in &args[4..] {
        let d = fs::read(fp).unwrap();
        let (bn, bb, ms) = run_online_gru(&d, hdim, lr, bptt);
        let nm = fp.rsplit('/').next().unwrap_or(fp);
        println!("{:20} H={} lr={} bptt={} | GRU={:7.1} B | GRU+o1={:7.1} B | {:6.1} ms", nm, hdim, lr, bptt as u8, bn, bb, ms);
    }
}
