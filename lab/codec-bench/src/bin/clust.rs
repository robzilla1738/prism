//! clust FILE LEVEL: cmd stream split by previous cmd symbol (256 contexts)
//! greedily clustered to K tables per block, and offset codes split by match
//! length (3 contexts). Static entropy + rough table and map cost. Bytes.
use prism_lzx::seq::*;
fn ent(h: &[u64]) -> f64 { let t: u64 = h.iter().sum(); if t == 0 { return 0.0; } h.iter().filter(|&&c| c > 0).map(|&c| c as f64 * (t as f64 / c as f64).log2()).sum() }
fn tcost(h: &[u64]) -> f64 { let n = h.iter().filter(|&&c| c > 0).count(); if n == 0 { 0.0 } else { 16.0 + n as f64 * 4.0 } }
fn cost(h: &[u64]) -> f64 { ent(h) + tcost(h) }
fn cluster(ctxs: Vec<Vec<u64>>, k: usize) -> f64 {
    let mut cl: Vec<Vec<u64>> = ctxs.into_iter().filter(|h| h.iter().any(|&c| c > 0)).collect();
    let n0 = cl.len();
    let mut cs: Vec<f64> = cl.iter().map(|h| cost(h)).collect();
    while cl.len() > k {
        let mut best = (f64::MAX, 0, 0);
        for i in 0..cl.len() { for j in i + 1..cl.len() {
            let m: Vec<u64> = cl[i].iter().zip(&cl[j]).map(|(a, b)| a + b).collect();
            let d = cost(&m) - cs[i] - cs[j];
            if d < best.0 { best = (d, i, j); }
        } }
        let (_, i, j) = best;
        let m: Vec<u64> = cl[i].iter().zip(&cl[j]).map(|(a, b)| a + b).collect();
        cs[i] = cost(&m); cl[i] = m; cl.swap_remove(j); cs.swap_remove(j);
    }
    let map = if k > 1 { n0 as f64 * (k as f64).log2() * 0.6 + 8.0 } else { 0.0 };
    cs.iter().sum::<f64>() + map
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let blocks = prism_lzx::enc::parse_blocks(&data, level);
    let ks = [1usize, 2, 4, 8];
    let mut tc = vec![0f64; ks.len()]; let mut best_c = 0f64;
    let (mut o1, mut o3, mut obest) = (0f64, 0f64, 0f64);
    let mut reps = [1u32, 4, 8];
    let mut pc = 0usize;
    for (_bs, _be, seqs) in &blocks {
        let mut hc = vec![vec![0u64; 256]; 256];
        let mut ho = vec![vec![0u64; 80]; 3];
        for q in seqs {
            if q.ml == 0 { continue; }
            let cs = cmd_sym(q.ll, q.ml) as usize;
            hc[pc][cs] += 1; pc = cs;
            let d = q.dist;
            let oc = if let Some(i) = reps.iter().position(|&r| r == d) {
                let v = reps[i]; for k in (1..=i).rev() { reps[k] = reps[k - 1]; } reps[0] = v; i
            } else { let (c, _, _) = of_code_dist(d); reps = [d, reps[0], reps[1]]; c as usize };
            ho[(q.ml as usize - 3).min(2)][oc] += 1;
        }
        let mut bb = f64::MAX;
        for (i, &k) in ks.iter().enumerate() { let c = cluster(hc.clone(), k); tc[i] += c; bb = bb.min(c); }
        best_c += bb;
        let all: Vec<u64> = (0..80).map(|s| ho[0][s] + ho[1][s] + ho[2][s]).collect();
        let a1 = cost(&all); let a3: f64 = ho.iter().map(|h| cost(h)).sum::<f64>() + 4.0;
        o1 += a1; o3 += a3; obest += a1.min(a3);
    }
    print!("{:24} cmd", a[1].rsplit('/').next().unwrap());
    for (i, &k) in ks.iter().enumerate() { print!(" k{}={:.0}", k, tc[i] / 8.0); }
    println!(" best={:.0} (saves {:.0}) | of 1={:.0} 3ctx={:.0} best={:.0} (saves {:.0})", best_c / 8.0, (tc[0] - best_c) / 8.0, o1 / 8.0, o3 / 8.0, obest / 8.0, (o1 - obest) / 8.0);
}
