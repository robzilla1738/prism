//! nearsim FILE LEVEL: offset bits with and without rep0/rep1 +-1..3 codes
//! (same parse; Shannon bits per 1 MiB plus raw extra bits).
use std::collections::HashMap;
fn ent(h: &HashMap<u32, u64>) -> f64 {
    let t: u64 = h.values().sum();
    h.values().map(|&c| c as f64 * (t as f64 / c as f64).log2()).sum::<f64>() + h.len() as f64 * 5.0
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let blocks = prism_lzx::enc::parse_blocks(&data, level);
    for near in [false, true] {
        let mut bits = 0f64;
        let mut h = HashMap::new();
        let mut span = 0;
        let mut reps = [1u32, 4, 8];
        let mut hits = 0;
        for (bs, be, seqs) in &blocks {
            for s in seqs {
                let d = s.dist;
                let c;
                if let Some(i) = reps.iter().position(|&r| r == d) {
                    c = i as u32;
                    let v = reps[i];
                    for k in (1..=i).rev() { reps[k] = reps[k - 1]; }
                    reps[0] = v;
                } else {
                    let mut nc = None;
                    if near {
                        'f: for r in 0..2 {
                            for (k, dl) in [-3i64, -2, -1, 1, 2, 3].iter().enumerate() {
                                if reps[r] as i64 + dl == d as i64 { nc = Some(60 + r as u32 * 6 + k as u32); break 'f; }
                            }
                        }
                    }
                    if let Some(x) = nc { c = x; hits += 1; } else {
                        let (x, eb, _) = prism_lzx::seq::of_code_dist(d);
                        c = x;
                        bits += eb as f64;
                    }
                    reps = [d, reps[0], reps[1]];
                }
                *h.entry(c).or_insert(0u64) += 1;
            }
            span += be - bs;
            if span >= 1 << 20 { bits += ent(&h); h.clear(); span = 0; }
        }
        bits += ent(&h);
        println!("{} near={} offsets {:.1} KB ({} near hits)", a[1], near, bits / 8000.0, hits);
    }
}
