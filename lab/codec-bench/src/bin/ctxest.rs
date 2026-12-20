//! ctxest FILE LEVEL: static per-block cost of the cmd and offset-code streams
//! when split by a context drawn from the previous sequence, with a rough
//! table cost (4.5 bits per used symbol per context). Bytes.
use prism_lzx::seq::*;
fn ent(h: &[u64]) -> f64 { let t: u64 = h.iter().sum(); h.iter().filter(|&&c| c > 0).map(|&c| c as f64 * (t as f64 / c as f64).log2()).sum() }
fn tcost(h: &[u64]) -> f64 { h.iter().filter(|&&c| c > 0).count() as f64 * 4.5 }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let blocks = prism_lzx::enc::parse_blocks(&data, level);
    // context functions of (prev cmd sym, prev ofc, cur ml class for offsets)
    let cmd_ctx: Vec<(&str, usize, Box<dyn Fn(usize, usize) -> usize>)> = vec![
        ("none", 1, Box::new(|_c, _o| 0)),
        ("prev_ll0", 2, Box::new(|c, _o| (c / 16 == 0) as usize)),
        ("prev_mlcls", 16, Box::new(|c, _o| c % 16)),
        ("prev_llcls", 16, Box::new(|c, _o| c / 16)),
        ("prev_full", 256, Box::new(|c, _o| c)),
        ("prev_ll0_ml4", 8, Box::new(|c, _o| ((c / 16 == 0) as usize) * 4 + [0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3][c % 16])),
        ("prev_isrep", 2, Box::new(|_c, o| (o < 3) as usize)),
        ("rep_ll0", 4, Box::new(|c, o| (o < 3) as usize * 2 + (c / 16 == 0) as usize)),
    ];
    let of_ctx: Vec<(&str, usize, Box<dyn Fn(usize, usize) -> usize>)> = vec![
        ("none", 1, Box::new(|_m, _l| 0)),
        ("ml3", 3, Box::new(|m, _l| m.min(2))),
        ("ml4b", 4, Box::new(|m, _l| [0,1,2,3,3,3,3,3,3,3,3,3,3,3,3,3][m])),
        ("ll0", 2, Box::new(|_m, l| (l == 0) as usize)),
        ("ml16", 16, Box::new(|m, _l| m)),
    ];
    let mut tot_c = vec![0f64; cmd_ctx.len()];
    let mut tot_o = vec![0f64; of_ctx.len()];
    let mut reps = [1u32, 4, 8];
    let (mut pc, mut po) = (0usize, 5usize);
    for (_bs, _be, seqs) in &blocks {
        let mut hc: Vec<Vec<u64>> = cmd_ctx.iter().map(|x| vec![0; x.1 * 256]).collect();
        let mut ho: Vec<Vec<u64>> = of_ctx.iter().map(|x| vec![0; x.1 * 80]).collect();
        for q in seqs {
            if q.ml == 0 { continue; }
            let cs = cmd_sym(q.ll, q.ml) as usize;
            for (k, x) in cmd_ctx.iter().enumerate() { hc[k][x.2(pc, po) * 256 + cs] += 1; }
            let d = q.dist;
            let oc = if let Some(i) = reps.iter().position(|&r| r == d) {
                let v = reps[i]; for k in (1..=i).rev() { reps[k] = reps[k - 1]; } reps[0] = v; i
            } else { let (c, _, _) = of_code_dist(d); reps = [d, reps[0], reps[1]]; c as usize };
            let mc = ml_class(q.ml) as usize;
            for (k, x) in of_ctx.iter().enumerate() { ho[k][x.2(mc, q.ll as usize) * 80 + oc] += 1; }
            pc = cs; po = oc;
        }
        for (k, x) in cmd_ctx.iter().enumerate() { for c in 0..x.1 { let h = &hc[k][c * 256..(c + 1) * 256]; tot_c[k] += ent(h) + tcost(h); } }
        for (k, x) in of_ctx.iter().enumerate() { for c in 0..x.1 { let h = &ho[k][c * 80..(c + 1) * 80]; tot_o[k] += ent(h) + tcost(h); } }
    }
    print!("{:10} cmd:", a[1].rsplit('/').next().unwrap());
    for (k, x) in cmd_ctx.iter().enumerate() { print!(" {}={:.0}", x.0, tot_c[k] / 8.0); }
    print!("\n{:10} of: ", "");
    for (k, x) in of_ctx.iter().enumerate() { print!(" {}={:.0}", x.0, tot_o[k] / 8.0); }
    println!();
}
