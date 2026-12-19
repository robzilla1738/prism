//! Estimates of modelling ideas on top of a level-N Prism LZX parse.
use prism_lzx::seq;

fn huff_bits(h: &[u64]) -> f64 {
    if h.iter().filter(|&&c| c > 0).count() <= 1 { return 0.0; }
    let f: Vec<u32> = h.iter().map(|&c| c.min(u32::MAX as u64) as u32).collect();
    let l = prism_lzx::huff::build_lengths(&f, 11);
    h.iter().zip(&l).map(|(&c, &l)| c as f64 * l as f64).sum()
}
fn table_bits(h: &[u64]) -> f64 { // approx serialized table size
    let used = h.iter().filter(|&&c| c > 0).count();
    if used <= 1 { 16.0 } else { (h.iter().rposition(|&c| c > 0).unwrap() as f64 + 1.0) * 4.0 + 16.0 }
}
fn cost(h: &[u64]) -> f64 { huff_bits(h) + table_bits(h) }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let blocks = prism_lzx::parse_blocks(&data, level);
    let mut base_lit = 0f64; let mut sub_lit = 0f64; let mut mix_lit = 0f64;
    let mut ctx_lit = [0f64; 4]; // 2,4,8,16 contexts on prev output byte top bits
    let mut of_plain = 0f64; let mut of_byml = 0f64; let mut of_align = 0f64;
    let mut reps = [1u32, 4, 8];
    let mut total_extra_of = 0f64;
    for (bs, be, seqs) in &blocks {
        let mut hl = vec![0u64; 256];
        let mut hs = vec![0u64; 256];
        let mut hctx: Vec<Vec<Vec<u64>>> = [2usize,4,8,16].iter().map(|&n| vec![vec![0u64;256]; n]).collect();
        let mut hof = vec![0u64; 72];
        let mut hofm = vec![vec![0u64; 72]; 4];
        let mut halign = vec![0u64; 16];
        let mut extra_align_saved = 0f64;
        let mut p = *bs;
        let mut push_lit = |q: usize, rep0: u32, hl: &mut Vec<u64>, hs: &mut Vec<u64>, hctx: &mut Vec<Vec<Vec<u64>>>| {
            let b = data[q];
            hl[b as usize] += 1;
            let m = if q >= rep0 as usize { data[q - rep0 as usize] } else { 0 };
            hs[b.wrapping_sub(m) as usize] += 1;
            let prev = if q > 0 { data[q - 1] } else { 0 };
            for (k, &n) in [2usize,4,8,16].iter().enumerate() {
                let sh = 8 - (n.trailing_zeros());
                hctx[k][(prev >> sh) as usize][b as usize] += 1;
            }
        };
        for s in seqs {
            for q in p..p + s.ll as usize { push_lit(q, reps[0], &mut hl, &mut hs, &mut hctx); }
            p += (s.ll + s.ml) as usize;
            let d = s.dist;
            let mlc = (s.ml.min(6) - 3) as usize; // 3,4,5,6+
            let c = if d == reps[0] { 0 } else if d == reps[1] { reps[1] = reps[0]; reps[0] = d; 1 } else if d == reps[2] { reps[2] = reps[1]; reps[1] = reps[0]; reps[0] = d; 2 } else {
                reps[2] = reps[1]; reps[1] = reps[0]; reps[0] = d;
                let (c, eb, _) = seq::of_code_dist(d);
                total_extra_of += eb as f64;
                if eb >= 4 { halign[(d - 1) as usize & 15] += 1; extra_align_saved += 4.0; }
                c };
            hof[c as usize] += 1;
            hofm[mlc][c as usize] += 1;
        }
        for q in p..*be { push_lit(q, reps[0], &mut hl, &mut hs, &mut hctx); }
        base_lit += cost(&hl);
        sub_lit += cost(&hs);
        mix_lit += cost(&hl).min(cost(&hs));
        for k in 0..4 { ctx_lit[k] += hctx[k].iter().map(|h| cost(h)).sum::<f64>(); }
        of_plain += cost(&hof);
        of_byml += hofm.iter().map(|h| cost(h)).sum::<f64>();
        of_align += cost(&halign) - extra_align_saved;
    }
    let kb = |b: f64| b / 8000.0;
    println!("{} L{}", a[1], level);
    println!("  literals order0 {:8.1} KB | sub-literal vs rep0 {:8.1} | best-of per block {:8.1}", kb(base_lit), kb(sub_lit), kb(mix_lit));
    println!("  literals ctx prev-byte top bits: 2:{:8.1} 4:{:8.1} 8:{:8.1} 16:{:8.1}", kb(ctx_lit[0]), kb(ctx_lit[1]), kb(ctx_lit[2]), kb(ctx_lit[3]));
    println!("  offset codes {:8.1} KB | by ml class {:8.1} | aligned low-4 change {:+8.1} (of {:.1} KB extra)", kb(of_plain), kb(of_byml), kb(of_align), kb(total_extra_of));
}
