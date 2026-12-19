//! Where do the bits go? Parses a file with Prism LZX and reports the cost of
//! each stream under Huffman (what the format uses) and under ideal adaptive
//! / static entropy, plus literal context-model estimates.
use prism_lzx::seq;

fn ent(h: &[u64]) -> f64 {
    let t: u64 = h.iter().sum();
    if t == 0 {
        return 0.0;
    }
    h.iter().filter(|&&c| c > 0).map(|&c| c as f64 * (t as f64 / c as f64).log2()).sum()
}
fn huff_bits(h: &[u64]) -> f64 {
    let f: Vec<u32> = h.iter().map(|&c| c.min(u32::MAX as u64) as u32).collect();
    let l = prism_lzx::huff::build_lengths(&f, 11);
    h.iter().zip(&l).map(|(&c, &l)| c as f64 * l as f64).sum()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let blocks = prism_lzx::parse_blocks(&data, level);
    let (mut lit_h, mut lit_e, mut ll_h, mut ll_e, mut ml_h, mut ml_e, mut of_h, mut of_e, mut extra) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    let mut o1lit = 0f64; // order-1 on previous literal in the literal stream, 16 ctx buckets (top 4 bits)
    let mut o1out = 0f64; // order-1 on previous output byte, top 4 bits
    let mut o1out6 = 0f64; // previous output byte, 64 buckets (top 6 bits)
    let mut o2ctx = 0f64; // brotli-like UTF8/LSB6 contexts, 64 ctx on prev output byte
    let mut nlit = 0usize;
    let mut nseq = 0usize;
    let mut reps = [1u32, 4, 8];
    for (bs, be, seqs) in &blocks {
        let mut lits = Vec::new();
        let mut prev_out = Vec::new(); // previous output byte for each literal
        let mut p = *bs;
        let (mut hll, mut hml, mut hof) = (vec![0u64; 64], vec![0u64; 72], vec![0u64; 72]);
        for s in seqs {
            for q in p..p + s.ll as usize {
                lits.push(data[q]);
                prev_out.push(if q > 0 { data[q - 1] } else { 0 });
            }
            p += (s.ll + s.ml) as usize;
            let (c, eb, _) = seq::ll_code(s.ll);
            hll[c as usize] += 1;
            extra += eb as f64;
            let (c, eb, _) = seq::ml_code(s.ml);
            hml[c as usize] += 1;
            extra += eb as f64;
            let d = s.dist;
            let c = if d == reps[0] { 0 } else if d == reps[1] { reps[1] = reps[0]; reps[0] = d; 1 } else if d == reps[2] { reps[2] = reps[1]; reps[1] = reps[0]; reps[0] = d; 2 } else {
                reps[2] = reps[1]; reps[1] = reps[0]; reps[0] = d;
                let (c, eb, _) = seq::of_code_dist(d); extra += eb as f64; c };
            hof[c as usize] += 1;
        }
        for q in p..*be {
            lits.push(data[q]);
            prev_out.push(if q > 0 { data[q - 1] } else { 0 });
        }
        let mut hl = vec![0u64; 256];
        for &b in &lits { hl[b as usize] += 1; }
        lit_h += huff_bits(&hl); lit_e += ent(&hl);
        ll_h += huff_bits(&hll); ll_e += ent(&hll);
        ml_h += huff_bits(&hml); ml_e += ent(&hml);
        of_h += huff_bits(&hof); of_e += ent(&hof);
        let mut c1 = vec![vec![0u64; 256]; 16];
        let mut c2 = vec![vec![0u64; 256]; 16];
        let mut c3 = vec![vec![0u64; 256]; 64];
        for i in 0..lits.len() {
            let pl = if i > 0 { lits[i - 1] } else { 0 };
            c1[(pl >> 4) as usize][lits[i] as usize] += 1;
            c2[(prev_out[i] >> 4) as usize][lits[i] as usize] += 1;
            c3[(prev_out[i] >> 2) as usize][lits[i] as usize] += 1;
        }
        // per-context static huffman cost + ~64 bytes table each (rough)
        let cost = |cs: &Vec<Vec<u64>>| -> f64 { cs.iter().map(|h| if h.iter().sum::<u64>() > 0 { huff_bits(h) + 64.0 * 8.0 } else { 0.0 }).sum() };
        o1lit += cost(&c1); o1out += cost(&c2); o1out6 += cost(&c3);
        let _ = &mut o2ctx;
        nlit += lits.len(); nseq += seqs.len();
    }
    let kb = |b: f64| b / 8.0 / 1000.0;
    println!("{} level {} : {} literals, {} sequences", a[1], level, nlit, nseq);
    println!("literals  huff {:9.1} KB  shannon {:9.1} KB", kb(lit_h), kb(lit_e));
    println!("lit o1(lit-stream,16)  {:9.1} KB   o1(output,16) {:9.1} KB   o1(output,64) {:9.1} KB  (incl. table guess)", kb(o1lit), kb(o1out), kb(o1out6));
    println!("ll        huff {:9.1} KB  shannon {:9.1} KB", kb(ll_h), kb(ll_e));
    println!("ml        huff {:9.1} KB  shannon {:9.1} KB", kb(ml_h), kb(ml_e));
    println!("of        huff {:9.1} KB  shannon {:9.1} KB", kb(of_h), kb(of_e));
    println!("extra bits     {:9.1} KB", kb(extra));
}
