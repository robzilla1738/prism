//! ofgran FILE LEVEL: cost of new offsets and long match lengths if their
//! codes split each power of two into 2, 4 or 8 buckets (Shannon bits of the
//! codes per 1 MiB of input, plus a rough table cost, plus the raw extra bits).
fn ent(h: &std::collections::HashMap<u32, u64>) -> f64 {
    let t: u64 = h.values().sum();
    h.values().map(|&c| c as f64 * (t as f64 / c as f64).log2()).sum::<f64>() + h.len() as f64 * 5.0
}
fn code(v: u32, sub: u32) -> (u32, u32) {
    // v >= 1; values below 2*sub are direct
    if v < 2 * sub { return (v, 0); }
    let lg = 31 - v.leading_zeros();
    let sb = sub.trailing_zeros();
    let eb = lg - sb;
    let hi = (v >> eb) & (sub - 1);
    (2 * sub + (lg - sb - 1) * sub + hi, eb)
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let blocks = prism_lzx::enc::parse_blocks(&data, level);
    for sub in [2u32, 4, 8, 16] {
        let (mut ob, mut mb) = (0f64, 0f64);
        let mut ho = std::collections::HashMap::new();
        let mut hm = std::collections::HashMap::new();
        let mut span = 0usize;
        let mut reps = [1u32, 4, 8];
        for (bs, be, seqs) in &blocks {
            for s in seqs {
                let d = s.dist;
                if d == reps[0] {
                } else if d == reps[1] { reps[1] = reps[0]; reps[0] = d; } else if d == reps[2] { reps[2] = reps[1]; reps[1] = reps[0]; reps[0] = d; } else {
                    reps[2] = reps[1]; reps[1] = reps[0]; reps[0] = d;
                    let (c, eb) = code(d, sub);
                    *ho.entry(c).or_insert(0u64) += 1;
                    ob += eb as f64;
                }
                if s.ml >= 29 {
                    let (c, eb) = code(s.ml - 28, sub);
                    *hm.entry(c).or_insert(0u64) += 1;
                    mb += eb as f64;
                }
            }
            span += be - bs;
            if span >= 1 << 20 {
                ob += ent(&ho); mb += ent(&hm); ho.clear(); hm.clear(); span = 0;
            }
        }
        ob += ent(&ho); mb += ent(&hm);
        println!("{} per octave: offsets {:.1} KB, long lengths {:.1} KB", sub, ob / 8000.0, mb / 8000.0);
    }
}
