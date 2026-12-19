//! seqstat FILE LEVEL: sequence count, literal count and how offsets split.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let blocks = prism_lzx::enc::parse_blocks(&data, level);
    let (mut n, mut lits, mut mls, mut esc_ll, mut esc_ml, mut big) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for (_, _, seqs) in &blocks {
        for s in seqs {
            n += 1;
            lits += s.ll as usize;
            mls += s.ml as usize;
            if s.ll >= 15 { esc_ll += 1; }
            if s.ml >= 18 { esc_ml += 1; }
            if s.ml > 32 || s.ll > 16 { big += 1; }
        }
    }
    println!("{} seqs {}  bytes/seq {:.2}  lits {} ({:.1}%)  avg ml {:.1}  ll-esc {:.1}%  ml-esc {:.1}%  long-copy {:.1}%",
        a[1], n, data.len() as f64 / n as f64, lits, 100.0 * lits as f64 / data.len() as f64, mls as f64 / n as f64,
        100.0 * esc_ll as f64 / n as f64, 100.0 * esc_ml as f64 / n as f64, 100.0 * big as f64 / n as f64);
}
