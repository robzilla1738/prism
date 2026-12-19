//! offhist FILE LEVEL: histogram of match offsets and lengths.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let edges = [8usize, 16, 32, 64, 4096, 1 << 18, 1 << 20, usize::MAX];
    let mut h = [0usize; 8];
    let (mut n, mut ml, mut ll) = (0usize, 0usize, 0usize);
    let mut rep0 = 0usize;
    let mut reps = 0usize;
    for (_, _, seqs) in prism_lzx::parse_blocks(&data, level) {
        for s in seqs {
            let d = s.dist as usize;
            if d == rep0 { reps += 1; }
            rep0 = d;
            n += 1; ml += s.ml as usize; ll += s.ll as usize;
            let i = edges.iter().position(|&e| d < e).unwrap();
            h[i] += 1;
        }
    }
    println!("seqs {} avg ml {:.1} avg ll {:.1} rep0-repeats {:.1}%", n, ml as f64 / n as f64, ll as f64 / n as f64, reps as f64 * 100.0 / n as f64);
    let names = ["<8", "8-15", "16-31", "32-63", "64-4K", "4K-256K", "256K-1M", ">=1M"];
    for i in 0..8 { println!("{:>8} {:5.1}%", names[i], h[i] as f64 * 100.0 / n as f64); }
}
