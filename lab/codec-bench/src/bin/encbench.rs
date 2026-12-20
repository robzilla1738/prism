//! encbench FILE LEVEL [ITERS]: time compression only.
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let zs = a[2].starts_with('z');
    let level: i32 = a[2].trim_start_matches('z').parse().unwrap();
    let iters: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(5);
    let mut best = f64::MAX;
    let mut n = 0;
    for _ in 0..iters {
        let t = Instant::now();
        let c = if zs { zstd::bulk::compress(&data, level).unwrap() } else { prism_lzx::compress(&data, level) };
        best = best.min(t.elapsed().as_secs_f64());
        n = c.len();
    }
    println!("{} {}{} {} bytes  encode {:.1} MB/s", a[1], if zs { "zstd:" } else { "L" }, level, n, data.len() as f64 / best / 1e6);
}
