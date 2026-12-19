//! zencbench FILE LEVEL [ITERS]: time zstd compression only (fresh context
//! each call, as prism_lzx::compress does).
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let iters: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(5);
    let mut best = f64::MAX;
    let mut n = 0;
    for _ in 0..iters {
        let t = Instant::now();
        let c = zstd::bulk::compress(&data, level).unwrap();
        best = best.min(t.elapsed().as_secs_f64());
        n = c.len();
    }
    println!("{} zstd:{} {} bytes  encode {:.1} MB/s", a[1], level, n, data.len() as f64 / best / 1e6);
}
