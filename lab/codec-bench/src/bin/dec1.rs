//! dec1 FILE.pzs|FILE.zst [ITERS]: decode ITERS times (default 1, for
//! profiling) and print the best speed.
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let c = std::fs::read(&a[1]).unwrap();
    let iters: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let zs = a[1].ends_with(".zst");
    let mut best = f64::MAX;
    let mut n = 0;
    for _ in 0..iters {
        let t = Instant::now();
        n = if zs { zstd::bulk::decompress(&c, 1 << 30).unwrap().len() } else { prism_lzx::decompress(&c).unwrap().len() };
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{} {} bytes decode {:.1} MB/s", a[1], n, n as f64 / best / 1e6);
}
