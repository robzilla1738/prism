//! decbench FILE LEVEL [ITERS]: compress once, then time repeated decodes.
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let iters: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(20);
    let c = prism_lzx::compress(&data, level);
    let mut best = f64::MAX;
    for _ in 0..iters {
        let t = Instant::now();
        let d = prism_lzx::decompress(&c).unwrap();
        best = best.min(t.elapsed().as_secs_f64());
        assert_eq!(d.len(), data.len());
    }
    assert!(prism_lzx::decompress(&c).unwrap() == data);
    println!("{} L{} {} bytes  decode {:.1} MB/s", a[1], level, c.len(), data.len() as f64 / best / 1e6);
}
