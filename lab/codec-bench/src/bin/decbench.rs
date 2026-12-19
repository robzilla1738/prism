//! decbench FILE LEVEL [ITERS]: compress once, then time repeated decodes.
//! LEVEL zN times zstd at level N instead.
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let zs = a[2].starts_with('z');
    let level: i32 = a[2].trim_start_matches('z').parse().unwrap();
    let iters: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(20);
    let c = if zs { zstd::bulk::compress(&data, level).unwrap() } else { prism_lzx::compress(&data, level) };
    let dec = |c: &[u8]| -> Vec<u8> {
        if zs { zstd::bulk::decompress(c, data.len()).unwrap() } else { prism_lzx::decompress(c).unwrap() }
    };
    let mut best = f64::MAX;
    for _ in 0..iters {
        let t = Instant::now();
        let d = dec(&c);
        best = best.min(t.elapsed().as_secs_f64());
        assert_eq!(d.len(), data.len());
    }
    assert!(dec(&c) == data);
    println!("{} {}{} {} bytes  decode {:.1} MB/s", a[1], if zs { "zstd:" } else { "lzx:" }, level, c.len(), data.len() as f64 / best / 1e6);
}
