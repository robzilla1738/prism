//! setbench LEVEL FILE...: total size, encode and decode speed over a set of
//! files, each compressed on its own (as a web server would). LEVEL zN uses
//! zstd at level N. Encode is one pass; decode is the best of 5 per file.
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let zs = a[1].starts_with('z');
    let level: i32 = a[1].trim_start_matches('z').parse().unwrap();
    let (mut tin, mut tout, mut te, mut td) = (0usize, 0usize, 0f64, 0f64);
    for f in &a[2..] {
        let data = std::fs::read(f).unwrap();
        let t = Instant::now();
        let c = if zs { zstd::bulk::compress(&data, level).unwrap() } else { prism_lzx::compress(&data, level) };
        te += t.elapsed().as_secs_f64();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            let o = if zs { zstd::bulk::decompress(&c, data.len()).unwrap() } else { prism_lzx::decompress(&c).unwrap() };
            best = best.min(t.elapsed().as_secs_f64());
            assert!(o == data, "roundtrip {f}");
        }
        td += best;
        tin += data.len();
        tout += c.len();
    }
    println!("{} {} -> {}  enc {:.2} MB/s  dec {:.1} MB/s", a[1], tin, tout, tin as f64 / te / 1e6, tin as f64 / td / 1e6);
}
