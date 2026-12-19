//! dec1 FILE.pzs|FILE.zst [ITERS] [warm]: decode ITERS times (default 1, for
//! profiling) and print the best speed. With "warm", both codecs decode
//! into one output buffer reused across iterations (no allocation or page
//! faults in the timed part), as in-memory benchmarks such as lzbench do.
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let c = std::fs::read(&a[1]).unwrap();
    let iters: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let warm = a.get(3).map(|s| s == "warm").unwrap_or(false);
    let zs = a[1].ends_with(".zst");
    let mut best = f64::MAX;
    let mut n = 0;
    let mut buf: Vec<u8> = Vec::new();
    let mut zd = zstd::bulk::Decompressor::new().unwrap();
    if warm {
        // size and touch the buffer once, untimed
        let size = if zs { zstd::bulk::decompress(&c, 1 << 30).unwrap().len() } else { prism_lzx::decompress(&c).unwrap().len() };
        buf = vec![0u8; size + 64];
        buf.clear();
    }
    for _ in 0..iters {
        let t = Instant::now();
        n = if warm {
            if zs {
                buf.clear();
                zd.decompress_to_buffer(&c, &mut buf).unwrap()
            } else {
                prism_lzx::decompress_into(&c, &mut buf).unwrap();
                buf.len()
            }
        } else if zs {
            zstd::bulk::decompress(&c, 1 << 30).unwrap().len()
        } else {
            prism_lzx::decompress(&c).unwrap().len()
        };
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{} {} bytes decode {:.1} MB/s", a[1], n, n as f64 / best / 1e6);
}
