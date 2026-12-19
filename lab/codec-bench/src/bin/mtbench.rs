//! mtbench FILE LEVEL THREADS [ITERS] [SEG_LOG]: segmented frame, encode and
//! decode on THREADS threads (best of ITERS), roundtrip checked.
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let threads: usize = a[3].parse().unwrap();
    let iters: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(3);
    let p = prism_lzx::Params::for_level(level, data.len());
    let seg_log: u32 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or_else(|| prism_lzx::enc::seg_log_for(p));
    let mut be = f64::MAX;
    let mut c = Vec::new();
    for _ in 0..iters {
        let t = Instant::now();
        c = prism_lzx::compress_segmented(&data, p, seg_log, threads);
        be = be.min(t.elapsed().as_secs_f64());
    }
    let mut bd = f64::MAX;
    let mut out = Vec::new();
    for _ in 0..iters.max(5) {
        let mut o = Vec::new(); // fresh buffer, as decompress would use
        let t = Instant::now();
        prism_lzx::decompress_into_mt(&c, &mut o, threads).unwrap();
        bd = bd.min(t.elapsed().as_secs_f64());
        out = o;
    }
    assert!(out == data, "roundtrip mismatch");
    let mb = data.len() as f64 / 1e6;
    println!("{} L{} T{} seg{} {} bytes  enc {:.1} MB/s  dec {:.0} MB/s", a[1], level, threads, seg_log, c.len(), mb / be, mb / bd);
}
