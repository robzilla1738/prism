//! In-memory, single-thread benchmark of Prism LZX against zstd and Brotli
//! (library builds). Usage: codec-bench FILE SPEC...
//! SPEC: lzx:N | zstd:N | brotli:N   (N = level)
use std::time::{Duration, Instant};

fn time_best<F: FnMut() -> usize>(mut f: F, min_total: Duration) -> (usize, f64) {
    let mut best = f64::MAX;
    let mut out = 0;
    let start = Instant::now();
    let mut runs = 0;
    while runs < 2 || (start.elapsed() < min_total && runs < 50) {
        let t = Instant::now();
        out = f();
        best = best.min(t.elapsed().as_secs_f64());
        runs += 1;
    }
    (out, best)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read");
    let mb = data.len() as f64 / 1e6;
    let name = std::path::Path::new(&args[1]).file_name().unwrap().to_string_lossy().to_string();
    for spec in &args[2..] {
        let (codec, lvl) = spec.split_once(':').unwrap();
        let lvl: i32 = lvl.parse().unwrap();
        let reps = if lvl >= 10 && codec != "lzx" || lvl >= 16 { Duration::from_secs(0) } else { Duration::from_secs(3) };
        let (comp, et): (Vec<u8>, f64) = {
            let mut c = Vec::new();
            let (_, t) = time_best(
                || {
                    c = match codec {
                        "lzx" => prism_lzx::compress(&data, lvl),
                        "zstd" => zstd::bulk::compress(&data, lvl).unwrap(),
                        "brotli" => {
                            let mut o = Vec::new();
                            let p = brotli::enc::BrotliEncoderParams { quality: lvl, lgwin: 22, ..Default::default() };
                            brotli::BrotliCompress(&mut &data[..], &mut o, &p).unwrap();
                            o
                        }
                        _ => panic!("codec"),
                    };
                    c.len()
                },
                reps,
            );
            (c, t)
        };
        // verify once, outside the timed loop
        let check = match codec {
            "lzx" => prism_lzx::decompress(&comp).unwrap(),
            "zstd" => zstd::bulk::decompress(&comp, data.len() + 16).unwrap(),
            _ => { let mut o = Vec::new(); brotli::BrotliDecompress(&mut &comp[..], &mut o).unwrap(); o }
        };
        assert!(check == data, "{spec} roundtrip mismatch");
        drop(check);
        let (dlen, dt) = time_best(
            || match codec {
                "lzx" => {
                    let d = prism_lzx::decompress(&comp).unwrap();
                    d.len()
                }
                "zstd" => {
                    let d = zstd::bulk::decompress(&comp, data.len() + 16).unwrap();
                    d.len()
                }
                _ => {
                    let mut o = Vec::with_capacity(data.len());
                    brotli::BrotliDecompress(&mut &comp[..], &mut o).unwrap();
                    o.len()
                }
            },
            Duration::from_secs(3),
        );
        assert_eq!(dlen, data.len());
        println!(
            "{name}\t{spec}\t{}\t{:.3}\t{:.1}\t{:.1}",
            comp.len(),
            data.len() as f64 / comp.len() as f64,
            mb / et,
            mb / dt
        );
    }
}
