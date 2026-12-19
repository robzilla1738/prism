//! Dev tool: ratio and single-call speed of the `.pzs` stream codec.
//! Usage: `stream_bench FILE [LEVELS] [WORKERS] [BLOCK_LOG]`, e.g. `stream_bench silesia.tar 1,3,6,9 1`.
use prism_archive::stream::{compress, decompress, StreamOptions};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).unwrap();
    let levels: Vec<u8> = args
        .get(2)
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![1, 3, 6, 9]);
    let workers: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
    let block_log: Option<u8> = args.get(4).map(|s| s.parse().unwrap());
    for level in levels {
        let opts = StreamOptions { level, block_log, workers };
        let t = Instant::now();
        let z = compress(&data, opts).unwrap();
        let te = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let back = decompress(&z).unwrap();
        let td = t.elapsed().as_secs_f64();
        assert!(back == data);
        let mb = data.len() as f64 / 1e6;
        println!(
            "prism-L{level} {} ratio {:.3} enc {:.2}s ({:.1} MB/s) dec {:.2}s ({:.1} MB/s) workers {workers}",
            z.len(),
            data.len() as f64 / z.len() as f64,
            te,
            mb / te,
            td,
            mb / td
        );
    }
}
