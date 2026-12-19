//! Dev tool: compress FILE at LEVEL once, then decompress it N times (for profiling the decoder).
use prism_archive::stream::{compress, decompress, StreamOptions};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: u8 = a[2].parse().unwrap();
    let n: usize = a[3].parse().unwrap();
    let z = compress(&data, StreamOptions { level, block_log: None, workers: 1 }).unwrap();
    for _ in 0..n {
        assert!(decompress(&z).unwrap().len() == data.len());
    }
}
