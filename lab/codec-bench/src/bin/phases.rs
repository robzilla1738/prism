//! phases FILE LEVEL: time parse alone, then parse + entropy coding.
use prism_lzx::enc::{Params, Parser, Seq};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let mut best_p = f64::MAX;
    let mut nseq = 0;
    for _ in 0..5 {
        let t = Instant::now();
        let mut parser = Parser::new(&data, Params::for_level(level, data.len()));
        let reps = [1u32, 4, 8];
        let mut seqs: Vec<Seq> = Vec::new();
        let mut bs = 0;
        nseq = 0;
        while bs < data.len() {
            let be = (bs + prism_lzx::BLOCK_MAX).min(data.len());
            seqs.clear();
            parser.parse(bs, be, &reps, &mut seqs);
            nseq += seqs.len();
            bs = be;
        }
        best_p = best_p.min(t.elapsed().as_secs_f64());
    }
    let mut best_a = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        let c = prism_lzx::compress(&data, level);
        std::hint::black_box(c);
        best_a = best_a.min(t.elapsed().as_secs_f64());
    }
    let mb = data.len() as f64 / 1e6;
    println!("L{level} seqs {nseq} parse {:.0} MB/s ({:.2} ns/B)  all {:.0} MB/s ({:.2} ns/B)  entropy {:.2} ns/B",
        mb / best_p, best_p * 1e9 / data.len() as f64, mb / best_a, best_a * 1e9 / data.len() as f64, (best_a - best_p) * 1e9 / data.len() as f64);
}
