//! One complete input on stdin. Both Prism libraries share the same driver.
#[allow(dead_code)]
#[path = "../compare.rs"]
mod compare;
use std::io::{self, Read};
use std::time::Instant;

fn main() {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input).unwrap();
    let mut order = ["97c02a8", "current", "zstd:3"];
    let mut reference = None;
    println!("round,codec,input_bytes,output_bytes,encode_ns,decode_ns");
    for round in 0..=9 {
        for codec in order {
            let start = Instant::now();
            let frame = match codec {
                "97c02a8" => baseline::table::compress(&input),
                "current" => prism_lzx::table::compress(&input),
                _ => compare::encode("zstd", 3, &input),
            };
            let encode = start.elapsed().as_nanos();
            let start = Instant::now();
            let decoded = match codec {
                "97c02a8" => baseline::table::decompress(&frame, input.len()).unwrap(),
                "current" => prism_lzx::table::decompress(&frame, input.len()).unwrap(),
                _ => compare::decode("zstd", &frame, input.len()),
            };
            let decode = start.elapsed().as_nanos();
            assert!(decoded == input, "{codec} failed round {round}");
            if codec != "zstd:3" {
                // The old encoder runs first in warmup. Hold its exact bytes for all checks.
                let expected = reference.get_or_insert_with(|| frame.clone());
                assert!(*expected == frame, "{codec} changed frame in round {round}");
            }
            println!(
                "{round},{codec},{},{},{encode},{decode}",
                input.len(),
                frame.len()
            );
        }
        order.rotate_left(1);
    }
}
