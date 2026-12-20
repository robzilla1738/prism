//! PZS v7 (`PZS\x07`) slice and streaming decoders: decode or fail cleanly,
//! enforce output limits, and preserve slice/stream parity and roundtrip consistency.
#![no_main]
use std::io::{Cursor, Read};

use libfuzzer_sys::fuzz_target;

const MAX_OUT: usize = 4 * 1024 * 1024;
const MAX_REENCODE: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    let slice_res = prism_lzx::v7::decompress(data, MAX_OUT);
    let stream_res = prism_lzx::v7::V7Decoder::new_limited(Cursor::new(data), MAX_OUT).and_then(
        |mut dec| {
            let mut out = Vec::new();
            dec.read_to_end(&mut out)?;
            dec.ensure_eof()?;
            Ok(out)
        },
    );

    if let (Ok(a), Ok(b)) = (&slice_res, &stream_res) {
        assert_eq!(a, b, "PZS v7 slice and streaming decoders diverged");
    }

    if let Ok(plain) = slice_res {
        assert!(plain.len() <= MAX_OUT);
        if plain.len() <= MAX_REENCODE {
            let reencoded = prism_lzx::v7::compress(&plain, 3);
            let roundtripped = prism_lzx::v7::decompress(&reencoded, MAX_OUT)
                .expect("re-encoded PZS v7 frame must decode");
            assert_eq!(roundtripped, plain);
        }
    }
});
