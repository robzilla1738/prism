//! PZS v3–v6 (`prism-lzx`) decoders: decode or fail cleanly within the output budget.
#![no_main]
use libfuzzer_sys::fuzz_target;

const MAX_OUT: usize = 4 * 1024 * 1024;

fuzz_target!(|data: &[u8]| {
    let mut out = Vec::new();
    let _ = prism_lzx::dec::decompress_into_mt_limited(data, &mut out, 1, MAX_OUT);
    let _ = prism_lzx::text::decompress(data, MAX_OUT);
    let _ = prism_lzx::table::decompress(data, MAX_OUT);
    let _ = prism_lzx::raster::decompress(data, MAX_OUT);
});
