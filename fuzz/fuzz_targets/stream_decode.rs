//! `.pzs` streams: decode or fail cleanly; never allocate beyond the block cap.
#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = prism_archive::stream::decompress(data);
});
