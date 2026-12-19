//! Whole `.pzm` archives from memory: open, evaluate every formula, check hashes.
#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = prism_archive::verify_archive_bytes(data);
});
