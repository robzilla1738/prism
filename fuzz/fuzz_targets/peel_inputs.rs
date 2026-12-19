//! The peelers read arbitrary user files while packing. `Some` from a
//! `_verified` peeler promises an exact rebuild, so these must never panic.
#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = prism_peel::peel_jpeg_v2_verified(data);
    let _ = prism_peel::jpeg_component_quant_tables(data);
    for (s, e) in prism_peel::find_pdf_jpeg_streams(data) {
        assert!(s < e && e <= data.len());
    }
    let _ = prism_peel::peel_pdf_verified(data);
    let _ = prism_peel::peel_png_verified(data);
    let _ = prism_peel::peel_zip_verified(data);
    let _ = prism_peel::peel_gzip_verified(data);
    let _ = prism_peel::peel_tar_verified(data);
});
