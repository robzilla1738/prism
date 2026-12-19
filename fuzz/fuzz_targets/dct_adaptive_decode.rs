//! `DctAdaptive` coefficient streams with fuzzer-chosen grid size and quant table.
#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let bw = 1 + (data[0] as usize % 64);
    let bh = 1 + (data[1] as usize % 64);
    let mut quant = [1u16; 64];
    for (i, q) in quant.iter_mut().enumerate() {
        *q = 1 + ((data[2] as u16).wrapping_mul(i as u16 + 1) % 255);
    }
    let len = bw * bh * 128;
    if let Ok(out) = prism_vm::dct_adaptive::dct_adaptive_decode(&data[3..], bw, bh, &quant, len) {
        assert_eq!(out.len(), len);
    }
});
