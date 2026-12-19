//! File formulas (including `Spliced`, tag 8): decode and re-encode.
#![no_main]
use libfuzzer_sys::fuzz_target;
use prism_vm::archive_reader::FileFormula;

fuzz_target!(|data: &[u8]| {
    let mut cur = 0;
    if let Ok(f) = FileFormula::decode(data, &mut cur) {
        let mut out = Vec::new();
        f.encode(&mut out);
        let mut cur2 = 0;
        let again = FileFormula::decode(&out, &mut cur2).expect("re-encoded formula decodes");
        assert_eq!(cur2, out.len());
        let mut out2 = Vec::new();
        again.encode(&mut out2);
        assert_eq!(out, out2);
    }
});
