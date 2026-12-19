//! pzc FILE LEVEL OUT: compress FILE to OUT and check it decodes back.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let c = prism_lzx::compress(&data, a[2].parse().unwrap());
    let d = prism_lzx::decompress(&c).unwrap();
    assert!(d == data, "roundtrip mismatch");
    std::fs::write(&a[3], &c).unwrap();
}
