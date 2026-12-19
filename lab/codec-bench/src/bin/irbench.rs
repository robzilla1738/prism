//! irbench FILE CODEC LEVEL: compress once, decode once (for callgrind).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[3].parse().unwrap();
    if a[2] == "zstd" {
        let c = zstd::bulk::compress(&data, level).unwrap();
        let d = zdec(&c, data.len());
        assert!(d == data);
        println!("zstd {} bytes", c.len());
    } else {
        let c = prism_lzx::compress(&data, level);
        let d = pdec(&c);
        assert!(d == data);
        println!("lzx {} bytes", c.len());
    }
}
#[inline(never)]
fn zdec(c: &[u8], n: usize) -> Vec<u8> {
    zstd::bulk::decompress(c, n).unwrap()
}
#[inline(never)]
fn pdec(c: &[u8]) -> Vec<u8> {
    prism_lzx::decompress(c).unwrap()
}
