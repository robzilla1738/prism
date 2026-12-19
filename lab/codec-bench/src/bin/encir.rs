//! encir FILE (lzx|zstd) LEVEL: one compression, for instruction counting.
#[inline(never)]
fn lzx(d: &[u8], l: i32) -> usize {
    prism_lzx::compress(d, l).len()
}
#[inline(never)]
fn zst(d: &[u8], l: i32) -> usize {
    zstd::bulk::compress(d, l).unwrap().len()
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[3].parse().unwrap();
    let n = if a[2] == "lzx" { lzx(&data, level) } else { zst(&data, level) };
    println!("{n}");
}
