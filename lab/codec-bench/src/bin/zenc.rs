//! zenc FILE LEVEL: one zstd compression (for profiling).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let c = zstd::bulk::compress(&data, a[2].parse().unwrap()).unwrap();
    println!("{}", c.len());
}
