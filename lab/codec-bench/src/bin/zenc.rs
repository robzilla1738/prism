//! zenc FILE LEVEL [OUT]: one zstd compression (for profiling), optionally saved.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let c = zstd::bulk::compress(&data, a[2].parse().unwrap()).unwrap();
    if let Some(o) = a.get(3) {
        std::fs::write(o, &c).unwrap();
    }
    println!("{}", c.len());
}
