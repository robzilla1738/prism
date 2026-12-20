//! primetest DICT LEVEL FILES..: Prism size of each file alone vs primed with DICT (size(dict+f)-size(dict)).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dict = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let base = prism_lzx::enc::compress(&dict, level).len();
    let (mut ta, mut tp) = (0, 0);
    for f in &a[3..] {
        let d = std::fs::read(f).unwrap();
        let alone = prism_lzx::enc::compress(&d, level).len();
        let mut cat = dict.clone(); cat.extend_from_slice(&d);
        let primed = prism_lzx::enc::compress(&cat, level).len() - base;
        ta += alone; tp += primed;
        println!("{:28} alone {:8} primed {:8} ({:+.1}%)", f.rsplit('/').next().unwrap(), alone, primed, (primed as f64 / alone as f64 - 1.0) * 100.0);
    }
    println!("TOTAL alone {} primed {}", ta, tp);
}
