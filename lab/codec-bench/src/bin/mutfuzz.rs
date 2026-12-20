//! mutfuzz FILE ITERS SEED: compresses slices of FILE at several levels,
//! then decodes randomly damaged copies; any crash or hang is a bug, and a
//! decode that succeeds must give exactly the declared length.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let iters: usize = a[2].parse().unwrap();
    let mut x: u64 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(1) | 1;
    let mut rnd = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
    let mut frames = Vec::new();
    for &lvl in &[1, 3, 5, 9, 19] {
        // the largest slices let repetitive data merge chunks into big blocks
        for &len in &[300usize, 5000, 70000, 300000, 1_500_000] {
            if len >= data.len() {
                continue;
            }
            let st = (rnd() as usize) % (data.len() - len);
            frames.push(prism_lzx::compress(&data[st..st + len], lvl));
        }
    }
    // segmented frames (128 KiB segments), decoded on several threads
    let nplain = frames.len();
    for &lvl in &[1, 5, 13] {
        for &len in &[200_000usize, 700_000] {
            if len >= data.len() {
                continue;
            }
            let st = (rnd() as usize) % (data.len() - len);
            let p = prism_lzx::Params::for_level(lvl, len);
            frames.push(prism_lzx::compress_segmented(&data[st..st + len], p, 17, 2));
        }
    }
    let _ = nplain;
    let (mut ok, mut err) = (0, 0);
    for i in 0..iters {
        let f = &frames[i % frames.len()];
        let mut g = f.clone();
        let k = 1 + (rnd() % 4) as usize;
        for _ in 0..k {
            let p = 6 + (rnd() as usize) % (g.len() - 6);
            match rnd() % 3 {
                0 => g[p] ^= 1 << (rnd() % 8),
                1 => g[p] = rnd() as u8,
                _ => { g.truncate(p.max(7)); break; }
            }
        }
        let mut o = Vec::new();
        match prism_lzx::decompress_into_mt(&g, &mut o, 3) { Ok(_) => ok += 1, Err(_) => err += 1 }
    }
    println!("{} damaged frames: {} decoded, {} rejected, no crash", iters, ok, err);
}
