use prism_lzx::{compress, decompress};

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn samples() -> Vec<Vec<u8>> {
    let mut v = vec![vec![], vec![7], b"abc".to_vec(), vec![0u8; 300_000], b"hello hello hello hello world".repeat(5000)];
    let mut s = 0x1234_5678_9abc_def1u64;
    let rand: Vec<u8> = (0..200_000).map(|_| rng(&mut s) as u8).collect();
    v.push(rand.clone());
    // text-like: words from a small vocabulary
    let words = ["the ", "quick ", "brown ", "fox ", "jumps ", "over ", "lazy ", "dog ", "and ", "a ", "\n"];
    let mut t = Vec::new();
    while t.len() < 700_000 {
        t.extend_from_slice(words[(rng(&mut s) % 11) as usize].as_bytes());
    }
    v.push(t);
    // mixed: random with repeats at many distances
    let mut m = Vec::new();
    while m.len() < 1_000_000 {
        if m.len() > 100 && rng(&mut s) % 3 == 0 {
            let d = 1 + (rng(&mut s) as usize % m.len().min(500_000));
            let l = 3 + (rng(&mut s) as usize % 200);
            for _ in 0..l {
                let b = m[m.len() - d];
                m.push(b);
            }
        } else {
            for _ in 0..(rng(&mut s) % 20) {
                m.push((rng(&mut s) % 16) as u8);
            }
        }
    }
    v.push(m);
    v
}

#[test]
fn roundtrip_levels() {
    for (i, s) in samples().iter().enumerate() {
        for level in [1, 2, 3, 5, 9, 12, 19] {
            let c = compress(s, level);
            let d = decompress(&c).unwrap_or_else(|e| panic!("sample {i} level {level}: {e}"));
            assert!(d == *s, "sample {i} level {level} mismatch");
        }
    }
}

#[test]
fn rejects_garbage() {
    let s = &samples()[7];
    let c = compress(s, 5);
    let mut seed = 99u64;
    for _ in 0..2000 {
        let mut x = c.clone();
        let n = 1 + rng(&mut seed) as usize % 8;
        for _ in 0..n {
            let p = rng(&mut seed) as usize % x.len();
            x[p] ^= 1 << (rng(&mut seed) % 8);
        }
        let _ = decompress(&x); // must not panic
        let cut = rng(&mut seed) as usize % c.len();
        let _ = decompress(&c[..cut]);
    }
}
