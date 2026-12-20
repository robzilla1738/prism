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

#[test]
fn segmented_roundtrip() {
    use prism_lzx::{compress_segmented, decompress_into_mt, Params};
    let mut cases = samples();
    // sizes around segment boundaries (segments of 128 KiB below)
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for n in [131_072usize, 131_073, 131_072 * 3 - 1, 131_072 * 3, 131_072 * 3 + 64, 131_072 * 2 + 65] {
        let mut t = Vec::with_capacity(n);
        while t.len() < n {
            if t.len() > 64 && rng(&mut s) % 2 == 0 {
                let d = 1 + (rng(&mut s) as usize % t.len().min(200_000));
                for _ in 0..(4 + rng(&mut s) % 100) {
                    if t.len() == n {
                        break;
                    }
                    let b = t[t.len() - d];
                    t.push(b);
                }
            } else {
                t.push((rng(&mut s) % 7) as u8);
            }
        }
        cases.push(t);
    }
    for d in &cases {
        for level in [1, 3, 5, 9, 13] {
            let p = Params::for_level(level, d.len());
            for threads in [1, 3] {
                let c = compress_segmented(d, p, 17, threads);
                for dt in [1, 2, 4] {
                    let mut out = Vec::new();
                    decompress_into_mt(&c, &mut out, dt).unwrap();
                    assert!(out == *d, "len {} level {level} threads {threads}/{dt}", d.len());
                }
                // the single-threaded entry point decodes it too
                assert!(decompress(&c).unwrap() == *d);
                // and truncations are rejected, not mis-decoded
                for cut in [1usize, 7, c.len() / 2] {
                    if cut < c.len() {
                        let mut out = Vec::new();
                        assert!(decompress_into_mt(&c[..c.len() - cut], &mut out, 3).is_err());
                    }
                }
            }
        }
    }
}

/// Highly repetitive records with small changes: chunks code to a few
/// hundred bytes each, so the encoder merges them into blocks larger than
/// a chunk, and tables are sent as deltas.
#[test]
fn merged_blocks_roundtrip() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut d = Vec::new();
    let mut id = 1000u64;
    while d.len() < 2_500_000 {
        id += 1 + rng(&mut s) % 3;
        let rec = format!(
            "{{\n  \"id\": {},\n  \"name\": null,\n  \"logo\": \"/images/{:08X}\",\n  \"prices\": [{{\"amount\": {}, \"zone\": {}}}],\n  \"tags\": [\"a\", \"b\"]\n}},\n",
            id,
            id * 3,
            (rng(&mut s) % 8) * 250,
            rng(&mut s) % 3
        );
        d.extend_from_slice(rec.as_bytes());
    }
    for level in [1, 3, 5, 9, 12, 13, 19] {
        let c = compress(&d, level);
        assert!(c.len() * 6 < d.len(), "level {level}: {} bytes", c.len());
        assert_eq!(decompress(&c).unwrap(), d, "level {level}");
        let m = prism_lzx::compress_mt(&d, level, 3);
        let mut out = Vec::new();
        prism_lzx::decompress_into_mt(&m, &mut out, 2).unwrap();
        assert_eq!(out, d, "segmented level {level}");
        for cut in [c.len() / 3, c.len() - 1] {
            assert!(decompress(&c[..cut]).is_err());
        }
    }
}
