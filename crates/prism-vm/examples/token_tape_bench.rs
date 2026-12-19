//! Token-tape prototype bench (research only; not wired into any format).
//!
//! Captures an explicit DEFLATE token stream by walking
//! `ReferenceLzPredictor` over a plaintext, serializes it as a tape
//! (literal runs + matches), then measures:
//!   A. predictor-search replay (predict + advance per token, verify only)
//!   B. tape replay (decode tape + apply tokens into the output buffer)
//!   C. tape replay + fixed-Huffman emit (what a tape decoder would emit)
//!   D. predictor-search replay + the same fixed-Huffman emit
//!
//! Run: cargo run --release --example token_tape_bench -p prism-vm -- [plaintext files...]
//! With no file args it benches built-in deterministic synthetic fixtures.
//! Set TOKEN_TAPE_OUT=/path to also write fixture[0]'s emitted fixed-Huffman
//! DEFLATE stream there for external verification (e.g. python zlib wbits=-15).

use std::time::Instant;

use prism_vm::deflate_replay::{
    build_canonical_enc_codes, encode_dist_sym, encode_len_sym, BitWriter, DeflateToken,
    ReferenceLzPredictor,
};
use prism_isa::{read_varint, write_varint};

// Tape v0 layout (prototype, see docs/TOKEN-TAPE.md):
//   varint(plain_len) varint(token_count)
//   records until token_count consumed:
//     0x00 litrun: varint(count>=1) bytes[count]
//     0x01 match:  varint(len-3) varint(dist-1)

fn tape_encode(tokens: &[DeflateToken], plain_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(plain_len / 4 + 64);
    write_varint(plain_len as u64, &mut out);
    write_varint(tokens.len() as u64, &mut out);
    let mut i = 0usize;
    while i < tokens.len() {
        match tokens[i] {
            DeflateToken::Literal(_) => {
                let start = i;
                while i < tokens.len() && matches!(tokens[i], DeflateToken::Literal(_)) {
                    i += 1;
                }
                out.push(0x00);
                write_varint((i - start) as u64, &mut out);
                for t in &tokens[start..i] {
                    if let DeflateToken::Literal(b) = t {
                        out.push(*b);
                    }
                }
            }
            DeflateToken::Match { len, dist, .. } => {
                out.push(0x01);
                write_varint((len - 3) as u64, &mut out);
                write_varint((dist - 1) as u64, &mut out);
                i += 1;
            }
        }
    }
    out
}

fn tape_decode_apply(tape: &[u8]) -> Vec<u8> {
    let mut cur = 0usize;
    let plain_len = read_varint(tape, &mut cur).unwrap() as usize;
    let mut remaining = read_varint(tape, &mut cur).unwrap() as usize;
    let mut out: Vec<u8> = Vec::with_capacity(plain_len);
    while remaining > 0 {
        match tape[cur] {
            0x00 => {
                cur += 1;
                let count = read_varint(tape, &mut cur).unwrap() as usize;
                out.extend_from_slice(&tape[cur..cur + count]);
                cur += count;
                remaining -= count;
            }
            0x01 => {
                cur += 1;
                let len = read_varint(tape, &mut cur).unwrap() as usize + 3;
                let dist = read_varint(tape, &mut cur).unwrap() as usize + 1;
                let start = out.len() - dist;
                // Overlapping matches repeat the last `dist` bytes; copy in
                // doubling chunks from already-written output (same scheme
                // as the production FieldLz decoder).
                out.resize(out.len() + len, 0);
                let base = out.len() - len;
                let mut copied = 0usize;
                while copied < len {
                    let step = (len - copied).min(dist);
                    out.copy_within(start + copied..start + copied + step, base + copied);
                    copied += step;
                }
                remaining -= 1;
            }
            tag => panic!("bad tape tag {tag:#x}"),
        }
    }
    assert_eq!(out.len(), plain_len);
    out
}

fn fixed_codes() -> (Vec<(u16, u8)>, Vec<(u16, u8)>) {
    let mut ll = vec![0u8; 288];
    ll[0..=143].fill(8);
    ll[144..=255].fill(9);
    ll[256..=279].fill(7);
    ll[280..=287].fill(8);
    let dl = vec![5u8; 32];
    (
        build_canonical_enc_codes(&ll).unwrap(),
        build_canonical_enc_codes(&dl).unwrap(),
    )
}

fn emit_token(bw: &mut BitWriter, lit: &[(u16, u8)], dist_codes: &[(u16, u8)], tok: DeflateToken) {
    match tok {
        DeflateToken::Literal(b) => {
            let (c, l) = lit[b as usize];
            bw.write_bits(c as u32, l);
        }
        DeflateToken::Match { len, dist, .. } => {
            let (lsym, lextra, lbits) = encode_len_sym(len, false);
            let (c, l) = lit[lsym];
            bw.write_bits(c as u32, l);
            bw.write_bits(lextra, lbits);
            let (dsym, dextra, dbits) = encode_dist_sym(dist);
            let (dc, dl) = dist_codes[dsym];
            bw.write_bits(dc as u32, dl);
            bw.write_bits(dextra, dbits);
        }
    }
}

/// Decode tape and emit a fixed-Huffman DEFLATE stream (single BTYPE=01 block).
fn tape_replay_huff(tape: &[u8], lit: &[(u16, u8)], dist_codes: &[(u16, u8)]) -> Vec<u8> {
    let mut cur = 0usize;
    let _plain_len = read_varint(tape, &mut cur).unwrap();
    let mut remaining = read_varint(tape, &mut cur).unwrap() as usize;
    let mut bw = BitWriter::with_capacity(tape.len() * 2 + 64);
    bw.write_bits(1, 1); // BFINAL
    bw.write_bits(1, 2); // BTYPE=01
    while remaining > 0 {
        match tape[cur] {
            0x00 => {
                cur += 1;
                let count = read_varint(tape, &mut cur).unwrap() as usize;
                for &b in &tape[cur..cur + count] {
                    let (c, l) = lit[b as usize];
                    bw.write_bits(c as u32, l);
                }
                cur += count;
                remaining -= count;
            }
            0x01 => {
                cur += 1;
                let len = (read_varint(tape, &mut cur).unwrap() as usize + 3) as u16;
                let dist = (read_varint(tape, &mut cur).unwrap() as usize + 1) as u16;
                emit_token(&mut bw, lit, dist_codes, DeflateToken::Match { len, dist, alt_258: false });
                remaining -= 1;
            }
            tag => panic!("bad tape tag {tag:#x}"),
        }
    }
    let (eob_c, eob_l) = lit[256];
    bw.write_bits(eob_c as u32, eob_l);
    bw.finish_with_tail(0, 0)
}

fn predictor_walk(data: &[u8], profile: u8) -> Vec<DeflateToken> {
    let mut pred = Box::new(ReferenceLzPredictor::new(profile));
    let mut tokens = Vec::new();
    while pred.pos() < data.len() {
        let tok = pred.predict(data, data.len());
        let step = match tok {
            DeflateToken::Literal(_) => 1,
            DeflateToken::Match { len, .. } => len as usize,
        };
        pred.advance(data, step);
        tokens.push(tok);
    }
    tokens
}

fn predictor_search_only(data: &[u8], profile: u8, expected: &[DeflateToken]) -> usize {
    let mut pred = Box::new(ReferenceLzPredictor::new(profile));
    let mut checked = 0usize;
    while pred.pos() < data.len() {
        let tok = pred.predict(data, data.len());
        assert_eq!(tok, expected[checked], "predictor diverged at token {checked}");
        let step = match tok {
            DeflateToken::Literal(_) => 1,
            DeflateToken::Match { len, .. } => len as usize,
        };
        pred.advance(data, step);
        checked += 1;
    }
    checked
}

fn predictor_plus_huff(data: &[u8], profile: u8, lit: &[(u16, u8)], dist_codes: &[(u16, u8)]) -> Vec<u8> {
    let mut pred = Box::new(ReferenceLzPredictor::new(profile));
    let mut bw = BitWriter::with_capacity(data.len() / 2 + 64);
    bw.write_bits(1, 1);
    bw.write_bits(1, 2);
    while pred.pos() < data.len() {
        let tok = pred.predict(data, data.len());
        let step = match tok {
            DeflateToken::Literal(_) => 1,
            DeflateToken::Match { len, .. } => len as usize,
        };
        emit_token(&mut bw, lit, dist_codes, tok);
        pred.advance(data, step);
    }
    let (eob_c, eob_l) = lit[256];
    bw.write_bits(eob_c as u32, eob_l);
    bw.finish_with_tail(0, 0)
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2] * 1e3
}

fn bench<F: FnMut() -> R, R>(label: &str, iters: usize, mut f: F) -> R {
    let _ = f();
    let mut ts = Vec::new();
    let mut last = None;
    for _ in 0..iters {
        let t0 = Instant::now();
        last = Some(f());
        ts.push(t0.elapsed().as_secs_f64());
    }
    println!("  {label}: {:.3} ms (median of {iters})", median_ms(ts));
    last.unwrap()
}

fn lcg_bytes(seed: &mut u32, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        *seed = seed.wrapping_mul(0x2545_F491).wrapping_add(1);
        v.push((*seed >> 24) as u8);
    }
    v
}

fn synthetic_fixtures() -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    // Text-like: repeated word salad with variation (~256 KiB).
    let words: &[&[u8]] = &[b"the", b"quick", b"brown", b"fox", b"jumps", b"over", b"lazy", b"dog", b"prism", b"deflate", b"token", b"predictor", b"replay", b"stream"];
    let mut seed = 0x1234_5678u32;
    let mut text = Vec::new();
    while text.len() < 262_144 {
        seed = seed.wrapping_mul(0x2545_F491).wrapping_add(1);
        let w = words[((seed >> 24) as usize) % words.len()];
        text.extend_from_slice(w);
        text.push(b' ');
        if seed % 17 == 0 {
            text.push(b'\n');
        }
    }
    out.push(("synthetic-text-256k".into(), text));
    // Periodic: one 74-byte line repeated (~300 KiB).
    let mut per = Vec::new();
    while per.len() < 300_000 {
        per.extend_from_slice(b"lorem ipsum dolor sit amet consectetur adipiscing elit 0123456789\n");
    }
    out.push(("synthetic-periodic-300k".into(), per));
    // Incompressible random (~256 KiB): tape worst case (all literals).
    let mut seed = 0xDEAD_BEEFu32;
    out.push(("synthetic-random-256k".into(), lcg_bytes(&mut seed, 262_144)));
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut fixtures = synthetic_fixtures();
    for path in &args {
        let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        fixtures.push((path.clone(), data));
    }
    let profile = 3u8;
    let (lit, dist_codes) = fixed_codes();
    let write_out = std::env::var("TOKEN_TAPE_OUT").ok();
    for (fi, (name, data)) in fixtures.iter().enumerate() {
        println!("fixture {name}: {} bytes", data.len());
        let t0 = Instant::now();
        let tokens = predictor_walk(data, profile);
        let capture_ms = t0.elapsed().as_secs_f64() * 1e3;
        let matches = tokens.iter().filter(|t| matches!(t, DeflateToken::Match { .. })).count();
        println!("  capture (predictor walk): {capture_ms:.3} ms, {} tokens ({} matches, {} literals)",
            tokens.len(), matches, tokens.len() - matches);
        let tape = tape_encode(&tokens, data.len());
        println!("  tape_bytes={} ({:.2}% of plaintext)", tape.len(), tape.len() as f64 * 100.0 / data.len().max(1) as f64);

        // Verify tape semantics once.
        assert_eq!(tape_decode_apply(&tape), *data, "tape apply mismatch");

        let iters = if data.len() > 1_000_000 { 5 } else { 11 };
        bench("A predictor-search-only", iters, || predictor_search_only(data, profile, &tokens));
        bench("B tape-decode+apply", iters, || {
            let v = tape_decode_apply(&tape);
            std::hint::black_box(&v);
            v.len()
        });
        let c_bytes = bench("C tape+huffman-emit", iters, || {
            let v = tape_replay_huff(&tape, &lit, &dist_codes);
            std::hint::black_box(&v);
            v.len()
        });
        let d_bytes = bench("D predictor+huffman-emit", iters, || {
            let v = predictor_plus_huff(data, profile, &lit, &dist_codes);
            std::hint::black_box(&v);
            v.len()
        });
        println!("  fixed_huffman_bytes: tape-path={c_bytes} predictor-path={d_bytes}");
        if fi == 0 {
            if let Some(path) = &write_out {
                let deflate = tape_replay_huff(&tape, &lit, &dist_codes);
                std::fs::write(path, &deflate).unwrap();
                println!("  wrote {path} ({} bytes) for external inflate check", deflate.len());
            }
        }
    }
}
