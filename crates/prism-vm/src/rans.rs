#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use prism_isa::{read_varint, write_varint, IsaError};

const SCALE_BITS: u32 = 12;
const SCALE: u32 = 1 << SCALE_BITS; // 4096
const RANS_L: u32 = 1 << 23; // 8,388,608

const MODE_EMPTY: u8 = 0x00;
const MODE_CONST: u8 = 0x01;
const MODE_RAW: u8 = 0x02;
const MODE_RANS4: u8 = 0x03;

/// Context classifier modes for `Opcode::ContextRans` (`0x12`).
pub const CTX_MODE_HI4: u8 = 0;
pub const CTX_MODE_LEX16: u8 = 1;
pub const CTX_MODE_MAG16: u8 = 2;

const CTX_TAB_HI4: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = (i >> 4) as u8;
        i += 1;
    }
    t
};

const CTX_TAB_LEX16: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        t[i] = if b == b'\t' || b == b'\n' || b == b'\r' {
            1
        } else if b < 32 {
            0
        } else if b == b' ' {
            2
        } else if b == b'<' || b == b'>' {
            3
        } else if b == b'/' || b == b'=' {
            4
        } else if b == b'"' || b == b'\'' {
            5
        } else if b >= b'0' && b <= b'9' {
            6
        } else if b >= b'A' && b <= b'Z' {
            7
        } else if matches!(b, b'a' | b'e' | b'i' | b'o' | b'u') {
            8
        } else if matches!(b, b'r' | b's' | b't' | b'l' | b'n' | b'c' | b'h' | b'd') {
            9
        } else if b >= b'a' && b <= b'z' {
            10
        } else if b < 128 {
            11
        } else if b >= 0xC0 && b <= 0xDF {
            12
        } else if b >= 0xE0 && b <= 0xEF {
            13
        } else if b >= 0x80 && b <= 0x9F {
            14
        } else {
            15
        };
        i += 1;
    }
    t
};

const CTX_TAB_MAG16: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let mag = if i < 128 { i } else { 256 - i };
        let neg = if i >= 128 { 1u8 } else { 0u8 };
        t[i] = if mag == 0 {
            0
        } else if mag == 1 {
            1 + neg
        } else if mag == 2 {
            3 + neg
        } else if mag <= 4 {
            5 + neg
        } else if mag <= 8 {
            7 + neg
        } else if mag <= 16 {
            9 + neg
        } else if mag <= 32 {
            11 + neg
        } else if mag <= 64 {
            13
        } else {
            14 + neg
        };
        i += 1;
    }
    t
};

#[inline]
pub fn context_table_for_mode(mode: u8) -> &'static [u8; 256] {
    match mode {
        CTX_MODE_HI4 => &CTX_TAB_HI4,
        CTX_MODE_LEX16 => &CTX_TAB_LEX16,
        _ => &CTX_TAB_MAG16,
    }
}

#[inline]
fn varint_len(v: u64) -> usize {
    let bits = 64 - v.max(1).leading_zeros();
    ((bits + 6) / 7) as usize
}

/// Precomputed exact reciprocal division entry for `freq in 1..=4095` and `0 <= x < 2^31`.
/// Using `rcp_m: u64` lets `freq == 1` use `m = 1 << 32, sh = 32` branchlessly.
#[derive(Clone, Copy)]
struct RansEncSym {
    rcp_m: u64,
    x_max: u32,
    inv_f: u16,
    start: u16,
    rcp_sh: u8,
}

#[inline]
fn make_enc_sym(freq: u16, start: u16) -> RansEncSym {
    let f = freq as u32;
    let x_max = ((RANS_L >> SCALE_BITS) << 8) * f;
    let (rcp_m, rcp_sh) = if f <= 1 {
        (1u64 << 32, 32u8)
    } else {
        let k = 32 - (f - 1).leading_zeros(); // 1..=12
        let sh = 31 + k; // 32..=43
        let m = ((1u64 << sh) + (f as u64) - 1) / (f as u64);
        (m, sh as u8)
    };
    RansEncSym {
        rcp_m,
        x_max,
        inv_f: (SCALE - f) as u16,
        start,
        rcp_sh,
    }
}

#[inline]
fn rans_enc_step(state: &mut u32, sym: RansEncSym, rev_bytes: &mut Vec<u8>) {
    let mut x = *state;
    if x >= sym.x_max {
        rev_bytes.push(x as u8);
        x >>= 8;
        if x >= sym.x_max {
            rev_bytes.push(x as u8);
            x >>= 8;
        }
    }
    let q = (((x as u64).wrapping_mul(sym.rcp_m)) >> sym.rcp_sh) as u32;
    *state = x + q * (sym.inv_f as u32) + (sym.start as u32);
}

/// Normalize byte frequencies to sum to `SCALE` (4096), guaranteeing `freq >= 1` for every seen symbol.
fn normalize_freqs(counts: &[u32; 256], total: usize) -> [u16; 256] {
    let mut freqs = [0u16; 256];
    let mut active = 0usize;
    for i in 0..256 {
        if counts[i] > 0 {
            active += 1;
        }
    }
    if active == 0 {
        return freqs;
    }

    let mut assigned: u32 = 0;
    let mut max_sym = 0usize;
    let mut max_count = 0u32;

    for i in 0..256 {
        let c = counts[i];
        if c > 0 {
            if c > max_count {
                max_count = c;
                max_sym = i;
            }
            let scaled = (((c as u64) * (SCALE as u64)) / (total as u64)) as u32;
            let f = scaled.max(1) as u16;
            freqs[i] = f;
            assigned += f as u32;
        }
    }

    if assigned < SCALE {
        freqs[max_sym] += (SCALE - assigned) as u16;
    } else if assigned > SCALE {
        let mut excess = (assigned - SCALE) as usize;
        while excess > 0 {
            let mut best = None;
            let mut best_f = 1u16;
            for (i, &f) in freqs.iter().enumerate() {
                if f > best_f {
                    best_f = f;
                    best = Some(i);
                }
            }
            if let Some(idx) = best {
                let take = ((freqs[idx] - 1) as usize).min(excess);
                freqs[idx] -= take as u16;
                excess -= take;
            } else {
                break;
            }
        }
    }
    debug_assert_eq!(freqs.iter().map(|&x| x as u32).sum::<u32>(), SCALE);
    freqs
}

/// Fast `<10 µs` integer log2 entropy estimator (returns estimated compressed byte size)
/// for analytical DAG routing without running trial compression.
pub fn estimate_rans_bytes(input: &[u8]) -> usize {
    if input.is_empty() {
        return 1;
    }
    // Sample up to 16 KiB evenly
    let n = input.len();
    let step = (n / 16384).max(1);
    let mut counts = [0u32; 256];
    let mut sampled = 0u32;
    let mut i = 0usize;
    while i < n {
        counts[input[i] as usize] += 1;
        sampled += 1;
        i += step;
    }
    if sampled == 0 {
        return n;
    }
    let total_log2_x256 = ilog2_x256(sampled);
    let mut bit_x256: u64 = 0;
    let mut active = 0usize;
    for &c in &counts {
        if c > 0 {
            active += 1;
            let diff = total_log2_x256.saturating_sub(ilog2_x256(c)) as u64;
            bit_x256 += (c as u64) * diff;
        }
    }
    if active <= 1 {
        return 5;
    }
    let est_sample_bytes = (bit_x256 / (256 * 8)) as usize;
    let scaled = est_sample_bytes.saturating_mul(step) + 36 + active;
    scaled.min(n + 1)
}

#[inline]
pub fn ilog2_x256(v: u32) -> u32 {
    if v <= 1 {
        return 0;
    }
    let int_part = 31 - v.leading_zeros();
    // 8-bit linear fractional approximation of log2(1 + f)
    let shift = if int_part >= 8 { int_part - 8 } else { 0 };
    let mant = if int_part >= 8 {
        (v >> shift) & 0xFF
    } else {
        (v << (8 - int_part)) & 0xFF
    };
    (int_part << 8) + mant
}

/// Encode `input` with 4-way interleaved byte-aligned rANS (`Opcode::Rans4x8`).
pub fn rans_encode_4x(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return vec![MODE_EMPTY];
    }

    let mut counts = [0u32; 256];
    for &b in input {
        counts[b as usize] += 1;
    }

    let mut active_syms = 0usize;
    let mut sole_sym = 0u8;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            active_syms += 1;
            sole_sym = i as u8;
        }
    }

    if active_syms == 1 {
        let mut out = Vec::with_capacity(8);
        out.push(MODE_CONST);
        out.push(sole_sym);
        write_varint(input.len() as u64, &mut out);
        return out;
    }

    if input.len() < 32 {
        let mut out = Vec::with_capacity(1 + input.len());
        out.push(MODE_RAW);
        out.extend_from_slice(input);
        return out;
    }

    let freqs = normalize_freqs(&counts, input.len());
    let mut enc_tab = [RansEncSym {
        rcp_m: 0,
        x_max: 0,
        inv_f: 0,
        start: 0,
        rcp_sh: 32,
    }; 256];
    let mut cum = 0u16;
    for i in 0..256 {
        let f = freqs[i];
        if f > 0 {
            enc_tab[i] = make_enc_sym(f, cum);
            cum += f;
        }
    }

    // Exact header size of the RANS4 frame built below; once the emitted
    // payload reaches the size at which the existing raw fallback triggers,
    // the final frame is guaranteed to be discarded for MODE_RAW, so the
    // encode can abort early with byte-identical output.
    let header_len = 1
        + varint_len(input.len() as u64)
        + 32
        + freqs.iter().fold(0usize, |acc, &f| acc + if f > 0 { varint_len((f - 1) as u64) } else { 0 })
        + 16;
    let abort_at = (input.len() + 1).saturating_sub(header_len);

    let mut s0 = RANS_L;
    let mut s1 = RANS_L;
    let mut s2 = RANS_L;
    let mut s3 = RANS_L;
    let mut rev_bytes: Vec<u8> = Vec::with_capacity(input.len().min(abort_at.saturating_add(8)));

    let n = input.len();
    let tail = n & 3;
    let quads_end = n - tail;
    for r in (0..tail).rev() {
        let sym = enc_tab[input[quads_end + r] as usize];
        let st = match r {
            0 => &mut s0,
            1 => &mut s1,
            _ => &mut s2,
        };
        rans_enc_step(st, sym, &mut rev_bytes);
    }

    let mut q = quads_end;
    while q > 0 {
        q -= 4;
        rans_enc_step(&mut s3, enc_tab[input[q + 3] as usize], &mut rev_bytes);
        rans_enc_step(&mut s2, enc_tab[input[q + 2] as usize], &mut rev_bytes);
        rans_enc_step(&mut s1, enc_tab[input[q + 1] as usize], &mut rev_bytes);
        rans_enc_step(&mut s0, enc_tab[input[q] as usize], &mut rev_bytes);
        if (q & 15) == 0 && rev_bytes.len() >= abort_at {
            let mut raw = Vec::with_capacity(1 + n);
            raw.push(MODE_RAW);
            raw.extend_from_slice(input);
            return raw;
        }
    }

    let states = [s0, s1, s2, s3];

    let mut out = Vec::with_capacity(header_len + rev_bytes.len());
    out.push(MODE_RANS4);
    write_varint(n as u64, &mut out);

    let mut bitmap = [0u8; 32];
    for i in 0..256 {
        if freqs[i] > 0 {
            bitmap[i >> 3] |= 1 << (i & 7);
        }
    }
    out.extend_from_slice(&bitmap);
    for i in 0..256 {
        if freqs[i] > 0 {
            write_varint((freqs[i] - 1) as u64, &mut out);
        }
    }

    for &st in &states {
        out.extend_from_slice(&st.to_le_bytes());
    }

    rev_bytes.reverse();
    out.extend_from_slice(&rev_bytes);

    if out.len() >= n + 1 {
        let mut raw = Vec::with_capacity(1 + n);
        raw.push(MODE_RAW);
        raw.extend_from_slice(input);
        return raw;
    }
    out
}

#[inline]
fn rans_renorm_lane(mut s: u32, stream: &[u8], ptr: &mut usize) -> u32 {
    if s < RANS_L {
        s = (s << 8) | (stream[*ptr] as u32);
        *ptr += 1;
        if s < RANS_L {
            s = (s << 8) | (stream[*ptr] as u32);
            *ptr += 1;
        }
    }
    s
}

fn rans_decode_4x_into(
    input: &[u8],
    expected_len: usize,
    lut: &mut [u32; SCALE as usize],
    out: &mut [u8],
) -> Result<(), IsaError> {
    debug_assert_eq!(out.len(), expected_len);
    if input.is_empty() {
        return Err(IsaError::UnexpectedEof);
    }
    match input[0] {
        MODE_EMPTY => {
            if expected_len != 0 {
                return Err(IsaError::CorruptStream("rANS empty mode length mismatch"));
            }
            Ok(())
        }
        MODE_CONST => {
            if input.len() < 3 {
                return Err(IsaError::UnexpectedEof);
            }
            let sym = input[1];
            let mut cur = 2;
            let len_u64 = read_varint(input, &mut cur)?;
            let len = usize::try_from(len_u64)
                .map_err(|_| IsaError::CorruptStream("rANS const length overflow"))?;
            if len != expected_len {
                return Err(IsaError::CorruptStream("rANS const length mismatch"));
            }
            out.fill(sym);
            Ok(())
        }
        MODE_RAW => {
            let payload = &input[1..];
            if payload.len() != expected_len {
                return Err(IsaError::CorruptStream("rANS raw length mismatch"));
            }
            out.copy_from_slice(payload);
            Ok(())
        }
        MODE_RANS4 => {
            let mut cur = 1;
            let out_len_u64 = read_varint(input, &mut cur)?;
            let out_len = usize::try_from(out_len_u64)
                .map_err(|_| IsaError::CorruptStream("rANS output length overflow"))?;
            if out_len != expected_len {
                return Err(IsaError::CorruptStream("rANS output length mismatch"));
            }
            if cur.checked_add(32).map_or(true, |e| e > input.len()) {
                return Err(IsaError::UnexpectedEof);
            }
            let mut bitmap = [0u8; 32];
            bitmap.copy_from_slice(&input[cur..cur + 32]);
            cur += 32;

            let mut cum: u32 = 0;
            let mut min_freq: u32 = SCALE;
            for sym in 0..256usize {
                if (bitmap[sym >> 3] & (1 << (sym & 7))) != 0 {
                    let raw_f = read_varint(input, &mut cur)?;
                    if raw_f >= (SCALE - 1) as u64 {
                        return Err(IsaError::CorruptStream("invalid rANS frequency table"));
                    }
                    let freq = (raw_f as u32) + 1;
                    if cum + freq > SCALE {
                        return Err(IsaError::CorruptStream("invalid rANS frequency table"));
                    }
                    if freq < min_freq {
                        min_freq = freq;
                    }
                    let start = cum as usize;
                    let end = (cum + freq) as usize;
                    let mut packed = (sym as u32) | (freq << 20);
                    for slot in &mut lut[start..end] {
                        *slot = packed;
                        packed += 1 << 8;
                    }
                    cum += freq;
                }
            }
            if cum != SCALE {
                return Err(IsaError::CorruptStream("rANS frequencies do not sum to 4096"));
            }

            if cur.checked_add(16).map_or(true, |e| e > input.len()) {
                return Err(IsaError::UnexpectedEof);
            }
            let mut s0 = u32::from_le_bytes([input[cur], input[cur + 1], input[cur + 2], input[cur + 3]]);
            let mut s1 = u32::from_le_bytes([input[cur + 4], input[cur + 5], input[cur + 6], input[cur + 7]]);
            let mut s2 = u32::from_le_bytes([input[cur + 8], input[cur + 9], input[cur + 10], input[cur + 11]]);
            let mut s3 = u32::from_le_bytes([input[cur + 12], input[cur + 13], input[cur + 14], input[cur + 15]]);
            cur += 16;

            if (s0 | s1 | s2 | s3) >= (RANS_L << 8)
                || s0 < RANS_L
                || s1 < RANS_L
                || s2 < RANS_L
                || s3 < RANS_L
            {
                return Err(IsaError::CorruptStream("rANS initial state out of range"));
            }

            let stream = &input[cur..];
            let stream_len = stream.len();
            let mut ptr = 0usize;

            let quads = out_len / 4;
            let mut q = 0usize;

            if min_freq >= 16 {
                // Every symbol satisfies freq >= 16 => s_next >= 2048 * 16 = 32768 = RANS_L >> 8,
                // so each lane needs at most 1 refill byte (4 bytes max per quad).
                // Interleave all 4 LUT lookups & multiplies before the parallel prefix-sum refill.
                let fast_chunks = &mut out[..quads * 4];
                let mut iter = fast_chunks.chunks_exact_mut(4);
                while ptr + 4 <= stream_len {
                    let Some(chunk) = iter.next() else {
                        break;
                    };
                    let e0 = lut[(s0 & 0xFFF) as usize];
                    let e1 = lut[(s1 & 0xFFF) as usize];
                    let e2 = lut[(s2 & 0xFFF) as usize];
                    let e3 = lut[(s3 & 0xFFF) as usize];
                    chunk[0] = e0 as u8;
                    chunk[1] = e1 as u8;
                    chunk[2] = e2 as u8;
                    chunk[3] = e3 as u8;
                    let n0 = (e0 >> 20) * (s0 >> 12) + ((e0 >> 8) & 0xFFF);
                    let n1 = (e1 >> 20) * (s1 >> 12) + ((e1 >> 8) & 0xFFF);
                    let n2 = (e2 >> 20) * (s2 >> 12) + ((e2 >> 8) & 0xFFF);
                    let n3 = (e3 >> 20) * (s3 >> 12) + ((e3 >> 8) & 0xFFF);
                    let word = u32::from_le_bytes([
                        stream[ptr],
                        stream[ptr + 1],
                        stream[ptr + 2],
                        stream[ptr + 3],
                    ]);
                    let k0 = (n0 < RANS_L) as u32;
                    let k1 = (n1 < RANS_L) as u32;
                    let k2 = (n2 < RANS_L) as u32;
                    let k3 = (n3 < RANS_L) as u32;
                    let p1 = k0;
                    let p2 = p1 + k1;
                    let p3 = p2 + k2;
                    s0 = if k0 != 0 { (n0 << 8) | (word & 0xFF) } else { n0 };
                    s1 = if k1 != 0 { (n1 << 8) | ((word >> (p1 << 3)) & 0xFF) } else { n1 };
                    s2 = if k2 != 0 { (n2 << 8) | ((word >> (p2 << 3)) & 0xFF) } else { n2 };
                    s3 = if k3 != 0 { (n3 << 8) | ((word >> (p3 << 3)) & 0xFF) } else { n3 };
                    ptr += (p3 + k3) as usize;
                    q += 1;
                }
            } else {
                // General case: interleave all 4 LUT lookups & multiplies so loads overlap,
                // then refill each lane (fast 1-byte check, rare 2nd byte check).
                let fast_chunks = &mut out[..quads * 4];
                let mut iter = fast_chunks.chunks_exact_mut(4);
                while ptr + 8 <= stream_len {
                    let Some(chunk) = iter.next() else {
                        break;
                    };
                    let e0 = lut[(s0 & 0xFFF) as usize];
                    let e1 = lut[(s1 & 0xFFF) as usize];
                    let e2 = lut[(s2 & 0xFFF) as usize];
                    let e3 = lut[(s3 & 0xFFF) as usize];
                    chunk[0] = e0 as u8;
                    chunk[1] = e1 as u8;
                    chunk[2] = e2 as u8;
                    chunk[3] = e3 as u8;
                    let n0 = (e0 >> 20) * (s0 >> 12) + ((e0 >> 8) & 0xFFF);
                    let n1 = (e1 >> 20) * (s1 >> 12) + ((e1 >> 8) & 0xFFF);
                    let n2 = (e2 >> 20) * (s2 >> 12) + ((e2 >> 8) & 0xFFF);
                    let n3 = (e3 >> 20) * (s3 >> 12) + ((e3 >> 8) & 0xFFF);
                    // Only take the 2-byte-per-lane path if any lane falls below RANS_L >> 8.
                    if n0.min(n1).min(n2.min(n3)) >= (RANS_L >> 8) {
                        let word = u32::from_le_bytes([
                            stream[ptr],
                            stream[ptr + 1],
                            stream[ptr + 2],
                            stream[ptr + 3],
                        ]);
                        let k0 = (n0 < RANS_L) as u32;
                        let k1 = (n1 < RANS_L) as u32;
                        let k2 = (n2 < RANS_L) as u32;
                        let k3 = (n3 < RANS_L) as u32;
                        let p1 = k0;
                        let p2 = p1 + k1;
                        let p3 = p2 + k2;
                        s0 = if k0 != 0 { (n0 << 8) | (word & 0xFF) } else { n0 };
                        s1 = if k1 != 0 { (n1 << 8) | ((word >> (p1 << 3)) & 0xFF) } else { n1 };
                        s2 = if k2 != 0 { (n2 << 8) | ((word >> (p2 << 3)) & 0xFF) } else { n2 };
                        s3 = if k3 != 0 { (n3 << 8) | ((word >> (p3 << 3)) & 0xFF) } else { n3 };
                        ptr += (p3 + k3) as usize;
                    } else {
                        s0 = rans_renorm_lane(n0, stream, &mut ptr);
                        s1 = rans_renorm_lane(n1, stream, &mut ptr);
                        s2 = rans_renorm_lane(n2, stream, &mut ptr);
                        s3 = rans_renorm_lane(n3, stream, &mut ptr);
                    }
                    q += 1;
                }
            }

            // Tail quads with exact EOF checks
            while q < quads {
                let base = q * 4;

                let e0 = lut[(s0 & 0xFFF) as usize];
                out[base] = e0 as u8;
                s0 = (e0 >> 20) * (s0 >> 12) + ((e0 >> 8) & 0xFFF);
                while s0 < RANS_L {
                    if ptr >= stream_len {
                        return Err(IsaError::UnexpectedEof);
                    }
                    s0 = (s0 << 8) | (stream[ptr] as u32);
                    ptr += 1;
                }

                let e1 = lut[(s1 & 0xFFF) as usize];
                out[base + 1] = e1 as u8;
                s1 = (e1 >> 20) * (s1 >> 12) + ((e1 >> 8) & 0xFFF);
                while s1 < RANS_L {
                    if ptr >= stream_len {
                        return Err(IsaError::UnexpectedEof);
                    }
                    s1 = (s1 << 8) | (stream[ptr] as u32);
                    ptr += 1;
                }

                let e2 = lut[(s2 & 0xFFF) as usize];
                out[base + 2] = e2 as u8;
                s2 = (e2 >> 20) * (s2 >> 12) + ((e2 >> 8) & 0xFFF);
                while s2 < RANS_L {
                    if ptr >= stream_len {
                        return Err(IsaError::UnexpectedEof);
                    }
                    s2 = (s2 << 8) | (stream[ptr] as u32);
                    ptr += 1;
                }

                let e3 = lut[(s3 & 0xFFF) as usize];
                out[base + 3] = e3 as u8;
                s3 = (e3 >> 20) * (s3 >> 12) + ((e3 >> 8) & 0xFFF);
                while s3 < RANS_L {
                    if ptr >= stream_len {
                        return Err(IsaError::UnexpectedEof);
                    }
                    s3 = (s3 << 8) | (stream[ptr] as u32);
                    ptr += 1;
                }

                q += 1;
            }

            let mut states = [s0, s1, s2, s3];
            for r in 0..(out_len & 3) {
                let st = &mut states[r];
                let e = lut[(*st & 0xFFF) as usize];
                out[quads * 4 + r] = e as u8;
                *st = (e >> 20) * (*st >> 12) + ((e >> 8) & 0xFFF);
                while *st < RANS_L {
                    if ptr >= stream_len {
                        return Err(IsaError::UnexpectedEof);
                    }
                    *st = (*st << 8) | (stream[ptr] as u32);
                    ptr += 1;
                }
            }

            Ok(())
        }
        _ => Err(IsaError::CorruptStream("unknown rANS frame mode")),
    }
}

/// Fast 4-way interleaved L1-table rANS decoder (`Opcode::Rans4x8`).
pub fn rans_decode_4x(input: &[u8], expected_len: usize) -> Result<Vec<u8>, IsaError> {
    if input.is_empty() {
        return Err(IsaError::UnexpectedEof);
    }
    match input[0] {
        MODE_EMPTY => {
            if expected_len != 0 {
                return Err(IsaError::CorruptStream("rANS empty mode length mismatch"));
            }
            Ok(Vec::new())
        }
        MODE_CONST => {
            if input.len() < 3 {
                return Err(IsaError::UnexpectedEof);
            }
            let sym = input[1];
            let mut cur = 2;
            let len_u64 = read_varint(input, &mut cur)?;
            let len = usize::try_from(len_u64)
                .map_err(|_| IsaError::CorruptStream("rANS const length overflow"))?;
            if len != expected_len {
                return Err(IsaError::CorruptStream("rANS const length mismatch"));
            }
            Ok(vec![sym; len])
        }
        MODE_RAW => {
            let payload = &input[1..];
            if payload.len() != expected_len {
                return Err(IsaError::CorruptStream("rANS raw length mismatch"));
            }
            Ok(payload.to_vec())
        }
        MODE_RANS4 => {
            // Check declared out_len before allocating output buffer.
            let mut probe = 1usize;
            let out_len_u64 = read_varint(input, &mut probe)?;
            if out_len_u64 != expected_len as u64 {
                return Err(IsaError::CorruptStream("rANS output length mismatch"));
            }
            let mut lut = [0u32; SCALE as usize];
            let mut out = vec![0u8; expected_len];
            rans_decode_4x_into(input, expected_len, &mut lut, &mut out)?;
            Ok(out)
        }
        _ => Err(IsaError::CorruptStream("unknown rANS frame mode")),
    }
}

// ---------------------------------------------------------------------------
// 0x12: Order-1 16-Context Bucketed 4-Way rANS (`Opcode::ContextRans`)
// ---------------------------------------------------------------------------

/// Encode `input` by routing each byte into one of 16 Order-1 `prev_byte` context buckets
/// (`mode = 0` HighNibble, `1` Lex16 UTF-8/XML/Prose, `2` SignedMag16 residuals) and encoding
/// each non-empty bucket with 4-way interleaved `Rans4x8`.
pub fn context_rans_encode(input: &[u8], mode: u8) -> Vec<u8> {
    if input.is_empty() {
        return vec![0, 0];
    }
    let tab = context_table_for_mode(mode);
    let mut counts = [0usize; 16];
    let mut prev = 0u8;
    for &b in input {
        counts[tab[prev as usize] as usize] += 1;
        prev = b;
    }

    let mut offsets = [0usize; 16];
    let mut sum = 0usize;
    for c in 0..16 {
        offsets[c] = sum;
        sum += counts[c];
    }
    let mut arena = vec![0u8; sum];
    let mut cursors = offsets;
    prev = 0u8;
    for &b in input {
        let c = tab[prev as usize] as usize;
        arena[cursors[c]] = b;
        cursors[c] += 1;
        prev = b;
    }

    let mut active_mask: u16 = 0;
    let mut encoded_buckets: [Vec<u8>; 16] = core::array::from_fn(|_| Vec::new());
    let mut total_payload = 2usize;
    for c in 0..16 {
        if counts[c] > 0 {
            active_mask |= 1u16 << c;
            let comp = rans_encode_4x(&arena[offsets[c]..offsets[c] + counts[c]]);
            total_payload += 10 + comp.len();
            encoded_buckets[c] = comp;
        }
    }

    let mut out = Vec::with_capacity(total_payload);
    out.extend_from_slice(&active_mask.to_le_bytes());
    for c in 0..16 {
        if (active_mask & (1u16 << c)) != 0 {
            write_varint(counts[c] as u64, &mut out);
            write_varint(encoded_buckets[c].len() as u64, &mut out);
            out.extend_from_slice(&encoded_buckets[c]);
        }
    }
    out
}

/// Decode an Order-1 16-context bucketed `ContextRans` (`0x12`) stream in linear `O(N)` time.
pub fn context_rans_decode(input: &[u8], mode: u8, expected_len: usize) -> Result<Vec<u8>, IsaError> {
    if input.len() < 2 {
        return Err(IsaError::UnexpectedEof);
    }
    let active_mask = u16::from_le_bytes([input[0], input[1]]);
    if expected_len == 0 {
        if active_mask != 0 {
            return Err(IsaError::CorruptStream("non-zero mask on empty ContextRans"));
        }
        return Ok(Vec::new());
    }

    let mut cur = 2usize;
    let mut ranges = [(0usize, 0usize); 16]; // (comp_start, comp_len)
    let mut raw_lens = [0usize; 16];
    let mut starts = [0usize; 16];
    let mut ends = [0usize; 16];
    let mut sum_raw = 0usize;

    for c in 0..16 {
        if (active_mask & (1u16 << c)) != 0 {
            let raw_len = usize::try_from(read_varint(input, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("ContextRans raw_len overflow"))?;
            let comp_len = usize::try_from(read_varint(input, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("ContextRans comp_len overflow"))?;
            let end = cur.checked_add(comp_len).ok_or(IsaError::UnexpectedEof)?;
            if end > input.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let next_sum = sum_raw
                .checked_add(raw_len)
                .ok_or(IsaError::CorruptStream("ContextRans length overflow"))?;
            if next_sum > expected_len {
                return Err(IsaError::CorruptStream("ContextRans bucket sum exceeds out_len"));
            }
            ranges[c] = (cur, comp_len);
            raw_lens[c] = raw_len;
            starts[c] = sum_raw;
            ends[c] = next_sum;
            sum_raw = next_sum;
            cur = end;
        }
    }

    if sum_raw != expected_len {
        return Err(IsaError::CorruptStream("ContextRans total length mismatch"));
    }

    let mut arena = vec![0u8; expected_len];
    let mut lut = [0u32; SCALE as usize];
    for c in 0..16 {
        if (active_mask & (1u16 << c)) != 0 {
            let (cs, cl) = ranges[c];
            rans_decode_4x_into(&input[cs..cs + cl], raw_lens[c], &mut lut, &mut arena[starts[c]..ends[c]])?;
        }
    }

    let tab = context_table_for_mode(mode);
    let mut cursors = starts;
    let mut out = vec![0u8; expected_len];
    let mut prev = 0u8;

    for slot in &mut out {
        let c = tab[prev as usize] as usize;
        let p = cursors[c];
        if p >= ends[c] {
            return Err(IsaError::CorruptStream("ContextRans bucket cursor overrun"));
        }
        let b = arena[p];
        cursors[c] = p + 1;
        *slot = b;
        prev = b;
    }

    Ok(out)
}

/// Multi-bucket rANS helper used by `Opcode::DctSpatial` (`0x13`) to pack `K` independent
/// context sub-streams (`K <= 32`) into a single self-framing byte buffer.
pub fn pack_multi_rans_buckets(buckets: &[Vec<u8>]) -> Vec<u8> {
    debug_assert!(buckets.len() <= 32);
    let mut mask: u32 = 0;
    for (i, b) in buckets.iter().enumerate() {
        if !b.is_empty() {
            mask |= 1u32 << i;
        }
    }
    let mut out = Vec::new();
    write_varint(buckets.len() as u64, &mut out);
    out.extend_from_slice(&mask.to_le_bytes());
    for (i, b) in buckets.iter().enumerate() {
        if (mask & (1u32 << i)) != 0 {
            let comp = rans_encode_4x(b);
            write_varint(b.len() as u64, &mut out);
            write_varint(comp.len() as u64, &mut out);
            out.extend_from_slice(&comp);
        }
    }
    out
}

pub(crate) fn unpack_multi_rans_arena16(
    input: &[u8],
    max_raw_total: usize,
) -> Result<(Vec<u8>, [usize; 16], [usize; 16]), IsaError> {
    let mut cur = 0usize;
    let count = usize::try_from(read_varint(input, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("invalid multi-rANS bucket count"))?;
    if count != 16 || cur.checked_add(4).map_or(true, |e| e > input.len()) {
        return Err(IsaError::CorruptStream("invalid multi-rANS bucket header"));
    }
    let mask = u32::from_le_bytes([input[cur], input[cur + 1], input[cur + 2], input[cur + 3]]);
    cur += 4;
    if (mask & !0xFFFF) != 0 {
        return Err(IsaError::CorruptStream("invalid multi-rANS 16-bucket mask"));
    }

    let mut comp_ranges = [(0usize, 0usize); 16];
    let mut raw_lens = [0usize; 16];
    let mut starts = [0usize; 16];
    let mut ends = [0usize; 16];
    let mut sum_raw = 0usize;
    for i in 0..16 {
        if (mask & (1u32 << i)) != 0 {
            let raw_len = usize::try_from(read_varint(input, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("multi-rANS raw_len overflow"))?;
            let comp_len = usize::try_from(read_varint(input, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("multi-rANS comp_len overflow"))?;
            let end = cur.checked_add(comp_len).ok_or(IsaError::UnexpectedEof)?;
            if end > input.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let next_sum = sum_raw
                .checked_add(raw_len)
                .ok_or(IsaError::CorruptStream("multi-rANS total length overflow"))?;
            if next_sum > max_raw_total {
                return Err(IsaError::CorruptStream("multi-rANS literals exceed expected_len"));
            }
            comp_ranges[i] = (cur, comp_len);
            raw_lens[i] = raw_len;
            starts[i] = sum_raw;
            ends[i] = next_sum;
            sum_raw = next_sum;
            cur = end;
        }
    }

    let mut arena = vec![0u8; sum_raw];
    let mut lut = [0u32; SCALE as usize];
    for i in 0..16 {
        if (mask & (1u32 << i)) != 0 {
            let (cs, cl) = comp_ranges[i];
            rans_decode_4x_into(&input[cs..cs + cl], raw_lens[i], &mut lut, &mut arena[starts[i]..ends[i]])?;
        }
    }
    Ok((arena, starts, ends))
}

pub fn unpack_multi_rans_buckets(input: &[u8], expected_count: usize) -> Result<Vec<Vec<u8>>, IsaError> {
    let mut cur = 0usize;
    let count = usize::try_from(read_varint(input, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("invalid multi-rANS bucket header"))?;
    if count != expected_count || count > 32 || cur.checked_add(4).map_or(true, |e| e > input.len()) {
        return Err(IsaError::CorruptStream("invalid multi-rANS bucket header"));
    }
    let mask = u32::from_le_bytes([input[cur], input[cur + 1], input[cur + 2], input[cur + 3]]);
    cur += 4;
    let mut lut = [0u32; SCALE as usize];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        if (mask & (1u32 << i)) != 0 {
            let raw_len = usize::try_from(read_varint(input, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("multi-rANS raw_len overflow"))?;
            let comp_len = usize::try_from(read_varint(input, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("multi-rANS comp_len overflow"))?;
            let end = cur.checked_add(comp_len).ok_or(IsaError::UnexpectedEof)?;
            if end > input.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let mut bucket = vec![0u8; raw_len];
            rans_decode_4x_into(&input[cur..end], raw_len, &mut lut, &mut bucket)?;
            out.push(bucket);
            cur = end;
        } else {
            out.push(Vec::new());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_enc_sym_matches_division_for_all_freqs() {
        for freq in 1u16..=4095 {
            let f = freq as u32;
            let sym = make_enc_sym(freq, 17);
            let x_max = ((RANS_L >> SCALE_BITS) << 8) * f;
            let samples = [
                0u32,
                1,
                f.saturating_sub(1),
                f,
                f + 1,
                RANS_L.min(x_max - 1),
                x_max / 2,
                x_max.saturating_sub(f),
                x_max.saturating_sub(2),
                x_max - 1,
            ];
            for x in samples {
                let q = (((x as u64).wrapping_mul(sym.rcp_m)) >> sym.rcp_sh) as u32;
                let got = x + q * (sym.inv_f as u32) + (sym.start as u32);
                let expected = ((x / f) << SCALE_BITS) + (x % f) + 17;
                assert_eq!(got, expected, "freq={freq} x={x}");
            }
        }
    }

    #[test]
    fn rans_empty_tiny_const_and_min_freq_paths() {
        // Empty
        let e = rans_encode_4x(&[]);
        assert_eq!(rans_decode_4x(&e, 0).unwrap(), Vec::<u8>::new());
        assert!(rans_decode_4x(&e, 1).is_err());

        // Tiny (1..32 bytes)
        for len in 1..=35 {
            let data: Vec<u8> = (0..len).map(|i| (i * 7 + 3) as u8).collect();
            let enc = rans_encode_4x(&data);
            assert_eq!(rans_decode_4x(&enc, len).unwrap(), data);
        }

        // Const
        let cdata = vec![0xABu8; 5000];
        let cenc = rans_encode_4x(&cdata);
        assert_eq!(cenc[0], MODE_CONST);
        assert_eq!(rans_decode_4x(&cenc, cdata.len()).unwrap(), cdata);

        // min_freq >= 16 (4 balanced symbols -> each freq ~1024)
        let flat: Vec<u8> = (0..16384).map(|i| (i & 3) as u8).collect();
        let fenc = rans_encode_4x(&flat);
        assert_eq!(fenc[0], MODE_RANS4);
        assert_eq!(rans_decode_4x(&fenc, flat.len()).unwrap(), flat);

        // min_freq < 16 (rare symbol freq=1)
        let mut skewed = vec![b'A'; 8192];
        skewed[17] = b'Z';
        let senc = rans_encode_4x(&skewed);
        assert_eq!(senc[0], MODE_RANS4);
        assert_eq!(rans_decode_4x(&senc, skewed.len()).unwrap(), skewed);

        for mode in [CTX_MODE_HI4, CTX_MODE_LEX16, CTX_MODE_MAG16] {
            let ce = context_rans_encode(&[], mode);
            assert_eq!(context_rans_decode(&ce, mode, 0).unwrap(), Vec::<u8>::new());
            let ce2 = context_rans_encode(&skewed, mode);
            assert_eq!(context_rans_decode(&ce2, mode, skewed.len()).unwrap(), skewed);
        }
    }

    #[test]
    fn rans_and_context_rans_reject_corrupt_inputs() {
        assert!(rans_decode_4x(&[], 0).is_err());
        assert!(rans_decode_4x(&[0x99], 0).is_err());

        // Construct valid MODE_RANS4 then corrupt initial state below RANS_L and above upper bound.
        let data: Vec<u8> = (0..4096).map(|i| (i % 10) as u8).collect();
        let mut enc = rans_encode_4x(&data);
        assert_eq!(enc[0], MODE_RANS4);
        // Header: 1 mode + varint(4096)=2 + 32 bitmap + 10 freqs (1-2 bytes each); patch states right after.
        let mut cur = 1usize;
        let _ = read_varint(&enc, &mut cur).unwrap();
        let bm = enc[cur..cur + 32].to_vec();
        cur += 32;
        for sym in 0..256usize {
            if (bm[sym >> 3] & (1 << (sym & 7))) != 0 {
                let _ = read_varint(&enc, &mut cur).unwrap();
            }
        }
        let mut bad_low = enc.clone();
        bad_low[cur..cur + 4].copy_from_slice(&(RANS_L - 1).to_le_bytes());
        assert!(rans_decode_4x(&bad_low, data.len()).is_err());

        let mut bad_high = enc.clone();
        bad_high[cur..cur + 4].copy_from_slice(&(RANS_L << 8).to_le_bytes());
        assert!(rans_decode_4x(&bad_high, data.len()).is_err());

        // Wrong expected length
        assert!(rans_decode_4x(&enc, data.len() + 1).is_err());
        // Truncated stream
        enc.truncate(enc.len() - 4);
        assert!(rans_decode_4x(&enc, data.len()).is_err());

        // Non-zero mask on empty ContextRans
        assert!(context_rans_decode(&[1, 0], 0, 0).is_err());
        // Overflowing raw_len in ContextRans
        let mut bad_ctx = vec![1u8, 0u8];
        write_varint(u64::MAX, &mut bad_ctx);
        write_varint(0, &mut bad_ctx);
        assert!(context_rans_decode(&bad_ctx, 0, 10).is_err());
        // Overflowing multi-rANS arena
        let mut bad_multi = Vec::new();
        write_varint(16, &mut bad_multi);
        bad_multi.extend_from_slice(&1u32.to_le_bytes());
        write_varint(u64::MAX, &mut bad_multi);
        write_varint(0, &mut bad_multi);
        assert!(unpack_multi_rans_arena16(&bad_multi, 1024).is_err());
    }
}
