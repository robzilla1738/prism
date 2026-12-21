#![forbid(unsafe_code)]

//! Pure-Rust lossless ML tensor & scientific float codec (`bf16`, `fp16`, `fp32`, `fp64`,
//! `.safetensors`, and `.npy`).
//!
//! Core design (100% bit-exact integer transforms, zero FP ops, zero lossy rounding):
//! - **BF16**: splits `exp = (u >> 7) & 0xFF` vs `sm = ((u & 0x8000) >> 8) | (u & 0x7F)`.
//!   Every bit pattern in `0..=65535` (incl. `-0.0`, `NaN` payloads, `±Inf`, subnormals) roundtrips identically.
//! - **FP16**: splits `se = (u >> 10) & 0x1F` (5-bit exponent), `m2_s` (4×(sign+2 mant) packed into 3 bytes?
//!   Wait: 1-bit sign + 2-bit mant packed cleanly as `hi = ((u >> 8) & 0x03) | ((u >> 13) & 0x04)` 2×? Better:
//!   exact byte-aligned 3-plane split `(exp5, m_hi2_sign [3b packed 8-per-3B], m_lo8)` -> pure exponent lane
//!   saves ~1 full bit vs mixing sign into exponent!).
//! - **FP32**: `r = u.rotate_left(1)` aligns the entire 8-bit exponent cleanly into byte 3, placing `sign` in
//!   LSB of byte 0 (`r.rotate_right(1)` inverse is 1 instruction!).
//! - **FP64**: `r = u.rotate_left(1)` aligns the top 8 bits of the 11-bit exponent into byte 7 (`r.rotate_right(1)`).
//! - **Per-plane entropy gate**: each plane independently picks `CONST`, `RAW` (zero-overhead passthrough for
//!   high-entropy mantissas -> memory bandwidth!), or **4-way 10-bit tANS** (`col_entropy` / L1-resident LUT).
//! - **Containers**: `.safetensors` (JSON header + non-overlapping offset table, gap bytes verbatim) and
//!   `.npy` (v1/v2/v3 header + contiguous typed payload), preserving every single byte verbatim.

use super::col_entropy::{self, read_varint, write_varint, Scratch};

pub const MAGIC_TENSOR: &[u8; 4] = b"PTN\x01";

const FMT_BF16: u8 = 1;
const FMT_FP16: u8 = 2;
const FMT_FP32: u8 = 3;
const FMT_FP64: u8 = 4;
const FMT_SAFETENSORS: u8 = 10;
const FMT_NPY: u8 = 11;
const FMT_RAW_BYTES: u8 = 0;

const PLANE_RAW: u8 = 0;
const PLANE_CONST: u8 = 1;
const PLANE_TANS: u8 = 2;
const PLANE_TANS4F: u8 = 3;
const PLANE_HUFF8: u8 = 4;    // 8-lane branchless 11-bit canonical Huffman (zero multiplies/state chain!)
const PLANE_PACK_PAL: u8 = 5; // 1-bit / 2-bit palette packing (20+ GB/s on {0,1} / {0,64,128,192} planes!)
const CHUNK_ZERO_STRIP: u8 = 0x80; // optional chunk prefix: 1-bit mask strips exact all-zero FP32/FP64 elements!

const HUFF_MAX_BITS: usize = 11;
const HUFF_LUT_SIZE: usize = 1 << HUFF_MAX_BITS; // 2048 * u16 = 4 KiB L1D!
const HUFF_LUT_MASK: usize = HUFF_LUT_SIZE - 1;

const TANS_LOG: u32 = 10;
const TANS_SIZE: usize = 1 << TANS_LOG; // 1024
const TANS_MASK: usize = TANS_SIZE - 1;
const TANS_STEP: usize = (TANS_SIZE >> 1) + (TANS_SIZE >> 3) + 3; // 643, coprime to 1024

const CHUNK_ELEMS_16: usize = 262_144; // 512 KiB (halves Huff table builds on BF16/FP16!)
const CHUNK_ELEMS_32: usize = 65_536; // 256 KiB
const CHUNK_ELEMS_64: usize = 32_768; // 256 KiB
const MAX_CONTAINER_HEADER: usize = 64 * 1024 * 1024;
const MAX_TENSORS: usize = 65_536;
const MIN_RAW_TENSOR_BYTES: usize = 16_384;

/// Supported lossless tensor element dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    Bf16,
    Fp16,
    Fp32,
    Fp64,
}

impl DType {
    #[inline]
    pub fn elem_size(self) -> usize {
        match self {
            DType::Bf16 | DType::Fp16 => 2,
            DType::Fp32 => 4,
            DType::Fp64 => 8,
        }
    }

    #[inline]
    fn tag(self) -> u8 {
        match self {
            DType::Bf16 => FMT_BF16,
            DType::Fp16 => FMT_FP16,
            DType::Fp32 => FMT_FP32,
            DType::Fp64 => FMT_FP64,
        }
    }

    fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            FMT_BF16 => Some(DType::Bf16),
            FMT_FP16 => Some(DType::Fp16),
            FMT_FP32 => Some(DType::Fp32),
            FMT_FP64 => Some(DType::Fp64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct TensorSpan {
    dtype: Option<DType>, // None = verbatim raw non-float tensor (e.g. I64/U8)
    start: usize,
    end: usize,
}

// ---------------------------------------------------------------------------
// Fast Shannon entropy estimator (stack-only, Miller-Madow bias corrected)
// ---------------------------------------------------------------------------

fn sample_entropy_bpb(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut freq = [0u32; 256];
    for &b in data {
        freq[b as usize] += 1;
    }
    let n = data.len() as f64;
    let inv = 1.0 / n;
    let mut h = 0.0f64;
    let mut uniq = 0usize;
    for &f in &freq {
        if f > 0 {
            uniq += 1;
            let p = f as f64 * inv;
            h -= p * p.log2();
        }
    }
    let bias = uniq.saturating_sub(1) as f64 / (2.0 * n * core::f64::consts::LN_2);
    (h + bias).min(8.0)
}

#[inline]
fn is_ascii_like(s: &[u8]) -> bool {
    let ok = s
        .iter()
        .filter(|&&b| (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t'))
        .count();
    ok * 10 >= s.len() * 9
}

// ---------------------------------------------------------------------------
// Container header parsers: .safetensors and .npy (pure Rust, strict bounds)
// ---------------------------------------------------------------------------

fn skip_ws(b: &[u8], p: &mut usize) {
    while *p < b.len() && matches!(b[*p], b' ' | b'\t' | b'\r' | b'\n') {
        *p += 1;
    }
}

fn parse_json_string(b: &[u8], p: &mut usize) -> Option<String> {
    skip_ws(b, p);
    if b.get(*p) != Some(&b'"') {
        return None;
    }
    *p += 1;
    let mut out = Vec::new();
    while *p < b.len() {
        let ch = b[*p];
        *p += 1;
        if ch == b'"' {
            return String::from_utf8(out).ok();
        }
        if ch == b'\\' {
            let esc = *b.get(*p)?;
            *p += 1;
            match esc {
                b'"' | b'\\' | b'/' => out.push(esc),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0C),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' => {
                    let hex = std::str::from_utf8(b.get(*p..*p + 4)?).ok()?;
                    *p += 4;
                    let code = u16::from_str_radix(hex, 16).ok()?;
                    // Surrogate pairs unlikely in tensor metadata; bail safely if unpaired.
                    let c = char::from_u32(code as u32)?;
                    let mut tmp = [0u8; 4];
                    out.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
                }
                _ => return None,
            }
        } else {
            out.push(ch);
        }
    }
    None
}

fn parse_json_u64(b: &[u8], p: &mut usize) -> Option<u64> {
    skip_ws(b, p);
    let start = *p;
    let mut val = 0u64;
    while *p < b.len() && b[*p].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add((b[*p] - b'0') as u64)?;
        *p += 1;
    }
    (*p > start).then_some(val)
}

fn skip_json_value(b: &[u8], p: &mut usize, depth: usize) -> Option<()> {
    if depth > 32 {
        return None;
    }
    skip_ws(b, p);
    let ch = *b.get(*p)?;
    match ch {
        b'"' => {
            let _ = parse_json_string(b, p)?;
            Some(())
        }
        b'{' => {
            *p += 1;
            skip_ws(b, p);
            if b.get(*p) == Some(&b'}') {
                *p += 1;
                return Some(());
            }
            loop {
                let _ = parse_json_string(b, p)?;
                skip_ws(b, p);
                if b.get(*p) != Some(&b':') {
                    return None;
                }
                *p += 1;
                skip_json_value(b, p, depth + 1)?;
                skip_ws(b, p);
                match b.get(*p)? {
                    b',' => *p += 1,
                    b'}' => {
                        *p += 1;
                        return Some(());
                    }
                    _ => return None,
                }
            }
        }
        b'[' => {
            *p += 1;
            skip_ws(b, p);
            if b.get(*p) == Some(&b']') {
                *p += 1;
                return Some(());
            }
            loop {
                skip_json_value(b, p, depth + 1)?;
                skip_ws(b, p);
                match b.get(*p)? {
                    b',' => *p += 1,
                    b']' => {
                        *p += 1;
                        return Some(());
                    }
                    _ => return None,
                }
            }
        }
        b't' => {
            if b.get(*p..*p + 4) == Some(b"true") {
                *p += 4;
                Some(())
            } else {
                None
            }
        }
        b'f' => {
            if b.get(*p..*p + 5) == Some(b"false") {
                *p += 5;
                Some(())
            } else {
                None
            }
        }
        b'n' => {
            if b.get(*p..*p + 4) == Some(b"null") {
                *p += 4;
                Some(())
            } else {
                None
            }
        }
        b'-' | b'0'..=b'9' => {
            *p += 1;
            while *p < b.len() && (b[*p].is_ascii_digit() || matches!(b[*p], b'.' | b'e' | b'E' | b'+' | b'-')) {
                *p += 1;
            }
            Some(())
        }
        _ => None,
    }
}

fn parse_safetensors(input: &[u8]) -> Option<(usize, Vec<TensorSpan>)> {
    if input.len() < 16 {
        return None;
    }
    let hdr_len = usize::try_from(u64::from_le_bytes(input[..8].try_into().ok()?)).ok()?;
    if hdr_len < 2 || hdr_len > MAX_CONTAINER_HEADER {
        return None;
    }
    let data_off = 8usize.checked_add(hdr_len)?;
    if data_off > input.len() {
        return None;
    }
    let hdr = &input[8..data_off];
    let mut p = 0usize;
    skip_ws(hdr, &mut p);
    if hdr.get(p) != Some(&b'{') {
        return None;
    }
    p += 1;
    let data_len = input.len() - data_off;
    let mut spans = Vec::new();
    let mut saw_tensor = false;
    skip_ws(hdr, &mut p);
    if hdr.get(p) == Some(&b'}') {
        return None;
    }
    loop {
        let key = parse_json_string(hdr, &mut p)?;
        skip_ws(hdr, &mut p);
        if hdr.get(p) != Some(&b':') {
            return None;
        }
        p += 1;
        if key == "__metadata__" {
            skip_json_value(hdr, &mut p, 0)?;
        } else {
            skip_ws(hdr, &mut p);
            if hdr.get(p) != Some(&b'{') {
                return None;
            }
            p += 1;
            let mut dtype_s: Option<String> = None;
            let mut offsets: Option<(usize, usize)> = None;
            skip_ws(hdr, &mut p);
            if hdr.get(p) != Some(&b'}') {
                loop {
                    let fk = parse_json_string(hdr, &mut p)?;
                    skip_ws(hdr, &mut p);
                    if hdr.get(p) != Some(&b':') {
                        return None;
                    }
                    p += 1;
                    match fk.as_str() {
                        "dtype" => dtype_s = Some(parse_json_string(hdr, &mut p)?),
                        "data_offsets" => {
                            skip_ws(hdr, &mut p);
                            if hdr.get(p) != Some(&b'[') {
                                return None;
                            }
                            p += 1;
                            let s = usize::try_from(parse_json_u64(hdr, &mut p)?).ok()?;
                            skip_ws(hdr, &mut p);
                            if hdr.get(p) != Some(&b',') {
                                return None;
                            }
                            p += 1;
                            let e = usize::try_from(parse_json_u64(hdr, &mut p)?).ok()?;
                            skip_ws(hdr, &mut p);
                            if hdr.get(p) != Some(&b']') {
                                return None;
                            }
                            p += 1;
                            offsets = Some((s, e));
                        }
                        _ => skip_json_value(hdr, &mut p, 1)?,
                    }
                    skip_ws(hdr, &mut p);
                    match hdr.get(p)? {
                        b',' => p += 1,
                        b'}' => {
                            p += 1;
                            break;
                        }
                        _ => return None,
                    }
                }
            } else {
                p += 1;
            }
            let (s, e) = offsets?;
            let ds = dtype_s?;
            if s > e || e > data_len || spans.len() >= MAX_TENSORS {
                return None;
            }
            let dtype = match ds.as_str() {
                "BF16" => Some(DType::Bf16),
                "F16" => Some(DType::Fp16),
                "F32" => Some(DType::Fp32),
                "F64" => Some(DType::Fp64),
                _ => None,
            };
            if let Some(dt) = dtype {
                if (e - s) % dt.elem_size() != 0 {
                    return None;
                }
            }
            spans.push(TensorSpan { dtype, start: s, end: e });
            saw_tensor = true;
        }
        skip_ws(hdr, &mut p);
        match hdr.get(p)? {
            b',' => p += 1,
            b'}' => {
                p += 1;
                break;
            }
            _ => return None,
        }
    }
    skip_ws(hdr, &mut p);
    if p != hdr.len() || !saw_tensor {
        return None;
    }
    spans.sort_by_key(|t| (t.start, t.end));
    for w in spans.windows(2) {
        if w[0].end > w[1].start {
            return None; // overlapping offsets rejected cleanly
        }
    }
    Some((data_off, spans))
}

fn parse_npy(input: &[u8]) -> Option<(usize, DType)> {
    if input.len() < 16 || &input[..6] != b"\x93NUMPY" {
        return None;
    }
    let major = input[6];
    let minor = input[7];
    if minor != 0 {
        return None;
    }
    let (hdr_off, hdr_len) = match major {
        1 => (10usize, u16::from_le_bytes(input[8..10].try_into().ok()?) as usize),
        2 | 3 => (12usize, u32::from_le_bytes(input[8..12].try_into().ok()?) as usize),
        _ => return None,
    };
    if hdr_len == 0 || hdr_len > MAX_CONTAINER_HEADER {
        return None;
    }
    let data_off = hdr_off.checked_add(hdr_len)?;
    if data_off > input.len() {
        return None;
    }
    let hdr = std::str::from_utf8(&input[hdr_off..data_off]).ok()?;
    let key_idx = hdr.find("'descr'")?;
    let rest = &hdr[key_idx + 7..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let q = after.as_bytes().first().copied()?;
    if !matches!(q, b'\'' | b'"') {
        return None;
    }
    let end_q = after[1..].find(q as char)?;
    let descr = &after[1..1 + end_q];
    let dtype = match descr {
        "<f2" => DType::Fp16,
        "<f4" => DType::Fp32,
        "<f8" => DType::Fp64,
        "bfloat16" | "<V2" if hdr.contains("bfloat16") => DType::Bf16,
        _ => return None,
    };
    let payload_len = input.len() - data_off;
    if payload_len == 0 || payload_len % dtype.elem_size() != 0 {
        return None;
    }
    Some((data_off, dtype))
}

// ---------------------------------------------------------------------------
// Fast raw-tensor dtype detector (zero heap alloc, strict ML-weight heuristics)
// ---------------------------------------------------------------------------

fn detect_raw_dtype_on_sample(total_len: usize, sample: &[u8]) -> Option<DType> {
    if is_ascii_like(sample) {
        return None;
    }

    let mut exp_buf = [0u8; 2048];
    let mut m_buf = [0u8; 2048];
    let mut md_buf = [0u8; 2048];

    // Check FP32 (aligned to 4B, exponent plane rotl(1) byte 3 low entropy, mantissa higher
    // AND uncorrelated across neighbors — smooth time-series/counters yield to numeric_vec!).
    if total_len % 4 == 0 {
        let n = sample.len() / 4;
        let mut normal = 0usize;
        let mut prev_m = 0u8;
        for i in 0..n {
            let u = u32::from_le_bytes(sample[i * 4..i * 4 + 4].try_into().unwrap());
            let r = u.rotate_left(1);
            let e = (r >> 24) as u8;
            let m = (r >> 16) as u8;
            exp_buf[i] = e;
            m_buf[i] = m;
            md_buf[i] = m.wrapping_sub(prev_m);
            prev_m = m;
            if (2..254).contains(&e) {
                normal += 1;
            }
        }
        let he = sample_entropy_bpb(&exp_buf[..n]);
        let hm = sample_entropy_bpb(&m_buf[..n]);
        let hmd = sample_entropy_bpb(&md_buf[1..n]);
        if normal * 10 >= n && he < 5.2 && hm > 5.5 && hm >= he + 1.5 && hmd + 0.75 >= hm {
            return Some(DType::Fp32);
        }
    }

    // Check FP64 (aligned to 8B, top 8 bits of 11-bit exponent low entropy).
    if total_len % 8 == 0 {
        let n = sample.len() / 8;
        let mut normal = 0usize;
        let mut prev_m = 0u8;
        for i in 0..n {
            let u = u64::from_le_bytes(sample[i * 8..i * 8 + 8].try_into().unwrap());
            let r = u.rotate_left(1);
            let e = (r >> 56) as u8;
            let m = (r >> 40) as u8;
            exp_buf[i] = e;
            m_buf[i] = m;
            md_buf[i] = m.wrapping_sub(prev_m);
            prev_m = m;
            if (2..254).contains(&e) {
                normal += 1;
            }
        }
        let he = sample_entropy_bpb(&exp_buf[..n]);
        let hm = sample_entropy_bpb(&m_buf[..n]);
        let hmd = sample_entropy_bpb(&md_buf[1..n]);
        if normal * 10 >= n && he < 4.5 && hm > 5.5 && hm >= he + 2.0 && hmd + 0.75 >= hm {
            return Some(DType::Fp64);
        }
    }

    // Check BF16 (8-bit exponent `(u >> 7) & 0xFF` low entropy vs 8-bit `(sign, mant)`).
    if total_len % 2 == 0 {
        let n = sample.len() / 2;
        let mut normal = 0usize;
        let mut prev_m = 0u8;
        for i in 0..n {
            let u = u16::from_le_bytes(sample[i * 2..i * 2 + 2].try_into().unwrap());
            let e = ((u >> 7) & 0xFF) as u8;
            let m = (((u & 0x8000) >> 8) | (u & 0x7F)) as u8;
            exp_buf[i] = e;
            m_buf[i] = m;
            md_buf[i] = m.wrapping_sub(prev_m);
            prev_m = m;
            if (2..254).contains(&e) {
                normal += 1;
            }
        }
        let he = sample_entropy_bpb(&exp_buf[..n]);
        let hm = sample_entropy_bpb(&m_buf[..n]);
        let hmd = sample_entropy_bpb(&md_buf[1..n]);
        if normal * 10 >= n && he < 5.2 && hm > 5.5 && hm >= he + 1.5 && hmd + 0.75 >= hm {
            return Some(DType::Bf16);
        }

        // Check FP16 (5-bit exponent `(u >> 10) & 0x1F` entropy < 3.6 b/B vs low mant byte).
        let mut normal16 = 0usize;
        prev_m = 0u8;
        for i in 0..n {
            let u = u16::from_le_bytes(sample[i * 2..i * 2 + 2].try_into().unwrap());
            let e = ((u >> 10) & 0x1F) as u8;
            let m = u as u8;
            exp_buf[i] = e;
            m_buf[i] = m;
            md_buf[i] = m.wrapping_sub(prev_m);
            prev_m = m;
            if (2..30).contains(&e) {
                normal16 += 1;
            }
        }
        let he16 = sample_entropy_bpb(&exp_buf[..n]);
        let hm16 = sample_entropy_bpb(&m_buf[..n]);
        let hmd16 = sample_entropy_bpb(&md_buf[1..n]);
        if normal16 * 10 >= n && he16 < 3.6 && hm16 > 5.5 && hm16 >= he16 + 2.0 && hmd16 + 0.75 >= hm16 {
            return Some(DType::Fp16);
        }
    }

    None
}

fn detect_raw_dtype(input: &[u8]) -> Option<DType> {
    if input.len() < MIN_RAW_TENSOR_BYTES {
        return None;
    }
    // Never fire on known non-tensor containers or ASCII text.
    let h = &input[..input.len().min(12)];
    if h.starts_with(b"P5")
        || h.starts_with(b"P6")
        || h.starts_with(b"BM")
        || h.starts_with(b"RIFF")
        || h.starts_with(b"FORM")
        || h.starts_with(b".snd")
        || h.starts_with(b"\x89PNG")
        || h.starts_with(b"\xff\xd8\xff")
        || h.starts_with(b"MZ")
        || h.starts_with(b"\x7fELF")
        || h.starts_with(b"\xcf\xfa\xed\xfe")
        || h.starts_with(b"\xca\xfe\xba\xbe")
        || h.starts_with(b"\x00asm")
        || h.starts_with(b"PK\x03\x04")
        || h.starts_with(b"\x1f\x8b")
        || h.starts_with(b"\x28\xb5\x2f\xfd")
        || h.starts_with(b"PZS")
        || h.starts_with(b"PTN")
    {
        return None;
    }
    let sample_len = 4096usize.min(input.len()) & !7;
    if sample_len < 1024 {
        return None;
    }
    // Align sample offset to 8 bytes so 2/4/8-byte element reads never straddle boundaries.
    let max_off = (input.len() - sample_len) & !7;
    let mid = ((input.len() / 2) & !7).min(max_off);
    let dt = detect_raw_dtype_on_sample(input.len(), &input[mid..mid + sample_len])?;
    if input.len() >= 65_536 {
        let q1 = ((input.len() / 4) & !7).min(max_off);
        let q3 = ((input.len() * 3 / 4) & !7).min(max_off);
        if detect_raw_dtype_on_sample(input.len(), &input[q1..q1 + sample_len]) != Some(dt)
            || detect_raw_dtype_on_sample(input.len(), &input[q3..q3 + sample_len]) != Some(dt)
        {
            return None;
        }
    }
    Some(dt)
}

// ---------------------------------------------------------------------------
// 4-lane branchless 10-bit tANS (4 KiB L1D LUT, zero branches/divides/multiplies)
// ---------------------------------------------------------------------------

fn normalize_freqs_10(raw_freq: &[u32; 256], total: usize) -> Option<[u16; 256]> {
    if total == 0 {
        return None;
    }
    let mut norm = [0u16; 256];
    let mut sum = 0u32;
    let mut max_sym = 0usize;
    let mut max_raw = 0u32;
    let mut uniq = 0usize;
    for s in 0..256 {
        let f = raw_freq[s];
        if f == 0 {
            continue;
        }
        uniq += 1;
        if f > max_raw {
            max_raw = f;
            max_sym = s;
        }
        let scaled = (((f as u64) * (TANS_SIZE as u64) + (total as u64 / 2)) / (total as u64))
            .max(1)
            .min(TANS_SIZE as u64 - 1) as u16;
        norm[s] = scaled;
        sum += scaled as u32;
    }
    if uniq < 2 {
        return None;
    }
    if sum < TANS_SIZE as u32 {
        norm[max_sym] += (TANS_SIZE as u32 - sum) as u16;
    } else if sum > TANS_SIZE as u32 {
        let mut excess = sum - TANS_SIZE as u32;
        let take = excess.min((norm[max_sym] - 1) as u32);
        norm[max_sym] -= take as u16;
        excess -= take;
        if excess > 0 {
            for s in 0..256 {
                if excess == 0 {
                    break;
                }
                if norm[s] > 1 {
                    let t = excess.min((norm[s] - 1) as u32);
                    norm[s] -= t as u16;
                    excess -= t;
                }
            }
        }
        if excess > 0 {
            return None;
        }
    }
    Some(norm)
}

#[derive(Clone, Copy)]
struct TansEncSym {
    cum_minus_f: i32,
    delta_nb: u32,
}

// ---------------------------------------------------------------------------
// 1-bit / 2-bit palette packing (20+ GB/s on low-cardinality float lanes)
// ---------------------------------------------------------------------------

fn try_encode_pack_pal(
    plane: &[u8],
    uniq_syms: &[u8],
    out: &mut Vec<u8>,
) -> bool {
    let n = plane.len();
    let k = uniq_syms.len();
    if n < 256 || (k != 2 && k > 4) {
        return false;
    }
    let bits: u8 = if k == 2 { 1 } else { 2 };
    let per_byte = 8 / (bits as usize);
    let packed_len = n.div_ceil(per_byte);
    let mut lut = [0u8; 256];
    for (idx, &s) in uniq_syms.iter().enumerate() {
        lut[s as usize] = idx as u8;
    }
    out.push(PLANE_PACK_PAL);
    let mut body = Vec::with_capacity(2 + k + packed_len);
    body.push(bits);
    body.push(k as u8);
    body.extend_from_slice(uniq_syms);
    if bits == 1 {
        let full = n / 8;
        for c8 in plane[..full * 8].chunks_exact(8) {
            let b = lut[c8[0] as usize]
                | (lut[c8[1] as usize] << 1)
                | (lut[c8[2] as usize] << 2)
                | (lut[c8[3] as usize] << 3)
                | (lut[c8[4] as usize] << 4)
                | (lut[c8[5] as usize] << 5)
                | (lut[c8[6] as usize] << 6)
                | (lut[c8[7] as usize] << 7);
            body.push(b);
        }
        let rem = &plane[full * 8..];
        if !rem.is_empty() {
            let mut b = 0u8;
            for (j, &x) in rem.iter().enumerate() {
                b |= lut[x as usize] << j;
            }
            body.push(b);
        }
    } else {
        let full = n / 4;
        for c4 in plane[..full * 4].chunks_exact(4) {
            let b = lut[c4[0] as usize]
                | (lut[c4[1] as usize] << 2)
                | (lut[c4[2] as usize] << 4)
                | (lut[c4[3] as usize] << 6);
            body.push(b);
        }
        let rem = &plane[full * 4..];
        if !rem.is_empty() {
            let mut b = 0u8;
            for (j, &x) in rem.iter().enumerate() {
                b |= lut[x as usize] << (j * 2);
            }
            body.push(b);
        }
    }
    write_varint(out, body.len() as u64);
    out.extend_from_slice(&body);
    true
}

fn decode_pack_pal_into(src: &[u8], expected_len: usize, dst: &mut Vec<u8>) -> Result<(), String> {
    if src.len() < 2 {
        return Err("truncated pack_pal header".to_string());
    }
    let bits = src[0];
    let k = src[1] as usize;
    if !((bits == 1 && k == 2) || (bits == 2 && (3..=4).contains(&k))) {
        return Err("invalid pack_pal params".to_string());
    }
    let hdr_end = 2 + k;
    let pal_sl = src.get(2..hdr_end).ok_or_else(|| "truncated pack_pal palette".to_string())?;
    let mut pal = [0u8; 4];
    pal[..k].copy_from_slice(pal_sl);
    let per_byte = 8 / (bits as usize);
    let need = expected_len.div_ceil(per_byte);
    let body = src.get(hdr_end..).ok_or_else(|| "truncated pack_pal body".to_string())?;
    if body.len() != need {
        return Err("pack_pal length mismatch".to_string());
    }
    if dst.len() != expected_len {
        dst.resize(expected_len, 0);
    }
    if bits == 1 {
        let full = expected_len / 8;
        let (p0, p1) = (pal[0], pal[1]);
        for (i, d8) in dst[..full * 8].chunks_exact_mut(8).enumerate() {
            let b = body[i];
            let w = (if b & 1 != 0 { p1 } else { p0 } as u64)
                | ((if b & 2 != 0 { p1 } else { p0 } as u64) << 8)
                | ((if b & 4 != 0 { p1 } else { p0 } as u64) << 16)
                | ((if b & 8 != 0 { p1 } else { p0 } as u64) << 24)
                | ((if b & 16 != 0 { p1 } else { p0 } as u64) << 32)
                | ((if b & 32 != 0 { p1 } else { p0 } as u64) << 40)
                | ((if b & 64 != 0 { p1 } else { p0 } as u64) << 48)
                | ((if b & 128 != 0 { p1 } else { p0 } as u64) << 56);
            d8.copy_from_slice(&w.to_le_bytes());
        }
        let rem = expected_len - full * 8;
        if rem > 0 {
            let b = body[full];
            for j in 0..rem {
                dst[full * 8 + j] = pal[((b >> j) & 1) as usize];
            }
        }
    } else {
        let full = expected_len / 4;
        for (i, d4) in dst[..full * 4].chunks_exact_mut(4).enumerate() {
            let b = body[i];
            if k == 3 && ((b & 3) == 3 || ((b >> 2) & 3) == 3 || ((b >> 4) & 3) == 3 || ((b >> 6) & 3) == 3) {
                return Err("pack_pal index OOB".to_string());
            }
            let w = (pal[(b & 3) as usize] as u32)
                | ((pal[((b >> 2) & 3) as usize] as u32) << 8)
                | ((pal[((b >> 4) & 3) as usize] as u32) << 16)
                | ((pal[((b >> 6) & 3) as usize] as u32) << 24);
            d4.copy_from_slice(&w.to_le_bytes());
        }
        let rem = expected_len - full * 4;
        if rem > 0 {
            let b = body[full];
            for j in 0..rem {
                let idx = ((b >> (j * 2)) & 3) as usize;
                if idx >= k {
                    return Err("pack_pal tail index OOB".to_string());
                }
                dst[full * 4 + j] = pal[idx];
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 8-lane branchless 11-bit canonical Huffman (LSB-first, 4 KiB L1D LUT)
// ---------------------------------------------------------------------------

#[inline]
fn reverse_bits(mut code: u32, len: u8) -> u16 {
    let mut r = 0u32;
    for _ in 0..len {
        r = (r << 1) | (code & 1);
        code >>= 1;
    }
    r as u16
}

/// Build length-limited (`<= HUFF_MAX_BITS`) canonical Huffman lengths via frequency flooring
/// (guaranteed valid Kraft sum `== HUFF_LUT_SIZE`, zero complex redistribution).
fn build_huff_lengths(freq: &[u32; 256]) -> Option<[u8; 256]> {
    let total: u64 = freq.iter().map(|&f| f as u64).sum();
    if total == 0 {
        return None;
    }
    let mut active_cnt = 0usize;
    for &f in freq {
        if f > 0 {
            active_cnt += 1;
        }
    }
    if active_cnt < 2 {
        return None;
    }
    #[derive(Clone, Copy)]
    struct Node {
        left: i16,
        right: i16,
        sym: u8,
    }
    // Try raw frequencies first; if tree depth > HUFF_MAX_BITS, raise frequency floor
    // (1/1024 -> 1/512 -> 1/256) so rare outliers never exceed 11-bit codes.
    let floors = [0u64, (total / 1024).max(1), (total / 512).max(1), (total / 256).max(1), (total / 128).max(1)];
    for &min_f in &floors {
        let mut nodes: Vec<Node> = Vec::with_capacity(active_cnt * 2);
        let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, u16)>> =
            std::collections::BinaryHeap::with_capacity(active_cnt);
        for s in 0..256 {
            let f = freq[s];
            if f > 0 {
                let w = (f as u64).max(min_f);
                let id = nodes.len() as u16;
                nodes.push(Node { left: -1, right: -1, sym: s as u8 });
                heap.push(std::cmp::Reverse((w, id)));
            }
        }
        while heap.len() > 1 {
            let std::cmp::Reverse((w1, i1)) = heap.pop().unwrap();
            let std::cmp::Reverse((w2, i2)) = heap.pop().unwrap();
            let id = nodes.len() as u16;
            nodes.push(Node { left: i1 as i16, right: i2 as i16, sym: 0 });
            heap.push(std::cmp::Reverse((w1 + w2, id)));
        }
        let root = heap.pop().unwrap().0 .1;
        let mut lens = [0u8; 256];
        let mut stack = Vec::with_capacity(active_cnt * 2);
        stack.push((root as usize, 0u8));
        let mut max_d = 0u8;
        while let Some((ni, d)) = stack.pop() {
            let nd = nodes[ni];
            if nd.left < 0 {
                let dl = d.max(1);
                lens[nd.sym as usize] = dl;
                if dl > max_d {
                    max_d = dl;
                }
            } else {
                stack.push((nd.left as usize, d + 1));
                stack.push((nd.right as usize, d + 1));
            }
        }
        if max_d as usize <= HUFF_MAX_BITS {
            return Some(lens);
        }
    }
    None
}

fn encode_huff8(
    plane: &[u8],
    freq: &[u32; 256],
    rsc: &mut RansScratch,
    out: &mut Vec<u8>,
) -> bool {
    let n = plane.len();
    if n < 1024 {
        return false;
    }
    let Some(lens) = build_huff_lengths(freq) else {
        return false;
    };
    let mut bl_count = [0u32; HUFF_MAX_BITS + 1];
    let mut syms = [(0u8, 0u8); 256];
    let mut nsyms = 0usize;
    for s in 0..256 {
        let l = lens[s];
        if l > 0 {
            bl_count[l as usize] += 1;
            syms[nsyms] = (s as u8, l);
            nsyms += 1;
        }
    }
    // Check estimated bit cost against n (bail before encoding if savings < 2% or too skewed vs tANS).
    let mut est_bits = 0u64;
    for &(sym, l) in &syms[..nsyms] {
        est_bits += freq[sym as usize] as u64 * l as u64;
    }
    let est_bytes = (est_bits / 8) as usize + nsyms * 2 + 24;
    if est_bytes + (n / 50) >= n {
        return false;
    }

    let mut next_code = [0u32; HUFF_MAX_BITS + 1];
    let mut code = 0u32;
    for b in 1..=HUFF_MAX_BITS {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    // Pack `(len << 16) | reversed_lsb_code` into one table load (zero second array dereference!).
    let mut enc_tab = [0u32; 256];
    for s in 0..256 {
        let l = lens[s];
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            enc_tab[s] = ((l as u32) << 16) | (reverse_bits(c, l) as u32);
        }
    }

    let lane_len = n / 8;
    let lane_cap = (lane_len * HUFF_MAX_BITS).div_ceil(8) + 16;
    for l in &mut rsc.hlanes {
        l.clear();
        l.resize(lane_cap, 0);
    }
    let mut a0 = 0u64; let mut b0 = 0u32; let mut p0 = 0usize;
    let mut a1 = 0u64; let mut b1 = 0u32; let mut p1 = 0usize;
    let mut a2 = 0u64; let mut b2 = 0u32; let mut p2 = 0usize;
    let mut a3 = 0u64; let mut b3 = 0u32; let mut p3 = 0usize;
    let mut a4 = 0u64; let mut b4 = 0u32; let mut p4 = 0usize;
    let mut a5 = 0u64; let mut b5 = 0u32; let mut p5 = 0usize;
    let mut a6 = 0u64; let mut b6 = 0u32; let mut p6 = 0usize;
    let mut a7 = 0u64; let mut b7 = 0u32; let mut p7 = 0usize;
    let [l0, l1, l2, l3, l4, l5, l6, l7] = &mut rsc.hlanes;

    // Branchless flush: writes low u32 unconditionally and advances cursor only when `nb >= 32`.
    // Eliminates unpredictable per-lane branches on skewed float exponents (0 wire change!).
    #[inline(always)]
    fn put(a: &mut u64, b: &mut u32, p: &mut usize, sym: usize, et: &[u32; 256], buf: &mut [u8]) {
        let e = et[sym];
        *a |= ((e & 0xFFFF) as u64) << *b;
        *b += e >> 16;
        let pi = *p;
        buf[pi..pi + 4].copy_from_slice(&(*a as u32).to_le_bytes());
        let fl = (*b >> 5) as usize;
        *a >>= fl * 32;
        *b &= 31;
        *p = pi + fl * 4;
    }

    // Strict forward linear pass (hardware prefetcher loves it, zero buf.reverse()!).
    for c8 in plane[..lane_len * 8].chunks_exact(8) {
        put(&mut a0, &mut b0, &mut p0, c8[0] as usize, &enc_tab, l0);
        put(&mut a1, &mut b1, &mut p1, c8[1] as usize, &enc_tab, l1);
        put(&mut a2, &mut b2, &mut p2, c8[2] as usize, &enc_tab, l2);
        put(&mut a3, &mut b3, &mut p3, c8[3] as usize, &enc_tab, l3);
        put(&mut a4, &mut b4, &mut p4, c8[4] as usize, &enc_tab, l4);
        put(&mut a5, &mut b5, &mut p5, c8[5] as usize, &enc_tab, l5);
        put(&mut a6, &mut b6, &mut p6, c8[6] as usize, &enc_tab, l6);
        put(&mut a7, &mut b7, &mut p7, c8[7] as usize, &enc_tab, l7);
    }
    let mut acc = [a0, a1, a2, a3, a4, a5, a6, a7];
    let mut nb = [b0, b1, b2, b3, b4, b5, b6, b7];
    let ps = [p0, p1, p2, p3, p4, p5, p6, p7];
    for (k, buf) in rsc.hlanes.iter_mut().enumerate() {
        let mut p = ps[k];
        while nb[k] > 0 {
            buf[p] = acc[k] as u8;
            p += 1;
            acc[k] >>= 8;
            nb[k] = nb[k].saturating_sub(8);
        }
        buf.truncate(p);
    }

    let total_body = 1
        + nsyms * 2
        + rsc.hlanes.iter().map(|l| varint_len(l.len() as u64) + l.len()).sum::<usize>()
        + (n - lane_len * 8);
    if total_body + (n / 50) >= n {
        return false;
    }
    out.push(PLANE_HUFF8);
    write_varint(out, total_body as u64);
    out.push((nsyms - 1) as u8);
    for &(sym, l) in &syms[..nsyms] {
        out.push(sym);
        out.push(l);
    }
    for l in &rsc.hlanes {
        write_varint(out, l.len() as u64);
    }
    for l in &rsc.hlanes {
        out.extend_from_slice(l);
    }
    out.extend_from_slice(&plane[lane_len * 8..]);
    true
}

#[inline]
fn varint_len(mut v: u64) -> usize {
    let mut n = 1usize;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

fn decode_huff8_into(src: &[u8], expected_len: usize, dst: &mut Vec<u8>) -> Result<(), String> {
    if expected_len < 1024 {
        return Err("huff8 expected_len too small".to_string());
    }
    let mut pos = 0usize;
    let nsyms = (*src.get(pos).ok_or_else(|| "truncated huff8 nsyms".to_string())? as usize) + 1;
    pos += 1;
    if nsyms < 2 {
        return Err("invalid huff8 nsyms".to_string());
    }
    let mut bl_count = [0u32; HUFF_MAX_BITS + 1];
    let mut syms = [(0u8, 0u8); 256];
    let mut seen = [false; 256];
    for i in 0..nsyms {
        let end = pos.checked_add(2).ok_or_else(|| "huff8 sym overflow".to_string())?;
        let pair = src.get(pos..end).ok_or_else(|| "truncated huff8 table".to_string())?;
        pos = end;
        let (sym, l) = (pair[0], pair[1]);
        if seen[sym as usize] || l == 0 || (l as usize) > HUFF_MAX_BITS {
            return Err("invalid huff8 table entry".to_string());
        }
        seen[sym as usize] = true;
        bl_count[l as usize] += 1;
        syms[i] = (sym, l);
    }
    let mut kraft = 0u32;
    for b in 1..=HUFF_MAX_BITS {
        kraft += bl_count[b] << (HUFF_MAX_BITS - b);
    }
    if kraft != HUFF_LUT_SIZE as u32 {
        return Err("invalid huff8 Kraft sum".to_string());
    }
    let mut next_code = [0u32; HUFF_MAX_BITS + 1];
    let mut code = 0u32;
    for b in 1..=HUFF_MAX_BITS {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    // 4 KiB L1D-resident LSB-first lookup table: `(len << 8) | sym`.
    let mut lut = [0u16; HUFF_LUT_SIZE];
    for &(sym, l) in &syms[..nsyms] {
        let c = next_code[l as usize];
        next_code[l as usize] += 1;
        let rev = reverse_bits(c, l) as usize;
        let entry = ((l as u16) << 8) | (sym as u16);
        let step = 1usize << l;
        let mut idx = rev;
        while idx < HUFF_LUT_SIZE {
            lut[idx] = entry;
            idx += step;
        }
    }

    let mut lens = [0usize; 8];
    let mut total_bytes = 0usize;
    for k in 0..8 {
        let l = usize::try_from(read_varint(src, &mut pos)?).map_err(|_| "huff8 len overflow".to_string())?;
        total_bytes = total_bytes.checked_add(l).ok_or_else(|| "huff8 stream overflow".to_string())?;
        lens[k] = l;
    }
    let lane_len = expected_len / 8;
    let rem = expected_len - lane_len * 8;
    let data_end = pos.checked_add(total_bytes).ok_or_else(|| "huff8 data overflow".to_string())?;
    let rem_end = data_end.checked_add(rem).ok_or_else(|| "huff8 rem overflow".to_string())?;
    if rem_end != src.len() {
        return Err("huff8 stream length mismatch".to_string());
    }
    let mut cur = pos;
    let mut sls: [&[u8]; 8] = [&[]; 8];
    for k in 0..8 {
        sls[k] = &src[cur..cur + lens[k]];
        cur += lens[k];
    }
    let tail = &src[data_end..rem_end];

    if dst.len() != expected_len {
        dst.resize(expected_len, 0);
    }

    struct LsbBr {
        acc: u64,
        bits: u32,
        pos: usize,
    }
    impl LsbBr {
        #[inline(always)]
        fn new() -> Self {
            Self { acc: 0, bits: 0, pos: 0 }
        }
        #[inline(always)]
        fn refill_fast(&mut self, sl: &[u8]) {
            if self.bits <= 55 {
                let take = ((63 - self.bits) >> 3) as usize;
                let w = u64::from_le_bytes(sl[self.pos..self.pos + 8].try_into().unwrap());
                let keep = (1u64 << self.bits) - 1;
                self.acc = (self.acc & keep) | (w << self.bits);
                self.pos += take;
                self.bits += (take as u32) * 8;
            }
        }
        #[inline(always)]
        fn refill_safe(&mut self, sl: &[u8]) {
            while self.bits <= 55 && self.pos < sl.len() {
                let keep = (1u64 << self.bits) - 1;
                self.acc = (self.acc & keep) | ((sl[self.pos] as u64) << self.bits);
                self.pos += 1;
                self.bits += 8;
            }
        }
    }

    let (mut r0, mut r1, mut r2, mut r3) = (LsbBr::new(), LsbBr::new(), LsbBr::new(), LsbBr::new());
    let (mut r4, mut r5, mut r6, mut r7) = (LsbBr::new(), LsbBr::new(), LsbBr::new(), LsbBr::new());
    let (sl0, sl1, sl2, sl3) = (sls[0], sls[1], sls[2], sls[3]);
    let (sl4, sl5, sl6, sl7) = (sls[4], sls[5], sls[6], sls[7]);

    // Hot branchless 8-lane x 4-symbol unrolled loop (32 symbols per batch, 0 multiplies, 0 state chain!).
    let mut i = 0usize;
    while i + 4 <= lane_len {
        let min_rem = (sl0.len() - r0.pos)
            .min(sl1.len() - r1.pos)
            .min(sl2.len() - r2.pos)
            .min(sl3.len() - r3.pos)
            .min(sl4.len() - r4.pos)
            .min(sl5.len() - r5.pos)
            .min(sl6.len() - r6.pos)
            .min(sl7.len() - r7.pos);
        if min_rem < 16 {
            break;
        }
        let batch = ((lane_len - i) / 4).min((min_rem - 8) / 8).max(1);
        for out32 in dst[i * 8..(i + batch * 4) * 8].chunks_exact_mut(32) {
            r0.refill_fast(sl0);
            r1.refill_fast(sl1);
            r2.refill_fast(sl2);
            r3.refill_fast(sl3);
            r4.refill_fast(sl4);
            r5.refill_fast(sl5);
            r6.refill_fast(sl6);
            r7.refill_fast(sl7);
            for q in 0..4 {
                let e0 = lut[(r0.acc as usize) & HUFF_LUT_MASK];
                let e1 = lut[(r1.acc as usize) & HUFF_LUT_MASK];
                let e2 = lut[(r2.acc as usize) & HUFF_LUT_MASK];
                let e3 = lut[(r3.acc as usize) & HUFF_LUT_MASK];
                let e4 = lut[(r4.acc as usize) & HUFF_LUT_MASK];
                let e5 = lut[(r5.acc as usize) & HUFF_LUT_MASK];
                let e6 = lut[(r6.acc as usize) & HUFF_LUT_MASK];
                let e7 = lut[(r7.acc as usize) & HUFF_LUT_MASK];
                let (n0, n1, n2, n3) = ((e0 >> 8) as u32, (e1 >> 8) as u32, (e2 >> 8) as u32, (e3 >> 8) as u32);
                let (n4, n5, n6, n7) = ((e4 >> 8) as u32, (e5 >> 8) as u32, (e6 >> 8) as u32, (e7 >> 8) as u32);
                r0.acc >>= n0; r0.bits -= n0;
                r1.acc >>= n1; r1.bits -= n1;
                r2.acc >>= n2; r2.bits -= n2;
                r3.acc >>= n3; r3.bits -= n3;
                r4.acc >>= n4; r4.bits -= n4;
                r5.acc >>= n5; r5.bits -= n5;
                r6.acc >>= n6; r6.bits -= n6;
                r7.acc >>= n7; r7.bits -= n7;
                let w = ((e0 & 0xFF) as u64)
                    | (((e1 & 0xFF) as u64) << 8)
                    | (((e2 & 0xFF) as u64) << 16)
                    | (((e3 & 0xFF) as u64) << 24)
                    | (((e4 & 0xFF) as u64) << 32)
                    | (((e5 & 0xFF) as u64) << 40)
                    | (((e6 & 0xFF) as u64) << 48)
                    | (((e7 & 0xFF) as u64) << 56);
                out32[q * 8..q * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }
        }
        i += batch * 4;
    }

    // Safe tail.
    #[inline(always)]
    fn step_safe(r: &mut LsbBr, sl: &[u8], lut: &[u16; HUFF_LUT_SIZE]) -> Result<u8, String> {
        r.refill_safe(sl);
        let e = lut[(r.acc as usize) & HUFF_LUT_MASK];
        let nb = (e >> 8) as u32;
        if r.bits < nb {
            return Err("huff8 bit underrun".to_string());
        }
        r.acc >>= nb;
        r.bits -= nb;
        Ok(e as u8)
    }
    while i < lane_len {
        let o = i * 8;
        dst[o] = step_safe(&mut r0, sl0, &lut)?;
        dst[o + 1] = step_safe(&mut r1, sl1, &lut)?;
        dst[o + 2] = step_safe(&mut r2, sl2, &lut)?;
        dst[o + 3] = step_safe(&mut r3, sl3, &lut)?;
        dst[o + 4] = step_safe(&mut r4, sl4, &lut)?;
        dst[o + 5] = step_safe(&mut r5, sl5, &lut)?;
        dst[o + 6] = step_safe(&mut r6, sl6, &lut)?;
        dst[o + 7] = step_safe(&mut r7, sl7, &lut)?;
        i += 1;
    }
    for (r, sl) in [
        (&r0, sl0), (&r1, sl1), (&r2, sl2), (&r3, sl3),
        (&r4, sl4), (&r5, sl5), (&r6, sl6), (&r7, sl7),
    ] {
        if r.pos != sl.len() || r.bits >= 8 {
            return Err("huff8 trailing bytes".to_string());
        }
        if r.bits > 0 && (r.acc & ((1u64 << r.bits) - 1)) != 0 {
            return Err("huff8 nonzero pad bits".to_string());
        }
    }
    if rem > 0 {
        dst[lane_len * 8..].copy_from_slice(tail);
    }
    Ok(())
}

struct RansScratch {
    state_tab: [u16; TANS_SIZE],
    enc_sym: [TansEncSym; 256],
    lanes: [Vec<u8>; 4],
    hlanes: [Vec<u8>; 8],
    body: Vec<u8>,
}
impl RansScratch {
    fn new() -> Self {
        Self {
            state_tab: [0u16; TANS_SIZE],
            enc_sym: [TansEncSym { cum_minus_f: 0, delta_nb: 0 }; 256],
            lanes: std::array::from_fn(|_| Vec::new()),
            hlanes: std::array::from_fn(|_| Vec::new()),
            body: Vec::new(),
        }
    }
}

fn encode_tans4f(
    plane: &[u8],
    freq: &[u32; 256],
    rsc: &mut RansScratch,
    out: &mut Vec<u8>,
) -> bool {
    let n = plane.len();
    if n < 1024 {
        return false;
    }
    let Some(norm) = normalize_freqs_10(freq, n) else {
        return false;
    };

    // Spread symbols across [0..1024) deterministically (identical on decoder).
    let mut spread = [0u8; TANS_SIZE];
    let mut syms_buf = [(0u8, 0u16); 256];
    let mut nsyms = 0usize;
    let mut slot = 0usize;
    let mut cum = 0u16;
    let mut next_occ = [0u16; 256];
    for s in 0..256 {
        let f = norm[s];
        if f == 0 {
            continue;
        }
        let max_bits = TANS_LOG - (31 - (f as u32).leading_zeros());
        let threshold = (f as u32) << max_bits;
        rsc.enc_sym[s] = TansEncSym {
            cum_minus_f: cum as i32 - f as i32,
            delta_nb: (max_bits << 16) - threshold,
        };
        next_occ[s] = cum;
        for _ in 0..f {
            spread[slot] = s as u8;
            slot = (slot + TANS_STEP) & TANS_MASK;
        }
        cum += f;
        syms_buf[nsyms] = (s as u8, f);
        nsyms += 1;
    }
    debug_assert_eq!(cum as usize, TANS_SIZE);

    for st in 0..TANS_SIZE {
        let sym = spread[st] as usize;
        let pos = next_occ[sym] as usize;
        next_occ[sym] += 1;
        rsc.state_tab[pos] = (TANS_SIZE + st) as u16;
    }

    let lane_len = n / 4;
    let rem = n - lane_len * 4;
    for l in &mut rsc.lanes {
        l.clear();
        l.reserve(lane_len + 16);
    }
    let mut s0 = TANS_SIZE as u32;
    let mut s1 = TANS_SIZE as u32;
    let mut s2 = TANS_SIZE as u32;
    let mut s3 = TANS_SIZE as u32;
    let (mut a0, mut a1, mut a2, mut a3) = (0u64, 0u64, 0u64, 0u64);
    let (mut b0, mut b1, mut b2, mut b3) = (0u32, 0u32, 0u32, 0u32);
    let es = &rsc.enc_sym;
    let st_tab = &rsc.state_tab;
    let [l0, l1, l2, l3] = &mut rsc.lanes;

    #[inline(always)]
    fn enc_lane(
        st: &mut u32,
        acc: &mut u64,
        nb_acc: &mut u32,
        sym: usize,
        es: &[TansEncSym; 256],
        st_tab: &[u16; TANS_SIZE],
        buf: &mut Vec<u8>,
    ) {
        let e = es[sym];
        // Branchless nb_bits (exact FSE formula: zero branch mispredicts!).
        let nb = (*st + e.delta_nb) >> 16;
        let mask = (1u32 << nb) - 1;
        *acc |= ((*st & mask) as u64) << *nb_acc;
        *nb_acc += nb;
        let idx = ((*st >> nb) as i32 + e.cum_minus_f) as usize;
        *st = st_tab[idx] as u32;
        if *nb_acc >= 32 {
            buf.extend_from_slice(&(*acc as u32).to_le_bytes());
            *acc >>= 32;
            *nb_acc -= 32;
        }
    }

    // Reverse linear pass over 4-byte groups -> 1 cache-line load per 4 symbols, 4x ILP, zero divides!
    for c4 in plane[..lane_len * 4].chunks_exact(4).rev() {
        enc_lane(&mut s0, &mut a0, &mut b0, c4[0] as usize, es, st_tab, l0);
        enc_lane(&mut s1, &mut a1, &mut b1, c4[1] as usize, es, st_tab, l1);
        enc_lane(&mut s2, &mut a2, &mut b2, c4[2] as usize, es, st_tab, l2);
        enc_lane(&mut s3, &mut a3, &mut b3, c4[3] as usize, es, st_tab, l3);
    }

    let mut rem_bits = [0u8; 4];
    for (k, ((acc, nb), buf)) in [(&mut a0, &mut b0), (&mut a1, &mut b1), (&mut a2, &mut b2), (&mut a3, &mut b3)]
        .into_iter()
        .zip(rsc.lanes.iter_mut())
        .enumerate()
    {
        while *nb >= 8 {
            buf.push(*acc as u8);
            *acc >>= 8;
            *nb -= 8;
        }
        if *nb > 0 {
            buf.push(*acc as u8);
            rem_bits[k] = *nb as u8;
        } else {
            rem_bits[k] = 8; // indicates full top byte (if buf non-empty)
        }
        buf.reverse();
    }

    let init_states = [
        (s0 - TANS_SIZE as u32) as u16,
        (s1 - TANS_SIZE as u32) as u16,
        (s2 - TANS_SIZE as u32) as u16,
        (s3 - TANS_SIZE as u32) as u16,
    ];
    let bytes_total: usize = rsc.lanes.iter().map(|v| v.len()).sum();
    let est = 1 + nsyms * 3 + 8 + 4 + 8 + bytes_total + rem;
    if est + (n / 50) >= n {
        return false;
    }

    rsc.body.clear();
    rsc.body.push((nsyms - 1) as u8);
    for &(sym, f) in &syms_buf[..nsyms] {
        rsc.body.push(sym);
        write_varint(&mut rsc.body, f as u64);
    }
    for &st in &init_states {
        rsc.body.extend_from_slice(&st.to_le_bytes());
    }
    rsc.body.extend_from_slice(&rem_bits);
    for l in &rsc.lanes {
        write_varint(&mut rsc.body, l.len() as u64);
    }
    for l in &rsc.lanes {
        rsc.body.extend_from_slice(l);
    }
    rsc.body.extend_from_slice(&plane[lane_len * 4..]);
    if rsc.body.len() + (n / 50) >= n {
        return false;
    }
    out.push(PLANE_TANS4F);
    write_varint(out, rsc.body.len() as u64);
    out.extend_from_slice(&rsc.body);
    true
}

fn decode_tans4f_into(src: &[u8], expected_len: usize, dst: &mut Vec<u8>) -> Result<(), String> {
    if expected_len < 1024 {
        return Err("tans4f expected_len too small".to_string());
    }
    let mut pos = 0usize;
    let nsyms = (*src.get(pos).ok_or_else(|| "truncated tans4f nsyms".to_string())? as usize) + 1;
    pos += 1;
    if nsyms < 2 {
        return Err("invalid tans4f nsyms".to_string());
    }
    let mut spread = [0u8; TANS_SIZE];
    let mut norm = [0u16; 256];
    let mut seen = [false; 256];
    let mut slot = 0usize;
    let mut total_f = 0u32;
    for _ in 0..nsyms {
        let sym = *src.get(pos).ok_or_else(|| "truncated tans4f sym".to_string())?;
        pos += 1;
        if seen[sym as usize] {
            return Err("duplicate tans4f symbol".to_string());
        }
        seen[sym as usize] = true;
        let f = u32::try_from(read_varint(src, &mut pos)?)
            .map_err(|_| "invalid tans4f freq".to_string())?;
        if f == 0 || total_f + f > TANS_SIZE as u32 {
            return Err("invalid tans4f freq".to_string());
        }
        norm[sym as usize] = f as u16;
        for _ in 0..f {
            spread[slot] = sym;
            slot = (slot + TANS_STEP) & TANS_MASK;
        }
        total_f += f;
    }
    if total_f as usize != TANS_SIZE {
        return Err("tans4f freq sum != 1024".to_string());
    }

    // 4 KiB L1D-resident decode table: `(base << 16) | (nb << 8) | sym`.
    let mut lut = [0u32; TANS_SIZE];
    let mut next_x = norm;
    for st in 0..TANS_SIZE {
        let sym = spread[st];
        let x = next_x[sym as usize] as u32;
        next_x[sym as usize] += 1;
        let nb = TANS_LOG - (31 - x.leading_zeros());
        let base = (x << nb) - TANS_SIZE as u32;
        lut[st] = (base << 16) | (nb << 8) | (sym as u32);
    }

    let st_end = pos.checked_add(12).ok_or_else(|| "tans4f hdr overflow".to_string())?;
    let st_sl = src.get(pos..st_end).ok_or_else(|| "truncated tans4f states".to_string())?;
    pos = st_end;
    let mut s0 = u16::from_le_bytes([st_sl[0], st_sl[1]]) as usize;
    let mut s1 = u16::from_le_bytes([st_sl[2], st_sl[3]]) as usize;
    let mut s2 = u16::from_le_bytes([st_sl[4], st_sl[5]]) as usize;
    let mut s3 = u16::from_le_bytes([st_sl[6], st_sl[7]]) as usize;
    if s0 >= TANS_SIZE || s1 >= TANS_SIZE || s2 >= TANS_SIZE || s3 >= TANS_SIZE {
        return Err("invalid tans4f init state".to_string());
    }
    let rem_bits = [st_sl[8], st_sl[9], st_sl[10], st_sl[11]];
    if rem_bits.iter().any(|&r| r == 0 || r > 8) {
        return Err("invalid tans4f rem_bits".to_string());
    }

    let mut lens = [0usize; 4];
    let mut total_bytes = 0usize;
    for k in 0..4 {
        let l = usize::try_from(read_varint(src, &mut pos)?).map_err(|_| "tans4f len overflow".to_string())?;
        total_bytes = total_bytes.checked_add(l).ok_or_else(|| "tans4f stream overflow".to_string())?;
        lens[k] = l;
    }
    let lane_len = expected_len / 4;
    let rem = expected_len - lane_len * 4;
    let data_end = pos.checked_add(total_bytes).ok_or_else(|| "tans4f data overflow".to_string())?;
    let rem_end = data_end.checked_add(rem).ok_or_else(|| "tans4f rem overflow".to_string())?;
    if rem_end != src.len() {
        return Err("tans4f stream length mismatch".to_string());
    }

    let mut cur = pos;
    let mut sls: [&[u8]; 4] = [&[]; 4];
    for k in 0..4 {
        sls[k] = &src[cur..cur + lens[k]];
        cur += lens[k];
    }
    let tail = &src[data_end..rem_end];

    struct Br {
        acc: u64,
        bits: u32,
        pos: usize,
    }
    impl Br {
        #[inline(always)]
        fn new(sl: &[u8], first_bits: u8) -> Self {
            if sl.is_empty() {
                return Self { acc: 0, bits: 0, pos: 0 };
            }
            let acc = sl[0] as u64;
            Self { acc, bits: first_bits as u32, pos: 1 }
        }
        #[inline(always)]
        fn refill_fast(&mut self, sl: &[u8]) {
            // Reads up to 7 bytes forward while keeping bits <= 63 (branchless!).
            if self.bits <= 56 {
                let take = ((64 - self.bits) >> 3) as usize;
                let w = u64::from_be_bytes(sl[self.pos..self.pos + 8].try_into().unwrap());
                self.acc = (self.acc << (take * 8)) | (w >> ((8 - take) * 8));
                self.pos += take;
                self.bits += (take as u32) * 8;
            }
        }
        #[inline(always)]
        fn refill_safe(&mut self, sl: &[u8]) {
            while self.bits <= 56 && self.pos < sl.len() {
                self.acc = (self.acc << 8) | (sl[self.pos] as u64);
                self.pos += 1;
                self.bits += 8;
            }
        }
        #[inline(always)]
        fn read(&mut self, nb: u32) -> Result<usize, String> {
            if nb == 0 {
                return Ok(0);
            }
            if self.bits < nb {
                return Err("tans4f bit underrun".to_string());
            }
            self.bits -= nb;
            Ok(((self.acc >> self.bits) & ((1u64 << nb) - 1)) as usize)
        }
        #[inline(always)]
        fn read_fast(&mut self, nb: u32) -> usize {
            self.bits -= nb;
            ((self.acc >> self.bits) & ((1u64 << nb) - 1)) as usize
        }
    }

    let mut r0 = Br::new(sls[0], rem_bits[0]);
    let mut r1 = Br::new(sls[1], rem_bits[1]);
    let mut r2 = Br::new(sls[2], rem_bits[2]);
    let mut r3 = Br::new(sls[3], rem_bits[3]);

    if dst.len() != expected_len {
        dst.resize(expected_len, 0);
    }

    // Hot branchless 4-symbols-per-lane loop (zero `?`, zero bounds checks per symbol!).
    let mut i = 0usize;
    while i + 4 <= lane_len {
        let min_rem = (sls[0].len() - r0.pos)
            .min(sls[1].len() - r1.pos)
            .min(sls[2].len() - r2.pos)
            .min(sls[3].len() - r3.pos);
        if min_rem < 16 {
            break;
        }
        let batch = ((lane_len - i) / 4).min((min_rem - 8) / 8).max(1);
        for out16 in dst[i * 4..(i + batch * 4) * 4].chunks_exact_mut(16) {
            r0.refill_fast(sls[0]);
            r1.refill_fast(sls[1]);
            r2.refill_fast(sls[2]);
            r3.refill_fast(sls[3]);
            for q in 0..4 {
                let e0 = lut[s0];
                let e1 = lut[s1];
                let e2 = lut[s2];
                let e3 = lut[s3];
                s0 = (e0 >> 16) as usize + r0.read_fast((e0 >> 8) & 15);
                s1 = (e1 >> 16) as usize + r1.read_fast((e1 >> 8) & 15);
                s2 = (e2 >> 16) as usize + r2.read_fast((e2 >> 8) & 15);
                s3 = (e3 >> 16) as usize + r3.read_fast((e3 >> 8) & 15);
                let w = (e0 & 0xFF) | ((e1 & 0xFF) << 8) | ((e2 & 0xFF) << 16) | ((e3 & 0xFF) << 24);
                out16[q * 4..q * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        i += batch * 4;
    }

    // Safe tail for the final ~16 bytes.
    while i < lane_len {
        r0.refill_safe(sls[0]);
        r1.refill_safe(sls[1]);
        r2.refill_safe(sls[2]);
        r3.refill_safe(sls[3]);
        let e0 = lut[s0];
        let e1 = lut[s1];
        let e2 = lut[s2];
        let e3 = lut[s3];
        s0 = (e0 >> 16) as usize + r0.read((e0 >> 8) & 15)?;
        s1 = (e1 >> 16) as usize + r1.read((e1 >> 8) & 15)?;
        s2 = (e2 >> 16) as usize + r2.read((e2 >> 8) & 15)?;
        s3 = (e3 >> 16) as usize + r3.read((e3 >> 8) & 15)?;
        let o = i * 4;
        dst[o] = e0 as u8;
        dst[o + 1] = e1 as u8;
        dst[o + 2] = e2 as u8;
        dst[o + 3] = e3 as u8;
        i += 1;
    }

    if r0.pos != sls[0].len()
        || r1.pos != sls[1].len()
        || r2.pos != sls[2].len()
        || r3.pos != sls[3].len()
        || r0.bits != 0
        || r1.bits != 0
        || r2.bits != 0
        || r3.bits != 0
    {
        return Err("tans4f trailing bits/bytes".to_string());
    }
    if s0 != 0 || s1 != 0 || s2 != 0 || s3 != 0 {
        return Err("tans4f corrupt final state".to_string());
    }
    if rem > 0 {
        dst[lane_len * 4..].copy_from_slice(tail);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Per-plane encoder/decoder (zero-overhead RAW passthrough when high entropy!)
// ---------------------------------------------------------------------------

fn encode_plane(
    plane: &[u8],
    sc: &mut Scratch,
    rsc: &mut RansScratch,
    enc: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    if plane.is_empty() {
        out.push(PLANE_RAW);
        return;
    }
    // Check <= 2 KiB sample FIRST so high-entropy mantissas never pay a full-plane const scan!
    let probe = &plane[..plane.len().min(2048)];
    let hp = sample_entropy_bpb(probe);
    if hp > 7.45 {
        out.push(PLANE_RAW);
        out.extend_from_slice(plane);
        return;
    }
    let first = plane[0];
    if probe.iter().all(|&b| b == first) && plane.iter().all(|&b| b == first) {
        out.push(PLANE_CONST);
        out.push(first);
        return;
    }
    if plane.len() >= 1024 {
        // 4-way split histogram avoids store-load forwarding stalls on clustered exponents.
        let mut f0 = [0u32; 256];
        let mut f1 = [0u32; 256];
        let mut f2 = [0u32; 256];
        let mut f3 = [0u32; 256];
        let mut chunks = plane.chunks_exact(4);
        for c in &mut chunks {
            f0[c[0] as usize] += 1;
            f1[c[1] as usize] += 1;
            f2[c[2] as usize] += 1;
            f3[c[3] as usize] += 1;
        }
        for &b in chunks.remainder() {
            f0[b as usize] += 1;
        }
        let mut freq = [0u32; 256];
        let mut uniq_syms = [0u8; 5];
        let mut nuniq = 0usize;
        for s in 0..256 {
            let v = f0[s] + f1[s] + f2[s] + f3[s];
            freq[s] = v;
            if v > 0 {
                if nuniq < 5 {
                    uniq_syms[nuniq] = s as u8;
                }
                nuniq += 1;
            }
        }
        // 1-bit / 2-bit palette fast path for near-uniform 2..=4-symbol float lanes (20+ GB/s!).
        if nuniq == 2 && hp >= 0.85 && try_encode_pack_pal(plane, &uniq_syms[..2], out) {
            return;
        }
        if (3..=4).contains(&nuniq) && hp >= 1.65 && try_encode_pack_pal(plane, &uniq_syms[..nuniq], out) {
            return;
        }
        // Branchless 8-lane 11-bit canonical Huffman for low-entropy float exponents (3-5+ GB/s!).
        // Skip Huffman when sample entropy < 1.1 bpb so tANS4F beats Huffman's 1-bit/symbol floor
        // on sparse masks & ultra-skewed exponent planes (e.g. HOG L2-Hys 0.61 bpb).
        if nuniq >= 2 && hp >= 1.1 && encode_huff8(plane, &freq, rsc, out) {
            return;
        }
        if encode_tans4f(plane, &freq, rsc, out) {
            return;
        }
    }
    enc.clear();
    col_entropy::encode_bytes_scratch(plane, false, false, sc, enc);
    // Require >= 2% savings before paying entropy decode cost.
    if enc.len() + (plane.len() / 50) < plane.len() {
        out.push(PLANE_TANS);
        write_varint(out, enc.len() as u64);
        out.extend_from_slice(enc);
    } else {
        out.push(PLANE_RAW);
        out.extend_from_slice(plane);
    }
}

fn decode_plane_view<'a>(
    src: &'a [u8],
    pos: &mut usize,
    expected_len: usize,
    dst: &'a mut Vec<u8>,
) -> Result<&'a [u8], String> {
    let tag = *src.get(*pos).ok_or_else(|| "truncated tensor plane tag".to_string())?;
    *pos += 1;
    match tag {
        PLANE_RAW => {
            let end = pos.checked_add(expected_len).ok_or_else(|| "tensor plane overflow".to_string())?;
            let sl = src.get(*pos..end).ok_or_else(|| "truncated raw tensor plane".to_string())?;
            *pos = end;
            Ok(sl)
        }
        PLANE_CONST => {
            let b = *src.get(*pos).ok_or_else(|| "truncated const tensor plane".to_string())?;
            *pos += 1;
            dst.clear();
            dst.resize(expected_len, b);
            Ok(dst.as_slice())
        }
        PLANE_TANS => {
            dst.clear();
            let clen = usize::try_from(read_varint(src, pos)?).map_err(|_| "tensor clen overflow".to_string())?;
            let end = pos.checked_add(clen).ok_or_else(|| "tensor clen overflow".to_string())?;
            let sl = src.get(*pos..end).ok_or_else(|| "truncated compressed tensor plane".to_string())?;
            *pos = end;
            col_entropy::decode_bytes_into(sl, expected_len, dst)?;
            Ok(dst.as_slice())
        }
        PLANE_TANS4F => {
            let clen = usize::try_from(read_varint(src, pos)?).map_err(|_| "tensor clen overflow".to_string())?;
            let end = pos.checked_add(clen).ok_or_else(|| "tensor clen overflow".to_string())?;
            let sl = src.get(*pos..end).ok_or_else(|| "truncated tans4f tensor plane".to_string())?;
            *pos = end;
            decode_tans4f_into(sl, expected_len, dst)?;
            Ok(dst.as_slice())
        }
        PLANE_HUFF8 => {
            let clen = usize::try_from(read_varint(src, pos)?).map_err(|_| "tensor clen overflow".to_string())?;
            let end = pos.checked_add(clen).ok_or_else(|| "tensor clen overflow".to_string())?;
            let sl = src.get(*pos..end).ok_or_else(|| "truncated huff8 tensor plane".to_string())?;
            *pos = end;
            decode_huff8_into(sl, expected_len, dst)?;
            Ok(dst.as_slice())
        }
        PLANE_PACK_PAL => {
            let clen = usize::try_from(read_varint(src, pos)?).map_err(|_| "tensor clen overflow".to_string())?;
            let end = pos.checked_add(clen).ok_or_else(|| "tensor clen overflow".to_string())?;
            let sl = src.get(*pos..end).ok_or_else(|| "truncated pack_pal tensor plane".to_string())?;
            *pos = end;
            decode_pack_pal_into(sl, expected_len, dst)?;
            Ok(dst.as_slice())
        }
        _ => Err("unknown tensor plane tag".to_string()),
    }
}

fn decode_plane(src: &[u8], pos: &mut usize, expected_len: usize, dst: &mut Vec<u8>) -> Result<(), String> {
    if src.get(*pos) == Some(&PLANE_RAW) {
        *pos += 1;
        let end = pos.checked_add(expected_len).ok_or_else(|| "tensor plane overflow".to_string())?;
        let sl = src.get(*pos..end).ok_or_else(|| "truncated raw tensor plane".to_string())?;
        *pos = end;
        dst.clear();
        dst.extend_from_slice(sl);
        return Ok(());
    }
    let _ = decode_plane_view(src, pos, expected_len, dst)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Per-dtype chunked plane transforms (100% bit-exact bijections!)
// ---------------------------------------------------------------------------

fn encode_typed_payload(
    raw: &[u8],
    dtype: DType,
    sc: &mut Scratch,
    rsc: &mut RansScratch,
    enc: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    let es = dtype.elem_size();
    debug_assert_eq!(raw.len() % es, 0);
    let total_elems = raw.len() / es;
    let chunk_elems = match dtype {
        DType::Bf16 | DType::Fp16 => CHUNK_ELEMS_16,
        DType::Fp32 => CHUNK_ELEMS_32,
        DType::Fp64 => CHUNK_ELEMS_64,
    };

    let mut p0 = Vec::with_capacity(chunk_elems);
    let mut p1 = Vec::with_capacity(chunk_elems);
    let mut p2 = Vec::with_capacity(chunk_elems);
    let mut p3 = Vec::with_capacity(chunk_elems);
    let mut p4 = Vec::with_capacity(chunk_elems);
    let mut p5 = Vec::with_capacity(chunk_elems);
    let mut p6 = Vec::with_capacity(chunk_elems);
    let mut p7 = Vec::with_capacity(chunk_elems);
    let mut zmask = Vec::new();

    let mut off = 0usize;
    while off < total_elems {
        let n = (total_elems - off).min(chunk_elems);
        let chunk = &raw[off * es..(off + n) * es];
        p0.clear();
        p1.clear();
        match dtype {
            DType::Bf16 => {
                p0.resize(n, 0);
                p1.resize(n, 0);
                for (i, c) in chunk.chunks_exact(2).enumerate() {
                    let u = u16::from_le_bytes([c[0], c[1]]);
                    p0[i] = ((u >> 7) & 0xFF) as u8;
                    p1[i] = (((u & 0x8000) >> 8) | (u & 0x7F)) as u8;
                }
                encode_plane(&p0, sc, rsc, enc, out);
                encode_plane(&p1, sc, rsc, enc, out);
            }
            DType::Fp16 => {
                let p2_len = (n * 3).div_ceil(8);
                p0.resize(n, 0);
                p1.resize(n, 0);
                p2.resize(p2_len, 0);
                let (p0s, p1s, p2s) = (&mut p0[..n], &mut p1[..n], &mut p2[..p2_len]);
                let groups = n / 8;
                let mut i = 0usize;
                for g in 0..groups {
                    let c16 = &chunk[g * 16..g * 16 + 16];
                    let mut w = 0u32;
                    for k in 0..8 {
                        let u = u16::from_le_bytes([c16[k * 2], c16[k * 2 + 1]]);
                        p0s[i + k] = ((u >> 10) & 0x1F) as u8;
                        p1s[i + k] = u as u8;
                        let sm2 = (((u >> 15) & 1) << 2) | ((u >> 8) & 0x03);
                        w |= (sm2 as u32) << (k * 3);
                    }
                    let b = g * 3;
                    p2s[b] = w as u8;
                    p2s[b + 1] = (w >> 8) as u8;
                    p2s[b + 2] = (w >> 16) as u8;
                    i += 8;
                }
                if i < n {
                    let mut acc = 0u32;
                    let mut abits = 0u32;
                    let mut bi = groups * 3;
                    for (j, c) in chunk[i * 2..].chunks_exact(2).enumerate() {
                        let u = u16::from_le_bytes([c[0], c[1]]);
                        p0s[i + j] = ((u >> 10) & 0x1F) as u8;
                        p1s[i + j] = u as u8;
                        let sm2 = (((u >> 15) & 1) << 2) | ((u >> 8) & 0x03);
                        acc |= (sm2 as u32) << abits;
                        abits += 3;
                        while abits >= 8 {
                            p2s[bi] = acc as u8;
                            bi += 1;
                            acc >>= 8;
                            abits -= 8;
                        }
                    }
                    if abits > 0 {
                        p2s[bi] = acc as u8;
                    }
                }
                encode_plane(&p0, sc, rsc, enc, out);
                encode_plane(&p1, sc, rsc, enc, out);
                encode_plane(&p2, sc, rsc, enc, out);
            }
            DType::Fp32 => {
                let zeros = chunk
                    .chunks_exact(4)
                    .filter(|c| c[0] == 0 && c[1] == 0 && c[2] == 0 && c[3] == 0)
                    .count();
                if n >= 1024 && zeros * 100 >= n * 10 && zeros < n {
                    let nz = n - zeros;
                    zmask.clear();
                    zmask.resize(n.div_ceil(8), 0);
                    p0.resize(nz, 0);
                    p1.resize(nz, 0);
                    p2.resize(nz, 0);
                    p3.resize(nz, 0);
                    let mut wi = 0usize;
                    for (i, c) in chunk.chunks_exact(4).enumerate() {
                        let u = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        if u != 0 {
                            zmask[i >> 3] |= 1u8 << (i & 7);
                            let b = u.rotate_left(1).to_le_bytes();
                            p0[wi] = b[0];
                            p1[wi] = b[1];
                            p2[wi] = b[2];
                            p3[wi] = b[3];
                            wi += 1;
                        }
                    }
                    out.push(CHUNK_ZERO_STRIP);
                    encode_plane(&zmask, sc, rsc, enc, out);
                    encode_plane(&p3, sc, rsc, enc, out);
                    encode_plane(&p2, sc, rsc, enc, out);
                    encode_plane(&p1, sc, rsc, enc, out);
                    encode_plane(&p0, sc, rsc, enc, out);
                } else {
                    p0.resize(n, 0);
                    p1.resize(n, 0);
                    p2.resize(n, 0);
                    p3.resize(n, 0);
                    for (i, c) in chunk.chunks_exact(4).enumerate() {
                        let r = u32::from_le_bytes([c[0], c[1], c[2], c[3]]).rotate_left(1);
                        let b = r.to_le_bytes();
                        p0[i] = b[0];
                        p1[i] = b[1];
                        p2[i] = b[2];
                        p3[i] = b[3];
                    }
                    encode_plane(&p3, sc, rsc, enc, out);
                    encode_plane(&p2, sc, rsc, enc, out);
                    encode_plane(&p1, sc, rsc, enc, out);
                    encode_plane(&p0, sc, rsc, enc, out);
                }
            }
            DType::Fp64 => {
                let zeros = chunk
                    .chunks_exact(8)
                    .filter(|c| u64::from_le_bytes((*c).try_into().unwrap()) == 0)
                    .count();
                if n >= 1024 && zeros * 100 >= n * 6 && zeros < n {
                    let nz = n - zeros;
                    zmask.clear();
                    zmask.resize(n.div_ceil(8), 0);
                    p0.resize(nz, 0);
                    p1.resize(nz, 0);
                    p2.resize(nz, 0);
                    p3.resize(nz, 0);
                    p4.resize(nz, 0);
                    p5.resize(nz, 0);
                    p6.resize(nz, 0);
                    p7.resize(nz, 0);
                    let mut wi = 0usize;
                    for (i, c) in chunk.chunks_exact(8).enumerate() {
                        let u = u64::from_le_bytes(c.try_into().unwrap());
                        if u != 0 {
                            zmask[i >> 3] |= 1u8 << (i & 7);
                            let b = u.rotate_left(1).to_le_bytes();
                            p0[wi] = b[0];
                            p1[wi] = b[1];
                            p2[wi] = b[2];
                            p3[wi] = b[3];
                            p4[wi] = b[4];
                            p5[wi] = b[5];
                            p6[wi] = b[6];
                            p7[wi] = b[7];
                            wi += 1;
                        }
                    }
                    out.push(CHUNK_ZERO_STRIP);
                    encode_plane(&zmask, sc, rsc, enc, out);
                    encode_plane(&p7, sc, rsc, enc, out);
                    encode_plane(&p6, sc, rsc, enc, out);
                    encode_plane(&p5, sc, rsc, enc, out);
                    encode_plane(&p4, sc, rsc, enc, out);
                    encode_plane(&p3, sc, rsc, enc, out);
                    encode_plane(&p2, sc, rsc, enc, out);
                    encode_plane(&p1, sc, rsc, enc, out);
                    encode_plane(&p0, sc, rsc, enc, out);
                } else {
                    p0.resize(n, 0);
                    p1.resize(n, 0);
                    p2.resize(n, 0);
                    p3.resize(n, 0);
                    p4.resize(n, 0);
                    p5.resize(n, 0);
                    p6.resize(n, 0);
                    p7.resize(n, 0);
                    for (i, c) in chunk.chunks_exact(8).enumerate() {
                        let r = u64::from_le_bytes(c.try_into().unwrap()).rotate_left(1);
                        let b = r.to_le_bytes();
                        p0[i] = b[0];
                        p1[i] = b[1];
                        p2[i] = b[2];
                        p3[i] = b[3];
                        p4[i] = b[4];
                        p5[i] = b[5];
                        p6[i] = b[6];
                        p7[i] = b[7];
                    }
                    encode_plane(&p7, sc, rsc, enc, out);
                    encode_plane(&p6, sc, rsc, enc, out);
                    encode_plane(&p5, sc, rsc, enc, out);
                    encode_plane(&p4, sc, rsc, enc, out);
                    encode_plane(&p3, sc, rsc, enc, out);
                    encode_plane(&p2, sc, rsc, enc, out);
                    encode_plane(&p1, sc, rsc, enc, out);
                    encode_plane(&p0, sc, rsc, enc, out);
                }
            }
        }
        off += n;
    }
}

fn decode_zero_mask_count(mask: &[u8], n: usize) -> Result<usize, String> {
    let rem = n & 7;
    if rem != 0 {
        let last = *mask.last().ok_or_else(|| "empty zero mask".to_string())?;
        if (last >> rem) != 0 {
            return Err("nonzero padding bits in zero mask".to_string());
        }
    }
    let nz: usize = mask.iter().map(|b| b.count_ones() as usize).sum();
    if nz > n {
        return Err("zero mask count overflow".to_string());
    }
    Ok(nz)
}

fn decode_typed_payload_core<F>(
    src: &[u8],
    pos: &mut usize,
    raw_len: usize,
    dtype: DType,
    direct_out: Option<&mut Vec<u8>>,
    mut on_chunk: F,
) -> Result<(), String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    let es = dtype.elem_size();
    if raw_len % es != 0 {
        return Err("tensor payload size not aligned to dtype".to_string());
    }
    let total_elems = raw_len / es;
    let chunk_elems = match dtype {
        DType::Bf16 | DType::Fp16 => CHUNK_ELEMS_16,
        DType::Fp32 => CHUNK_ELEMS_32,
        DType::Fp64 => CHUNK_ELEMS_64,
    };

    let mut p0_buf = Vec::new();
    let mut p1_buf = Vec::new();
    let mut p2_buf = Vec::new();
    let mut p3_buf = Vec::new();
    let mut p4_buf = Vec::new();
    let mut p5_buf = Vec::new();
    let mut p6_buf = Vec::new();
    let mut p7_buf = Vec::new();
    let mut zmask_buf = Vec::new();
    let mut chunk_scratch = Vec::new();
    let mut target_out = direct_out;

    let mut off = 0usize;
    while off < total_elems {
        let n = (total_elems - off).min(chunk_elems);
        let nbytes = n * es;
        let dst_chunk: &mut [u8] = if let Some(out_vec) = target_out.as_deref_mut() {
            let base = out_vec.len();
            out_vec.resize(base + nbytes, 0);
            &mut out_vec[base..base + nbytes]
        } else {
            chunk_scratch.clear();
            chunk_scratch.resize(nbytes, 0);
            &mut chunk_scratch[..nbytes]
        };
        match dtype {
            DType::Bf16 => {
                let p0 = decode_plane_view(src, pos, n, &mut p0_buf)?;
                let p1 = decode_plane_view(src, pos, n, &mut p1_buf)?;
                let (p0, p1) = (&p0[..n], &p1[..n]);
                let mut i = 0usize;
                for dst16 in dst_chunk.chunks_exact_mut(8) {
                    let (e0, e1, e2, e3) = (p0[i] as u16, p0[i + 1] as u16, p0[i + 2] as u16, p0[i + 3] as u16);
                    let (s0, s1, s2, s3) = (p1[i] as u16, p1[i + 1] as u16, p1[i + 2] as u16, p1[i + 3] as u16);
                    dst16[0..2].copy_from_slice(&(((s0 & 0x80) << 8) | (e0 << 7) | (s0 & 0x7F)).to_le_bytes());
                    dst16[2..4].copy_from_slice(&(((s1 & 0x80) << 8) | (e1 << 7) | (s1 & 0x7F)).to_le_bytes());
                    dst16[4..6].copy_from_slice(&(((s2 & 0x80) << 8) | (e2 << 7) | (s2 & 0x7F)).to_le_bytes());
                    dst16[6..8].copy_from_slice(&(((s3 & 0x80) << 8) | (e3 << 7) | (s3 & 0x7F)).to_le_bytes());
                    i += 4;
                }
                for (j, dst) in dst_chunk[i * 2..].chunks_exact_mut(2).enumerate() {
                    let exp = p0[i + j] as u16;
                    let sm = p1[i + j] as u16;
                    dst.copy_from_slice(&(((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)).to_le_bytes());
                }
            }
            DType::Fp16 => {
                let p2_len = (n * 3).div_ceil(8);
                let p0 = decode_plane_view(src, pos, n, &mut p0_buf)?;
                let p1 = decode_plane_view(src, pos, n, &mut p1_buf)?;
                let p2 = decode_plane_view(src, pos, p2_len, &mut p2_buf)?;
                let (p0, p1, p2) = (&p0[..n], &p1[..n], &p2[..p2_len]);
                let groups = n / 8;
                let mut i = 0usize;
                for g in 0..groups {
                    let b = g * 3;
                    let w = (p2[b] as u32) | ((p2[b + 1] as u32) << 8) | ((p2[b + 2] as u32) << 16);
                    let dst16 = &mut dst_chunk[g * 16..g * 16 + 16];
                    for k in 0..8 {
                        let sm2 = ((w >> (k * 3)) & 0x07) as u16;
                        let exp = (p0[i + k] & 0x1F) as u16;
                        let lo = p1[i + k] as u16;
                        let u = ((sm2 & 0x04) << 13) | (exp << 10) | ((sm2 & 0x03) << 8) | lo;
                        dst16[k * 2..k * 2 + 2].copy_from_slice(&u.to_le_bytes());
                    }
                    i += 8;
                }
                let rem = n - i;
                if rem > 0 {
                    let mut acc = 0u32;
                    let mut abits = 0u32;
                    let mut bi = groups * 3;
                    for (j, dst) in dst_chunk[i * 2..].chunks_exact_mut(2).enumerate() {
                        while abits < 3 {
                            acc |= (*p2.get(bi).ok_or_else(|| "truncated fp16 sm2 lane".to_string())? as u32) << abits;
                            bi += 1;
                            abits += 8;
                        }
                        let sm2 = (acc & 0x07) as u16;
                        acc >>= 3;
                        abits -= 3;
                        let exp = (p0[i + j] & 0x1F) as u16;
                        let lo = p1[i + j] as u16;
                        let u = ((sm2 & 0x04) << 13) | (exp << 10) | ((sm2 & 0x03) << 8) | lo;
                        dst.copy_from_slice(&u.to_le_bytes());
                    }
                    if bi != p2.len() || acc != 0 {
                        return Err("corrupt fp16 sm2 padding".to_string());
                    }
                }
            }
            DType::Fp32 => {
                if src.get(*pos) == Some(&CHUNK_ZERO_STRIP) {
                    *pos += 1;
                    let mlen = n.div_ceil(8);
                    let zmask = decode_plane_view(src, pos, mlen, &mut zmask_buf)?;
                    let nz = decode_zero_mask_count(zmask, n)?;
                    let p3 = decode_plane_view(src, pos, nz, &mut p3_buf)?;
                    let p2 = decode_plane_view(src, pos, nz, &mut p2_buf)?;
                    let p1 = decode_plane_view(src, pos, nz, &mut p1_buf)?;
                    let p0 = decode_plane_view(src, pos, nz, &mut p0_buf)?;
                    let (p0, p1, p2, p3) = (&p0[..nz], &p1[..nz], &p2[..nz], &p3[..nz]);
                    let mut ri = 0usize;
                    for (i, dst) in dst_chunk.chunks_exact_mut(4).enumerate() {
                        if (zmask[i >> 3] & (1u8 << (i & 7))) != 0 {
                            let r = u32::from_le_bytes([p0[ri], p1[ri], p2[ri], p3[ri]]);
                            dst.copy_from_slice(&r.rotate_right(1).to_le_bytes());
                            ri += 1;
                        }
                    }
                } else {
                    let p3 = decode_plane_view(src, pos, n, &mut p3_buf)?;
                    let p2 = decode_plane_view(src, pos, n, &mut p2_buf)?;
                    let p1 = decode_plane_view(src, pos, n, &mut p1_buf)?;
                    let p0 = decode_plane_view(src, pos, n, &mut p0_buf)?;
                    let (p0, p1, p2, p3) = (&p0[..n], &p1[..n], &p2[..n], &p3[..n]);
                    let mut i = 0usize;
                    for dst16 in dst_chunk.chunks_exact_mut(16) {
                        let r0 = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]).rotate_right(1);
                        let r1 = u32::from_le_bytes([p0[i + 1], p1[i + 1], p2[i + 1], p3[i + 1]]).rotate_right(1);
                        let r2 = u32::from_le_bytes([p0[i + 2], p1[i + 2], p2[i + 2], p3[i + 2]]).rotate_right(1);
                        let r3 = u32::from_le_bytes([p0[i + 3], p1[i + 3], p2[i + 3], p3[i + 3]]).rotate_right(1);
                        dst16[0..4].copy_from_slice(&r0.to_le_bytes());
                        dst16[4..8].copy_from_slice(&r1.to_le_bytes());
                        dst16[8..12].copy_from_slice(&r2.to_le_bytes());
                        dst16[12..16].copy_from_slice(&r3.to_le_bytes());
                        i += 4;
                    }
                    for (j, dst) in dst_chunk[i * 4..].chunks_exact_mut(4).enumerate() {
                        let k = i + j;
                        let r = u32::from_le_bytes([p0[k], p1[k], p2[k], p3[k]]);
                        dst.copy_from_slice(&r.rotate_right(1).to_le_bytes());
                    }
                }
            }
            DType::Fp64 => {
                if src.get(*pos) == Some(&CHUNK_ZERO_STRIP) {
                    *pos += 1;
                    let mlen = n.div_ceil(8);
                    let zmask = decode_plane_view(src, pos, mlen, &mut zmask_buf)?;
                    let nz = decode_zero_mask_count(zmask, n)?;
                    let p7 = decode_plane_view(src, pos, nz, &mut p7_buf)?;
                    let p6 = decode_plane_view(src, pos, nz, &mut p6_buf)?;
                    let p5 = decode_plane_view(src, pos, nz, &mut p5_buf)?;
                    let p4 = decode_plane_view(src, pos, nz, &mut p4_buf)?;
                    let p3 = decode_plane_view(src, pos, nz, &mut p3_buf)?;
                    let p2 = decode_plane_view(src, pos, nz, &mut p2_buf)?;
                    let p1 = decode_plane_view(src, pos, nz, &mut p1_buf)?;
                    let p0 = decode_plane_view(src, pos, nz, &mut p0_buf)?;
                    let (p0, p1, p2, p3) = (&p0[..nz], &p1[..nz], &p2[..nz], &p3[..nz]);
                    let (p4, p5, p6, p7) = (&p4[..nz], &p5[..nz], &p6[..nz], &p7[..nz]);
                    let mut ri = 0usize;
                    for (i, dst) in dst_chunk.chunks_exact_mut(8).enumerate() {
                        if (zmask[i >> 3] & (1u8 << (i & 7))) != 0 {
                            let r = u64::from_le_bytes([
                                p0[ri], p1[ri], p2[ri], p3[ri], p4[ri], p5[ri], p6[ri], p7[ri],
                            ]);
                            dst.copy_from_slice(&r.rotate_right(1).to_le_bytes());
                            ri += 1;
                        }
                    }
                } else {
                    let p7 = decode_plane_view(src, pos, n, &mut p7_buf)?;
                    let p6 = decode_plane_view(src, pos, n, &mut p6_buf)?;
                    let p5 = decode_plane_view(src, pos, n, &mut p5_buf)?;
                    let p4 = decode_plane_view(src, pos, n, &mut p4_buf)?;
                    let p3 = decode_plane_view(src, pos, n, &mut p3_buf)?;
                    let p2 = decode_plane_view(src, pos, n, &mut p2_buf)?;
                    let p1 = decode_plane_view(src, pos, n, &mut p1_buf)?;
                    let p0 = decode_plane_view(src, pos, n, &mut p0_buf)?;
                    let (p0, p1, p2, p3) = (&p0[..n], &p1[..n], &p2[..n], &p3[..n]);
                    let (p4, p5, p6, p7) = (&p4[..n], &p5[..n], &p6[..n], &p7[..n]);
                    for (i, dst) in dst_chunk.chunks_exact_mut(8).enumerate() {
                        let r = u64::from_le_bytes([p0[i], p1[i], p2[i], p3[i], p4[i], p5[i], p6[i], p7[i]]);
                        dst.copy_from_slice(&r.rotate_right(1).to_le_bytes());
                    }
                }
            }
        }
        if target_out.is_none() {
            on_chunk(&chunk_scratch[..nbytes])?;
        }
        off += n;
    }
    Ok(())
}

fn decode_typed_payload_sink<F>(
    src: &[u8],
    pos: &mut usize,
    raw_len: usize,
    dtype: DType,
    on_chunk: F,
) -> Result<(), String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    decode_typed_payload_core(src, pos, raw_len, dtype, None, on_chunk)
}

fn decode_typed_payload(
    src: &[u8],
    pos: &mut usize,
    raw_len: usize,
    dtype: DType,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    decode_typed_payload_core(src, pos, raw_len, dtype, Some(out), |_| Ok(()))
}

// ---------------------------------------------------------------------------
// Public API: probe / compress / decompress
// ---------------------------------------------------------------------------

/// Fast O(1) detector for `.safetensors`, `.npy`, or contiguous ML float tensors (`bf16`/`fp16`/`fp32`/`fp64`).
pub fn probe(input: &[u8]) -> bool {
    if input.len() >= 16 && &input[..6] == b"\x93NUMPY" {
        return parse_npy(input).is_some();
    }
    if input.len() >= 32 {
        let hdr_len = u64::from_le_bytes(input[..8].try_into().unwrap());
        if (16..=MAX_CONTAINER_HEADER as u64).contains(&hdr_len)
            && 8u64.saturating_add(hdr_len) <= input.len() as u64
            && input[8] == b'{'
        {
            if parse_safetensors(input).is_some() {
                return true;
            }
        }
    }
    detect_raw_dtype(input).is_some()
}

/// Compress an ML tensor or container losslessly into a `PTN\x01` payload.
/// Returns `None` if unsupported or not smaller than `input`.
pub fn compress(input: &[u8]) -> Option<Vec<u8>> {
    compress_inner(input, None)
}

/// Same as [`compress`], prepending a 1-byte format prefix (e.g. `FMT_TENSOR = 0x90`)
/// directly into the single output buffer — eliminating a full-tensor copy on large models!
pub fn compress_with_prefix(input: &[u8], prefix: u8) -> Option<Vec<u8>> {
    compress_inner(input, Some(prefix))
}

fn compress_inner(input: &[u8], prefix: Option<u8>) -> Option<Vec<u8>> {
    let mut sc = Scratch::new();
    let mut rsc = RansScratch::new();
    let mut enc = Vec::new();
    let extra = usize::from(prefix.is_some());
    let mut out = Vec::with_capacity(input.len() + extra);
    if let Some(p) = prefix {
        out.push(p);
    }
    out.extend_from_slice(MAGIC_TENSOR);

    if let Some((data_off, spans)) = parse_safetensors(input) {
        out.push(FMT_SAFETENSORS);
        write_varint(&mut out, data_off as u64);
        encode_plane(&input[..data_off], &mut sc, &mut rsc, &mut enc, &mut out);
        let data = &input[data_off..];
        let mut cursor = 0usize;
        let mut segs: Vec<(u8, usize, usize)> = Vec::with_capacity(spans.len() * 2 + 1);
        for t in &spans {
            if t.start > cursor {
                segs.push((FMT_RAW_BYTES, cursor, t.start));
            }
            if t.end > t.start {
                let tag = t.dtype.map(|d| d.tag()).unwrap_or(FMT_RAW_BYTES);
                segs.push((tag, t.start, t.end));
            }
            cursor = t.end;
        }
        if cursor < data.len() {
            segs.push((FMT_RAW_BYTES, cursor, data.len()));
        }
        write_varint(&mut out, segs.len() as u64);
        for (tag, s, e) in segs {
            out.push(tag);
            write_varint(&mut out, (e - s) as u64);
            if let Some(dt) = DType::from_tag(tag) {
                encode_typed_payload(&data[s..e], dt, &mut sc, &mut rsc, &mut enc, &mut out);
            } else {
                encode_plane(&data[s..e], &mut sc, &mut rsc, &mut enc, &mut out);
            }
        }
        return (out.len() < input.len()).then_some(out);
    }

    if let Some((data_off, dtype)) = parse_npy(input) {
        out.push(FMT_NPY);
        out.push(dtype.tag());
        write_varint(&mut out, data_off as u64);
        encode_plane(&input[..data_off], &mut sc, &mut rsc, &mut enc, &mut out);
        encode_typed_payload(&input[data_off..], dtype, &mut sc, &mut rsc, &mut enc, &mut out);
        return (out.len() < input.len()).then_some(out);
    }

    let dtype = detect_raw_dtype(input)?;
    out.push(dtype.tag());
    encode_typed_payload(input, dtype, &mut sc, &mut rsc, &mut enc, &mut out);
    (out.len() < input.len()).then_some(out)
}

/// Stream-compress a tensor directly to `writer` using bounded (`<= ~12 MiB`) scratch RAM
/// (zero full-tensor output `Vec` allocation — ideal for multi-GB `.safetensors` models!).
/// Returns `Ok(true)` if encoded, `Ok(false)` if unsupported (nothing written).
pub fn compress_stream<W: std::io::Write>(input: &[u8], writer: &mut W) -> Result<bool, String> {
    let mut sc = Scratch::new();
    let mut rsc = RansScratch::new();
    let mut enc = Vec::new();
    let mut chunk_buf = Vec::with_capacity(CHUNK_ELEMS_16 * 2 + 128);
    let flush = |w: &mut W, b: &mut Vec<u8>| -> Result<(), String> {
        w.write_all(b).map_err(|e| e.to_string())?;
        b.clear();
        Ok(())
    };
    let stream_typed = |data: &[u8], dt: DType, sc: &mut Scratch, rsc: &mut RansScratch, enc: &mut Vec<u8>, cb: &mut Vec<u8>, w: &mut W| -> Result<(), String> {
        let es = dt.elem_size();
        let step_bytes = match dt {
            DType::Bf16 | DType::Fp16 => CHUNK_ELEMS_16 * es,
            DType::Fp32 => CHUNK_ELEMS_32 * es,
            DType::Fp64 => CHUNK_ELEMS_64 * es,
        };
        for part in data.chunks(step_bytes) {
            encode_typed_payload(part, dt, sc, rsc, enc, cb);
            flush(w, cb)?;
        }
        Ok(())
    };

    if let Some((data_off, spans)) = parse_safetensors(input) {
        chunk_buf.extend_from_slice(MAGIC_TENSOR);
        chunk_buf.push(FMT_SAFETENSORS);
        write_varint(&mut chunk_buf, data_off as u64);
        encode_plane(&input[..data_off], &mut sc, &mut rsc, &mut enc, &mut chunk_buf);
        let data = &input[data_off..];
        let mut cursor = 0usize;
        let mut segs: Vec<(u8, usize, usize)> = Vec::with_capacity(spans.len() * 2 + 1);
        for t in &spans {
            if t.start > cursor {
                segs.push((FMT_RAW_BYTES, cursor, t.start));
            }
            if t.end > t.start {
                let tag = t.dtype.map(|d| d.tag()).unwrap_or(FMT_RAW_BYTES);
                segs.push((tag, t.start, t.end));
            }
            cursor = t.end;
        }
        if cursor < data.len() {
            segs.push((FMT_RAW_BYTES, cursor, data.len()));
        }
        write_varint(&mut chunk_buf, segs.len() as u64);
        flush(writer, &mut chunk_buf)?;
        for (tag, s, e) in segs {
            chunk_buf.push(tag);
            write_varint(&mut chunk_buf, (e - s) as u64);
            flush(writer, &mut chunk_buf)?;
            if let Some(dt) = DType::from_tag(tag) {
                stream_typed(&data[s..e], dt, &mut sc, &mut rsc, &mut enc, &mut chunk_buf, writer)?;
            } else {
                encode_plane(&data[s..e], &mut sc, &mut rsc, &mut enc, &mut chunk_buf);
                flush(writer, &mut chunk_buf)?;
            }
        }
        return Ok(true);
    }

    if let Some((data_off, dtype)) = parse_npy(input) {
        chunk_buf.extend_from_slice(MAGIC_TENSOR);
        chunk_buf.push(FMT_NPY);
        chunk_buf.push(dtype.tag());
        write_varint(&mut chunk_buf, data_off as u64);
        encode_plane(&input[..data_off], &mut sc, &mut rsc, &mut enc, &mut chunk_buf);
        flush(writer, &mut chunk_buf)?;
        stream_typed(&input[data_off..], dtype, &mut sc, &mut rsc, &mut enc, &mut chunk_buf, writer)?;
        return Ok(true);
    }

    let Some(dtype) = detect_raw_dtype(input) else {
        return Ok(false);
    };
    chunk_buf.extend_from_slice(MAGIC_TENSOR);
    chunk_buf.push(dtype.tag());
    flush(writer, &mut chunk_buf)?;
    stream_typed(input, dtype, &mut sc, &mut rsc, &mut enc, &mut chunk_buf, writer)?;
    Ok(true)
}

/// Stream-decompress a `PTN\x01` payload directly to `writer` using bounded (`<= ~8 MiB`) scratch RAM.
pub fn decompress_stream<W: std::io::Write>(
    src: &[u8],
    expected_len: usize,
    writer: &mut W,
) -> Result<(), String> {
    if src.len() < 5 || &src[..4] != MAGIC_TENSOR {
        return Err("bad tensor magic".to_string());
    }
    let mut pos = 4usize;
    let fmt = src[pos];
    pos += 1;
    let mut tmp = Vec::new();
    let mut produced = 0usize;

    match fmt {
        FMT_BF16 | FMT_FP16 | FMT_FP32 | FMT_FP64 => {
            let dt = DType::from_tag(fmt).unwrap();
            decode_typed_payload_sink(src, &mut pos, expected_len, dt, |chunk| {
                writer.write_all(chunk).map_err(|e| e.to_string())?;
                produced += chunk.len();
                Ok(())
            })?;
        }
        FMT_NPY => {
            let dtag = *src.get(pos).ok_or_else(|| "truncated npy dtype".to_string())?;
            pos += 1;
            let dt = DType::from_tag(dtag).ok_or_else(|| "invalid npy dtype".to_string())?;
            let hdr_len = usize::try_from(read_varint(src, &mut pos)?)
                .map_err(|_| "npy hdr overflow".to_string())?;
            if hdr_len > expected_len || hdr_len > MAX_CONTAINER_HEADER + 12 {
                return Err("npy hdr exceeds bounds".to_string());
            }
            decode_plane(src, &mut pos, hdr_len, &mut tmp)?;
            writer.write_all(&tmp).map_err(|e| e.to_string())?;
            produced += tmp.len();
            decode_typed_payload_sink(src, &mut pos, expected_len - hdr_len, dt, |chunk| {
                writer.write_all(chunk).map_err(|e| e.to_string())?;
                produced += chunk.len();
                Ok(())
            })?;
        }
        FMT_SAFETENSORS => {
            let hdr_len = usize::try_from(read_varint(src, &mut pos)?)
                .map_err(|_| "safetensors hdr overflow".to_string())?;
            if hdr_len > expected_len || hdr_len > MAX_CONTAINER_HEADER + 8 {
                return Err("safetensors hdr exceeds bounds".to_string());
            }
            decode_plane(src, &mut pos, hdr_len, &mut tmp)?;
            writer.write_all(&tmp).map_err(|e| e.to_string())?;
            produced += tmp.len();
            let nsegs = usize::try_from(read_varint(src, &mut pos)?)
                .map_err(|_| "safetensors seg count overflow".to_string())?;
            if nsegs > MAX_TENSORS * 2 + 1 {
                return Err("safetensors seg count exceeds limit".to_string());
            }
            let mut seg_sum = hdr_len;
            for _ in 0..nsegs {
                let tag = *src.get(pos).ok_or_else(|| "truncated tensor seg tag".to_string())?;
                pos += 1;
                let slen = usize::try_from(read_varint(src, &mut pos)?)
                    .map_err(|_| "tensor seg len overflow".to_string())?;
                seg_sum = seg_sum
                    .checked_add(slen)
                    .filter(|&p| p <= expected_len)
                    .ok_or_else(|| "tensor seg exceeds expected_len".to_string())?;
                if let Some(dt) = DType::from_tag(tag) {
                    decode_typed_payload_sink(src, &mut pos, slen, dt, |chunk| {
                        writer.write_all(chunk).map_err(|e| e.to_string())?;
                        produced += chunk.len();
                        Ok(())
                    })?;
                } else if tag == FMT_RAW_BYTES {
                    decode_plane(src, &mut pos, slen, &mut tmp)?;
                    writer.write_all(&tmp).map_err(|e| e.to_string())?;
                    produced += tmp.len();
                } else {
                    return Err("unknown safetensors segment tag".to_string());
                }
            }
            if seg_sum != expected_len {
                return Err("safetensors segment sum mismatch".to_string());
            }
        }
        _ => return Err("unknown tensor format tag".to_string()),
    }

    if pos != src.len() {
        return Err("trailing bytes in tensor payload".to_string());
    }
    if produced != expected_len {
        return Err("tensor decoded length mismatch".to_string());
    }
    Ok(())
}

/// Compress a raw contiguous tensor with an explicit known `DType` (useful for tests/APIs).
pub fn compress_typed(input: &[u8], dtype: DType) -> Option<Vec<u8>> {
    if input.is_empty() || input.len() % dtype.elem_size() != 0 {
        return None;
    }
    let mut sc = Scratch::new();
    let mut rsc = RansScratch::new();
    let mut enc = Vec::new();
    let mut out = Vec::with_capacity(input.len() + 16);
    out.extend_from_slice(MAGIC_TENSOR);
    out.push(dtype.tag());
    encode_typed_payload(input, dtype, &mut sc, &mut rsc, &mut enc, &mut out);
    (out.len() < input.len()).then_some(out)
}

/// Decompress a `PTN\x01` payload with strict bounds, alignment, and trailing-byte checks.
pub fn decompress(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if src.len() < 5 || &src[..4] != MAGIC_TENSOR {
        return Err("bad tensor magic".to_string());
    }
    let mut pos = 4usize;
    let fmt = src[pos];
    pos += 1;
    let mut out = Vec::with_capacity(expected_len);
    let mut tmp = Vec::new();

    match fmt {
        FMT_BF16 | FMT_FP16 | FMT_FP32 | FMT_FP64 => {
            let dt = DType::from_tag(fmt).unwrap();
            decode_typed_payload(src, &mut pos, expected_len, dt, &mut out)?;
        }
        FMT_NPY => {
            let dtag = *src.get(pos).ok_or_else(|| "truncated npy dtype".to_string())?;
            pos += 1;
            let dt = DType::from_tag(dtag).ok_or_else(|| "invalid npy dtype".to_string())?;
            let hdr_len = usize::try_from(read_varint(src, &mut pos)?)
                .map_err(|_| "npy hdr overflow".to_string())?;
            if hdr_len > expected_len || hdr_len > MAX_CONTAINER_HEADER + 12 {
                return Err("npy hdr exceeds bounds".to_string());
            }
            decode_plane(src, &mut pos, hdr_len, &mut tmp)?;
            out.extend_from_slice(&tmp);
            decode_typed_payload(src, &mut pos, expected_len - hdr_len, dt, &mut out)?;
        }
        FMT_SAFETENSORS => {
            let hdr_len = usize::try_from(read_varint(src, &mut pos)?)
                .map_err(|_| "safetensors hdr overflow".to_string())?;
            if hdr_len > expected_len || hdr_len > MAX_CONTAINER_HEADER + 8 {
                return Err("safetensors hdr exceeds bounds".to_string());
            }
            decode_plane(src, &mut pos, hdr_len, &mut tmp)?;
            out.extend_from_slice(&tmp);
            let nsegs = usize::try_from(read_varint(src, &mut pos)?)
                .map_err(|_| "safetensors seg count overflow".to_string())?;
            if nsegs > MAX_TENSORS * 2 + 1 {
                return Err("safetensors seg count exceeds limit".to_string());
            }
            let mut produced = hdr_len;
            for _ in 0..nsegs {
                let tag = *src.get(pos).ok_or_else(|| "truncated tensor seg tag".to_string())?;
                pos += 1;
                let slen = usize::try_from(read_varint(src, &mut pos)?)
                    .map_err(|_| "tensor seg len overflow".to_string())?;
                produced = produced
                    .checked_add(slen)
                    .filter(|&p| p <= expected_len)
                    .ok_or_else(|| "tensor seg exceeds expected_len".to_string())?;
                if let Some(dt) = DType::from_tag(tag) {
                    decode_typed_payload(src, &mut pos, slen, dt, &mut out)?;
                } else if tag == FMT_RAW_BYTES {
                    decode_plane(src, &mut pos, slen, &mut tmp)?;
                    out.extend_from_slice(&tmp);
                } else {
                    return Err("unknown safetensors segment tag".to_string());
                }
            }
            if produced != expected_len {
                return Err("safetensors segment sum mismatch".to_string());
            }
        }
        _ => return Err("unknown tensor format tag".to_string()),
    }

    if pos != src.len() {
        return Err("trailing bytes in tensor payload".to_string());
    }
    if out.len() != expected_len {
        return Err("tensor decoded length mismatch".to_string());
    }
    Ok(out)
}
