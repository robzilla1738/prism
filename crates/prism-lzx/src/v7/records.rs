#![forbid(unsafe_code)]
//! PZS v7 schema-free JSONL/NDJSON and structured log template columnarizer (`TransformId::Records`).
//! Extracts repeating line templates in a single pass and encodes each slot's column via
//! `col_entropy` (const, typed delta/arithmetic, dict, dict-RLE, raw blob). Lines that do not
//! match any interned template fall back verbatim (`schema_id = 0`) for 100% byte-exact recovery.

use std::collections::HashMap;

use super::col_entropy::{
    self, decode_blob, decode_i64_series, encode_i64_series_scratch, read_varint, write_varint,
    Scratch,
};

const MAX_SCHEMAS: usize = 64;
const MAX_SLOTS: usize = 64;
const MAX_LINES: usize = 1 << 21;
const MIN_LINES: usize = 16;

const MODE_JSONL: u8 = 1;
const MODE_LOG: u8 = 2;

const COL_RAW: u8 = 0;
const COL_CONST: u8 = 1;
const COL_INT_SERIES: u8 = 2;
const COL_DEC_SERIES: u8 = 3;
const COL_ISO_SERIES: u8 = 4;
const COL_DICT_BYTE: u8 = 5;
const COL_DICT_RLE: u8 = 6;
const COL_COPY_PREV: u8 = 7;
const COL_CLF_SERIES: u8 = 8; // Common Log Format timestamp `DD/Mon/YYYY:HH:MM:SS`
const COL_NULLABLE: u8 = 9;   // Non-nested sentinel mask wrapping a typed/split inner column
const COL_SPLIT: u8 = 10;     // Non-nested alternating ASCII-digit / non-digit sub-columns (<= 16)

const MONTHS: [&[u8; 3]; 12] = [
    b"Jan", b"Feb", b"Mar", b"Apr", b"May", b"Jun",
    b"Jul", b"Aug", b"Sep", b"Oct", b"Nov", b"Dec",
];

const POW10: [i64; 10] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
];

static DIGIT_PAIRS: [[u8; 2]; 100] = {
    let mut t = [[0u8; 2]; 100];
    let mut i = 0;
    while i < 100 {
        t[i] = [b'0' + (i / 10) as u8, b'0' + (i % 10) as u8];
        i += 1;
    }
    t
};

/// Fast O(1) header/sample probe (zero heap allocations).
pub fn probe(input: &[u8]) -> bool {
    if input.len() < 256 {
        return false;
    }
    let sample = &input[..input.len().min(4096)];
    if sample.contains(&0) {
        return false;
    }
    detect_mode(sample, sample.len() < input.len()).is_some()
}

fn detect_mode(sample: &[u8], truncated_tail: bool) -> Option<u8> {
    let (mut json_ok, mut log_ok, mut checked) = (0usize, 0usize, 0usize);
    let mut lines = sample.split(|&b| b == b'\n').peekable();
    while let Some(raw_line) = lines.next() {
        if lines.peek().is_none() && truncated_tail {
            break;
        }
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        checked += 1;
        if line.len() >= 5 && line[0] == b'{' && line[line.len() - 1] == b'}' && line.contains(&b':') {
            json_ok += 1;
        } else if looks_like_log_line(line) {
            log_ok += 1;
        }
        if checked >= 16 {
            break;
        }
    }
    if checked < 4 {
        return None;
    }
    if json_ok * 5 >= checked * 4 {
        Some(MODE_JSONL)
    } else if log_ok * 5 >= checked * 4 {
        Some(MODE_LOG)
    } else {
        None
    }
}

#[inline]
fn looks_like_log_line(line: &[u8]) -> bool {
    if line.len() < 16 {
        return false;
    }
    let has_ts = (line.len() >= 19
        && line[4] == b'-'
        && line[7] == b'-'
        && matches!(line[10], b'T' | b' ')
        && line[13] == b':'
        && line[16] == b':')
        || (line.len() >= 15 && line[3] == b' ' && line[9] == b':' && line[12] == b':');
    let has_bracket_ts = line.windows(4).take(48).any(|w| w == b" - [" || w == b" [20" || w == b" [19");
    let spaces = line.iter().filter(|&&b| b == b' ').count();
    (has_ts || has_bracket_ts) && spaces >= 3
}

/// Parses a flat JSON object line into alternating literal template fragments and value slices.
/// Strings containing backslash escapes keep the surrounding bytes verbatim via fallback.
fn parse_flat_jsonl<'a>(
    line: &'a [u8],
    lits: &mut Vec<&'a [u8]>,
    vals: &mut Vec<&'a [u8]>,
) -> bool {
    lits.clear();
    vals.clear();
    if line.len() < 4 || line[0] != b'{' || line[line.len() - 1] != b'}' {
        return false;
    }
    let mut i = 1usize;
    let end = line.len() - 1;
    let mut lit_start = 0usize;

    loop {
        while i < end && matches!(line[i], b' ' | b'\t') {
            i += 1;
        }
        if i == end {
            break;
        }
        // Key must be a simple unescaped quoted string.
        if line[i] != b'"' {
            return false;
        }
        i += 1;
        while i < end && line[i] != b'"' {
            if line[i] == b'\\' || line[i] == 0 {
                return false;
            }
            i += 1;
        }
        if i >= end || line[i] != b'"' {
            return false;
        }
        i += 1;
        while i < end && matches!(line[i], b' ' | b'\t') {
            i += 1;
        }
        if i >= end || line[i] != b':' {
            return false;
        }
        i += 1;
        while i < end && matches!(line[i], b' ' | b'\t') {
            i += 1;
        }
        if i >= end || vals.len() >= MAX_SLOTS {
            return false;
        }

        // Value slice (flat string, number, bool, or null).
        let vstart;
        let vend;
        if line[i] == b'"' {
            // Keep opening and closing quotes in the literal template so inner strings are clean values.
            i += 1;
            lits.push(&line[lit_start..i]);
            vstart = i;
            while i < end && line[i] != b'"' {
                if line[i] == b'\\' || line[i] == 0 {
                    return false;
                }
                i += 1;
            }
            if i >= end || line[i] != b'"' {
                return false;
            }
            vend = i;
            lit_start = i;
            i += 1;
        } else if line[i] == b'{' || line[i] == b'[' {
            return false;
        } else {
            lits.push(&line[lit_start..i]);
            vstart = i;
            while i < end && !matches!(line[i], b',' | b' ' | b'\t') {
                if line[i] == 0 {
                    return false;
                }
                i += 1;
            }
            vend = i;
            if vend == vstart {
                return false;
            }
            lit_start = i;
        }
        vals.push(&line[vstart..vend]);

        while i < end && matches!(line[i], b' ' | b'\t') {
            i += 1;
        }
        if i < end {
            if line[i] != b',' {
                return false;
            }
            i += 1;
        }
    }
    if vals.is_empty() {
        return false;
    }
    lits.push(&line[lit_start..]);
    true
}

/// Tokenizes a structured log line into alternating separator/punctuation literals and value slots.
fn parse_log_line<'a>(
    line: &'a [u8],
    lits: &mut Vec<&'a [u8]>,
    vals: &mut Vec<&'a [u8]>,
) -> bool {
    lits.clear();
    vals.clear();
    let mut i = 0usize;
    let mut lit_start = 0usize;
    while i < line.len() && vals.len() < MAX_SLOTS {
        while i < line.len() && matches!(line[i], b' ' | b'\t' | b'[' | b']' | b'"' | b'=' | b',') {
            i += 1;
        }
        if i >= line.len() {
            break;
        }
        lits.push(&line[lit_start..i]);
        let vstart = i;
        while i < line.len() && !matches!(line[i], b' ' | b'\t' | b'[' | b']' | b'"' | b'=' | b',') {
            if line[i] == 0 {
                return false;
            }
            i += 1;
        }
        if i == vstart {
            return false;
        }
        vals.push(&line[vstart..i]);
        lit_start = i;
    }
    if i < line.len() || vals.len() < 3 {
        return false;
    }
    lits.push(&line[lit_start..]);
    true
}

struct SchemaData {
    literals: Vec<Vec<u8>>,
    /// Zero-copy `(start, end)` ranges referencing `input` directly.
    cols: Vec<Vec<(u32, u32)>>,
    rows: usize,
}

#[inline]
fn parse_int_canonical(s: &[u8]) -> Option<i64> {
    if s.is_empty() || s.len() > 20 {
        return None;
    }
    let neg = s[0] == b'-';
    let d = if neg { &s[1..] } else { s };
    if d.is_empty() || (d.len() > 1 && d[0] == b'0') {
        return None;
    }
    let mut n = 0u64;
    for &b in d {
        let digit = b.wrapping_sub(b'0');
        if digit > 9 {
            return None;
        }
        n = n.checked_mul(10)?.checked_add(digit as u64)?;
    }
    if neg {
        if n == 0 || n > (1u64 << 63) {
            return None;
        }
        Some(if n == (1u64 << 63) { i64::MIN } else { -(n as i64) })
    } else if n <= i64::MAX as u64 {
        Some(n as i64)
    } else {
        None
    }
}

#[inline]
fn parse_dec_canonical(s: &[u8]) -> Option<(i64, u8)> {
    let neg = s.first() == Some(&b'-');
    let body = if neg { &s[1..] } else { s };
    if body.is_empty() || body.len() > 15 {
        return None;
    }
    let dot = body.iter().position(|&b| b == b'.').unwrap_or(body.len());
    if dot == 0 || (dot > 1 && body[0] == b'0') {
        return None;
    }
    let mut n = 0i64;
    for &b in &body[..dot] {
        let digit = b.wrapping_sub(b'0');
        if digit > 9 {
            return None;
        }
        n = n * 10 + digit as i64;
    }
    let mut scale = 0u8;
    if dot < body.len() {
        let frac = &body[dot + 1..];
        if frac.is_empty() || frac.len() > 9 {
            return None;
        }
        scale = frac.len() as u8;
        let mut f = 0i64;
        for &b in frac {
            let digit = b.wrapping_sub(b'0');
            if digit > 9 {
                return None;
            }
            f = f * 10 + digit as i64;
        }
        n = n.checked_mul(POW10[scale as usize])?.checked_add(f)?;
    }
    if neg && n == 0 {
        return None;
    }
    Some((if neg { -n } else { n }, scale))
}

#[inline]
fn parse_2d(s: &[u8], i: usize) -> Option<i64> {
    let a = s.get(i)?.wrapping_sub(b'0');
    let b = s.get(i + 1)?.wrapping_sub(b'0');
    if a > 9 || b > 9 {
        return None;
    }
    Some((a as i64) * 10 + b as i64)
}

#[inline]
fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

#[inline]
fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap(y) { 29 } else { 28 },
        _ => 0,
    }
}

#[inline]
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe + 719468
}

#[inline]
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z - 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (y + i64::from(m <= 2), m, d)
}

#[inline]
fn parse_clf_ts(s: &[u8]) -> Option<i64> {
    if s.len() != 20 || s[2] != b'/' || s[6] != b'/' || s[11] != b':' || s[14] != b':' || s[17] != b':' {
        return None;
    }
    let mon = match (s[3], s[4], s[5]) {
        (b'J', b'a', b'n') => 1,
        (b'F', b'e', b'b') => 2,
        (b'M', b'a', b'r') => 3,
        (b'A', b'p', b'r') => 4,
        (b'M', b'a', b'y') => 5,
        (b'J', b'u', b'n') => 6,
        (b'J', b'u', b'l') => 7,
        (b'A', b'u', b'g') => 8,
        (b'S', b'e', b'p') => 9,
        (b'O', b'c', b't') => 10,
        (b'N', b'o', b'v') => 11,
        (b'D', b'e', b'c') => 12,
        _ => return None,
    };
    let d = parse_2d(s, 0)?;
    let y = parse_2d(s, 7)? * 100 + parse_2d(s, 9)?;
    let h = parse_2d(s, 12)?;
    let min = parse_2d(s, 15)?;
    let sec = parse_2d(s, 18)?;
    if y < 1970 || d < 1 || d > days_in_month(y, mon) || h >= 24 || min >= 60 || sec >= 60 {
        return None;
    }
    Some(days_from_civil(y, mon, d) * 86400 + h * 3600 + min * 60 + sec)
}

#[inline]
fn write_clf_ts_slice(dst: &mut [u8], secs: i64, clf_cache: &mut (i64, [u8; 20])) -> Result<usize, String> {
    if secs < 0 {
        return Err("record clf timestamp out of range".to_string());
    }
    let prev = clf_cache.0;
    if prev >= 0 {
        let delta = secs - prev;
        if delta == 0 {
            dst[..20].copy_from_slice(&clf_cache.1);
            return Ok(20);
        }
        if (1..60).contains(&delta) && (prev % 60) + delta < 60 {
            let ss = DIGIT_PAIRS[(secs % 60) as usize];
            clf_cache.0 = secs;
            clf_cache.1[18] = ss[0];
            clf_cache.1[19] = ss[1];
            dst[..20].copy_from_slice(&clf_cache.1);
            return Ok(20);
        }
    }
    let day = secs.div_euclid(86400);
    if day >= 10_000 * 372 {
        return Err("record clf timestamp out of range".to_string());
    }
    let prev_day = if prev >= 0 { prev / 86400 } else { -1 };
    if prev_day != day {
        let (y, m, d) = civil_from_days(day);
        let y = y as usize;
        let da = DIGIT_PAIRS[d as usize];
        let mo = MONTHS[(m - 1) as usize];
        let a = DIGIT_PAIRS[(y / 100) % 100];
        let b = DIGIT_PAIRS[y % 100];
        clf_cache.1[..11].copy_from_slice(&[da[0], da[1], b'/', mo[0], mo[1], mo[2], b'/', a[0], a[1], b[0], b[1]]);
        clf_cache.1[11] = b':';
        clf_cache.1[14] = b':';
        clf_cache.1[17] = b':';
    }
    let rem = secs % 86400;
    let hr = DIGIT_PAIRS[(rem / 3600) as usize];
    let mi = DIGIT_PAIRS[((rem / 60) % 60) as usize];
    let se = DIGIT_PAIRS[(rem % 60) as usize];
    clf_cache.0 = secs;
    clf_cache.1[12] = hr[0]; clf_cache.1[13] = hr[1];
    clf_cache.1[15] = mi[0]; clf_cache.1[16] = mi[1];
    clf_cache.1[18] = se[0]; clf_cache.1[19] = se[1];
    dst[..20].copy_from_slice(&clf_cache.1);
    Ok(20)
}

/// Parses ISO-8601 seconds (`YYYY-MM-DDTHH:MM:SS` or space) with optional `Z` suffix.
#[inline]
fn parse_iso_ts(s: &[u8]) -> Option<(i64, u8)> {
    let (body, ts_flags) = if s.len() == 20 && s[19] == b'Z' {
        (&s[..19], 2u8)
    } else if s.len() == 19 {
        (s, 0u8)
    } else {
        return None;
    };
    if body[4] != b'-' || body[7] != b'-' || body[13] != b':' || body[16] != b':' {
        return None;
    }
    let sep_bit = match body[10] {
        b'T' => 0u8,
        b' ' => 1u8,
        _ => return None,
    };
    let y = parse_2d(body, 0)? * 100 + parse_2d(body, 2)?;
    let m = parse_2d(body, 5)?;
    let d = parse_2d(body, 8)?;
    let h = parse_2d(body, 11)?;
    let min = parse_2d(body, 14)?;
    let sec = parse_2d(body, 17)?;
    if !(1..=12).contains(&m) || d < 1 || d > days_in_month(y, m) || h >= 24 || min >= 60 || sec >= 60 {
        return None;
    }
    Some((days_from_civil(y, m, d) * 86400 + h * 3600 + min * 60 + sec, ts_flags | sep_bit))
}

fn format_iso_ts(out: &mut Vec<u8>, secs: i64, ts_flags: u8, day_cache: &mut (i64, [u8; 10])) -> Result<(), String> {
    let day = secs.div_euclid(86400);
    if secs < 0 || day >= 10_000 * 372 {
        return Err("record timestamp out of range".to_string());
    }
    if day_cache.0 != day {
        let (y, m, d) = civil_from_days(day);
        let y = y as usize;
        let a = DIGIT_PAIRS[(y / 100) % 100];
        let b = DIGIT_PAIRS[y % 100];
        let mo = DIGIT_PAIRS[m as usize];
        let da = DIGIT_PAIRS[d as usize];
        *day_cache = (day, [a[0], a[1], b[0], b[1], b'-', mo[0], mo[1], b'-', da[0], da[1]]);
    }
    let rem = secs % 86400;
    let hr = DIGIT_PAIRS[(rem / 3600) as usize];
    let mi = DIGIT_PAIRS[((rem / 60) % 60) as usize];
    let se = DIGIT_PAIRS[(rem % 60) as usize];
    let sep = if ts_flags & 1 != 0 { b' ' } else { b'T' };
    out.extend_from_slice(&day_cache.1);
    out.extend_from_slice(&[sep, hr[0], hr[1], b':', mi[0], mi[1], b':', se[0], se[1]]);
    if ts_flags & 2 != 0 {
        out.push(b'Z');
    }
    Ok(())
}

/// Direct slice decimal formatter (no per-digit `Vec::push` capacity checks).
/// Caller guarantees `dst.len() >= 24`.
#[inline]
fn write_dec_slice(dst: &mut [u8], x: i64, low: u8, high: u8) -> usize {
    let mut dummy = (0u64, [0u8; 7]);
    write_dec_slice_cached(dst, x, low, high, &mut dummy)
}

#[inline]
fn write_dec_slice_cached(dst: &mut [u8], x: i64, low: u8, high: u8, ms_cache: &mut (u64, [u8; 7])) -> usize {
    let mut rp = 0usize;
    if x < 0 {
        dst[0] = b'-';
        rp = 1;
    }
    let mut n = x.unsigned_abs();
    if high == 0 {
        if n < 10_000 {
            let n32 = n as u32;
            if n32 < 10 {
                dst[rp] = b'0' + n32 as u8;
                return rp + 1;
            }
            if n32 < 100 {
                let p = DIGIT_PAIRS[n32 as usize];
                dst[rp] = p[0];
                dst[rp + 1] = p[1];
                return rp + 2;
            }
            if n32 < 1000 {
                let p = DIGIT_PAIRS[(n32 % 100) as usize];
                dst[rp] = b'0' + (n32 / 100) as u8;
                dst[rp + 1] = p[0];
                dst[rp + 2] = p[1];
                return rp + 3;
            }
            let a = DIGIT_PAIRS[(n32 / 100) as usize];
            let b = DIGIT_PAIRS[(n32 % 100) as usize];
            dst[rp] = a[0];
            dst[rp + 1] = a[1];
            dst[rp + 2] = b[0];
            dst[rp + 3] = b[1];
            return rp + 4;
        }
        // Fast 5..8-digit integer formatting via DIGIT_PAIRS (eliminates reverse scratch loop on IDs/counters).
        if n < 100_000_000 {
            let n32 = n as u32;
            let hi = n32 / 10_000;
            let lo = n32 - hi * 10_000;
            let c = DIGIT_PAIRS[(lo / 100) as usize];
            let d = DIGIT_PAIRS[(lo % 100) as usize];
            if hi < 10 {
                dst[rp] = b'0' + hi as u8;
                rp += 1;
            } else if hi < 100 {
                let p = DIGIT_PAIRS[hi as usize];
                dst[rp] = p[0];
                dst[rp + 1] = p[1];
                rp += 2;
            } else if hi < 1000 {
                let p = DIGIT_PAIRS[(hi % 100) as usize];
                dst[rp] = b'0' + (hi / 100) as u8;
                dst[rp + 1] = p[0];
                dst[rp + 2] = p[1];
                rp += 3;
            } else {
                let a = DIGIT_PAIRS[(hi / 100) as usize];
                let b = DIGIT_PAIRS[(hi % 100) as usize];
                dst[rp] = a[0];
                dst[rp + 1] = a[1];
                dst[rp + 2] = b[0];
                dst[rp + 3] = b[1];
                rp += 4;
            }
            dst[rp] = c[0];
            dst[rp + 1] = c[1];
            dst[rp + 2] = d[0];
            dst[rp + 3] = d[1];
            return rp + 4;
        }
        // Cached 13-digit epoch-ms formatter: 2 compares + 1 u32 sub on consecutive rows (zero u64 divs!).
        if n >= 1_000_000_000_000 && n < 10_000_000_000_000 {
            let lo = if ms_cache.0 != 0 && n >= ms_cache.0 && n - ms_cache.0 < 1_000_000 {
                (n - ms_cache.0) as u32
            } else {
                let hi = (n / 1_000_000) as u32;
                let rem = (n - hi as u64 * 1_000_000) as u32;
                let h0 = hi / 10_000;
                let p0 = DIGIT_PAIRS[(h0 % 100) as usize];
                let p1 = DIGIT_PAIRS[((hi / 100) % 100) as usize];
                let p2 = DIGIT_PAIRS[(hi % 100) as usize];
                ms_cache.0 = hi as u64 * 1_000_000;
                ms_cache.1 = [b'0' + (h0 / 100) as u8, p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]];
                rem
            };
            dst[rp..rp + 7].copy_from_slice(&ms_cache.1);
            let q0 = DIGIT_PAIRS[(lo / 10_000) as usize];
            let q1 = DIGIT_PAIRS[((lo / 100) % 100) as usize];
            let q2 = DIGIT_PAIRS[(lo % 100) as usize];
            dst[rp + 7] = q0[0];
            dst[rp + 8] = q0[1];
            dst[rp + 9] = q1[0];
            dst[rp + 10] = q1[1];
            dst[rp + 11] = q2[0];
            dst[rp + 12] = q2[1];
            return rp + 13;
        }
    } else if high == 2 && n < 100_000 && (low == 2 || n % 10 != 0) {
        let n32 = n as u32;
        let ip = n32 / 100;
        let fp = DIGIT_PAIRS[(n32 % 100) as usize];
        if ip < 10 {
            dst[rp] = b'0' + ip as u8;
            dst[rp + 1] = b'.';
            dst[rp + 2] = fp[0];
            dst[rp + 3] = fp[1];
            return rp + 4;
        } else if ip < 100 {
            let p = DIGIT_PAIRS[ip as usize];
            dst[rp] = p[0];
            dst[rp + 1] = p[1];
            dst[rp + 2] = b'.';
            dst[rp + 3] = fp[0];
            dst[rp + 4] = fp[1];
            return rp + 5;
        } else {
            let p = DIGIT_PAIRS[(ip % 100) as usize];
            dst[rp] = b'0' + (ip / 100) as u8;
            dst[rp + 1] = p[0];
            dst[rp + 2] = p[1];
            dst[rp + 3] = b'.';
            dst[rp + 4] = fp[0];
            dst[rp + 5] = fp[1];
            return rp + 6;
        }
    }
    let mut scale = high as usize;
    while scale > low as usize && n % 10 == 0 {
        scale -= 1;
        n /= 10;
    }
    let mut buf = [0u8; 22];
    let mut pos = buf.len();
    for _ in 0..scale {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    if scale > 0 {
        pos -= 1;
        buf[pos] = b'.';
    }
    loop {
        if n >= 10 {
            pos -= 2;
            let p = DIGIT_PAIRS[(n % 100) as usize];
            buf[pos] = p[0];
            buf[pos + 1] = p[1];
            n /= 100;
            if n == 0 {
                break;
            }
        } else {
            pos -= 1;
            buf[pos] = b'0' + n as u8;
            break;
        }
    }
    let len = buf.len() - pos;
    dst[rp..rp + len].copy_from_slice(&buf[pos..]);
    rp + len
}

fn write_dec(out: &mut Vec<u8>, x: i64, low: u8, high: u8) {
    let mut buf = [0u8; 24];
    let len = write_dec_slice(&mut buf, x, low, high);
    out.extend_from_slice(&buf[..len]);
}

/// Single-pass template matcher starting directly at `body[pos..]` (avoids separate `\n` pre-scan).
/// Returns `Some((next_pos, line_end))` on match (`next_pos` sits after `\n`, or `body.len()` at EOF).
#[inline]
fn try_match_schema_at(
    body: &[u8],
    pos: usize,
    crlf: bool,
    lits: &[Vec<u8>],
    mode: u8,
    base_off: u32,
    out_ranges: &mut [(u32, u32)],
) -> Option<usize> {
    let ncols = lits.len() - 1;
    let rest = &body[pos..];
    let l0 = lits[0].as_slice();
    if !rest.starts_with(l0) {
        return None;
    }
    let mut p = pos + l0.len();
    let blen = body.len();
    for ci in 0..ncols {
        let next_lit = lits[ci + 1].as_slice();
        let is_last = ci + 1 == ncols;
        let term = if is_last && next_lit.is_empty() {
            if crlf { b'\r' } else { b'\n' }
        } else if let Some(&t) = next_lit.first() {
            t
        } else {
            return None;
        };
        let vstart = p;
        if mode == MODE_JSONL {
            let prev_quoted = lits[ci].ends_with(b"\"");
            if prev_quoted {
                while p < blen && body[p] != b'"' {
                    if matches!(body[p], b'\\' | b'\n' | 0) {
                        return None;
                    }
                    p += 1;
                }
            } else {
                while p < blen && body[p] != term {
                    if matches!(body[p], b',' | b' ' | b'\t' | b'{' | b'[' | b'"' | b'\n' | 0) {
                        return None;
                    }
                    p += 1;
                }
                if p == vstart {
                    return None;
                }
            }
        } else {
            while p < blen && body[p] != term {
                if matches!(body[p], b' ' | b'\t' | b'[' | b']' | b'"' | b'=' | b',' | b'\n' | 0) {
                    return None;
                }
                p += 1;
            }
            if p == vstart {
                return None;
            }
        }
        if !body[p..].starts_with(next_lit) {
            return None;
        }
        out_ranges[ci] = (base_off + vstart as u32, base_off + p as u32);
        p += next_lit.len();
        if is_last {
            if crlf {
                if p == blen {
                    return None; // Caller validates trailing CR on final line cleanly.
                }
                if body.get(p) != Some(&b'\r') {
                    return None;
                }
                p += 1;
            }
            if p == blen {
                return Some(blen);
            }
            if body[p] == b'\n' {
                return Some(p + 1);
            }
            return None;
        }
    }
    None
}

fn split_digit_runs<'a>(s: &'a [u8], out: &mut Vec<&'a [u8]>) -> bool {
    out.clear();
    if s.is_empty() {
        return false;
    }
    let mut i = 0usize;
    while i < s.len() {
        if out.len() >= 16 {
            return false;
        }
        let is_dig = s[i].is_ascii_digit();
        let st = i;
        i += 1;
        while i < s.len() && s[i].is_ascii_digit() == is_dig {
            i += 1;
        }
        out.push(&s[st..i]);
    }
    !out.is_empty()
}

fn try_encode_split(
    input: &[u8],
    col: &[(u32, u32)],
    level: u8,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) -> bool {
    let cell = |r: &(u32, u32)| -> &[u8] { &input[r.0 as usize..r.1 as usize] };
    if col.len() < 16 {
        return false;
    }
    let first = cell(&col[0]);
    let mut segs: Vec<&[u8]> = Vec::with_capacity(16);
    if !split_digit_runs(first, &mut segs) || segs.len() < 2 {
        return false;
    }
    let nparts = segs.len();
    let first_dig = first[0].is_ascii_digit();
    // Fast sample validation (avoids allocating part buffers on irregular prose columns).
    for r in col.iter().take(64) {
        let s = cell(r);
        if s.is_empty() || s[0].is_ascii_digit() != first_dig || !split_digit_runs(s, &mut segs) || segs.len() != nparts {
            return false;
        }
    }
    let mut part_bufs: Vec<Vec<u8>> = vec![Vec::new(); nparts];
    let mut part_cols: Vec<Vec<(u32, u32)>> = vec![Vec::with_capacity(col.len()); nparts];
    for r in col {
        let s = cell(r);
        if s.is_empty() || s[0].is_ascii_digit() != first_dig || !split_digit_runs(s, &mut segs) || segs.len() != nparts {
            return false;
        }
        for (pi, &seg) in segs.iter().enumerate() {
            let buf = &mut part_bufs[pi];
            let Ok(st) = u32::try_from(buf.len()) else { return false; };
            let Ok(en) = u32::try_from(buf.len() + seg.len()) else { return false; };
            buf.extend_from_slice(seg);
            part_cols[pi].push((st, en));
        }
    }
    let mut body = Vec::with_capacity(256);
    body.push(nparts as u8);
    for pi in 0..nparts {
        encode_col_inner(&part_bufs[pi], &part_cols[pi], &[], level, false, sc, &mut body);
    }
    let raw_total: usize = part_bufs.iter().map(|b| b.len()).sum();
    if body.len() + 1 >= raw_total {
        return false;
    }
    out.push(COL_SPLIT);
    out.extend_from_slice(&body);
    true
}

fn try_encode_nullable(
    input: &[u8],
    col: &[(u32, u32)],
    level: u8,
    require_sample_hit: bool,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) -> bool {
    if col.len() < 16 {
        return false;
    }
    let cell = |r: &(u32, u32)| -> &[u8] { &input[r.0 as usize..r.1 as usize] };
    let mid = col[col.len() / 2];
    let q3 = col[(col.len() * 3) / 4];
    let last = col[col.len() - 1];
    for sent in [b"null".as_slice(), b"".as_slice()] {
        if require_sample_hit {
            let hit = col.iter().take(256).any(|r| cell(r) == sent)
                || cell(&mid) == sent
                || cell(&q3) == sent
                || cell(&last) == sent;
            if !hit {
                continue;
            }
        }
        let mut mask = Vec::with_capacity(col.len());
        let mut inner = Vec::with_capacity(col.len());
        let mut nulls = 0usize;
        for &r in col {
            if cell(&r) == sent {
                mask.push(0);
                nulls += 1;
            } else {
                mask.push(1);
                inner.push(r);
            }
        }
        if nulls == 0 || inner.is_empty() {
            continue;
        }
        let mut inner_enc = Vec::new();
        encode_col_inner(input, &inner, &[], level, false, sc, &mut inner_enc);
        if matches!(inner_enc.first(), Some(&COL_RAW) | None) {
            continue;
        }
        out.push(COL_NULLABLE);
        write_varint(out, sent.len() as u64);
        out.extend_from_slice(sent);
        col_entropy::write_block_scratch(out, &mask, false, false, sc);
        out.extend_from_slice(&inner_enc);
        return true;
    }
    false
}

fn encode_col(
    input: &[u8],
    col: &[(u32, u32)],
    prev_cols: &[Vec<(u32, u32)>],
    level: u8,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) {
    encode_col_inner(input, col, prev_cols, level, true, sc, out);
}

fn encode_col_inner(
    input: &[u8],
    col: &[(u32, u32)],
    prev_cols: &[Vec<(u32, u32)>],
    level: u8,
    allow_wrap: bool,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) {
    let cell = |r: &(u32, u32)| -> &[u8] { &input[r.0 as usize..r.1 as usize] };
    let first = cell(&col[0]);
    if col.iter().all(|v| cell(v) == first) {
        out.push(COL_CONST);
        write_varint(out, first.len() as u64);
        out.extend_from_slice(first);
        return;
    }
    for (pidx, pcol) in prev_cols.iter().enumerate() {
        if pcol.len() == col.len()
            && cell(&pcol[0]) == first
            && pcol.iter().zip(col.iter()).all(|(a, b)| cell(a) == cell(b))
        {
            out.push(COL_COPY_PREV);
            out.push(pidx as u8);
            return;
        }
    }
    if parse_clf_ts(first).is_some() {
        let mut vals = Vec::with_capacity(col.len());
        let mut ok = true;
        let mut last_day_bytes = [0u8; 11];
        let mut last_midnight = -1i64;
        for r in col {
            let s = cell(r);
            if s.len() != 20 || s[2] != b'/' || s[6] != b'/' || s[11] != b':' || s[14] != b':' || s[17] != b':' {
                ok = false;
                break;
            }
            if last_midnight >= 0 && &s[..11] == &last_day_bytes {
                if let (Some(h), Some(min), Some(sec)) = (parse_2d(s, 12), parse_2d(s, 15), parse_2d(s, 18)) {
                    if h < 24 && min < 60 && sec < 60 {
                        vals.push(last_midnight + h * 3600 + min * 60 + sec);
                        continue;
                    }
                }
                ok = false;
                break;
            }
            if let Some(v) = parse_clf_ts(s) {
                last_day_bytes.copy_from_slice(&s[..11]);
                last_midnight = v.div_euclid(86400) * 86400;
                vals.push(v);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            out.push(COL_CLF_SERIES);
            encode_i64_series_scratch(&vals, level, sc, out);
            return;
        }
    }
    if let Some((_, ts_flags)) = parse_iso_ts(first) {
        let mut vals = Vec::with_capacity(col.len());
        let mut ok = true;
        for r in col {
            if let Some((v, f)) = parse_iso_ts(cell(r)) {
                if f == ts_flags {
                    vals.push(v);
                    continue;
                }
            }
            ok = false;
            break;
        }
        if ok {
            out.push(COL_ISO_SERIES);
            out.push(ts_flags);
            encode_i64_series_scratch(&vals, level, sc, out);
            return;
        }
    }
    if parse_int_canonical(first).is_some() {
        let mut vals = Vec::with_capacity(col.len());
        let mut ok = true;
        for r in col {
            if let Some(v) = parse_int_canonical(cell(r)) {
                vals.push(v);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            out.push(COL_INT_SERIES);
            encode_i64_series_scratch(&vals, level, sc, out);
            return;
        }
    }
    if parse_dec_canonical(first).is_some() {
        let mut raw = Vec::with_capacity(col.len());
        let (mut low, mut high) = (9u8, 0u8);
        let mut ok = true;
        for r in col {
            if let Some((v, sc_d)) = parse_dec_canonical(cell(r)) {
                low = low.min(sc_d);
                high = high.max(sc_d);
                raw.push((v, sc_d));
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let mut scaled = Vec::with_capacity(raw.len());
            for (v, sc_d) in raw {
                if sc_d > low && v % 10 == 0 {
                    ok = false;
                    break;
                }
                match if sc_d != high { v.checked_mul(POW10[(high - sc_d) as usize]) } else { Some(v) } {
                    Some(x) => scaled.push(x),
                    None => { ok = false; break; }
                }
            }
            if ok {
                out.push(COL_DEC_SERIES);
                out.push(low);
                out.push(high);
                encode_i64_series_scratch(&scaled, level, sc, out);
                return;
            }
        }
    }
    if allow_wrap && try_encode_nullable(input, col, level, true, sc, out) {
        return;
    }
    if col.len() >= 8 {
        // Fast FNV-1a open-addressed cache avoids SipHash on every cell; falls back to HashMap above 256 entries.
        let mut entries: Vec<&[u8]> = Vec::new();
        let mut ids = Vec::with_capacity(col.len());
        let mut ok = true;
        let mut prev_c: &[u8] = &[];
        let mut prev_id = 0u32;
        let mut have_prev = false;
        let mut fast_tab = [u16::MAX; 1024];
        let mut use_map: Option<HashMap<&[u8], u32>> = None;
        for r in col {
            let sl = cell(r);
            let id = if have_prev && sl == prev_c {
                prev_id
            } else if let Some(ref mut map) = use_map {
                if let Some(&id) = map.get(sl) {
                    id
                } else {
                    if entries.len() >= 16384 || entries.len() * 2 > col.len() {
                        ok = false;
                        break;
                    }
                    let id = entries.len() as u32;
                    map.insert(sl, id);
                    entries.push(sl);
                    id
                }
            } else {
                let mut h = 0x811c_9dc5u32;
                for &b in sl {
                    h = (h ^ b as u32).wrapping_mul(0x0100_0193);
                }
                let mut slot = (h as usize) & 1023;
                let mut hit = None;
                let mut probes = 0usize;
                while fast_tab[slot] != u16::MAX && probes < 16 {
                    let cand = fast_tab[slot] as usize;
                    if entries[cand] == sl {
                        hit = Some(cand as u32);
                        break;
                    }
                    slot = (slot + 1) & 1023;
                    probes += 1;
                }
                if let Some(id) = hit {
                    id
                } else if entries.len() < 256 && probes < 16 && fast_tab[slot] == u16::MAX {
                    if entries.len() * 2 > col.len() {
                        ok = false;
                        break;
                    }
                    let id = entries.len() as u32;
                    fast_tab[slot] = id as u16;
                    entries.push(sl);
                    id
                } else {
                    let mut map: HashMap<&[u8], u32> = HashMap::with_capacity(entries.len() * 2 + 16);
                    for (ei, &e) in entries.iter().enumerate() {
                        map.insert(e, ei as u32);
                    }
                    if let Some(&id) = map.get(sl) {
                        use_map = Some(map);
                        id
                    } else {
                        if entries.len() >= 16384 || entries.len() * 2 > col.len() {
                            ok = false;
                            break;
                        }
                        let id = entries.len() as u32;
                        map.insert(sl, id);
                        entries.push(sl);
                        use_map = Some(map);
                        id
                    }
                }
            };
            prev_c = sl;
            prev_id = id;
            have_prev = true;
            ids.push(id);
        }
        if ok {
            let mut dict_blob = Vec::with_capacity(entries.len() * 10);
            write_varint(&mut dict_blob, entries.len() as u64);
            for e in &entries {
                write_varint(&mut dict_blob, e.len() as u64);
                dict_blob.extend_from_slice(e);
            }
            let mut packed_dict = Vec::with_capacity(dict_blob.len() + 8);
            col_entropy::encode_bytes_scratch(&dict_blob, dict_blob.len() >= 1024, level >= 5, sc, &mut packed_dict);

            let mut rvals = Vec::new();
            let mut rruns = Vec::new();
            let mut i = 0usize;
            while i < ids.len() {
                let v = ids[i];
                let mut j = i + 1;
                while j < ids.len() && ids[j] == v {
                    j += 1;
                }
                rvals.push(v as i64);
                rruns.push((j - i - 1) as i64);
                i = j;
            }
            if rvals.len() * 3 < col.len() || entries.len() > 256 {
                out.push(COL_DICT_RLE);
                write_varint(out, dict_blob.len() as u64);
                write_varint(out, packed_dict.len() as u64);
                out.extend_from_slice(&packed_dict);
                write_varint(out, rvals.len() as u64);
                encode_i64_series_scratch(&rvals, level, sc, out);
                encode_i64_series_scratch(&rruns, level, sc, out);
            } else {
                out.push(COL_DICT_BYTE);
                write_varint(out, dict_blob.len() as u64);
                write_varint(out, packed_dict.len() as u64);
                out.extend_from_slice(&packed_dict);
                let byte_ids: Vec<u8> = ids.iter().map(|&id| id as u8).collect();
                col_entropy::write_block_scratch(out, &byte_ids, true, level >= 5, sc);
            }
            return;
        }
    }
    if allow_wrap && try_encode_nullable(input, col, level, false, sc, out) {
        return;
    }
    if allow_wrap && try_encode_split(input, col, level, sc, out) {
        return;
    }
    let mut raw_buf = Vec::new();
    for r in col {
        let sl = cell(r);
        write_varint(&mut raw_buf, sl.len() as u64);
        raw_buf.extend_from_slice(sl);
    }
    let mut packed = Vec::with_capacity(raw_buf.len() + 8);
    col_entropy::encode_bytes_scratch(&raw_buf, true, level >= 5, sc, &mut packed);
    out.push(COL_RAW);
    write_varint(out, raw_buf.len() as u64);
    write_varint(out, packed.len() as u64);
    out.extend_from_slice(&packed);
}

pub fn compress(input: &[u8], level: u8) -> Option<Vec<u8>> {
    if input.len() < 256 || input.len() > u32::MAX as usize {
        return None;
    }
    let sample = &input[..input.len().min(4096)];
    if sample.contains(&0) {
        return None;
    }
    let mode = detect_mode(sample, sample.len() < input.len())?;

    let has_trailing_nl = input.ends_with(b"\n");
    let body = if has_trailing_nl {
        &input[..input.len() - 1]
    } else {
        input
    };
    let first_nl = body.iter().position(|&b| b == b'\n')?;
    let crlf = first_nl > 0 && body[first_nl - 1] == b'\r';

    let est_lines = (body.len() / (first_nl + 1)).min(MAX_LINES);
    let mut schemas: Vec<SchemaData> = Vec::new();
    let mut last_sid = 0usize;
    let mut schema_ids: Vec<u8> = Vec::with_capacity(est_lines);
    let mut verbatim_lines = Vec::new();
    let mut lits_buf: Vec<&[u8]> = Vec::with_capacity(MAX_SLOTS + 1);
    let mut vals_buf: Vec<&[u8]> = Vec::with_capacity(MAX_SLOTS);
    let mut fast_ranges = [(0u32, 0u32); MAX_SLOTS];
    let mut matched = 0usize;
    let mut total = 0usize;
    let base_ptr = input.as_ptr() as usize;
    let mut pos = 0usize;

    loop {
        if total >= MAX_LINES {
            return None;
        }
        // Single-pass template match directly on `body[pos..]` (zero `\n` pre-scan!).
        let mut fast_hit = None;
        let mut next_pos = pos;
        if let Some(sd) = schemas.get(last_sid) {
            let ncols = sd.cols.len();
            if let Some(np) = try_match_schema_at(body, pos, crlf, &sd.literals, mode, 0, &mut fast_ranges[..ncols]) {
                fast_hit = Some(last_sid);
                next_pos = np;
            }
        }
        if fast_hit.is_none() {
            for (si, sd) in schemas.iter().enumerate() {
                if si != last_sid {
                    let ncols = sd.cols.len();
                    if let Some(np) = try_match_schema_at(body, pos, crlf, &sd.literals, mode, 0, &mut fast_ranges[..ncols]) {
                        fast_hit = Some(si);
                        next_pos = np;
                        break;
                    }
                }
            }
        }
        if let Some(si) = fast_hit {
            total += 1;
            last_sid = si;
            let sd = &mut schemas[si];
            let ncols = sd.cols.len();
            for (c, &r) in sd.cols.iter_mut().zip(fast_ranges[..ncols].iter()) {
                c.push(r);
            }
            sd.rows += 1;
            if si == 0 && sd.rows == 65_536 && next_pos < body.len() / 2 {
                let avg = (next_pos / sd.rows).max(1);
                let more = (body.len() / avg).min(MAX_LINES).saturating_sub(sd.rows) + 1024;
                for c in &mut sd.cols {
                    c.reserve(more);
                }
            }
            schema_ids.push((si + 1) as u8);
            matched += 1;
            if next_pos >= body.len() {
                if !body.ends_with(b"\n") {
                    break;
                }
            }
            pos = next_pos;
            continue;
        }

        let rel_nl = body[pos..].iter().position(|&b| b == b'\n');
        let line_end_raw = rel_nl.map_or(body.len(), |r| pos + r);
        let raw_line = &body[pos..line_end_raw];
        let at_eof = rel_nl.is_none();
        let line = if crlf {
            match raw_line.strip_suffix(b"\r") {
                Some(l) => l,
                None => return None,
            }
        } else {
            raw_line
        };
        total += 1;

        let ok = if mode == MODE_JSONL {
            parse_flat_jsonl(line, &mut lits_buf, &mut vals_buf)
        } else {
            parse_log_line(line, &mut lits_buf, &mut vals_buf)
        };

        if ok {
            // Zero-alloc schema lookup: check `last_sid` first (99%+ hit rate), then scan.
            let mut found = None;
            if let Some(sd) = schemas.get(last_sid) {
                if sd.literals.len() == lits_buf.len()
                    && sd.literals.iter().zip(lits_buf.iter()).all(|(a, b)| a.as_slice() == *b)
                {
                    found = Some(last_sid);
                }
            }
            if found.is_none() {
                for (si, sd) in schemas.iter().enumerate() {
                    if si != last_sid
                        && sd.literals.len() == lits_buf.len()
                        && sd.literals.iter().zip(lits_buf.iter()).all(|(a, b)| a.as_slice() == *b)
                    {
                        found = Some(si);
                        break;
                    }
                }
            }
            let sid = if let Some(si) = found {
                last_sid = si;
                Some((si + 1) as u8)
            } else if schemas.len() < MAX_SCHEMAS {
                let si = schemas.len();
                let pre = if si == 0 { est_lines.min(65536) } else { 0 };
                schemas.push(SchemaData {
                    literals: lits_buf.iter().map(|s| s.to_vec()).collect(),
                    cols: vec![Vec::with_capacity(pre); vals_buf.len()],
                    rows: 0,
                });
                // Early bail-out on heterogeneous free-form logs / schema explosion.
                if (mode == MODE_LOG && schemas.len() > 8)
                    || (total <= 16 && schemas.len() >= 10)
                    || (total <= 32 && schemas.len() >= 12)
                    || (total <= 64 && schemas.len() > 16)
                    || (total < 128 && schemas.len() >= MAX_SCHEMAS)
                {
                    return None;
                }
                last_sid = si;
                Some((si + 1) as u8) // 0 reserved for verbatim fallback
            } else {
                None
            };
            if let Some(id) = sid {
                let sd = &mut schemas[(id - 1) as usize];
                for (c, v) in sd.cols.iter_mut().zip(vals_buf.iter()) {
                    let s = (v.as_ptr() as usize - base_ptr) as u32;
                    c.push((s, s + v.len() as u32));
                }
                sd.rows += 1;
                schema_ids.push(id);
                matched += 1;
                if at_eof {
                    break;
                }
                pos = line_end_raw + 1;
                continue;
            }
        }

        // Verbatim line escape preserves 100% byte-exactness on anomalies/nested JSON/escapes.
        schema_ids.push(0);
        write_varint(&mut verbatim_lines, line.len() as u64);
        verbatim_lines.extend_from_slice(line);

        // Early bail-out if the first 32/64 lines fail to hit schemas cleanly.
        if (total == 32 && (schemas.len() >= 12 || matched * 10 < total * 7))
            || (total == 64 && (matched * 10 < total * 7 || schemas.len() > 16))
        {
            return None;
        }
        if at_eof {
            break;
        }
        pos = line_end_raw + 1;
    }

    if total < MIN_LINES || schemas.is_empty() || matched * 10 < total * 7 {
        return None;
    }
    if mode == MODE_LOG && schemas.len() > 8 {
        return None;
    }

    let mut sc = Scratch::new();
    let flags = u8::from(crlf) | (u8::from(has_trailing_nl) << 1);
    let mut out = Vec::with_capacity(input.len() / 8 + 128);
    out.push(mode);
    out.push(flags);
    write_varint(&mut out, total as u64);
    out.push(schemas.len() as u8);
    col_entropy::write_block_scratch(&mut out, &schema_ids, false, false, &mut sc);

    if !verbatim_lines.is_empty() {
        let mut packed = Vec::with_capacity(verbatim_lines.len() + 8);
        col_entropy::encode_bytes_scratch(&verbatim_lines, true, level >= 5, &mut sc, &mut packed);
        write_varint(&mut out, verbatim_lines.len() as u64);
        write_varint(&mut out, packed.len() as u64);
        out.extend_from_slice(&packed);
    } else {
        write_varint(&mut out, 0);
    }

    for sd in &schemas {
        out.push(sd.cols.len() as u8);
        write_varint(&mut out, sd.rows as u64);
        let mut tpl_blob = Vec::new();
        for lit in &sd.literals {
            write_varint(&mut tpl_blob, lit.len() as u64);
            tpl_blob.extend_from_slice(lit);
        }
        write_varint(&mut out, tpl_blob.len() as u64);
        out.extend_from_slice(&tpl_blob);
        for ci in 0..sd.cols.len() {
            encode_col(input, &sd.cols[ci], &sd.cols[..ci], level, &mut sc, &mut out);
        }
    }

    (out.len() < input.len()).then_some(out)
}

enum DecCol {
    Const(Vec<u8>),
    CopyPrev(usize),
    IntSeries(Vec<i64>),
    DecSeries { low: u8, high: u8, vals: Vec<i64> },
    IsoSeries { ts_flags: u8, vals: Vec<i64> },
    ClfSeries(Vec<i64>),
    Dict { bytes: Vec<u8>, offsets: Vec<(u32, u32)>, ids: Vec<u32> },
    Raw { bytes: Vec<u8>, pos: usize },
    Nullable { sentinel: Vec<u8>, mask: Vec<u8>, inner: Box<DecCol>, inner_row: usize },
    Split { parts: Vec<DecCol> },
}

fn decode_col(
    data: &[u8],
    pos: &mut usize,
    rows: usize,
    col_idx: usize,
    expected_len: usize,
) -> Result<DecCol, String> {
    decode_col_inner(data, pos, rows, col_idx, expected_len, true)
}

fn decode_col_inner(
    data: &[u8],
    pos: &mut usize,
    rows: usize,
    col_idx: usize,
    expected_len: usize,
    allow_wrap: bool,
) -> Result<DecCol, String> {
    let tag = *data.get(*pos).ok_or_else(|| "truncated record col tag".to_string())?;
    *pos += 1;
    match tag {
        COL_CONST => {
            let len = usize::try_from(read_varint(data, pos)?).map_err(|_| "const overflow".to_string())?;
            let end = pos.checked_add(len).ok_or_else(|| "const overflow".to_string())?;
            let b = data.get(*pos..end).ok_or_else(|| "truncated const".to_string())?.to_vec();
            *pos = end;
            Ok(DecCol::Const(b))
        }
        COL_COPY_PREV => {
            let src = *data.get(*pos).ok_or_else(|| "truncated copy idx".to_string())? as usize;
            *pos += 1;
            if src >= col_idx {
                return Err("invalid copy src".to_string());
            }
            Ok(DecCol::CopyPrev(src))
        }
        COL_INT_SERIES => Ok(DecCol::IntSeries(decode_i64_series(data, pos, rows)?)),
        COL_DEC_SERIES => {
            let end = pos.checked_add(2).ok_or_else(|| "dec meta overflow".to_string())?;
            let meta = data.get(*pos..end).ok_or_else(|| "truncated dec meta".to_string())?;
            *pos = end;
            if meta[0] > meta[1] || meta[1] > 9 {
                return Err("invalid dec scale".to_string());
            }
            Ok(DecCol::DecSeries {
                low: meta[0],
                high: meta[1],
                vals: decode_i64_series(data, pos, rows)?,
            })
        }
        COL_ISO_SERIES => {
            let ts_flags = *data.get(*pos).ok_or_else(|| "truncated iso flags".to_string())?;
            *pos += 1;
            if ts_flags > 3 {
                return Err("invalid iso flags".to_string());
            }
            Ok(DecCol::IsoSeries {
                ts_flags,
                vals: decode_i64_series(data, pos, rows)?,
            })
        }
        COL_CLF_SERIES => Ok(DecCol::ClfSeries(decode_i64_series(data, pos, rows)?)),
        COL_DICT_BYTE | COL_DICT_RLE => {
            let raw_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "dict raw overflow".to_string())?;
            let max_raw = expected_len.saturating_mul(2).saturating_add(4096).min(u32::MAX as usize);
            if raw_len > max_raw {
                return Err("record dict raw exceeds bound".to_string());
            }
            let plen = usize::try_from(read_varint(data, pos)?).map_err(|_| "dict plen overflow".to_string())?;
            let end = pos.checked_add(plen).ok_or_else(|| "dict overflow".to_string())?;
            let packed = data.get(*pos..end).ok_or_else(|| "truncated dict".to_string())?;
            *pos = end;
            let bytes = decode_blob(packed, raw_len)?;
            let mut dp = 0usize;
            let count = usize::try_from(read_varint(&bytes, &mut dp)?).map_err(|_| "dict cnt overflow".to_string())?;
            if count == 0 || count > 16384 {
                return Err("invalid record dict count".to_string());
            }
            let mut offsets = Vec::with_capacity(count);
            for _ in 0..count {
                let l = usize::try_from(read_varint(&bytes, &mut dp)?).map_err(|_| "dict entry overflow".to_string())?;
                let e = dp.checked_add(l).ok_or_else(|| "dict entry overflow".to_string())?;
                if e > bytes.len() {
                    return Err("truncated dict entry".to_string());
                }
                offsets.push((dp as u32, e as u32));
                dp = e;
            }
            if dp != bytes.len() {
                return Err("trailing dict bytes".to_string());
            }
            let ids = if tag == COL_DICT_BYTE {
                let b = col_entropy::read_block(data, pos, rows)?;
                if b.iter().any(|&v| v as usize >= count) {
                    return Err("record dict byte OOB".to_string());
                }
                b.into_iter().map(|v| v as u32).collect()
            } else {
                let nruns = usize::try_from(read_varint(data, pos)?).map_err(|_| "rle overflow".to_string())?;
                if nruns > rows {
                    return Err("rle runs > rows".to_string());
                }
                let rv = decode_i64_series(data, pos, nruns)?;
                let rr = decode_i64_series(data, pos, nruns)?;
                let mut out = Vec::with_capacity(rows);
                for (v, rm1) in rv.into_iter().zip(rr.into_iter()) {
                    if v < 0 || v as usize >= count || rm1 < 0 {
                        return Err("invalid record dict rle".to_string());
                    }
                    let run = (rm1 as usize).checked_add(1).ok_or_else(|| "rle run overflow".to_string())?;
                    if run > rows.saturating_sub(out.len()) {
                        return Err("rle run overrun".to_string());
                    }
                    out.resize(out.len() + run, v as u32);
                }
                if out.len() != rows {
                    return Err("rle row mismatch".to_string());
                }
                out
            };
            Ok(DecCol::Dict { bytes, offsets, ids })
        }
        COL_RAW => {
            let raw_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "raw overflow".to_string())?;
            let max_raw = expected_len.saturating_mul(2).saturating_add(4096).min(u32::MAX as usize);
            if raw_len > max_raw {
                return Err("record raw exceeds bound".to_string());
            }
            let plen = usize::try_from(read_varint(data, pos)?).map_err(|_| "raw plen overflow".to_string())?;
            let end = pos.checked_add(plen).ok_or_else(|| "raw overflow".to_string())?;
            let packed = data.get(*pos..end).ok_or_else(|| "truncated raw".to_string())?;
            *pos = end;
            let bytes = decode_blob(packed, raw_len)?;
            Ok(DecCol::Raw { bytes, pos: 0 })
        }
        COL_NULLABLE => {
            if !allow_wrap {
                return Err("nested nullable rejected".to_string());
            }
            let slen = usize::try_from(read_varint(data, pos)?).map_err(|_| "null sent overflow".to_string())?;
            let send = pos.checked_add(slen).ok_or_else(|| "null sent overflow".to_string())?;
            let sentinel = data.get(*pos..send).ok_or_else(|| "truncated null sentinel".to_string())?.to_vec();
            *pos = send;
            let mask = col_entropy::read_block(data, pos, rows)?;
            if mask.iter().any(|&b| b > 1) {
                return Err("invalid null mask byte".to_string());
            }
            let non_null = mask.iter().filter(|&&b| b == 1).count();
            let inner = decode_col_inner(data, pos, non_null, 0, expected_len, false)?;
            Ok(DecCol::Nullable { sentinel, mask, inner: Box::new(inner), inner_row: 0 })
        }
        COL_SPLIT => {
            if !allow_wrap {
                return Err("nested split rejected".to_string());
            }
            let nparts = *data.get(*pos).ok_or_else(|| "truncated split nparts".to_string())? as usize;
            *pos += 1;
            if !(2..=16).contains(&nparts) {
                return Err("invalid split nparts".to_string());
            }
            let mut parts = Vec::with_capacity(nparts);
            for _ in 0..nparts {
                parts.push(decode_col_inner(data, pos, rows, 0, expected_len, false)?);
            }
            Ok(DecCol::Split { parts })
        }
        _ => Err("unknown record col tag".to_string()),
    }
}

struct DecSchema {
    literals: Vec<Vec<u8>>,
    cols: Vec<DecCol>,
    rows: usize,
    cursor: usize,
}

fn emit_dec_col(
    cols: &mut [DecCol],
    ci: usize,
    row: usize,
    out: &mut Vec<u8>,
    expected_len: usize,
    day_cache: &mut (i64, [u8; 10]),
) -> Result<(), String> {
    let start = out.len();
    match &cols[ci] {
        DecCol::Const(b) => {
            if b.len() > expected_len.saturating_sub(start) {
                return Err("record overrun".to_string());
            }
            out.extend_from_slice(b);
            return Ok(());
        }
        DecCol::CopyPrev(_) => {
            return Err("copy_prev dispatch".to_string());
        }
        DecCol::IntSeries(vals) => {
            let x = *vals.get(row).ok_or_else(|| "int row OOB".to_string())?;
            write_dec(out, x, 0, 0);
            if out.len() > expected_len {
                return Err("record int overrun".to_string());
            }
            return Ok(());
        }
        DecCol::DecSeries { low, high, vals } => {
            let x = *vals.get(row).ok_or_else(|| "dec row OOB".to_string())?;
            write_dec(out, x, *low, *high);
            if out.len() > expected_len {
                return Err("record dec overrun".to_string());
            }
            return Ok(());
        }
        DecCol::IsoSeries { ts_flags, vals } => {
            let x = *vals.get(row).ok_or_else(|| "iso row OOB".to_string())?;
            format_iso_ts(out, x, *ts_flags, day_cache)?;
            if out.len() > expected_len {
                return Err("record iso overrun".to_string());
            }
            return Ok(());
        }
        DecCol::ClfSeries(vals) => {
            let x = *vals.get(row).ok_or_else(|| "clf row OOB".to_string())?;
            let mut buf = [0u8; 20];
            let mut cc = (-1i64, [0u8; 20]);
            write_clf_ts_slice(&mut buf, x, &mut cc)?;
            if 20 > expected_len.saturating_sub(start) {
                return Err("record clf overrun".to_string());
            }
            out.extend_from_slice(&buf);
            return Ok(());
        }
        DecCol::Dict { bytes, offsets, ids } => {
            let id = *ids.get(row).ok_or_else(|| "dict row OOB".to_string())? as usize;
            let (a, b) = *offsets.get(id).ok_or_else(|| "dict off OOB".to_string())?;
            let sl = &bytes[a as usize..b as usize];
            if sl.len() > expected_len.saturating_sub(start) {
                return Err("record dict overrun".to_string());
            }
            out.extend_from_slice(sl);
            return Ok(());
        }
        DecCol::Raw { .. } | DecCol::Nullable { .. } | DecCol::Split { .. } => {}
    }
    match &mut cols[ci] {
        DecCol::Raw { bytes, pos } => {
            let len = usize::try_from(read_varint(bytes, pos)?).map_err(|_| "raw cell len overflow".to_string())?;
            let end = pos.checked_add(len).ok_or_else(|| "raw cell overflow".to_string())?;
            let sl = bytes.get(*pos..end).ok_or_else(|| "truncated raw cell".to_string())?;
            if sl.len() > expected_len.saturating_sub(start) {
                return Err("record raw overrun".to_string());
            }
            out.extend_from_slice(sl);
            *pos = end;
        }
        DecCol::Nullable { sentinel, mask, inner, inner_row } => {
            let flag = *mask.get(row).ok_or_else(|| "null mask OOB".to_string())?;
            if flag == 0 {
                if sentinel.len() > expected_len.saturating_sub(start) {
                    return Err("record null overrun".to_string());
                }
                out.extend_from_slice(sentinel);
            } else {
                let ir = *inner_row;
                *inner_row += 1;
                emit_dec_col(std::slice::from_mut(inner.as_mut()), 0, ir, out, expected_len, day_cache)?;
            }
        }
        DecCol::Split { parts } => {
            for pi in 0..parts.len() {
                emit_dec_col(parts, pi, row, out, expected_len, day_cache)?;
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

pub fn decompress(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let mode = *payload.get(pos).ok_or_else(|| "truncated record mode".to_string())?;
    let flags = *payload.get(pos + 1).ok_or_else(|| "truncated record flags".to_string())?;
    pos += 2;
    if !matches!(mode, MODE_JSONL | MODE_LOG) || flags > 3 {
        return Err("invalid record header".to_string());
    }
    let crlf = flags & 1 != 0;
    let has_trailing_nl = flags & 2 != 0;

    let total_lines = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "lines overflow".to_string())?;
    let nschemas = *payload.get(pos).ok_or_else(|| "truncated schema count".to_string())? as usize;
    pos += 1;
    if !(MIN_LINES..=MAX_LINES).contains(&total_lines)
        || total_lines > expected_len.saturating_add(1)
        || nschemas == 0
        || nschemas > MAX_SCHEMAS
    {
        return Err("record dimensions out of bounds".to_string());
    }
    let schema_ids = col_entropy::read_block(payload, &mut pos, total_lines)?;
    if schema_ids.iter().any(|&s| s as usize > nschemas) {
        return Err("schema id out of bounds".to_string());
    }

    let verb_raw_len = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "verb len overflow".to_string())?;
    let max_raw = expected_len.saturating_mul(2).saturating_add(4096).min(u32::MAX as usize);
    if verb_raw_len > max_raw {
        return Err("verb raw exceeds bound".to_string());
    }
    let verb_bytes = if verb_raw_len > 0 {
        let plen = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "verb plen overflow".to_string())?;
        let end = pos.checked_add(plen).ok_or_else(|| "verb overflow".to_string())?;
        let packed = payload.get(pos..end).ok_or_else(|| "truncated verbatim blob".to_string())?;
        pos = end;
        decode_blob(packed, verb_raw_len)?
    } else {
        Vec::new()
    };

    let mut schemas = Vec::with_capacity(nschemas);
    let mut sum_rows = 0usize;
    for _ in 0..nschemas {
        let ncols = *payload.get(pos).ok_or_else(|| "truncated schema ncols".to_string())? as usize;
        pos += 1;
        let rows = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "schema rows overflow".to_string())?;
        sum_rows = sum_rows.checked_add(rows).ok_or_else(|| "schema rows overflow".to_string())?;
        if ncols == 0 || ncols > MAX_SLOTS || rows > total_lines || sum_rows > total_lines {
            return Err("invalid schema dims".to_string());
        }
        let tlen = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "tpl len overflow".to_string())?;
        let tend = pos.checked_add(tlen).ok_or_else(|| "tpl overflow".to_string())?;
        let tpl = payload.get(pos..tend).ok_or_else(|| "truncated tpl".to_string())?;
        pos = tend;
        let mut tp = 0usize;
        let mut literals = Vec::with_capacity(ncols + 1);
        for _ in 0..(ncols + 1) {
            let l = usize::try_from(read_varint(tpl, &mut tp)?).map_err(|_| "lit overflow".to_string())?;
            let e = tp.checked_add(l).ok_or_else(|| "lit overflow".to_string())?;
            literals.push(tpl.get(tp..e).ok_or_else(|| "truncated lit".to_string())?.to_vec());
            tp = e;
        }
        if tp != tpl.len() {
            return Err("trailing tpl bytes".to_string());
        }
        let mut cols = Vec::with_capacity(ncols);
        for ci in 0..ncols {
            cols.push(decode_col(payload, &mut pos, rows, ci, expected_len)?);
        }
        schemas.push(DecSchema {
            literals,
            cols,
            rows,
            cursor: 0,
        });
    }
    if pos != payload.len() {
        return Err("trailing bytes in records frame".to_string());
    }

    let mut out = Vec::with_capacity(expected_len);
    let mut vpos = 0usize;
    let mut day_cache = (-1i64, [0u8; 10]);

    // Pre-build fused active-column plans per schema (folds `Const` cols into preceding literals,
    // enabling one `max_row` check per line + direct slice writes with zero `out.push` checks).
    struct FastPlan {
        lits: Vec<Vec<u8>>, // len == active.len() + 1 (includes trailing literal)
        active: Vec<usize>, // indices into `sd.cols`
        max_row: usize,
        has_raw: bool,
    }
    let plans: Vec<FastPlan> = schemas
        .iter()
        .map(|sd| {
            let mut lits = Vec::with_capacity(sd.cols.len() + 1);
            let mut active = Vec::with_capacity(sd.cols.len());
            let mut cur = sd.literals[0].clone();
            let mut max_row = cur.len();
            let mut has_raw = false;
            for (ci, col) in sd.cols.iter().enumerate() {
                // Follow CopyPrev only if target is Const so CopyPrev stays untouched otherwise.
                match col {
                    DecCol::Const(b) => {
                        cur.extend_from_slice(b);
                        max_row += b.len();
                    }
                    _ => {
                        let col_max = match col {
                            DecCol::IntSeries(_) | DecCol::DecSeries { .. } => 24,
                            DecCol::IsoSeries { .. } | DecCol::ClfSeries(_) => 20,
                            DecCol::Dict { offsets, .. } => offsets.iter().map(|&(a, b)| (b - a) as usize).max().unwrap_or(0),
                            DecCol::CopyPrev(_) | DecCol::Raw { .. } | DecCol::Nullable { .. } | DecCol::Split { .. } => {
                                has_raw = true;
                                0
                            }
                            DecCol::Const(_) => unreachable!(),
                        };
                        lits.push(cur);
                        active.push(ci);
                        max_row += col_max;
                        cur = Vec::new();
                    }
                }
                let next_lit = &sd.literals[ci + 1];
                cur.extend_from_slice(next_lit);
                max_row += next_lit.len();
            }
            lits.push(cur);
            max_row += 2; // optional CRLF
            FastPlan { lits, active, max_row, has_raw }
        })
        .collect();

    // Fast path when all schemas have bounded row sizes (no Raw/CopyPrev columns):
    // flattens `Dict` slices + eliminates double `sd.cols[pl.active[ai]]` indirection!
    if plans.iter().all(|p| !p.has_raw) {
        enum FastOp<'a> {
            Lit(&'a [u8]),
            Int(&'a [i64]),
            Dec(&'a [i64], u8, u8),
            Iso(&'a [i64], u8),
            Clf(&'a [i64]),
            Dict(Vec<&'a [u8]>, &'a [u32]),
        }
        let mut flat_ops: Vec<Vec<FastOp<'_>>> = Vec::with_capacity(schemas.len());
        for (si, sd) in schemas.iter().enumerate() {
            let pl = &plans[si];
            let mut ops = Vec::with_capacity(pl.active.len() * 2 + 1);
            for (ai, &ci) in pl.active.iter().enumerate() {
                if !pl.lits[ai].is_empty() {
                    ops.push(FastOp::Lit(&pl.lits[ai]));
                }
                match &sd.cols[ci] {
                    DecCol::IntSeries(v) => ops.push(FastOp::Int(v)),
                    DecCol::DecSeries { low, high, vals } => ops.push(FastOp::Dec(vals, *low, *high)),
                    DecCol::IsoSeries { ts_flags, vals } => ops.push(FastOp::Iso(vals, *ts_flags)),
                    DecCol::ClfSeries(v) => ops.push(FastOp::Clf(v)),
                    DecCol::Dict { bytes, offsets, ids } => {
                        let slices = offsets.iter().map(|&(a, b)| &bytes[a as usize..b as usize]).collect();
                        ops.push(FastOp::Dict(slices, ids));
                    }
                    _ => unreachable!(),
                }
            }
            if !pl.lits[pl.active.len()].is_empty() {
                ops.push(FastOp::Lit(&pl.lits[pl.active.len()]));
            }
            flat_ops.push(ops);
        }
        let mut cursors = vec![0usize; schemas.len()];
        let mut clf_cache = (-1i64, [0u8; 20]);
        let mut ms_cache = (0u64, [0u8; 7]);
        let max_all = plans.iter().map(|p| p.max_row).max().unwrap_or(0);
        let mut row_buf = vec![0u8; max_all.max(64)];
        for (idx, &sid) in schema_ids.iter().enumerate() {
            let need_nl = idx + 1 < total_lines || has_trailing_nl;
            if sid == 0 {
                let len = usize::try_from(read_varint(&verb_bytes, &mut vpos)?)
                    .map_err(|_| "verb cell overflow".to_string())?;
                let end = vpos.checked_add(len).ok_or_else(|| "verb cell overflow".to_string())?;
                let line = verb_bytes.get(vpos..end).ok_or_else(|| "truncated verb line".to_string())?;
                if line.len() > expected_len.saturating_sub(out.len()) {
                    return Err("record verb overrun".to_string());
                }
                out.extend_from_slice(line);
                vpos = end;
                if need_nl {
                    if crlf {
                        if out.len() >= expected_len { return Err("record cr overrun".to_string()); }
                        out.push(b'\r');
                    }
                    if out.len() >= expected_len { return Err("record nl overrun".to_string()); }
                    out.push(b'\n');
                }
            } else {
                let si = (sid - 1) as usize;
                let r = cursors[si];
                if r >= schemas[si].rows {
                    return Err("schema cursor overrun".to_string());
                }
                let mut rp = 0usize;
                for op in &flat_ops[si] {
                    match op {
                        FastOp::Lit(lit) => {
                            row_buf[rp..rp + lit.len()].copy_from_slice(lit);
                            rp += lit.len();
                        }
                        FastOp::Int(vals) => {
                            rp += write_dec_slice_cached(&mut row_buf[rp..], vals[r], 0, 0, &mut ms_cache);
                        }
                        FastOp::Dec(vals, low, high) => {
                            rp += write_dec_slice_cached(&mut row_buf[rp..], vals[r], *low, *high, &mut ms_cache);
                        }
                        FastOp::Iso(vals, ts_flags) => {
                            let secs = vals[r];
                            let day = secs.div_euclid(86400);
                            if secs < 0 || day >= 10_000 * 372 {
                                return Err("record timestamp out of range".to_string());
                            }
                            if day_cache.0 != day {
                                let (y, m, d) = civil_from_days(day);
                                let y = y as usize;
                                let a = DIGIT_PAIRS[(y / 100) % 100];
                                let b = DIGIT_PAIRS[y % 100];
                                let mo = DIGIT_PAIRS[m as usize];
                                let da = DIGIT_PAIRS[d as usize];
                                day_cache = (day, [a[0], a[1], b[0], b[1], b'-', mo[0], mo[1], b'-', da[0], da[1]]);
                            }
                            let rem = secs % 86400;
                            let hr = DIGIT_PAIRS[(rem / 3600) as usize];
                            let mi = DIGIT_PAIRS[((rem / 60) % 60) as usize];
                            let se = DIGIT_PAIRS[(rem % 60) as usize];
                            row_buf[rp..rp + 10].copy_from_slice(&day_cache.1);
                            row_buf[rp + 10] = if *ts_flags & 1 != 0 { b' ' } else { b'T' };
                            row_buf[rp + 11] = hr[0]; row_buf[rp + 12] = hr[1]; row_buf[rp + 13] = b':';
                            row_buf[rp + 14] = mi[0]; row_buf[rp + 15] = mi[1]; row_buf[rp + 16] = b':';
                            row_buf[rp + 17] = se[0]; row_buf[rp + 18] = se[1];
                            rp += 19;
                            if *ts_flags & 2 != 0 {
                                row_buf[rp] = b'Z';
                                rp += 1;
                            }
                        }
                        FastOp::Clf(vals) => {
                            rp += write_clf_ts_slice(&mut row_buf[rp..], vals[r], &mut clf_cache)?;
                        }
                        FastOp::Dict(slices, ids) => {
                            let sl = slices[ids[r] as usize];
                            row_buf[rp..rp + sl.len()].copy_from_slice(sl);
                            rp += sl.len();
                        }
                    }
                }
                if need_nl {
                    if crlf {
                        row_buf[rp] = b'\r';
                        rp += 1;
                    }
                    row_buf[rp] = b'\n';
                    rp += 1;
                }
                if rp > expected_len.saturating_sub(out.len()) {
                    return Err("record line overrun".to_string());
                }
                out.extend_from_slice(&row_buf[..rp]);
                cursors[si] = r + 1;
            }
        }
        if vpos != verb_bytes.len() || out.len() != expected_len {
            return Err("records output length mismatch".to_string());
        }
        return Ok(out);
    }

    let max_cols = schemas.iter().map(|s| s.cols.len()).max().unwrap_or(0);
    let mut row_ranges = vec![(0usize, 0usize); max_cols];
    for (idx, &sid) in schema_ids.iter().enumerate() {
        if sid == 0 {
            let len = usize::try_from(read_varint(&verb_bytes, &mut vpos)?)
                .map_err(|_| "verb cell overflow".to_string())?;
            let end = vpos.checked_add(len).ok_or_else(|| "verb cell overflow".to_string())?;
            let line = verb_bytes.get(vpos..end).ok_or_else(|| "truncated verb line".to_string())?;
            if line.len() > expected_len.saturating_sub(out.len()) {
                return Err("record verb overrun".to_string());
            }
            out.extend_from_slice(line);
            vpos = end;
        } else {
            let sd = &mut schemas[(sid - 1) as usize];
            let r = sd.cursor;
            if r >= sd.rows {
                return Err("schema cursor overrun".to_string());
            }
            sd.cursor += 1;
            let ncols = sd.cols.len();
            for ci in 0..ncols {
                let lit = &sd.literals[ci];
                if lit.len() > expected_len.saturating_sub(out.len()) {
                    return Err("record lit overrun".to_string());
                }
                out.extend_from_slice(lit);
                let cs = out.len();
                if let DecCol::CopyPrev(src) = &sd.cols[ci] {
                    let s = *src;
                    if s >= ci {
                        return Err("invalid forward copy".to_string());
                    }
                    let (rs, re) = row_ranges[s];
                    let len = re.checked_sub(rs).ok_or_else(|| "record copy range invalid".to_string())?;
                    if len > expected_len.saturating_sub(cs) || re > cs {
                        return Err("record copy overrun".to_string());
                    }
                    out.extend_from_within(rs..re);
                } else {
                    emit_dec_col(&mut sd.cols, ci, r, &mut out, expected_len, &mut day_cache)?;
                }
                row_ranges[ci] = (cs, out.len());
            }
            let last_lit = &sd.literals[ncols];
            if last_lit.len() > expected_len.saturating_sub(out.len()) {
                return Err("record last lit overrun".to_string());
            }
            out.extend_from_slice(last_lit);
        }
        if idx + 1 < total_lines || has_trailing_nl {
            if crlf {
                if out.len() >= expected_len {
                    return Err("record cr overrun".to_string());
                }
                out.push(b'\r');
            }
            if out.len() >= expected_len {
                return Err("record nl overrun".to_string());
            }
            out.push(b'\n');
        }
    }
    if vpos != verb_bytes.len() || out.len() != expected_len {
        return Err("records output length mismatch".to_string());
    }
    Ok(out)
}
