#![forbid(unsafe_code)]
//! PZS v7 zero-copy single-pass columnar table codec (`TransformId::TableV2`).
//! Handles CSV, TSV, quoted CSV, and fixed-width space-separated tables with:
//! - Per-column typed encoding (CONST, COPY, PREFIX, EQ_MASK, TYPED, NULLABLE_TYPED, DICT, DICT_RLE, RAW)
//! - Direct columnar entropy coding via `col_entropy` (no LZ77 over numeric/flag/RLE columns)
//! - Leading-space preservation for fixed-width tables (e.g. CRNH0203)
//! - Leap-aware Gregorian calendar day counts and `YYYY-MM-DD HH:MM:SS` timestamps
//! - Fast fused row decoding with inline constant collapsing and 2-digit / minute LUTs

use std::collections::HashMap;

use super::col_entropy::{
    self, decode_blob, decode_i64_series, decode_i64_series_compact, encode_i64_series_scratch,
    read_varint, skip_block, skip_i64_series, write_varint, IntSeries, Scratch,
};

const MAX_COLUMNS: usize = 255;
const MAX_ROWS: usize = 1 << 21;
const MAX_CELLS: usize = 1 << 24;
const MAX_DICT_ENTRIES: usize = 65535;
const MIN_ROWS: usize = 16;

const FLAG_CRLF: u8 = 1;
const FLAG_TRAILING_NL: u8 = 2;
const FLAG_FIXED_WIDTH: u8 = 4;

const COL_RAW: u8 = 0;
const COL_CONST: u8 = 1;
const COL_COPY: u8 = 2;
const COL_PREFIX: u8 = 3;
const COL_EQ_MASK: u8 = 4;
const COL_TYPED: u8 = 5;
const COL_NULLABLE_TYPED: u8 = 6;
const COL_DICT: u8 = 7;
const COL_DICT_RLE: u8 = 8;
const COL_SPLIT: u8 = 9;
const COL_MAP: u8 = 10;
const COL_DICT_RLE_SPLIT: u8 = 11;

const KIND_NUMBER: u8 = 1;
const KIND_DATE: u8 = 2;
const KIND_SECOND: u8 = 3;
const KIND_MINUTE: u8 = 4;
const KIND_ISO_T: u8 = 5;
const KIND_ISO_SPACE: u8 = 6;
const KIND_QUOTED: u8 = 128;
const KIND_REAL_CAL: u8 = 64;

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

static MINUTES: [[u8; 5]; 1440] = {
    let mut t = [[0u8; 5]; 1440];
    let mut i = 0;
    while i < 1440 {
        let h = DIGIT_PAIRS[i / 60];
        let m = DIGIT_PAIRS[i % 60];
        t[i] = [h[0], h[1], b':', m[0], m[1]];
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
    let mut lines = sample.split(|&b| b == b'\n');
    let Some(first) = lines.next() else {
        return false;
    };
    let first = first.strip_suffix(b"\r").unwrap_or(first);
    if first.is_empty() || (first.starts_with(b"{") && first.ends_with(b"}")) {
        return false; // Let `records` handle JSONL objects directly.
    }
    let commas = first.iter().filter(|&&b| b == b',').count();
    let tabs = first.iter().filter(|&&b| b == b'\t').count();
    if commas >= 1 || tabs >= 1 {
        let sep = if commas >= tabs { b',' } else { b'\t' };
        let expected = if sep == b',' { commas } else { tabs };
        let (mut ok, mut total) = (0usize, 0usize);
        for line in lines.take(12) {
            if line.is_empty() {
                continue;
            }
            // Don't validate a truncated trailing line inside the 4 KiB sample window.
            if line.as_ptr() as usize + line.len() == sample.as_ptr() as usize + sample.len()
                && sample.len() < input.len()
            {
                break;
            }
            total += 1;
            let cnt = line.iter().filter(|&&b| b == sep).count();
            if cnt == expected || (sep == b',' && line.contains(&b'"') && cnt >= expected) {
                ok += 1;
            }
        }
        return total >= 3 && ok == total;
    }
    // Check uniform fixed-width space-separated rows.
    if first.len() >= 24 && first.contains(&b' ') {
        let target_len = first.len();
        let (mut ok, mut total) = (0usize, 0usize);
        for line in lines.take(12) {
            if line.is_empty() {
                continue;
            }
            if line.as_ptr() as usize + line.len() == sample.as_ptr() as usize + sample.len()
                && sample.len() < input.len()
            {
                break;
            }
            total += 1;
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if line.len() == target_len {
                ok += 1;
            }
        }
        return total >= 4 && ok == total;
    }
    false
}

#[inline]
fn parse_uint(s: &[u8]) -> Option<i64> {
    if s.is_empty() || s.len() > 15 {
        return None;
    }
    let mut n = 0i64;
    for &b in s {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        n = n * 10 + d as i64;
    }
    Some(n)
}

#[inline]
fn parse_2d(s: &[u8], i: usize) -> Option<i64> {
    let a = s.get(i)?.wrapping_sub(b'0');
    let b = s.get(i + 1)?.wrapping_sub(b'0');
    if a > 9 || b > 9 {
        return None;
    }
    Some((a as i64) * 10 + (b as i64))
}

#[inline]
fn parse_4d(s: &[u8], i: usize) -> Option<i64> {
    Some(parse_2d(s, i)? * 100 + parse_2d(s, i + 2)?)
}

/// Fast multi-scale decimal parser handling `X.YYY`, `-X.YYY`, `XX.YYY`, `X.YY`, `X.Y`, etc.
#[inline]
fn parse_decimal(s: &[u8]) -> Option<(i64, u8)> {
    let neg = s.first() == Some(&b'-');
    let s = if neg { &s[1..] } else { s };
    match s.len() {
        1 => {
            let d = s[0].wrapping_sub(b'0');
            if d > 9 || (neg && d == 0) {
                return None;
            }
            return Some((if neg { -(d as i64) } else { d as i64 }, 0));
        }
        3 if s[1] == b'.' => {
            let a = s[0].wrapping_sub(b'0');
            let b = s[2].wrapping_sub(b'0');
            if a > 9 || b > 9 {
                return None;
            }
            let n = (a as i64) * 10 + b as i64;
            return (!neg || n != 0).then_some((if neg { -n } else { n }, 1));
        }
        4 if s[1] == b'.' => {
            let a = s[0].wrapping_sub(b'0');
            let b = s[2].wrapping_sub(b'0');
            let c = s[3].wrapping_sub(b'0');
            if a > 9 || b > 9 || c > 9 {
                return None;
            }
            let n = (a as i64) * 100 + (b as i64) * 10 + c as i64;
            return (!neg || n != 0).then_some((if neg { -n } else { n }, 2));
        }
        5 if s[1] == b'.' => {
            let a = s[0].wrapping_sub(b'0');
            let b = s[2].wrapping_sub(b'0');
            let c = s[3].wrapping_sub(b'0');
            let d = s[4].wrapping_sub(b'0');
            if (a | b | c | d) > 9 {
                let is_bad = a > 9 || b > 9 || c > 9 || d > 9;
                if is_bad {
                    return None;
                }
            }
            let n = (a as i64) * 1000 + (b as i64) * 100 + (c as i64) * 10 + d as i64;
            return (!neg || n != 0).then_some((if neg { -n } else { n }, 3));
        }
        6 if s[2] == b'.' && s[0] != b'0' => {
            let a = s[0].wrapping_sub(b'0');
            let b = s[1].wrapping_sub(b'0');
            let c = s[3].wrapping_sub(b'0');
            let d = s[4].wrapping_sub(b'0');
            let e = s[5].wrapping_sub(b'0');
            if a > 9 || b > 9 || c > 9 || d > 9 || e > 9 {
                return None;
            }
            let n = (a as i64) * 10000
                + (b as i64) * 1000
                + (c as i64) * 100
                + (d as i64) * 10
                + e as i64;
            return (!neg || n != 0).then_some((if neg { -n } else { n }, 3));
        }
        _ => {}
    }
    if s.is_empty() || s.len() > 15 {
        return None;
    }
    let point = s.iter().position(|&b| b == b'.').unwrap_or(s.len());
    if point > 1 && s[0] == b'0' {
        return None;
    }
    let mut value = parse_uint(&s[..point])?;
    let mut scale = 0u8;
    if point < s.len() {
        let frac = &s[point + 1..];
        if frac.is_empty() || frac.len() > 9 {
            return None;
        }
        scale = frac.len() as u8;
        value = value.checked_mul(POW10[scale as usize])?.checked_add(parse_uint(frac)?)?;
    }
    if neg && value == 0 {
        return None;
    }
    Some((if neg { -value } else { value }, scale))
}

#[inline]
fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

#[inline]
fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap_year(y) { 29 } else { 28 },
        _ => 0,
    }
}

/// Howard Hinnant civil-to-days (epoch 0000-03-01 shifted to stay >= 0 for years 0000..=9999).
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
fn parse_clock(s: &[u8], kind: u8, real_cal: bool) -> Option<i64> {
    match kind {
        KIND_SECOND => {
            if s.len() != 8 || s[2] != b':' || s[5] != b':' {
                return None;
            }
            let h = parse_2d(s, 0)?;
            let m = parse_2d(s, 3)?;
            let sec = parse_2d(s, 6)?;
            if m >= 60 || sec >= 60 {
                return None;
            }
            Some(h * 3600 + m * 60 + sec)
        }
        KIND_DATE | KIND_MINUTE | KIND_ISO_T | KIND_ISO_SPACE => {
            let need_len = match kind {
                KIND_DATE => 10,
                KIND_MINUTE => 16,
                _ => 19,
            };
            if s.len() != need_len || s[4] != b'-' || s[7] != b'-' {
                return None;
            }
            let y = parse_4d(s, 0)?;
            let m = parse_2d(s, 5)?;
            let d = parse_2d(s, 8)?;
            if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
                return None;
            }
            if real_cal && d > days_in_month(y, m) {
                return None;
            }
            let day = if real_cal {
                days_from_civil(y, m, d)
            } else {
                (y * 12 + m - 1) * 31 + d - 1
            };
            match kind {
                KIND_DATE => Some(day),
                KIND_MINUTE => {
                    if s[10] != b' ' || s[13] != b':' {
                        return None;
                    }
                    let h = parse_2d(s, 11)?;
                    let min = parse_2d(s, 14)?;
                    if h >= 24 || min >= 60 {
                        return None;
                    }
                    Some(day * 1440 + h * 60 + min)
                }
                _ => {
                    let sep = if kind == KIND_ISO_T { b'T' } else { b' ' };
                    if s[10] != sep || s[13] != b':' || s[16] != b':' {
                        return None;
                    }
                    let h = parse_2d(s, 11)?;
                    let min = parse_2d(s, 14)?;
                    let sec = parse_2d(s, 17)?;
                    if h >= 24 || min >= 60 || sec >= 60 {
                        return None;
                    }
                    Some(day * 86400 + h * 3600 + min * 60 + sec)
                }
            }
        }
        _ => None,
    }
}

#[inline]
fn format_day(day: i64, real_cal: bool) -> [u8; 10] {
    let (y, m, d) = if real_cal {
        civil_from_days(day)
    } else {
        (day / 372, (day / 31) % 12 + 1, day % 31 + 1)
    };
    let y = y as usize;
    let [a, b] = DIGIT_PAIRS[(y / 100) % 100];
    let [c, dd] = DIGIT_PAIRS[y % 100];
    let [e, f] = DIGIT_PAIRS[m as usize];
    let [g, h] = DIGIT_PAIRS[d as usize];
    [a, b, c, dd, b'-', e, f, b'-', g, h]
}

#[inline]
fn write_decimal_slice(dst: &mut [u8], x: i64, low: u8, high: u8) -> usize {
    let mut rp = 0usize;
    if x < 0 {
        dst[0] = b'-';
        rp = 1;
    }
    let mut n = x.unsigned_abs();
    if high == 3 && n < 10_000 && (low == 3 || n % 10 != 0) {
        let n32 = n as u32;
        let [a, b] = DIGIT_PAIRS[(n32 / 100) as usize];
        let [c, d] = DIGIT_PAIRS[(n32 % 100) as usize];
        dst[rp] = a;
        dst[rp + 1] = b'.';
        dst[rp + 2] = b;
        dst[rp + 3] = c;
        dst[rp + 4] = d;
        return rp + 5;
    }
    if high == 3 && n < 100_000 && (low == 3 || n % 10 != 0) {
        let n32 = n as u32;
        let [a, b] = DIGIT_PAIRS[(n32 / 1000) as usize];
        let r = n32 % 1000;
        let c = b'0' + (r / 100) as u8;
        let [d, e] = DIGIT_PAIRS[(r % 100) as usize];
        dst[rp] = a;
        dst[rp + 1] = b;
        dst[rp + 2] = b'.';
        dst[rp + 3] = c;
        dst[rp + 4] = d;
        dst[rp + 5] = e;
        return rp + 6;
    }
    if high == 0 && n < 10 {
        dst[rp] = b'0' + n as u8;
        return rp + 1;
    }
    if high == 0 && n < 100 {
        let pair = DIGIT_PAIRS[n as usize];
        dst[rp] = pair[0];
        dst[rp + 1] = pair[1];
        return rp + 2;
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
        if n >= 100 {
            pos -= 2;
            let pair = DIGIT_PAIRS[(n % 100) as usize];
            buf[pos] = pair[0];
            buf[pos + 1] = pair[1];
            n /= 100;
        } else if n >= 10 {
            pos -= 2;
            let pair = DIGIT_PAIRS[n as usize];
            buf[pos] = pair[0];
            buf[pos + 1] = pair[1];
            break;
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

#[inline]
fn write_decimal_fast(out: &mut Vec<u8>, x: i64, low: u8, high: u8) {
    let neg = x < 0;
    if neg {
        out.push(b'-');
    }
    let mut n = x.unsigned_abs();
    if high == 3 && n < 10_000 && (low == 3 || n % 10 != 0) {
        let [a, b] = DIGIT_PAIRS[(n / 100) as usize];
        let [c, d] = DIGIT_PAIRS[(n % 100) as usize];
        out.extend_from_slice(&[a, b'.', b, c, d]);
        return;
    }
    if high == 3 && n < 100_000 && (low == 3 || n % 10 != 0) {
        let [a, b] = DIGIT_PAIRS[(n / 1000) as usize];
        let r = n % 1000;
        let c = b'0' + (r / 100) as u8;
        let [d, e] = DIGIT_PAIRS[(r % 100) as usize];
        out.extend_from_slice(&[a, b, b'.', c, d, e]);
        return;
    }
    if high == 0 && n < 100 {
        if n < 10 {
            out.push(b'0' + n as u8);
        } else {
            out.extend_from_slice(&DIGIT_PAIRS[n as usize]);
        }
        return;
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
        if n >= 100 {
            pos -= 2;
            let pair = DIGIT_PAIRS[(n % 100) as usize];
            buf[pos] = pair[0];
            buf[pos + 1] = pair[1];
            n /= 100;
        } else if n >= 10 {
            pos -= 2;
            let pair = DIGIT_PAIRS[n as usize];
            buf[pos] = pair[0];
            buf[pos + 1] = pair[1];
            break;
        } else {
            pos -= 1;
            buf[pos] = b'0' + n as u8;
            break;
        }
    }
    out.extend_from_slice(&buf[pos..]);
}

#[inline]
fn write_time(out: &mut Vec<u8>, seconds: i64) {
    let h = DIGIT_PAIRS[(seconds / 3600) as usize];
    let m = DIGIT_PAIRS[((seconds / 60) % 60) as usize];
    let s = DIGIT_PAIRS[(seconds % 60) as usize];
    out.extend_from_slice(&[h[0], h[1], b':', m[0], m[1], b':', s[0], s[1]]);
}

/// Detects fixed-width space-separated column boundaries from the first data line
/// (each column captures leading spaces + non-space token).
fn detect_fixed_width(line: &[u8]) -> Option<Vec<usize>> {
    if line.len() < 24 || !line.contains(&b' ') {
        return None;
    }
    let mut ends = Vec::new();
    let mut i = 0usize;
    while i < line.len() {
        while i < line.len() && line[i] == b' ' {
            i += 1;
        }
        if i == line.len() {
            // Trailing spaces attach to previous field.
            if let Some(last) = ends.last_mut() {
                *last = line.len();
            }
            break;
        }
        while i < line.len() && line[i] != b' ' {
            i += 1;
        }
        ends.push(i);
        // Consume the single separator space between fields (remaining spaces belong as leading pad of next field).
        if i < line.len() && line[i] == b' ' {
            i += 1;
        }
    }
    if ends.len() < 2 || ends.len() > MAX_COLUMNS {
        return None;
    }
    let mut widths = Vec::with_capacity(ends.len());
    let mut start = 0usize;
    for end in ends {
        widths.push(end - start);
        start = end + 1;
        if start > line.len() {
            start = line.len();
        }
    }
    Some(widths)
}

#[inline]
pub(crate) fn find_byte_fast(hay: &[u8], needle: u8) -> Option<usize> {
    let splat = u64::from_ne_bytes([needle; 8]);
    let mut i = 0usize;
    while i + 8 <= hay.len() {
        let w = u64::from_ne_bytes(hay[i..i + 8].try_into().unwrap());
        let x = w ^ splat;
        let m = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
        if m != 0 {
            #[cfg(target_endian = "little")]
            return Some(i + (m.trailing_zeros() / 8) as usize);
            #[cfg(target_endian = "big")]
            return Some(i + (m.leading_zeros() / 8) as usize);
        }
        i += 8;
    }
    while i < hay.len() {
        if hay[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn fx_hash_bytes(s: &[u8]) -> u64 {
    let mut h: u64 = 0x517c_c1b7_2722_0a95;
    let mut i = 0usize;
    while i + 8 <= s.len() {
        let w = u64::from_ne_bytes(s[i..i + 8].try_into().unwrap());
        h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
        i += 8;
    }
    while i < s.len() {
        h = (h.rotate_left(5) ^ (s[i] as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
        i += 1;
    }
    h ^ (s.len() as u64)
}

fn split_csv_ranges(
    line: &[u8],
    offset: usize,
    sep: u8,
    quoted_csv: bool,
    out: &mut Vec<(usize, usize)>,
) -> bool {
    out.clear();
    if !quoted_csv {
        let mut base = 0usize;
        while let Some(rel) = find_byte_fast(&line[base..], sep) {
            let pos = base + rel;
            out.push((offset + base, offset + pos));
            base = pos + 1;
            if out.len() >= MAX_COLUMNS {
                return false;
            }
        }
        out.push((offset + base, offset + line.len()));
        return out.len() <= MAX_COLUMNS;
    }
    let mut base = 0usize;
    let mut in_quotes = false;
    for i in 0..=line.len() {
        if i < line.len() {
            let b = line[i];
            if b == b'"' {
                in_quotes = !in_quotes;
                continue;
            }
            if in_quotes || b != sep {
                continue;
            }
        }
        out.push((offset + base, offset + i));
        base = i + 1;
        if out.len() > MAX_COLUMNS {
            return false;
        }
    }
    !in_quotes
}

/// Zero-copy per-column collector referencing byte ranges inside `input`.
/// `Const` keeps only the first cell range and row count; `Cells` stores `(start, end)` offsets.
enum RawCol {
    Const { start: u32, end: u32, count: usize },
    Cells { ranges: Vec<(u32, u32)> },
}

impl RawCol {
    #[inline]
    fn new(start: usize, end: usize) -> Option<Self> {
        Some(Self::Const {
            start: u32::try_from(start).ok()?,
            end: u32::try_from(end).ok()?,
            count: 1,
        })
    }

    #[inline]
    fn push(&mut self, input: &[u8], start: usize, end: usize) -> bool {
        let (Ok(s), Ok(e)) = (u32::try_from(start), u32::try_from(end)) else {
            return false;
        };
        match self {
            RawCol::Const {
                start: fs,
                end: fe,
                count,
            } => {
                if &input[start..end] == &input[*fs as usize..*fe as usize] {
                    *count += 1;
                    return true;
                }
                let prev = *count;
                let mut ranges = Vec::with_capacity(prev + 64);
                ranges.resize(prev, (*fs, *fe));
                ranges.push((s, e));
                *self = RawCol::Cells { ranges };
                true
            }
            RawCol::Cells { ranges } => {
                ranges.push((s, e));
                true
            }
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            RawCol::Const { count, .. } => *count,
            RawCol::Cells { ranges } => ranges.len(),
        }
    }

    #[inline]
    fn is_const(&self) -> bool {
        matches!(self, RawCol::Const { .. })
    }

    #[inline]
    fn cell<'a>(&self, input: &'a [u8], idx: usize) -> &'a [u8] {
        match self {
            RawCol::Const { start, end, .. } => &input[*start as usize..*end as usize],
            RawCol::Cells { ranges } => {
                let (s, e) = ranges[idx];
                &input[s as usize..e as usize]
            }
        }
    }

    #[inline]
    fn trim_leading_spaces(&mut self, input: &[u8]) {
        match self {
            RawCol::Const { start, end, .. } => {
                let cell = &input[*start as usize..*end as usize];
                let trim = cell.iter().position(|&b| b != b' ').unwrap_or(cell.len());
                *start += trim as u32;
            }
            RawCol::Cells { ranges } => {
                for (s, e) in ranges.iter_mut() {
                    let cell = &input[*s as usize..*e as usize];
                    let trim = cell.iter().position(|&b| b != b' ').unwrap_or(cell.len());
                    *s += trim as u32;
                }
            }
        }
    }
}

/// Single-pass fast path for unquoted `(MINUTE, (NUMBER | CONST)+)` time series.
/// Bypasses `RawCol` completely and handles mixed decimal scales without rescanning.
fn try_encode_fast_series(
    first: &[u8],
    data: &[u8],
    sep: u8,
    cr: bool,
    has_trailing_nl: bool,
    level: u8,
) -> Option<Vec<u8>> {
    if !matches!(sep, b',' | b'\t') || data.get(10) != Some(&b' ') || data.get(16) != Some(&sep) {
        return None;
    }
    let first_nl = data.iter().position(|&b| b == b'\n')?;
    let line0 = if cr {
        data[..first_nl].strip_suffix(b"\r")?
    } else {
        &data[..first_nl]
    };
    let mut row0: [&[u8]; 16] = [b""; 16];
    let mut ncols = 0usize;
    for field in line0.split(|&b| b == sep) {
        if ncols >= 16 {
            return None;
        }
        row0[ncols] = field;
        ncols += 1;
    }
    if ncols < 2 || row0[0].len() != 16 {
        return None;
    }

    let est = (data.len() / (line0.len() + 1)).min(65536);
    let mut times = Vec::with_capacity(est);
    let mut vals: [Vec<i64>; 16] = std::array::from_fn(|_| Vec::new());
    let mut scales: [Vec<u8>; 16] = std::array::from_fn(|_| Vec::new());
    let mut has_mixed = [false; 16];
    let mut first_scale = [0u8; 16];
    let mut row0_num = [0i64; 16];
    let mut low = [9u8; 16];
    let mut high = [0u8; 16];
    let mut is_const = [true; 16];
    let mut is_num = [true; 16];
    for c in 1..ncols {
        if let Some((x, sc)) = parse_decimal(row0[c]) {
            row0_num[c] = x;
            first_scale[c] = sc;
        } else {
            is_num[c] = false;
        }
    }

    let mut date = &data[..0];
    let mut midnight = 0i64;
    let mut expected_stamp = [0u8; 16];
    let mut expected_t = -1i64;
    let mut expected_step = 0i64;
    let mut prev_t = -1i64;
    // Detect trailing constant suffix from first up to 8 rows (e.g. `",0,0,0,0,v\n"`).
    let mut rest = data;
    let mut active_end = ncols;
    let mut tail_bytes: &[u8] = b"";
    if ncols > 2 && data.len() > 256 {
        let mut lines_sample: [&[u8]; 8] = [b""; 8];
        let mut sp = 0usize;
        let mut ns = 0usize;
        while ns < 8 && sp < data.len() {
            let Some(r) = data[sp..].iter().take(256).position(|&b| b == b'\n') else {
                break;
            };
            lines_sample[ns] = if cr {
                data[sp..sp + r].strip_suffix(b"\r").unwrap_or(&data[sp..sp + r])
            } else {
                &data[sp..sp + r]
            };
            ns += 1;
            sp += r + 1;
        }
        if ns >= 4 {
            let l0 = lines_sample[0];
            let mut f_starts = [0usize; 16];
            let mut fi = 0usize;
            let mut pos = 0usize;
            while fi < ncols && pos <= l0.len() {
                f_starts[fi] = pos;
                fi += 1;
                match l0[pos..].iter().position(|&b| b == sep) {
                    Some(rel) => pos += rel + 1,
                    None => break,
                }
            }
            if fi == ncols {
                let mut k = ncols;
                while k > 2 {
                    let start = f_starts[k - 1];
                    let cand = if start > 0 { &l0[start - 1..] } else { &[] };
                    if !cand.is_empty() && lines_sample[1..ns].iter().all(|l| l.ends_with(cand)) {
                        k -= 1;
                    } else {
                        break;
                    }
                }
                if k < ncols {
                    active_end = k;
                    tail_bytes = &l0[f_starts[k] - 1..];
                }
            }
        }
    }

    while !rest.is_empty() {
        if times.len() >= MAX_ROWS || rest.len() < 17 || rest[16] != sep {
            return None;
        }
        let row_idx = times.len();
        let t = if expected_t >= 0 && rest[..16] == expected_stamp {
            let v = expected_t;
            expected_t += expected_step;
            let min = expected_t.rem_euclid(1440);
            if min == 0 || min < expected_step {
                expected_stamp[..10].copy_from_slice(&format_day(expected_t.div_euclid(1440), true));
            }
            expected_stamp[11..16].copy_from_slice(&MINUTES[min as usize]);
            v
        } else {
            if rest[10] != b' ' || rest[13] != b':' {
                return None;
            }
            if &rest[..10] != date {
                date = &rest[..10];
                midnight = parse_clock(date, KIND_DATE, true)? * 1440;
            }
            let h = parse_2d(rest, 11)?;
            let m = parse_2d(rest, 14)?;
            if h >= 24 || m >= 60 {
                return None;
            }
            let v = midnight + h * 60 + m;
            if prev_t >= 0 && v > prev_t && v - prev_t < 1440 {
                expected_step = v - prev_t;
                expected_t = v + expected_step;
                expected_stamp[..10].copy_from_slice(&format_day(expected_t.div_euclid(1440), true));
                expected_stamp[10] = b' ';
                expected_stamp[11..16].copy_from_slice(&MINUTES[expected_t.rem_euclid(1440) as usize]);
            }
            v
        };
        prev_t = t;
        times.push(t);
        rest = &rest[17..];

        // Single-pass scan over active columns + constant tail suffix (falls back cleanly per-row if tail shifts).
        let mut p = 0usize;
        let max_scan = rest.len().min(256);
        let mut line_end = 0usize;
        let mut use_tail = active_end < ncols;
        let mut c = 1usize;
        let mut scan_end = if use_tail { active_end } else { ncols };
        while c < scan_end {
            let cell_start = p;
            let is_last = c + 1 == scan_end && !use_tail;
            let delim = if is_last { b'\n' } else { sep };
            while p < max_scan && rest[p] != delim && rest[p] != b'\n' {
                p += 1;
            }
            if p >= max_scan || rest[p] != delim {
                return None;
            }
            let raw_cell = &rest[cell_start..p];
            let cell = if is_last {
                line_end = p;
                if cr {
                    raw_cell.strip_suffix(b"\r")?
                } else {
                    raw_cell
                }
            } else {
                raw_cell
            };
            if c + 1 == scan_end && use_tail {
                let tlen = tail_bytes.len();
                let need_nl = if has_trailing_nl || rest.len() > p + tlen + usize::from(cr) {
                    1 + usize::from(cr)
                } else {
                    0
                };
                let tail_ok = rest.len() >= p + tlen + need_nl
                    && &rest[p..p + tlen] == tail_bytes
                    && (need_nl != 2 || (rest[p + tlen] == b'\r' && rest[p + tlen + 1] == b'\n'))
                    && (need_nl != 1 || rest[p + tlen] == b'\n');
                if tail_ok {
                    line_end = p + tlen + usize::from(cr);
                } else {
                    // Tail changed after sample window: disable fast-tail and keep scanning `active_end..ncols`.
                    use_tail = false;
                    active_end = ncols;
                    scan_end = ncols;
                    p += 1;
                }
            } else {
                p += 1;
            }
            if is_const[c] && cell == row0[c] {
                c += 1;
                continue;
            }
            if is_const[c] {
                is_const[c] = false;
                if !is_num[c] {
                    return None;
                }
                let sc = first_scale[c];
                low[c] = sc;
                high[c] = sc;
                vals[c].reserve(est);
                vals[c].resize(row_idx, row0_num[c]);
            }
            let (x, sc) = if cell.len() == 1 && (cell[0] == b'0' || cell[0] == b'1') {
                ((cell[0] - b'0') as i64, 0u8)
            } else if cell.len() == 5 && cell[1] == b'.' {
                let a = cell[0].wrapping_sub(b'0');
                let b = cell[2].wrapping_sub(b'0');
                let cc = cell[3].wrapping_sub(b'0');
                let d = cell[4].wrapping_sub(b'0');
                if a <= 9 && b <= 9 && cc <= 9 && d <= 9 {
                    ((a as i64) * 1000 + (b as i64) * 100 + (cc as i64) * 10 + d as i64, 3u8)
                } else {
                    parse_decimal(cell)?
                }
            } else {
                parse_decimal(cell)?
            };
            if !has_mixed[c] && sc != first_scale[c] {
                has_mixed[c] = true;
                scales[c].resize(vals[c].len(), first_scale[c]);
            }
            if sc < low[c] { low[c] = sc; }
            if sc > high[c] { high[c] = sc; }
            vals[c].push(x);
            if has_mixed[c] {
                scales[c].push(sc);
            }
            c += 1;
        }
        rest = if use_tail {
            if line_end < rest.len() { &rest[line_end + 1..] } else { &[] }
        } else {
            &rest[line_end + 1..]
        };
        if !has_trailing_nl && rest.is_empty() {
            break;
        }
    }
    let rows = times.len();
    if rows < MIN_ROWS || rows * ncols > MAX_CELLS {
        return None;
    }

    for c in 1..ncols {
        if is_const[c] || !has_mixed[c] {
            continue;
        }
        let lo = low[c];
        let hi = high[c];
        for (x, &sc) in vals[c].iter_mut().zip(scales[c].iter()) {
            if sc > lo && *x % 10 == 0 {
                return None;
            }
            if sc != hi {
                *x = x.checked_mul(POW10[(hi - sc) as usize])?;
            }
        }
    }

    let mut sc = Scratch::new();
    let flags = u8::from(cr) | (u8::from(has_trailing_nl) * FLAG_TRAILING_NL);
    let mut out = Vec::with_capacity(first.len() + rows + 64);
    out.push(flags);
    out.push(sep);
    write_varint(&mut out, first.len() as u64);
    out.extend_from_slice(first);
    write_varint(&mut out, rows as u64);
    out.push(ncols as u8);

    out.push(COL_TYPED);
    out.push(KIND_MINUTE | KIND_REAL_CAL);
    out.push(0);
    out.push(0);
    encode_i64_series_scratch(&times, level, &mut sc, &mut out);

    for c in 1..ncols {
        if is_const[c] {
            out.push(COL_CONST);
            write_varint(&mut out, row0[c].len() as u64);
            out.extend_from_slice(row0[c]);
        } else {
            out.push(COL_TYPED);
            out.push(KIND_NUMBER);
            out.push(low[c]);
            out.push(high[c]);
            encode_i64_series_scratch(&vals[c], level, &mut sc, &mut out);
        }
    }
    Some(out)
}

/// Single-pass fast encoder for CSV/TSV with constant leading prefix columns, a regular
/// ISO timestamp (`YYYY-MM-DD[T ]HH:MM:SS`, optionally quoted), an optional matching date prefix
/// column, 1..=6 variable low-cardinality columns, and constant trailing suffix columns.
/// Emits standard `table_v2` column payloads (zero decoder changes needed).
fn try_encode_affix_series(
    first: &[u8],
    data: &[u8],
    sep: u8,
    cr: bool,
    has_trailing_nl: bool,
    level: u8,
) -> Option<Vec<u8>> {
    if !matches!(sep, b',' | b'\t') || !has_trailing_nl {
        return None;
    }
    let first_nl = data.iter().position(|&b| b == b'\n')?;
    let line0 = if cr {
        data[..first_nl].strip_suffix(b"\r")?
    } else {
        &data[..first_nl]
    };
    let mut row0: [&[u8]; 16] = [b""; 16];
    let mut f_starts = [0usize; 16];
    let mut ncols = 0usize;
    let mut p = 0usize;
    while p <= line0.len() {
        if ncols >= 16 {
            return None;
        }
        f_starts[ncols] = p;
        let end = match line0[p..].iter().position(|&b| b == sep) {
            Some(rel) => p + rel,
            None => line0.len(),
        };
        row0[ncols] = &line0[p..end];
        ncols += 1;
        if end == line0.len() {
            break;
        }
        p = end + 1;
    }
    if ncols < 3 {
        return None;
    }
    let mut ts_col = None;
    let mut ts_quoted = false;
    let mut ts_kind = KIND_ISO_T;
    for c in 0..ncols.min(5) {
        let raw = row0[c];
        let q = raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"';
        let inner = if q { &raw[1..raw.len() - 1] } else { raw };
        if inner.len() == 19 && inner[4] == b'-' && inner[7] == b'-' && matches!(inner[10], b'T' | b' ') {
            let kind = if inner[10] == b'T' { KIND_ISO_T } else { KIND_ISO_SPACE };
            if parse_clock(inner, kind, true).is_some() {
                ts_col = Some(c);
                ts_quoted = q;
                ts_kind = kind;
                break;
            }
        }
    }
    let ts_col = ts_col?;
    let ts_sep = if ts_kind == KIND_ISO_T { b'T' } else { b' ' };
    let ts_prefix_end = f_starts[ts_col] + usize::from(ts_quoted);
    let prefix = &line0[..ts_prefix_end];
    if ts_col + 1 >= ncols {
        return None;
    }
    let ts0_in = if ts_quoted {
        &row0[ts_col][1..row0[ts_col].len() - 1]
    } else {
        row0[ts_col]
    };
    let next_raw = row0[ts_col + 1];
    let dp_quoted = next_raw.len() >= 2 && next_raw[0] == b'"' && next_raw[next_raw.len() - 1] == b'"';
    let next_in = if dp_quoted { &next_raw[1..next_raw.len() - 1] } else { next_raw };
    let has_date_pref = next_in.len() == 10 && next_in == &ts0_in[..10];
    let var_start = ts_col + 1 + usize::from(has_date_pref);
    if var_start >= ncols {
        return None;
    }
    let ts_post_len = usize::from(ts_quoted) + 1;
    let mid_after_date_len = usize::from(dp_quoted) + 1;

    let mut s_lines: [&[u8]; 16] = [b""; 16];
    let mut sp = 0usize;
    let mut ns = 0usize;
    while ns < 16 && sp < data.len() {
        let Some(r) = data[sp..].iter().take(512).position(|&b| b == b'\n') else {
            return None;
        };
        let l = if cr { data[sp..sp + r].strip_suffix(b"\r")? } else { &data[sp..sp + r] };
        s_lines[ns] = l;
        ns += 1;
        sp += r + 1;
    }
    if ns < 4 || !s_lines[1..ns].iter().all(|l| l.starts_with(prefix)) {
        return None;
    }
    // Keep up to 6 trailing columns checked directly (never falsely bails on rare mid-file flag flips).
    let var_end = ncols;
    let nvar = var_end - var_start;
    if nvar == 0 || nvar > 6 {
        return None;
    }
    let has_tail = false;
    let tail_bytes: &[u8] = b"";
    let nl_len = 1 + usize::from(cr);

    let est = (data.len() / (line0.len() + 1)).min(65536);
    let mut times = Vec::with_capacity(est);
    let mut var_maps: [HashMap<Vec<u8>, u32>; 6] = std::array::from_fn(|_| HashMap::new());
    let mut var_entries: [Vec<Vec<u8>>; 6] = std::array::from_fn(|_| Vec::new());
    let mut var_ids: [Vec<u32>; 6] = std::array::from_fn(|_| Vec::new());
    for v in 0..nvar {
        let c0 = row0[var_start + v];
        var_maps[v].insert(c0.to_vec(), 0);
        var_entries[v].push(c0.to_vec());
        var_ids[v].reserve(est);
    }

    let mut expected_stamp = [0u8; 19];
    expected_stamp[10] = ts_sep;
    let mut expected_t = -1i64;
    let mut expected_step = 0i64;
    let mut exp_h = 0i64;
    let mut exp_m = 0i64;
    let mut exp_s = 0i64;
    let mut prev_t = -1i64;
    let mut date_bytes = [0u8; 10];
    let mut midnight = 0i64;
    // Repeat-tail memo: skips scanning & hashing `nvar` columns on 85-93% of consecutive rows!
    let mut prev_tail = [0u8; 128];
    let mut prev_tail_len = 0usize;
    let mut prev_tail_ids = [0u32; 6];
    let mut rest = data;

    while !rest.is_empty() {
        if times.len() >= MAX_ROWS || rest.len() < prefix.len() + 19 + ts_post_len {
            return None;
        }
        if &rest[..prefix.len()] != prefix {
            return None;
        }
        rest = &rest[prefix.len()..];

        let t = if expected_t >= 0 && rest[..19] == expected_stamp {
            let v = expected_t;
            expected_t += expected_step;
            if expected_step < 3600 {
                exp_s += expected_step;
                if exp_s >= 60 {
                    let dm = exp_s / 60;
                    exp_s -= dm * 60;
                    exp_m += dm;
                    if exp_m >= 60 {
                        let dh = exp_m / 60;
                        exp_m -= dh * 60;
                        exp_h += dh;
                        if exp_h >= 24 {
                            exp_h -= 24;
                            expected_stamp[..10].copy_from_slice(&format_day(expected_t.div_euclid(86400), true));
                        }
                    }
                    let hm = DIGIT_PAIRS[exp_m as usize];
                    expected_stamp[14] = hm[0];
                    expected_stamp[15] = hm[1];
                }
                let hh = DIGIT_PAIRS[exp_h as usize];
                expected_stamp[11] = hh[0];
                expected_stamp[12] = hh[1];
                let ss = DIGIT_PAIRS[exp_s as usize];
                expected_stamp[17] = ss[0];
                expected_stamp[18] = ss[1];
            } else {
                let day = expected_t.div_euclid(86400);
                let rem = expected_t.rem_euclid(86400);
                if rem < expected_step {
                    expected_stamp[..10].copy_from_slice(&format_day(day, true));
                }
                exp_h = rem / 3600;
                let rh = rem - exp_h * 3600;
                exp_m = rh / 60;
                exp_s = rh - exp_m * 60;
                let h = DIGIT_PAIRS[exp_h as usize];
                let m = DIGIT_PAIRS[exp_m as usize];
                let s = DIGIT_PAIRS[exp_s as usize];
                expected_stamp[11] = h[0]; expected_stamp[12] = h[1]; expected_stamp[13] = b':';
                expected_stamp[14] = m[0]; expected_stamp[15] = m[1]; expected_stamp[16] = b':';
                expected_stamp[17] = s[0]; expected_stamp[18] = s[1];
            }
            v
        } else {
            if rest[10] != ts_sep || rest[13] != b':' || rest[16] != b':' {
                return None;
            }
            if &rest[..10] != &date_bytes {
                date_bytes.copy_from_slice(&rest[..10]);
                midnight = parse_clock(&date_bytes, KIND_DATE, true)? * 86400;
            }
            let h = parse_2d(rest, 11)?;
            let m = parse_2d(rest, 14)?;
            let s = parse_2d(rest, 17)?;
            if h >= 24 || m >= 60 || s >= 60 {
                return None;
            }
            let v = midnight + h * 3600 + m * 60 + s;
            if prev_t >= 0 && v > prev_t && v - prev_t < 86400 {
                expected_step = v - prev_t;
                expected_t = v + expected_step;
                let day = expected_t.div_euclid(86400);
                let rem = expected_t.rem_euclid(86400);
                expected_stamp[..10].copy_from_slice(&format_day(day, true));
                exp_h = rem / 3600;
                let rh = rem - exp_h * 3600;
                exp_m = rh / 60;
                exp_s = rh - exp_m * 60;
                let hh = DIGIT_PAIRS[exp_h as usize];
                let mm = DIGIT_PAIRS[exp_m as usize];
                let ss = DIGIT_PAIRS[exp_s as usize];
                expected_stamp[11] = hh[0]; expected_stamp[12] = hh[1]; expected_stamp[13] = b':';
                expected_stamp[14] = mm[0]; expected_stamp[15] = mm[1]; expected_stamp[16] = b':';
                expected_stamp[17] = ss[0]; expected_stamp[18] = ss[1];
            }
            v
        };
        prev_t = t;
        times.push(t);
        let ts_slice = &rest[..10];
        if ts_quoted && rest[19] != b'"' {
            return None;
        }
        if rest[19 + usize::from(ts_quoted)] != sep {
            return None;
        }
        rest = &rest[19 + ts_post_len..];

        if has_date_pref {
            let need = usize::from(dp_quoted) + 10 + mid_after_date_len;
            if rest.len() < need {
                return None;
            }
            if dp_quoted && rest[0] != b'"' {
                return None;
            }
            if &rest[usize::from(dp_quoted)..usize::from(dp_quoted) + 10] != ts_slice {
                return None;
            }
            if dp_quoted && rest[1 + 10] != b'"' {
                return None;
            }
            if rest[usize::from(dp_quoted) + 10 + usize::from(dp_quoted)] != sep {
                return None;
            }
            rest = &rest[need..];
        }

        if prev_tail_len > 0 && rest.len() >= prev_tail_len && &rest[..prev_tail_len] == &prev_tail[..prev_tail_len] {
            for v in 0..nvar {
                var_ids[v].push(prev_tail_ids[v]);
            }
            rest = &rest[prev_tail_len..];
            continue;
        }

        let mut vp = 0usize;
        let max_scan = rest.len().min(256);
        for v in 0..nvar {
            let cell_start = vp;
            let is_last = v + 1 == nvar;
            let delim = if is_last && !has_tail { b'\n' } else { sep };
            while vp < max_scan && rest[vp] != delim && rest[vp] != b'\n' {
                vp += 1;
            }
            if vp >= max_scan || rest[vp] != delim {
                return None;
            }
            let raw_cell = &rest[cell_start..vp];
            let cell = if is_last && !has_tail && cr {
                raw_cell.strip_suffix(b"\r")?
            } else {
                raw_cell
            };
            if is_last && has_tail {
                let tlen = tail_bytes.len();
                if rest.len() < vp + tlen + nl_len || &rest[vp..vp + tlen] != tail_bytes {
                    return None;
                }
                if cr && rest[vp + tlen] != b'\r' {
                    return None;
                }
                if rest[vp + tlen + usize::from(cr)] != b'\n' {
                    return None;
                }
                vp += tlen + nl_len;
            } else {
                vp += 1;
            }
            let id = if cell == row0[var_start + v] {
                0u32
            } else if cell == var_entries[v][prev_tail_ids[v] as usize].as_slice() {
                prev_tail_ids[v]
            } else if let Some(&eid) = var_maps[v].get(cell) {
                eid
            } else {
                if var_entries[v].len() >= 256 {
                    return None;
                }
                let eid = var_entries[v].len() as u32;
                var_maps[v].insert(cell.to_vec(), eid);
                var_entries[v].push(cell.to_vec());
                eid
            };
            prev_tail_ids[v] = id;
            var_ids[v].push(id);
        }
        if vp <= prev_tail.len() {
            prev_tail[..vp].copy_from_slice(&rest[..vp]);
            prev_tail_len = vp;
        } else {
            prev_tail_len = 0;
        }
        rest = &rest[vp..];
    }

    let rows = times.len();
    if rows < MIN_ROWS || rows * ncols > MAX_CELLS {
        return None;
    }

    let flags = u8::from(cr) | FLAG_TRAILING_NL;
    let mut out = Vec::with_capacity(first.len() + rows / 4 + 128);
    out.push(flags);
    out.push(sep);
    write_varint(&mut out, first.len() as u64);
    out.extend_from_slice(first);
    write_varint(&mut out, rows as u64);
    out.push(ncols as u8);

    let mut sc = Scratch::new();
    for c in 0..ts_col {
        out.push(COL_CONST);
        write_varint(&mut out, row0[c].len() as u64);
        out.extend_from_slice(row0[c]);
    }
    out.push(COL_TYPED);
    out.push(ts_kind | KIND_REAL_CAL | if ts_quoted { KIND_QUOTED } else { 0 });
    out.push(0);
    out.push(0);
    encode_i64_series_scratch(&times, level, &mut sc, &mut out);
    if has_date_pref {
        out.push(COL_PREFIX);
        out.push(ts_col as u8);
        out.push(u8::from(dp_quoted) | (u8::from(ts_quoted) << 1));
        write_varint(&mut out, 10);
    }
    for v in 0..nvar {
        let entries = &var_entries[v];
        if entries.len() == 1 {
            out.push(COL_CONST);
            write_varint(&mut out, entries[0].len() as u64);
            out.extend_from_slice(&entries[0]);
            continue;
        }
        let ids = &var_ids[v];
        let mut dict_blob = Vec::with_capacity(entries.len() * 12);
        write_varint(&mut dict_blob, entries.len() as u64);
        for e in entries {
            write_varint(&mut dict_blob, e.len() as u64);
            dict_blob.extend_from_slice(e);
        }
        let mut packed_dict = Vec::with_capacity(dict_blob.len() + 8);
        col_entropy::encode_bytes_scratch(&dict_blob, true, false, &mut sc, &mut packed_dict);

        let mut rle_vals = Vec::new();
        let mut rle_runs = Vec::new();
        let mut i = 0usize;
        while i < ids.len() {
            let val = ids[i];
            let mut j = i + 1;
            while j < ids.len() && ids[j] == val {
                j += 1;
            }
            rle_vals.push(val as i64);
            rle_runs.push((j - i - 1) as i64);
            i = j;
        }
        if rle_vals.len() * 3 < rows {
            out.push(COL_DICT_RLE);
            write_varint(&mut out, dict_blob.len() as u64);
            write_varint(&mut out, packed_dict.len() as u64);
            out.extend_from_slice(&packed_dict);
            write_varint(&mut out, rle_vals.len() as u64);
            encode_i64_series_scratch(&rle_vals, level, &mut sc, &mut out);
            encode_i64_series_scratch(&rle_runs, level, &mut sc, &mut out);
        } else {
            out.push(COL_DICT);
            write_varint(&mut out, dict_blob.len() as u64);
            write_varint(&mut out, packed_dict.len() as u64);
            out.extend_from_slice(&packed_dict);
            out.push(0);
            let byte_ids: Vec<u8> = ids.iter().map(|&id| id as u8).collect();
            col_entropy::write_block_scratch(&mut out, &byte_ids, true, level >= 5, &mut sc);
        }
    }
    for c in var_end..ncols {
        out.push(COL_CONST);
        write_varint(&mut out, row0[c].len() as u64);
        out.extend_from_slice(row0[c]);
    }
    Some(out)
}

fn try_encode_typed_slice(
    input: &[u8],
    col: &RawCol,
    null_sentinel: Option<&[u8]>,
    level: u8,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) -> bool {
    let rows = col.len();
    let mut sample: Option<&[u8]> = None;
    for r in 0..rows {
        let cell = col.cell(input, r);
        if null_sentinel == Some(cell) {
            continue;
        }
        sample = Some(cell);
        break;
    }
    let Some(first_raw) = sample else {
        return false;
    };
    let quoted = first_raw.len() >= 2 && first_raw[0] == b'"' && first_raw[first_raw.len() - 1] == b'"';
    let first = if quoted { &first_raw[1..first_raw.len() - 1] } else { first_raw };
    let base_kind = match first.len() {
        8 if first[2] == b':' && first[5] == b':' => KIND_SECOND,
        10 if first[4] == b'-' && first[7] == b'-' => KIND_DATE,
        16 if first[4] == b'-' && first[7] == b'-' && first[10] == b' ' => KIND_MINUTE,
        19 if first[4] == b'-' && first[7] == b'-' && first[10] == b'T' => KIND_ISO_T,
        19 if first[4] == b'-' && first[7] == b'-' && first[10] == b' ' => KIND_ISO_SPACE,
        _ => KIND_NUMBER,
    };

    let real_cal = matches!(base_kind, KIND_DATE | KIND_MINUTE | KIND_ISO_T | KIND_ISO_SPACE);
    let mut raw_vals: Vec<(i64, u8)> = Vec::with_capacity(rows);
    let mut mask: Vec<u8> = if null_sentinel.is_some() {
        Vec::with_capacity(rows)
    } else {
        Vec::new()
    };
    let (mut low, mut high) = (9u8, 0u8);

    for r in 0..rows {
        let cell = col.cell(input, r);
        if null_sentinel == Some(cell) {
            mask.push(0);
            continue;
        }
        let s = if quoted {
            match cell.strip_prefix(b"\"").and_then(|c| c.strip_suffix(b"\"")) {
                Some(inner) => inner,
                None => return false,
            }
        } else {
            cell
        };
        let (x, sc) = if base_kind == KIND_NUMBER {
            match parse_decimal(s) {
                Some(v) => v,
                None => return false,
            }
        } else {
            match parse_clock(s, base_kind, real_cal) {
                Some(v) => (v, 0),
                None => {
                    if real_cal {
                        // Retry entire column with reversible mixed-radix dates.
                        return try_encode_typed_slice_mode(input, col, null_sentinel, base_kind, quoted, false, level, sc, out);
                    }
                    return false;
                }
            }
        };
        low = low.min(sc);
        high = high.max(sc);
        raw_vals.push((x, sc));
        if null_sentinel.is_some() {
            mask.push(1);
        }
    }

    finish_typed_column(raw_vals, mask, null_sentinel, base_kind, quoted, real_cal, low, high, level, sc, out)
}

#[allow(clippy::too_many_arguments)]
fn try_encode_typed_slice_mode(
    input: &[u8],
    col: &RawCol,
    null_sentinel: Option<&[u8]>,
    base_kind: u8,
    quoted: bool,
    real_cal: bool,
    level: u8,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) -> bool {
    let rows = col.len();
    let mut raw_vals = Vec::with_capacity(rows);
    let mut mask = if null_sentinel.is_some() {
        Vec::with_capacity(rows)
    } else {
        Vec::new()
    };
    for r in 0..rows {
        let cell = col.cell(input, r);
        if null_sentinel == Some(cell) {
            mask.push(0);
            continue;
        }
        let s = if quoted {
            match cell.strip_prefix(b"\"").and_then(|c| c.strip_suffix(b"\"")) {
                Some(inner) => inner,
                None => return false,
            }
        } else {
            cell
        };
        let Some(v) = parse_clock(s, base_kind, real_cal) else {
            return false;
        };
        raw_vals.push((v, 0));
        if null_sentinel.is_some() {
            mask.push(1);
        }
    }
    finish_typed_column(raw_vals, mask, null_sentinel, base_kind, quoted, real_cal, 0, 0, level, sc, out)
}

#[allow(clippy::too_many_arguments)]
fn finish_typed_column(
    raw_vals: Vec<(i64, u8)>,
    mask: Vec<u8>,
    null_sentinel: Option<&[u8]>,
    base_kind: u8,
    quoted: bool,
    real_cal: bool,
    low: u8,
    high: u8,
    level: u8,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) -> bool {
    if raw_vals.is_empty() {
        return false;
    }
    let mut scaled = Vec::with_capacity(raw_vals.len());
    for (x, sc) in raw_vals {
        if sc > low && x % 10 == 0 {
            return false;
        }
        let v = if sc != high {
            match x.checked_mul(POW10[(high - sc) as usize]) {
                Some(val) => val,
                None => return false,
            }
        } else {
            x
        };
        scaled.push(v);
    }
    let tag = base_kind
        | if quoted { KIND_QUOTED } else { 0 }
        | if real_cal { KIND_REAL_CAL } else { 0 };
    if let Some(sent) = null_sentinel {
        out.push(COL_NULLABLE_TYPED);
        write_varint(out, sent.len() as u64);
        out.extend_from_slice(sent);
        col_entropy::write_block_scratch(out, &mask, false, false, sc);
    } else {
        out.push(COL_TYPED);
    }
    out.push(tag);
    out.push(low);
    out.push(high);
    encode_i64_series_scratch(&scaled, level, sc, out);
    true
}

fn find_dominant_null_sentinel<'a>(input: &'a [u8], col: &RawCol) -> Option<&'a [u8]> {
    let rows = col.len();
    let (mut empty_cnt, mut na_cnt, mut null_cnt) = (0usize, 0usize, 0usize);
    let mut numeric_cnt = 0usize;
    let check = rows.min(256);
    for r in 0..check {
        let cell = col.cell(input, r);
        let c = cell.strip_prefix(b"\"").and_then(|s| s.strip_suffix(b"\"")).unwrap_or(cell);
        if c.is_empty() {
            empty_cnt += 1;
        } else if c == b"NA" {
            na_cnt += 1;
        } else if c == b"null" || c == b"NULL" || c == b"NaN" {
            null_cnt += 1;
        } else if parse_decimal(c).is_some()
            || parse_clock(c, KIND_DATE, false).is_some()
            || parse_clock(c, KIND_SECOND, false).is_some()
            || parse_clock(c, KIND_ISO_SPACE, false).is_some()
            || parse_clock(c, KIND_ISO_T, false).is_some()
        {
            numeric_cnt += 1;
        }
    }
    if numeric_cnt == 0 {
        return None;
    }
    let total_sent = empty_cnt.max(na_cnt).max(null_cnt);
    if total_sent == 0 || numeric_cnt + total_sent < (check * 9) / 10 {
        return None;
    }
    if empty_cnt >= na_cnt && empty_cnt >= null_cnt {
        Some(b"")
    } else if na_cnt >= null_cnt {
        Some(b"NA")
    } else {
        for r in 0..check {
            let c = col.cell(input, r);
            if matches!(c, b"null" | b"NULL" | b"NaN") {
                return Some(c);
            }
        }
        None
    }
}

/// Splits `s` into maximal ASCII-digit vs non-digit segments (`<= 16`).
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

/// Encodes a list of cells with identical digit/non-digit segment structure as independent sub-columns.
/// Returns `true` if `out` received `[nparts, part0, part1, ...]`.
fn try_encode_split_cells(cells: &[&[u8]], level: u8, sc: &mut Scratch, out: &mut Vec<u8>) -> bool {
    let n = cells.len();
    if n < 16 {
        return false;
    }
    let mut parts0: Vec<&[u8]> = Vec::with_capacity(16);
    if !split_digit_runs(cells[0], &mut parts0) {
        return false;
    }
    let nparts = parts0.len();
    let first_is_dig = cells[0][0].is_ascii_digit();
    // Single pure-non-digit segment gains nothing; single pure-digit segment is awesome for dict entries!
    if nparts == 1 && !first_is_dig {
        return false;
    }
    // Fast sample validation avoids allocating part buffers on irregular/float columns.
    let mut segs: Vec<&[u8]> = Vec::with_capacity(nparts);
    for &cell in cells.iter().take(64) {
        if cell.is_empty() || cell[0].is_ascii_digit() != first_is_dig {
            return false;
        }
        if !split_digit_runs(cell, &mut segs) || segs.len() != nparts {
            return false;
        }
    }
    // Concatenate all cells' segments into per-part contiguous buffers.
    let mut part_bufs: Vec<Vec<u8>> = vec![Vec::new(); nparts];
    let mut part_ranges: Vec<Vec<(u32, u32)>> = vec![Vec::with_capacity(n); nparts];
    for &cell in cells {
        if cell.is_empty() || cell[0].is_ascii_digit() != first_is_dig {
            return false;
        }
        if !split_digit_runs(cell, &mut segs) || segs.len() != nparts {
            return false;
        }
        for (pi, &seg) in segs.iter().enumerate() {
            let buf = &mut part_bufs[pi];
            let Ok(s) = u32::try_from(buf.len()) else { return false; };
            let Ok(e) = u32::try_from(buf.len() + seg.len()) else { return false; };
            buf.extend_from_slice(seg);
            part_ranges[pi].push((s, e));
        }
    }
    let mut body = Vec::with_capacity(256);
    body.push(nparts as u8);
    for pi in 0..nparts {
        let pcol = RawCol::Cells { ranges: std::mem::take(&mut part_ranges[pi]) };
        let mut p_enc = Vec::new();
        encode_raw_or_best_inner(&part_bufs[pi], &pcol, level, false, sc, &mut p_enc);
        body.extend_from_slice(&p_enc);
    }
    out.extend_from_slice(&body);
    true
}

fn try_encode_split_col(input: &[u8], col: &RawCol, level: u8, sc: &mut Scratch, out: &mut Vec<u8>) -> bool {
    let rows = col.len();
    if rows < 16 || col.is_const() {
        return false;
    }
    let mut cells = Vec::with_capacity(rows);
    for r in 0..rows {
        cells.push(col.cell(input, r));
    }
    let mut body = Vec::new();
    if !try_encode_split_cells(&cells, level, sc, &mut body) {
        return false;
    }
    out.push(COL_SPLIT);
    out.extend_from_slice(&body);
    true
}

fn try_encode_dict(
    input: &[u8],
    col: &RawCol,
    level: u8,
    allow_split: bool,
    max_cap: usize,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) -> bool {
    let rows = col.len();
    // Single-pass open-addressing FxHash table (no SipHash, no double-hashing rows 0..512).
    let mut cap = 1024usize;
    let mut slots = vec![u32::MAX; cap];
    let mut entries: Vec<&[u8]> = Vec::with_capacity(64);
    let mut entry_hashes: Vec<u64> = Vec::with_capacity(64);
    let mut ids: Vec<u32> = Vec::with_capacity(rows);
    let mut prev_cell: &[u8] = &[];
    let mut prev_id = 0u32;
    let mut have_prev = false;
    let max_entries = max_cap.min(MAX_DICT_ENTRIES.min(rows / 2));
    if max_entries == 0 {
        return false;
    }

    for r in 0..rows {
        let cell = col.cell(input, r);
        let id = if have_prev && cell == prev_cell {
            prev_id
        } else {
            let h = fx_hash_bytes(cell);
            let mask = cap - 1;
            let mut p = (h as usize) & mask;
            let mut found = u32::MAX;
            loop {
                let s = slots[p];
                if s == u32::MAX {
                    break;
                }
                if entry_hashes[s as usize] == h && entries[s as usize] == cell {
                    found = s;
                    break;
                }
                p = (p + 1) & mask;
            }
            if found != u32::MAX {
                found
            } else {
                if entries.len() >= max_entries {
                    return false;
                }
                let new_id = entries.len() as u32;
                entries.push(cell);
                entry_hashes.push(h);
                slots[p] = new_id;
                if (entries.len() + 1) * 10 >= cap * 7 {
                    cap *= 2;
                    let mut nslots = vec![u32::MAX; cap];
                    let nmask = cap - 1;
                    for (ei, &eh) in entry_hashes.iter().enumerate() {
                        let mut np = (eh as usize) & nmask;
                        while nslots[np] != u32::MAX {
                            np = (np + 1) & nmask;
                        }
                        nslots[np] = ei as u32;
                    }
                    slots = nslots;
                }
                new_id
            }
        };
        if r == 511 && entries.len() * 4 > 512 * 3 {
            return false;
        }
        prev_cell = cell;
        prev_id = id;
        have_prev = true;
        ids.push(id);
    }

    let mut dict_blob = Vec::with_capacity(entries.len() * 12);
    write_varint(&mut dict_blob, entries.len() as u64);
    for e in &entries {
        write_varint(&mut dict_blob, e.len() as u64);
        dict_blob.extend_from_slice(e);
    }
    let mut packed_dict = Vec::with_capacity(dict_blob.len() + 8);
    col_entropy::encode_bytes_scratch(&dict_blob, true, false, sc, &mut packed_dict);

    let mut rle_vals = Vec::new();
    let mut rle_runs = Vec::new();
    let mut i = 0usize;
    while i < ids.len() {
        let v = ids[i];
        let mut j = i + 1;
        while j < ids.len() && ids[j] == v {
            j += 1;
        }
        rle_vals.push(v as i64);
        rle_runs.push((j - i - 1) as i64);
        i = j;
    }
    let use_rle = rle_vals.len() * 3 < rows;

    if use_rle {
        // For large RLE dictionaries (e.g. `436171`, `SUB-S1-D_SCOLAIRE135961`), split entries if smaller.
        if allow_split && entries.len() >= 128 {
            let mut split_dict = Vec::new();
            if try_encode_split_cells(&entries, level, sc, &mut split_dict)
                && split_dict.len() + 16 < packed_dict.len()
            {
                out.push(COL_DICT_RLE_SPLIT);
                write_varint(out, entries.len() as u64);
                out.extend_from_slice(&split_dict);
                write_varint(out, rle_vals.len() as u64);
                encode_i64_series_scratch(&rle_vals, level, sc, out);
                encode_i64_series_scratch(&rle_runs, level, sc, out);
                return true;
            }
        }
        out.push(COL_DICT_RLE);
        write_varint(out, dict_blob.len() as u64);
        write_varint(out, packed_dict.len() as u64);
        out.extend_from_slice(&packed_dict);
        write_varint(out, rle_vals.len() as u64);
        encode_i64_series_scratch(&rle_vals, level, sc, out);
        encode_i64_series_scratch(&rle_runs, level, sc, out);
    } else if entries.len() <= 256 {
        out.push(COL_DICT);
        write_varint(out, dict_blob.len() as u64);
        write_varint(out, packed_dict.len() as u64);
        out.extend_from_slice(&packed_dict);
        out.push(0);
        let byte_ids: Vec<u8> = ids.iter().map(|&id| id as u8).collect();
        col_entropy::write_block_scratch(out, &byte_ids, true, level >= 5, sc);
    } else {
        out.push(COL_DICT);
        write_varint(out, dict_blob.len() as u64);
        write_varint(out, packed_dict.len() as u64);
        out.extend_from_slice(&packed_dict);
        out.push(1);
        let i64_ids: Vec<i64> = ids.iter().map(|&id| id as i64).collect();
        encode_i64_series_scratch(&i64_ids, level, sc, out);
    }
    true
}

/// Checks if `col` matches an earlier column `src` identically, via prefix slice (with optional quotes),
/// or on >=80% of rows (EQ_MASK), using a 3-point signature filter to avoid O(C^2 * R) scans.
fn try_encode_relation(
    input: &[u8],
    cols: &[RawCol],
    is_derived_col: &[bool],
    idx: usize,
    level: u8,
    is_fixed: bool,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) -> bool {
    let col = &cols[idx];
    let rows = col.len();
    let mid = rows / 2;
    let q1 = rows / 4;
    let q3 = (rows * 3) / 4;
    let c0 = col.cell(input, 0);
    let c1 = col.cell(input, 1);
    let cq1 = col.cell(input, q1);
    let cm = col.cell(input, mid);
    let cq3 = col.cell(input, q3);
    let c_q = c0.len() >= 2 && c0[0] == b'"' && c0[c0.len() - 1] == b'"';
    let c0_in = if c_q { &c0[1..c0.len() - 1] } else { c0 };
    let start_src = if level <= 3 { idx.saturating_sub(16) } else { 0 };
    for src_idx in start_src..idx {
        let src = &cols[src_idx];
        if src.is_const() || is_derived_col[src_idx] {
            continue;
        }
        let s0 = src.cell(input, 0);
        let s1 = src.cell(input, 1);
        let sq1 = src.cell(input, q1);
        let sm = src.cell(input, mid);
        let sq3 = src.cell(input, q3);
        let hits5 = (c0 == s0) as usize
            + (c1 == s1) as usize
            + (cq1 == sq1) as usize
            + (cm == sm) as usize
            + (cq3 == sq3) as usize;
        let nonempty_hit = (c0 == s0 && !c0.is_empty())
            || (c1 == s1 && !c1.is_empty())
            || (cq1 == sq1 && !cq1.is_empty())
            || (cm == sm && !cm.is_empty())
            || (cq3 == sq3 && !cq3.is_empty());
        let maybe_eq = hits5 >= 4 && nonempty_hit;
        if maybe_eq {
            let sample = rows.min(128);
            let mut eq_sample = 0usize;
            for r in 0..sample {
                if col.cell(input, r) == src.cell(input, r) {
                    eq_sample += 1;
                }
            }
            if eq_sample * 5 >= sample * 4 {
                let mut eq_all = 0usize;
                for r in 0..rows {
                    if col.cell(input, r) == src.cell(input, r) {
                        eq_all += 1;
                    }
                }
                if eq_all == rows {
                    out.push(COL_COPY);
                    out.push(src_idx as u8);
                    return true;
                }
                if eq_all * 5 >= rows * 4 {
                    let mut mask = vec![0u8; rows];
                    let mut diff_ranges = Vec::new();
                    for r in 0..rows {
                        let c = col.cell(input, r);
                        if c != src.cell(input, r) {
                            mask[r] = 1;
                            if let RawCol::Cells { ranges } = col {
                                diff_ranges.push(ranges[r]);
                            } else {
                                return false;
                            }
                        }
                    }
                    let diff_col = RawCol::Cells { ranges: diff_ranges };
                    let mut eq_enc = Vec::new();
                    eq_enc.push(COL_EQ_MASK);
                    eq_enc.push(src_idx as u8);
                    col_entropy::write_block_scratch(&mut eq_enc, &mask, false, false, sc);
                    encode_raw_or_best_inner(input, &diff_col, level, false, sc, &mut eq_enc);
                    if level >= 5 && eq_enc.len() > 256 {
                        let mut direct = Vec::new();
                        encode_raw_or_best_inner(input, col, level, false, sc, &mut direct);
                        if direct.len() < eq_enc.len() {
                            out.extend_from_slice(&direct);
                            return true;
                        }
                    }
                    out.extend_from_slice(&eq_enc);
                    return true;
                }
            }
        }
        // Check prefix copy (e.g. `rain-*.csv` date == prefix of dateTime).
        let s_q = s0.len() >= 2 && s0[0] == b'"' && s0[s0.len() - 1] == b'"';
        let s0_in = if s_q { &s0[1..s0.len() - 1] } else { s0 };
        if !c0_in.is_empty() && c0_in.len() < s0_in.len() && s0_in.starts_with(c0_in) {
            let pref_len = c0_in.len();
            let mut ok = true;
            for r in 1..rows {
                let c = col.cell(input, r);
                let s = src.cell(input, r);
                let cin = if c_q {
                    match c.strip_prefix(b"\"").and_then(|v| v.strip_suffix(b"\"")) {
                        Some(v) => v,
                        None => { ok = false; break; }
                    }
                } else {
                    c
                };
                let sin = if s_q {
                    match s.strip_prefix(b"\"").and_then(|v| v.strip_suffix(b"\"")) {
                        Some(v) => v,
                        None => { ok = false; break; }
                    }
                } else {
                    s
                };
                if cin.len() != pref_len || sin.len() <= pref_len || &sin[..pref_len] != cin {
                    ok = false;
                    break;
                }
            }
            if ok {
                out.push(COL_PREFIX);
                out.push(src_idx as u8);
                let pflags = u8::from(c_q) | (u8::from(s_q) << 1);
                out.push(pflags);
                write_varint(out, pref_len as u64);
                return true;
            }
        }
        // Check deterministic / near-deterministic dictionary mapping from `src` (e.g. bilingual labels).
        if !is_fixed && rows >= 64 && c0 != s0 {
            let sample = rows.min(256);
            let mut smap: HashMap<&[u8], &[u8]> = HashMap::new();
            let mut hits = 0usize;
            let mut ok_card = true;
            for r in 0..sample {
                let k = src.cell(input, r);
                let v = col.cell(input, r);
                if let Some(&pred) = smap.get(k) {
                    if pred == v {
                        hits += 1;
                    }
                } else {
                    if smap.len() >= 256 {
                        ok_card = false;
                        break;
                    }
                    smap.insert(k, v);
                    hits += 1;
                }
            }
            if ok_card && smap.len() >= 2 && smap.len() * 4 <= sample && hits * 100 >= sample * 98 {
                let mut full_map: HashMap<&[u8], &[u8]> = HashMap::new();
                let mut map_keys: Vec<&[u8]> = Vec::new();
                let mut map_vals: Vec<&[u8]> = Vec::new();
                let mut exc_mask = vec![0u8; rows];
                let mut exc_ranges: Vec<(u32, u32)> = Vec::new();
                let mut total_hits = 0usize;
                let mut valid = true;
                for r in 0..rows {
                    let k = src.cell(input, r);
                    let v = col.cell(input, r);
                    if let Some(&pred) = full_map.get(k) {
                        if pred == v {
                            total_hits += 1;
                            continue;
                        }
                    } else if full_map.len() < 256 {
                        full_map.insert(k, v);
                        map_keys.push(k);
                        map_vals.push(v);
                        total_hits += 1;
                        continue;
                    }
                    exc_mask[r] = 1;
                    if let RawCol::Cells { ranges } = col {
                        exc_ranges.push(ranges[r]);
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid && total_hits * 100 >= rows * 98 {
                    let mut map_blob = Vec::with_capacity(map_keys.len() * 24);
                    write_varint(&mut map_blob, map_keys.len() as u64);
                    for (k, v) in map_keys.iter().zip(map_vals.iter()) {
                        write_varint(&mut map_blob, k.len() as u64);
                        map_blob.extend_from_slice(k);
                        write_varint(&mut map_blob, v.len() as u64);
                        map_blob.extend_from_slice(v);
                    }
                    let mut packed_map = Vec::with_capacity(map_blob.len() + 8);
                    col_entropy::encode_bytes_scratch(&map_blob, true, false, sc, &mut packed_map);
                    let mut map_enc = Vec::with_capacity(packed_map.len() + 64);
                    map_enc.push(COL_MAP);
                    map_enc.push(src_idx as u8);
                    write_varint(&mut map_enc, map_blob.len() as u64);
                    write_varint(&mut map_enc, packed_map.len() as u64);
                    map_enc.extend_from_slice(&packed_map);
                    col_entropy::write_block_scratch(&mut map_enc, &exc_mask, false, false, sc);
                    if !exc_ranges.is_empty() {
                        let exc_col = RawCol::Cells { ranges: exc_ranges };
                        encode_raw_or_best_inner(input, &exc_col, level, false, sc, &mut map_enc);
                    }
                    let mut direct = Vec::new();
                    encode_raw_or_best_inner(input, col, level, false, sc, &mut direct);
                    if map_enc.len() < direct.len() {
                        out.extend_from_slice(&map_enc);
                    } else {
                        out.extend_from_slice(&direct);
                    }
                    return true;
                }
            }
        }
    }
    false
}

fn encode_raw_or_best(input: &[u8], col: &RawCol, level: u8, sc: &mut Scratch, out: &mut Vec<u8>) {
    encode_raw_or_best_inner(input, col, level, true, sc, out);
}

fn encode_raw_or_best_inner(
    input: &[u8],
    col: &RawCol,
    level: u8,
    allow_split: bool,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) {
    let rows = col.len();
    if col.is_const() {
        let f = col.cell(input, 0);
        out.push(COL_CONST);
        write_varint(out, f.len() as u64);
        out.extend_from_slice(f);
        return;
    }
    let mut best = Vec::new();
    let mut typed = Vec::new();
    if try_encode_typed_slice(input, col, None, level, sc, &mut typed) {
        best = typed;
    } else if let Some(sent) = find_dominant_null_sentinel(input, col) {
        let mut nt = Vec::new();
        if try_encode_typed_slice(input, col, Some(sent), level, sc, &mut nt) {
            best = nt;
        }
    }

    if best.is_empty() || (level >= 5 && best.len() > 256) || best.len() * 2 >= rows {
        // When typed encoding already succeeded at fast levels, only retry low-cardinality dicts
        // (<= 256 entries, 1-byte IDs): avoids wasted FxHash/i64-ID work on float/ID columns.
        let max_cap = if level <= 3 && !best.is_empty() { 256 } else { MAX_DICT_ENTRIES };
        let mut dict = Vec::new();
        if try_encode_dict(input, col, level, allow_split, max_cap, sc, &mut dict) && (best.is_empty() || dict.len() < best.len()) {
            best = dict;
        }
    }
    if allow_split && best.is_empty() {
        let mut split = Vec::new();
        if try_encode_split_col(input, col, level, sc, &mut split) {
            best = split;
        }
    }
    if !best.is_empty() {
        if allow_split && level >= 5 && best.len() > 1024 {
            let mut split = Vec::new();
            if try_encode_split_col(input, col, level, sc, &mut split) && split.len() < best.len() {
                out.extend_from_slice(&split);
                return;
            }
        }
        out.extend_from_slice(&best);
        return;
    }

    let mut raw_buf = Vec::with_capacity(rows * 8);
    for r in 0..rows {
        let cell = col.cell(input, r);
        raw_buf.extend_from_slice(cell);
        raw_buf.push(b'\n');
    }
    let mut packed = Vec::with_capacity(raw_buf.len() + 8);
    col_entropy::encode_bytes_scratch(&raw_buf, true, level >= 5, sc, &mut packed);
    out.push(COL_RAW);
    write_varint(out, raw_buf.len() as u64);
    write_varint(out, packed.len() as u64);
    out.extend_from_slice(&packed);
}

fn parse_table_general(input: &[u8], quoted_csv: bool) -> Option<(u8, u8, &[u8], Vec<RawCol>, Vec<usize>)> {
    let first_nl = input.iter().position(|&b| b == b'\n')?;
    let header_end = first_nl + 1;
    let first = &input[..header_end];
    let has_trailing_nl = input.ends_with(b"\n");
    let data_end = if has_trailing_nl {
        input.len() - 1
    } else {
        input.len()
    };
    let cr = input[first_nl.saturating_sub(1)] == b'\r';

    let hdr_trimmed = if cr {
        &first[..first_nl - 1]
    } else {
        &first[..first_nl]
    };
    let commas = hdr_trimmed.iter().filter(|&&b| b == b',').count();
    let tabs = hdr_trimmed.iter().filter(|&&b| b == b'\t').count();
    let (sep, fixed_widths) = if commas >= 1 || tabs >= 1 {
        let s = if commas >= tabs { b',' } else { b'\t' };
        if quoted_csv && s != b',' {
            return None;
        }
        (s, Vec::new())
    } else {
        if quoted_csv {
            return None;
        }
        let widths = detect_fixed_width(hdr_trimmed)?;
        (b' ', widths)
    };
    let is_fixed = !fixed_widths.is_empty();

    let mut cols: Vec<RawCol> = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(MAX_COLUMNS);

    let mut row_idx = 0usize;
    let mut offset = header_end;
    while offset <= data_end {
        let rel_nl = find_byte_fast(&input[offset..data_end], b'\n')
            .unwrap_or(data_end - offset);
        let raw_line_end = offset + rel_nl;
        let line_end = if cr && (raw_line_end < data_end || has_trailing_nl) {
            if raw_line_end == offset || input[raw_line_end - 1] != b'\r' {
                return None;
            }
            raw_line_end - 1
        } else {
            raw_line_end
        };
        let line = &input[offset..line_end];
        if row_idx >= MAX_ROWS {
            return None;
        }
        if is_fixed {
            ranges.clear();
            let mut p = 0usize;
            for (ci, &w) in fixed_widths.iter().enumerate() {
                if p + w > line.len() {
                    return None;
                }
                ranges.push((offset + p, offset + p + w));
                p += w;
                if ci + 1 < fixed_widths.len() {
                    if line.get(p) != Some(&b' ') {
                        return None;
                    }
                    p += 1;
                }
            }
            if p != line.len() {
                return None;
            }
        } else if !split_csv_ranges(line, offset, sep, quoted_csv, &mut ranges) {
            return None;
        }
        if row_idx == 0 {
            if ranges.len() < 2 || ranges.len() > MAX_COLUMNS {
                return None;
            }
            cols = Vec::with_capacity(ranges.len());
            for &(s, e) in &ranges {
                cols.push(RawCol::new(s, e)?);
            }
        } else {
            if ranges.len() != cols.len() || (row_idx + 1) * cols.len() > MAX_CELLS {
                return None;
            }
            for (c, &(s, e)) in cols.iter_mut().zip(ranges.iter()) {
                if !c.push(input, s, e) {
                    return None;
                }
            }
        }
        row_idx += 1;
        if raw_line_end == data_end {
            break;
        }
        offset = raw_line_end + 1;
    }
    if row_idx < MIN_ROWS || cols.len() < 2 {
        return None;
    }

    if is_fixed {
        for c in &mut cols {
            c.trim_leading_spaces(input);
        }
    }

    let flags = u8::from(cr)
        | (u8::from(has_trailing_nl) * FLAG_TRAILING_NL)
        | (u8::from(is_fixed) * FLAG_FIXED_WIDTH);
    Some((flags, sep, first, cols, fixed_widths))
}

/// Compresses a CSV/TSV/fixed-width table. Returns `None` if unsupported or not smaller than input.
pub fn compress(input: &[u8], level: u8) -> Option<Vec<u8>> {
    if input.len() < 256 || find_byte_fast(input, 0).is_some() {
        return None;
    }
    let first_nl = find_byte_fast(input, b'\n')?;
    let header_end = first_nl + 1;
    let has_trailing_nl = input.ends_with(b"\n");
    let cr = first_nl > 0 && input[first_nl - 1] == b'\r';
    let first = &input[..header_end];
    let sep = if first.contains(&b',') {
        b','
    } else if first.contains(&b'\t') {
        b'\t'
    } else {
        b' '
    };
    if matches!(sep, b',' | b'\t') {
        if let Some(fast) = try_encode_fast_series(first, &input[header_end..], sep, cr, has_trailing_nl, level) {
            return (fast.len() < input.len()).then_some(fast);
        }
        if let Some(fast) = try_encode_affix_series(first, &input[header_end..], sep, cr, has_trailing_nl, level) {
            return (fast.len() < input.len()).then_some(fast);
        }
    }

    let (flags, sep, first, cols, fixed_widths) = parse_table_general(input, false).or_else(|| {
        if input.contains(&b'"') {
            parse_table_general(input, true)
        } else {
            None
        }
    })?;

    let rows = cols[0].len();
    // Skip expensive columnar encoding on tiny wide/prose tables at fast levels (yield to LzFast).
    if level <= 3 && rows < 128 && input.len() < 64 * 1024 && input.len() > rows * 256 {
        return None;
    }
    let mut out = Vec::with_capacity(input.len() / 8 + 64);
    out.push(flags);
    out.push(sep);
    write_varint(&mut out, first.len() as u64);
    out.extend_from_slice(first);
    write_varint(&mut out, rows as u64);
    out.push(cols.len() as u8);
    if flags & FLAG_FIXED_WIDTH != 0 {
        for &w in &fixed_widths {
            write_varint(&mut out, w as u64);
        }
    }

    let mut sc = Scratch::new();
    let mut is_derived_col = vec![false; cols.len()];
    let mut raw_cols = 0usize;
    for idx in 0..cols.len() {
        let before = out.len();
        if cols[idx].is_const() {
            let f = cols[idx].cell(input, 0);
            out.push(COL_CONST);
            write_varint(&mut out, f.len() as u64);
            out.extend_from_slice(f);
            continue;
        }
        if !try_encode_relation(
            input,
            &cols,
            &is_derived_col,
            idx,
            level,
            flags & FLAG_FIXED_WIDTH != 0,
            &mut sc,
            &mut out,
        ) {
            encode_raw_or_best(input, &cols[idx], level, &mut sc, &mut out);
        }
        if out.get(before) == Some(&COL_RAW) {
            raw_cols += 1;
        }
        if matches!(
            out.get(before),
            Some(&(COL_MAP | COL_EQ_MASK | COL_COPY | COL_PREFIX))
        ) {
            is_derived_col[idx] = true;
        }
    }

    // Yield tiny/prose-heavy CSVs to BwtCm (L7+) or LzFast (L3) when columnar overhead loses.
    if level >= 7
        && ((rows < 1000 && raw_cols * 2 >= cols.len())
            || (rows < 512 && input.len() < 64 * 1024 && out.len() * 10 >= input.len() * 3)
            || (rows < 2000 && out.len() * 4 >= input.len()))
    {
        return None;
    }
    if level <= 3
        && input.len() < 64 * 1024
        && (out.len() * 10 >= input.len() * 7 || (rows < 256 && out.len() * 10 >= input.len() * 3))
    {
        return None;
    }

    (out.len() < input.len()).then_some(out)
}

#[derive(Clone)]
pub(crate) enum DecodedCol {
    Const(Vec<u8>),
    Copy(usize),
    Prefix {
        src: usize,
        c_quoted: bool,
        s_quoted: bool,
        len: usize,
    },
    EqMask {
        src: usize,
        mask: Vec<u8>,
        diff: Box<DecodedCol>,
        diff_pos: usize,
    },
    TypedArith {
        tag: u8,
        start: i64,
        step: i64,
    },
    Typed {
        tag: u8,
        low: u8,
        high: u8,
        values: Vec<i64>,
    },
    Binary01(Vec<u8>),
    NullableTyped {
        sentinel: Vec<u8>,
        mask: Vec<u8>,
        tag: u8,
        low: u8,
        high: u8,
        values: Vec<i64>,
        val_pos: usize,
    },
    Dict {
        dict_bytes: Vec<u8>,
        offsets: Vec<(u32, u32)>,
        ids: Vec<u32>,
    },
    Raw {
        data: Vec<u8>,
        pos: usize,
    },
    Split {
        parts: Vec<DecodedCol>,
    },
    Map {
        src: usize,
        table: HashMap<Vec<u8>, Vec<u8>>,
        exc_mask: Vec<u8>,
        exc_col: Option<Box<DecodedCol>>,
        exc_pos: usize,
    },
}

fn decode_column(
    data: &[u8],
    pos: &mut usize,
    rows: usize,
    col_count: usize,
    expected_len: usize,
    allow_eq_mask: bool,
) -> Result<DecodedCol, String> {
    let kind = *data.get(*pos).ok_or_else(|| "truncated col tag".to_string())?;
    *pos += 1;
    match kind {
        COL_CONST => {
            let len = usize::try_from(read_varint(data, pos)?).map_err(|_| "const len overflow".to_string())?;
            let end = pos.checked_add(len).ok_or_else(|| "const len overflow".to_string())?;
            let bytes = data.get(*pos..end).ok_or_else(|| "truncated const cell".to_string())?.to_vec();
            *pos = end;
            Ok(DecodedCol::Const(bytes))
        }
        COL_COPY => {
            let src = *data.get(*pos).ok_or_else(|| "truncated copy src".to_string())? as usize;
            *pos += 1;
            if src >= col_count {
                return Err("invalid copy src".to_string());
            }
            Ok(DecodedCol::Copy(src))
        }
        COL_PREFIX => {
            let end = pos.checked_add(2).ok_or_else(|| "prefix header overflow".to_string())?;
            let meta = data.get(*pos..end).ok_or_else(|| "truncated prefix header".to_string())?;
            let (src, pflags) = (meta[0] as usize, meta[1]);
            *pos = end;
            let len = usize::try_from(read_varint(data, pos)?).map_err(|_| "prefix len overflow".to_string())?;
            if src >= col_count {
                return Err("invalid prefix src".to_string());
            }
            Ok(DecodedCol::Prefix {
                src,
                c_quoted: pflags & 1 != 0,
                s_quoted: pflags & 2 != 0,
                len,
            })
        }
        COL_EQ_MASK => {
            if !allow_eq_mask {
                return Err("nested eq_mask rejected".to_string());
            }
            let src = *data.get(*pos).ok_or_else(|| "truncated eq src".to_string())? as usize;
            *pos += 1;
            if src >= col_count {
                return Err("invalid eq src".to_string());
            }
            let mask = col_entropy::read_block(data, pos, rows)?;
            let diffs = mask.iter().filter(|&&b| b != 0).count();
            if mask.iter().any(|&b| b > 1) {
                return Err("invalid eq mask byte".to_string());
            }
            let diff = decode_column(data, pos, diffs, col_count, expected_len, false)?;
            Ok(DecodedCol::EqMask {
                src,
                mask,
                diff: Box::new(diff),
                diff_pos: 0,
            })
        }
        COL_TYPED => {
            let end = pos.checked_add(3).ok_or_else(|| "typed meta overflow".to_string())?;
            let meta = data.get(*pos..end).ok_or_else(|| "truncated typed meta".to_string())?;
            *pos = end;
            let (tag, low, high) = (meta[0], meta[1], meta[2]);
            let base = tag & 0x3F;
            if !(KIND_NUMBER..=KIND_ISO_SPACE).contains(&base) || low > high || high > 9 {
                return Err("invalid typed column header".to_string());
            }
            if tag == KIND_NUMBER && low == 0 && high == 0 {
                if let Some(flags) = col_entropy::try_decode_i64_binary01(data, pos, rows)? {
                    return Ok(DecodedCol::Binary01(flags));
                }
            }
            match decode_i64_series_compact(data, pos, rows)? {
                IntSeries::Arith { start, step } if low == 0 && high == 0 => {
                    Ok(DecodedCol::TypedArith { tag, start, step })
                }
                IntSeries::Const(v) if low == 0 && high == 0 => Ok(DecodedCol::TypedArith {
                    tag,
                    start: v,
                    step: 0,
                }),
                IntSeries::Const(v) => Ok(DecodedCol::Typed {
                    tag,
                    low,
                    high,
                    values: vec![v; rows],
                }),
                IntSeries::Arith { start, step } => {
                    let mut values = Vec::with_capacity(rows);
                    let mut cur = start;
                    for _ in 0..rows {
                        values.push(cur);
                        cur = cur.wrapping_add(step);
                    }
                    Ok(DecodedCol::Typed { tag, low, high, values })
                }
                IntSeries::Values(values) => Ok(DecodedCol::Typed { tag, low, high, values }),
            }
        }
        COL_NULLABLE_TYPED => {
            let slen = usize::try_from(read_varint(data, pos)?).map_err(|_| "sentinel overflow".to_string())?;
            let send = pos.checked_add(slen).ok_or_else(|| "sentinel overflow".to_string())?;
            let sentinel = data.get(*pos..send).ok_or_else(|| "truncated sentinel".to_string())?.to_vec();
            *pos = send;
            let mask = col_entropy::read_block(data, pos, rows)?;
            if mask.iter().any(|&b| b > 1) {
                return Err("invalid null mask byte".to_string());
            }
            let non_null = mask.iter().filter(|&&b| b == 1).count();
            let end = pos.checked_add(3).ok_or_else(|| "ntyped meta overflow".to_string())?;
            let meta = data.get(*pos..end).ok_or_else(|| "truncated ntyped meta".to_string())?;
            *pos = end;
            let (tag, low, high) = (meta[0], meta[1], meta[2]);
            let base = tag & 0x3F;
            if !(KIND_NUMBER..=KIND_ISO_SPACE).contains(&base) || low > high || high > 9 {
                return Err("invalid nullable typed header".to_string());
            }
            let values = decode_i64_series(data, pos, non_null)?;
            Ok(DecodedCol::NullableTyped {
                sentinel,
                mask,
                tag,
                low,
                high,
                values,
                val_pos: 0,
            })
        }
        COL_DICT | COL_DICT_RLE => {
            let raw_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "dict raw overflow".to_string())?;
            let max_raw = expected_len.saturating_mul(2).saturating_add(4096).min(u32::MAX as usize);
            if raw_len > max_raw {
                return Err("dict raw exceeds bound".to_string());
            }
            let packed_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "dict packed overflow".to_string())?;
            let end = pos.checked_add(packed_len).ok_or_else(|| "dict len overflow".to_string())?;
            let packed = data.get(*pos..end).ok_or_else(|| "truncated dict blob".to_string())?;
            *pos = end;
            let dict_bytes = decode_blob(packed, raw_len)?;

            let mut dpos = 0usize;
            let count = usize::try_from(read_varint(&dict_bytes, &mut dpos)?)
                .map_err(|_| "dict count overflow".to_string())?;
            if count == 0 || count > MAX_DICT_ENTRIES {
                return Err("invalid dict entry count".to_string());
            }
            let mut offsets = Vec::with_capacity(count);
            for _ in 0..count {
                let l = usize::try_from(read_varint(&dict_bytes, &mut dpos)?)
                    .map_err(|_| "dict entry len overflow".to_string())?;
                let eend = dpos.checked_add(l).ok_or_else(|| "dict entry overflow".to_string())?;
                if eend > dict_bytes.len() {
                    return Err("truncated dict entry".to_string());
                }
                offsets.push((dpos as u32, eend as u32));
                dpos = eend;
            }
            if dpos != dict_bytes.len() {
                return Err("trailing bytes in dict blob".to_string());
            }

            let ids = if kind == COL_DICT_RLE {
                let nruns = usize::try_from(read_varint(data, pos)?).map_err(|_| "rle runs overflow".to_string())?;
                if nruns > rows {
                    return Err("dict rle runs exceed rows".to_string());
                }
                let rvals = decode_i64_series(data, pos, nruns)?;
                let rruns = decode_i64_series(data, pos, nruns)?;
                let mut expanded = Vec::with_capacity(rows);
                for (v, run_m1) in rvals.into_iter().zip(rruns.into_iter()) {
                    if v < 0 || v as usize >= count || run_m1 < 0 {
                        return Err("invalid dict rle entry".to_string());
                    }
                    let run = (run_m1 as usize).checked_add(1).ok_or_else(|| "dict rle overflow".to_string())?;
                    if run > rows.saturating_sub(expanded.len()) {
                        return Err("dict rle overruns rows".to_string());
                    }
                    expanded.resize(expanded.len() + run, v as u32);
                }
                if expanded.len() != rows {
                    return Err("dict rle row count mismatch".to_string());
                }
                expanded
            } else {
                let id_mode = *data.get(*pos).ok_or_else(|| "truncated id mode".to_string())?;
                *pos += 1;
                match id_mode {
                    0 => {
                        let b = col_entropy::read_block(data, pos, rows)?;
                        if b.iter().any(|&v| v as usize >= count) {
                            return Err("dict byte id out of range".to_string());
                        }
                        b.into_iter().map(|v| v as u32).collect()
                    }
                    1 => {
                        let v = decode_i64_series(data, pos, rows)?;
                        let mut out_ids = Vec::with_capacity(rows);
                        for id in v {
                            if id < 0 || id as usize >= count {
                                return Err("dict id out of range".to_string());
                            }
                            out_ids.push(id as u32);
                        }
                        out_ids
                    }
                    _ => return Err("unknown dict id mode".to_string()),
                }
            };
            Ok(DecodedCol::Dict {
                dict_bytes,
                offsets,
                ids,
            })
        }
        COL_DICT_RLE_SPLIT => {
            if !allow_eq_mask {
                return Err("nested split dict rejected".to_string());
            }
            let count = usize::try_from(read_varint(data, pos)?).map_err(|_| "split dict count overflow".to_string())?;
            if count == 0 || count > MAX_DICT_ENTRIES || count > rows {
                return Err("invalid split dict count".to_string());
            }
            let nparts = *data.get(*pos).ok_or_else(|| "truncated split dict nparts".to_string())? as usize;
            *pos += 1;
            if !(1..=16).contains(&nparts) {
                return Err("invalid split dict nparts".to_string());
            }
            let mut parts = Vec::with_capacity(nparts);
            for _ in 0..nparts {
                parts.push(decode_column(data, pos, count, 0, expected_len, false)?);
            }
            let max_dict = expected_len.saturating_mul(2).saturating_add(4096).min(u32::MAX as usize);
            let mut dict_bytes = Vec::with_capacity(count * 8);
            let mut offsets = Vec::with_capacity(count);
            let mut day_cache = (-1i64, false, [0u8; 10]);
            for r in 0..count {
                let s = dict_bytes.len();
                for pi in 0..nparts {
                    emit_col_cell(&mut parts, pi, r, &mut dict_bytes, max_dict, &mut day_cache)?;
                }
                let e = dict_bytes.len();
                offsets.push((s as u32, e as u32));
            }
            let nruns = usize::try_from(read_varint(data, pos)?).map_err(|_| "rle runs overflow".to_string())?;
            if nruns > rows {
                return Err("split dict rle runs exceed rows".to_string());
            }
            let rvals = decode_i64_series(data, pos, nruns)?;
            let rruns = decode_i64_series(data, pos, nruns)?;
            let mut expanded = Vec::with_capacity(rows);
            for (v, run_m1) in rvals.into_iter().zip(rruns.into_iter()) {
                if v < 0 || v as usize >= count || run_m1 < 0 {
                    return Err("invalid split dict rle entry".to_string());
                }
                let run = (run_m1 as usize).checked_add(1).ok_or_else(|| "dict rle overflow".to_string())?;
                if run > rows.saturating_sub(expanded.len()) {
                    return Err("split dict rle overruns rows".to_string());
                }
                expanded.resize(expanded.len() + run, v as u32);
            }
            if expanded.len() != rows {
                return Err("split dict rle row count mismatch".to_string());
            }
            Ok(DecodedCol::Dict {
                dict_bytes,
                offsets,
                ids: expanded,
            })
        }
        COL_SPLIT => {
            if !allow_eq_mask {
                return Err("nested split rejected".to_string());
            }
            let nparts = *data.get(*pos).ok_or_else(|| "truncated split nparts".to_string())? as usize;
            *pos += 1;
            if !(1..=16).contains(&nparts) {
                return Err("invalid split nparts".to_string());
            }
            let mut parts = Vec::with_capacity(nparts);
            for _ in 0..nparts {
                parts.push(decode_column(data, pos, rows, 0, expected_len, false)?);
            }
            Ok(DecodedCol::Split { parts })
        }
        COL_MAP => {
            if !allow_eq_mask {
                return Err("nested map rejected".to_string());
            }
            let src = *data.get(*pos).ok_or_else(|| "truncated map src".to_string())? as usize;
            *pos += 1;
            if src >= col_count {
                return Err("invalid map src".to_string());
            }
            let raw_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "map raw overflow".to_string())?;
            let max_raw = expected_len.saturating_mul(2).saturating_add(4096).min(u32::MAX as usize);
            if raw_len > max_raw {
                return Err("map raw exceeds bound".to_string());
            }
            let packed_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "map packed overflow".to_string())?;
            let end = pos.checked_add(packed_len).ok_or_else(|| "map packed overflow".to_string())?;
            let packed = data.get(*pos..end).ok_or_else(|| "truncated map blob".to_string())?;
            *pos = end;
            let map_bytes = decode_blob(packed, raw_len)?;
            let mut mp = 0usize;
            let count = usize::try_from(read_varint(&map_bytes, &mut mp)?).map_err(|_| "map count overflow".to_string())?;
            if count == 0 || count > 256 {
                return Err("invalid map count".to_string());
            }
            let mut table = HashMap::with_capacity(count);
            for _ in 0..count {
                let kl = usize::try_from(read_varint(&map_bytes, &mut mp)?).map_err(|_| "map key overflow".to_string())?;
                let ke = mp.checked_add(kl).ok_or_else(|| "map key overflow".to_string())?;
                let k = map_bytes.get(mp..ke).ok_or_else(|| "truncated map key".to_string())?.to_vec();
                mp = ke;
                let vl = usize::try_from(read_varint(&map_bytes, &mut mp)?).map_err(|_| "map val overflow".to_string())?;
                let ve = mp.checked_add(vl).ok_or_else(|| "map val overflow".to_string())?;
                let v = map_bytes.get(mp..ve).ok_or_else(|| "truncated map val".to_string())?.to_vec();
                mp = ve;
                table.insert(k, v);
            }
            if mp != map_bytes.len() {
                return Err("trailing bytes in map blob".to_string());
            }
            let exc_mask = col_entropy::read_block(data, pos, rows)?;
            if exc_mask.iter().any(|&b| b > 1) {
                return Err("invalid map exc mask".to_string());
            }
            let n_exc = exc_mask.iter().filter(|&&b| b == 1).count();
            let exc_col = if n_exc > 0 {
                Some(Box::new(decode_column(data, pos, n_exc, 0, expected_len, false)?))
            } else {
                None
            };
            Ok(DecodedCol::Map {
                src,
                table,
                exc_mask,
                exc_col,
                exc_pos: 0,
            })
        }
        COL_RAW => {
            let raw_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "raw len overflow".to_string())?;
            let max_raw = expected_len.saturating_mul(2).saturating_add(4096).min(u32::MAX as usize);
            if raw_len > max_raw {
                return Err("raw col exceeds bound".to_string());
            }
            let packed_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "packed raw overflow".to_string())?;
            let end = pos.checked_add(packed_len).ok_or_else(|| "packed raw overflow".to_string())?;
            let packed = data.get(*pos..end).ok_or_else(|| "truncated raw col".to_string())?;
            *pos = end;
            let raw = decode_blob(packed, raw_len)?;
            Ok(DecodedCol::Raw { data: raw, pos: 0 })
        }
        _ => Err("unknown table_v2 column tag".to_string()),
    }
}

#[inline]
fn format_typed_val(
    out: &mut Vec<u8>,
    x: i64,
    tag: u8,
    low: u8,
    high: u8,
    day_cache: &mut (i64, bool, [u8; 10]),
) -> Result<(), String> {
    let base = tag & 0x3F;
    let quoted = tag & KIND_QUOTED != 0;
    let real_cal = tag & KIND_REAL_CAL != 0;
    if quoted {
        out.push(b'"');
    }
    match base {
        KIND_NUMBER => write_decimal_fast(out, x, low, high),
        KIND_SECOND => {
            if !(0..360_000).contains(&x) {
                return Err("second clock out of range".to_string());
            }
            write_time(out, x);
        }
        KIND_DATE | KIND_MINUTE | KIND_ISO_T | KIND_ISO_SPACE => {
            let day = match base {
                KIND_DATE => x,
                KIND_MINUTE => x.div_euclid(1440),
                _ => x.div_euclid(86400),
            };
            if x < 0 || day >= 10_000 * 372 {
                return Err("calendar day out of range".to_string());
            }
            if day_cache.0 != day || day_cache.1 != real_cal {
                *day_cache = (day, real_cal, format_day(day, real_cal));
            }
            out.extend_from_slice(&day_cache.2);
            if base == KIND_MINUTE {
                out.push(b' ');
                out.extend_from_slice(&MINUTES[(x % 1440) as usize]);
            } else if base == KIND_ISO_T || base == KIND_ISO_SPACE {
                out.push(if base == KIND_ISO_T { b'T' } else { b' ' });
                write_time(out, x % 86400);
            }
        }
        _ => return Err("invalid typed base kind".to_string()),
    }
    if quoted {
        out.push(b'"');
    }
    Ok(())
}

fn emit_col_cell(
    cols: &mut [DecodedCol],
    cidx: usize,
    row: usize,
    out: &mut Vec<u8>,
    expected_len: usize,
    day_cache: &mut (i64, bool, [u8; 10]),
) -> Result<(), String> {
    let start = out.len();
    match &cols[cidx] {
        DecodedCol::Const(b) => {
            if b.len() > expected_len.saturating_sub(start) {
                return Err("table output overrun".to_string());
            }
            out.extend_from_slice(b);
            return Ok(());
        }
        DecodedCol::Copy(src) => {
            let s = *src;
            if s >= cidx {
                return Err("invalid forward copy".to_string());
            }
            return emit_col_cell(cols, s, row, out, expected_len, day_cache);
        }
        DecodedCol::Prefix {
            src,
            c_quoted,
            s_quoted,
            len,
        } => {
            let (s, cq, sq, plen) = (*src, *c_quoted, *s_quoted, *len);
            if s >= cidx {
                return Err("invalid forward prefix".to_string());
            }
            let mut tmp = Vec::with_capacity(plen + 32);
            emit_col_cell(cols, s, row, &mut tmp, expected_len, day_cache)?;
            let inner = if sq {
                tmp.strip_prefix(b"\"").and_then(|v| v.strip_suffix(b"\"")).ok_or_else(|| "missing src quote".to_string())?
            } else {
                tmp.as_slice()
            };
            let slice = inner.get(..plen).ok_or_else(|| "prefix exceeds src".to_string())?;
            let need = slice.len() + usize::from(cq) * 2;
            if need > expected_len.saturating_sub(start) {
                return Err("table prefix overrun".to_string());
            }
            if cq {
                out.push(b'"');
            }
            out.extend_from_slice(slice);
            if cq {
                out.push(b'"');
            }
            return Ok(());
        }
        DecodedCol::TypedArith { tag, start, step } => {
            let x = start.wrapping_add((row as i64).wrapping_mul(*step));
            format_typed_val(out, x, *tag, 0, 0, day_cache)?;
            if out.len() > expected_len {
                return Err("table typed overrun".to_string());
            }
            return Ok(());
        }
        DecodedCol::Binary01(flags) => {
            let b = *flags.get(row).ok_or_else(|| "binary01 row OOB".to_string())?;
            if out.len() >= expected_len {
                return Err("table binary01 overrun".to_string());
            }
            out.push(b);
            return Ok(());
        }
        DecodedCol::Typed {
            tag,
            low,
            high,
            values,
        } => {
            let x = *values.get(row).ok_or_else(|| "typed row OOB".to_string())?;
            format_typed_val(out, x, *tag, *low, *high, day_cache)?;
            if out.len() > expected_len {
                return Err("table typed overrun".to_string());
            }
            return Ok(());
        }
        DecodedCol::Dict {
            dict_bytes,
            offsets,
            ids,
        } => {
            let id = *ids.get(row).ok_or_else(|| "dict row OOB".to_string())? as usize;
            let (a, b) = *offsets.get(id).ok_or_else(|| "dict offset OOB".to_string())?;
            let slice = &dict_bytes[a as usize..b as usize];
            if slice.len() > expected_len.saturating_sub(start) {
                return Err("table dict overrun".to_string());
            }
            out.extend_from_slice(slice);
            return Ok(());
        }
        _ => {}
    }
    let col = &mut cols[cidx];
    match col {
        DecodedCol::NullableTyped {
            sentinel,
            mask,
            tag,
            low,
            high,
            values,
            val_pos,
        } => {
            let m = *mask.get(row).ok_or_else(|| "null mask OOB".to_string())?;
            if m == 0 {
                if sentinel.len() > expected_len.saturating_sub(start) {
                    return Err("table sentinel overrun".to_string());
                }
                out.extend_from_slice(sentinel);
            } else {
                let x = *values.get(*val_pos).ok_or_else(|| "nullable value OOB".to_string())?;
                *val_pos += 1;
                format_typed_val(out, x, *tag, *low, *high, day_cache)?;
                if out.len() > expected_len {
                    return Err("table nullable overrun".to_string());
                }
            }
            Ok(())
        }
        DecodedCol::Raw { data, pos } => {
            let rem = data.get(*pos..).ok_or_else(|| "raw col OOB".to_string())?;
            let nl = find_byte_fast(rem, b'\n').ok_or_else(|| "raw col missing newline".to_string())?;
            if nl > expected_len.saturating_sub(start) {
                return Err("table raw overrun".to_string());
            }
            out.extend_from_slice(&rem[..nl]);
            *pos += nl + 1;
            Ok(())
        }
        DecodedCol::Split { parts } => {
            for pi in 0..parts.len() {
                emit_col_cell(parts, pi, row, out, expected_len, day_cache)?;
            }
            Ok(())
        }
        DecodedCol::EqMask { .. } => Err("eq mask dispatch".to_string()),
        DecodedCol::Map { .. } => Err("map dispatch".to_string()),
        _ => unreachable!(),
    }
}

fn emit_eq_mask_cell(
    cols: &mut [DecodedCol],
    cidx: usize,
    row: usize,
    out: &mut Vec<u8>,
    src_buf: Option<&[u8]>,
    row_ranges: &[(usize, usize)],
    expected_len: usize,
    day_cache: &mut (i64, bool, [u8; 10]),
) -> Result<(), String> {
    let (src, is_diff, dpos) = match &cols[cidx] {
        DecodedCol::EqMask { src, mask, diff_pos, .. } => {
            let m = *mask.get(row).ok_or_else(|| "eq mask OOB".to_string())?;
            (*src, m != 0, *diff_pos)
        }
        _ => unreachable!(),
    };
    if !is_diff {
        if src >= cidx {
            return Err("invalid forward eq src".to_string());
        }
        let (rs, re) = *row_ranges.get(src).ok_or_else(|| "eq src range OOB".to_string())?;
        let len = re.checked_sub(rs).ok_or_else(|| "eq src range invalid".to_string())?;
        if len > expected_len.saturating_sub(out.len()) {
            return Err("table eq copy overrun".to_string());
        }
        if let Some(sb) = src_buf {
            let slice = sb.get(rs..re).ok_or_else(|| "eq src range out of bounds".to_string())?;
            out.extend_from_slice(slice);
        } else {
            if re > out.len() {
                return Err("eq src range out of bounds".to_string());
            }
            out.extend_from_within(rs..re);
        }
        return Ok(());
    }
    match &mut cols[cidx] {
        DecodedCol::EqMask { diff, diff_pos, .. } => {
            *diff_pos += 1;
            match diff.as_mut() {
                DecodedCol::Dict {
                    dict_bytes,
                    offsets,
                    ids,
                } => {
                    let id = *ids.get(dpos).ok_or_else(|| "eq dict OOB".to_string())? as usize;
                    let (a, b) = *offsets.get(id).ok_or_else(|| "eq dict off OOB".to_string())?;
                    let slice = &dict_bytes[a as usize..b as usize];
                    if slice.len() > expected_len.saturating_sub(out.len()) {
                        return Err("eq dict overrun".to_string());
                    }
                    out.extend_from_slice(slice);
                }
                DecodedCol::TypedArith { tag, start, step } => {
                    let x = start.wrapping_add((dpos as i64).wrapping_mul(*step));
                    format_typed_val(out, x, *tag, 0, 0, day_cache)?;
                }
                DecodedCol::Binary01(flags) => {
                    let b = *flags.get(dpos).ok_or_else(|| "eq binary01 OOB".to_string())?;
                    if out.len() >= expected_len {
                        return Err("eq binary01 overrun".to_string());
                    }
                    out.push(b);
                }
                DecodedCol::Typed { tag, low, high, values } => {
                    let x = *values.get(dpos).ok_or_else(|| "eq typed OOB".to_string())?;
                    format_typed_val(out, x, *tag, *low, *high, day_cache)?;
                }
                DecodedCol::Raw { data, pos } => {
                    let rem = data.get(*pos..).ok_or_else(|| "eq raw OOB".to_string())?;
                    let nl = rem.iter().position(|&b| b == b'\n').ok_or_else(|| "eq raw nl".to_string())?;
                    if nl > expected_len.saturating_sub(out.len()) {
                        return Err("eq raw overrun".to_string());
                    }
                    out.extend_from_slice(&rem[..nl]);
                    *pos += nl + 1;
                }
                DecodedCol::Const(b) => {
                    if b.len() > expected_len.saturating_sub(out.len()) {
                        return Err("eq const overrun".to_string());
                    }
                    out.extend_from_slice(b);
                }
                DecodedCol::NullableTyped {
                    sentinel,
                    mask,
                    tag,
                    low,
                    high,
                    values,
                    val_pos,
                } => {
                    let m = *mask.get(dpos).ok_or_else(|| "eq ntyped mask OOB".to_string())?;
                    if m == 0 {
                        if sentinel.len() > expected_len.saturating_sub(out.len()) {
                            return Err("eq sent overrun".to_string());
                        }
                        out.extend_from_slice(sentinel);
                    } else {
                        let x = *values.get(*val_pos).ok_or_else(|| "eq ntyped val OOB".to_string())?;
                        *val_pos += 1;
                        format_typed_val(out, x, *tag, *low, *high, day_cache)?;
                    }
                }
                _ => return Err("unsupported eq diff col".to_string()),
            }
            if out.len() > expected_len {
                return Err("eq output overrun".to_string());
            }
            Ok(())
        }
        _ => unreachable!(),
    }
}

fn try_decode_affix_template(
    cols: &[DecodedCol],
    sep: u8,
    cr: bool,
    rows: usize,
    header: &[u8],
    expected_len: usize,
) -> Option<Result<Vec<u8>, String>> {
    // Match: 0..k leading CONST, 1 TypedArith(ISO_T|ISO_SPACE), optional Prefix(ts, 10), then (CONST|DICT)+.
    let mut ts_col = 0usize;
    while ts_col < cols.len() && matches!(cols[ts_col], DecodedCol::Const(_)) {
        ts_col += 1;
    }
    if ts_col + 1 >= cols.len() {
        return None;
    }
    let (ts_tag, t_start, t_step) = match &cols[ts_col] {
        DecodedCol::TypedArith { tag, start, step }
            if matches!(tag & 0x3F, KIND_ISO_T | KIND_ISO_SPACE)
                && (*tag & KIND_REAL_CAL != 0)
                && *start >= 0
                && *step > 0
                && *step < 86400 =>
        {
            (*tag, *start, *step)
        }
        _ => return None,
    };
    let end_t = t_start.checked_add(((rows - 1) as i64).saturating_mul(t_step))?;
    if end_t / 86400 >= 10_000 * 372 {
        return None;
    }
    let ts_quoted = ts_tag & KIND_QUOTED != 0;
    let ts_sep = if (ts_tag & 0x3F) == KIND_ISO_T { b'T' } else { b' ' };
    let mut var_start = ts_col + 1;
    let mut dp_quoted = false;
    let has_date_pref = match &cols[var_start] {
        DecodedCol::Prefix { src, c_quoted, s_quoted, len }
            if *src == ts_col && *len == 10 && *s_quoted == ts_quoted =>
        {
            dp_quoted = *c_quoted;
            var_start += 1;
            true
        }
        _ => false,
    };
    if var_start >= cols.len() {
        return None;
    }
    // Require remaining columns to be `Const` or `Dict` and build a fixed-prefix up to the first `Dict`.
    let mut first_dict = cols.len();
    for (ci, c) in cols[var_start..].iter().enumerate() {
        match c {
            DecodedCol::Const(_) => {}
            DecodedCol::Dict { .. } => {
                if first_dict == cols.len() {
                    first_dict = var_start + ci;
                }
            }
            _ => return None,
        }
    }
    // Build static prefix (leading CONSTs + ts opening quote) and mid bytes.
    let mut tpl = Vec::with_capacity(256);
    for (ci, c) in cols[..ts_col].iter().enumerate() {
        if ci > 0 { tpl.push(sep); }
        if let DecodedCol::Const(b) = c { tpl.extend_from_slice(b); }
    }
    if ts_col > 0 { tpl.push(sep); }
    if ts_quoted { tpl.push(b'"'); }
    let ts_off = tpl.len();
    tpl.extend_from_slice(&[b'0'; 19]);
    tpl[ts_off + 10] = ts_sep;
    tpl[ts_off + 13] = b':';
    tpl[ts_off + 16] = b':';
    if ts_quoted { tpl.push(b'"'); }
    let mut dp_off = None;
    if has_date_pref {
        tpl.push(sep);
        if dp_quoted { tpl.push(b'"'); }
        dp_off = Some(tpl.len());
        tpl.extend_from_slice(&[b'0'; 10]);
        if dp_quoted { tpl.push(b'"'); }
    }
    for c in &cols[var_start..first_dict] {
        tpl.push(sep);
        if let DecodedCol::Const(b) = c { tpl.extend_from_slice(b); }
    }
    let var_base_len = tpl.len();
    if var_base_len > 384 {
        return None;
    }

    let mut day = t_start.div_euclid(86400);
    let mut sec_of_day = t_start.rem_euclid(86400);
    let d0 = format_day(day, true);
    tpl[ts_off..ts_off + 10].copy_from_slice(&d0);
    if let Some(off) = dp_off {
        tpl[off..off + 10].copy_from_slice(&d0);
    }
    let patch_hms = |buf: &mut [u8], rem: i64| {
        let h = DIGIT_PAIRS[(rem / 3600) as usize];
        let m = DIGIT_PAIRS[((rem / 60) % 60) as usize];
        let s = DIGIT_PAIRS[(rem % 60) as usize];
        buf[ts_off + 11] = h[0]; buf[ts_off + 12] = h[1];
        buf[ts_off + 14] = m[0]; buf[ts_off + 15] = m[1];
        buf[ts_off + 17] = s[0]; buf[ts_off + 18] = s[1];
    };

    // Snapshot dynamic tail columns starting at `first_dict`.
    let tail_cols = &cols[first_dict..];
    let n_tail = tail_cols.len();
    if n_tail > 8 {
        return None;
    }
    let mut prev_ids = [u32::MAX; 8];
    let mut full_row = [0u8; 512];
    let mut row_len = 0usize;
    let mut first_row = true;

    let mut out = Vec::with_capacity(expected_len);
    out.extend_from_slice(header);
    let mut prev_hh = -1i64;
    let mut prev_mm = -1i64;
    let mut prev_ss = -1i64;
    let mut hh = sec_of_day / 3600;
    let rem_h0 = sec_of_day - hh * 3600;
    let mut mm = rem_h0 / 60;
    let mut ss = rem_h0 - mm * 60;
    let step_small = t_step < 3600;

    // Pre-collect only the `Dict` tail columns so unchanged-row checks skip `Const` columns.
    let mut dict_tail: [(usize, &[u32]); 8] = [(0, &[]); 8];
    let mut n_dict_tail = 0usize;
    for (ti, c) in tail_cols.iter().enumerate() {
        if let DecodedCol::Dict { ids, .. } = c {
            dict_tail[n_dict_tail] = (ti, ids.as_slice());
            n_dict_tail += 1;
        }
    }
    let dt = &dict_tail[..n_dict_tail];

    for row in 0..rows {
        let mut changed = first_row;
        for &(ti, ids) in dt {
            let id = match ids.get(row) {
                Some(&v) => v,
                None => return Some(Err("affix dict row OOB".to_string())),
            };
            if id != prev_ids[ti] {
                changed = true;
                prev_ids[ti] = id;
            }
        }
        if changed {
            if first_row {
                full_row[..var_base_len].copy_from_slice(&tpl[..var_base_len]);
                first_row = false;
            }
            let mut rp = var_base_len;
            for (ti, c) in tail_cols.iter().enumerate() {
                if rp >= full_row.len() {
                    return None;
                }
                full_row[rp] = sep;
                rp += 1;
                let slice: &[u8] = match c {
                    DecodedCol::Const(b) => b.as_slice(),
                    DecodedCol::Dict { dict_bytes, offsets, .. } => {
                        let (a, b) = match offsets.get(prev_ids[ti] as usize) {
                            Some(&v) => v,
                            None => return Some(Err("affix dict off OOB".to_string())),
                        };
                        &dict_bytes[a as usize..b as usize]
                    }
                    _ => unreachable!(),
                };
                if rp + slice.len() + 2 > full_row.len() {
                    return None;
                }
                full_row[rp..rp + slice.len()].copy_from_slice(slice);
                rp += slice.len();
            }
            if cr {
                full_row[rp] = b'\r';
                rp += 1;
            }
            full_row[rp] = b'\n';
            rp += 1;
            row_len = rp;
        }
        if hh != prev_hh {
            let h = DIGIT_PAIRS[hh as usize];
            full_row[ts_off + 11] = h[0]; full_row[ts_off + 12] = h[1];
            prev_hh = hh;
        }
        if mm != prev_mm {
            let m = DIGIT_PAIRS[mm as usize];
            full_row[ts_off + 14] = m[0]; full_row[ts_off + 15] = m[1];
            prev_mm = mm;
        }
        if ss != prev_ss {
            let s = DIGIT_PAIRS[ss as usize];
            full_row[ts_off + 17] = s[0]; full_row[ts_off + 18] = s[1];
            prev_ss = ss;
        }
        if row == 0 {
            full_row[ts_off..ts_off + 10].copy_from_slice(&d0);
            if let Some(off) = dp_off {
                full_row[off..off + 10].copy_from_slice(&d0);
            }
            patch_hms(&mut full_row, sec_of_day);
        }

        if row_len > expected_len - out.len() {
            return Some(Err("affix template overrun".to_string()));
        }
        out.extend_from_slice(&full_row[..row_len]);

        sec_of_day += t_step;
        if sec_of_day >= 86400 {
            sec_of_day -= 86400;
            day += 1;
            if row + 1 < rows {
                let dbytes = format_day(day, true);
                full_row[ts_off..ts_off + 10].copy_from_slice(&dbytes);
                if let Some(off) = dp_off {
                    full_row[off..off + 10].copy_from_slice(&dbytes);
                }
            }
            hh = sec_of_day / 3600;
            let rh = sec_of_day - hh * 3600;
            mm = rh / 60;
            ss = rh - mm * 60;
        } else if step_small {
            ss += t_step;
            if ss >= 60 {
                let dm = ss / 60;
                ss -= dm * 60;
                mm += dm;
                if mm >= 60 {
                    let dh = mm / 60;
                    mm -= dh * 60;
                    hh += dh;
                }
            }
        } else {
            hh = sec_of_day / 3600;
            let rh = sec_of_day - hh * 3600;
            mm = rh / 60;
            ss = rh - mm * 60;
        }
    }
    if out.len() != expected_len {
        return Some(Err("affix template length mismatch".to_string()));
    }
    Some(Ok(out))
}

/// Selectively decoded table handle for zero-full-decompression compressed-domain queries.
pub(crate) struct QueryTable {
    pub rows: usize,
    pub expected_len: usize,
    pub cols: Vec<Option<DecodedCol>>,
}

/// Skip one encoded column without decompressing entropy streams; returns `(kind, optional src col)`.
fn skip_column(data: &[u8], pos: &mut usize, rows: usize, allow_nested: bool) -> Result<(u8, Option<usize>), String> {
    let kind = *data.get(*pos).ok_or_else(|| "truncated col tag".to_string())?;
    *pos += 1;
    let skip_bytes = |data: &[u8], pos: &mut usize, n: usize| -> Result<(), String> {
        let end = pos.checked_add(n).ok_or_else(|| "skip len overflow".to_string())?;
        if end > data.len() {
            return Err("truncated column bytes".to_string());
        }
        *pos = end;
        Ok(())
    };
    match kind {
        COL_CONST => {
            let len = usize::try_from(read_varint(data, pos)?).map_err(|_| "const len overflow".to_string())?;
            skip_bytes(data, pos, len)?;
            Ok((kind, None))
        }
        COL_COPY => {
            let src = *data.get(*pos).ok_or_else(|| "truncated copy src".to_string())? as usize;
            *pos += 1;
            Ok((kind, Some(src)))
        }
        COL_PREFIX => {
            let src = *data.get(*pos).ok_or_else(|| "truncated prefix src".to_string())? as usize;
            skip_bytes(data, pos, 2)?;
            let _ = read_varint(data, pos)?;
            Ok((kind, Some(src)))
        }
        COL_EQ_MASK => {
            if !allow_nested {
                return Err("nested eq_mask rejected".to_string());
            }
            let src = *data.get(*pos).ok_or_else(|| "truncated eq src".to_string())? as usize;
            *pos += 1;
            let mask = col_entropy::read_block(data, pos, rows)?;
            if mask.iter().any(|&b| b > 1) {
                return Err("invalid eq mask byte".to_string());
            }
            let diffs = mask.iter().filter(|&&b| b != 0).count();
            let _ = skip_column(data, pos, diffs, false)?;
            Ok((kind, Some(src)))
        }
        COL_TYPED => {
            skip_bytes(data, pos, 3)?;
            skip_i64_series(data, pos, rows)?;
            Ok((kind, None))
        }
        COL_NULLABLE_TYPED => {
            let slen = usize::try_from(read_varint(data, pos)?).map_err(|_| "sentinel overflow".to_string())?;
            skip_bytes(data, pos, slen)?;
            skip_block(data, pos)?;
            skip_bytes(data, pos, 3)?;
            skip_i64_series(data, pos, rows)?;
            Ok((kind, None))
        }
        COL_DICT => {
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?).map_err(|_| "dict packed overflow".to_string())?;
            skip_bytes(data, pos, plen)?;
            let id_mode = *data.get(*pos).ok_or_else(|| "truncated id mode".to_string())?;
            *pos += 1;
            match id_mode {
                0 => skip_block(data, pos)?,
                1 => skip_i64_series(data, pos, rows)?,
                _ => return Err("unknown dict id mode".to_string()),
            }
            Ok((kind, None))
        }
        COL_DICT_RLE => {
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?).map_err(|_| "dict packed overflow".to_string())?;
            skip_bytes(data, pos, plen)?;
            let nruns = usize::try_from(read_varint(data, pos)?).map_err(|_| "rle runs overflow".to_string())?;
            skip_i64_series(data, pos, nruns)?;
            skip_i64_series(data, pos, nruns)?;
            Ok((kind, None))
        }
        COL_DICT_RLE_SPLIT => {
            if !allow_nested {
                return Err("nested split dict rejected".to_string());
            }
            let count = usize::try_from(read_varint(data, pos)?).map_err(|_| "split dict count overflow".to_string())?;
            let nparts = *data.get(*pos).ok_or_else(|| "truncated split dict nparts".to_string())? as usize;
            *pos += 1;
            if !(1..=16).contains(&nparts) {
                return Err("invalid split dict nparts".to_string());
            }
            for _ in 0..nparts {
                let _ = skip_column(data, pos, count, false)?;
            }
            let nruns = usize::try_from(read_varint(data, pos)?).map_err(|_| "rle runs overflow".to_string())?;
            skip_i64_series(data, pos, nruns)?;
            skip_i64_series(data, pos, nruns)?;
            Ok((kind, None))
        }
        COL_SPLIT => {
            if !allow_nested {
                return Err("nested split rejected".to_string());
            }
            let nparts = *data.get(*pos).ok_or_else(|| "truncated split nparts".to_string())? as usize;
            *pos += 1;
            if !(1..=16).contains(&nparts) {
                return Err("invalid split nparts".to_string());
            }
            for _ in 0..nparts {
                let _ = skip_column(data, pos, rows, false)?;
            }
            Ok((kind, None))
        }
        COL_MAP => {
            if !allow_nested {
                return Err("nested map rejected".to_string());
            }
            let src = *data.get(*pos).ok_or_else(|| "truncated map src".to_string())? as usize;
            *pos += 1;
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?).map_err(|_| "map packed overflow".to_string())?;
            skip_bytes(data, pos, plen)?;
            let exc_mask = col_entropy::read_block(data, pos, rows)?;
            if exc_mask.iter().any(|&b| b > 1) {
                return Err("invalid map exc mask".to_string());
            }
            let n_exc = exc_mask.iter().filter(|&&b| b == 1).count();
            if n_exc > 0 {
                let _ = skip_column(data, pos, n_exc, false)?;
            }
            Ok((kind, Some(src)))
        }
        COL_RAW => {
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?).map_err(|_| "packed raw overflow".to_string())?;
            skip_bytes(data, pos, plen)?;
            Ok((kind, None))
        }
        _ => Err("unknown table column tag".to_string()),
    }
}

/// Decode ONLY `needed_cols` (plus their direct `src` root dependencies) from a `table_v2` payload.
/// Unrequested columns are skipped via `skip_column` with zero entropy decompression.
pub(crate) fn decode_table_selective(
    payload: &[u8],
    expected_len: usize,
    needed_cols: &[usize],
) -> Result<QueryTable, String> {
    if payload.len() < 4 {
        return Err("truncated table_v2 payload".to_string());
    }
    let mut pos = 0usize;
    let flags = payload[pos];
    let _sep = payload[pos + 1];
    pos += 2;
    if flags > 7 {
        return Err("invalid table flags".to_string());
    }
    let is_fixed = flags & FLAG_FIXED_WIDTH != 0;
    let hdr_len = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "header len overflow".to_string())?;
    let hdr_end = pos.checked_add(hdr_len).ok_or_else(|| "header len overflow".to_string())?;
    if hdr_end > payload.len() {
        return Err("truncated table header".to_string());
    }
    pos = hdr_end;
    let rows = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "rows overflow".to_string())?;
    let ncols = *payload.get(pos).ok_or_else(|| "truncated col count".to_string())? as usize;
    pos += 1;
    if !(2..=MAX_COLUMNS).contains(&ncols)
        || !(MIN_ROWS..=MAX_ROWS).contains(&rows)
        || rows.saturating_mul(ncols) > MAX_CELLS.min(expected_len.saturating_add(ncols))
    {
        return Err("table dimensions out of bounds".to_string());
    }
    if is_fixed {
        for _ in 0..ncols {
            let _ = read_varint(payload, &mut pos)?;
        }
    }
    for &ci in needed_cols {
        if ci >= ncols {
            return Err(format!("query column {ci} out of range (ncols={ncols})"));
        }
    }

    // Pass 1: record byte offset + direct dependency for every column (zero decompression!).
    let mut col_offs = Vec::with_capacity(ncols);
    let mut col_srcs: Vec<Option<usize>> = Vec::with_capacity(ncols);
    let mut col_kinds: Vec<u8> = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        let start = pos;
        let (kind, src) = skip_column(payload, &mut pos, rows, true)?;
        col_offs.push(start);
        col_srcs.push(src);
        col_kinds.push(kind);
    }
    if pos != payload.len() {
        return Err("trailing bytes in table_v2 frame".to_string());
    }

    // Close direct dependencies backwards.
    let mut keep = vec![false; ncols];
    for &ci in needed_cols {
        keep[ci] = true;
    }
    for ci in (0..ncols).rev() {
        if keep[ci] {
            if let Some(s) = col_srcs[ci] {
                if s >= ci {
                    return Err("invalid forward column reference".to_string());
                }
                if matches!(col_kinds[ci], COL_EQ_MASK | COL_MAP)
                    && matches!(col_kinds[s], COL_EQ_MASK | COL_MAP | COL_COPY | COL_PREFIX)
                {
                    return Err("chained eq_mask/map reference rejected".to_string());
                }
                if matches!(col_kinds[ci], COL_COPY | COL_PREFIX)
                    && matches!(col_kinds[s], COL_EQ_MASK | COL_MAP)
                {
                    return Err("chained eq_mask/map reference rejected".to_string());
                }
                keep[s] = true;
            }
        }
    }

    // Pass 2: decompress ONLY kept columns!
    let mut cols: Vec<Option<DecodedCol>> = vec![None; ncols];
    for ci in 0..ncols {
        if keep[ci] {
            let mut cp = col_offs[ci];
            cols[ci] = Some(decode_column(payload, &mut cp, rows, ci, expected_len, true)?);
        }
    }

    Ok(QueryTable {
        rows,
        expected_len,
        cols,
    })
}

/// Build a compact working slice containing column `ci` and all its transitive `src`
/// dependencies for row emission (unneeded columns become empty `Const` dummies).
pub(crate) fn clone_cols_for_query(cols: &[Option<DecodedCol>], ci: usize) -> Result<Vec<DecodedCol>, String> {
    let mut keep = vec![false; cols.len()];
    if ci >= cols.len() {
        return Err(format!("query column {ci} out of range"));
    }
    keep[ci] = true;
    for i in (0..cols.len()).rev() {
        if !keep[i] {
            continue;
        }
        let col = cols[i]
            .as_ref()
            .ok_or_else(|| format!("query dependency column {i} not loaded"))?;
        let dep = match col {
            DecodedCol::Copy(s)
            | DecodedCol::Prefix { src: s, .. }
            | DecodedCol::EqMask { src: s, .. }
            | DecodedCol::Map { src: s, .. } => Some(*s),
            _ => None,
        };
        if let Some(s) = dep {
            if s >= i {
                return Err("invalid forward column reference".to_string());
            }
            keep[s] = true;
        }
    }
    let mut out = Vec::with_capacity(cols.len());
    for (i, opt) in cols.iter().enumerate() {
        if keep[i] {
            out.push(opt.as_ref().unwrap().clone());
        } else {
            out.push(DecodedCol::Const(Vec::new()));
        }
    }
    Ok(out)
}

/// Emit one cell for column `ci` at `row` using `query.rs`'s working clone.
/// Always advances direct `src` column state in lockstep so stateful `Raw`/`NullableTyped`
/// source columns never desync on `EqMask`/`Map` rows.
pub(crate) fn emit_query_cell(
    cols: &mut [DecodedCol],
    ci: usize,
    row: usize,
    out: &mut Vec<u8>,
    expected_len: usize,
    day_cache: &mut (i64, bool, [u8; 10]),
) -> Result<(), String> {
    match &cols[ci] {
        DecodedCol::EqMask { .. } => {
            let src = match &cols[ci] {
                DecodedCol::EqMask { src, .. } => *src,
                _ => unreachable!(),
            };
            let mut src_buf = Vec::new();
            emit_col_cell(cols, src, row, &mut src_buf, expected_len, day_cache)?;
            let mut fixed_rr = vec![(0usize, 0usize); ci];
            fixed_rr[src] = (0, src_buf.len());
            emit_eq_mask_cell(cols, ci, row, out, Some(&src_buf), &fixed_rr, expected_len, day_cache)
        }
        DecodedCol::Map { .. } => {
            let (src_idx, is_exc, epos) = match &cols[ci] {
                DecodedCol::Map { src, exc_mask, exc_pos, .. } => {
                    let m = *exc_mask.get(row).ok_or_else(|| "map mask OOB".to_string())?;
                    (*src, m != 0, *exc_pos)
                }
                _ => unreachable!(),
            };
            let mut key = Vec::new();
            emit_col_cell(cols, src_idx, row, &mut key, expected_len, day_cache)?;
            if !is_exc {
                if let DecodedCol::Map { table, .. } = &cols[ci] {
                    let val = table.get(&key).ok_or_else(|| "missing map key".to_string())?;
                    out.extend_from_slice(val);
                }
                Ok(())
            } else if let DecodedCol::Map { exc_col, exc_pos, .. } = &mut cols[ci] {
                *exc_pos += 1;
                let ec = exc_col.as_mut().ok_or_else(|| "missing map exc col".to_string())?;
                emit_col_cell(std::slice::from_mut(ec.as_mut()), 0, epos, out, expected_len, day_cache)
            } else {
                unreachable!()
            }
        }
        _ => emit_col_cell(cols, ci, row, out, expected_len, day_cache),
    }
}

pub fn decompress(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let flags = *payload.get(pos).ok_or_else(|| "truncated table flags".to_string())?;
    let sep = *payload.get(pos + 1).ok_or_else(|| "truncated table sep".to_string())?;
    pos += 2;
    let cr = flags & FLAG_CRLF != 0;
    let has_trailing_nl = flags & FLAG_TRAILING_NL != 0;
    let is_fixed = flags & FLAG_FIXED_WIDTH != 0;
    if flags > 7 {
        return Err("invalid table flags".to_string());
    }

    let hdr_len = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "header len overflow".to_string())?;
    let hdr_end = pos.checked_add(hdr_len).ok_or_else(|| "header len overflow".to_string())?;
    let header = payload.get(pos..hdr_end).ok_or_else(|| "truncated table header".to_string())?;
    pos = hdr_end;

    let rows = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "rows overflow".to_string())?;
    let ncols = *payload.get(pos).ok_or_else(|| "truncated col count".to_string())? as usize;
    pos += 1;
    if !(2..=MAX_COLUMNS).contains(&ncols)
        || !(MIN_ROWS..=MAX_ROWS).contains(&rows)
        || rows.saturating_mul(ncols) > MAX_CELLS.min(expected_len.saturating_add(ncols))
    {
        return Err("table dimensions out of bounds".to_string());
    }

    let mut fixed_widths = Vec::new();
    if is_fixed {
        fixed_widths.reserve(ncols);
        for _ in 0..ncols {
            let w = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "fixed width overflow".to_string())?;
            fixed_widths.push(w);
        }
    }

    // Fused zero-alloc decode path for 2-column `(MINUTE Arith, NUMBER packed-k)`.
    if !is_fixed && ncols == 2 {
        let c0_start = pos;
        if payload.get(pos..pos.saturating_add(5)) == Some(&[COL_TYPED, KIND_MINUTE | KIND_REAL_CAL, 0, 0, 1]) {
            let mut p = pos + 5;
            if let (Ok(t_start), Ok(t_step)) = (read_varint(payload, &mut p), read_varint(payload, &mut p)) {
                let (t_start, t_step) = (col_entropy::unzig(t_start), col_entropy::unzig(t_step));
                if t_start >= 0 && t_step > 0 && t_step < 1440 {
                    let end_t = t_start.checked_add(((rows - 1) as i64).saturating_mul(t_step));
                    if let Some(et) = end_t {
                        if et / 1440 < 10_000 * 372 {
                            if let Some(meta) = payload.get(p..p.saturating_add(4)) {
                                if meta[0] == COL_TYPED
                                    && meta[1] == KIND_NUMBER
                                    && meta[2] <= meta[3]
                                    && meta[3] <= 9
                                {
                                    let (low, high) = (meta[2], meta[3]);
                                    let mut cp = p + 4;
                                    if header.len() > expected_len {
                                        return Err("table header exceeds expected_len".to_string());
                                    }
                                    let mut out = Vec::with_capacity(expected_len);
                                    out.extend_from_slice(header);
                                    let mut cursor = out.len();
                                    out.resize(expected_len, 0);
                                    let mut day = t_start.div_euclid(1440);
                                    let mut min_of_day = t_start.rem_euclid(1440);
                                    let mut stamp = [b' '; 17];
                                    stamp[..10].copy_from_slice(&format_day(day, true));
                                    stamp[16] = sep;
                                    let max_row = 17 + 24 + 1 + usize::from(cr);
                                    let mut row_idx = 0usize;
                                    let mut row_tmp = [0u8; 64];
                                    let streamed = col_entropy::try_decode_i64_pack_k_stream(
                                        payload,
                                        &mut cp,
                                        rows,
                                        |val| {
                                            stamp[11..16].copy_from_slice(&MINUTES[min_of_day as usize]);
                                            let is_last = row_idx + 1 == rows;
                                            let add_nl = !is_last || has_trailing_nl;
                                            if max_row <= expected_len - cursor {
                                                let dst = &mut out[cursor..];
                                                dst[..17].copy_from_slice(&stamp);
                                                let mut rp = 17 + write_decimal_slice(&mut dst[17..], val, low, high);
                                                if add_nl {
                                                    if cr { dst[rp] = b'\r'; rp += 1; }
                                                    dst[rp] = b'\n'; rp += 1;
                                                }
                                                cursor += rp;
                                            } else {
                                                row_tmp[..17].copy_from_slice(&stamp);
                                                let mut rp = 17 + write_decimal_slice(&mut row_tmp[17..], val, low, high);
                                                if add_nl {
                                                    if cr { row_tmp[rp] = b'\r'; rp += 1; }
                                                    row_tmp[rp] = b'\n'; rp += 1;
                                                }
                                                if rp > expected_len - cursor {
                                                    return Err("table stream overrun".to_string());
                                                }
                                                out[cursor..cursor + rp].copy_from_slice(&row_tmp[..rp]);
                                                cursor += rp;
                                            }
                                            row_idx += 1;
                                            min_of_day += t_step;
                                            if min_of_day >= 1440 {
                                                min_of_day -= 1440;
                                                day += 1;
                                                if day < 10_000 * 372 && !is_last {
                                                    stamp[..10].copy_from_slice(&format_day(day, true));
                                                }
                                            }
                                            Ok(())
                                        },
                                    )?;
                                    if streamed {
                                        if cp != payload.len() || cursor != expected_len || row_idx != rows {
                                            return Err("table stream length mismatch".to_string());
                                        }
                                        return Ok(out);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        pos = c0_start;
    }

    let mut cols = Vec::with_capacity(ncols);
    for idx in 0..ncols {
        cols.push(decode_column(payload, &mut pos, rows, idx, expected_len, true)?);
    }
    if pos != payload.len() {
        return Err("trailing bytes in table_v2 frame".to_string());
    }
    for idx in 0..ncols {
        let chained = match &cols[idx] {
            DecodedCol::EqMask { src, .. } | DecodedCol::Map { src, .. } => {
                *src >= idx
                    || matches!(
                        &cols[*src],
                        DecodedCol::EqMask { .. }
                            | DecodedCol::Map { .. }
                            | DecodedCol::Copy(_)
                            | DecodedCol::Prefix { .. }
                    )
            }
            DecodedCol::Copy(src) | DecodedCol::Prefix { src, .. } => {
                *src >= idx
                    || matches!(&cols[*src], DecodedCol::EqMask { .. } | DecodedCol::Map { .. })
            }
            _ => false,
        };
        if chained {
            return Err("chained eq_mask/map reference rejected".to_string());
        }
    }

    if header.len() > expected_len {
        return Err("table header exceeds expected_len".to_string());
    }
    let mut out = Vec::with_capacity(expected_len);
    out.extend_from_slice(header);

    // Fused fast path for `(MINUTE, (NUMBER | CONST)*)` (handles inline constants anywhere!).
    let is_fast_series = !is_fixed
        && matches!(
            &cols[0],
            DecodedCol::Typed { tag, .. } | DecodedCol::TypedArith { tag, .. }
                if *tag == (KIND_MINUTE | KIND_REAL_CAL)
        )
        && cols[1..]
            .iter()
            .all(|c| {
                matches!(c, DecodedCol::Const(_) | DecodedCol::Binary01(_))
                    || matches!(c, DecodedCol::Typed { tag, .. } if *tag == KIND_NUMBER)
            });
    if is_fast_series {
        // Collapse consecutive constants and separators into literal byte chunks.
        let mut active: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut pending = Vec::new();
        for (ci, c) in cols[1..].iter().enumerate() {
            pending.push(sep);
            match c {
                DecodedCol::Const(b) => pending.extend_from_slice(b),
                DecodedCol::Typed { .. } | DecodedCol::Binary01(_) => {
                    active.push((ci + 1, std::mem::take(&mut pending)));
                }
                _ => unreachable!(),
            }
        }
        let mut suffix = pending;
        if cr {
            suffix.push(b'\r');
        }
        suffix.push(b'\n');

        let mut stamp = [b' '; 16];
        let mut prev_day = -1i64;
        let (tvals, t_start, t_step) = match &cols[0] {
            DecodedCol::Typed { values, .. } => (Some(values.as_slice()), 0i64, 0i64),
            DecodedCol::TypedArith { start, step, .. } => (None, *start, *step),
            _ => unreachable!(),
        };
        let mut cur_t = t_start;
        enum FastActive<'a> {
            Dec(&'a [i64], u8, u8, &'a [u8]),
            Bin(&'a [u8], &'a [u8]),
        }
        let mut active_cols: Vec<FastActive<'_>> = Vec::with_capacity(active.len());
        for (ci, prefix_bytes) in &active {
            match &cols[*ci] {
                DecodedCol::Typed { low, high, values, .. } => {
                    active_cols.push(FastActive::Dec(values.as_slice(), *low, *high, prefix_bytes.as_slice()));
                }
                DecodedCol::Binary01(flags) => {
                    active_cols.push(FastActive::Bin(flags.as_slice(), prefix_bytes.as_slice()));
                }
                _ => unreachable!(),
            }
        }
        // Write directly into pre-sized output slice with one capacity check per row.
        let mut cursor = out.len();
        out.resize(expected_len, 0);
        let max_row = 16
            + active_cols
                .iter()
                .map(|a| match a {
                    FastActive::Dec(_, _, _, p) => p.len() + 24,
                    FastActive::Bin(_, p) => p.len() + 1,
                })
                .sum::<usize>()
            + suffix.len();
        let mut row_tmp = Vec::with_capacity(max_row);
        let use_inc = tvals.is_none() && t_start >= 0 && t_step > 0 && t_step < 1440
            && t_start.checked_add(((rows - 1) as i64).saturating_mul(t_step)).is_some_and(|e| e / 1440 < 10_000 * 372);
        let mut inc_day = if use_inc { t_start.div_euclid(1440) } else { 0 };
        let mut inc_min = if use_inc { t_start.rem_euclid(1440) } else { 0 };
        if use_inc {
            stamp[..10].copy_from_slice(&format_day(inc_day, true));
        }

        // Specialized zero-dispatch loops for common `(Dec, Dec, Bin*)` shapes with single-byte sep.
        let fast_shape = use_inc && has_trailing_nl && active_cols.len() >= 2 && active_cols.len() <= 4
            && matches!(&active_cols[0], FastActive::Dec(_, _, _, p) if p.len() == 1)
            && matches!(&active_cols[1], FastActive::Dec(_, _, _, p) if p.len() == 1)
            && active_cols[2..].iter().all(|a| matches!(a, FastActive::Bin(_, p) if p.len() == 1));
        if fast_shape {
            let (FastActive::Dec(v0, lo0, hi0, p0), FastActive::Dec(v1, lo1, hi1, p1)) = (&active_cols[0], &active_cols[1]) else {
                unreachable!()
            };
            let (sep0, sep1) = (p0[0], p1[0]);
            let bins: [(&[u8], u8); 2] = [
                match active_cols.get(2) {
                    Some(FastActive::Bin(fl, p)) => (*fl, p[0]),
                    _ => (&[], sep),
                },
                match active_cols.get(3) {
                    Some(FastActive::Bin(fl, p)) => (*fl, p[0]),
                    _ => (&[], sep),
                },
            ];
            let n_bins = active_cols.len() - 2;
            let (v0, lo0, hi0, v1, lo1, hi1) = (*v0, *lo0, *hi0, *v1, *lo1, *hi1);
            let suf = suffix.as_slice();
            macro_rules! run_fast_bins {
                ($nb:expr) => {
                    for row in 0..rows {
                        stamp[11..16].copy_from_slice(&MINUTES[inc_min as usize]);
                        if max_row <= expected_len - cursor {
                            let dst = &mut out[cursor..];
                            dst[..16].copy_from_slice(&stamp);
                            dst[16] = sep0;
                            let mut rp = 17 + write_decimal_slice(&mut dst[17..], v0[row], lo0, hi0);
                            dst[rp] = sep1;
                            rp += 1;
                            rp += write_decimal_slice(&mut dst[rp..], v1[row], lo1, hi1);
                            if $nb >= 1 {
                                dst[rp] = bins[0].1;
                                dst[rp + 1] = bins[0].0[row];
                                rp += 2;
                            }
                            if $nb == 2 {
                                dst[rp] = bins[1].1;
                                dst[rp + 1] = bins[1].0[row];
                                rp += 2;
                            }
                            dst[rp..rp + suf.len()].copy_from_slice(suf);
                            cursor += rp + suf.len();
                        } else {
                            row_tmp.clear();
                            row_tmp.extend_from_slice(&stamp);
                            row_tmp.push(sep0);
                            write_decimal_fast(&mut row_tmp, v0[row], lo0, hi0);
                            row_tmp.push(sep1);
                            write_decimal_fast(&mut row_tmp, v1[row], lo1, hi1);
                            for b in &bins[..$nb] {
                                row_tmp.push(b.1);
                                row_tmp.push(b.0[row]);
                            }
                            row_tmp.extend_from_slice(suf);
                            if row_tmp.len() > expected_len - cursor {
                                return Err("table fast overrun".to_string());
                            }
                            out[cursor..cursor + row_tmp.len()].copy_from_slice(&row_tmp);
                            cursor += row_tmp.len();
                        }
                        inc_min += t_step;
                        if inc_min >= 1440 {
                            inc_min -= 1440;
                            inc_day += 1;
                            if row + 1 < rows {
                                stamp[..10].copy_from_slice(&format_day(inc_day, true));
                            }
                        }
                    }
                };
            }
            match n_bins {
                0 => run_fast_bins!(0),
                1 => run_fast_bins!(1),
                _ => run_fast_bins!(2),
            }
            if cursor != expected_len {
                return Err("table fast length mismatch".to_string());
            }
            return Ok(out);
        }

        for row in 0..rows {
            if use_inc {
                stamp[11..16].copy_from_slice(&MINUTES[inc_min as usize]);
            } else {
                let t = if let Some(tv) = tvals {
                    tv[row]
                } else {
                    let v = cur_t;
                    cur_t = cur_t.wrapping_add(t_step);
                    v
                };
                let day = t.div_euclid(1440);
                if t < 0 || day >= 10_000 * 372 {
                    return Err("fast series day OOB".to_string());
                }
                if day != prev_day {
                    stamp[..10].copy_from_slice(&format_day(day, true));
                    prev_day = day;
                }
                stamp[11..16].copy_from_slice(&MINUTES[(t % 1440) as usize]);
            }
            let suf = if row + 1 == rows && !has_trailing_nl {
                &suffix[..suffix.len() - usize::from(cr) - 1]
            } else {
                &suffix[..]
            };
            if max_row <= expected_len - cursor {
                let dst = &mut out[cursor..];
                dst[..16].copy_from_slice(&stamp);
                let mut rp = 16usize;
                for ac in &active_cols {
                    match *ac {
                        FastActive::Dec(vals, low, high, prefix_bytes) => {
                            dst[rp..rp + prefix_bytes.len()].copy_from_slice(prefix_bytes);
                            rp += prefix_bytes.len();
                            rp += write_decimal_slice(&mut dst[rp..], vals[row], low, high);
                        }
                        FastActive::Bin(flags, prefix_bytes) => {
                            dst[rp..rp + prefix_bytes.len()].copy_from_slice(prefix_bytes);
                            rp += prefix_bytes.len();
                            dst[rp] = flags[row];
                            rp += 1;
                        }
                    }
                }
                dst[rp..rp + suf.len()].copy_from_slice(suf);
                cursor += rp + suf.len();
            } else {
                row_tmp.clear();
                row_tmp.extend_from_slice(&stamp);
                for ac in &active_cols {
                    match *ac {
                        FastActive::Dec(vals, low, high, prefix_bytes) => {
                            row_tmp.extend_from_slice(prefix_bytes);
                            write_decimal_fast(&mut row_tmp, vals[row], low, high);
                        }
                        FastActive::Bin(flags, prefix_bytes) => {
                            row_tmp.extend_from_slice(prefix_bytes);
                            row_tmp.push(flags[row]);
                        }
                    }
                }
                row_tmp.extend_from_slice(suf);
                if row_tmp.len() > expected_len - cursor {
                    return Err("table fast overrun".to_string());
                }
                out[cursor..cursor + row_tmp.len()].copy_from_slice(&row_tmp);
                cursor += row_tmp.len();
            }
            if use_inc {
                inc_min += t_step;
                if inc_min >= 1440 {
                    inc_min -= 1440;
                    inc_day += 1;
                    if row + 1 < rows {
                        stamp[..10].copy_from_slice(&format_day(inc_day, true));
                    }
                }
            }
        }
        if cursor != expected_len {
            return Err("table fast length mismatch".to_string());
        }
        return Ok(out);
    }

    // Mutable row-template fast path for `(CONST*, TypedArith(ISO_T|ISO_SPACE), Prefix(ts,10)?, (CONST|DICT)+)`.
    // Blasts the entire row (e.g. 189 B) via one `copy_from_slice` when dict IDs stay unchanged!
    if !is_fixed && ncols >= 3 && has_trailing_nl {
        if let Some(res) = try_decode_affix_template(&cols, sep, cr, rows, header, expected_len) {
            return res;
        }
    }

    let mut day_cache = (-1i64, false, [0u8; 10]);
    let mut row_ranges = vec![(0usize, 0usize); ncols];

    // Fast flattened row-loop for variable-width tables without Map/Prefix/Split columns
    // (eliminates double match dispatch & dictionary offset indirection per cell).
    if !is_fixed
        && cols.iter().all(|c| {
            !matches!(
                c,
                DecodedCol::Map { .. } | DecodedCol::Prefix { .. } | DecodedCol::Split { .. }
            )
        })
    {
        let mut dict_slices: Vec<Vec<&[u8]>> = vec![Vec::new(); ncols];
        for (ci, c) in cols.iter().enumerate() {
            if let DecodedCol::Dict {
                dict_bytes,
                offsets,
                ..
            } = c
            {
                dict_slices[ci] = offsets
                    .iter()
                    .map(|&(a, b)| &dict_bytes[a as usize..b as usize])
                    .collect();
            }
        }
        let mut raw_pos = vec![0usize; ncols];
        let mut nval_pos = vec![0usize; ncols];
        let mut eq_dpos = vec![0usize; ncols];
        for row in 0..rows {
            for ci in 0..ncols {
                if ci > 0 {
                    if out.len() >= expected_len {
                        return Err("table sep overrun".to_string());
                    }
                    out.push(sep);
                }
                let cs = out.len();
                match &cols[ci] {
                    DecodedCol::Const(b) => {
                        if b.len() > expected_len.saturating_sub(cs) {
                            return Err("table output overrun".to_string());
                        }
                        out.extend_from_slice(b);
                    }
                    DecodedCol::Copy(src) => {
                        let (rs, re) = row_ranges[*src];
                        let len = re - rs;
                        if len > expected_len.saturating_sub(cs) {
                            return Err("table copy overrun".to_string());
                        }
                        out.extend_from_within(rs..re);
                    }
                    DecodedCol::Dict { ids, .. } => {
                        let id = *ids.get(row).ok_or_else(|| "dict row OOB".to_string())? as usize;
                        let slice = *dict_slices[ci]
                            .get(id)
                            .ok_or_else(|| "dict offset OOB".to_string())?;
                        if slice.len() > expected_len.saturating_sub(cs) {
                            return Err("table dict overrun".to_string());
                        }
                        out.extend_from_slice(slice);
                    }
                    DecodedCol::Typed {
                        tag,
                        low,
                        high,
                        values,
                    } => {
                        let x = *values.get(row).ok_or_else(|| "typed row OOB".to_string())?;
                        format_typed_val(&mut out, x, *tag, *low, *high, &mut day_cache)?;
                        if out.len() > expected_len {
                            return Err("table typed overrun".to_string());
                        }
                    }
                    DecodedCol::TypedArith { tag, start, step } => {
                        let x = start.wrapping_add((row as i64).wrapping_mul(*step));
                        format_typed_val(&mut out, x, *tag, 0, 0, &mut day_cache)?;
                        if out.len() > expected_len {
                            return Err("table typed overrun".to_string());
                        }
                    }
                    DecodedCol::Binary01(flags) => {
                        let b = *flags.get(row).ok_or_else(|| "binary01 row OOB".to_string())?;
                        if out.len() >= expected_len {
                            return Err("table binary01 overrun".to_string());
                        }
                        out.push(b);
                    }
                    DecodedCol::NullableTyped {
                        sentinel,
                        mask,
                        tag,
                        low,
                        high,
                        values,
                        ..
                    } => {
                        let m = *mask.get(row).ok_or_else(|| "null mask OOB".to_string())?;
                        if m == 0 {
                            if sentinel.len() > expected_len.saturating_sub(cs) {
                                return Err("table sentinel overrun".to_string());
                            }
                            out.extend_from_slice(sentinel);
                        } else {
                            let vp = nval_pos[ci];
                            let x = *values.get(vp).ok_or_else(|| "nullable value OOB".to_string())?;
                            nval_pos[ci] = vp + 1;
                            format_typed_val(&mut out, x, *tag, *low, *high, &mut day_cache)?;
                            if out.len() > expected_len {
                                return Err("table nullable overrun".to_string());
                            }
                        }
                    }
                    DecodedCol::Raw { data, .. } => {
                        let rp = raw_pos[ci];
                        let rem = data.get(rp..).ok_or_else(|| "raw col OOB".to_string())?;
                        let nl = find_byte_fast(rem, b'\n')
                            .ok_or_else(|| "raw col missing newline".to_string())?;
                        if nl > expected_len.saturating_sub(cs) {
                            return Err("table raw overrun".to_string());
                        }
                        out.extend_from_slice(&rem[..nl]);
                        raw_pos[ci] = rp + nl + 1;
                    }
                    DecodedCol::EqMask {
                        src, mask, diff, ..
                    } => {
                        let m = *mask.get(row).ok_or_else(|| "eq mask OOB".to_string())?;
                        if m == 0 {
                            let (rs, re) = row_ranges[*src];
                            let len = re - rs;
                            if len > expected_len.saturating_sub(cs) {
                                return Err("table eq copy overrun".to_string());
                            }
                            out.extend_from_within(rs..re);
                        } else {
                            let dpos = eq_dpos[ci];
                            eq_dpos[ci] = dpos + 1;
                            match diff.as_ref() {
                                DecodedCol::Const(b) => {
                                    if b.len() > expected_len.saturating_sub(cs) {
                                        return Err("eq const overrun".to_string());
                                    }
                                    out.extend_from_slice(b);
                                }
                                DecodedCol::Dict {
                                    dict_bytes,
                                    offsets,
                                    ids,
                                } => {
                                    let id = *ids.get(dpos).ok_or_else(|| "eq dict OOB".to_string())? as usize;
                                    let (a, b) = *offsets.get(id).ok_or_else(|| "eq dict off OOB".to_string())?;
                                    let sl = &dict_bytes[a as usize..b as usize];
                                    if sl.len() > expected_len.saturating_sub(cs) {
                                        return Err("eq dict overrun".to_string());
                                    }
                                    out.extend_from_slice(sl);
                                }
                                DecodedCol::Typed { tag, low, high, values } => {
                                    let x = *values.get(dpos).ok_or_else(|| "eq typed OOB".to_string())?;
                                    format_typed_val(&mut out, x, *tag, *low, *high, &mut day_cache)?;
                                }
                                DecodedCol::TypedArith { tag, start, step } => {
                                    let x = start.wrapping_add((dpos as i64).wrapping_mul(*step));
                                    format_typed_val(&mut out, x, *tag, 0, 0, &mut day_cache)?;
                                }
                                DecodedCol::Binary01(flags) => {
                                    let b = *flags.get(dpos).ok_or_else(|| "eq binary01 OOB".to_string())?;
                                    if out.len() >= expected_len {
                                        return Err("eq binary01 overrun".to_string());
                                    }
                                    out.push(b);
                                }
                                DecodedCol::NullableTyped {
                                    sentinel,
                                    mask,
                                    tag,
                                    low,
                                    high,
                                    values,
                                    ..
                                } => {
                                    let nm = *mask.get(dpos).ok_or_else(|| "eq ntyped mask OOB".to_string())?;
                                    if nm == 0 {
                                        if sentinel.len() > expected_len.saturating_sub(cs) {
                                            return Err("eq sent overrun".to_string());
                                        }
                                        out.extend_from_slice(sentinel);
                                    } else {
                                        let vp = nval_pos[ci];
                                        let x = *values.get(vp).ok_or_else(|| "eq ntyped val OOB".to_string())?;
                                        nval_pos[ci] = vp + 1;
                                        format_typed_val(&mut out, x, *tag, *low, *high, &mut day_cache)?;
                                    }
                                }
                                DecodedCol::Raw { data, .. } => {
                                    let rp = raw_pos[ci];
                                    let rem = data.get(rp..).ok_or_else(|| "eq raw OOB".to_string())?;
                                    let nl = find_byte_fast(rem, b'\n')
                                        .ok_or_else(|| "eq raw nl".to_string())?;
                                    if nl > expected_len.saturating_sub(cs) {
                                        return Err("eq raw overrun".to_string());
                                    }
                                    out.extend_from_slice(&rem[..nl]);
                                    raw_pos[ci] = rp + nl + 1;
                                }
                                _ => return Err("unsupported eq diff col".to_string()),
                            }
                            if out.len() > expected_len {
                                return Err("eq output overrun".to_string());
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                row_ranges[ci] = (cs, out.len());
            }
            if row + 1 < rows || has_trailing_nl {
                if cr {
                    if out.len() >= expected_len {
                        return Err("table cr overrun".to_string());
                    }
                    out.push(b'\r');
                }
                if out.len() >= expected_len {
                    return Err("table nl overrun".to_string());
                }
                out.push(b'\n');
            }
        }
        if out.len() != expected_len {
            return Err("table_v2 output length mismatch".to_string());
        }
        return Ok(out);
    }

    let mut cell_buf = Vec::with_capacity(64);
    for row in 0..rows {
        for ci in 0..ncols {
            if ci > 0 {
                if out.len() >= expected_len {
                    return Err("table sep overrun".to_string());
                }
                out.push(sep);
            }
            if is_fixed {
                cell_buf.clear();
                if matches!(&cols[ci], DecodedCol::EqMask { .. }) {
                    emit_eq_mask_cell(
                        &mut cols,
                        ci,
                        row,
                        &mut cell_buf,
                        Some(&out),
                        &row_ranges,
                        expected_len,
                        &mut day_cache,
                    )?;
                } else {
                    emit_col_cell(&mut cols, ci, row, &mut cell_buf, expected_len, &mut day_cache)?;
                }
                let w = fixed_widths[ci];
                if cell_buf.len() > w || w > expected_len.saturating_sub(out.len()) {
                    return Err("fixed width cell overrun".to_string());
                }
                let pad = w - cell_buf.len();
                out.resize(out.len() + pad, b' ');
                let cs = out.len();
                out.extend_from_slice(&cell_buf);
                row_ranges[ci] = (cs, out.len());
            } else {
                let cs = out.len();
                match &cols[ci] {
                    DecodedCol::Copy(src) if *src < ci => {
                        let (rs, re) = row_ranges[*src];
                        let len = re - rs;
                        if len > expected_len.saturating_sub(cs) {
                            return Err("table copy overrun".to_string());
                        }
                        out.extend_from_within(rs..re);
                    }
                    DecodedCol::Prefix { src, c_quoted, s_quoted, len } if *src < ci => {
                        let (rs, re) = row_ranges[*src];
                        let (cq, sq, plen) = (*c_quoted, *s_quoted, *len);
                        let inner_s = rs + usize::from(sq);
                        let inner_e = re.checked_sub(usize::from(sq)).ok_or_else(|| "missing src quote".to_string())?;
                        if inner_e < inner_s || plen > inner_e - inner_s {
                            return Err("prefix exceeds src".to_string());
                        }
                        let need = plen + usize::from(cq) * 2;
                        if need > expected_len.saturating_sub(cs) {
                            return Err("table prefix overrun".to_string());
                        }
                        if cq {
                            out.push(b'"');
                        }
                        out.extend_from_within(inner_s..inner_s + plen);
                        if cq {
                            out.push(b'"');
                        }
                    }
                    DecodedCol::EqMask { .. } => {
                        emit_eq_mask_cell(
                            &mut cols,
                            ci,
                            row,
                            &mut out,
                            None,
                            &row_ranges,
                            expected_len,
                            &mut day_cache,
                        )?;
                    }
                    DecodedCol::Map { .. } => {
                        let (src_idx, is_exc, epos) = match &cols[ci] {
                            DecodedCol::Map { src, exc_mask, exc_pos, .. } => {
                                let m = *exc_mask.get(row).ok_or_else(|| "map mask OOB".to_string())?;
                                (*src, m != 0, *exc_pos)
                            }
                            _ => unreachable!(),
                        };
                        if !is_exc {
                            if src_idx >= ci {
                                return Err("invalid forward map src".to_string());
                            }
                            let (rs, re) = row_ranges[src_idx];
                            let key = &out[rs..re];
                            if let DecodedCol::Map { table, .. } = &cols[ci] {
                                let val = table.get(key).ok_or_else(|| "missing map key".to_string())?;
                                if val.len() > expected_len.saturating_sub(cs) {
                                    return Err("table map overrun".to_string());
                                }
                                out.extend_from_slice(val);
                            }
                        } else if let DecodedCol::Map { exc_col, exc_pos, .. } = &mut cols[ci] {
                            *exc_pos += 1;
                            let ec = exc_col.as_mut().ok_or_else(|| "missing map exc col".to_string())?;
                            match ec.as_mut() {
                                DecodedCol::Raw { data, pos } => {
                                    let rem = data.get(*pos..).ok_or_else(|| "map exc raw OOB".to_string())?;
                                    let nl = rem.iter().position(|&b| b == b'\n').ok_or_else(|| "map exc nl".to_string())?;
                                    if nl > expected_len.saturating_sub(out.len()) {
                                        return Err("map exc raw overrun".to_string());
                                    }
                                    out.extend_from_slice(&rem[..nl]);
                                    *pos += nl + 1;
                                }
                                DecodedCol::Const(b) => {
                                    if b.len() > expected_len.saturating_sub(out.len()) {
                                        return Err("map exc const overrun".to_string());
                                    }
                                    out.extend_from_slice(b);
                                }
                                DecodedCol::Dict { dict_bytes, offsets, ids } => {
                                    let id = *ids.get(epos).ok_or_else(|| "map exc dict OOB".to_string())? as usize;
                                    let (a, b) = *offsets.get(id).ok_or_else(|| "map exc dict off OOB".to_string())?;
                                    let slice = &dict_bytes[a as usize..b as usize];
                                    if slice.len() > expected_len.saturating_sub(out.len()) {
                                        return Err("map exc dict overrun".to_string());
                                    }
                                    out.extend_from_slice(slice);
                                }
                                DecodedCol::TypedArith { tag, start, step } => {
                                    let x = start.wrapping_add((epos as i64).wrapping_mul(*step));
                                    format_typed_val(&mut out, x, *tag, 0, 0, &mut day_cache)?;
                                }
                                DecodedCol::Binary01(flags) => {
                                    let b = *flags.get(epos).ok_or_else(|| "map exc binary01 OOB".to_string())?;
                                    if out.len() >= expected_len {
                                        return Err("map exc binary01 overrun".to_string());
                                    }
                                    out.push(b);
                                }
                                DecodedCol::Typed { tag, low, high, values } => {
                                    let x = *values.get(epos).ok_or_else(|| "map exc typed OOB".to_string())?;
                                    format_typed_val(&mut out, x, *tag, *low, *high, &mut day_cache)?;
                                }
                                DecodedCol::NullableTyped {
                                    sentinel,
                                    mask,
                                    tag,
                                    low,
                                    high,
                                    values,
                                    val_pos,
                                } => {
                                    let m = *mask.get(epos).ok_or_else(|| "map exc ntyped mask OOB".to_string())?;
                                    if m == 0 {
                                        if sentinel.len() > expected_len.saturating_sub(out.len()) {
                                            return Err("map exc sent overrun".to_string());
                                        }
                                        out.extend_from_slice(sentinel);
                                    } else {
                                        let x = *values.get(*val_pos).ok_or_else(|| "map exc ntyped val OOB".to_string())?;
                                        *val_pos += 1;
                                        format_typed_val(&mut out, x, *tag, *low, *high, &mut day_cache)?;
                                    }
                                }
                                _ => return Err("unsupported map exc col".to_string()),
                            }
                            if out.len() > expected_len {
                                return Err("map exc output overrun".to_string());
                            }
                        }
                    }
                    _ => {
                        emit_col_cell(&mut cols, ci, row, &mut out, expected_len, &mut day_cache)?;
                    }
                }
                row_ranges[ci] = (cs, out.len());
            }
        }
        if row + 1 < rows || has_trailing_nl {
            if cr {
                if out.len() >= expected_len {
                    return Err("table cr overrun".to_string());
                }
                out.push(b'\r');
            }
            if out.len() >= expected_len {
                return Err("table nl overrun".to_string());
            }
            out.push(b'\n');
        }
    }

    if out.len() != expected_len {
        return Err("table_v2 output length mismatch".to_string());
    }
    Ok(out)
}
