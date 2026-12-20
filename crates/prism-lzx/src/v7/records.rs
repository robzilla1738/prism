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
    if s.is_empty() || s.len() > 15 {
        return None;
    }
    let neg = s[0] == b'-';
    let d = if neg { &s[1..] } else { s };
    if d.is_empty() || (d.len() > 1 && d[0] == b'0') {
        return None;
    }
    let mut n = 0i64;
    for &b in d {
        let digit = b.wrapping_sub(b'0');
        if digit > 9 {
            return None;
        }
        n = n * 10 + digit as i64;
    }
    if neg && n == 0 {
        return None;
    }
    Some(if neg { -n } else { n })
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

fn write_dec(out: &mut Vec<u8>, x: i64, low: u8, high: u8) {
    if x < 0 {
        out.push(b'-');
    }
    let mut n = x.unsigned_abs();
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
    out.extend_from_slice(&buf[pos..]);
}

fn encode_col(
    input: &[u8],
    col: &[(u32, u32)],
    prev_cols: &[Vec<(u32, u32)>],
    level: u8,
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
        if pcol.len() == col.len() && pcol.iter().zip(col.iter()).all(|(a, b)| cell(a) == cell(b)) {
            out.push(COL_COPY_PREV);
            out.push(pidx as u8);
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
    if col.len() >= 8 {
        let mut map: HashMap<&[u8], u32> = HashMap::new();
        let mut entries: Vec<&[u8]> = Vec::new();
        let mut ids = Vec::with_capacity(col.len());
        let mut ok = true;
        let mut prev_c: &[u8] = &[];
        let mut prev_id = 0u32;
        let mut have_prev = false;
        for r in col {
            let sl = cell(r);
            let id = if have_prev && sl == prev_c {
                prev_id
            } else if let Some(&id) = map.get(sl) {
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
            col_entropy::encode_bytes_scratch(&dict_blob, true, level >= 5, sc, &mut packed_dict);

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
    if input.len() < 256 || input.len() > u32::MAX as usize || input.contains(&0) {
        return None;
    }
    let sample = &input[..input.len().min(4096)];
    let mode = detect_mode(sample, sample.len() < input.len())?;

    let has_trailing_nl = input.ends_with(b"\n");
    let body = if has_trailing_nl {
        &input[..input.len() - 1]
    } else {
        input
    };
    let first_nl = body.iter().position(|&b| b == b'\n')?;
    let crlf = first_nl > 0 && body[first_nl - 1] == b'\r';

    let mut schemas: Vec<SchemaData> = Vec::new();
    let mut last_sid = 0usize;
    let mut schema_ids: Vec<u8> = Vec::new();
    let mut verbatim_lines = Vec::new();
    let mut lits_buf: Vec<&[u8]> = Vec::with_capacity(MAX_SLOTS + 1);
    let mut vals_buf: Vec<&[u8]> = Vec::with_capacity(MAX_SLOTS);
    let mut matched = 0usize;
    let mut total = 0usize;
    let base_ptr = input.as_ptr() as usize;

    for raw_line in body.split(|&b| b == b'\n') {
        if total >= MAX_LINES {
            return None;
        }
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
                schemas.push(SchemaData {
                    literals: lits_buf.iter().map(|s| s.to_vec()).collect(),
                    cols: vec![Vec::new(); vals_buf.len()],
                    rows: 0,
                });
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
                continue;
            }
        }

        // Verbatim line escape preserves 100% byte-exactness on anomalies/nested JSON/escapes.
        schema_ids.push(0);
        write_varint(&mut verbatim_lines, line.len() as u64);
        verbatim_lines.extend_from_slice(line);

        // Early bail-out if the first 64 lines fail to hit schemas cleanly.
        if total == 64 && matched * 10 < total * 7 {
            return None;
        }
    }

    if total < MIN_LINES || schemas.is_empty() || matched * 10 < total * 7 {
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
    Dict { bytes: Vec<u8>, offsets: Vec<(u32, u32)>, ids: Vec<u32> },
    Raw { bytes: Vec<u8>, pos: usize },
}

fn decode_col(
    data: &[u8],
    pos: &mut usize,
    rows: usize,
    col_idx: usize,
    expected_len: usize,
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
        DecCol::CopyPrev(src) => {
            let s = *src;
            if s >= ci {
                return Err("invalid forward copy".to_string());
            }
            return emit_dec_col(cols, s, row, out, expected_len, day_cache);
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
        DecCol::Raw { .. } => {}
    }
    if let DecCol::Raw { bytes, pos } = &mut cols[ci] {
        let len = usize::try_from(read_varint(bytes, pos)?).map_err(|_| "raw cell len overflow".to_string())?;
        let end = pos.checked_add(len).ok_or_else(|| "raw cell overflow".to_string())?;
        let sl = bytes.get(*pos..end).ok_or_else(|| "truncated raw cell".to_string())?;
        if sl.len() > expected_len.saturating_sub(start) {
            return Err("record raw overrun".to_string());
        }
        out.extend_from_slice(sl);
        *pos = end;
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
                emit_dec_col(&mut sd.cols, ci, r, &mut out, expected_len, &mut day_cache)?;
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
