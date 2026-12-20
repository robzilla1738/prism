//! PZS5: independent column predictors followed by one ordinary LZX frame.
//! Cells that cannot be represented exactly are kept as bytes.
use crate::{read_varint, write_varint, Error};

pub const MAGIC: [u8; 4] = *b"PZS\x05";
const BAD: Error = Error::Corrupt("table frame");
const MAX_COLUMNS: usize = 128;
const MAX_ROWS: usize = 1 << 21;
const MAX_CELLS: usize = 1 << 24;
const RAW: u8 = 0;
const NUMBER: u8 = 1;
const DATE: u8 = 2;
const MINUTE: u8 = 3;
const SECOND: u8 = 4;
const ISO: u8 = 5;
const CONSTANT: u8 = 6;
const QUOTED: u8 = 128;

fn integer(s: &[u8]) -> Option<i64> {
    if s.is_empty() || s.len() > 15 {
        return None;
    }
    let mut n = 0;
    for &b in s {
        if !b.is_ascii_digit() {
            return None;
        }
        n = n * 10 + (b - b'0') as i64;
    }
    Some(n)
}

fn decimal(s: &[u8]) -> Option<(i64, u8)> {
    let neg = s.starts_with(b"-");
    let s = &s[neg as usize..];
    if let [a, b'.', b, c, d] = s {
        if a.is_ascii_digit() && b.is_ascii_digit() && c.is_ascii_digit() && d.is_ascii_digit() {
            let n = i64::from(a - b'0') * 1000
                + i64::from(b - b'0') * 100
                + i64::from(c - b'0') * 10
                + i64::from(d - b'0');
            return (!neg || n != 0).then_some((if neg { -n } else { n }, 3));
        }
    }
    let point = s.iter().position(|&b| b == b'.').unwrap_or(s.len());
    if s.len() > 15 || (point > 1 && s[0] == b'0') {
        return None;
    }
    let mut value = integer(&s[..point])?;
    let mut scale = 0;
    if point < s.len() {
        let frac = &s[point + 1..];
        if frac.len() > 9 {
            return None;
        }
        scale = frac.len() as u8;
        value = value * 10i64.pow(scale as u32) + integer(frac)?;
    }
    if neg && value == 0 {
        return None;
    }
    Some((if neg { -value } else { value }, scale))
}

// A reversible mixed radix. Unused calendar dates need no special cases.
fn clock(s: &[u8], kind: u8) -> Option<i64> {
    if kind == ISO {
        if s.len() != 19 || s[10] != b'T' {
            return None;
        }
        let t = clock(&s[11..], SECOND)?;
        return (t < 86400).then_some(clock(&s[..10], DATE)? * 86400 + t);
    }
    let pair = |i: usize| integer(s.get(i..i + 2)?);
    if kind == SECOND {
        if s.len() != 8 || s[2] != b':' || s[5] != b':' || pair(3)? >= 60 || pair(6)? >= 60 {
            return None;
        }
        return Some(pair(0)? * 3600 + pair(3)? * 60 + pair(6)?);
    }
    if s.len() != if kind == DATE { 10 } else { 16 } || s[4] != b'-' || s[7] != b'-' {
        return None;
    }
    let m = pair(5)?;
    let d = pair(8)?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let day = (integer(&s[..4])? * 12 + m - 1) * 31 + d - 1;
    if kind == DATE {
        return Some(day);
    }
    if s[10] != b' ' || s[13] != b':' || pair(11)? >= 24 || pair(14)? >= 60 {
        return None;
    }
    Some(day * 1440 + pair(11)? * 60 + pair(14)?)
}

fn zig(n: i64) -> u64 {
    ((n << 1) ^ (n >> 63)) as u64
}
fn residuals(n: i64, prev: i64, delta: i64) -> [i64; 3] {
    [
        n,
        n.wrapping_sub(prev),
        n.wrapping_sub(prev).wrapping_sub(delta),
    ]
}

fn encode_column(cells: &[&[u8]], out: &mut Vec<u8>) -> Option<()> {
    if cells.iter().all(|c| *c == cells[0]) {
        out.push(CONSTANT);
        out.extend(cells[0]);
        return Some(());
    }
    fn unquote(s: &[u8]) -> Option<&[u8]> {
        s.strip_prefix(b"\"")?.strip_suffix(b"\"")
    }
    let quoted = unquote(cells[0]).is_some();
    let first = unquote(cells[0]).unwrap_or(cells[0]);
    let kind = match first.len() {
        8 if first[2] == b':' => SECOND,
        10 if first[4] == b'-' => DATE,
        16 if first[4] == b'-' => MINUTE,
        19 if first[10] == b'T' => ISO,
        _ => NUMBER,
    };
    let mut values = Vec::with_capacity(cells.len());
    let (mut low, mut high) = (9, 0);
    for &s in cells {
        let s = if quoted { unquote(s)? } else { s };
        let (x, scale) = if kind == NUMBER {
            decimal(s)?
        } else {
            (clock(s, kind)?, 0)
        };
        low = low.min(scale);
        high = high.max(scale);
        values.push((x, scale));
    }
    encode_values(
        values,
        kind | if quoted { QUOTED } else { 0 },
        low,
        high,
        out,
    )
}

fn encode_values(
    mut values: Vec<(i64, u8)>,
    tag: u8,
    low: u8,
    high: u8,
    out: &mut Vec<u8>,
) -> Option<()> {
    let mut scores = [0u64; 3];
    let (mut prev, mut delta) = (0, 0);
    for (x, scale) in &mut values {
        // Ensure the spelling (including trailing zeros) is recoverable.
        if *scale > low && *x % 10 == 0 {
            return None;
        }
        if *scale != high {
            *x = x.checked_mul(10i64.pow((high - *scale) as u32))?;
        }
        let r = residuals(*x, prev, delta);
        for i in 0..3 {
            scores[i] += (64 - zig(r[i]).leading_zeros()) as u64
        }
        prev = *x;
        delta = r[1];
    }
    let order = (0..3).min_by_key(|&i| scores[i])?;
    out.reserve(values.len() + 4);
    out.extend([tag, low, high, order as u8]);
    prev = 0;
    delta = 0;
    for (x, _) in values {
        let r = residuals(x, prev, delta);
        write_varint(out, zig(r[order]));
        prev = x;
        delta = r[1];
    }
    Some(())
}

// For timestamp/scalar series, skip the per-cell slice index. Emit the same
// column streams, falling back to general parsing on any layout change.
fn series(first: &[u8], mut data: &[u8], sep: u8, cr: bool) -> Option<Vec<u8>> {
    if !matches!(sep, b',' | b'\t') || data.get(16) != Some(&sep) || data.get(10) != Some(&b' ') {
        return None;
    }
    let capacity = (data.len() / 20).min(65536);
    let mut date = &data[..0];
    let mut midnight = 0;
    let mut times = Vec::with_capacity(capacity);
    let mut values = Vec::with_capacity(capacity);
    let (mut low, mut high) = (9, 0);
    while !data.is_empty() {
        if data.get(16) != Some(&sep) || times.len() >= MAX_ROWS {
            return None;
        }
        if &data[..10] != date {
            date = &data[..10];
            midnight = clock(date, DATE)? * 1440;
        }
        if data[10] != b' ' || data[13] != b':' {
            return None;
        }
        let hour = integer(&data[11..13])?;
        let minute = integer(&data[14..16])?;
        if hour >= 24 || minute >= 60 {
            return None;
        }
        let t = midnight + hour * 60 + minute;
        data = &data[17..];
        let end = data.iter().take(18).position(|&b| b == b'\n')?;
        let cell = &data[..end];
        let (x, scale) = decimal(if cr { cell.strip_suffix(b"\r")? } else { cell })?;
        times.push((t, 0));
        values.push((x, scale));
        low = low.min(scale);
        high = high.max(scale);
        data = &data[end + 1..];
    }
    if times.len() < 32
        || times.iter().all(|v| v == &times[0])
        || values.iter().all(|v| v == &values[0])
    {
        return None;
    }
    let mut raw = Vec::with_capacity(first.len() + 2 * times.len() + 32);
    write_varint(&mut raw, first.len() as u64);
    raw.extend(first);
    raw.extend([sep, cr as u8, 2]);
    write_varint(&mut raw, times.len() as u64);
    let mut stream = Vec::new();
    encode_values(times, MINUTE, 0, 0, &mut stream)?;
    write_varint(&mut raw, stream.len() as u64);
    raw.extend_from_slice(&stream);
    stream.clear();
    encode_values(values, NUMBER, low, high, &mut stream)?;
    write_varint(&mut raw, stream.len() as u64);
    raw.extend(stream);
    Some(raw)
}

fn transform(input: &[u8], quoted_csv: bool) -> Option<Vec<u8>> {
    let start = input.iter().position(|&b| b == b'\n')? + 1;
    let first = &input[..start];
    let sep = if first.contains(&b',') {
        b','
    } else if first.contains(&b'\t') {
        b'\t'
    } else {
        b' '
    };
    if quoted_csv && sep != b',' {
        return None;
    }
    let data = input[start..].strip_suffix(b"\n")?;
    let cr = data.ends_with(b"\r");
    if !quoted_csv {
        if let Some(raw) = series(first, &input[start..], sep, cr) {
            return Some(raw);
        }
    }
    let mut cols: Vec<Vec<&[u8]>> = Vec::new();
    for (row, line) in data.split(|&b| b == b'\n').enumerate() {
        let line = if cr { line.strip_suffix(b"\r")? } else { line };
        if row != 0 && !quoted_csv && sep != b' ' {
            let mut fields = line.split(|&b| b == sep);
            if row >= MAX_ROWS || (row + 1) * cols.len() > MAX_CELLS {
                return None;
            }
            for col in &mut cols {
                col.push(fields.next()?);
            }
            if fields.next().is_some() {
                return None;
            }
            continue;
        }
        let mut n = 0;
        let mut base = 0;
        let mut quoted = false;
        for i in 0..=line.len() {
            if quoted_csv && i < line.len() {
                if line[i] == b'"' {
                    quoted = !quoted;
                }
                if quoted {
                    continue;
                }
            }
            if i < line.len() && (line[i] != sep || (sep == b' ' && (i == 0 || line[i - 1] == sep)))
            {
                continue;
            }
            if row == 0 {
                if n >= MAX_COLUMNS {
                    return None;
                }
                cols.push(Vec::with_capacity(
                    (data.len() / (line.len() + 1)).min(8192),
                ));
            }
            cols.get_mut(n)?.push(&line[base..i]);
            base = i + 1;
            n += 1;
        }
        if quoted || n != cols.len() || row >= MAX_ROWS || (row + 1) * n > MAX_CELLS {
            return None;
        }
    }
    let rows = cols.first()?.len();
    if rows < 32 || cols.len() < 2 {
        return None;
    }
    let mut raw = Vec::new();
    write_varint(&mut raw, start as u64);
    raw.extend(first);
    raw.extend([sep, cr as u8, cols.len() as u8]);
    write_varint(&mut raw, rows as u64);
    let mut stream = Vec::with_capacity(rows + 4);
    for col in cols {
        stream.clear();
        if encode_column(&col, &mut stream).is_none() {
            stream.push(RAW);
            for cell in col {
                stream.extend(cell);
                stream.push(b'\n');
            }
        }
        write_varint(&mut raw, stream.len() as u64);
        raw.extend_from_slice(&stream);
    }
    (raw.len() <= input.len().saturating_mul(4)).then_some(raw)
}

/// Unsupported layouts use ordinary PZS3 without losing input bytes.
pub fn compress(input: &[u8]) -> Vec<u8> {
    // Retry irregular CSV with commas inside quoted fields kept as cell bytes.
    let Some(raw) = transform(input, false).or_else(|| {
        if input.contains(&b'"') {
            transform(input, true)
        } else {
            None
        }
    }) else {
        return crate::compress(input, 6);
    };
    let mut out = MAGIC.to_vec();
    write_varint(&mut out, input.len() as u64);
    out.extend(crate::compress(&raw, 6));
    out
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let data = self.0.get(..n).ok_or(BAD)?;
        self.0 = &self.0[n..];
        Ok(data)
    }
    #[inline]
    fn var(&mut self) -> Result<u64, Error> {
        if let Some((&v, rest)) = self.0.split_first() {
            if v < 128 {
                self.0 = rest;
                return Ok(v as u64);
            }
        }
        let mut pos = 0;
        let n = read_varint(self.0, &mut pos)?;
        self.take(pos)?;
        Ok(n)
    }
    fn len(&mut self) -> Result<usize, Error> {
        usize::try_from(self.var()?).map_err(|_| BAD)
    }
    fn block(&mut self) -> Result<&'a [u8], Error> {
        let n = self.len()?;
        self.take(n)
    }
}

const fn digits(n: usize) -> [u8; 2] {
    [b'0' + (n / 10) as u8, b'0' + (n % 10) as u8]
}

static MINUTES: [[u8; 5]; 1440] = {
    let mut times = [[0; 5]; 1440];
    let mut i = 0;
    while i < 1440 {
        let [a, b] = digits(i / 60);
        let [c, d] = digits(i % 60);
        times[i] = [a, b, b':', c, d];
        i += 1;
    }
    times
};

fn calendar(day: usize) -> [u8; 10] {
    let [a, b] = digits(day / 372 / 100);
    let [c, d] = digits(day / 372 % 100);
    let [e, f] = digits(day / 31 % 12 + 1);
    let [g, h] = digits(day % 31 + 1);
    [a, b, c, d, b'-', e, f, b'-', g, h]
}

fn pair(out: &mut Vec<u8>, n: i64) {
    debug_assert!((0..100).contains(&n));
    out.extend([b'0' + n as u8 / 10, b'0' + n as u8 % 10]);
}

fn time(out: &mut Vec<u8>, seconds: i64) {
    pair(out, seconds / 3600);
    out.push(b':');
    pair(out, seconds / 60 % 60);
    out.push(b':');
    pair(out, seconds % 60);
}

fn number(out: &mut Vec<u8>, mut n: u64, scale: usize) {
    // At most 20 decimal digits plus a decimal point.
    let mut buf = [0; 21];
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
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    out.extend_from_slice(&buf[pos..]);
}

struct Column<'a> {
    stream: Reader<'a>,
    constant: &'a [u8],
    quoted: bool,
    kind: u8,
    low: u8,
    high: u8,
    order: u8,
    prev: i64,
    delta: i64,
}
impl<'a> Column<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self, Error> {
        let mut stream = Reader(bytes);
        let tag = stream.take(1)?[0];
        let kind = tag & !QUOTED;
        let quoted = tag & QUOTED != 0;
        let constant = if kind == CONSTANT {
            stream.take(stream.0.len())?
        } else {
            &[]
        };
        let (low, high, order) = if kind == RAW || kind == CONSTANT {
            if quoted {
                return Err(BAD);
            }
            (0, 0, 0)
        } else {
            let meta = stream.take(3)?;
            if kind > ISO || meta[0] > meta[1] || meta[1] > 9 || meta[2] > 2 {
                return Err(BAD);
            }
            (meta[0], meta[1], meta[2])
        };
        Ok(Self {
            constant,
            quoted,
            stream,
            kind,
            low,
            high,
            order,
            prev: 0,
            delta: 0,
        })
    }
    #[inline]
    fn value(&mut self) -> Result<i64, Error> {
        let z = self.stream.var()?;
        let mut x = (z >> 1) as i64 ^ -((z & 1) as i64);
        if self.order > 0 {
            x = x.wrapping_add(self.prev)
        }
        if self.order == 2 {
            x = x.wrapping_add(self.delta)
        }
        self.delta = x.wrapping_sub(self.prev);
        self.prev = x;
        Ok(x)
    }

    #[inline]
    fn write_number(&self, out: &mut Vec<u8>, x: i64) {
        if x < 0 {
            out.push(b'-')
        }
        let mut n = x.unsigned_abs();
        if self.high == 3 && n < 10000 && (self.low == 3 || n % 10 != 0) {
            let [a, b] = digits(n as usize / 100);
            let [c, d] = digits(n as usize % 100);
            out.extend([a, b'.', b, c, d]);
            return;
        }
        if self.high == 0 && n < 100 {
            if n < 10 {
                out.push(b'0' + n as u8);
            } else {
                out.extend(digits(n as usize));
            }
            return;
        }
        let mut digits = self.high as usize;
        while digits > self.low as usize && n % 10 == 0 {
            digits -= 1;
            n /= 10;
        }
        number(out, n, digits);
    }

    fn emit(&mut self, out: &mut Vec<u8>, size: usize) -> Result<(), Error> {
        if self.kind == CONSTANT {
            if self.constant.len() > size.saturating_sub(out.len()) {
                return Err(BAD);
            }
            out.extend(self.constant);
            return Ok(());
        }
        if self.kind == RAW {
            let n = self.stream.0.iter().position(|&b| b == b'\n').ok_or(BAD)?;
            if n > size.saturating_sub(out.len()) {
                return Err(BAD);
            }
            out.extend(self.stream.take(n)?);
            self.stream.take(1)?;
            return Ok(());
        }
        if self.quoted {
            out.push(b'"');
        }
        let x = self.value()?;
        if self.kind == NUMBER {
            self.write_number(out, x);
        } else if self.kind == SECOND {
            if !(0..360000).contains(&x) {
                return Err(BAD);
            }
            time(out, x);
        } else {
            let day = match self.kind {
                DATE => x,
                ISO => x / 86400,
                _ => x / 1440,
            };
            if x < 0 || day >= 10000 * 12 * 31 {
                return Err(BAD);
            }
            out.extend_from_slice(&calendar(day as usize));
            if self.kind == MINUTE {
                out.push(b' ');
                out.extend_from_slice(&MINUTES[(x % 1440) as usize]);
            }
            if self.kind == ISO {
                out.push(b'T');
                time(out, x % 86400);
            }
        }
        if self.quoted {
            out.push(b'"');
        }
        Ok(())
    }
}

pub fn decompress(data: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    let mut raw = Vec::new();
    if data.starts_with(&crate::MAGIC) {
        crate::decompress_into_mt_limited(data, &mut raw, 1, limit)?;
        return Ok(raw);
    }
    let mut frame = Reader(data.strip_prefix(&MAGIC).ok_or(BAD)?);
    let size = frame.len()?;
    if size > limit {
        return Err(Error::TooLarge);
    }
    crate::decompress_into_mt_limited(frame.0, &mut raw, 1, size.saturating_mul(4))?;
    let mut input = Reader(&raw);
    let mut out = input.block()?.to_vec();
    let header = input.take(3)?;
    let (sep, cr, count) = (header[0], header[1], header[2] as usize);
    let rows = input.len()?;
    if !(2..=MAX_COLUMNS).contains(&count)
        || cr > 1
        || !(32..=MAX_ROWS).contains(&rows)
        || rows * count > MAX_CELLS.min(size)
    {
        return Err(BAD);
    }
    let mut columns = Vec::with_capacity(count);
    for _ in 0..count {
        columns.push(Column::new(input.block()?)?);
    }
    if !input.0.is_empty() {
        return Err(BAD);
    }
    out.reserve(size.saturating_sub(out.len()).min(8 << 20));
    let varying = columns
        .iter()
        .rposition(|c| c.kind != CONSTANT)
        .map_or(0, |i| i + 1);
    if varying >= 2
        && columns[0].kind == MINUTE
        && !columns[0].quoted
        && columns[1..varying]
            .iter()
            .all(|c| !c.quoted && c.kind == NUMBER)
    {
        let mut suffix = Vec::new();
        for col in &columns[varying..] {
            suffix.push(sep);
            suffix.extend_from_slice(col.constant);
        }
        if cr == 1 {
            suffix.push(b'\r');
        }
        suffix.push(b'\n');
        if suffix.len() > size / rows {
            return Err(BAD);
        }
        let columns = &mut columns[..varying];
        let mut stamp = [b' '; 17];
        stamp[16] = sep;
        let mut previous_day = -1;
        for _ in 0..rows {
            let t = columns[0].value()?;
            let day = t / 1440;
            if t < 0 || day >= 10000 * 372 {
                return Err(BAD);
            }
            if day != previous_day {
                stamp[..10].copy_from_slice(&calendar(day as usize));
                previous_day = day;
            }
            stamp[11..16].copy_from_slice(&MINUTES[(t % 1440) as usize]);
            out.extend_from_slice(&stamp);
            let x = columns[1].value()?;
            columns[1].write_number(&mut out, x);
            for col in &mut columns[2..] {
                out.push(sep);
                let x = col.value()?;
                col.write_number(&mut out, x);
            }
            if suffix.len() == 1 {
                out.push(b'\n');
            } else {
                if suffix.len() > size.saturating_sub(out.len()) {
                    return Err(BAD);
                }
                out.extend_from_slice(&suffix);
            }
            if out.len() > size {
                return Err(BAD);
            }
        }
    } else {
        for _ in 0..rows {
            for (i, c) in columns.iter_mut().enumerate() {
                if i > 0 {
                    out.push(sep)
                }
                c.emit(&mut out, size)?;
                if out.len() > size {
                    return Err(BAD);
                }
            }
            if cr == 1 {
                out.push(b'\r')
            }
            out.push(b'\n');
        }
    }
    if out.len() != size || columns.iter().any(|c| !c.stream.0.is_empty()) {
        return Err(BAD);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(data: &[u8], magic: &[u8]) -> Vec<u8> {
        let frame = compress(data);
        assert!(frame.starts_with(magic));
        assert_eq!(decompress(&frame, data.len()).unwrap(), data);
        assert!(decompress(&frame, data.len() - 1).is_err());
        frame
    }

    #[test]
    fn quoted_clocks_and_exact_decimals() {
        let mut data = String::from("site,timestamp,date,time,minute,reading,id,flag\r\n");
        for i in 0..60 {
            data.push_str(&format!(
                "\"a\",\"2024-02-29T23:59:{i:02}\",2024-03-{:02},98:59:{i:02},2024-03-01 00:{i:02},\"{}\",{i:03},{}\r\n",
                i%31+1,
                ["0.0","1.2","-3.45","0.001"][i%4],
                ["","-0","1e4","2.00"][i%4]
            ));
        }
        let frame = round_trip(data.as_bytes(), &MAGIC);
        for n in 0..frame.len() {
            assert!(decompress(&frame[..n], data.len()).is_err());
        }
    }

    #[test]
    fn preserve_noncanonical_and_binary_fields() {
        for sep in ["  ", "\t", ","] {
            let mut data = vec![0xff, sep.as_bytes()[0], b'x', b'\n'];
            for i in 0..80 {
                data.extend(
                    format!(
                        "{i}{sep}{}{sep}{}{sep}{}{sep}{}\n",
                        ["0", "1.0", "-0.0", "001"][i % 4],
                        ["2024-03-01T24:00:00", "2024-03-01T01:59:59"][i % 2],
                        ["999999999999999", "0.000000001"][i % 2],
                        ["1.20", "2.3"][i % 2]
                    )
                    .bytes(),
                );
            }
            round_trip(&data, &MAGIC);
        }
        for data in [b"\x00\xff".as_slice(), b"a,b\n1,2", b"a,b\n1,2\n3,4,5\n"] {
            round_trip(data, &crate::MAGIC);
        }
    }

    #[test]
    fn commas_and_escaped_quotes_inside_fields() {
        let mut data = String::from("id,description,code\n");
        for i in 0..40 {
            let description = if i % 2 == 0 { r#""a,""b,c""""# } else { "d" };
            data.push_str(&format!("{i},{description},1\n"));
        }
        assert!(transform(data.as_bytes(), false).is_none());
        round_trip(data.as_bytes(), &MAGIC);
        data.push_str("40,\"unclosed,1\n");
        round_trip(data.as_bytes(), &crate::MAGIC);
    }

    #[test]
    fn series_matches_general_transform() {
        for ending in ["\n", "\r\n"] {
            for sep in [",", "\t"] {
                let header = format!("time{sep}reading{ending}");
                let mut data = header.clone();
                for i in 0..1440 {
                    let x = ["1.002", "-0.125", "-9.999", "2.0", "10.58", "0.001"][i % 6];
                    data.push_str(&format!(
                        "2024-02-29 {:02}:{:02}{sep}{x}{ending}",
                        i / 60,
                        i % 60
                    ));
                }
                data.push_str(&format!("2024-03-01 00:00{sep}3.7{ending}"));
                let bytes = data.as_bytes();
                let raw = series(
                    header.as_bytes(),
                    &bytes[header.len()..],
                    sep.as_bytes()[0],
                    ending.len() == 2,
                )
                .unwrap();
                if sep == "," {
                    assert_eq!(raw, transform(bytes, true).unwrap());
                }
                round_trip(bytes, &MAGIC);
                for bad in ["2024-01-01 24:00", "2024-01-01 12:60", "2024-13-01 12:00"] {
                    let mixed = format!("{data}{bad}{sep}0.0{ending}");
                    round_trip(mixed.as_bytes(), &MAGIC);
                }
            }
        }
    }

    #[test]
    fn multiple_readings_with_constant_suffix() {
        let mut data = String::from("timestamp,x,y,unit,flag\r\n");
        for i in 0..60 {
            data.push_str(&format!("2024-01-01 00:{i:02},{i},-{i}.120,unit,\r\n"));
        }
        round_trip(data.as_bytes(), &MAGIC);
    }

    #[test]
    fn reject_invalid_column_headers_and_expansion() {
        for data in [
            &[127, 0, 0, 0][..],
            &[NUMBER, 0, 10, 0],
            &[NUMBER, 2, 1, 0],
            &[DATE, 0, 0, 3],
            &[QUOTED | RAW],
        ] {
            assert!(Column::new(data).is_err());
        }
        let mut col = Column::new(&[CONSTANT, 1, 2, 3]).unwrap();
        let mut out = Vec::new();
        col.emit(&mut out, 5).unwrap();
        assert!(col.emit(&mut out, 5).is_err());
        assert_eq!(out.len(), 3);
    }
}
