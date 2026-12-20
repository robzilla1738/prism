//! Experimental PZS4. Fold wrapped lines, then learn short byte strings
//! independently for each file. Both streams are ordinary PZS3 frames.
use crate::{decompress_into_mt_limited, read_varint, write_varint, Error};

pub const MAGIC: [u8; 4] = *b"PZS\x04";
const ALPHABET: usize = 100;
const ESC: u8 = 255;
const WIDTH: usize = 16;
const MIN_LINE: usize = 64;
const INVALID: Error = Error::Corrupt("invalid text frame");

fn indent(line: &[u8]) -> usize {
    line.iter().take(WIDTH).take_while(|&&b| b == b' ').count()
}

// Each eligible original line has one record. Zero preserves a hard
// newline (or EOF), otherwise the record gives its width after indentation.
fn fold(data: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut body = Vec::with_capacity(data.len());
    let mut breaks = Vec::new();
    let mut lines = data.split(|&b| b == b'\n').peekable();
    let mut skip = 0;
    while let Some(line) = lines.next() {
        body.extend_from_slice(&line[skip..]);
        skip = 0;
        let pad = indent(line);
        if line.len() >= MIN_LINE && pad < WIDTH {
            let join = line.len() <= 128
                && lines
                    .peek()
                    .is_some_and(|next| next.len() > pad && indent(next) == pad);
            if join {
                breaks.push((line.len() - pad) as u8);
                body.push(b' ');
                skip = pad;
                continue;
            }
            breaks.push(0);
        }
        if lines.peek().is_some() {
            body.push(b'\n');
        }
    }
    // Sparse joins cost an extra frame and a second decode pass.
    if breaks.iter().filter(|&&b| b != 0).count() <= data.len() / 256 {
        body.clear();
        body.extend_from_slice(data);
        breaks.clear();
    }
    (body, breaks)
}

#[derive(Default, Clone, Copy)]
struct Symbol {
    bytes: [u8; WIDTH],
    len: usize,
}

#[derive(Default)]
struct Dictionary {
    entries: Vec<Symbol>,
    header: Vec<u8>,
}

impl Dictionary {
    fn literal(&mut self, value: u8) {
        let mut bytes = [0; WIDTH];
        bytes[0] = value;
        self.entries.push(Symbol { bytes, len: 1 });
        self.header.push(value);
    }

    fn pair(&mut self, left: u8, right: u8) -> Result<(), Error> {
        let mut a = *self.entries.get(left as usize).ok_or(INVALID)?;
        let b = self.entries.get(right as usize).ok_or(INVALID)?;
        let len = a.len + b.len;
        if len > WIDTH {
            return Err(INVALID);
        }
        a.bytes[a.len..len].copy_from_slice(&b.bytes[..b.len]);
        a.len = len;
        self.entries.push(a);
        self.header.extend([left, right]);
        Ok(())
    }

    fn train(input: &[u8]) -> Self {
        let mut counts = [0usize; 256];
        for &b in input {
            counts[b as usize] += 1;
        }
        let mut order: Vec<_> = (0..=255u8).collect();
        order.sort_by_key(|&b| std::cmp::Reverse(counts[b as usize]));
        let mut dict = Self::default();
        let mut map = [ESC; 256];
        for (i, &b) in order[..ALPHABET].iter().enumerate() {
            dict.literal(b);
            map[b as usize] = i as u8;
        }
        // Escapes block pair formation. Their payloads are only needed
        // during the final longest-match pass.
        let mut tokens: Vec<_> = input.iter().map(|&b| map[b as usize]).collect();
        let mut freq = vec![0u32; 1 << 16];
        let mut replace = vec![ESC; 1 << 16];
        while dict.entries.len() < ESC as usize {
            freq.fill(0);
            for w in tokens.windows(2) {
                freq[u16::from_be_bytes([w[0], w[1]]) as usize] += 1;
            }
            let mut best = [(0u32, 0usize); 2];
            for (i, &f) in freq.iter().enumerate() {
                if f < 32 || f <= best[1].0 {
                    continue;
                }
                let (a, b) = (i >> 8, i & 255);
                if a == 255 || b == 255 || dict.entries[a].len + dict.entries[b].len > WIDTH {
                    continue;
                }
                best[1] = (f, i);
                if f > best[0].0 {
                    best.swap(0, 1);
                }
            }
            if best[0].0 == 0 {
                break;
            }
            replace.fill(ESC);
            for (f, i) in best {
                if f == 0 || dict.entries.len() == 255 {
                    break;
                }
                replace[i] = dict.entries.len() as u8;
                dict.pair((i >> 8) as u8, i as u8).unwrap();
            }
            let mut p = 0;
            let mut i = 0;
            while i < tokens.len() {
                let a = tokens[i];
                let code = if i + 1 < tokens.len() {
                    replace[u16::from_be_bytes([a, tokens[i + 1]]) as usize]
                } else {
                    ESC
                };
                tokens[p] = if code == ESC { a } else { code };
                i += 1 + usize::from(code != ESC);
                p += 1;
            }
            tokens.truncate(p);
        }
        dict
    }

    fn tokenize(&self, mut data: &[u8]) -> Vec<u8> {
        let mut groups = vec![Vec::new(); 256];
        for (i, s) in self.entries.iter().enumerate() {
            groups[s.bytes[0] as usize].push(i);
        }
        for g in &mut groups {
            g.sort_by_key(|&i| std::cmp::Reverse(self.entries[i].len));
        }
        let mut out = Vec::with_capacity(data.len());
        while let Some(&b) = data.first() {
            if let Some(&i) = groups[b as usize].iter().find(|&&i| {
                let s = &self.entries[i];
                data.starts_with(&s.bytes[..s.len])
            }) {
                out.push(i as u8);
                data = &data[self.entries[i].len..];
            } else {
                out.extend([ESC, b]);
                data = &data[1..];
            }
        }
        out
    }
}

/// Compress one file. Small or binary inputs retain the ordinary LZX format.
pub fn compress(input: &[u8]) -> Vec<u8> {
    if input.len() < 16384 || input.iter().take(16384).any(|&b| b == 0) {
        return crate::compress(input, 22);
    }
    let (body, breaks) = fold(input);
    let dict = Dictionary::train(&body);
    let tokens = dict.tokenize(&body);
    if tokens.len() >= input.len() {
        return crate::compress(input, 22);
    }
    let side = if breaks.is_empty() {
        Vec::new()
    } else {
        crate::compress(&breaks, 22)
    };
    let mut out = MAGIC.to_vec();
    write_varint(&mut out, input.len() as u64);
    write_varint(&mut out, body.len() as u64);
    out.push(dict.entries.len() as u8);
    out.extend_from_slice(&dict.header);
    write_varint(&mut out, side.len() as u64);
    out.extend(side);
    out.extend(crate::compress(&tokens, 22));
    out
}

fn number(data: &[u8], pos: &mut usize, limit: usize) -> Result<usize, Error> {
    let n = read_varint(data, pos)?;
    if n > limit as u64 {
        return Err(Error::TooLarge);
    }
    Ok(n as usize)
}

// Locate newlines eight bytes at a time. Only the lowest matching
// byte is used, so carry into higher bytes cannot affect the result.
fn line_len(data: &[u8]) -> usize {
    let mut chunks = data.chunks_exact(8);
    let mut offset = 0;
    for chunk in &mut chunks {
        let x = u64::from_le_bytes(chunk.try_into().unwrap()) ^ 0x0a0a0a0a0a0a0a0a;
        let mask = x.wrapping_sub(0x0101010101010101) & !x & 0x8080808080808080;
        if mask != 0 {
            return offset + mask.trailing_zeros() as usize / 8;
        }
        offset += 8;
    }
    offset
        + chunks
            .remainder()
            .iter()
            .take_while(|&&b| b != b'\n')
            .count()
}

fn unfold(body: &[u8], breaks: &[u8], size: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(size);
    let mut widths = breaks.iter();
    let mut start = 0;
    let mut copied = 0;
    while start < body.len() {
        let end = start + line_len(&body[start..]);
        if end - start >= MIN_LINE {
            let pad = indent(&body[start..end]);
            let mut text = start + pad;
            while pad < WIDTH && end - text + pad >= MIN_LINE {
                let n = *widths.next().ok_or(INVALID)? as usize;
                if n == 0 {
                    break;
                }
                let at = text + n;
                if !(MIN_LINE..=128).contains(&(n + pad))
                    || at + 1 >= end
                    || body[at] != b' '
                    || out.len() + at - copied + 1 + pad > size
                {
                    return Err(INVALID);
                }
                out.extend_from_slice(&body[copied..at]);
                out.push(b'\n');
                out.extend_from_slice(&body[start..start + pad]);
                copied = at + 1;
                text = copied;
            }
        }
        start = end + 1;
    }
    if widths.next().is_some() || out.len() + body.len() - copied != size {
        return Err(INVALID);
    }
    out.extend_from_slice(&body[copied..]);
    Ok(out)
}

/// Decode a text frame, bounding both intermediate streams by the raw size.
pub fn decompress(data: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    if data.starts_with(&crate::MAGIC) {
        let mut out = Vec::new();
        decompress_into_mt_limited(data, &mut out, 1, limit)?;
        return Ok(out);
    }
    if !data.starts_with(&MAGIC) {
        return Err(INVALID);
    }
    let mut pos = 4;
    let size = number(data, &mut pos, limit.min(isize::MAX as usize - WIDTH))?;
    let body_len = number(data, &mut pos, size)?;
    let count = *data.get(pos).ok_or(INVALID)? as usize;
    pos += 1;
    if count < ALPHABET {
        return Err(INVALID);
    }
    let end = pos + ALPHABET + 2 * (count - ALPHABET);
    let header = data.get(pos..end).ok_or(INVALID)?;
    let mut dict = Dictionary::default();
    for &b in &header[..ALPHABET] {
        dict.literal(b);
    }
    for pair in header[ALPHABET..].chunks_exact(2) {
        dict.pair(pair[0], pair[1])?;
    }
    pos = end;
    let side_len = number(data, &mut pos, data.len())?;
    let side = data.get(pos..pos + side_len).ok_or(INVALID)?;
    let mut breaks = Vec::new();
    if side_len > 0 {
        decompress_into_mt_limited(side, &mut breaks, 1, size / MIN_LINE)?;
    }
    let mut tokens = Vec::new();
    decompress_into_mt_limited(&data[pos + side_len..], &mut tokens, 1, size)?;
    if body_len > tokens.len().saturating_mul(WIDTH) || size > body_len + breaks.len() * 15 {
        return Err(INVALID);
    }
    let mut body = vec![0; body_len + WIDTH];
    let mut cursor = 0;
    let mut lookup = [Symbol::default(); 256];
    lookup[..count].copy_from_slice(&dict.entries);
    let mut remaining = tokens.as_slice();
    while let Some(&first) = remaining.first() {
        if cursor >= body_len {
            return Err(INVALID);
        }
        // Batch common tokens. Each fixed-width store is covered by the
        // group budget, and the next store overwrites the unused suffix.
        if remaining.len() >= 8 && body_len - cursor >= 8 * WIDTH && !remaining[..8].contains(&ESC)
        {
            let mut valid = true;
            for &code in &remaining[..8] {
                let symbol = &lookup[code as usize];
                valid &= symbol.len != 0;
                body[cursor..cursor + WIDTH].copy_from_slice(&symbol.bytes);
                cursor += symbol.len;
            }
            if !valid {
                return Err(INVALID);
            }
            remaining = &remaining[8..];
        } else if first == ESC {
            body[cursor] = *remaining.get(1).ok_or(INVALID)?;
            cursor += 1;
            remaining = &remaining[2..];
        } else {
            let symbol = dict.entries.get(first as usize).ok_or(INVALID)?;
            body[cursor..cursor + WIDTH].copy_from_slice(&symbol.bytes);
            cursor += symbol.len;
            remaining = &remaining[1..];
        }
    }
    if cursor != body_len {
        return Err(INVALID);
    }
    body.truncate(body_len);
    if side.is_empty() {
        return Ok(body);
    }
    unfold(&body, &breaks, size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_breaks_and_escaped_bytes_roundtrip() {
        let mut input = Vec::new();
        for pad in [0, 1, 7, 15, 16] {
            for n in [63, 64, 65, 72, 80, 90, 96, 100, 127, 128, 129, 200] {
                for i in 0..15 {
                    input.extend(vec![b' '; pad]);
                    input.extend((0..n - pad).map(|j| b'a' + ((i + j) % 26) as u8));
                    input.push(b'\n');
                }
                input.extend_from_slice(b"\n\tshort\r\n");
            }
        }
        input.extend(0..=255);
        let (body, breaks) = fold(&input);
        assert!(!breaks.is_empty());
        assert_eq!(unfold(&body, &breaks, input.len()).unwrap(), input);
        let frame = compress(&input);
        assert!(frame.starts_with(&MAGIC));
        assert_eq!(decompress(&frame, input.len()).unwrap(), input);
        assert_eq!(decompress(&frame, input.len() - 1), Err(Error::TooLarge));
        assert!(decompress(&frame[..frame.len() - 1], input.len()).is_err());
        let mut trailing = frame.clone();
        trailing.push(0);
        assert!(decompress(&trailing, input.len()).is_err());
    }

    #[test]
    fn small_and_binary_inputs_use_v3() {
        for data in [vec![], b"hello".to_vec(), vec![0; 20_000]] {
            let frame = compress(&data);
            assert!(frame.starts_with(&crate::MAGIC));
            assert_eq!(decompress(&frame, data.len()).unwrap(), data);
        }
    }

    #[test]
    fn reject_malformed_dictionary_and_breaks() {
        let mut frame = MAGIC.to_vec();
        frame.extend([12, 12, 101]);
        frame.extend(0..100);
        frame.extend([100, 0]); // self-reference
        assert_eq!(decompress(&frame, 12), Err(INVALID));
        let line = [b'a'; 80];
        for widths in [&[][..], &[0, 0], &[80], &[1], &[64]] {
            assert!(unfold(&line, widths, 80).is_err());
        }
        let mut pos = 0;
        assert!(read_varint(&[255, 255, 255, 255, 255, 255, 255, 255, 255, 2], &mut pos).is_err());
    }
}
