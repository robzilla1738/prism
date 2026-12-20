//! PZS6 = magic followed by one PZS3 frame of the same decoded length as
//! the source. The original header determines the reversible pixel layout.
//! Pixel planes precede any row padding. Headers and trailers stay intact.
use crate::{decompress_into_mt_limited, Error};

pub const MAGIC: [u8; 4] = *b"PZS\x06";
const LEVEL: i32 = 6;
const INVALID: Error = Error::Corrupt("invalid raster");

struct Raster {
    start: usize,
    width: usize,
    height: usize,
    channels: usize,
    stride: usize,
}

fn number(data: &[u8], pos: &mut usize) -> Option<usize> {
    loop {
        match data.get(*pos)? {
            b'#' => *pos += data[*pos..].iter().position(|&b| b == b'\n')? + 1,
            b if b.is_ascii_whitespace() => *pos += 1,
            _ => break,
        }
    }
    let start = *pos;
    let mut n = 0usize;
    while let Some(b) = data.get(*pos).filter(|b| b.is_ascii_digit()) {
        n = n.checked_mul(10)?.checked_add((b - b'0') as usize)?;
        *pos += 1;
    }
    (*pos > start && n > 0).then_some(n)
}

impl Raster {
    fn parse(data: &[u8]) -> Option<Self> {
        match data.get(..2)? {
            b"P5" | b"P6" => Self::pnm(data),
            b"BM" => Self::bmp(data),
            _ => None,
        }
    }

    fn pnm(data: &[u8]) -> Option<Self> {
        if !data.get(2)?.is_ascii_whitespace() {
            return None;
        }
        let channels = if data[1] == b'5' { 1 } else { 3 };
        let mut start = 2;
        let width = number(data, &mut start)?;
        let height = number(data, &mut start)?;
        if number(data, &mut start)? > 255 || !data.get(start)?.is_ascii_whitespace() {
            return None;
        }
        let stride = width.checked_mul(channels)?;
        let size = stride.checked_mul(height)?;
        // A whitespace byte may itself be the first pixel. Accept CRLF
        // only when the declared geometry leaves exactly two header bytes.
        let end = data.len().checked_sub(size)?;
        if end != start + 1 && data.get(start..end)? != b"\r\n" {
            return None;
        }
        Some(Self {
            start: end,
            width,
            height,
            channels,
            stride,
        })
    }

    fn bmp(data: &[u8]) -> Option<Self> {
        let header = data.get(..54)?;
        let field = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
        let start = field(10) as usize;
        let dib = field(14) as usize;
        if dib < 40 || start < dib.checked_add(14)? || header[26..28] != [1, 0] || field(30) != 0 {
            return None;
        }
        let width = usize::try_from(field(18) as i32).ok()?;
        let height = (field(22) as i32).unsigned_abs() as usize;
        let channels = match u16::from_le_bytes([header[28], header[29]]) {
            8 => 1,
            24 => 3,
            32 => 4,
            _ => return None,
        };
        let stride = width.checked_mul(channels)?.checked_add(3)? & !3;
        if width == 0 || height == 0 || start.checked_add(stride.checked_mul(height)?)? > data.len()
        {
            return None;
        }
        Some(Self {
            start,
            width,
            height,
            channels,
            stride,
        })
    }

    fn encode(&self, data: &[u8]) -> Vec<u8> {
        let mut out = data[..self.start].to_vec();
        out.reserve_exact(data.len() - self.start);
        let end = self.start + self.stride * self.height;
        let rows = data[self.start..end].chunks_exact(self.stride);
        let used = self.width * self.channels;
        for channel in 0..self.channels {
            let plane = out.len();
            for row in rows.clone() {
                for pixel in row[..used].chunks_exact(self.channels) {
                    // Both BGR and RGB store green in the middle.
                    let value = if self.channels >= 3 && matches!(channel, 0 | 2) {
                        pixel[channel].wrapping_sub(pixel[1]).wrapping_add(128)
                    } else {
                        pixel[channel]
                    };
                    out.push(value);
                }
            }
            let samples = &mut out[plane..];
            // Reverse traversal keeps all three predictor inputs intact.
            for i in (0..samples.len()).rev() {
                let delta = samples[i].wrapping_sub(predict(samples, i, self.width));
                samples[i] = (delta << 1) ^ ((delta as i8 >> 7) as u8);
            }
        }
        for row in rows {
            out.extend_from_slice(&row[used..]);
        }
        out.extend_from_slice(&data[end..]);
        out
    }

    fn decode(&self, data: &mut [u8]) {
        let area = self.width * self.height;
        let used = self.width * self.channels;
        let body = &mut data[self.start..][..self.stride * self.height];
        let planes = &mut body[..area * self.channels];
        for plane in planes.chunks_exact_mut(area) {
            for i in 0..area {
                let delta = (plane[i] >> 1) ^ (0u8.wrapping_sub(plane[i] & 1));
                plane[i] = predict(plane, i, self.width).wrapping_add(delta);
            }
        }
        if self.channels == 1 && self.stride == used {
            return;
        }
        let mut pixels = Vec::with_capacity(body.len());
        let (planes, padding) = body.split_at(area * self.channels);
        for y in 0..self.height {
            for i in y * self.width..(y + 1) * self.width {
                if self.channels == 1 {
                    pixels.push(planes[i]);
                } else {
                    let green = planes[area + i];
                    let bias = green.wrapping_sub(128);
                    pixels.push(planes[i].wrapping_add(bias));
                    pixels.push(green);
                    pixels.push(planes[2 * area + i].wrapping_add(bias));
                    if self.channels == 4 {
                        pixels.push(planes[3 * area + i]);
                    }
                }
            }
            let pad = self.stride - used;
            pixels.extend_from_slice(&padding[y * pad..(y + 1) * pad]);
        }
        body.copy_from_slice(&pixels);
    }
}

// Median edge predictor, clamped to the range of the two neighbours.
#[inline]
fn predict(plane: &[u8], i: usize, width: usize) -> u8 {
    if i < width {
        return if i == 0 { 0 } else { plane[i - 1] };
    }
    let up = plane[i - width] as i16;
    if i % width == 0 {
        return up as u8;
    }
    let left = plane[i - 1] as i16;
    let corner = plane[i - width - 1] as i16;
    (left + up - corner).clamp(left.min(up), left.max(up)) as u8
}

pub fn compress(input: &[u8]) -> Vec<u8> {
    let ordinary = crate::compress(input, LEVEL);
    let Some(layout) = Raster::parse(input) else {
        return ordinary;
    };
    let filtered = crate::compress(&layout.encode(input), LEVEL);
    if filtered.len() + MAGIC.len() >= ordinary.len() {
        return ordinary;
    }
    let mut frame = Vec::with_capacity(MAGIC.len() + filtered.len());
    frame.extend_from_slice(&MAGIC);
    frame.extend_from_slice(&filtered);
    frame
}

pub fn decompress(data: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    let inner = data.strip_prefix(&MAGIC);
    decompress_into_mt_limited(inner.unwrap_or(data), &mut out, 1, limit)?;
    if inner.is_some() {
        Raster::parse(&out).ok_or(INVALID)?.decode(&mut out);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_transform(data: &[u8]) {
        let encoded = Raster::parse(data).unwrap().encode(data);
        assert_eq!(encoded.len(), data.len());
        let mut restored = encoded;
        Raster::parse(&restored).unwrap().decode(&mut restored);
        assert_eq!(restored, data);
    }

    #[test]
    fn netpbm_comments_and_whitespace_pixels() {
        check_transform(b"P5\n# comment\n1 4\n255\n\n #\xff");
        check_transform(b"P5\n2 1\n255\r\n#");
        check_transform(b"P6\r\n2 1\r\n255\r\n\n\x01\xfe#\x80\xff");
    }

    #[test]
    fn bmp_preserves_padding_alpha_and_trailers() {
        for channels in [1u8, 3, 4] {
            let mut bmp = vec![0; 54];
            bmp[..2].copy_from_slice(b"BM");
            bmp[10] = 54;
            bmp[14] = 40;
            bmp[18] = 7;
            bmp[22..26].copy_from_slice(&(-5i32).to_le_bytes());
            bmp[26] = 1;
            bmp[28] = channels * 8;
            let stride = (7 * channels + 3) & !3;
            bmp.extend((0..5 * stride).map(|v| v.wrapping_mul(73)));
            bmp.extend_from_slice(b"trailer");
            check_transform(&bmp);
        }
    }

    #[test]
    fn tiny_image_uses_smaller_ordinary_frame() {
        let image = b"P5\n1 1\n255\n\x81";
        let frame = compress(image);
        assert_eq!(frame, crate::compress(image, LEVEL));
        assert_eq!(decompress(&frame, image.len()).unwrap(), image);
    }

    #[test]
    fn rejects_invalid_geometry_and_limits_before_unfiltering() {
        let mut frame = MAGIC.to_vec();
        let raw = b"P5\n2 2\n255\n1234";
        frame.extend(crate::compress(raw, 1));
        assert_eq!(decompress(&frame, raw.len() - 1), Err(Error::TooLarge));
        frame.push(0);
        assert!(decompress(&frame, raw.len()).is_err());
        for input in [
            b"P5\n999999999999999999999999 2\n255\n".as_slice(),
            b"P6\n2 2\n255\nabc",
            b"P5\n0 2\n255\n",
            b"P5\n1 1\n65535\nxx",
            b"BM",
        ] {
            let packed = compress(input);
            assert!(packed.starts_with(&crate::MAGIC));
            assert_eq!(decompress(&packed, input.len()).unwrap(), input);
            let mut invalid = MAGIC.to_vec();
            invalid.extend(packed);
            assert_eq!(decompress(&invalid, input.len()), Err(INVALID));
        }
    }
}
