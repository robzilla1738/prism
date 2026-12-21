//! Single-pass reversible raster codec for PZS v7 (PGM P5, PPM P6, BMP 8/24/32, TGA 8/24/32).
//! Uses a stack-only tile probe to pick Palette+2D-RLE+rANS (<=256 colors) or single-pass
//! color-transform + spatial-predictor + gradient-context Golomb-Rice with flat run mode (no LZ77).
#![forbid(unsafe_code)]

const MODE_PALETTE: u8 = 1;
const MODE_CONT: u8 = 2;
const MODE_FAST_RANS: u8 = 3;
const MODE_PAL_CTX: u8 = 4;
const MODE_CONT_RANS: u8 = 5;
const MODE_PNM16: u8 = 6;
const MODE_FAST_HUFF: u8 = 7;
const MODE_CONT_RAW: u8 = 8;
const MODE_FAST_UP: u8 = 9;
const MODE_PNM16_FAST: u8 = 10;
const MODE_PFM: u8 = 11;
const MODE_BMP_IDX: u8 = 12;
const MODE_PIX_CACHE: u8 = 13;

const CT_NONE: u8 = 0;
const CT_SUB_GREEN: u8 = 1;
const CT_YCGCO: u8 = 2;
const CT_SUB_RED: u8 = 3;
const CT_SUB_BLUE: u8 = 4;
const CT_GRAY_DUP: u8 = 5;

const PRED_LEFT: u8 = 0;
const PRED_UP: u8 = 1;
const PRED_AVG: u8 = 2;
const PRED_PAETH: u8 = 3;
const PRED_MED: u8 = 4;

const MAX_DIM: usize = 65_536;
const MAX_TRAILER_OR_HEADER: usize = 64 << 20;
const J_TABLE: [u8; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15,
];
const NUM_CTX: usize = 32;

// ---------- varints & geometry ----------

#[inline]
fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *data.get(*pos).ok_or_else(|| "truncated varint".to_string())?;
        *pos += 1;
        if shift >= 64 || (shift == 63 && b > 1) || (b == 0 && shift > 0) {
            return Err("invalid varint".to_string());
        }
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
        shift += 7;
    }
}

#[inline]
fn read_len(data: &[u8], pos: &mut usize) -> Result<usize, String> {
    usize::try_from(read_varint(data, pos)?).map_err(|_| "varint len overflow".to_string())
}

#[inline]
fn take_slice<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], String> {
    let end = (*pos).checked_add(len).ok_or_else(|| "slice len overflow".to_string())?;
    let s = data.get(*pos..end).ok_or_else(|| "truncated slice".to_string())?;
    *pos = end;
    Ok(s)
}

#[derive(Clone, Copy)]
struct Layout {
    start: usize,
    end: usize,
    width: usize,
    height: usize,
    channels: usize,
    stride: usize,
    is_bmp: bool,
}

fn pnm_number(data: &[u8], pos: &mut usize) -> Option<usize> {
    loop {
        match *data.get(*pos)? {
            b'#' => *pos += data[*pos..].iter().position(|&b| b == b'\n')? + 1,
            b if b.is_ascii_whitespace() => *pos += 1,
            _ => break,
        }
    }
    let start = *pos;
    let mut n = 0usize;
    while let Some(&b) = data.get(*pos).filter(|b| b.is_ascii_digit()) {
        n = n.checked_mul(10)?.checked_add((b - b'0') as usize)?;
        *pos += 1;
    }
    (*pos > start && n > 0 && n <= MAX_DIM).then_some(n)
}

impl Layout {
    fn parse(data: &[u8]) -> Option<Self> {
        if data.len() >= 10 && matches!(&data[..2], b"P5" | b"P6") {
            return Self::pnm(data);
        }
        if data.len() >= 26 && &data[..2] == b"BM" {
            return Self::bmp(data);
        }
        if data.len() >= 64 && matches!(&data[..4], b"II\x2A\x00" | b"MM\x00\x2A") {
            return Self::tiff(data);
        }
        if data.len() >= 18 {
            return Self::tga(data);
        }
        None
    }

    fn pnm(data: &[u8]) -> Option<Self> {
        if !data.get(2)?.is_ascii_whitespace() {
            return None;
        }
        let channels = if data[1] == b'5' { 1 } else { 3 };
        let mut pos = 2;
        let width = pnm_number(data, &mut pos)?;
        let height = pnm_number(data, &mut pos)?;
        let maxval = pnm_number(data, &mut pos)?;
        if maxval > 255 || !data.get(pos)?.is_ascii_whitespace() {
            return None;
        }
        let stride = width.checked_mul(channels)?;
        let size = stride.checked_mul(height)?;
        let end_hdr = data.len().checked_sub(size)?;
        if end_hdr != pos + 1 && data.get(pos..end_hdr)? != b"\r\n" {
            return None;
        }
        Some(Self {
            start: end_hdr,
            end: data.len(),
            width,
            height,
            channels,
            stride,
            is_bmp: false,
        })
    }

    fn bmp(data: &[u8]) -> Option<Self> {
        let u32_le = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
        let start = u32_le(10) as usize;
        let dib = u32_le(14) as usize;
        if dib == 12 {
            // OS/2 BITMAPCOREHEADER (12 bytes): total header >= 26.
            if data.len() < 26 || start < 26 || data[22..24] != [1, 0] {
                return None;
            }
            let w_px = u16::from_le_bytes([data[18], data[19]]) as usize;
            let height = u16::from_le_bytes([data[20], data[21]]) as usize;
            let bpp = u16::from_le_bytes([data[24], data[25]]);
            if w_px == 0 || height == 0 || w_px > MAX_DIM || height > MAX_DIM {
                return None;
            }
            let (width, channels, stride) = match bpp {
                4 => {
                    let rb = (w_px + 1) / 2;
                    let st = (rb + 3) & !3;
                    (st, 1, st)
                }
                8 => (w_px, 1, (w_px + 3) & !3),
                24 => (w_px, 3, (w_px.checked_mul(3)?.checked_add(3)?) & !3),
                _ => return None,
            };
            let end = start.checked_add(stride.checked_mul(height)?)?;
            if end > data.len() {
                return None;
            }
            return Some(Layout { start, end, width, height, channels, stride, is_bmp: true });
        }
        if data.len() < 54 || dib < 40 || start < dib.checked_add(14)? || data[26..28] != [1, 0] {
            return None;
        }
        let comp = u32_le(30);
        let bpp = u16::from_le_bytes([data[28], data[29]]);
        // Support BI_RGB (0) and BI_BITFIELDS (3) for 32-bit uncompressed RGBA.
        if !(comp == 0 || (comp == 3 && bpp == 32)) {
            return None;
        }
        let w_px = usize::try_from(u32_le(18) as i32).ok()?;
        let height = (u32_le(22) as i32).unsigned_abs() as usize;
        if w_px == 0 || height == 0 || w_px > MAX_DIM || height > MAX_DIM {
            return None;
        }
        let (width, channels, stride) = match bpp {
            4 => {
                let st = (((w_px + 1) / 2) + 3) & !3;
                (st, 1, st)
            }
            8 => (w_px, 1, (w_px + 3) & !3),
            24 => (w_px, 3, (w_px.checked_mul(3)?.checked_add(3)?) & !3),
            32 => (w_px, 4, w_px.checked_mul(4)?),
            _ => return None,
        };
        let end = start.checked_add(stride.checked_mul(height)?)?;
        if end > data.len() {
            return None;
        }
        Some(Layout { start, end, width, height, channels, stride, is_bmp: true })
    }

    fn tga(data: &[u8]) -> Option<Self> {
        // Conservative TGA detection: uncompressed true-color (2) or grayscale (3), no colormap.
        let id_len = data[0] as usize;
        let cmap_type = data[1];
        let img_type = data[2];
        if cmap_type != 0 || !matches!(img_type, 2 | 3) {
            return None;
        }
        // Colormap spec bytes must be 0 when cmap_type == 0.
        if data[3..8] != [0, 0, 0, 0, 0] {
            return None;
        }
        let width = u16::from_le_bytes([data[12], data[13]]) as usize;
        let height = u16::from_le_bytes([data[14], data[15]]) as usize;
        let bpp = data[16];
        let desc = data[17];
        if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM {
            return None;
        }
        // Reject unused descriptor bits (bit 6..7) and mismatched bpp/type.
        if desc & 0xC0 != 0 {
            return None;
        }
        let channels = match (img_type, bpp) {
            (3, 8) => 1,
            (2, 24) => 3,
            (2, 32) => 4,
            _ => return None,
        };
        let start = 18usize.checked_add(id_len)?;
        let stride = width.checked_mul(channels)?;
        let body = stride.checked_mul(height)?;
        let end = start.checked_add(body)?;
        if end > data.len() {
            return None;
        }
        // Require either exact length or standard TGA v2 footer to avoid false hits on raw data.
        let tail = data.len() - end;
        let has_footer = tail >= 26 && &data[data.len() - 18..data.len() - 2] == b"TRUEVISION-XFILE";
        if tail != 0 && !has_footer {
            return None;
        }
        Some(Self {
            start,
            end,
            width,
            height,
            channels,
            stride,
            is_bmp: false,
        })
    }

    /// Strict baseline uncompressed chunky 8-bit TIFF parser (`II*\0`/`MM\0*`, single IFD,
    /// `Compression=1`, `PlanarConfig=1`, contiguous strips, `spp ∈ {1, 3, 4}`, `bps == 8`).
    fn tiff(data: &[u8]) -> Option<Self> {
        let le = match data.get(..4)? {
            b"II\x2A\x00" => true,
            b"MM\x00\x2A" => false,
            _ => return None,
        };
        let ru16 = |o: usize| -> Option<u16> {
            let s: [u8; 2] = data.get(o..o + 2)?.try_into().ok()?;
            Some(if le { u16::from_le_bytes(s) } else { u16::from_be_bytes(s) })
        };
        let ru32 = |o: usize| -> Option<u32> {
            let s: [u8; 4] = data.get(o..o + 4)?.try_into().ok()?;
            Some(if le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
        };
        let read_ints = |ty: u16, cnt: usize, val_off: usize| -> Option<Vec<usize>> {
            if cnt == 0 || cnt > 4096 {
                return None;
            }
            let esz = match ty {
                3 => 2usize,
                4 => 4usize,
                _ => return None,
            };
            let tot = cnt.checked_mul(esz)?;
            let base = if tot <= 4 { val_off } else { ru32(val_off)? as usize };
            if base.checked_add(tot)? > data.len() {
                return None;
            }
            let mut out = Vec::with_capacity(cnt);
            for i in 0..cnt {
                let v = if ty == 3 { ru16(base + i * 2)? as usize } else { ru32(base + i * 4)? as usize };
                out.push(v);
            }
            Some(out)
        };

        let ifd = ru32(4)? as usize;
        if ifd < 8 {
            return None;
        }
        let n = ru16(ifd)? as usize;
        if n == 0 || n > 128 {
            return None;
        }
        let next_ifd_off = ifd.checked_add(2)?.checked_add(n.checked_mul(12)?)?;
        // Single-page TIFF only (multi-page TIFFs such as masks stay on LZ/BWT).
        if ru32(next_ifd_off)? != 0 {
            return None;
        }
        let mut width: Option<usize> = None;
        let mut height: Option<usize> = None;
        let mut comp: Option<usize> = None;
        let mut spp: usize = 1;
        let mut planar: usize = 1;
        let mut bps_info: Option<(u16, usize, usize)> = None;
        let mut offs_info: Option<(u16, usize, usize)> = None;
        let mut bcs_info: Option<(u16, usize, usize)> = None;
        for i in 0..n {
            let e = ifd + 2 + i * 12;
            let tag = ru16(e)?;
            let ty = ru16(e + 2)?;
            let cnt = ru32(e + 4)? as usize;
            let vo = e + 8;
            match tag {
                256 => width = Some(*read_ints(ty, 1, vo)?.first()?),
                257 => height = Some(*read_ints(ty, 1, vo)?.first()?),
                258 => bps_info = Some((ty, cnt, vo)),
                259 => comp = Some(*read_ints(ty, 1, vo)?.first()?),
                273 => offs_info = Some((ty, cnt, vo)),
                277 => spp = *read_ints(ty, 1, vo)?.first()?,
                279 => bcs_info = Some((ty, cnt, vo)),
                284 => planar = *read_ints(ty, 1, vo)?.first()?,
                322 | 323 => return None, // tiled TIFFs rejected
                _ => {}
            }
        }
        if comp != Some(1) || planar != 1 || !matches!(spp, 1 | 3 | 4) {
            return None;
        }
        let w = width?;
        let h = height?;
        if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM {
            return None;
        }
        let (bt, bc, bv) = bps_info?;
        if bc != spp {
            return None;
        }
        let bps = read_ints(bt, bc, bv)?;
        if !bps.iter().all(|&b| b == 8) {
            return None;
        }
        let (ot, oc, ov) = offs_info?;
        let (ct, cc, cv) = bcs_info?;
        if oc != cc || oc == 0 {
            return None;
        }
        let offs = read_ints(ot, oc, ov)?;
        let bcs = read_ints(ct, cc, cv)?;
        let start = offs[0];
        let mut cursor = start;
        for (&o, &c) in offs.iter().zip(&bcs) {
            if o != cursor {
                return None; // non-contiguous strips rejected
            }
            cursor = cursor.checked_add(c)?;
        }
        let stride = w.checked_mul(spp)?;
        let expected_body = stride.checked_mul(h)?;
        if cursor.checked_sub(start)? != expected_body || cursor > data.len() {
            return None;
        }
        Some(Self {
            start,
            end: cursor,
            width: w,
            height: h,
            channels: spp,
            stride,
            is_bmp: false,
        })
    }
}

#[derive(Clone, Copy)]
struct PfmLayout {
    start: usize,
    width: usize,
    height: usize,
    channels: usize, // 1 = Pf (grayscale f32), 3 = PF (RGB f32)
}

impl PfmLayout {
    fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 12 || data[0] != b'P' || !matches!(data[1], b'f' | b'F') {
            return None;
        }
        if !matches!(data[2], b'\n' | b'\r' | b' ' | b'\t') {
            return None;
        }
        let channels = if data[1] == b'f' { 1 } else { 3 };
        let mut pos = 2usize;
        let lim = data.len().min(512);
        let mut next_tok = || -> Option<&[u8]> {
            while pos < lim {
                let b = data[pos];
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    pos += 1;
                } else if b == b'#' {
                    while pos < lim && data[pos] != b'\n' {
                        pos += 1;
                    }
                } else {
                    break;
                }
            }
            let s = pos;
            while pos < lim && !matches!(data[pos], b' ' | b'\t' | b'\r' | b'\n' | b'#') {
                pos += 1;
            }
            (pos > s).then_some(&data[s..pos])
        };
        let w_tok = next_tok()?;
        let h_tok = next_tok()?;
        let sc_tok = next_tok()?;
        if pos >= lim || !matches!(data[pos], b'\n' | b'\r' | b' ' | b'\t') {
            return None;
        }
        // PFM ends header with a single whitespace byte (usually '\n').
        let start = pos + 1;
        let width: usize = std::str::from_utf8(w_tok).ok()?.parse().ok()?;
        let height: usize = std::str::from_utf8(h_tok).ok()?.parse().ok()?;
        let scale: f64 = std::str::from_utf8(sc_tok).ok()?.parse().ok()?;
        if width == 0
            || height == 0
            || width > MAX_DIM
            || height > MAX_DIM
            || !scale.is_finite()
            || scale == 0.0
        {
            return None;
        }
        let body = width
            .checked_mul(height)?
            .checked_mul(channels)?
            .checked_mul(4)?;
        if start.checked_add(body)? != data.len() {
            return None;
        }
        Some(Self { start, width, height, channels })
    }
}

/// Fast O(1) header probe (zero heap allocations).
pub fn probe(input: &[u8]) -> bool {
    if let Some(l) = Layout::parse(input) {
        return l.width.saturating_mul(l.height) >= 16;
    }
    if Pnm16Layout::parse(input)
        .is_some_and(|p| p.width.saturating_mul(p.height).saturating_mul(p.channels) >= 16)
    {
        return true;
    }
    PfmLayout::parse(input)
        .is_some_and(|p| p.width.saturating_mul(p.height).saturating_mul(p.channels) >= 16)
}

// ---------- color transform & predictors ----------

#[inline]
fn fwd_color(c0: u8, c1: u8, c2: u8, ct: u8) -> (u8, u8, u8) {
    match ct {
        CT_SUB_GREEN => (c0.wrapping_sub(c1), c1, c2.wrapping_sub(c1)),
        CT_YCGCO => {
            let cg = c0.wrapping_sub(c1);
            let cb = c2.wrapping_sub(c1);
            let t = ((cg as i8 as i16) + (cb as i8 as i16)) >> 2;
            (c1.wrapping_add(t as u8), cg, cb)
        }
        CT_SUB_RED => (c0, c1.wrapping_sub(c0), c2.wrapping_sub(c0)),
        CT_SUB_BLUE => (c0.wrapping_sub(c2), c1.wrapping_sub(c2), c2),
        _ => (c0, c1, c2),
    }
}

#[inline]
fn inv_color(p0: u8, p1: u8, p2: u8, ct: u8) -> (u8, u8, u8) {
    match ct {
        CT_SUB_GREEN => (p0.wrapping_add(p1), p1, p2.wrapping_add(p1)),
        CT_YCGCO => {
            let t = ((p1 as i8 as i16) + (p2 as i8 as i16)) >> 2;
            let g = p0.wrapping_sub(t as u8);
            (p1.wrapping_add(g), g, p2.wrapping_add(g))
        }
        CT_SUB_RED => (p0, p1.wrapping_add(p0), p2.wrapping_add(p0)),
        CT_SUB_BLUE => (p0.wrapping_add(p2), p1.wrapping_add(p2), p2),
        _ => (p0, p1, p2),
    }
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let ai = a as i32;
    let bi = b as i32;
    let ci = c as i32;
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[inline]
fn med(a: u8, b: u8, c: u8) -> u8 {
    let ai = a as i16;
    let bi = b as i16;
    let ci = c as i16;
    let lo = ai.min(bi);
    let hi = ai.max(bi);
    (ai + bi - ci).clamp(lo, hi) as u8
}

#[inline]
fn predict_val(a: u8, b: u8, c: u8, pred: u8) -> u8 {
    match pred {
        PRED_LEFT => a,
        PRED_UP => b,
        PRED_AVG => ((a as u16 + b as u16) >> 1) as u8,
        PRED_PAETH => paeth(a, b, c),
        _ => med(a, b, c),
    }
}

#[inline]
fn zig8(d: u8) -> u32 {
    let s = d as i8;
    (((s << 1) ^ (s >> 7)) as u8) as u32
}

#[inline]
fn unzig8(z: u32) -> u8 {
    let v = z as u8;
    (((v >> 1) as i8) ^ (-((v & 1) as i8))) as u8
}

#[inline]
fn grad_ctx(a: u8, b: u8, c: u8, d: u8) -> usize {
    let g = (a as i32 - c as i32).abs()
        + (b as i32 - c as i32).abs()
        + (d as i32 - b as i32).abs();
    // 32 buckets spanning 0..765 logarithmically with fine spacing near flat gradients.
    if g == 0 {
        0
    } else {
        let gu = g as u32;
        let bucket = 32 - gu.leading_zeros();
        let shift = bucket.saturating_sub(3);
        let sub = (gu >> shift) & 3;
        (((bucket - 1) << 2) + sub).min((NUM_CTX - 1) as u32) as usize
    }
}

// ---------- fast MSB-first bit writer / reader ----------

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u64, count: u32) {
        if count == 0 {
            return;
        }
        debug_assert!(count <= 32);
        let mask = if count == 32 {
            u32::MAX as u64
        } else {
            (1u64 << count) - 1
        };
        let v = val & mask;
        self.bits += count;
        self.buf |= v << (64 - self.bits);
        while self.bits >= 32 {
            self.out
                .extend_from_slice(&((self.buf >> 32) as u32).to_be_bytes());
            self.buf <<= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    fn write_rice(&mut self, z: u32, k: u32) {
        let q = z >> k;
        if q < 16 {
            let rem = z & ((1u32 << k) - 1);
            let bits = (1u64 << k) | (rem as u64);
            let count = q + 1 + k;
            self.bits += count;
            self.buf |= bits << (64 - self.bits);
            if self.bits >= 32 {
                self.out
                    .extend_from_slice(&((self.buf >> 32) as u32).to_be_bytes());
                self.buf <<= 32;
                self.bits -= 32;
            }
        } else {
            self.write_bits(z as u64, 24);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.bits > 0 {
            self.out.push((self.buf >> 56) as u8);
            self.buf <<= 8;
            self.bits = self.bits.saturating_sub(8);
        }
        self.out
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: i32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        if self.bits <= 32 && self.pos + 4 <= self.data.len() {
            let w = u32::from_be_bytes([
                self.data[self.pos],
                self.data[self.pos + 1],
                self.data[self.pos + 2],
                self.data[self.pos + 3],
            ]);
            self.buf |= (w as u64) << (32 - self.bits);
            self.pos += 4;
            self.bits += 32;
            return;
        }
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << (56 - self.bits);
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, String> {
        if self.bits < 1 {
            self.refill();
            if self.bits < 1 {
                return Err("truncated bitstream".to_string());
            }
        }
        let b = (self.buf >> 63) as u32;
        self.buf <<= 1;
        self.bits -= 1;
        Ok(b)
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits < n as i32 {
            self.refill();
            if self.bits < n as i32 {
                return Err("truncated bitstream".to_string());
            }
        }
        let v = (self.buf >> (64 - n)) as u32;
        self.buf <<= n;
        self.bits -= n as i32;
        Ok(v)
    }

    #[inline]
    fn read_rice(&mut self, k: u32) -> Result<u32, String> {
        if self.bits < 24 {
            self.refill();
        }
        let q = self.buf.leading_zeros();
        if q < 16 {
            let total = q + 1 + k;
            if self.bits < total as i32 {
                return Err("truncated rice code".to_string());
            }
            let shifted = self.buf << (q + 1);
            let rem = if k == 0 { 0 } else { (shifted >> (64 - k)) as u32 };
            self.buf = shifted << k;
            self.bits -= total as i32;
            Ok((q << k) | rem)
        } else {
            if self.bits < 24 {
                return Err("truncated rice escape".to_string());
            }
            let v = ((self.buf << 16) >> 56) as u32;
            self.buf <<= 24;
            self.bits -= 24;
            Ok(v)
        }
    }
}

// ---------- compact 4-lane u16-renorm rANS (used for palette & fast continuous modes) ----------

const RANS_BITS: u32 = 12;
const RANS_SCALE: u32 = 1 << RANS_BITS;
const RANS_L: u32 = 1 << 16;

fn normalize_counts_scaled(counts: &[u32; 256], scale: u32) -> ([u16; 256], usize) {
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    let mut norm = [0u16; 256];
    if total == 0 {
        return (norm, 0);
    }
    let mut active = 0usize;
    let mut sum = 0u32;
    let mut max_i = 0usize;
    let mut max_v = 0u16;
    for (i, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        active += 1;
        let scaled = ((c as u64 * scale as u64 + total / 2) / total).max(1) as u16;
        norm[i] = scaled;
        sum += scaled as u32;
        if scaled > max_v {
            max_v = scaled;
            max_i = i;
        }
    }
    if sum > scale {
        let mut diff = sum - scale;
        if norm[max_i] as u32 > diff + 1 {
            norm[max_i] -= diff as u16;
        } else {
            while diff > 0 {
                let mut best = 0usize;
                for i in 0..256 {
                    if norm[i] > norm[best] {
                        best = i;
                    }
                }
                let take = (norm[best] as u32 - 1).min(diff);
                if take == 0 {
                    break;
                }
                norm[best] -= take as u16;
                diff -= take;
            }
        }
    } else if sum < scale {
        norm[max_i] += (scale - sum) as u16;
    }
    (norm, active)
}

#[inline]
fn make_rcp(f: u32) -> (u64, u8) {
    if f <= 1 {
        (1u64 << 32, 32u8)
    } else {
        let k = 32 - (f - 1).leading_zeros();
        let sh = 32 + k;
        let m = ((1u64 << sh) + (f as u64) - 1) / (f as u64);
        (m, sh as u8)
    }
}

#[inline]
fn rans_enc_step(
    x: &mut u32,
    s: usize,
    norm: &[u16; 256],
    cum: &[u16; 256],
    rcp_m: &[u64; 256],
    rcp_sh: &[u8; 256],
    buf: &mut [u8],
    wp: &mut usize,
) -> bool {
    let f = norm[s] as u32;
    let x_max = ((RANS_L >> RANS_BITS) << 16) * f;
    let mut st = *x;
    if st >= x_max {
        if *wp < 2 {
            return false;
        }
        *wp -= 2;
        buf[*wp..*wp + 2].copy_from_slice(&(st as u16).to_le_bytes());
        st >>= 16;
    }
    let q = (((st as u128) * (rcp_m[s] as u128)) >> rcp_sh[s]) as u32;
    *x = (q << RANS_BITS) + (st - q * f) + cum[s] as u32;
    true
}

fn rans_encode(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return vec![0];
    }
    let mut counts = [0u32; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let (norm, active) = normalize_counts_scaled(&counts, RANS_SCALE);
    if active == 1 {
        let sym = norm.iter().position(|&f| f > 0).unwrap() as u8;
        return vec![1, sym];
    }
    let mut cum = [0u16; 256];
    let mut rcp_m = [0u64; 256];
    let mut rcp_sh = [0u8; 256];
    let mut acc = 0u16;
    for i in 0..256 {
        cum[i] = acc;
        acc += norm[i];
        if norm[i] > 0 {
            let (m, sh) = make_rcp(norm[i] as u32);
            rcp_m[i] = m;
            rcp_sh[i] = sh;
        }
    }
    // Single contiguous backward buffer (measured faster than 4 split streams on M5 Max).
    let mut buf = vec![0u8; data.len().saturating_add(16)];
    let mut wp = buf.len();
    let mut states = [RANS_L; 4];
    let tail = data.len() & 3;
    for i in (data.len() - tail..data.len()).rev() {
        if !rans_enc_step(
            &mut states[i & 3],
            data[i] as usize,
            &norm,
            &cum,
            &rcp_m,
            &rcp_sh,
            &mut buf,
            &mut wp,
        ) {
            let mut raw = Vec::with_capacity(data.len() + 1);
            raw.push(3);
            raw.extend_from_slice(data);
            return raw;
        }
    }
    for chunk in data[..data.len() - tail].chunks_exact(4).rev() {
        let ok = rans_enc_step(&mut states[3], chunk[3] as usize, &norm, &cum, &rcp_m, &rcp_sh, &mut buf, &mut wp)
            && rans_enc_step(&mut states[2], chunk[2] as usize, &norm, &cum, &rcp_m, &rcp_sh, &mut buf, &mut wp)
            && rans_enc_step(&mut states[1], chunk[1] as usize, &norm, &cum, &rcp_m, &rcp_sh, &mut buf, &mut wp)
            && rans_enc_step(&mut states[0], chunk[0] as usize, &norm, &cum, &rcp_m, &rcp_sh, &mut buf, &mut wp);
        if !ok {
            let mut raw = Vec::with_capacity(data.len() + 1);
            raw.push(3);
            raw.extend_from_slice(data);
            return raw;
        }
    }
    let rev = &buf[wp..];
    let mut out = Vec::with_capacity(rev.len() + active * 3 + 24);
    out.push(2);
    write_varint(&mut out, active as u64);
    for i in 0..256 {
        if norm[i] > 0 {
            out.push(i as u8);
            write_varint(&mut out, norm[i] as u64);
        }
    }
    for st in states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    write_varint(&mut out, rev.len() as u64);
    out.extend_from_slice(rev);
    if out.len() >= data.len() + 1 {
        let mut raw = Vec::with_capacity(data.len() + 1);
        raw.push(3);
        raw.extend_from_slice(data);
        return raw;
    }
    out
}

fn rans_decode(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if src.is_empty() {
        return Err("empty rANS stream".to_string());
    }
    match src[0] {
        0 => {
            if expected_len == 0 && src.len() == 1 {
                Ok(Vec::new())
            } else {
                Err("rANS empty mismatch".to_string())
            }
        }
        1 => {
            if src.len() != 2 {
                return Err("rANS const len".to_string());
            }
            Ok(vec![src[1]; expected_len])
        }
        3 => {
            if expected_len.checked_add(1) != Some(src.len()) {
                return Err("rANS raw len".to_string());
            }
            Ok(src[1..].to_vec())
        }
        2 => {
            let mut pos = 1usize;
            let active = read_len(src, &mut pos)?;
            if active == 0 || active > 256 {
                return Err("rANS active count".to_string());
            }
            let mut seen = [false; 256];
            let mut acc = 0u32;
            // Packed u32 L1D-resident table: sym | (freq << 8) | (cum << 20).
            let mut tab = [0u32; RANS_SCALE as usize];
            for _ in 0..active {
                let sym = *src.get(pos).ok_or_else(|| "rANS trunc sym".to_string())? as usize;
                pos += 1;
                let f_u64 = read_varint(src, &mut pos)?;
                let f = u32::try_from(f_u64).map_err(|_| "rANS freq overflow".to_string())?;
                if f == 0 || f >= RANS_SCALE || seen[sym] || f > RANS_SCALE - acc {
                    return Err("rANS invalid freq".to_string());
                }
                seen[sym] = true;
                let entry = (sym as u32) | (f << 8) | (acc << 20);
                tab[acc as usize..(acc + f) as usize].fill(entry);
                acc += f;
            }
            if acc != RANS_SCALE || src.len().saturating_sub(pos) < 16 {
                return Err("rANS sum or states".to_string());
            }
            let mut s0 = u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap());
            let mut s1 = u32::from_le_bytes(src[pos + 4..pos + 8].try_into().unwrap());
            let mut s2 = u32::from_le_bytes(src[pos + 8..pos + 12].try_into().unwrap());
            let mut s3 = u32::from_le_bytes(src[pos + 12..pos + 16].try_into().unwrap());
            pos += 16;
            if s0 < RANS_L || s1 < RANS_L || s2 < RANS_L || s3 < RANS_L {
                return Err("rANS initial state underflow".to_string());
            }
            let rev_len = read_len(src, &mut pos)?;
            if (rev_len & 1) != 0 || pos.checked_add(rev_len) != Some(src.len()) {
                return Err("rANS payload len".to_string());
            }
            let mut p = pos;
            let end = src.len();
            let mut out = vec![0u8; expected_len];
            let mask = RANS_SCALE - 1;
            let mut chunks = out.chunks_exact_mut(4);
            for dst in &mut chunks {
                let slot0 = s0 & mask;
                let e0 = tab[slot0 as usize];
                let slot1 = s1 & mask;
                let e1 = tab[slot1 as usize];
                let slot2 = s2 & mask;
                let e2 = tab[slot2 as usize];
                let slot3 = s3 & mask;
                let e3 = tab[slot3 as usize];

                dst[0] = e0 as u8;
                dst[1] = e1 as u8;
                dst[2] = e2 as u8;
                dst[3] = e3 as u8;

                s0 = ((e0 >> 8) & 0xFFF) * (s0 >> RANS_BITS) + slot0 - (e0 >> 20);
                s1 = ((e1 >> 8) & 0xFFF) * (s1 >> RANS_BITS) + slot1 - (e1 >> 20);
                s2 = ((e2 >> 8) & 0xFFF) * (s2 >> RANS_BITS) + slot2 - (e2 >> 20);
                s3 = ((e3 >> 8) & 0xFFF) * (s3 >> RANS_BITS) + slot3 - (e3 >> 20);

                if end - p >= 8 {
                    let n0 = s0 < RANS_L;
                    let w0 = u16::from_le_bytes([src[p], src[p + 1]]) as u32;
                    s0 = if n0 { (s0 << 16) | w0 } else { s0 };
                    p += (n0 as usize) * 2;

                    let n1 = s1 < RANS_L;
                    let w1 = u16::from_le_bytes([src[p], src[p + 1]]) as u32;
                    s1 = if n1 { (s1 << 16) | w1 } else { s1 };
                    p += (n1 as usize) * 2;

                    let n2 = s2 < RANS_L;
                    let w2 = u16::from_le_bytes([src[p], src[p + 1]]) as u32;
                    s2 = if n2 { (s2 << 16) | w2 } else { s2 };
                    p += (n2 as usize) * 2;

                    let n3 = s3 < RANS_L;
                    let w3 = u16::from_le_bytes([src[p], src[p + 1]]) as u32;
                    s3 = if n3 { (s3 << 16) | w3 } else { s3 };
                    p += (n3 as usize) * 2;
                } else {
                    for st in [&mut s0, &mut s1, &mut s2, &mut s3] {
                        if *st < RANS_L {
                            if p + 2 > end {
                                return Err("rANS underrun".to_string());
                            }
                            *st = (*st << 16) | u16::from_le_bytes([src[p], src[p + 1]]) as u32;
                            p += 2;
                        }
                    }
                }
            }
            let mut states = [s0, s1, s2, s3];
            for (lane, dst) in chunks.into_remainder().iter_mut().enumerate() {
                let mut x = states[lane];
                let slot = x & mask;
                let e = tab[slot as usize];
                *dst = e as u8;
                x = ((e >> 8) & 0xFFF) * (x >> RANS_BITS) + slot - (e >> 20);
                if x < RANS_L {
                    if p + 2 > end {
                        return Err("rANS underrun".to_string());
                    }
                    x = (x << 16) | u16::from_le_bytes([src[p], src[p + 1]]) as u32;
                    p += 2;
                }
                states[lane] = x;
            }
            if p != end {
                return Err("rANS trailing bytes".to_string());
            }
            Ok(out)
        }
        _ => Err("rANS bad tag".to_string()),
    }
}

// ---------- probe (stack-only, zero heap alloc) ----------

#[inline]
fn pack_pixel(px: &[u8], ch: usize) -> u32 {
    match ch {
        1 => px[0] as u32,
        3 => (px[0] as u32) | ((px[1] as u32) << 8) | ((px[2] as u32) << 16),
        _ => u32::from_le_bytes([px[0], px[1], px[2], px[3]]),
    }
}

/// Returns `Some(palette)`? No heap alloc: returns true if <=256 colors in sampled rows AND high run hit rate.
fn probe_palette_worthwhile(data: &[u8], l: &Layout) -> bool {
    const TABLE_SIZE: usize = 512;
    let mut keys = [0u32; TABLE_SIZE];
    let mut used = [false; TABLE_SIZE];
    let mut uniq = 0usize;
    let mut hits = 0usize;
    let mut total = 0usize;

    let sample_rows = l.height.min(16);
    let step = (l.height / sample_rows).max(1);
    let max_cols = l.width.min(512);
    for sr in 0..sample_rows {
        let y = sr * step;
        let row = &data[l.start + y * l.stride..l.start + y * l.stride + max_cols * l.channels];
        let prev_row = if y > 0 {
            Some(&data[l.start + (y - 1) * l.stride..l.start + (y - 1) * l.stride + max_cols * l.channels])
        } else {
            None
        };
        let mut prev_px = 0u32;
        for x in 0..max_cols {
            let off = x * l.channels;
            let px = pack_pixel(&row[off..], l.channels);
            if (x > 0 && px == prev_px)
                || prev_row.is_some_and(|pr| pack_pixel(&pr[off..], l.channels) == px)
            {
                hits += 1;
            }
            total += 1;
            prev_px = px;

            let mut idx = (px.wrapping_mul(0x9E37_79B1) >> 23) as usize & (TABLE_SIZE - 1);
            loop {
                if !used[idx] {
                    used[idx] = true;
                    keys[idx] = px;
                    uniq += 1;
                    if uniq > 256 {
                        return false;
                    }
                    break;
                }
                if keys[idx] == px {
                    break;
                }
                idx = (idx + 1) & (TABLE_SIZE - 1);
            }
        }
    }
    // Palette wins decisively on <=64 colors (headers stay <=192 B), or <=128 colors with high runs.
    uniq <= 64 || (uniq <= 128 && total > 0 && hits * 100 / total >= 45)
}

fn probe_color_and_pred(data: &[u8], l: &Layout) -> (u8, [u8; 4]) {
    if l.channels == 1 {
        let mut sads = [0u64; 5];
        let sample_rows = l.height.min(16);
        let step = (l.height / sample_rows).max(1);
        for sr in 1..sample_rows {
            let y = sr * step;
            let row = &data[l.start + y * l.stride..][..l.width];
            let prev = &data[l.start + (y - 1) * l.stride..][..l.width];
            for x in 1..l.width.min(512) {
                let cur = row[x];
                let a = row[x - 1];
                let b = prev[x];
                let c = prev[x - 1];
                for p in 0..5 {
                    let d = cur.wrapping_sub(predict_val(a, b, c, p as u8));
                    sads[p] += (d as i8).unsigned_abs() as u64;
                }
            }
        }
        let best = (0..5).min_by_key(|&p| sads[p]).unwrap_or(4) as u8;
        return (CT_NONE, [best; 4]);
    }

    let ct_count = if l.channels >= 3 { 5 } else { 1 };
    let mut best_ct = CT_NONE;
    let mut best_total = u64::MAX;
    let mut best_preds = [PRED_MED; 4];

    let sample_rows = l.height.min(16);
    let step = (l.height / sample_rows).max(1);
    let cols = l.width.min(512);
    let ch = l.channels;

    for ct in 0..ct_count {
        let mut sads = [[0u64; 5]; 4];
        for sr in 0..sample_rows {
            let y = sr * step;
            if y == 0 {
                continue;
            }
            let r_off = l.start + y * l.stride;
            let p_off = l.start + (y - 1) * l.stride;
            let (mut pa0, mut pa1, mut pa2, mut pa3) = (0u8, 0u8, 0u8, 0u8);
            let (mut pc0, mut pc1, mut pc2, mut pc3) = (0u8, 0u8, 0u8, 0u8);
            for x in 0..cols {
                let ro = r_off + x * ch;
                let po = p_off + x * ch;
                let (cur0, cur1, cur2) = fwd_color(data[ro], data[ro + 1], data[ro + 2], ct as u8);
                let cur3 = if ch == 4 { data[ro + 3] } else { 0 };
                let (b0, b1, b2) = fwd_color(data[po], data[po + 1], data[po + 2], ct as u8);
                let b3 = if ch == 4 { data[po + 3] } else { 0 };
                if x > 0 {
                    let cur = [cur0, cur1, cur2, cur3];
                    let a = [pa0, pa1, pa2, pa3];
                    let b = [b0, b1, b2, b3];
                    let c = [pc0, pc1, pc2, pc3];
                    for k in 0..ch {
                        for p in 0..5 {
                            let d = cur[k].wrapping_sub(predict_val(a[k], b[k], c[k], p as u8));
                            sads[k][p] += (d as i8).unsigned_abs() as u64;
                        }
                    }
                }
                pa0 = cur0;
                pa1 = cur1;
                pa2 = cur2;
                pa3 = cur3;
                pc0 = b0;
                pc1 = b1;
                pc2 = b2;
                pc3 = b3;
            }
        }
        let mut preds = [PRED_MED; 4];
        let mut total = 0u64;
        for k in 0..ch {
            let best_p = (0..5).min_by_key(|&p| sads[k][p]).unwrap_or(4);
            preds[k] = best_p as u8;
            total += sads[k][best_p];
        }
        if total < best_total {
            best_total = total;
            best_ct = ct as u8;
            best_preds = preds;
        }
    }
    (best_ct, best_preds)
}

// ---------- palette path ----------

fn try_encode_palette(data: &[u8], l: &Layout) -> Option<Vec<u8>> {
    // Build exact palette (<=256 colors) in a single pass.
    let mut palette: Vec<u32> = Vec::with_capacity(64);
    const HT_SZ: usize = 1024;
    let mut ht_key = [0u32; HT_SZ];
    let mut ht_val = [u16::MAX; HT_SZ];
    let ch = l.channels;
    let n_px = l.width * l.height;
    let mut indices = Vec::with_capacity(n_px);

    for y in 0..l.height {
        let row = &data[l.start + y * l.stride..][..l.width * ch];
        for x in 0..l.width {
            let px = pack_pixel(&row[x * ch..], ch);
            let mut slot = (px.wrapping_mul(0x9E37_79B1) >> 22) as usize & (HT_SZ - 1);
            let idx = loop {
                let v = ht_val[slot];
                if v == u16::MAX {
                    if palette.len() >= 256 {
                        return None;
                    }
                    let id = palette.len() as u16;
                    palette.push(px);
                    ht_key[slot] = px;
                    ht_val[slot] = id;
                    break id as u8;
                }
                if ht_key[slot] == px {
                    break v as u8;
                }
                slot = (slot + 1) & (HT_SZ - 1);
            };
            indices.push(idx);
        }
    }

    // 2D Left/Up RLE tokenization (fast path, >900 MB/s enc / >2,500 MB/s dec):
    // op 0 = literal (1 byte from lits)
    // op 1..=64 = left run of length op
    // op 65..=128 = up run of length op - 64
    // op 129 = long left run (65 + varint from extras)
    // op 130 = long up run (65 + varint from extras)
    let mut ops = Vec::with_capacity(n_px / 4 + 16);
    let mut lits = Vec::with_capacity(n_px / 4 + 16);
    let mut extras = Vec::new();
    let w = l.width;

    for y in 0..l.height {
        let base = y * w;
        let mut x = 0usize;
        while x < w {
            let mut left_run = 0usize;
            if x > 0 {
                let target = indices[base + x - 1];
                while x + left_run < w && indices[base + x + left_run] == target {
                    left_run += 1;
                }
            }
            let mut up_run = 0usize;
            if y > 0 {
                let prev_base = base - w;
                while x + up_run < w && indices[base + x + up_run] == indices[prev_base + x + up_run]
                {
                    up_run += 1;
                }
            }
            let best_up = up_run > left_run;
            let best = left_run.max(up_run);
            if best >= 1 {
                if best <= 64 {
                    ops.push(if best_up { 64 + best as u8 } else { best as u8 });
                } else {
                    ops.push(if best_up { 130 } else { 129 });
                    write_varint(&mut extras, (best - 65) as u64);
                }
                x += best;
            } else {
                ops.push(0);
                lits.push(indices[base + x]);
                x += 1;
            }
        }
    }

    let ops_c = rans_encode(&ops);
    let lits_c = rans_encode(&lits);
    let extras_c = rans_encode(&extras);

    let mut out = Vec::with_capacity(ops_c.len() + lits_c.len() + extras_c.len() + 128);
    out.push(MODE_PALETTE);
    write_frame_meta(&mut out, data, l);
    out.push((palette.len() - 1) as u8);
    for &px in &palette {
        let bytes = px.to_le_bytes();
        out.extend_from_slice(&bytes[..ch]);
    }
    write_varint(&mut out, ops.len() as u64);
    write_varint(&mut out, lits.len() as u64);
    write_varint(&mut out, extras.len() as u64);
    write_varint(&mut out, ops_c.len() as u64);
    out.extend_from_slice(&ops_c);
    write_varint(&mut out, lits_c.len() as u64);
    out.extend_from_slice(&lits_c);
    write_varint(&mut out, extras_c.len() as u64);
    out.extend_from_slice(&extras_c);
    Some(out)
}

fn decode_palette(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let (mut out, l, mut pos, _trailer) = read_frame_meta(payload, expected_len)?;
    let n_colors = (*payload.get(pos).ok_or_else(|| "trunc palette".to_string())? as usize) + 1;
    pos += 1;
    let ch = l.channels;
    let pal_bytes = n_colors
        .checked_mul(ch)
        .ok_or_else(|| "pal overflow".to_string())?;
    let pal = take_slice(payload, &mut pos, pal_bytes)?;

    let ops_n = read_len(payload, &mut pos)?;
    let lits_n = read_len(payload, &mut pos)?;
    let extras_n = read_len(payload, &mut pos)?;
    let n_px = l.width * l.height;
    let max_extras = (n_px / 8).saturating_add(16);
    if ops_n > n_px || lits_n > n_px || extras_n > max_extras {
        return Err("palette stream counts too large".to_string());
    }
    let ops_clen = read_len(payload, &mut pos)?;
    let ops_c = take_slice(payload, &mut pos, ops_clen)?;
    let lits_clen = read_len(payload, &mut pos)?;
    let lits_c = take_slice(payload, &mut pos, lits_clen)?;
    let extras_clen = read_len(payload, &mut pos)?;
    let extras_c = take_slice(payload, &mut pos, extras_clen)?;
    if pos != payload.len() {
        return Err("trailing bytes in palette frame".to_string());
    }

    let ops = rans_decode(ops_c, ops_n)?;
    let lits = rans_decode(lits_c, lits_n)?;
    let extras = rans_decode(extras_c, extras_n)?;

    let w = l.width;
    let mut indices = vec![0u8; n_px];
    let mut lit_i = 0usize;
    let mut ext_i = 0usize;
    let mut cur = 0usize;
    for &op in &ops {
        if op == 0 {
            let c = *lits.get(lit_i).ok_or_else(|| "lits underrun".to_string())?;
            lit_i += 1;
            if c as usize >= n_colors || cur >= n_px {
                return Err("palette index OOB".to_string());
            }
            indices[cur] = c;
            cur += 1;
        } else if op <= 64 || op == 129 {
            let run = if op <= 64 {
                op as usize
            } else {
                65usize
                    .checked_add(read_len(&extras, &mut ext_i)?)
                    .ok_or_else(|| "run overflow".to_string())?
            };
            let end = cur.checked_add(run).ok_or_else(|| "left run overflow".to_string())?;
            if cur == 0 || end > n_px {
                return Err("left run OOB".to_string());
            }
            let c = indices[cur - 1];
            indices[cur..end].fill(c);
            cur = end;
        } else if op <= 128 || op == 130 {
            let run = if op <= 128 {
                (op - 64) as usize
            } else {
                65usize
                    .checked_add(read_len(&extras, &mut ext_i)?)
                    .ok_or_else(|| "run overflow".to_string())?
            };
            let end = cur.checked_add(run).ok_or_else(|| "up run overflow".to_string())?;
            if cur < w || end > n_px {
                return Err("up run OOB".to_string());
            }
            indices.copy_within(cur - w..cur - w + run, cur);
            cur = end;
        } else {
            return Err("bad palette op".to_string());
        }
    }
    if cur != n_px || lit_i != lits.len() || ext_i != extras.len() {
        return Err("palette token/size mismatch".to_string());
    }

    materialize_palette(&mut out, &l, pal, &indices);
    if out.len() != expected_len {
        return Err("palette size mismatch".to_string());
    }
    Ok(out)
}

fn materialize_palette(out: &mut [u8], l: &Layout, pal: &[u8], indices: &[u8]) {
    let w = l.width;
    let ch = l.channels;
    for y in 0..l.height {
        let idx_row = &indices[y * w..(y + 1) * w];
        let row_out = &mut out[l.start + y * l.stride..][..w * ch];
        if ch == 1 {
            for (dst, &c) in row_out.iter_mut().zip(idx_row.iter()) {
                *dst = pal[c as usize];
            }
        } else if ch == 3 {
            for (dst, &c) in row_out.chunks_exact_mut(3).zip(idx_row.iter()) {
                let po = c as usize * 3;
                dst[0] = pal[po];
                dst[1] = pal[po + 1];
                dst[2] = pal[po + 2];
            }
        } else {
            for (dst, &c) in row_out.chunks_exact_mut(4).zip(idx_row.iter()) {
                let po = c as usize * 4;
                dst[0] = pal[po];
                dst[1] = pal[po + 1];
                dst[2] = pal[po + 2];
                dst[3] = pal[po + 3];
            }
        }
    }
}

// ---------- Ultra palette path: byte-renorm Subbotin Range Coder + fast `is_eq_a` ----------

const RC_TOP: u32 = 1 << 24;
const RC_BOT: u32 = 1 << 16;

struct RangeEnc {
    low: u32,
    range: u32,
    out: Vec<u8>,
}

impl RangeEnc {
    fn new() -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            out: Vec::with_capacity(4096),
        }
    }
    #[inline]
    fn norm(&mut self) {
        while (self.low ^ self.low.wrapping_add(self.range)) < RC_TOP
            || (self.range < RC_BOT && {
                self.range = self.low.wrapping_neg() & (RC_BOT - 1);
                true
            })
        {
            self.out.push((self.low >> 24) as u8);
            self.range <<= 8;
            self.low <<= 8;
        }
    }
    /// Binary symbol with probability `p` in `1..=4095` of bit `1` (`is_a`).
    #[inline]
    fn encode_bit(&mut self, bit: bool, p: u32) {
        let bound = (self.range >> 12) * p;
        if bit {
            self.range = bound;
        } else {
            self.low = self.low.wrapping_add(bound);
            self.range -= bound;
        }
        self.norm();
    }
    #[inline]
    fn encode(&mut self, cum: u32, freq: u32, total: u32) {
        let r = self.range / total;
        self.low = self.low.wrapping_add(r * cum);
        self.range = r * freq;
        self.norm();
    }
    fn finish(mut self) -> Vec<u8> {
        for _ in 0..4 {
            self.out.push((self.low >> 24) as u8);
            self.low <<= 8;
        }
        self.out
    }
}

struct RangeDec<'a> {
    data: &'a [u8],
    pos: usize,
    low: u32,
    range: u32,
    code: u32,
}

impl<'a> RangeDec<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            pos: 0,
            low: 0,
            range: u32::MAX,
            code: 0,
        };
        for _ in 0..4 {
            d.code = (d.code << 8) | d.next_byte() as u32;
        }
        d
    }
    #[inline]
    fn next_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }
    #[inline]
    fn norm(&mut self) {
        while (self.low ^ self.low.wrapping_add(self.range)) < RC_TOP
            || (self.range < RC_BOT && {
                self.range = self.low.wrapping_neg() & (RC_BOT - 1);
                true
            })
        {
            self.code = (self.code << 8) | self.next_byte() as u32;
            self.range <<= 8;
            self.low <<= 8;
        }
    }
    #[inline]
    fn decode_bit(&mut self, p: u32) -> bool {
        let bound = (self.range >> 12) * p;
        let is_one = self.code.wrapping_sub(self.low) < bound;
        if is_one {
            self.range = bound;
        } else {
            self.low = self.low.wrapping_add(bound);
            self.range -= bound;
        }
        self.norm();
        is_one
    }
    #[inline]
    fn target(&self, total: u32) -> (u32, u32) {
        let r = self.range / total;
        let tgt = self.code.wrapping_sub(self.low) / r;
        (r, tgt)
    }
    #[inline]
    fn consume(&mut self, r: u32, cum: u32, freq: u32) {
        self.low = self.low.wrapping_add(r * cum);
        self.range = r * freq;
        self.norm();
    }
}

#[inline]
fn pal_ctx_idx(a: u8, b: u8, c: u8, n_colors: usize) -> usize {
    if n_colors <= 16 {
        ((a as usize) << 8) | ((b as usize) << 4) | (c as usize)
    } else {
        (((a as usize) * 131) ^ ((b as usize) * 31) ^ (c as usize)) & 4095
    }
}

#[inline]
fn update_p_a(p: &mut u16, is_a: bool) {
    let v = *p as i32;
    let nv = if is_a {
        v + ((4096 - v) >> 3).max(1)
    } else {
        v - (v >> 3).max(1)
    };
    *p = nv.clamp(1, 4095) as u16;
}

fn try_encode_palette_ctx(data: &[u8], l: &Layout) -> Option<Vec<u8>> {
    let mut palette: Vec<u32> = Vec::with_capacity(32);
    const HT_SZ: usize = 256;
    let mut ht_key = [0u32; HT_SZ];
    let mut ht_val = [u16::MAX; HT_SZ];
    let ch = l.channels;
    let n_px = l.width * l.height;
    let mut indices = Vec::with_capacity(n_px);
    for y in 0..l.height {
        let row = &data[l.start + y * l.stride..][..l.width * ch];
        for x in 0..l.width {
            let px = pack_pixel(&row[x * ch..], ch);
            let mut slot = (px.wrapping_mul(0x9E37_79B1) >> 24) as usize & (HT_SZ - 1);
            let idx = loop {
                let v = ht_val[slot];
                if v == u16::MAX {
                    if palette.len() >= 32 {
                        return None;
                    }
                    let id = palette.len() as u16;
                    palette.push(px);
                    ht_key[slot] = px;
                    ht_val[slot] = id;
                    break id as u8;
                }
                if ht_key[slot] == px {
                    break v as u8;
                }
                slot = (slot + 1) & (HT_SZ - 1);
            };
            indices.push(idx);
        }
    }
    let nc = palette.len();
    if nc == 0 {
        return None;
    }
    let mut p_a = vec![2048u16; 4096];
    let mut p_run16 = 2048u16;
    // Lazy-init per-context freq tables so untouched contexts never fault pages.
    let mut freqs = vec![0u16; 4096 * nc];
    let mut totals = vec![0u32; 4096];
    let mut enc = RangeEnc::new();
    let w = l.width;

    for y in 0..l.height {
        let base = y * w;
        let mut x = 0usize;
        while x < w {
            let a = if x > 0 { indices[base + x - 1] } else { 0 };
            let b = if y > 0 { indices[base - w + x] } else { a };
            let c = if x > 0 && y > 0 {
                indices[base - w + x - 1]
            } else {
                b
            };
            if y > 0
                && a == b
                && b == c
                && x + 16 <= w
                && indices[base - w + x..base - w + x + 16].iter().all(|&v| v == a)
            {
                let all_a = indices[base + x..base + x + 16].iter().all(|&v| v == a);
                enc.encode_bit(all_a, p_run16 as u32);
                update_p_a(&mut p_run16, all_a);
                if all_a {
                    x += 16;
                    continue;
                }
            }
            let ctx = pal_ctx_idx(a, b, c, nc);
            let sym = indices[base + x];
            let is_a = sym == a;
            enc.encode_bit(is_a, p_a[ctx] as u32);
            update_p_a(&mut p_a[ctx], is_a);
            if !is_a && nc > 1 {
                let s = sym as usize;
                let au = a as usize;
                let row_f = &mut freqs[ctx * nc..(ctx + 1) * nc];
                if totals[ctx] == 0 {
                    row_f.fill(1);
                    totals[ctx] = nc as u32;
                }
                let tot = totals[ctx] - row_f[au] as u32;
                let mut cum = 0u32;
                for (i, &f) in row_f[..s].iter().enumerate() {
                    if i != au {
                        cum += f as u32;
                    }
                }
                let freq = row_f[s] as u32;
                enc.encode(cum, freq, tot);
                let step = if totals[ctx] < 256 { 8 } else { 16 };
                row_f[s] += step;
                let mut nt = totals[ctx] + step as u32;
                if nt > 4096 {
                    nt = 0;
                    for f in row_f.iter_mut() {
                        *f = (*f >> 1).max(1);
                        nt += *f as u32;
                    }
                }
                totals[ctx] = nt;
            }
            x += 1;
        }
    }
    let bs = enc.finish();
    let mut out = Vec::with_capacity(bs.len() + 128);
    out.push(MODE_PAL_CTX);
    write_frame_meta(&mut out, data, l);
    out.push((nc - 1) as u8);
    for &px in &palette {
        let bytes = px.to_le_bytes();
        out.extend_from_slice(&bytes[..ch]);
    }
    write_varint(&mut out, bs.len() as u64);
    out.extend_from_slice(&bs);
    Some(out)
}

fn decode_palette_ctx(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let (mut out, l, mut pos, _trailer) = read_frame_meta(payload, expected_len)?;
    let nc = (*payload.get(pos).ok_or_else(|| "trunc pal_ctx".to_string())? as usize) + 1;
    pos += 1;
    if nc > 32 {
        return Err("pal_ctx too many colors".to_string());
    }
    let ch = l.channels;
    let pal_bytes = nc * ch;
    let pal = take_slice(payload, &mut pos, pal_bytes)?;
    let bs_len = read_len(payload, &mut pos)?;
    let bs = take_slice(payload, &mut pos, bs_len)?;
    if pos != payload.len() {
        return Err("trailing pal_ctx bytes".to_string());
    }

    let w = l.width;
    let n_px = w * l.height;
    let mut indices = vec![0u8; n_px];
    let mut p_a = vec![2048u16; 4096];
    let mut p_run16 = 2048u16;
    let mut freqs = vec![0u16; 4096 * nc];
    let mut totals = vec![0u32; 4096];
    let mut dec = RangeDec::new(bs);

    for y in 0..l.height {
        let base = y * w;
        let mut x = 0usize;
        while x < w {
            let a = if x > 0 { indices[base + x - 1] } else { 0 };
            let b = if y > 0 { indices[base - w + x] } else { a };
            let c = if x > 0 && y > 0 {
                indices[base - w + x - 1]
            } else {
                b
            };
            if y > 0
                && a == b
                && b == c
                && x + 16 <= w
                && indices[base - w + x..base - w + x + 16].iter().all(|&v| v == a)
            {
                let all_a = dec.decode_bit(p_run16 as u32);
                update_p_a(&mut p_run16, all_a);
                if all_a {
                    indices[base + x..base + x + 16].fill(a);
                    x += 16;
                    continue;
                }
            }
            let ctx = pal_ctx_idx(a, b, c, nc);
            let pa = p_a[ctx];
            if dec.decode_bit(pa as u32) {
                indices[base + x] = a;
                let nv = (pa as i32 + ((4096 - pa as i32) >> 3).max(1)).min(4095) as u16;
                p_a[ctx] = nv;
                x += 1;
            } else {
                update_p_a(&mut p_a[ctx], false);
                if nc == 1 {
                    indices[base + x] = 0;
                    x += 1;
                    continue;
                }
                let au = a as usize;
                let row_f = &mut freqs[ctx * nc..(ctx + 1) * nc];
                if totals[ctx] == 0 {
                    row_f.fill(1);
                    totals[ctx] = nc as u32;
                }
                let tot = totals[ctx] - row_f[au] as u32;
                if tot == 0 {
                    return Err("pal_ctx zero total".to_string());
                }
                let (r, tgt) = dec.target(tot);
                let mut cum = 0u32;
                let mut sym = if au == 0 { 1usize } else { 0usize };
                loop {
                    let f = row_f[sym] as u32;
                    if cum + f > tgt || sym + 1 >= nc || (sym + 1 == au && sym + 2 >= nc) {
                        break;
                    }
                    cum += f;
                    sym += 1;
                    if sym == au {
                        sym += 1;
                    }
                }
                if sym >= nc || sym == au {
                    return Err("pal_ctx invalid sym".to_string());
                }
                let freq = row_f[sym] as u32;
                dec.consume(r, cum, freq);
                indices[base + x] = sym as u8;
                let step = if totals[ctx] < 256 { 8 } else { 16 };
                row_f[sym] += step;
                let mut nt = totals[ctx] + step as u32;
                if nt > 4096 {
                    nt = 0;
                    for f in row_f.iter_mut() {
                        *f = (*f >> 1).max(1);
                        nt += *f as u32;
                    }
                }
                totals[ctx] = nt;
                x += 1;
            }
        }
    }

    materialize_palette(&mut out, &l, pal, &indices);
    if out.len() != expected_len {
        return Err("pal_ctx size mismatch".to_string());
    }
    Ok(out)
}

// ---------- frame header/trailer/padding metadata ----------

fn write_frame_meta(out: &mut Vec<u8>, data: &[u8], l: &Layout) {
    let trailer = &data[l.end..];
    write_varint(out, l.start as u64);
    write_varint(out, l.width as u64);
    write_varint(out, l.height as u64);
    out.push(l.channels as u8);
    out.push(l.is_bmp as u8);
    write_varint(out, l.stride as u64);
    out.extend_from_slice(&data[..l.start]);
    // BMP row padding (typically 0..3 bytes of zeros per row).
    let used = l.width * l.channels;
    let pad = l.stride - used;
    if pad > 0 {
        let mut all_zero = true;
        for y in 0..l.height {
            let s = l.start + y * l.stride + used;
            if data[s..s + pad].iter().any(|&b| b != 0) {
                all_zero = false;
                break;
            }
        }
        if all_zero {
            out.push(0);
        } else {
            out.push(1);
            for y in 0..l.height {
                let s = l.start + y * l.stride + used;
                out.extend_from_slice(&data[s..s + pad]);
            }
        }
    }
    write_varint(out, trailer.len() as u64);
    out.extend_from_slice(trailer);
}

fn read_frame_meta<'a>(
    payload: &'a [u8],
    expected_len: usize,
) -> Result<(Vec<u8>, Layout, usize, &'a [u8]), String> {
    if payload.is_empty() {
        return Err("empty raster payload".to_string());
    }
    let mut pos = 1usize;
    let start = read_len(payload, &mut pos)?;
    let width = read_len(payload, &mut pos)?;
    let height = read_len(payload, &mut pos)?;
    let channels = *payload.get(pos).ok_or_else(|| "trunc channels".to_string())? as usize;
    pos += 1;
    let is_bmp = *payload.get(pos).ok_or_else(|| "trunc flags".to_string())?;
    pos += 1;
    let stride = read_len(payload, &mut pos)?;

    if width == 0
        || height == 0
        || width > MAX_DIM
        || height > MAX_DIM
        || !matches!(channels, 1 | 3 | 4)
        || is_bmp > 1
    {
        return Err("invalid raster geometry".to_string());
    }
    let used = width.checked_mul(channels).ok_or_else(|| "used overflow".to_string())?;
    if stride < used || stride - used > 3 {
        return Err("invalid raster stride".to_string());
    }
    let body = stride.checked_mul(height).ok_or_else(|| "body overflow".to_string())?;
    let end = start.checked_add(body).ok_or_else(|| "end overflow".to_string())?;
    if start > MAX_TRAILER_OR_HEADER || end > expected_len {
        return Err("raster header bounds".to_string());
    }
    let hdr = take_slice(payload, &mut pos, start)?;

    let pad = stride - used;
    let mut pad_raw: Option<&'a [u8]> = None;
    if pad > 0 {
        let mode = *payload.get(pos).ok_or_else(|| "trunc pad mode".to_string())?;
        pos += 1;
        if mode == 1 {
            let need = pad.checked_mul(height).ok_or_else(|| "pad overflow".to_string())?;
            let p = take_slice(payload, &mut pos, need)?;
            pad_raw = Some(p);
        } else if mode != 0 {
            return Err("bad pad mode".to_string());
        }
    }

    let trailer_len = read_len(payload, &mut pos)?;
    if trailer_len > MAX_TRAILER_OR_HEADER || end.checked_add(trailer_len) != Some(expected_len) {
        return Err("raster trailer bounds".to_string());
    }
    let trailer = take_slice(payload, &mut pos, trailer_len)?;

    let mut out = vec![0u8; expected_len];
    out[..start].copy_from_slice(hdr);
    if let Some(p) = pad_raw {
        for y in 0..height {
            let d = start + y * stride + used;
            out[d..d + pad].copy_from_slice(&p[y * pad..(y + 1) * pad]);
        }
    }
    out[end..].copy_from_slice(trailer);

    Ok((
        out,
        Layout {
            start,
            end,
            width,
            height,
            channels,
            stride,
            is_bmp: is_bmp != 0,
        },
        pos,
        trailer,
    ))
}

// ---------- fast row-filter + 4-way rANS mode (level <= 5, zero serial grad_ctx) ----------

fn encode_fast_rans(data: &[u8], l: &Layout) -> Vec<u8> {
    let (ct, mut preds) = probe_color_and_pred(data, l);
    let ch = l.channels;
    let w = l.width;
    // On L3 fast path, check if horizontally independent PRED_UP is close in SAD so NEON vectorizes encode/decode.
    if l.height >= 16 && l.width >= 32 {
        let sample_rows = l.height.min(16);
        let step = (l.height / sample_rows).max(1);
        let cols = w.min(512);
        let mut up_sad = [0u64; 4];
        let mut best_sad = [0u64; 4];
        for sr in 1..sample_rows {
            let y = sr * step;
            let r_off = l.start + y * l.stride;
            let p_off = l.start + (y - 1) * l.stride;
            let (mut pa0, mut pa1, mut pa2, mut pa3) = (0u8, 0u8, 0u8, 0u8);
            let (mut pc0, mut pc1, mut pc2, mut pc3) = (0u8, 0u8, 0u8, 0u8);
            for x in 0..cols {
                let ro = r_off + x * ch;
                let po = p_off + x * ch;
                let (cur0, cur1, cur2, cur3, b0, b1, b2, b3) = if ch == 1 {
                    (data[ro], 0, 0, 0, data[po], 0, 0, 0)
                } else {
                    let (c0, c1, c2) = fwd_color(data[ro], data[ro + 1], data[ro + 2], ct);
                    let (pb0, pb1, pb2) = fwd_color(data[po], data[po + 1], data[po + 2], ct);
                    let c3 = if ch == 4 { data[ro + 3] } else { 0 };
                    let pb3 = if ch == 4 { data[po + 3] } else { 0 };
                    (c0, c1, c2, c3, pb0, pb1, pb2, pb3)
                };
                if x > 0 {
                    let cur = [cur0, cur1, cur2, cur3];
                    let a = [pa0, pa1, pa2, pa3];
                    let b = [b0, b1, b2, b3];
                    let c = [pc0, pc1, pc2, pc3];
                    for k in 0..ch {
                        let du = cur[k].wrapping_sub(b[k]);
                        up_sad[k] += (du as i8).unsigned_abs() as u64;
                        let db = cur[k].wrapping_sub(predict_val(a[k], b[k], c[k], preds[k]));
                        best_sad[k] += (db as i8).unsigned_abs() as u64;
                    }
                }
                pa0 = cur0;
                pa1 = cur1;
                pa2 = cur2;
                pa3 = cur3;
                pc0 = b0;
                pc1 = b1;
                pc2 = b2;
                pc3 = b3;
            }
        }
        for k in 0..ch {
            if up_sad[k] <= best_sad[k].saturating_mul(130) / 100 {
                preds[k] = PRED_UP;
            }
        }
    }
    let mut prev = vec![0u8; ch * w];
    let mut cur = vec![0u8; ch * w];
    let mut res = vec![0u8; ch * w * l.height];

    let mut ri = 0usize;
    for y in 0..l.height {
        let row = &data[l.start + y * l.stride..][..w * ch];
        if ch == 1 {
            cur.copy_from_slice(row);
        } else if ch == 3 {
            for (x, px) in row.chunks_exact(3).enumerate() {
                let (c0, c1, c2) = fwd_color(px[0], px[1], px[2], ct);
                cur[x] = c0;
                cur[w + x] = c1;
                cur[2 * w + x] = c2;
            }
        } else {
            for (x, px) in row.chunks_exact(4).enumerate() {
                let (c0, c1, c2) = fwd_color(px[0], px[1], px[2], ct);
                cur[x] = c0;
                cur[w + x] = c1;
                cur[2 * w + x] = c2;
                cur[3 * w + x] = px[3];
            }
        }
        for k in 0..ch {
            let pr = &prev[k * w..(k + 1) * w];
            let cr = &cur[k * w..(k + 1) * w];
            let rrow = &mut res[ri..ri + w];
            ri += w;
            if y == 0 {
                rrow[0] = cr[0];
                for x in 1..w {
                    rrow[x] = cr[x].wrapping_sub(cr[x - 1]);
                }
            } else {
                rrow[0] = cr[0].wrapping_sub(pr[0]);
                match preds[k] {
                    PRED_LEFT => {
                        for x in 1..w {
                            rrow[x] = cr[x].wrapping_sub(cr[x - 1]);
                        }
                    }
                    PRED_UP => {
                        for ((d, &cv), &pv) in rrow[1..].iter_mut().zip(&cr[1..]).zip(&pr[1..]) {
                            *d = cv.wrapping_sub(pv);
                        }
                    }
                    PRED_AVG => {
                        for x in 1..w {
                            let p = ((cr[x - 1] as u16 + pr[x] as u16) >> 1) as u8;
                            rrow[x] = cr[x].wrapping_sub(p);
                        }
                    }
                    PRED_PAETH => {
                        for x in 1..w {
                            rrow[x] = cr[x].wrapping_sub(paeth(cr[x - 1], pr[x], pr[x - 1]));
                        }
                    }
                    _ => {
                        for x in 1..w {
                            rrow[x] = cr[x].wrapping_sub(med(cr[x - 1], pr[x], pr[x - 1]));
                        }
                    }
                }
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    let comp = rans_encode(&res);
    let mut out = Vec::with_capacity(comp.len() + 128);
    out.push(MODE_FAST_RANS);
    write_frame_meta(&mut out, data, l);
    out.push(ct);
    out.extend_from_slice(&preds[..ch]);
    write_varint(&mut out, comp.len() as u64);
    out.extend_from_slice(&comp);
    out
}

fn decode_fast_rans(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let (mut out, l, mut pos, _trailer) = read_frame_meta(payload, expected_len)?;
    let ch = l.channels;
    let w = l.width;
    let ct = *payload.get(pos).ok_or_else(|| "trunc ct".to_string())?;
    pos += 1;
    if ct > CT_SUB_BLUE {
        return Err("bad color transform".to_string());
    }
    let preds = take_slice(payload, &mut pos, ch)?;
    for &p in preds {
        if p > PRED_MED {
            return Err("bad predictor".to_string());
        }
    }
    let comp_len = read_len(payload, &mut pos)?;
    let comp = take_slice(payload, &mut pos, comp_len)?;
    if pos != payload.len() {
        return Err("trailing bytes in fast raster frame".to_string());
    }
    let n_samples = ch
        .checked_mul(w)
        .and_then(|v| v.checked_mul(l.height))
        .ok_or_else(|| "fast raster overflow".to_string())?;
    let res = rans_decode(comp, n_samples)?;

    let mut prev = vec![0u8; ch * w];
    let mut cur = vec![0u8; ch * w];
    let mut ri = 0usize;
    for y in 0..l.height {
        for k in 0..ch {
            let pr = &prev[k * w..(k + 1) * w];
            let cr = &mut cur[k * w..(k + 1) * w];
            let rrow = &res[ri..ri + w];
            ri += w;
            if y == 0 {
                cr[0] = rrow[0];
                for x in 1..w {
                    cr[x] = cr[x - 1].wrapping_add(rrow[x]);
                }
            } else {
                cr[0] = pr[0].wrapping_add(rrow[0]);
                match preds[k] {
                    PRED_LEFT => {
                        for x in 1..w {
                            cr[x] = cr[x - 1].wrapping_add(rrow[x]);
                        }
                    }
                    PRED_UP => {
                        for ((d, &pv), &rv) in cr[1..].iter_mut().zip(&pr[1..]).zip(&rrow[1..]) {
                            *d = pv.wrapping_add(rv);
                        }
                    }
                    PRED_AVG => {
                        for x in 1..w {
                            let p = ((cr[x - 1] as u16 + pr[x] as u16) >> 1) as u8;
                            cr[x] = p.wrapping_add(rrow[x]);
                        }
                    }
                    PRED_PAETH => {
                        for x in 1..w {
                            cr[x] = paeth(cr[x - 1], pr[x], pr[x - 1]).wrapping_add(rrow[x]);
                        }
                    }
                    _ => {
                        for x in 1..w {
                            cr[x] = med(cr[x - 1], pr[x], pr[x - 1]).wrapping_add(rrow[x]);
                        }
                    }
                }
            }
        }
        let row_out = &mut out[l.start + y * l.stride..][..w * ch];
        if ch == 1 {
            row_out.copy_from_slice(&cur);
        } else if ch == 3 {
            for (x, px) in row_out.chunks_exact_mut(3).enumerate() {
                let (r, g, b) = inv_color(cur[x], cur[w + x], cur[2 * w + x], ct);
                px[0] = r;
                px[1] = g;
                px[2] = b;
            }
        } else {
            for (x, px) in row_out.chunks_exact_mut(4).enumerate() {
                let (r, g, b) = inv_color(cur[x], cur[w + x], cur[2 * w + x], ct);
                px[0] = r;
                px[1] = g;
                px[2] = b;
                px[3] = cur[3 * w + x];
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(out)
}

// ---------- 4-stripe lockstep context-bucket rANS (level >= 10 archival, height >= 32) ----------
// 16 gradient-energy contexts × 1024-entry packed u32 table = 64 KiB.
// Branchless GRAD_LUT + branchless csel u16 refill + hoisted predictor specialization.

const CTX_RANS_COUNT: usize = 16;
const CTX_RANS_BITS: u32 = 10;
const CTX_RANS_SCALE: u32 = 1 << CTX_RANS_BITS;

const fn build_grad_lut() -> [u8; 768] {
    let mut t = [0u8; 768];
    let mut g = 0usize;
    while g < 768 {
        t[g] = if g == 0 {
            0
        } else if g <= 2 {
            1
        } else if g <= 4 {
            2
        } else if g <= 7 {
            3
        } else if g <= 11 {
            4
        } else if g <= 16 {
            5
        } else if g <= 23 {
            6
        } else if g <= 32 {
            7
        } else if g <= 44 {
            8
        } else if g <= 60 {
            9
        } else if g <= 80 {
            10
        } else if g <= 108 {
            11
        } else if g <= 144 {
            12
        } else if g <= 196 {
            13
        } else if g <= 270 {
            14
        } else {
            15
        };
        g += 1;
    }
    t
}

const GRAD_LUT: [u8; 768] = build_grad_lut();

#[inline]
fn grad_ctx16(a: u8, b: u8, c: u8, d: u8) -> usize {
    let g = (a as i32 - c as i32).abs()
        + (b as i32 - c as i32).abs()
        + (d as i32 - b as i32).abs();
    GRAD_LUT[g as usize] as usize
}

#[inline]
fn ctx_rans_enc_step(
    st: &mut u32,
    ctx: usize,
    sym: usize,
    norms: &[[u16; 256]; CTX_RANS_COUNT],
    cums: &[[u16; 256]; CTX_RANS_COUNT],
    rcp_m: &[[u64; 256]; CTX_RANS_COUNT],
    rcp_sh: &[[u8; 256]; CTX_RANS_COUNT],
    buf: &mut [u8],
    wp: &mut usize,
) -> bool {
    let f = norms[ctx][sym] as u32;
    if f == CTX_RANS_SCALE {
        return true;
    }
    let x_max = ((RANS_L >> CTX_RANS_BITS) << 16) * f;
    let mut x = *st;
    if x >= x_max {
        if *wp < 2 {
            return false;
        }
        *wp -= 2;
        buf[*wp..*wp + 2].copy_from_slice(&(x as u16).to_le_bytes());
        x >>= 16;
    }
    let q = (((x as u128) * (rcp_m[ctx][sym] as u128)) >> rcp_sh[ctx][sym]) as u32;
    *st = (q << CTX_RANS_BITS) + (x - q * f) + cums[ctx][sym] as u32;
    true
}

#[inline]
fn write_row_out(out: &mut [u8], l: &Layout, y: usize, cur: &[u8], ct: u8) {
    let w = l.width;
    let ch = l.channels;
    let row_out = &mut out[l.start + y * l.stride..][..w * ch];
    if ch == 1 {
        row_out.copy_from_slice(cur);
    } else if ch == 3 {
        for (x, px) in row_out.chunks_exact_mut(3).enumerate() {
            let (r, g, b) = inv_color(cur[x], cur[w + x], cur[2 * w + x], ct);
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
    } else {
        for (x, px) in row_out.chunks_exact_mut(4).enumerate() {
            let (r, g, b) = inv_color(cur[x], cur[w + x], cur[2 * w + x], ct);
            px[0] = r;
            px[1] = g;
            px[2] = b;
            px[3] = cur[3 * w + x];
        }
    }
}

#[inline]
fn load_row_cur(data: &[u8], l: &Layout, y: usize, cur: &mut [u8], ct: u8) {
    let w = l.width;
    let ch = l.channels;
    let row = &data[l.start + y * l.stride..][..w * ch];
    if ch == 1 {
        cur.copy_from_slice(row);
    } else if ch == 3 {
        for (x, px) in row.chunks_exact(3).enumerate() {
            let (c0, c1, c2) = fwd_color(px[0], px[1], px[2], ct);
            cur[x] = c0;
            cur[w + x] = c1;
            cur[2 * w + x] = c2;
        }
    } else {
        for (x, px) in row.chunks_exact(4).enumerate() {
            let (c0, c1, c2) = fwd_color(px[0], px[1], px[2], ct);
            cur[x] = c0;
            cur[w + x] = c1;
            cur[2 * w + x] = c2;
            cur[3 * w + x] = px[3];
        }
    }
}

fn encode_cont_rans(data: &[u8], l: &Layout) -> Option<Vec<u8>> {
    if l.height < 32 {
        return None;
    }
    let (ct, preds) = probe_color_and_pred(data, l);
    let ch = l.channels;
    let w = l.width;
    let h_common = l.height / 4;
    let rem_h = l.height - 4 * h_common;
    let n_common = h_common * ch * w;
    let n_rem = rem_h * ch * w;

    // Collect (sym, ctx) per stripe in single pass over the image.
    let mut syms: [Vec<u8>; 4] = [
        Vec::with_capacity(n_common),
        Vec::with_capacity(n_common),
        Vec::with_capacity(n_common),
        Vec::with_capacity(n_common + n_rem),
    ];
    let mut ctxs: [Vec<u8>; 4] = [
        Vec::with_capacity(n_common),
        Vec::with_capacity(n_common),
        Vec::with_capacity(n_common),
        Vec::with_capacity(n_common + n_rem),
    ];
    let mut counts = [[0u32; 256]; CTX_RANS_COUNT];
    let mut prev = vec![0u8; ch * w];
    let mut cur = vec![0u8; ch * w];

    for s in 0..4usize {
        let y0 = s * h_common;
        let sh = if s == 3 { h_common + rem_h } else { h_common };
        prev.fill(0);
        for ly in 0..sh {
            load_row_cur(data, l, y0 + ly, &mut cur, ct);
            for k in 0..ch {
                let pr = &prev[k * w..(k + 1) * w];
                let cr = &cur[k * w..(k + 1) * w];
                let pred_id = preds[k];
                for x in 0..w {
                    let (a, b, c, d) = if ly > 0 && x > 0 && x + 1 < w {
                        (cr[x - 1], pr[x], pr[x - 1], pr[x + 1])
                    } else if ly == 0 {
                        let av = if x == 0 { 0 } else { cr[x - 1] };
                        (av, av, av, av)
                    } else if x == 0 {
                        let bv = pr[0];
                        (bv, bv, bv, if w > 1 { pr[1] } else { bv })
                    } else {
                        (cr[x - 1], pr[x], pr[x - 1], pr[x])
                    };
                    let ctx = grad_ctx16(a, b, c, d);
                    let p = if ly > 0 && x > 0 {
                        predict_val(a, b, c, pred_id)
                    } else if ly == 0 {
                        a
                    } else {
                        b
                    };
                    let z = zig8(cr[x].wrapping_sub(p)) as u8;
                    syms[s].push(z);
                    ctxs[s].push(ctx as u8);
                    counts[ctx][z as usize] += 1;
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
    }

    let mut norms = [[0u16; 256]; CTX_RANS_COUNT];
    let mut cums = [[0u16; 256]; CTX_RANS_COUNT];
    let mut rcp_m = [[0u64; 256]; CTX_RANS_COUNT];
    let mut rcp_sh = [[0u8; 256]; CTX_RANS_COUNT];
    let mut actives = [0usize; CTX_RANS_COUNT];
    for ctx in 0..CTX_RANS_COUNT {
        if counts[ctx].iter().all(|&v| v == 0) {
            norms[ctx][0] = CTX_RANS_SCALE as u16;
            actives[ctx] = 1;
            continue;
        }
        let (nm, act) = normalize_counts_scaled(&counts[ctx], CTX_RANS_SCALE);
        norms[ctx] = nm;
        actives[ctx] = act;
        let mut acc = 0u16;
        for sym in 0..256 {
            cums[ctx][sym] = acc;
            acc += nm[sym];
            if nm[sym] > 0 && nm[sym] < CTX_RANS_SCALE as u16 {
                let (m, sh) = make_rcp(nm[sym] as u32);
                rcp_m[ctx][sym] = m;
                rcp_sh[ctx][sym] = sh;
            }
        }
    }

    let total_samples = ch * w * l.height;
    let mut buf = vec![0u8; total_samples.saturating_add(16)];
    let mut wp = buf.len();
    let mut states = [RANS_L; 4];

    // Encode stripe-3 remainder rows first (decoded last on lane 3).
    for i in (n_common..n_common + n_rem).rev() {
        if !ctx_rans_enc_step(
            &mut states[3],
            ctxs[3][i] as usize,
            syms[3][i] as usize,
            &norms,
            &cums,
            &rcp_m,
            &rcp_sh,
            &mut buf,
            &mut wp,
        ) {
            return None;
        }
    }
    // Encode 4 stripes in reverse lockstep onto 1 contiguous u16 stream.
    for i in (0..n_common).rev() {
        let ok = ctx_rans_enc_step(&mut states[3], ctxs[3][i] as usize, syms[3][i] as usize, &norms, &cums, &rcp_m, &rcp_sh, &mut buf, &mut wp)
            && ctx_rans_enc_step(&mut states[2], ctxs[2][i] as usize, syms[2][i] as usize, &norms, &cums, &rcp_m, &rcp_sh, &mut buf, &mut wp)
            && ctx_rans_enc_step(&mut states[1], ctxs[1][i] as usize, syms[1][i] as usize, &norms, &cums, &rcp_m, &rcp_sh, &mut buf, &mut wp)
            && ctx_rans_enc_step(&mut states[0], ctxs[0][i] as usize, syms[0][i] as usize, &norms, &cums, &rcp_m, &rcp_sh, &mut buf, &mut wp);
        if !ok {
            return None;
        }
    }

    let rev = &buf[wp..];
    let mut out = Vec::with_capacity(rev.len() + 1024);
    out.push(MODE_CONT_RANS);
    write_frame_meta(&mut out, data, l);
    out.push(ct);
    out.extend_from_slice(&preds[..ch]);
    for ctx in 0..CTX_RANS_COUNT {
        write_varint(&mut out, actives[ctx] as u64);
        for sym in 0..256 {
            if norms[ctx][sym] > 0 {
                out.push(sym as u8);
                write_varint(&mut out, norms[ctx][sym] as u64);
            }
        }
    }
    for st in states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    write_varint(&mut out, rev.len() as u64);
    out.extend_from_slice(rev);
    Some(out)
}

#[inline]
fn ctx_rans_dec_px(
    st: &mut u32,
    tab: &[u32],
    ctx: usize,
    pred: u8,
    src: &[u8],
    p: &mut usize,
) -> Result<u8, String> {
    let x = *st;
    let slot = x & (CTX_RANS_SCALE - 1);
    let e = tab[(ctx << CTX_RANS_BITS) + slot as usize];
    let sym = e as u8;
    let f = ((e >> 8) & 0x7FF) + 1;
    let cum = e >> 19;
    let mut nx = f * (x >> CTX_RANS_BITS) + slot - cum;
    if nx < RANS_L {
        if *p + 2 > src.len() {
            return Err("ctx_rANS underrun".to_string());
        }
        nx = (nx << 16) | u16::from_le_bytes([src[*p], src[*p + 1]]) as u32;
        *p += 2;
    }
    *st = nx;
    Ok(pred.wrapping_add(unzig8(sym as u32)))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn decode_ctx_row_specialized<const PRED: u8>(
    w: usize,
    pr0: &[u8],
    pr1: &[u8],
    pr2: &[u8],
    pr3: &[u8],
    cr0: &mut [u8],
    cr1: &mut [u8],
    cr2: &mut [u8],
    cr3: &mut [u8],
    mut a0: u8,
    mut a1: u8,
    mut a2: u8,
    mut a3: u8,
    s0: &mut u32,
    s1: &mut u32,
    s2: &mut u32,
    s3: &mut u32,
    tab: &[u32],
    payload: &[u8],
    p: &mut usize,
) -> Result<(), String> {
    let (mut c0, mut c1, mut c2, mut c3) = (pr0[0], pr1[0], pr2[0], pr3[0]);
    let mask = CTX_RANS_SCALE - 1;
    let mut st0 = *s0;
    let mut st1 = *s1;
    let mut st2 = *s2;
    let mut st3 = *s3;
    let mut pos = *p;
    let end = payload.len();
    for x in 1..w {
        let b0 = pr0[x];
        let b1 = pr1[x];
        let b2 = pr2[x];
        let b3 = pr3[x];
        let nd0 = if x + 1 < w { pr0[x + 1] } else { b0 };
        let nd1 = if x + 1 < w { pr1[x + 1] } else { b1 };
        let nd2 = if x + 1 < w { pr2[x + 1] } else { b2 };
        let nd3 = if x + 1 < w { pr3[x + 1] } else { b3 };

        let k0 = grad_ctx16(a0, b0, c0, nd0);
        let k1 = grad_ctx16(a1, b1, c1, nd1);
        let k2 = grad_ctx16(a2, b2, c2, nd2);
        let k3 = grad_ctx16(a3, b3, c3, nd3);

        let sl0 = st0 & mask;
        let sl1 = st1 & mask;
        let sl2 = st2 & mask;
        let sl3 = st3 & mask;
        let e0 = tab[(k0 << CTX_RANS_BITS) + sl0 as usize];
        let e1 = tab[(k1 << CTX_RANS_BITS) + sl1 as usize];
        let e2 = tab[(k2 << CTX_RANS_BITS) + sl2 as usize];
        let e3 = tab[(k3 << CTX_RANS_BITS) + sl3 as usize];

        let f0 = ((e0 >> 8) & 0x7FF) + 1;
        let f1 = ((e1 >> 8) & 0x7FF) + 1;
        let f2 = ((e2 >> 8) & 0x7FF) + 1;
        let f3 = ((e3 >> 8) & 0x7FF) + 1;

        st0 = f0 * (st0 >> CTX_RANS_BITS) + sl0 - (e0 >> 19);
        st1 = f1 * (st1 >> CTX_RANS_BITS) + sl1 - (e1 >> 19);
        st2 = f2 * (st2 >> CTX_RANS_BITS) + sl2 - (e2 >> 19);
        st3 = f3 * (st3 >> CTX_RANS_BITS) + sl3 - (e3 >> 19);

        if end - pos >= 8 {
            let n0 = st0 < RANS_L;
            let w0 = u16::from_le_bytes([payload[pos], payload[pos + 1]]) as u32;
            st0 = if n0 { (st0 << 16) | w0 } else { st0 };
            pos += (n0 as usize) * 2;

            let n1 = st1 < RANS_L;
            let w1 = u16::from_le_bytes([payload[pos], payload[pos + 1]]) as u32;
            st1 = if n1 { (st1 << 16) | w1 } else { st1 };
            pos += (n1 as usize) * 2;

            let n2 = st2 < RANS_L;
            let w2 = u16::from_le_bytes([payload[pos], payload[pos + 1]]) as u32;
            st2 = if n2 { (st2 << 16) | w2 } else { st2 };
            pos += (n2 as usize) * 2;

            let n3 = st3 < RANS_L;
            let w3 = u16::from_le_bytes([payload[pos], payload[pos + 1]]) as u32;
            st3 = if n3 { (st3 << 16) | w3 } else { st3 };
            pos += (n3 as usize) * 2;
        } else {
            for st in [&mut st0, &mut st1, &mut st2, &mut st3] {
                if *st < RANS_L {
                    if pos + 2 > end {
                        return Err("ctx_rANS underrun".to_string());
                    }
                    *st = (*st << 16) | u16::from_le_bytes([payload[pos], payload[pos + 1]]) as u32;
                    pos += 2;
                }
            }
        }

        a0 = predict_val(a0, b0, c0, PRED).wrapping_add(unzig8((e0 as u8) as u32));
        a1 = predict_val(a1, b1, c1, PRED).wrapping_add(unzig8((e1 as u8) as u32));
        a2 = predict_val(a2, b2, c2, PRED).wrapping_add(unzig8((e2 as u8) as u32));
        a3 = predict_val(a3, b3, c3, PRED).wrapping_add(unzig8((e3 as u8) as u32));
        cr0[x] = a0;
        cr1[x] = a1;
        cr2[x] = a2;
        cr3[x] = a3;
        c0 = b0;
        c1 = b1;
        c2 = b2;
        c3 = b3;
    }
    *s0 = st0;
    *s1 = st1;
    *s2 = st2;
    *s3 = st3;
    *p = pos;
    Ok(())
}

fn decode_cont_rans(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let (mut out, l, mut pos, _trailer) = read_frame_meta(payload, expected_len)?;
    if l.height < 32 {
        return Err("ctx_rANS height too small".to_string());
    }
    let ch = l.channels;
    let w = l.width;
    let ct = *payload.get(pos).ok_or_else(|| "trunc ct".to_string())?;
    pos += 1;
    if ct > CT_SUB_BLUE {
        return Err("bad color transform".to_string());
    }
    let preds = take_slice(payload, &mut pos, ch)?;
    for &pd in preds {
        if pd > PRED_MED {
            return Err("bad predictor".to_string());
        }
    }

    // Packed u32 decode table (16 × 1024 × 4 B = 64 KiB): sym | ((f - 1) << 8) | (cum << 19).
    let mut tab = vec![0u32; CTX_RANS_COUNT * (CTX_RANS_SCALE as usize)];
    for ctx in 0..CTX_RANS_COUNT {
        let active = read_len(payload, &mut pos)?;
        if active == 0 || active > 256 {
            return Err("ctx_rANS active count".to_string());
        }
        let mut seen = [false; 256];
        let mut acc = 0u32;
        let base = ctx << CTX_RANS_BITS;
        for _ in 0..active {
            let sym = *payload.get(pos).ok_or_else(|| "ctx_rANS trunc sym".to_string())? as usize;
            pos += 1;
            let f = u32::try_from(read_varint(payload, &mut pos)?)
                .map_err(|_| "ctx_rANS freq overflow".to_string())?;
            if f == 0 || f > CTX_RANS_SCALE || seen[sym] || f > CTX_RANS_SCALE - acc {
                return Err("ctx_rANS invalid freq".to_string());
            }
            seen[sym] = true;
            let entry = (sym as u32) | ((f - 1) << 8) | (acc << 19);
            tab[base + acc as usize..base + (acc + f) as usize].fill(entry);
            acc += f;
        }
        if acc != CTX_RANS_SCALE {
            return Err("ctx_rANS freq sum".to_string());
        }
    }
    if payload.len().saturating_sub(pos) < 16 {
        return Err("ctx_rANS states trunc".to_string());
    }
    let mut s0 = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
    let mut s1 = u32::from_le_bytes(payload[pos + 4..pos + 8].try_into().unwrap());
    let mut s2 = u32::from_le_bytes(payload[pos + 8..pos + 12].try_into().unwrap());
    let mut s3 = u32::from_le_bytes(payload[pos + 12..pos + 16].try_into().unwrap());
    pos += 16;
    if s0 < RANS_L || s1 < RANS_L || s2 < RANS_L || s3 < RANS_L {
        return Err("ctx_rANS initial state underflow".to_string());
    }
    let rev_len = read_len(payload, &mut pos)?;
    if (rev_len & 1) != 0 || pos.checked_add(rev_len) != Some(payload.len()) {
        return Err("ctx_rANS payload len".to_string());
    }
    let mut p = pos;
    let end = payload.len();

    let h_common = l.height / 4;
    let rem_h = l.height - 4 * h_common;
    let mut prev = [
        vec![0u8; ch * w],
        vec![0u8; ch * w],
        vec![0u8; ch * w],
        vec![0u8; ch * w],
    ];
    let mut cur = [
        vec![0u8; ch * w],
        vec![0u8; ch * w],
        vec![0u8; ch * w],
        vec![0u8; ch * w],
    ];

    for ly in 0..h_common {
        for k in 0..ch {
            let pred_id = preds[k];
            let lo = k * w;
            let hi = lo + w;
            if ly == 0 {
                let mut a0 = 0u8;
                let mut a1 = 0u8;
                let mut a2 = 0u8;
                let mut a3 = 0u8;
                for x in 0..w {
                    let c0 = grad_ctx16(a0, a0, a0, a0);
                    let c1 = grad_ctx16(a1, a1, a1, a1);
                    let c2 = grad_ctx16(a2, a2, a2, a2);
                    let c3 = grad_ctx16(a3, a3, a3, a3);
                    a0 = ctx_rans_dec_px(&mut s0, &tab, c0, a0, payload, &mut p)?;
                    a1 = ctx_rans_dec_px(&mut s1, &tab, c1, a1, payload, &mut p)?;
                    a2 = ctx_rans_dec_px(&mut s2, &tab, c2, a2, payload, &mut p)?;
                    a3 = ctx_rans_dec_px(&mut s3, &tab, c3, a3, payload, &mut p)?;
                    cur[0][lo + x] = a0;
                    cur[1][lo + x] = a1;
                    cur[2][lo + x] = a2;
                    cur[3][lo + x] = a3;
                }
            } else {
                let [p_a, p_b, p_c, p_d] = &prev;
                let [c_a, c_b, c_c, c_d] = &mut cur;
                let (pr0, pr1, pr2, pr3) = (&p_a[lo..hi], &p_b[lo..hi], &p_c[lo..hi], &p_d[lo..hi]);
                let (cr0, cr1, cr2, cr3) = (
                    &mut c_a[lo..hi],
                    &mut c_b[lo..hi],
                    &mut c_c[lo..hi],
                    &mut c_d[lo..hi],
                );
                let (b0, b1, b2, b3) = (pr0[0], pr1[0], pr2[0], pr3[0]);
                let (d0, d1, d2, d3) = if w > 1 {
                    (pr0[1], pr1[1], pr2[1], pr3[1])
                } else {
                    (b0, b1, b2, b3)
                };
                let a0 = ctx_rans_dec_px(&mut s0, &tab, grad_ctx16(b0, b0, b0, d0), b0, payload, &mut p)?;
                let a1 = ctx_rans_dec_px(&mut s1, &tab, grad_ctx16(b1, b1, b1, d1), b1, payload, &mut p)?;
                let a2 = ctx_rans_dec_px(&mut s2, &tab, grad_ctx16(b2, b2, b2, d2), b2, payload, &mut p)?;
                let a3 = ctx_rans_dec_px(&mut s3, &tab, grad_ctx16(b3, b3, b3, d3), b3, payload, &mut p)?;
                cr0[0] = a0;
                cr1[0] = a1;
                cr2[0] = a2;
                cr3[0] = a3;
                match pred_id {
                    PRED_LEFT => decode_ctx_row_specialized::<PRED_LEFT>(w, pr0, pr1, pr2, pr3, cr0, cr1, cr2, cr3, a0, a1, a2, a3, &mut s0, &mut s1, &mut s2, &mut s3, &tab, payload, &mut p)?,
                    PRED_UP => decode_ctx_row_specialized::<PRED_UP>(w, pr0, pr1, pr2, pr3, cr0, cr1, cr2, cr3, a0, a1, a2, a3, &mut s0, &mut s1, &mut s2, &mut s3, &tab, payload, &mut p)?,
                    PRED_AVG => decode_ctx_row_specialized::<PRED_AVG>(w, pr0, pr1, pr2, pr3, cr0, cr1, cr2, cr3, a0, a1, a2, a3, &mut s0, &mut s1, &mut s2, &mut s3, &tab, payload, &mut p)?,
                    PRED_PAETH => decode_ctx_row_specialized::<PRED_PAETH>(w, pr0, pr1, pr2, pr3, cr0, cr1, cr2, cr3, a0, a1, a2, a3, &mut s0, &mut s1, &mut s2, &mut s3, &tab, payload, &mut p)?,
                    _ => decode_ctx_row_specialized::<PRED_MED>(w, pr0, pr1, pr2, pr3, cr0, cr1, cr2, cr3, a0, a1, a2, a3, &mut s0, &mut s1, &mut s2, &mut s3, &tab, payload, &mut p)?,
                }
            }
        }
        for s in 0..4usize {
            write_row_out(&mut out, &l, s * h_common + ly, &cur[s], ct);
            std::mem::swap(&mut prev[s], &mut cur[s]);
        }
    }

    // Remainder rows on stripe 3.
    for ly in h_common..h_common + rem_h {
        for k in 0..ch {
            let pred_id = preds[k];
            let lo = k * w;
            for x in 0..w {
                let (a, b, c, d) = if x > 0 && x + 1 < w {
                    (cur[3][lo + x - 1], prev[3][lo + x], prev[3][lo + x - 1], prev[3][lo + x + 1])
                } else if x == 0 {
                    let bv = prev[3][lo];
                    (bv, bv, bv, if w > 1 { prev[3][lo + 1] } else { bv })
                } else {
                    (cur[3][lo + x - 1], prev[3][lo + x], prev[3][lo + x - 1], prev[3][lo + x])
                };
                let pd = if x > 0 { predict_val(a, b, c, pred_id) } else { b };
                cur[3][lo + x] = ctx_rans_dec_px(&mut s3, &tab, grad_ctx16(a, b, c, d), pd, payload, &mut p)?;
            }
        }
        write_row_out(&mut out, &l, 3 * h_common + ly, &cur[3], ct);
        std::mem::swap(&mut prev[3], &mut cur[3]);
    }
    if p != end {
        return Err("ctx_rANS trailing bytes".to_string());
    }
    Ok(out)
}

// ---------- continuous-tone single-pass LOCO-I / adaptive Golomb-Rice (fallback for h < 32) ----------

#[inline]
fn rice_k(sum_a: u32, count: u32) -> u32 {
    let mut k = 0u32;
    let mut thresh = count;
    while k < 7 && thresh < sum_a {
        thresh <<= 1;
        k += 1;
    }
    k
}

#[inline]
fn ctx_update(a_arr: &mut [u32; NUM_CTX], n_arr: &mut [u32; NUM_CTX], ctx: usize, z: u32) {
    a_arr[ctx] += z;
    n_arr[ctx] += 1;
    if n_arr[ctx] >= 64 {
        a_arr[ctx] >>= 1;
        n_arr[ctx] = (n_arr[ctx] >> 1).max(1);
    }
}

fn is_gray_rgb(data: &[u8], l: &Layout) -> bool {
    if l.channels < 3 {
        return false;
    }
    let ch = l.channels;
    let w = l.width;
    for y in 0..l.height {
        let row = &data[l.start + y * l.stride..][..w * ch];
        for px in row.chunks_exact(ch) {
            if px[0] != px[1] || px[1] != px[2] {
                return false;
            }
        }
    }
    true
}

fn encode_continuous(data: &[u8], l: &Layout, _level: u8) -> Vec<u8> {
    let gray_dup = is_gray_rgb(data, l);
    let (mut ct, preds) = probe_color_and_pred(data, l);
    let ch = l.channels;
    let enc_ch = if gray_dup {
        ct = CT_GRAY_DUP;
        if ch == 4 { 2 } else { 1 }
    } else {
        ch
    };
    let w = l.width;
    let mut bw = BitWriter::with_capacity(data.len() / 2 + 64);

    let mut prev = vec![0u8; enc_ch * w];
    let mut cur = vec![0u8; enc_ch * w];
    let mut a_stat = [[2u32; NUM_CTX]; 4];
    let mut n_stat = [[1u32; NUM_CTX]; 4];
    let mut run_idx = [0usize; 4];

    for y in 0..l.height {
        let row = &data[l.start + y * l.stride..][..w * ch];
        if ch == 1 {
            cur.copy_from_slice(row);
        } else if gray_dup && ch == 3 {
            for (x, px) in row.chunks_exact(3).enumerate() {
                cur[x] = px[0];
            }
        } else if gray_dup {
            for (x, px) in row.chunks_exact(4).enumerate() {
                cur[x] = px[0];
                cur[w + x] = px[3];
            }
        } else if ch == 3 {
            for (x, px) in row.chunks_exact(3).enumerate() {
                let (c0, c1, c2) = fwd_color(px[0], px[1], px[2], ct);
                cur[x] = c0;
                cur[w + x] = c1;
                cur[2 * w + x] = c2;
            }
        } else {
            for (x, px) in row.chunks_exact(4).enumerate() {
                let (c0, c1, c2) = fwd_color(px[0], px[1], px[2], ct);
                cur[x] = c0;
                cur[w + x] = c1;
                cur[2 * w + x] = c2;
                cur[3 * w + x] = px[3];
            }
        }

        for k in 0..enc_ch {
            let pr = &prev[k * w..(k + 1) * w];
            let cr = &cur[k * w..(k + 1) * w];
            let pred_id = preds[k];
            let a_s = &mut a_stat[k];
            let n_s = &mut n_stat[k];
            let r_i = &mut run_idx[k];

            let mut x = 0usize;
            while x < w {
                let (a, b, c, d) = if y > 0 && x > 0 && x + 1 < w {
                    (cr[x - 1], pr[x], pr[x - 1], pr[x + 1])
                } else if y == 0 {
                    let av = if x == 0 { 0 } else { cr[x - 1] };
                    (av, av, av, av)
                } else if x == 0 {
                    let bv = pr[0];
                    (bv, bv, bv, if w > 1 { pr[1] } else { bv })
                } else {
                    (cr[x - 1], pr[x], pr[x - 1], pr[x])
                };

                if ((a ^ b) | (b ^ c) | (c ^ d)) == 0 {
                    let mut run = 0usize;
                    while x + run < w && cr[x + run] == a {
                        run += 1;
                    }
                    let mut rem = run;
                    let mut pos_x = x;
                    loop {
                        let j = J_TABLE[*r_i] as u32;
                        let step = 1usize << j;
                        if pos_x + step <= w {
                            if rem >= step {
                                bw.write_bits(1, 1);
                                rem -= step;
                                pos_x += step;
                                *r_i = (*r_i + 1).min(31);
                                if pos_x == w {
                                    break;
                                }
                            } else {
                                bw.write_bits(rem as u64, 1 + j);
                                *r_i = r_i.saturating_sub(1);
                                pos_x += rem;
                                let diff = cr[pos_x].wrapping_sub(a);
                                let z = zig8(diff) - 1;
                                let rk = rice_k(a_s[0], n_s[0]);
                                bw.write_rice(z, rk);
                                ctx_update(a_s, n_s, 0, z + 1);
                                pos_x += 1;
                                break;
                            }
                        } else if pos_x + rem == w {
                            bw.write_bits(1, 1);
                            pos_x = w;
                            break;
                        } else {
                            bw.write_bits(rem as u64, 1 + j);
                            *r_i = r_i.saturating_sub(1);
                            pos_x += rem;
                            let diff = cr[pos_x].wrapping_sub(a);
                            let z = zig8(diff) - 1;
                            let rk = rice_k(a_s[0], n_s[0]);
                            bw.write_rice(z, rk);
                            ctx_update(a_s, n_s, 0, z + 1);
                            pos_x += 1;
                            break;
                        }
                    }
                    x = pos_x;
                    continue;
                }

                let ctx = grad_ctx(a, b, c, d);
                let p = if y > 0 && x > 0 {
                    predict_val(a, b, c, pred_id)
                } else if y == 0 {
                    a
                } else {
                    b
                };
                let z = zig8(cr[x].wrapping_sub(p));
                let rk = rice_k(a_s[ctx], n_s[ctx]);
                bw.write_rice(z, rk);
                ctx_update(a_s, n_s, ctx, z);
                x += 1;
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    let bs = bw.finish();
    let mut out = Vec::with_capacity(bs.len() + 128);
    out.push(MODE_CONT);
    write_frame_meta(&mut out, data, l);
    out.push(ct);
    out.extend_from_slice(&preds[..enc_ch]);
    write_varint(&mut out, bs.len() as u64);
    out.extend_from_slice(&bs);
    out
}

fn decode_continuous(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let (mut out, l, mut pos, _trailer) = read_frame_meta(payload, expected_len)?;
    let ch = l.channels;
    let w = l.width;
    let ct = *payload.get(pos).ok_or_else(|| "trunc ct".to_string())?;
    pos += 1;
    if ct > CT_GRAY_DUP || (ct == CT_GRAY_DUP && ch < 3) {
        return Err("bad color transform".to_string());
    }
    let gray_dup = ct == CT_GRAY_DUP;
    let enc_ch = if gray_dup {
        if ch == 4 { 2 } else { 1 }
    } else {
        ch
    };
    let preds = take_slice(payload, &mut pos, enc_ch)?;
    for &p in preds {
        if p > PRED_MED {
            return Err("bad predictor".to_string());
        }
    }
    let bs_len = read_len(payload, &mut pos)?;
    let bs = take_slice(payload, &mut pos, bs_len)?;
    if pos != payload.len() {
        return Err("trailing bytes in raster frame".to_string());
    }

    let mut br = BitReader::new(bs);
    let mut prev = vec![0u8; enc_ch * w];
    let mut cur = vec![0u8; enc_ch * w];
    let mut a_stat = [[2u32; NUM_CTX]; 4];
    let mut n_stat = [[1u32; NUM_CTX]; 4];
    let mut run_idx = [0usize; 4];

    for y in 0..l.height {
        for k in 0..enc_ch {
            let pr = &prev[k * w..(k + 1) * w];
            let cr = &mut cur[k * w..(k + 1) * w];
            let pred_id = preds[k];
            let a_s = &mut a_stat[k];
            let n_s = &mut n_stat[k];
            let r_i = &mut run_idx[k];

            let mut x = 0usize;
            while x < w {
                let (a, b, c, d) = if y > 0 && x > 0 && x + 1 < w {
                    (cr[x - 1], pr[x], pr[x - 1], pr[x + 1])
                } else if y == 0 {
                    let av = if x == 0 { 0 } else { cr[x - 1] };
                    (av, av, av, av)
                } else if x == 0 {
                    let bv = pr[0];
                    (bv, bv, bv, if w > 1 { pr[1] } else { bv })
                } else {
                    (cr[x - 1], pr[x], pr[x - 1], pr[x])
                };

                if ((a ^ b) | (b ^ c) | (c ^ d)) == 0 {
                    loop {
                        let j = J_TABLE[*r_i] as u32;
                        let step = 1usize << j;
                        let bit = br.read_bit()?;
                        if bit == 1 {
                            if x + step <= w {
                                cr[x..x + step].fill(a);
                                x += step;
                                *r_i = (*r_i + 1).min(31);
                                if x == w {
                                    break;
                                }
                            } else {
                                cr[x..w].fill(a);
                                x = w;
                                break;
                            }
                        } else {
                            let rem = br.read_bits(j)? as usize;
                            if rem >= step || x + rem >= w {
                                return Err("invalid run remainder".to_string());
                            }
                            cr[x..x + rem].fill(a);
                            x += rem;
                            *r_i = r_i.saturating_sub(1);
                            let rk = rice_k(a_s[0], n_s[0]);
                            let z = br.read_rice(rk)?;
                            let z1 = z.checked_add(1).ok_or_else(|| "rice overflow".to_string())?;
                            if z1 > 255 {
                                return Err("rice byte OOB".to_string());
                            }
                            cr[x] = a.wrapping_add(unzig8(z1));
                            ctx_update(a_s, n_s, 0, z1);
                            x += 1;
                            break;
                        }
                    }
                    continue;
                }

                let ctx = grad_ctx(a, b, c, d);
                let p = if y > 0 && x > 0 {
                    predict_val(a, b, c, pred_id)
                } else if y == 0 {
                    a
                } else {
                    b
                };
                let rk = rice_k(a_s[ctx], n_s[ctx]);
                let z = br.read_rice(rk)?;
                if z > 255 {
                    return Err("rice byte OOB".to_string());
                }
                cr[x] = p.wrapping_add(unzig8(z));
                ctx_update(a_s, n_s, ctx, z);
                x += 1;
            }
        }

        let row_out = &mut out[l.start + y * l.stride..][..w * ch];
        if ch == 1 {
            row_out.copy_from_slice(&cur);
        } else if gray_dup && ch == 3 {
            for (x, px) in row_out.chunks_exact_mut(3).enumerate() {
                let g = cur[x];
                px[0] = g;
                px[1] = g;
                px[2] = g;
            }
        } else if gray_dup {
            for (x, px) in row_out.chunks_exact_mut(4).enumerate() {
                let g = cur[x];
                px[0] = g;
                px[1] = g;
                px[2] = g;
                px[3] = cur[w + x];
            }
        } else if ch == 3 {
            for (x, px) in row_out.chunks_exact_mut(3).enumerate() {
                let (r, g, b) = inv_color(cur[x], cur[w + x], cur[2 * w + x], ct);
                px[0] = r;
                px[1] = g;
                px[2] = b;
            }
        } else {
            for (x, px) in row_out.chunks_exact_mut(4).enumerate() {
                let (r, g, b) = inv_color(cur[x], cur[w + x], cur[2 * w + x], ct);
                px[0] = r;
                px[1] = g;
                px[2] = b;
                px[3] = cur[3 * w + x];
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    if out.len() != expected_len {
        return Err("raster decoded length mismatch".to_string());
    }
    Ok(out)
}

// ---------- 16-bit PGM/PPM (P5/P6 with 256 <= maxval <= 65535, big-endian samples) ----------

#[derive(Clone, Copy)]
struct Pnm16Layout {
    start: usize,
    width: usize,
    height: usize,
    channels: usize,
}

impl Pnm16Layout {
    fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 12 || !matches!(&data[..2], b"P5" | b"P6") || !data[2].is_ascii_whitespace() {
            return None;
        }
        let channels = if data[1] == b'5' { 1 } else { 3 };
        let mut pos = 2usize;
        let width = pnm_number(data, &mut pos)?;
        let height = pnm_number(data, &mut pos)?;
        let maxval = pnm_number(data, &mut pos)?;
        if !(256..=65535).contains(&maxval) || !data.get(pos)?.is_ascii_whitespace() {
            return None;
        }
        let size = width.checked_mul(channels)?.checked_mul(height)?.checked_mul(2)?;
        let end_hdr = data.len().checked_sub(size)?;
        if end_hdr != pos + 1 && data.get(pos..end_hdr)? != b"\r\n" {
            return None;
        }
        Some(Self {
            start: end_hdr,
            width,
            height,
            channels,
        })
    }
}

fn encode_pnm16(data: &[u8], l: &Pnm16Layout) -> Option<Vec<u8>> {
    let n_samples = l.width.checked_mul(l.height)?.checked_mul(l.channels)?;
    if n_samples < 16 {
        return None;
    }
    let ch = l.channels;
    let w = l.width;
    let stride16 = w * ch;
    let px = &data[l.start..];
    let mut hi_res = Vec::with_capacity(n_samples);
    let mut lo_res = Vec::with_capacity(n_samples);
    let mut prev = vec![0u16; stride16];
    let mut cur = vec![0u16; stride16];
    for y in 0..l.height {
        let row = &px[y * stride16 * 2..(y + 1) * stride16 * 2];
        for (dst, pair) in cur.iter_mut().zip(row.chunks_exact(2)) {
            *dst = u16::from_be_bytes([pair[0], pair[1]]);
        }
        for k in 0..ch {
            for x in 0..w {
                let idx = x * ch + k;
                let v = cur[idx];
                let pred = if y == 0 && x == 0 {
                    0u16
                } else if y == 0 {
                    cur[idx - ch]
                } else if x == 0 {
                    prev[idx]
                } else {
                    let a = cur[idx - ch] as i32;
                    let b = prev[idx] as i32;
                    let c = prev[idx - ch] as i32;
                    let lo = a.min(b);
                    let hi = a.max(b);
                    if c >= hi {
                        lo as u16
                    } else if c <= lo {
                        hi as u16
                    } else {
                        (a + b - c).clamp(0, 65535) as u16
                    }
                };
                let d = v.wrapping_sub(pred);
                hi_res.push((d >> 8) as u8);
                lo_res.push(d as u8);
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let hi_c = rans_encode(&hi_res);
    let lo_c = rans_encode(&lo_res);
    let mut out = Vec::with_capacity(hi_c.len() + lo_c.len() + l.start + 32);
    out.push(MODE_PNM16);
    write_varint(&mut out, l.start as u64);
    write_varint(&mut out, l.width as u64);
    write_varint(&mut out, l.height as u64);
    out.push(l.channels as u8);
    out.extend_from_slice(&data[..l.start]);
    write_varint(&mut out, hi_c.len() as u64);
    out.extend_from_slice(&hi_c);
    write_varint(&mut out, lo_c.len() as u64);
    out.extend_from_slice(&lo_c);
    (out.len() < data.len()).then_some(out)
}

fn decode_pnm16(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut pos = 1usize;
    let start = read_len(payload, &mut pos)?;
    let width = read_len(payload, &mut pos)?;
    let height = read_len(payload, &mut pos)?;
    let ch = *payload.get(pos).ok_or_else(|| "trunc pnm16 ch".to_string())? as usize;
    pos += 1;
    if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM || !matches!(ch, 1 | 3) {
        return Err("invalid pnm16 geometry".to_string());
    }
    let stride16 = width.checked_mul(ch).ok_or_else(|| "pnm16 overflow".to_string())?;
    let n_samples = stride16.checked_mul(height).ok_or_else(|| "pnm16 overflow".to_string())?;
    let body = n_samples.checked_mul(2).ok_or_else(|| "pnm16 overflow".to_string())?;
    if start > MAX_TRAILER_OR_HEADER || start.checked_add(body) != Some(expected_len) {
        return Err("pnm16 size bounds".to_string());
    }
    let hdr = take_slice(payload, &mut pos, start)?;
    let hi_len = read_len(payload, &mut pos)?;
    let hi_c = take_slice(payload, &mut pos, hi_len)?;
    let lo_len = read_len(payload, &mut pos)?;
    let lo_c = take_slice(payload, &mut pos, lo_len)?;
    if pos != payload.len() {
        return Err("trailing pnm16 bytes".to_string());
    }
    let hi_r = rans_decode(hi_c, n_samples)?;
    let lo_r = rans_decode(lo_c, n_samples)?;
    let mut out = vec![0u8; expected_len];
    out[..start].copy_from_slice(hdr);
    let mut prev = vec![0u16; stride16];
    let mut cur = vec![0u16; stride16];
    let mut ri = 0usize;
    for y in 0..height {
        for k in 0..ch {
            for x in 0..width {
                let idx = x * ch + k;
                let pred = if y == 0 && x == 0 {
                    0u16
                } else if y == 0 {
                    cur[idx - ch]
                } else if x == 0 {
                    prev[idx]
                } else {
                    let a = cur[idx - ch] as i32;
                    let b = prev[idx] as i32;
                    let c = prev[idx - ch] as i32;
                    let lo = a.min(b);
                    let hi = a.max(b);
                    if c >= hi {
                        lo as u16
                    } else if c <= lo {
                        hi as u16
                    } else {
                        (a + b - c).clamp(0, 65535) as u16
                    }
                };
                let d = ((hi_r[ri] as u16) << 8) | (lo_r[ri] as u16);
                ri += 1;
                cur[idx] = pred.wrapping_add(d);
            }
        }
        let row_out = &mut out[start + y * stride16 * 2..][..stride16 * 2];
        for (dst, &v) in row_out.chunks_exact_mut(2).zip(&cur) {
            dst.copy_from_slice(&v.to_be_bytes());
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(out)
}

// ---------- fast 4-lane canonical Huffman (level <= 5, <=11-bit LUT = 4 KiB L1D) ----------

const HUFF_MAX_BITS: u32 = 11;
const HUFF_LUT_SIZE: usize = 1 << HUFF_MAX_BITS;

fn build_huff11_lengths(counts: &[u32; 256]) -> ([u8; 256], usize) {
    let mut active_syms = [0usize; 256];
    let mut active = 0usize;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            active_syms[active] = s;
            active += 1;
        }
    }
    let mut lens = [0u8; 256];
    if active == 0 {
        return (lens, 0);
    }
    if active == 1 {
        lens[active_syms[0]] = 1;
        return (lens, 1);
    }
    // O(active) Moffat/Turpin 2-queue Huffman tree on <=256 leaves (stack-only, zero heap allocs).
    let mut order = [0usize; 256];
    order[..active].copy_from_slice(&active_syms[..active]);
    order[..active].sort_unstable_by_key(|&s| (counts[s], s));
    let mut weight = [0u64; 512];
    let mut parent = [u16::MAX; 512];
    for i in 0..active {
        weight[i] = counts[order[i]] as u64;
    }
    let mut l_head = 0usize;
    let mut i_head = active;
    let mut i_tail = active;
    for _ in 0..(active - 1) {
        let mut pick = [0usize; 2];
        for p in &mut pick {
            let take_leaf = if l_head >= active {
                false
            } else if i_head >= i_tail {
                true
            } else {
                weight[l_head] <= weight[i_head]
            };
            if take_leaf {
                *p = l_head;
                l_head += 1;
            } else {
                *p = i_head;
                i_head += 1;
            }
        }
        weight[i_tail] = weight[pick[0]] + weight[pick[1]];
        parent[pick[0]] = i_tail as u16;
        parent[pick[1]] = i_tail as u16;
        i_tail += 1;
    }
    for i in 0..active {
        let mut d = 0u8;
        let mut cur = i;
        while parent[cur] != u16::MAX {
            d = d.saturating_add(1);
            cur = parent[cur] as usize;
        }
        lens[order[i]] = d.clamp(1, HUFF_MAX_BITS as u8);
    }
    // Enforce exact Kraft sum == 2^11 for bounded-length canonical Huffman.
    let mut kraft: u32 = order[..active]
        .iter()
        .map(|&s| 1u32 << (HUFF_MAX_BITS - lens[s] as u32))
        .sum();
    while kraft > HUFF_LUT_SIZE as u32 {
        let idx = order[..active]
            .iter()
            .copied()
            .find(|&s| (lens[s] as u32) < HUFF_MAX_BITS)
            .expect("active <= 256 guarantees Kraft <= 2048");
        lens[idx] += 1;
        kraft -= 1u32 << (HUFF_MAX_BITS - lens[idx] as u32);
    }
    while kraft < HUFF_LUT_SIZE as u32 {
        let gap = HUFF_LUT_SIZE as u32 - kraft;
        let idx = order[..active]
            .iter()
            .rev()
            .copied()
            .find(|&s| lens[s] > 1 && (1u32 << (HUFF_MAX_BITS - lens[s] as u32)) <= gap)
            .expect("Kraft gap divisible by smallest weight");
        kraft += 1u32 << (HUFF_MAX_BITS - lens[idx] as u32);
        lens[idx] -= 1;
    }
    (lens, active)
}

fn canonical_codes(lens: &[u8; 256]) -> [u16; 256] {
    let mut bl_count = [0u32; HUFF_MAX_BITS as usize + 1];
    for &l in lens {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next_code = [0u32; HUFF_MAX_BITS as usize + 1];
    let mut code = 0u32;
    for b in 1..=HUFF_MAX_BITS as usize {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    let mut codes = [0u16; 256];
    for s in 0..256 {
        let l = lens[s] as usize;
        if l > 0 {
            codes[s] = next_code[l] as u16;
            next_code[l] += 1;
        }
    }
    codes
}

#[allow(dead_code)]
fn huff11_encode_4way(data: &[u8], counts: &[u32; 256]) -> Vec<u8> {
    if data.is_empty() {
        return vec![0];
    }
    let (lens, active) = build_huff11_lengths(counts);
    if active == 1 {
        let sym = lens.iter().position(|&l| l > 0).unwrap() as u8;
        return vec![1, sym];
    }
    let codes = canonical_codes(&lens);
    let q_cap = data.len() / 4 + 16;
    let (mut b0, mut b1, mut b2, mut b3) = (0u64, 0u64, 0u64, 0u64);
    let (mut n0, mut n1, mut n2, mut n3) = (0u32, 0u32, 0u32, 0u32);
    let mut l0 = Vec::with_capacity(q_cap);
    let mut l1 = Vec::with_capacity(q_cap);
    let mut l2 = Vec::with_capacity(q_cap);
    let mut l3 = Vec::with_capacity(q_cap);
    let mut chunks = data.chunks_exact(4);
    for ch in &mut chunks {
        let (s0, s1, s2, s3) = (ch[0] as usize, ch[1] as usize, ch[2] as usize, ch[3] as usize);
        let (c0, len0) = (codes[s0] as u64, lens[s0] as u32);
        let (c1, len1) = (codes[s1] as u64, lens[s1] as u32);
        let (c2, len2) = (codes[s2] as u64, lens[s2] as u32);
        let (c3, len3) = (codes[s3] as u64, lens[s3] as u32);
        n0 += len0; b0 |= c0 << (64 - n0);
        n1 += len1; b1 |= c1 << (64 - n1);
        n2 += len2; b2 |= c2 << (64 - n2);
        n3 += len3; b3 |= c3 << (64 - n3);
        if n0 >= 32 { l0.extend_from_slice(&((b0 >> 32) as u32).to_be_bytes()); b0 <<= 32; n0 -= 32; }
        if n1 >= 32 { l1.extend_from_slice(&((b1 >> 32) as u32).to_be_bytes()); b1 <<= 32; n1 -= 32; }
        if n2 >= 32 { l2.extend_from_slice(&((b2 >> 32) as u32).to_be_bytes()); b2 <<= 32; n2 -= 32; }
        if n3 >= 32 { l3.extend_from_slice(&((b3 >> 32) as u32).to_be_bytes()); b3 <<= 32; n3 -= 32; }
    }
    let mut bufs = [b0, b1, b2, b3];
    let mut bits = [n0, n1, n2, n3];
    let mut lanes = [l0, l1, l2, l3];
    for (lane, &b) in chunks.remainder().iter().enumerate() {
        let s = b as usize;
        let l = lens[s] as u32;
        let c = codes[s] as u64;
        let nb = bits[lane] + l;
        bufs[lane] |= c << (64 - nb);
        if nb >= 32 {
            lanes[lane].extend_from_slice(&((bufs[lane] >> 32) as u32).to_be_bytes());
            bufs[lane] <<= 32;
            bits[lane] = nb - 32;
        } else {
            bits[lane] = nb;
        }
    }
    for lane in 0..4usize {
        while bits[lane] > 0 {
            lanes[lane].push((bufs[lane] >> 56) as u8);
            bufs[lane] <<= 8;
            bits[lane] = bits[lane].saturating_sub(8);
        }
    }
    let total_lanes: usize = lanes.iter().map(|v| v.len()).sum();
    if total_lanes + active * 2 + 24 >= data.len() + 1 {
        let mut raw = Vec::with_capacity(data.len() + 1);
        raw.push(3);
        raw.extend_from_slice(data);
        return raw;
    }
    let mut out = Vec::with_capacity(total_lanes + active * 2 + 24);
    out.push(2);
    write_varint(&mut out, active as u64);
    for s in 0..256 {
        if lens[s] > 0 {
            out.push(s as u8);
            out.push(lens[s]);
        }
    }
    for lane in &lanes {
        write_varint(&mut out, lane.len() as u64);
    }
    for lane in &lanes {
        out.extend_from_slice(lane);
    }
    out
}

fn huff11_decode_4way(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if src.is_empty() {
        return Err("empty huff11 stream".to_string());
    }
    match src[0] {
        0 => {
            if expected_len == 0 && src.len() == 1 {
                Ok(Vec::new())
            } else {
                Err("huff11 empty mismatch".to_string())
            }
        }
        1 => {
            if src.len() != 2 {
                return Err("huff11 const len".to_string());
            }
            Ok(vec![src[1]; expected_len])
        }
        3 => {
            if expected_len.checked_add(1) != Some(src.len()) {
                return Err("huff11 raw len".to_string());
            }
            Ok(src[1..].to_vec())
        }
        2 => {
            let mut pos = 1usize;
            let active = read_len(src, &mut pos)?;
            if active < 2 || active > 256 {
                return Err("huff11 active count".to_string());
            }
            let mut lens = [0u8; 256];
            let mut kraft = 0u32;
            for _ in 0..active {
                let sym = *src.get(pos).ok_or_else(|| "huff11 trunc sym".to_string())? as usize;
                let l = *src.get(pos + 1).ok_or_else(|| "huff11 trunc len".to_string())?;
                pos += 2;
                if l == 0 || (l as u32) > HUFF_MAX_BITS || lens[sym] != 0 {
                    return Err("huff11 invalid code len".to_string());
                }
                lens[sym] = l;
                kraft += 1u32 << (HUFF_MAX_BITS - l as u32);
            }
            if kraft != HUFF_LUT_SIZE as u32 {
                return Err("huff11 invalid kraft sum".to_string());
            }
            let l0 = read_len(src, &mut pos)?;
            let l1 = read_len(src, &mut pos)?;
            let l2 = read_len(src, &mut pos)?;
            let l3 = read_len(src, &mut pos)?;
            let s0 = take_slice(src, &mut pos, l0)?;
            let s1 = take_slice(src, &mut pos, l1)?;
            let s2 = take_slice(src, &mut pos, l2)?;
            let s3 = take_slice(src, &mut pos, l3)?;
            if pos != src.len() {
                return Err("huff11 trailing bytes".to_string());
            }

            // Build 4 KiB L1D-resident decode LUT: sym | (len << 8).
            let codes = canonical_codes(&lens);
            let mut tab = [0u16; HUFF_LUT_SIZE];
            for s in 0..256 {
                let l = lens[s] as u32;
                if l > 0 {
                    let sh = HUFF_MAX_BITS - l;
                    let start = (codes[s] as usize) << sh;
                    let span = 1usize << sh;
                    let entry = (s as u16) | ((l as u16) << 8);
                    tab[start..start + span].fill(entry);
                }
            }

            let mut out = vec![0u8; expected_len];
            let (mut bp0, mut bp1, mut bp2, mut bp3) = (0usize, 0usize, 0usize, 0usize);
            let lim0 = s0.len().saturating_sub(8);
            let lim1 = s1.len().saturating_sub(8);
            let lim2 = s2.len().saturating_sub(8);
            let lim3 = s3.len().saturating_sub(8);
            let can_fast = s0.len() >= 8 && s1.len() >= 8 && s2.len() >= 8 && s3.len() >= 8;
            let mut i = 0usize;
            if can_fast {
                // 4 symbols per lane per u64 load (4 * 11 = 44 <= 57 valid bits, zero branches).
                while i + 16 <= expected_len {
                    let p0 = bp0 >> 3;
                    let p1 = bp1 >> 3;
                    let p2 = bp2 >> 3;
                    let p3 = bp3 >> 3;
                    if p0 > lim0 || p1 > lim1 || p2 > lim2 || p3 > lim3 {
                        break;
                    }
                    let mut b0 = u64::from_be_bytes(s0[p0..p0 + 8].try_into().unwrap()) << (bp0 & 7);
                    let mut b1 = u64::from_be_bytes(s1[p1..p1 + 8].try_into().unwrap()) << (bp1 & 7);
                    let mut b2 = u64::from_be_bytes(s2[p2..p2 + 8].try_into().unwrap()) << (bp2 & 7);
                    let mut b3 = u64::from_be_bytes(s3[p3..p3 + 8].try_into().unwrap()) << (bp3 & 7);
                    let mut t0 = 0usize;
                    let mut t1 = 0usize;
                    let mut t2 = 0usize;
                    let mut t3 = 0usize;
                    for step in 0..4usize {
                        let e0 = tab[(b0 >> 53) as usize];
                        let e1 = tab[(b1 >> 53) as usize];
                        let e2 = tab[(b2 >> 53) as usize];
                        let e3 = tab[(b3 >> 53) as usize];
                        let n0 = (e0 >> 8) as usize;
                        let n1 = (e1 >> 8) as usize;
                        let n2 = (e2 >> 8) as usize;
                        let n3 = (e3 >> 8) as usize;
                        let packed = ((e0 & 0xFF) as u32)
                            | (((e1 & 0xFF) as u32) << 8)
                            | (((e2 & 0xFF) as u32) << 16)
                            | (((e3 & 0xFF) as u32) << 24);
                        let o = i + step * 4;
                        out[o..o + 4].copy_from_slice(&packed.to_le_bytes());
                        b0 <<= n0; b1 <<= n1; b2 <<= n2; b3 <<= n3;
                        t0 += n0; t1 += n1; t2 += n2; t3 += n3;
                    }
                    bp0 += t0; bp1 += t1; bp2 += t2; bp3 += t3;
                    i += 16;
                }
                while i + 8 <= expected_len {
                    let p0 = bp0 >> 3;
                    let p1 = bp1 >> 3;
                    let p2 = bp2 >> 3;
                    let p3 = bp3 >> 3;
                    if p0 > lim0 || p1 > lim1 || p2 > lim2 || p3 > lim3 {
                        break;
                    }
                    let b0 = u64::from_be_bytes(s0[p0..p0 + 8].try_into().unwrap()) << (bp0 & 7);
                    let b1 = u64::from_be_bytes(s1[p1..p1 + 8].try_into().unwrap()) << (bp1 & 7);
                    let b2 = u64::from_be_bytes(s2[p2..p2 + 8].try_into().unwrap()) << (bp2 & 7);
                    let b3 = u64::from_be_bytes(s3[p3..p3 + 8].try_into().unwrap()) << (bp3 & 7);

                    let e0a = tab[(b0 >> 53) as usize];
                    let e1a = tab[(b1 >> 53) as usize];
                    let e2a = tab[(b2 >> 53) as usize];
                    let e3a = tab[(b3 >> 53) as usize];
                    let n0a = (e0a >> 8) as u32;
                    let n1a = (e1a >> 8) as u32;
                    let n2a = (e2a >> 8) as u32;
                    let n3a = (e3a >> 8) as u32;

                    let e0b = tab[((b0 << n0a) >> 53) as usize];
                    let e1b = tab[((b1 << n1a) >> 53) as usize];
                    let e2b = tab[((b2 << n2a) >> 53) as usize];
                    let e3b = tab[((b3 << n3a) >> 53) as usize];

                    out[i] = e0a as u8;
                    out[i + 1] = e1a as u8;
                    out[i + 2] = e2a as u8;
                    out[i + 3] = e3a as u8;
                    out[i + 4] = e0b as u8;
                    out[i + 5] = e1b as u8;
                    out[i + 6] = e2b as u8;
                    out[i + 7] = e3b as u8;

                    bp0 += (n0a + (e0b >> 8) as u32) as usize;
                    bp1 += (n1a + (e1b >> 8) as u32) as usize;
                    bp2 += (n2a + (e2b >> 8) as u32) as usize;
                    bp3 += (n3a + (e3b >> 8) as u32) as usize;
                    i += 8;
                }
            }
            let lanes = [s0, s1, s2, s3];
            let mut bps = [bp0, bp1, bp2, bp3];
            while i < expected_len {
                let lane = i & 3;
                let s = lanes[lane];
                let bp = bps[lane];
                let p = bp >> 3;
                let max_bits = s.len().checked_mul(8).ok_or_else(|| "huff11 bits overflow".to_string())?;
                if bp >= max_bits {
                    return Err("huff11 underrun".to_string());
                }
                let mut tmp = [0u8; 8];
                let avail = (s.len() - p).min(8);
                tmp[..avail].copy_from_slice(&s[p..p + avail]);
                let b = u64::from_be_bytes(tmp) << (bp & 7);
                let e = tab[(b >> 53) as usize];
                let l = (e >> 8) as usize;
                if l == 0 || bp + l > max_bits {
                    return Err("huff11 tail underrun".to_string());
                }
                out[i] = e as u8;
                bps[lane] = bp + l;
                i += 1;
            }
            for (lane, s) in lanes.iter().enumerate() {
                if (bps[lane] + 7) / 8 != s.len() {
                    return Err("huff11 lane len mismatch".to_string());
                }
            }
            Ok(out)
        }
        _ => Err("unknown huff11 tag".to_string()),
    }
}

#[allow(dead_code)]
fn encode_fast_huff(data: &[u8], l: &Layout) -> Vec<u8> {
    let ch = l.channels;
    let w = l.width;
    let mut res = vec![0u8; ch * w * l.height];
    let mut counts = [0u32; 256];
    let (ct, mut preds) = probe_color_and_pred(data, l);
    if l.height >= 16 && l.width >= 32 {
        let sample_rows = l.height.min(16);
        let step = (l.height / sample_rows).max(1);
        let cols = w.min(512);
        let mut up_sad = [0u64; 4];
        let mut best_sad = [0u64; 4];
        for sr in 1..sample_rows {
            let y = sr * step;
            let r_off = l.start + y * l.stride;
            let p_off = l.start + (y - 1) * l.stride;
            let (mut pa0, mut pa1, mut pa2, mut pa3) = (0u8, 0u8, 0u8, 0u8);
            let (mut pc0, mut pc1, mut pc2, mut pc3) = (0u8, 0u8, 0u8, 0u8);
            for x in 0..cols {
                let ro = r_off + x * ch;
                let po = p_off + x * ch;
                let (cur0, cur1, cur2, cur3, b0, b1, b2, b3) = if ch == 1 {
                    (data[ro], 0, 0, 0, data[po], 0, 0, 0)
                } else {
                    let (c0, c1, c2) = fwd_color(data[ro], data[ro + 1], data[ro + 2], ct);
                    let (pb0, pb1, pb2) = fwd_color(data[po], data[po + 1], data[po + 2], ct);
                    let c3 = if ch == 4 { data[ro + 3] } else { 0 };
                    let pb3 = if ch == 4 { data[po + 3] } else { 0 };
                    (c0, c1, c2, c3, pb0, pb1, pb2, pb3)
                };
                if x > 0 {
                    let cur = [cur0, cur1, cur2, cur3];
                    let a = [pa0, pa1, pa2, pa3];
                    let b = [b0, b1, b2, b3];
                    let c = [pc0, pc1, pc2, pc3];
                    for k in 0..ch {
                        let du = cur[k].wrapping_sub(b[k]);
                        up_sad[k] += (du as i8).unsigned_abs() as u64;
                        let db = cur[k].wrapping_sub(predict_val(a[k], b[k], c[k], preds[k]));
                        best_sad[k] += (db as i8).unsigned_abs() as u64;
                    }
                }
                pa0 = cur0; pa1 = cur1; pa2 = cur2; pa3 = cur3;
                pc0 = b0; pc1 = b1; pc2 = b2; pc3 = b3;
            }
        }
        for k in 0..ch {
            if up_sad[k] <= best_sad[k].saturating_mul(142) / 100 {
                preds[k] = PRED_UP;
            }
        }
    }

    if ch == 1 && preds[0] == PRED_UP {
        // Zero-copy grayscale PRED_UP + 4-way split histogram (eliminates store-to-load stalls).
        let mut h0 = [0u32; 256];
        let mut h1 = [0u32; 256];
        let mut h2 = [0u32; 256];
        let mut h3 = [0u32; 256];
        let r0 = &data[l.start..l.start + w];
        res[0] = r0[0];
        h0[r0[0] as usize] += 1;
        for x in 1..w {
            let v = r0[x].wrapping_sub(r0[x - 1]);
            res[x] = v;
            h0[v as usize] += 1;
        }
        let mut ri = w;
        for y in 1..l.height {
            let pr = &data[l.start + (y - 1) * l.stride..][..w];
            let cr = &data[l.start + y * l.stride..][..w];
            let rrow = &mut res[ri..ri + w];
            ri += w;
            let mut rc = rrow.chunks_exact_mut(4);
            let mut cc = cr.chunks_exact(4);
            let mut pc = pr.chunks_exact(4);
            for ((d, cv), pv) in (&mut rc).zip(&mut cc).zip(&mut pc) {
                let v0 = cv[0].wrapping_sub(pv[0]);
                let v1 = cv[1].wrapping_sub(pv[1]);
                let v2 = cv[2].wrapping_sub(pv[2]);
                let v3 = cv[3].wrapping_sub(pv[3]);
                d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
                h0[v0 as usize] += 1;
                h1[v1 as usize] += 1;
                h2[v2 as usize] += 1;
                h3[v3 as usize] += 1;
            }
            for ((d, &cv), &pv) in rc.into_remainder().iter_mut().zip(cc.remainder()).zip(pc.remainder()) {
                let v = cv.wrapping_sub(pv);
                *d = v;
                h0[v as usize] += 1;
            }
        }
        for i in 0..256 {
            counts[i] = h0[i] + h1[i] + h2[i] + h3[i];
        }
        let comp = huff11_encode_4way(&res, &counts);
        let mut out = Vec::with_capacity(comp.len() + 128);
        out.push(MODE_FAST_HUFF);
        write_frame_meta(&mut out, data, l);
        out.push(ct);
        out.extend_from_slice(&preds[..1]);
        write_varint(&mut out, comp.len() as u64);
        out.extend_from_slice(&comp);
        return out;
    }

    let mut prev = vec![0u8; ch * w];
    let mut cur = vec![0u8; ch * w];
    let mut ri = 0usize;
    for y in 0..l.height {
        let row = &data[l.start + y * l.stride..][..w * ch];
        if ch == 1 {
            cur.copy_from_slice(row);
        } else if ch == 3 {
            for (x, px) in row.chunks_exact(3).enumerate() {
                let (c0, c1, c2) = fwd_color(px[0], px[1], px[2], ct);
                cur[x] = c0;
                cur[w + x] = c1;
                cur[2 * w + x] = c2;
            }
        } else {
            for (x, px) in row.chunks_exact(4).enumerate() {
                let (c0, c1, c2) = fwd_color(px[0], px[1], px[2], ct);
                cur[x] = c0;
                cur[w + x] = c1;
                cur[2 * w + x] = c2;
                cur[3 * w + x] = px[3];
            }
        }
        for k in 0..ch {
            let pr = &prev[k * w..(k + 1) * w];
            let cr = &cur[k * w..(k + 1) * w];
            let rrow = &mut res[ri..ri + w];
            ri += w;
            if y == 0 {
                rrow[0] = cr[0];
                counts[rrow[0] as usize] += 1;
                for x in 1..w {
                    let v = cr[x].wrapping_sub(cr[x - 1]);
                    rrow[x] = v;
                    counts[v as usize] += 1;
                }
            } else {
                rrow[0] = cr[0].wrapping_sub(pr[0]);
                counts[rrow[0] as usize] += 1;
                match preds[k] {
                    PRED_LEFT => {
                        for x in 1..w {
                            let v = cr[x].wrapping_sub(cr[x - 1]);
                            rrow[x] = v;
                            counts[v as usize] += 1;
                        }
                    }
                    PRED_UP => {
                        for ((d, &cv), &pv) in rrow[1..].iter_mut().zip(&cr[1..]).zip(&pr[1..]) {
                            let v = cv.wrapping_sub(pv);
                            *d = v;
                            counts[v as usize] += 1;
                        }
                    }
                    PRED_AVG => {
                        for x in 1..w {
                            let p = ((cr[x - 1] as u16 + pr[x] as u16) >> 1) as u8;
                            let v = cr[x].wrapping_sub(p);
                            rrow[x] = v;
                            counts[v as usize] += 1;
                        }
                    }
                    PRED_PAETH => {
                        for x in 1..w {
                            let v = cr[x].wrapping_sub(paeth(cr[x - 1], pr[x], pr[x - 1]));
                            rrow[x] = v;
                            counts[v as usize] += 1;
                        }
                    }
                    _ => {
                        for x in 1..w {
                            let v = cr[x].wrapping_sub(med(cr[x - 1], pr[x], pr[x - 1]));
                            rrow[x] = v;
                            counts[v as usize] += 1;
                        }
                    }
                }
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    let comp = huff11_encode_4way(&res, &counts);
    let mut out = Vec::with_capacity(comp.len() + 128);
    out.push(MODE_FAST_HUFF);
    write_frame_meta(&mut out, data, l);
    out.push(ct);
    out.extend_from_slice(&preds[..ch]);
    write_varint(&mut out, comp.len() as u64);
    out.extend_from_slice(&comp);
    out
}

fn decode_fast_huff(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let (mut out, l, mut pos, _trailer) = read_frame_meta(payload, expected_len)?;
    let ch = l.channels;
    let w = l.width;
    let ct = *payload.get(pos).ok_or_else(|| "trunc ct".to_string())?;
    pos += 1;
    if ct > CT_SUB_BLUE {
        return Err("bad color transform".to_string());
    }
    let preds = take_slice(payload, &mut pos, ch)?;
    for &p in preds {
        if p > PRED_MED {
            return Err("bad predictor".to_string());
        }
    }
    let comp_len = read_len(payload, &mut pos)?;
    let comp = take_slice(payload, &mut pos, comp_len)?;
    if pos != payload.len() {
        return Err("trailing bytes in fast huff raster frame".to_string());
    }
    let n_samples = ch
        .checked_mul(w)
        .and_then(|v| v.checked_mul(l.height))
        .ok_or_else(|| "fast huff raster overflow".to_string())?;
    let res = huff11_decode_4way(comp, n_samples)?;

    if ch == 1 {
        let mut ri = 0usize;
        if preds[0] == PRED_UP {
            let first = &mut out[l.start..l.start + w];
            first[0] = res[0];
            for x in 1..w {
                first[x] = first[x - 1].wrapping_add(res[x]);
            }
            ri = w;
            for y in 1..l.height {
                let (prev_half, cur_half) = out[l.start..].split_at_mut(y * l.stride);
                let pr = &prev_half[(y - 1) * l.stride..][..w];
                let cr = &mut cur_half[..w];
                let rrow = &res[ri..ri + w];
                ri += w;
                for ((d, &pv), &rv) in cr.iter_mut().zip(pr).zip(rrow) {
                    *d = pv.wrapping_add(rv);
                }
            }
        } else {
            let mut prev = vec![0u8; w];
            for y in 0..l.height {
                let cr = &mut out[l.start + y * l.stride..][..w];
                let rrow = &res[ri..ri + w];
                ri += w;
                if y == 0 {
                    cr[0] = rrow[0];
                    for x in 1..w {
                        cr[x] = cr[x - 1].wrapping_add(rrow[x]);
                    }
                } else {
                    cr[0] = prev[0].wrapping_add(rrow[0]);
                    match preds[0] {
                        PRED_LEFT => {
                            for x in 1..w {
                                cr[x] = cr[x - 1].wrapping_add(rrow[x]);
                            }
                        }
                        PRED_AVG => {
                            for x in 1..w {
                                cr[x] = (((cr[x - 1] as u16 + prev[x] as u16) >> 1) as u8).wrapping_add(rrow[x]);
                            }
                        }
                        PRED_PAETH => {
                            for x in 1..w {
                                cr[x] = paeth(cr[x - 1], prev[x], prev[x - 1]).wrapping_add(rrow[x]);
                            }
                        }
                        _ => {
                            for x in 1..w {
                                cr[x] = med(cr[x - 1], prev[x], prev[x - 1]).wrapping_add(rrow[x]);
                            }
                        }
                    }
                }
                prev.copy_from_slice(cr);
            }
        }
        return Ok(out);
    }

    let mut prev = vec![0u8; ch * w];
    let mut cur = vec![0u8; ch * w];
    let mut ri = 0usize;
    for y in 0..l.height {
        for k in 0..ch {
            let pr = &prev[k * w..(k + 1) * w];
            let cr = &mut cur[k * w..(k + 1) * w];
            let rrow = &res[ri..ri + w];
            ri += w;
            if y == 0 {
                cr[0] = rrow[0];
                for x in 1..w {
                    cr[x] = cr[x - 1].wrapping_add(rrow[x]);
                }
            } else {
                cr[0] = pr[0].wrapping_add(rrow[0]);
                match preds[k] {
                    PRED_LEFT => {
                        for x in 1..w {
                            cr[x] = cr[x - 1].wrapping_add(rrow[x]);
                        }
                    }
                    PRED_UP => {
                        for ((d, &pv), &rv) in cr[1..].iter_mut().zip(&pr[1..]).zip(&rrow[1..]) {
                            *d = pv.wrapping_add(rv);
                        }
                    }
                    PRED_AVG => {
                        for x in 1..w {
                            let p = ((cr[x - 1] as u16 + pr[x] as u16) >> 1) as u8;
                            cr[x] = p.wrapping_add(rrow[x]);
                        }
                    }
                    PRED_PAETH => {
                        for x in 1..w {
                            cr[x] = paeth(cr[x - 1], pr[x], pr[x - 1]).wrapping_add(rrow[x]);
                        }
                    }
                    _ => {
                        for x in 1..w {
                            cr[x] = med(cr[x - 1], pr[x], pr[x - 1]).wrapping_add(rrow[x]);
                        }
                    }
                }
            }
        }
        let row_out = &mut out[l.start + y * l.stride..][..w * ch];
        if ch == 3 {
            for (x, px) in row_out.chunks_exact_mut(3).enumerate() {
                let (r, g, b) = inv_color(cur[x], cur[w + x], cur[2 * w + x], ct);
                px[0] = r; px[1] = g; px[2] = b;
            }
        } else {
            for (x, px) in row_out.chunks_exact_mut(4).enumerate() {
                let (r, g, b) = inv_color(cur[x], cur[w + x], cur[2 * w + x], ct);
                px[0] = r; px[1] = g; px[2] = b; px[3] = cur[3 * w + x];
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(out)
}

// ---------- Flat-run + adaptive raw-byte Range Coder (sharp edges / anti-aliased graphics) ----------

fn rc_model_update(freqs: &mut [u16; 256], total: &mut u32, sym: usize) {
    let step = if *total < 512 { 8 } else { 16 };
    freqs[sym] += step;
    *total += step as u32;
    if *total > 4096 {
        let mut nt = 0u32;
        for f in freqs.iter_mut() {
            *f = (*f >> 1).max(1);
            nt += *f as u32;
        }
        *total = nt;
    }
}

fn rc_encode_sym(enc: &mut RangeEnc, freqs: &mut [u16; 256], total: &mut u32, sym: usize) {
    let mut cum = 0u32;
    for &f in &freqs[..sym] {
        cum += f as u32;
    }
    enc.encode(cum, freqs[sym] as u32, *total);
    rc_model_update(freqs, total, sym);
}

fn rc_decode_sym(dec: &mut RangeDec<'_>, freqs: &mut [u16; 256], total: &mut u32) -> Result<u8, String> {
    let (r, tgt) = dec.target(*total);
    let mut cum = 0u32;
    let mut sym = 0usize;
    while sym < 255 {
        let f = freqs[sym] as u32;
        if cum + f > tgt {
            break;
        }
        cum += f;
        sym += 1;
    }
    if sym >= 256 {
        return Err("cont_raw sym OOB".to_string());
    }
    dec.consume(r, cum, freqs[sym] as u32);
    rc_model_update(freqs, total, sym);
    Ok(sym as u8)
}

fn encode_cont_raw(data: &[u8], l: &Layout) -> Vec<u8> {
    let gray_dup = is_gray_rgb(data, l);
    let (mut ct, _) = probe_color_and_pred(data, l);
    let ch = l.channels;
    let enc_ch = if gray_dup {
        ct = CT_GRAY_DUP;
        if ch == 4 { 2 } else { 1 }
    } else {
        ch
    };
    let w = l.width;
    let mut rbw = BitWriter::with_capacity(data.len() / 8 + 64);
    let mut enc = RangeEnc::new();
    let mut f_term = [1u16; 256];
    let mut t_term = 256u32;
    let mut f_raw = [1u16; 256];
    let mut t_raw = 256u32;
    let mut run_idx = [0usize; 4];
    let mut prev = vec![0u8; enc_ch * w];
    let mut cur = vec![0u8; enc_ch * w];

    for y in 0..l.height {
        let row = &data[l.start + y * l.stride..][..w * ch];
        if ch == 1 {
            cur.copy_from_slice(row);
        } else if gray_dup && ch == 3 {
            for (x, px) in row.chunks_exact(3).enumerate() {
                cur[x] = px[0];
            }
        } else if gray_dup {
            for (x, px) in row.chunks_exact(4).enumerate() {
                cur[x] = px[0];
                cur[w + x] = px[3];
            }
        } else if ch == 3 {
            for (x, px) in row.chunks_exact(3).enumerate() {
                let (c0, c1, c2) = fwd_color(px[0], px[1], px[2], ct);
                cur[x] = c0; cur[w + x] = c1; cur[2 * w + x] = c2;
            }
        } else {
            for (x, px) in row.chunks_exact(4).enumerate() {
                let (c0, c1, c2) = fwd_color(px[0], px[1], px[2], ct);
                cur[x] = c0; cur[w + x] = c1; cur[2 * w + x] = c2; cur[3 * w + x] = px[3];
            }
        }
        for k in 0..enc_ch {
            let pr = &prev[k * w..(k + 1) * w];
            let cr = &cur[k * w..(k + 1) * w];
            let r_i = &mut run_idx[k];
            let mut x = 0usize;
            while x < w {
                let (a, b, c, d) = if y > 0 && x > 0 && x + 1 < w {
                    (cr[x - 1], pr[x], pr[x - 1], pr[x + 1])
                } else if y == 0 {
                    let av = if x == 0 { 0 } else { cr[x - 1] };
                    (av, av, av, av)
                } else if x == 0 {
                    let bv = pr[0];
                    (bv, bv, bv, if w > 1 { pr[1] } else { bv })
                } else {
                    (cr[x - 1], pr[x], pr[x - 1], pr[x])
                };
                if ((a ^ b) | (b ^ c) | (c ^ d)) == 0 {
                    let mut run = 0usize;
                    while x + run < w && cr[x + run] == a {
                        run += 1;
                    }
                    let mut rem = run;
                    let mut px_x = x;
                    loop {
                        let j = J_TABLE[*r_i] as u32;
                        let step = 1usize << j;
                        if px_x + step <= w {
                            if rem >= step {
                                rbw.write_bits(1, 1);
                                rem -= step;
                                px_x += step;
                                *r_i = (*r_i + 1).min(31);
                                if px_x == w {
                                    break;
                                }
                            } else {
                                rbw.write_bits(rem as u64, 1 + j);
                                *r_i = r_i.saturating_sub(1);
                                px_x += rem;
                                let diff = cr[px_x].wrapping_sub(a);
                                rc_encode_sym(&mut enc, &mut f_term, &mut t_term, diff as usize);
                                px_x += 1;
                                break;
                            }
                        } else if px_x + rem == w {
                            rbw.write_bits(1, 1);
                            px_x = w;
                            break;
                        } else {
                            rbw.write_bits(rem as u64, 1 + j);
                            *r_i = r_i.saturating_sub(1);
                            px_x += rem;
                            let diff = cr[px_x].wrapping_sub(a);
                            rc_encode_sym(&mut enc, &mut f_term, &mut t_term, diff as usize);
                            px_x += 1;
                            break;
                        }
                    }
                    x = px_x;
                } else {
                    rc_encode_sym(&mut enc, &mut f_raw, &mut t_raw, cr[x] as usize);
                    x += 1;
                }
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    let rbs = rbw.finish();
    let rc = enc.finish();
    let mut out = Vec::with_capacity(rbs.len() + rc.len() + 128);
    out.push(MODE_CONT_RAW);
    write_frame_meta(&mut out, data, l);
    out.push(ct);
    write_varint(&mut out, rbs.len() as u64);
    out.extend_from_slice(&rbs);
    write_varint(&mut out, rc.len() as u64);
    out.extend_from_slice(&rc);
    out
}

fn decode_cont_raw(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let (mut out, l, mut pos, _trailer) = read_frame_meta(payload, expected_len)?;
    let ch = l.channels;
    let w = l.width;
    let ct = *payload.get(pos).ok_or_else(|| "trunc ct".to_string())?;
    pos += 1;
    if ct > CT_GRAY_DUP || (ct == CT_GRAY_DUP && ch < 3) {
        return Err("bad color transform".to_string());
    }
    let gray_dup = ct == CT_GRAY_DUP;
    let enc_ch = if gray_dup {
        if ch == 4 { 2 } else { 1 }
    } else {
        ch
    };
    let rbs_len = read_len(payload, &mut pos)?;
    let rbs = take_slice(payload, &mut pos, rbs_len)?;
    let rc_len = read_len(payload, &mut pos)?;
    let rc = take_slice(payload, &mut pos, rc_len)?;
    if pos != payload.len() {
        return Err("trailing bytes in cont_raw frame".to_string());
    }

    let mut br = BitReader::new(rbs);
    let mut dec = RangeDec::new(rc);
    let mut f_term = [1u16; 256];
    let mut t_term = 256u32;
    let mut f_raw = [1u16; 256];
    let mut t_raw = 256u32;
    let mut run_idx = [0usize; 4];
    let mut prev = vec![0u8; enc_ch * w];
    let mut cur = vec![0u8; enc_ch * w];

    for y in 0..l.height {
        for k in 0..enc_ch {
            let pr = &prev[k * w..(k + 1) * w];
            let cr = &mut cur[k * w..(k + 1) * w];
            let r_i = &mut run_idx[k];
            let mut x = 0usize;
            while x < w {
                let (a, b, c, d) = if y > 0 && x > 0 && x + 1 < w {
                    (cr[x - 1], pr[x], pr[x - 1], pr[x + 1])
                } else if y == 0 {
                    let av = if x == 0 { 0 } else { cr[x - 1] };
                    (av, av, av, av)
                } else if x == 0 {
                    let bv = pr[0];
                    (bv, bv, bv, if w > 1 { pr[1] } else { bv })
                } else {
                    (cr[x - 1], pr[x], pr[x - 1], pr[x])
                };
                if ((a ^ b) | (b ^ c) | (c ^ d)) == 0 {
                    loop {
                        let j = J_TABLE[*r_i] as u32;
                        let step = 1usize << j;
                        let bit = br.read_bit()?;
                        if bit == 1 {
                            if x + step <= w {
                                cr[x..x + step].fill(a);
                                x += step;
                                *r_i = (*r_i + 1).min(31);
                                if x == w {
                                    break;
                                }
                            } else {
                                cr[x..w].fill(a);
                                x = w;
                                break;
                            }
                        } else {
                            let rem = br.read_bits(j)? as usize;
                            if rem >= step || x + rem >= w {
                                return Err("invalid cont_raw run remainder".to_string());
                            }
                            cr[x..x + rem].fill(a);
                            x += rem;
                            *r_i = r_i.saturating_sub(1);
                            let diff = rc_decode_sym(&mut dec, &mut f_term, &mut t_term)?;
                            if diff == 0 {
                                return Err("cont_raw zero run diff".to_string());
                            }
                            cr[x] = a.wrapping_add(diff);
                            x += 1;
                            break;
                        }
                    }
                } else {
                    cr[x] = rc_decode_sym(&mut dec, &mut f_raw, &mut t_raw)?;
                    x += 1;
                }
            }
        }
        let row_out = &mut out[l.start + y * l.stride..][..w * ch];
        if ch == 1 {
            row_out.copy_from_slice(&cur);
        } else if gray_dup && ch == 3 {
            for (x, px) in row_out.chunks_exact_mut(3).enumerate() {
                let g = cur[x];
                px[0] = g; px[1] = g; px[2] = g;
            }
        } else if gray_dup {
            for (x, px) in row_out.chunks_exact_mut(4).enumerate() {
                let g = cur[x];
                px[0] = g; px[1] = g; px[2] = g; px[3] = cur[w + x];
            }
        } else if ch == 3 {
            for (x, px) in row_out.chunks_exact_mut(3).enumerate() {
                let (r, g, b) = inv_color(cur[x], cur[w + x], cur[2 * w + x], ct);
                px[0] = r; px[1] = g; px[2] = b;
            }
        } else {
            for (x, px) in row_out.chunks_exact_mut(4).enumerate() {
                let (r, g, b) = inv_color(cur[x], cur[w + x], cur[2 * w + x], ct);
                px[0] = r; px[1] = g; px[2] = b; px[3] = cur[3 * w + x];
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    if out.len() != expected_len {
        return Err("cont_raw decoded length mismatch".to_string());
    }
    Ok(out)
}

// ---------- fast 8-lane canonical Huffman + linear row-parallel PRED_UP (level <= 5) ----------

fn huff11_encode_8way(data: &[u8], counts: &[u32; 256]) -> Vec<u8> {
    if data.is_empty() {
        return vec![0];
    }
    let (lens, active) = build_huff11_lengths(counts);
    if active == 1 {
        let sym = lens.iter().position(|&l| l > 0).unwrap() as u8;
        return vec![1, sym];
    }
    let codes = canonical_codes(&lens);
    let q_cap = data.len() / 8 + 16;
    let mut bufs = [0u64; 8];
    let mut bits = [0u32; 8];
    let mut lanes: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::with_capacity(q_cap));
    let mut chunks = data.chunks_exact(8);
    for ch in &mut chunks {
        for ln in 0..8usize {
            let s = ch[ln] as usize;
            let l = lens[s] as u32;
            let c = codes[s] as u64;
            let nb = bits[ln] + l;
            bufs[ln] |= c << (64 - nb);
            if nb >= 32 {
                lanes[ln].extend_from_slice(&((bufs[ln] >> 32) as u32).to_be_bytes());
                bufs[ln] <<= 32;
                bits[ln] = nb - 32;
            } else {
                bits[ln] = nb;
            }
        }
    }
    for (ln, &b) in chunks.remainder().iter().enumerate() {
        let s = b as usize;
        let l = lens[s] as u32;
        let c = codes[s] as u64;
        let nb = bits[ln] + l;
        bufs[ln] |= c << (64 - nb);
        if nb >= 32 {
            lanes[ln].extend_from_slice(&((bufs[ln] >> 32) as u32).to_be_bytes());
            bufs[ln] <<= 32;
            bits[ln] = nb - 32;
        } else {
            bits[ln] = nb;
        }
    }
    for ln in 0..8usize {
        while bits[ln] > 0 {
            lanes[ln].push((bufs[ln] >> 56) as u8);
            bufs[ln] <<= 8;
            bits[ln] = bits[ln].saturating_sub(8);
        }
    }
    let total_lanes: usize = lanes.iter().map(|v| v.len()).sum();
    if total_lanes + active * 2 + 32 >= data.len() + 1 {
        let mut raw = Vec::with_capacity(data.len() + 1);
        raw.push(3);
        raw.extend_from_slice(data);
        return raw;
    }
    let mut out = Vec::with_capacity(total_lanes + active * 2 + 32);
    out.push(2);
    write_varint(&mut out, active as u64);
    for s in 0..256 {
        if lens[s] > 0 {
            out.push(s as u8);
            out.push(lens[s]);
        }
    }
    for lane in &lanes {
        write_varint(&mut out, lane.len() as u64);
    }
    for lane in &lanes {
        out.extend_from_slice(lane);
    }
    out
}

fn huff11_decode_8way(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if src.is_empty() {
        return Err("empty huff11_8 stream".to_string());
    }
    match src[0] {
        0 => {
            if expected_len == 0 && src.len() == 1 {
                Ok(Vec::new())
            } else {
                Err("huff11_8 empty mismatch".to_string())
            }
        }
        1 => {
            if src.len() != 2 {
                return Err("huff11_8 const len".to_string());
            }
            Ok(vec![src[1]; expected_len])
        }
        3 => {
            if expected_len.checked_add(1) != Some(src.len()) {
                return Err("huff11_8 raw len".to_string());
            }
            Ok(src[1..].to_vec())
        }
        2 => {
            let mut pos = 1usize;
            let active = read_len(src, &mut pos)?;
            if !(2..=256).contains(&active) {
                return Err("huff11_8 active count".to_string());
            }
            let mut lens = [0u8; 256];
            let mut kraft = 0u32;
            for _ in 0..active {
                let sym = *src.get(pos).ok_or_else(|| "huff11_8 trunc sym".to_string())? as usize;
                let l = *src.get(pos + 1).ok_or_else(|| "huff11_8 trunc len".to_string())?;
                pos += 2;
                if l == 0 || (l as u32) > HUFF_MAX_BITS || lens[sym] != 0 {
                    return Err("huff11_8 invalid code len".to_string());
                }
                lens[sym] = l;
                kraft += 1u32 << (HUFF_MAX_BITS - l as u32);
            }
            if kraft != HUFF_LUT_SIZE as u32 {
                return Err("huff11_8 invalid kraft sum".to_string());
            }
            let mut lens_b = [0usize; 8];
            for slot in &mut lens_b {
                *slot = read_len(src, &mut pos)?;
            }
            let mut lanes: [&[u8]; 8] = [&[]; 8];
            for ln in 0..8usize {
                lanes[ln] = take_slice(src, &mut pos, lens_b[ln])?;
            }
            if pos != src.len() {
                return Err("huff11_8 trailing bytes".to_string());
            }
            let codes = canonical_codes(&lens);
            let mut tab = [0u16; HUFF_LUT_SIZE];
            for s in 0..256 {
                let l = lens[s] as u32;
                if l > 0 {
                    let sh = HUFF_MAX_BITS - l;
                    let start = (codes[s] as usize) << sh;
                    let span = 1usize << sh;
                    tab[start..start + span].fill((s as u16) | ((l as u16) << 8));
                }
            }
            let mut out = vec![0u8; expected_len];
            let (s0, s1, s2, s3) = (lanes[0], lanes[1], lanes[2], lanes[3]);
            let (s4, s5, s6, s7) = (lanes[4], lanes[5], lanes[6], lanes[7]);
            let (mut bp0, mut bp1, mut bp2, mut bp3) = (0usize, 0usize, 0usize, 0usize);
            let (mut bp4, mut bp5, mut bp6, mut bp7) = (0usize, 0usize, 0usize, 0usize);
            let (lim0, lim1, lim2, lim3) = (
                s0.len().saturating_sub(8),
                s1.len().saturating_sub(8),
                s2.len().saturating_sub(8),
                s3.len().saturating_sub(8),
            );
            let (lim4, lim5, lim6, lim7) = (
                s4.len().saturating_sub(8),
                s5.len().saturating_sub(8),
                s6.len().saturating_sub(8),
                s7.len().saturating_sub(8),
            );
            let can_fast = lanes.iter().all(|s| s.len() >= 8);
            let mut i = 0usize;
            if can_fast {
                // 8 scalarized lanes * 4 symbols per u64 load (4 * 11 = 44 <= 57 valid bits).
                // Update bp0..bp7 directly (no separate t0..t7 accumulators) to avoid register spills.
                while i + 32 <= expected_len {
                    let (p0, p1, p2, p3) = (bp0 >> 3, bp1 >> 3, bp2 >> 3, bp3 >> 3);
                    let (p4, p5, p6, p7) = (bp4 >> 3, bp5 >> 3, bp6 >> 3, bp7 >> 3);
                    if p0 > lim0 || p1 > lim1 || p2 > lim2 || p3 > lim3
                        || p4 > lim4 || p5 > lim5 || p6 > lim6 || p7 > lim7
                    {
                        break;
                    }
                    let mut b0 = u64::from_be_bytes(s0[p0..p0 + 8].try_into().unwrap()) << (bp0 & 7);
                    let mut b1 = u64::from_be_bytes(s1[p1..p1 + 8].try_into().unwrap()) << (bp1 & 7);
                    let mut b2 = u64::from_be_bytes(s2[p2..p2 + 8].try_into().unwrap()) << (bp2 & 7);
                    let mut b3 = u64::from_be_bytes(s3[p3..p3 + 8].try_into().unwrap()) << (bp3 & 7);
                    let mut b4 = u64::from_be_bytes(s4[p4..p4 + 8].try_into().unwrap()) << (bp4 & 7);
                    let mut b5 = u64::from_be_bytes(s5[p5..p5 + 8].try_into().unwrap()) << (bp5 & 7);
                    let mut b6 = u64::from_be_bytes(s6[p6..p6 + 8].try_into().unwrap()) << (bp6 & 7);
                    let mut b7 = u64::from_be_bytes(s7[p7..p7 + 8].try_into().unwrap()) << (bp7 & 7);
                    for step in 0..4usize {
                        let e0 = tab[(b0 >> 53) as usize]; let n0 = (e0 >> 8) as usize;
                        let e1 = tab[(b1 >> 53) as usize]; let n1 = (e1 >> 8) as usize;
                        let e2 = tab[(b2 >> 53) as usize]; let n2 = (e2 >> 8) as usize;
                        let e3 = tab[(b3 >> 53) as usize]; let n3 = (e3 >> 8) as usize;
                        let e4 = tab[(b4 >> 53) as usize]; let n4 = (e4 >> 8) as usize;
                        let e5 = tab[(b5 >> 53) as usize]; let n5 = (e5 >> 8) as usize;
                        let e6 = tab[(b6 >> 53) as usize]; let n6 = (e6 >> 8) as usize;
                        let e7 = tab[(b7 >> 53) as usize]; let n7 = (e7 >> 8) as usize;
                        let pk0 = ((e0 & 0xFF) as u32)
                            | (((e1 & 0xFF) as u32) << 8)
                            | (((e2 & 0xFF) as u32) << 16)
                            | (((e3 & 0xFF) as u32) << 24);
                        let pk1 = ((e4 & 0xFF) as u32)
                            | (((e5 & 0xFF) as u32) << 8)
                            | (((e6 & 0xFF) as u32) << 16)
                            | (((e7 & 0xFF) as u32) << 24);
                        let o = i + step * 8;
                        out[o..o + 4].copy_from_slice(&pk0.to_le_bytes());
                        out[o + 4..o + 8].copy_from_slice(&pk1.to_le_bytes());
                        b0 <<= n0; b1 <<= n1; b2 <<= n2; b3 <<= n3;
                        b4 <<= n4; b5 <<= n5; b6 <<= n6; b7 <<= n7;
                        bp0 += n0; bp1 += n1; bp2 += n2; bp3 += n3;
                        bp4 += n4; bp5 += n5; bp6 += n6; bp7 += n7;
                    }
                    i += 32;
                }
            }
            let mut bps = [bp0, bp1, bp2, bp3, bp4, bp5, bp6, bp7];
            while i < expected_len {
                let ln = i & 7;
                let s = lanes[ln];
                let bp = bps[ln];
                let max_bits = s.len().checked_mul(8).ok_or_else(|| "huff11_8 bits ovf".to_string())?;
                if bp >= max_bits {
                    return Err("huff11_8 underrun".to_string());
                }
                let p = bp >> 3;
                let mut tmp = [0u8; 8];
                let av = (s.len() - p).min(8);
                tmp[..av].copy_from_slice(&s[p..p + av]);
                let e = tab[((u64::from_be_bytes(tmp) << (bp & 7)) >> 53) as usize];
                let l = (e >> 8) as usize;
                if l == 0 || bp + l > max_bits {
                    return Err("huff11_8 tail underrun".to_string());
                }
                out[i] = e as u8;
                bps[ln] = bp + l;
                i += 1;
            }
            for (ln, s) in lanes.iter().enumerate() {
                if (bps[ln] + 7) / 8 != s.len() {
                    return Err("huff11_8 lane len mismatch".to_string());
                }
            }
            Ok(out)
        }
        _ => Err("unknown huff11_8 tag".to_string()),
    }
}

fn encode_fast_up(data: &[u8], l: &Layout) -> Vec<u8> {
    let ch = l.channels;
    let w = l.width;
    let rw = w * ch;
    let n = rw * l.height;

    // Decide CT_NONE vs linear CT_SUB_GREEN on <=16 sampled rows (only for ch >= 3).
    let use_subg = if ch >= 3 && l.height >= 2 {
        let srows = l.height.min(16);
        let step = (l.height / srows).max(1);
        let cols = w.min(512);
        let mut sad_none = 0u64;
        let mut sad_subg = 0u64;
        for sr in 1..srows {
            let y = sr * step;
            let pr = &data[l.start + (y - 1) * l.stride..][..cols * ch];
            let cr = &data[l.start + y * l.stride..][..cols * ch];
            if ch == 3 {
                for (c, p) in cr.chunks_exact(3).zip(pr.chunks_exact(3)) {
                    let d0 = c[0].wrapping_sub(p[0]);
                    let d1 = c[1].wrapping_sub(p[1]);
                    let d2 = c[2].wrapping_sub(p[2]);
                    sad_none += (d0 as i8).unsigned_abs() as u64
                        + (d1 as i8).unsigned_abs() as u64
                        + (d2 as i8).unsigned_abs() as u64;
                    sad_subg += (d0.wrapping_sub(d1) as i8).unsigned_abs() as u64
                        + (d1 as i8).unsigned_abs() as u64
                        + (d2.wrapping_sub(d1) as i8).unsigned_abs() as u64;
                }
            } else {
                for (c, p) in cr.chunks_exact(4).zip(pr.chunks_exact(4)) {
                    let d0 = c[0].wrapping_sub(p[0]);
                    let d1 = c[1].wrapping_sub(p[1]);
                    let d2 = c[2].wrapping_sub(p[2]);
                    sad_none += (d0 as i8).unsigned_abs() as u64
                        + (d1 as i8).unsigned_abs() as u64
                        + (d2 as i8).unsigned_abs() as u64;
                    sad_subg += (d0.wrapping_sub(d1) as i8).unsigned_abs() as u64
                        + (d1 as i8).unsigned_abs() as u64
                        + (d2.wrapping_sub(d1) as i8).unsigned_abs() as u64;
                }
            }
        }
        sad_subg.saturating_mul(100) < sad_none.saturating_mul(92)
    } else {
        false
    };

    let mut res = vec![0u8; n];
    let mut h0 = [0u32; 256];
    let mut h1 = [0u32; 256];
    let mut h2 = [0u32; 256];
    let mut h3 = [0u32; 256];
    let r0 = &data[l.start..][..rw];
    if use_subg && ch == 3 {
        for (d, c) in res[..rw].chunks_exact_mut(3).zip(r0.chunks_exact(3)) {
            let g = c[1];
            d[0] = c[0].wrapping_sub(g);
            d[1] = g;
            d[2] = c[2].wrapping_sub(g);
            h0[d[0] as usize] += 1;
            h1[d[1] as usize] += 1;
            h2[d[2] as usize] += 1;
        }
    } else if use_subg {
        for (d, c) in res[..rw].chunks_exact_mut(4).zip(r0.chunks_exact(4)) {
            let g = c[1];
            d[0] = c[0].wrapping_sub(g);
            d[1] = g;
            d[2] = c[2].wrapping_sub(g);
            d[3] = c[3];
            h0[d[0] as usize] += 1;
            h1[d[1] as usize] += 1;
            h2[d[2] as usize] += 1;
            h3[d[3] as usize] += 1;
        }
    } else {
        res[..rw].copy_from_slice(r0);
        for &b in r0 {
            h0[b as usize] += 1;
        }
    }
    for y in 1..l.height {
        let pr = &data[l.start + (y - 1) * l.stride..][..rw];
        let cr = &data[l.start + y * l.stride..][..rw];
        let rr = &mut res[y * rw..][..rw];
        if use_subg && ch == 3 {
            for ((d, c), p) in rr.chunks_exact_mut(3).zip(cr.chunks_exact(3)).zip(pr.chunks_exact(3)) {
                let dg = c[1].wrapping_sub(p[1]);
                let dr = c[0].wrapping_sub(p[0]).wrapping_sub(dg);
                let db = c[2].wrapping_sub(p[2]).wrapping_sub(dg);
                d[0] = dr; d[1] = dg; d[2] = db;
                h0[dr as usize] += 1;
                h1[dg as usize] += 1;
                h2[db as usize] += 1;
            }
        } else if use_subg {
            for ((d, c), p) in rr.chunks_exact_mut(4).zip(cr.chunks_exact(4)).zip(pr.chunks_exact(4)) {
                let dg = c[1].wrapping_sub(p[1]);
                let dr = c[0].wrapping_sub(p[0]).wrapping_sub(dg);
                let db = c[2].wrapping_sub(p[2]).wrapping_sub(dg);
                let da = c[3].wrapping_sub(p[3]);
                d[0] = dr; d[1] = dg; d[2] = db; d[3] = da;
                h0[dr as usize] += 1;
                h1[dg as usize] += 1;
                h2[db as usize] += 1;
                h3[da as usize] += 1;
            }
        } else {
            let mut rc = rr.chunks_exact_mut(4);
            let mut cc = cr.chunks_exact(4);
            let mut pc = pr.chunks_exact(4);
            for ((d, c), p) in (&mut rc).zip(&mut cc).zip(&mut pc) {
                let v0 = c[0].wrapping_sub(p[0]);
                let v1 = c[1].wrapping_sub(p[1]);
                let v2 = c[2].wrapping_sub(p[2]);
                let v3 = c[3].wrapping_sub(p[3]);
                d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
                h0[v0 as usize] += 1;
                h1[v1 as usize] += 1;
                h2[v2 as usize] += 1;
                h3[v3 as usize] += 1;
            }
            for ((d, &c), &p) in rc.into_remainder().iter_mut().zip(cc.remainder()).zip(pc.remainder()) {
                let v = c.wrapping_sub(p);
                *d = v;
                h0[v as usize] += 1;
            }
        }
    }
    let mut counts = [0u32; 256];
    for i in 0..256 {
        counts[i] = h0[i] + h1[i] + h2[i] + h3[i];
    }

    let mut out = Vec::with_capacity(n / 2 + 128);
    out.push(MODE_FAST_UP);
    write_frame_meta(&mut out, data, l);
    let mut flags = if use_subg { 1u8 } else { 0u8 };
    // Branchless (zrun, lit) Zero-RLE when >=60% zeros breaks Huffman's 1-bit/symbol floor on flat UI.
    if counts[0] as u64 * 5 >= n as u64 * 3 && n >= 1024 {
        let mut zruns = Vec::with_capacity(n / 3 + 16);
        let mut lits = Vec::with_capacity(n / 3 + 16);
        let mut zcounts = [0u32; 256];
        let mut lcounts = [0u32; 256];
        let mut z = 0usize;
        let mut idx = 0usize;
        while idx < n {
            while idx + 8 <= n {
                let w = u64::from_le_bytes(res[idx..idx + 8].try_into().unwrap());
                if w == 0 {
                    z += 8;
                    idx += 8;
                } else {
                    let tz = (w.trailing_zeros() >> 3) as usize;
                    z += tz;
                    idx += tz;
                    break;
                }
            }
            if idx >= n {
                break;
            }
            let b = res[idx];
            idx += 1;
            if b == 0 {
                z += 1;
            } else {
                while z >= 256 {
                    zruns.push(255);
                    lits.push(0);
                    zcounts[255] += 1;
                    lcounts[0] += 1;
                    z -= 256;
                }
                let zu = z as u8;
                zruns.push(zu);
                lits.push(b);
                zcounts[zu as usize] += 1;
                lcounts[b as usize] += 1;
                z = 0;
            }
        }
        let zc = huff11_encode_8way(&zruns, &zcounts);
        let lc = huff11_encode_8way(&lits, &lcounts);
        flags |= 2;
        out.push(flags);
        write_varint(&mut out, zruns.len() as u64);
        write_varint(&mut out, zc.len() as u64);
        out.extend_from_slice(&zc);
        write_varint(&mut out, lc.len() as u64);
        out.extend_from_slice(&lc);
        return out;
    }
    let comp = huff11_encode_8way(&res, &counts);
    out.push(flags);
    write_varint(&mut out, comp.len() as u64);
    out.extend_from_slice(&comp);
    out
}

fn decode_fast_up(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let (mut out, l, mut pos, _trailer) = read_frame_meta(payload, expected_len)?;
    let ch = l.channels;
    let w = l.width;
    let rw = w.checked_mul(ch).ok_or_else(|| "fast_up rw ovf".to_string())?;
    let n = rw.checked_mul(l.height).ok_or_else(|| "fast_up n ovf".to_string())?;
    let flags = *payload.get(pos).ok_or_else(|| "trunc fast_up flags".to_string())?;
    pos += 1;
    let use_subg = (flags & 1) != 0;
    let use_zrle = (flags & 2) != 0;
    if flags > 3 || (use_subg && ch < 3) {
        return Err("invalid fast_up flags".to_string());
    }
    let res = if use_zrle {
        let pair_len = read_len(payload, &mut pos)?;
        if pair_len > n {
            return Err("fast_up zrle len OOB".to_string());
        }
        let zc_len = read_len(payload, &mut pos)?;
        let zc = take_slice(payload, &mut pos, zc_len)?;
        let lc_len = read_len(payload, &mut pos)?;
        let lc = take_slice(payload, &mut pos, lc_len)?;
        if pos != payload.len() {
            return Err("trailing bytes in fast_up zrle frame".to_string());
        }
        let zruns = huff11_decode_8way(zc, pair_len)?;
        let lits = huff11_decode_8way(lc, pair_len)?;
        let mut r = vec![0u8; n];
        let mut op = 0usize;
        for (&z, &lit) in zruns.iter().zip(&lits) {
            op = op.checked_add(z as usize).ok_or_else(|| "fast_up zrle ovf".to_string())?;
            if op >= n {
                return Err("fast_up zrle OOB".to_string());
            }
            r[op] = lit;
            op += 1;
        }
        r
    } else {
        let comp_len = read_len(payload, &mut pos)?;
        let comp = take_slice(payload, &mut pos, comp_len)?;
        if pos != payload.len() {
            return Err("trailing bytes in fast_up frame".to_string());
        }
        huff11_decode_8way(comp, n)?
    };

    if l.height == 0 {
        return Ok(out);
    }
    let first = &mut out[l.start..][..rw];
    if use_subg && ch == 3 {
        for (d, r) in first.chunks_exact_mut(3).zip(res[..rw].chunks_exact(3)) {
            let g = r[1];
            d[0] = r[0].wrapping_add(g);
            d[1] = g;
            d[2] = r[2].wrapping_add(g);
        }
        for y in 1..l.height {
            let (prev_half, cur_half) = out[l.start..].split_at_mut(y * l.stride);
            let pr = &prev_half[(y - 1) * l.stride..][..rw];
            let cr = &mut cur_half[..rw];
            let rr = &res[y * rw..][..rw];
            let mut dc = cr.chunks_exact_mut(12);
            let mut pc = pr.chunks_exact(12);
            let mut rc = rr.chunks_exact(12);
            for ((d, p), r) in (&mut dc).zip(&mut pc).zip(&mut rc) {
                for px in 0..4usize {
                    let o = px * 3;
                    let dg = r[o + 1];
                    d[o + 1] = p[o + 1].wrapping_add(dg);
                    d[o] = p[o].wrapping_add(r[o]).wrapping_add(dg);
                    d[o + 2] = p[o + 2].wrapping_add(r[o + 2]).wrapping_add(dg);
                }
            }
            for ((d, p), r) in dc.into_remainder().chunks_exact_mut(3).zip(pc.remainder().chunks_exact(3)).zip(rc.remainder().chunks_exact(3)) {
                let dg = r[1];
                d[1] = p[1].wrapping_add(dg);
                d[0] = p[0].wrapping_add(r[0]).wrapping_add(dg);
                d[2] = p[2].wrapping_add(r[2]).wrapping_add(dg);
            }
        }
    } else if use_subg {
        for (d, r) in first.chunks_exact_mut(4).zip(res[..rw].chunks_exact(4)) {
            let g = r[1];
            d[0] = r[0].wrapping_add(g);
            d[1] = g;
            d[2] = r[2].wrapping_add(g);
            d[3] = r[3];
        }
        for y in 1..l.height {
            let (prev_half, cur_half) = out[l.start..].split_at_mut(y * l.stride);
            let pr = &prev_half[(y - 1) * l.stride..][..rw];
            let cr = &mut cur_half[..rw];
            let rr = &res[y * rw..][..rw];
            for ((d, p), r) in cr.chunks_exact_mut(4).zip(pr.chunks_exact(4)).zip(rr.chunks_exact(4)) {
                let dg = r[1];
                d[1] = p[1].wrapping_add(dg);
                d[0] = p[0].wrapping_add(r[0]).wrapping_add(dg);
                d[2] = p[2].wrapping_add(r[2]).wrapping_add(dg);
                d[3] = p[3].wrapping_add(r[3]);
            }
        }
    } else {
        first.copy_from_slice(&res[..rw]);
        for y in 1..l.height {
            let (prev_half, cur_half) = out[l.start..].split_at_mut(y * l.stride);
            let pr = &prev_half[(y - 1) * l.stride..][..rw];
            let cr = &mut cur_half[..rw];
            let rr = &res[y * rw..][..rw];
            for ((d, &p), &r) in cr.iter_mut().zip(pr).zip(rr) {
                *d = p.wrapping_add(r);
            }
        }
    }
    Ok(out)
}

fn encode_pnm16_fast(data: &[u8], l: &Pnm16Layout) -> Option<Vec<u8>> {
    let stride16 = l.width.checked_mul(l.channels)?;
    let n_samples = stride16.checked_mul(l.height)?;
    let row_bytes = stride16.checked_mul(2)?;
    let mut hi_r = vec![0u8; n_samples];
    let mut lo_r = vec![0u8; n_samples];
    let mut hi_cnt = [0u32; 256];
    let mut lo_cnt = [0u32; 256];
    for y in 0..l.height {
        let cr = &data[l.start + y * row_bytes..][..row_bytes];
        let hr = &mut hi_r[y * stride16..][..stride16];
        let lr = &mut lo_r[y * stride16..][..stride16];
        if y == 0 {
            for i in 0..stride16 {
                let hv = cr[i * 2];
                let lv = cr[i * 2 + 1];
                hr[i] = hv; lr[i] = lv;
                hi_cnt[hv as usize] += 1;
                lo_cnt[lv as usize] += 1;
            }
        } else {
            let pr = &data[l.start + (y - 1) * row_bytes..][..row_bytes];
            for i in 0..stride16 {
                let hv = cr[i * 2].wrapping_sub(pr[i * 2]);
                let lv = cr[i * 2 + 1].wrapping_sub(pr[i * 2 + 1]);
                hr[i] = hv; lr[i] = lv;
                hi_cnt[hv as usize] += 1;
                lo_cnt[lv as usize] += 1;
            }
        }
    }
    let hi_c = huff11_encode_8way(&hi_r, &hi_cnt);
    let lo_c = huff11_encode_8way(&lo_r, &lo_cnt);
    let mut out = Vec::with_capacity(l.start + hi_c.len() + lo_c.len() + 32);
    out.push(MODE_PNM16_FAST);
    write_varint(&mut out, l.start as u64);
    write_varint(&mut out, l.width as u64);
    write_varint(&mut out, l.height as u64);
    out.push(l.channels as u8);
    out.extend_from_slice(&data[..l.start]);
    write_varint(&mut out, hi_c.len() as u64);
    out.extend_from_slice(&hi_c);
    write_varint(&mut out, lo_c.len() as u64);
    out.extend_from_slice(&lo_c);
    (out.len() < data.len()).then_some(out)
}

fn decode_pnm16_fast(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut pos = 1usize;
    let start = read_len(payload, &mut pos)?;
    let width = read_len(payload, &mut pos)?;
    let height = read_len(payload, &mut pos)?;
    let ch = *payload.get(pos).ok_or_else(|| "trunc pnm16f ch".to_string())? as usize;
    pos += 1;
    if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM || !matches!(ch, 1 | 3) {
        return Err("invalid pnm16f geometry".to_string());
    }
    let stride16 = width.checked_mul(ch).ok_or_else(|| "pnm16f overflow".to_string())?;
    let n_samples = stride16.checked_mul(height).ok_or_else(|| "pnm16f overflow".to_string())?;
    let row_bytes = stride16.checked_mul(2).ok_or_else(|| "pnm16f overflow".to_string())?;
    let body = n_samples.checked_mul(2).ok_or_else(|| "pnm16f overflow".to_string())?;
    if start > MAX_TRAILER_OR_HEADER || start.checked_add(body) != Some(expected_len) {
        return Err("pnm16f size bounds".to_string());
    }
    let hdr = take_slice(payload, &mut pos, start)?;
    let hi_len = read_len(payload, &mut pos)?;
    let hi_c = take_slice(payload, &mut pos, hi_len)?;
    let lo_len = read_len(payload, &mut pos)?;
    let lo_c = take_slice(payload, &mut pos, lo_len)?;
    if pos != payload.len() {
        return Err("trailing pnm16f bytes".to_string());
    }
    let hi_r = huff11_decode_8way(hi_c, n_samples)?;
    let lo_r = huff11_decode_8way(lo_c, n_samples)?;
    let mut out = vec![0u8; expected_len];
    out[..start].copy_from_slice(hdr);
    let r0 = &mut out[start..][..row_bytes];
    for i in 0..stride16 {
        r0[i * 2] = hi_r[i];
        r0[i * 2 + 1] = lo_r[i];
    }
    for y in 1..height {
        let (ph, chh) = out[start..].split_at_mut(y * row_bytes);
        let pr = &ph[(y - 1) * row_bytes..][..row_bytes];
        let cr = &mut chh[..row_bytes];
        let hr = &hi_r[y * stride16..][..stride16];
        let lr = &lo_r[y * stride16..][..stride16];
        for i in 0..stride16 {
            cr[i * 2] = pr[i * 2].wrapping_add(hr[i]);
            cr[i * 2 + 1] = pr[i * 2 + 1].wrapping_add(lr[i]);
        }
    }
    Ok(out)
}

fn pfm_split_zrle(res: &[u8]) -> (Vec<u8>, Vec<u8>, [u32; 256], [u32; 256]) {
    let n = res.len();
    let mut zruns = Vec::with_capacity(n / 3 + 16);
    let mut lits = Vec::with_capacity(n / 3 + 16);
    let mut zcounts = [0u32; 256];
    let mut lcounts = [0u32; 256];
    let mut z = 0usize;
    let mut idx = 0usize;
    while idx < n {
        while idx + 8 <= n {
            let w = u64::from_le_bytes(res[idx..idx + 8].try_into().unwrap());
            if w == 0 {
                z += 8;
                idx += 8;
            } else {
                let tz = (w.trailing_zeros() >> 3) as usize;
                z += tz;
                idx += tz;
                break;
            }
        }
        if idx >= n {
            break;
        }
        let b = res[idx];
        idx += 1;
        if b == 0 {
            z += 1;
        } else {
            while z >= 256 {
                zruns.push(255);
                lits.push(0);
                zcounts[255] += 1;
                lcounts[0] += 1;
                z -= 256;
            }
            let zu = z as u8;
            zruns.push(zu);
            lits.push(b);
            zcounts[zu as usize] += 1;
            lcounts[b as usize] += 1;
            z = 0;
        }
    }
    (zruns, lits, zcounts, lcounts)
}

fn pfm_unzrle(zruns: &[u8], lits: &[u8], n: usize) -> Result<Vec<u8>, String> {
    if zruns.len() != lits.len() {
        return Err("pfm zrle mismatch".to_string());
    }
    let mut r = vec![0u8; n];
    let mut op = 0usize;
    for (&z, &lit) in zruns.iter().zip(lits) {
        op = op.checked_add(z as usize).ok_or_else(|| "pfm zrle ovf".to_string())?;
        if op >= n {
            return Err("pfm zrle OOB".to_string());
        }
        r[op] = lit;
        op += 1;
    }
    Ok(r)
}

#[inline]
fn is_packed_4bit_bmp(data: &[u8]) -> bool {
    if data.len() < 30 || &data[..2] != b"BM" {
        return false;
    }
    let dib = u32::from_le_bytes(data[14..18].try_into().unwrap());
    let bpp = if dib == 12 {
        u16::from_le_bytes([data[24], data[25]])
    } else {
        u16::from_le_bytes([data[28], data[29]])
    };
    bpp == 4
}

#[inline]
fn pfm_ent_encode(out: &mut Vec<u8>, data: &[u8], use_rans: bool) {
    let comp = if use_rans {
        rans_encode(data)
    } else {
        let mut counts = [0u32; 256];
        for &b in data {
            counts[b as usize] += 1;
        }
        huff11_encode_8way(data, &counts)
    };
    write_varint(out, comp.len() as u64);
    out.extend_from_slice(&comp);
}

#[inline]
fn pfm_ent_decode(
    payload: &[u8],
    pos: &mut usize,
    expected_len: usize,
    use_rans: bool,
) -> Result<Vec<u8>, String> {
    let len = read_len(payload, pos)?;
    let comp = take_slice(payload, pos, len)?;
    if use_rans {
        rans_decode(comp, expected_len)
    } else {
        huff11_decode_8way(comp, expected_len)
    }
}

fn pfm_probe_dedup(data: &[u8], l: &PfmLayout) -> (bool, bool) {
    // Returns (use_dedup, use_gray). Checks up to 1024 sampled pixels and row repeats.
    let row_bytes = l.width * l.channels * 4;
    let mut gray_hits = 0usize;
    let mut gray_tot = 0usize;
    let mut eq_hits = 0usize;
    let mut eq_tot = 0usize;
    let step_y = (l.height / 16).max(1);
    let step_x = (l.width / 32).max(1);
    let mut y = 0usize;
    while y < l.height {
        let ro = l.start + y * row_bytes;
        let mut x = 0usize;
        while x < l.width {
            let po = ro + x * l.channels * 4;
            let g0 = u32::from_le_bytes(data[po..po + 4].try_into().unwrap());
            if l.channels == 3 {
                let g1 = u32::from_le_bytes(data[po + 4..po + 8].try_into().unwrap());
                let g2 = u32::from_le_bytes(data[po + 8..po + 12].try_into().unwrap());
                gray_tot += 1;
                if g0 == g1 && g1 == g2 {
                    gray_hits += 1;
                }
            }
            if y > 0 {
                let up = u32::from_le_bytes(data[po - row_bytes..po - row_bytes + 4].try_into().unwrap());
                eq_tot += 1;
                if g0 == up {
                    eq_hits += 1;
                }
            } else if x > 0 {
                let lt = u32::from_le_bytes(data[po - l.channels * 4..po - l.channels * 4 + 4].try_into().unwrap());
                eq_tot += 1;
                if g0 == lt {
                    eq_hits += 1;
                }
            }
            x += step_x;
        }
        y += step_y;
    }
    let use_gray = l.channels == 3 && gray_tot > 0 && gray_hits * 2 >= gray_tot;
    let use_dedup = use_gray || (eq_tot > 0 && eq_hits * 4 >= eq_tot);
    (use_dedup, use_gray)
}

fn pfm_encode_dedup(data: &[u8], l: &PfmLayout, use_gray: bool, use_rans: bool) -> Option<Vec<u8>> {
    use std::collections::HashMap;
    let row_bytes = l.width.checked_mul(l.channels)?.checked_mul(4)?;
    let mut row_map: HashMap<u64, Vec<usize>> = HashMap::with_capacity(l.height);
    let mut urow_offsets: Vec<usize> = Vec::with_capacity(l.height);
    let mut row_ops = Vec::with_capacity(l.height * 2);
    for y in 0..l.height {
        let off = l.start + y * row_bytes;
        let row = &data[off..off + row_bytes];
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for chunk in row.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            h ^= u64::from_le_bytes(buf);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        let mut matched: Option<usize> = None;
        if let Some(cands) = row_map.get(&h) {
            for &prev_y in cands.iter().rev().take(8) {
                let po = l.start + prev_y * row_bytes;
                if &data[po..po + row_bytes] == row {
                    matched = Some(y - prev_y);
                    break;
                }
            }
        }
        if let Some(back) = matched {
            write_varint(&mut row_ops, back as u64);
        } else {
            write_varint(&mut row_ops, 0);
            urow_offsets.push(off);
        }
        row_map.entry(h).or_default().push(y);
    }

    let n_urows = urow_offsets.len();
    let stride_u32 = if use_gray { l.width } else { l.width.checked_mul(l.channels)? };
    let total_u32 = n_urows.checked_mul(stride_u32)?;
    let mut prev_u32 = vec![0u32; stride_u32];
    let mut cur_u32 = vec![0u32; stride_u32];
    let mut htab = [0u32; 128];
    let mut hval = [false; 128];
    let mut ops_rle = Vec::with_capacity(total_u32 / 2 + 64);
    let mut g_lits: Vec<u32> = Vec::with_capacity(total_u32 / 8 + 16);
    let mut exc_pos_buf = Vec::new();
    let mut exc_r: [Vec<u8>; 4] = Default::default();
    let mut exc_b: [Vec<u8>; 4] = Default::default();
    let mut n_exc = 0usize;
    let mut prev_exc_pos = 0usize;
    let mut up_run = 0usize;

    let flush_up = |run: &mut usize, out: &mut Vec<u8>| {
        while *run >= 126 {
            out.push(255);
            *run -= 126;
        }
        if *run > 0 {
            out.push(129 + *run as u8);
            *run = 0;
        }
    };

    for (uy, &off) in urow_offsets.iter().enumerate() {
        let row = &data[off..off + row_bytes];
        if use_gray {
            for x in 0..l.width {
                let po = x * 12;
                let r = u32::from_le_bytes(row[po..po + 4].try_into().unwrap());
                let g = u32::from_le_bytes(row[po + 4..po + 8].try_into().unwrap());
                let b = u32::from_le_bytes(row[po + 8..po + 12].try_into().unwrap());
                cur_u32[x] = g;
                if r != g || b != g {
                    let pos = uy * l.width + x;
                    write_varint(&mut exc_pos_buf, (pos - prev_exc_pos) as u64);
                    prev_exc_pos = pos;
                    n_exc += 1;
                    let rb = r.to_le_bytes();
                    let bb = b.to_le_bytes();
                    for k in 0..4 {
                        exc_r[k].push(rb[k]);
                        exc_b[k].push(bb[k]);
                    }
                }
            }
        } else {
            for (i, ch4) in row.chunks_exact(4).enumerate() {
                cur_u32[i] = u32::from_le_bytes(ch4.try_into().unwrap());
            }
        }
        for i in 0..stride_u32 {
            let v = cur_u32[i];
            let up = if uy > 0 { prev_u32[i] } else { 0 };
            if v == up {
                up_run += 1;
                continue;
            }
            flush_up(&mut up_run, &mut ops_rle);
            let lt = if i > 0 { cur_u32[i - 1] } else { 0 };
            if v == lt {
                ops_rle.push(128);
            } else {
                let slot = ((v.wrapping_mul(0x9E37_79B1)) >> 25) as usize;
                if hval[slot] && htab[slot] == v {
                    ops_rle.push(slot as u8);
                } else {
                    ops_rle.push(129);
                    g_lits.push(v);
                    htab[slot] = v;
                    hval[slot] = true;
                }
            }
        }
        std::mem::swap(&mut prev_u32, &mut cur_u32);
    }
    flush_up(&mut up_run, &mut ops_rle);

    let nl = g_lits.len();
    let mut raw_p = [vec![0u8; nl], vec![0u8; nl], vec![0u8; nl], vec![0u8; nl]];
    let mut lane_p = [vec![0u8; nl], vec![0u8; nl], vec![0u8; nl], vec![0u8; nl]];
    let mut raw_diff_eq = 0usize;
    for (i, &v) in g_lits.iter().enumerate() {
        let bs = v.to_le_bytes();
        raw_p[0][i] = bs[0];
        raw_p[1][i] = bs[1];
        raw_p[2][i] = bs[2];
        raw_p[3][i] = bs[3];
        let d0 = bs[0].wrapping_sub(bs[1]);
        let d2 = bs[2].wrapping_sub(bs[1]);
        lane_p[0][i] = d0;
        lane_p[1][i] = bs[1];
        lane_p[2][i] = d2;
        lane_p[3][i] = bs[3];
        if d0.wrapping_add(2) <= 4 && (d2 & 0x7F).wrapping_add(2) <= 4 {
            raw_diff_eq += 1;
        }
    }
    let use_lane = nl >= 64 && raw_diff_eq * 4 >= nl;
    let lit_planes = if use_lane { &lane_p } else { &raw_p };

    let mut flags = 0u8;
    if use_gray { flags |= 1; }
    if use_lane { flags |= 2; }
    if use_rans { flags |= 4; }

    let mut out = Vec::with_capacity(l.start + ops_rle.len() + nl * 4 + 128);
    out.push(MODE_PFM);
    write_varint(&mut out, l.start as u64);
    write_varint(&mut out, l.width as u64);
    write_varint(&mut out, l.height as u64);
    out.push(l.channels as u8);
    out.extend_from_slice(&data[..l.start]);
    out.push(1); // submode 1: row/gray/op dedup
    out.push(flags);
    write_varint(&mut out, n_urows as u64);
    write_varint(&mut out, row_ops.len() as u64);
    pfm_ent_encode(&mut out, &row_ops, use_rans);
    write_varint(&mut out, ops_rle.len() as u64);
    pfm_ent_encode(&mut out, &ops_rle, use_rans);
    write_varint(&mut out, nl as u64);
    for plane in lit_planes {
        pfm_ent_encode(&mut out, plane, use_rans);
    }
    if use_gray {
        write_varint(&mut out, n_exc as u64);
        write_varint(&mut out, exc_pos_buf.len() as u64);
        pfm_ent_encode(&mut out, &exc_pos_buf, use_rans);
        for k in 0..4 {
            pfm_ent_encode(&mut out, &exc_r[k], use_rans);
        }
        for k in 0..4 {
            pfm_ent_encode(&mut out, &exc_b[k], use_rans);
        }
    }
    (out.len() < data.len()).then_some(out)
}

fn pfm_decode_dedup(
    payload: &[u8],
    mut pos: usize,
    start: usize,
    width: usize,
    height: usize,
    ch: usize,
    row_bytes: usize,
    hdr: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, String> {
    let flags = *payload.get(pos).ok_or_else(|| "trunc pfm flags".to_string())?;
    pos += 1;
    let use_gray = (flags & 1) != 0;
    let use_lane = (flags & 2) != 0;
    let use_rans = (flags & 4) != 0;
    if flags > 7 || (use_gray && ch != 3) {
        return Err("invalid pfm dedup flags".to_string());
    }
    let n_urows = read_len(payload, &mut pos)?;
    if n_urows > height {
        return Err("invalid pfm n_urows".to_string());
    }
    let row_ops_len = read_len(payload, &mut pos)?;
    if row_ops_len > height.saturating_mul(10) {
        return Err("pfm row_ops too large".to_string());
    }
    let row_ops = pfm_ent_decode(payload, &mut pos, row_ops_len, use_rans)?;

    let stride_u32 = if use_gray {
        width
    } else {
        width.checked_mul(ch).ok_or_else(|| "pfm stride ovf".to_string())?
    };
    let total_u32 = n_urows.checked_mul(stride_u32).ok_or_else(|| "pfm total ovf".to_string())?;
    let ops_len = read_len(payload, &mut pos)?;
    if ops_len > total_u32 {
        return Err("pfm ops len OOB".to_string());
    }
    let ops_rle = pfm_ent_decode(payload, &mut pos, ops_len, use_rans)?;
    let n_lits = read_len(payload, &mut pos)?;
    if n_lits > total_u32 {
        return Err("pfm n_lits OOB".to_string());
    }
    let mut lp = Vec::with_capacity(4);
    for _ in 0..4 {
        lp.push(pfm_ent_decode(payload, &mut pos, n_lits, use_rans)?);
    }

    let (n_exc, exc_pos_buf, exc_r, exc_b) = if use_gray {
        let ne = read_len(payload, &mut pos)?;
        if ne > total_u32 {
            return Err("pfm n_exc OOB".to_string());
        }
        let eplen = read_len(payload, &mut pos)?;
        if eplen > ne.saturating_mul(10) {
            return Err("pfm exc_pos too large".to_string());
        }
        let ep = pfm_ent_decode(payload, &mut pos, eplen, use_rans)?;
        let mut er = Vec::with_capacity(4);
        let mut eb = Vec::with_capacity(4);
        for _ in 0..4 { er.push(pfm_ent_decode(payload, &mut pos, ne, use_rans)?); }
        for _ in 0..4 { eb.push(pfm_ent_decode(payload, &mut pos, ne, use_rans)?); }
        (ne, ep, er, eb)
    } else {
        (0, Vec::new(), Vec::new(), Vec::new())
    };
    if pos != payload.len() {
        return Err("trailing pfm dedup bytes".to_string());
    }

    // Decode row_ops into exact back-distances.
    let mut rpos = 0usize;
    let mut backs = Vec::with_capacity(height);
    let mut seen_new = 0usize;
    for y in 0..height {
        let back = read_len(&row_ops, &mut rpos)?;
        if back == 0 {
            seen_new += 1;
        } else if back > y {
            return Err("pfm row back OOB".to_string());
        }
        backs.push(back);
    }
    if rpos != row_ops.len() || seen_new != n_urows {
        return Err("pfm row_ops count mismatch".to_string());
    }

    // Decode unique-row u32 stream.
    let mut uvals = vec![0u32; total_u32];
    let mut htab = [0u32; 128];
    let mut hval = [false; 128];
    let mut out_i = 0usize;
    let mut lit_i = 0usize;
    for &op in &ops_rle {
        if op >= 130 {
            let run = (op - 129) as usize;
            let end = out_i.checked_add(run).ok_or_else(|| "pfm up run ovf".to_string())?;
            if end > total_u32 {
                return Err("pfm up run OOB".to_string());
            }
            while out_i < end {
                let uy = out_i / stride_u32;
                uvals[out_i] = if uy > 0 { uvals[out_i - stride_u32] } else { 0 };
                out_i += 1;
            }
        } else {
            if out_i >= total_u32 {
                return Err("pfm op OOB".to_string());
            }
            let x = out_i % stride_u32;
            let v = if op < 128 {
                if !hval[op as usize] {
                    return Err("pfm uninit hash slot".to_string());
                }
                htab[op as usize]
            } else if op == 128 {
                if x > 0 { uvals[out_i - 1] } else { 0 }
            } else {
                if lit_i >= n_lits {
                    return Err("pfm lit underflow".to_string());
                }
                let b1 = lp[1][lit_i];
                let (b0, b2) = if use_lane {
                    (lp[0][lit_i].wrapping_add(b1), lp[2][lit_i].wrapping_add(b1))
                } else {
                    (lp[0][lit_i], lp[2][lit_i])
                };
                let b3 = lp[3][lit_i];
                lit_i += 1;
                let lv = u32::from_le_bytes([b0, b1, b2, b3]);
                let slot = ((lv.wrapping_mul(0x9E37_79B1)) >> 25) as usize;
                htab[slot] = lv;
                hval[slot] = true;
                lv
            };
            uvals[out_i] = v;
            out_i += 1;
        }
    }
    if out_i != total_u32 || lit_i != n_lits {
        return Err("pfm stream len mismatch".to_string());
    }

    // Reconstruct full image.
    let mut out = vec![0u8; expected_len];
    out[..start].copy_from_slice(hdr);
    let mut epos = 0usize;
    let mut exc_i = 0usize;
    let mut next_exc = if n_exc > 0 {
        let d = read_len(&exc_pos_buf, &mut epos)?;
        if d >= total_u32 {
            return Err("pfm exc pos OOB".to_string());
        }
        Some(d)
    } else {
        None
    };

    let mut uy = 0usize;
    for (y, &back) in backs.iter().enumerate() {
        let dst_off = start + y * row_bytes;
        if back > 0 {
            let src_off = dst_off - back * row_bytes;
            out.copy_within(src_off..src_off + row_bytes, dst_off);
            continue;
        }
        let dst = &mut out[dst_off..dst_off + row_bytes];
        if use_gray {
            let base = uy * width;
            for x in 0..width {
                let p = base + x;
                let g = uvals[p];
                let gb = g.to_le_bytes();
                let po = x * 12;
                dst[po + 4..po + 8].copy_from_slice(&gb);
                if next_exc == Some(p) {
                    let rb = [exc_r[0][exc_i], exc_r[1][exc_i], exc_r[2][exc_i], exc_r[3][exc_i]];
                    let bb = [exc_b[0][exc_i], exc_b[1][exc_i], exc_b[2][exc_i], exc_b[3][exc_i]];
                    dst[po..po + 4].copy_from_slice(&rb);
                    dst[po + 8..po + 12].copy_from_slice(&bb);
                    exc_i += 1;
                    next_exc = if exc_i < n_exc {
                        let d = read_len(&exc_pos_buf, &mut epos)?;
                        let np = p.checked_add(d).ok_or_else(|| "pfm exc ovf".to_string())?;
                        if np <= p || np >= total_u32 {
                            return Err("pfm exc order OOB".to_string());
                        }
                        Some(np)
                    } else {
                        None
                    };
                } else {
                    dst[po..po + 4].copy_from_slice(&gb);
                    dst[po + 8..po + 12].copy_from_slice(&gb);
                }
            }
        } else {
            let base = uy * stride_u32;
            for i in 0..stride_u32 {
                dst[i * 4..i * 4 + 4].copy_from_slice(&uvals[base + i].to_le_bytes());
            }
        }
        uy += 1;
    }
    if exc_i != n_exc || epos != exc_pos_buf.len() {
        return Err("pfm exc count mismatch".to_string());
    }
    Ok(out)
}

fn encode_pfm(data: &[u8], l: &PfmLayout, level: u8) -> Option<Vec<u8>> {
    let use_rans = level >= 6;
    let (use_dedup, use_gray) = pfm_probe_dedup(data, l);
    let dedup_cand = if use_dedup {
        pfm_encode_dedup(data, l, use_gray, use_rans)
    } else {
        None
    };
    let row_s = l.width.checked_mul(l.channels)?;
    let n = row_s.checked_mul(l.height)?;
    let row_bytes = row_s.checked_mul(4)?;
    // Skip slow 4-plane fallback if dedup already achieved >20x compression.
    if let Some(ref dc) = dedup_cand {
        if dc.len().saturating_mul(20) < data.len() {
            return Some(dc.clone());
        }
    }
    let mut planes = [
        vec![0u8; n],
        vec![0u8; n],
        vec![0u8; n],
        vec![0u8; n],
    ];
    let mut counts = [[0u32; 256]; 4];
    for y in 0..l.height {
        let cr = &data[l.start + y * row_bytes..][..row_bytes];
        let o = y * row_s;
        if y == 0 {
            for (i, px) in cr.chunks_exact(4).enumerate() {
                for p in 0..4 {
                    let v = px[p];
                    planes[p][o + i] = v;
                    counts[p][v as usize] += 1;
                }
            }
        } else {
            let pr = &data[l.start + (y - 1) * row_bytes..][..row_bytes];
            for (i, (cpx, ppx)) in cr.chunks_exact(4).zip(pr.chunks_exact(4)).enumerate() {
                for p in 0..4 {
                    let v = cpx[p].wrapping_sub(ppx[p]);
                    planes[p][o + i] = v;
                    counts[p][v as usize] += 1;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(l.start + n / 2 + 128);
    out.push(MODE_PFM);
    write_varint(&mut out, l.start as u64);
    write_varint(&mut out, l.width as u64);
    write_varint(&mut out, l.height as u64);
    out.push(l.channels as u8);
    out.extend_from_slice(&data[..l.start]);
    out.push(0); // submode 0: 4-plane PRED_UP

    for p in 0..4 {
        let res = &planes[p];
        let high_zero = counts[p][0] as u64 * 5 >= n as u64 * 3 && n >= 256;
        if !use_rans {
            if high_zero {
                let (zruns, lits, zcounts, lcounts) = pfm_split_zrle(res);
                let zc = huff11_encode_8way(&zruns, &zcounts);
                let lc = huff11_encode_8way(&lits, &lcounts);
                out.push(1);
                write_varint(&mut out, zruns.len() as u64);
                write_varint(&mut out, zc.len() as u64);
                out.extend_from_slice(&zc);
                write_varint(&mut out, lc.len() as u64);
                out.extend_from_slice(&lc);
            } else {
                let comp = huff11_encode_8way(res, &counts[p]);
                out.push(0);
                write_varint(&mut out, comp.len() as u64);
                out.extend_from_slice(&comp);
            }
        } else {
            let direct = rans_encode(res);
            if high_zero {
                let (zruns, lits, _zc, _lc) = pfm_split_zrle(res);
                let zc = rans_encode(&zruns);
                let lc = rans_encode(&lits);
                if zc.len() + lc.len() + 10 < direct.len() {
                    out.push(3);
                    write_varint(&mut out, zruns.len() as u64);
                    write_varint(&mut out, zc.len() as u64);
                    out.extend_from_slice(&zc);
                    write_varint(&mut out, lc.len() as u64);
                    out.extend_from_slice(&lc);
                    continue;
                }
            }
            out.push(2);
            write_varint(&mut out, direct.len() as u64);
            out.extend_from_slice(&direct);
        }
    }
    let plane_cand = (out.len() < data.len()).then_some(out);
    match (dedup_cand, plane_cand) {
        (Some(d), Some(p)) => Some(if d.len() <= p.len() { d } else { p }),
        (Some(d), None) => Some(d),
        (None, Some(p)) => Some(p),
        (None, None) => None,
    }
}

fn decode_pfm(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut pos = 1usize;
    let start = read_len(payload, &mut pos)?;
    let width = read_len(payload, &mut pos)?;
    let height = read_len(payload, &mut pos)?;
    let ch = *payload.get(pos).ok_or_else(|| "trunc pfm ch".to_string())? as usize;
    pos += 1;
    if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM || !matches!(ch, 1 | 3) {
        return Err("invalid pfm geometry".to_string());
    }
    let row_s = width.checked_mul(ch).ok_or_else(|| "pfm overflow".to_string())?;
    let n = row_s.checked_mul(height).ok_or_else(|| "pfm overflow".to_string())?;
    let row_bytes = row_s.checked_mul(4).ok_or_else(|| "pfm overflow".to_string())?;
    let body = n.checked_mul(4).ok_or_else(|| "pfm overflow".to_string())?;
    if start > MAX_TRAILER_OR_HEADER || start.checked_add(body) != Some(expected_len) {
        return Err("pfm size bounds".to_string());
    }
    let hdr = take_slice(payload, &mut pos, start)?;
    let submode = *payload.get(pos).ok_or_else(|| "trunc pfm submode".to_string())?;
    pos += 1;
    if submode == 1 {
        return pfm_decode_dedup(payload, pos, start, width, height, ch, row_bytes, hdr, expected_len);
    }
    if submode != 0 {
        return Err("invalid pfm submode".to_string());
    }
    let mut planes = Vec::with_capacity(4);
    for _ in 0..4 {
        let pflag = *payload.get(pos).ok_or_else(|| "trunc pfm pflag".to_string())?;
        pos += 1;
        let plane = match pflag {
            0 => {
                let len = read_len(payload, &mut pos)?;
                let comp = take_slice(payload, &mut pos, len)?;
                huff11_decode_8way(comp, n)?
            }
            1 => {
                let pair_len = read_len(payload, &mut pos)?;
                if pair_len > n {
                    return Err("pfm zrle len OOB".to_string());
                }
                let zlen = read_len(payload, &mut pos)?;
                let zc = take_slice(payload, &mut pos, zlen)?;
                let llen = read_len(payload, &mut pos)?;
                let lc = take_slice(payload, &mut pos, llen)?;
                let zruns = huff11_decode_8way(zc, pair_len)?;
                let lits = huff11_decode_8way(lc, pair_len)?;
                pfm_unzrle(&zruns, &lits, n)?
            }
            2 => {
                let len = read_len(payload, &mut pos)?;
                let comp = take_slice(payload, &mut pos, len)?;
                rans_decode(comp, n)?
            }
            3 => {
                let pair_len = read_len(payload, &mut pos)?;
                if pair_len > n {
                    return Err("pfm zrle len OOB".to_string());
                }
                let zlen = read_len(payload, &mut pos)?;
                let zc = take_slice(payload, &mut pos, zlen)?;
                let llen = read_len(payload, &mut pos)?;
                let lc = take_slice(payload, &mut pos, llen)?;
                let zruns = rans_decode(zc, pair_len)?;
                let lits = rans_decode(lc, pair_len)?;
                pfm_unzrle(&zruns, &lits, n)?
            }
            _ => return Err("invalid pfm pflag".to_string()),
        };
        planes.push(plane);
    }
    if pos != payload.len() {
        return Err("trailing pfm bytes".to_string());
    }
    let mut out = vec![0u8; expected_len];
    out[..start].copy_from_slice(hdr);
    let r0 = &mut out[start..][..row_bytes];
    for (i, px) in r0.chunks_exact_mut(4).enumerate() {
        px[0] = planes[0][i];
        px[1] = planes[1][i];
        px[2] = planes[2][i];
        px[3] = planes[3][i];
    }
    for y in 1..height {
        let (ph, chh) = out[start..].split_at_mut(y * row_bytes);
        let pr = &ph[(y - 1) * row_bytes..][..row_bytes];
        let cr = &mut chh[..row_bytes];
        let o = y * row_s;
        for (i, (cpx, ppx)) in cr.chunks_exact_mut(4).zip(pr.chunks_exact(4)).enumerate() {
            cpx[0] = ppx[0].wrapping_add(planes[0][o + i]);
            cpx[1] = ppx[1].wrapping_add(planes[1][o + i]);
            cpx[2] = ppx[2].wrapping_add(planes[2][o + i]);
            cpx[3] = ppx[3].wrapping_add(planes[3][o + i]);
        }
    }
    Ok(out)
}

fn packbits_zrle_encode(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() / 2 + 8);
    let mut i = 0usize;
    let n = src.len();
    while i < n {
        if src[i] == 0 {
            let mut z = 1usize;
            while i + z < n && src[i + z] == 0 && z < 128 {
                z += 1;
            }
            out.push((127 + z) as u8);
            i += z;
        } else {
            let start = i;
            let mut l = 1usize;
            while i + l < n && l < 128 {
                if src[i + l] == 0 && i + l + 1 < n && src[i + l + 1] == 0 {
                    break;
                }
                l += 1;
            }
            out.push((l - 1) as u8);
            out.extend_from_slice(&src[start..start + l]);
            i += l;
        }
    }
    out
}

fn packbits_zrle_decode(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; expected_len];
    let mut ip = 0usize;
    let mut op = 0usize;
    while ip < src.len() {
        let tok = src[ip];
        ip += 1;
        if tok >= 128 {
            let z = (tok - 127) as usize;
            let end = op.checked_add(z).ok_or_else(|| "bmp_idx zrle ovf".to_string())?;
            if end > expected_len {
                return Err("bmp_idx zrle OOB".to_string());
            }
            op = end; // already zero-initialized
        } else {
            let l = (tok as usize) + 1;
            let iend = ip.checked_add(l).ok_or_else(|| "bmp_idx lit src ovf".to_string())?;
            let oend = op.checked_add(l).ok_or_else(|| "bmp_idx lit dst ovf".to_string())?;
            if iend > src.len() || oend > expected_len {
                return Err("bmp_idx lit OOB".to_string());
            }
            out[op..oend].copy_from_slice(&src[ip..iend]);
            ip = iend;
            op = oend;
        }
    }
    if op != expected_len {
        return Err("bmp_idx zrle len mismatch".to_string());
    }
    Ok(out)
}

fn pal_stride_delta(pal: &[u8], ps: usize, order: u8) -> Vec<u8> {
    if order == 0 || ps == 0 || pal.len() <= ps {
        return pal.to_vec();
    }
    let mut d1 = vec![0u8; pal.len()];
    d1[..ps].copy_from_slice(&pal[..ps]);
    for i in ps..pal.len() {
        d1[i] = pal[i].wrapping_sub(pal[i - ps]);
    }
    if order == 1 || pal.len() <= ps * 2 {
        return d1;
    }
    let mut d2 = vec![0u8; pal.len()];
    d2[..ps].copy_from_slice(&d1[..ps]);
    for i in ps..pal.len() {
        d2[i] = d1[i].wrapping_sub(d1[i - ps]);
    }
    d2
}

fn pal_stride_undelta(res: &[u8], ps: usize, order: u8) -> Vec<u8> {
    if order == 0 || ps == 0 || res.len() <= ps {
        return res.to_vec();
    }
    let mut out = res.to_vec();
    if order == 2 && out.len() > ps * 2 {
        for i in ps..out.len() {
            out[i] = out[i].wrapping_add(out[i - ps]);
        }
    }
    for i in ps..out.len() {
        out[i] = out[i].wrapping_add(out[i - ps]);
    }
    out
}

fn bmp_idx_residual(body: &[u8], stride: usize, height: usize, pred: u8) -> Vec<u8> {
    let mut res = vec![0u8; stride * height];
    for y in 0..height {
        let ro = y * stride;
        for x in 0..stride {
            let v = body[ro + x];
            let p = match pred {
                0 => if y > 0 { body[ro - stride + x] } else { 0 },
                1 => if x > 0 { body[ro + x - 1] } else { 0 },
                _ => {
                    let a = if x > 0 { body[ro + x - 1] } else { 0 };
                    let u = if y > 0 { body[ro - stride + x] } else { 0 };
                    let ul = if x > 0 && y > 0 { body[ro - stride + x - 1] } else { 0 };
                    a.wrapping_add(u).wrapping_sub(ul)
                }
            };
            res[ro + x] = v.wrapping_sub(p);
        }
    }
    res
}

fn encode_bmp_idx(data: &[u8], l: &Layout, level: u8) -> Option<Vec<u8>> {
    let dib = u32::from_le_bytes(data.get(14..18)?.try_into().ok()?) as usize;
    let hdr_end = 14usize.checked_add(dib)?;
    if hdr_end > l.start || l.start > data.len() {
        return None;
    }
    let ps = if dib == 12 { 3usize } else { 4usize };
    let pal = &data[hdr_end..l.start];
    let mut best_pal_mode = 0u8;
    let mut best_pal_enc = packbits_zrle_encode(pal);
    for order in [1u8, 2u8] {
        let d = pal_stride_delta(pal, ps, order);
        let e = packbits_zrle_encode(&d);
        if e.len() < best_pal_enc.len() {
            best_pal_enc = e;
            best_pal_mode = order;
        }
    }
    let body = &data[l.start..l.end];
    let mut best_pred = 0u8;
    let mut best_enc = 0u8;
    let mut best_body_bytes = Vec::new();
    let mut best_zrle_len = 0usize;
    for pred in 0u8..3u8 {
        let res = bmp_idx_residual(body, l.stride, l.height, pred);
        let z = packbits_zrle_encode(&res);
        let z_len = z.len();
        if (level >= 6 || res.len() <= 32_768) && res.len() >= 512 {
            let r = rans_encode(&z);
            if best_body_bytes.is_empty() || r.len() < best_body_bytes.len() {
                best_pred = pred;
                best_enc = 1;
                best_zrle_len = z_len;
                best_body_bytes = r;
            }
        }
        if best_body_bytes.is_empty() || z_len < best_body_bytes.len() {
            best_pred = pred;
            best_enc = 0;
            best_zrle_len = z_len;
            best_body_bytes = z;
        }
    }
    // Require >=4x residual compression so textured UI BMPs (e.g. sprites) fall back to LZ/BWT.
    if best_body_bytes.len().saturating_mul(4) >= body.len() {
        return None;
    }
    let trailer = &data[l.end..];
    let mut out = Vec::with_capacity(hdr_end + best_pal_enc.len() + best_body_bytes.len() + trailer.len() + 32);
    out.push(MODE_BMP_IDX);
    write_varint(&mut out, l.start as u64);
    write_varint(&mut out, hdr_end as u64);
    write_varint(&mut out, l.stride as u64);
    write_varint(&mut out, l.height as u64);
    write_varint(&mut out, trailer.len() as u64);
    out.push(ps as u8);
    out.push(best_pal_mode);
    out.push(best_pred);
    out.push(best_enc);
    out.extend_from_slice(&data[..hdr_end]);
    write_varint(&mut out, best_pal_enc.len() as u64);
    out.extend_from_slice(&best_pal_enc);
    if best_enc == 1 {
        write_varint(&mut out, best_zrle_len as u64);
    }
    write_varint(&mut out, best_body_bytes.len() as u64);
    out.extend_from_slice(&best_body_bytes);
    out.extend_from_slice(trailer);
    (out.len() < data.len()).then_some(out)
}

fn decode_bmp_idx(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut pos = 1usize;
    let start = read_len(payload, &mut pos)?;
    let hdr_end = read_len(payload, &mut pos)?;
    let stride = read_len(payload, &mut pos)?;
    let height = read_len(payload, &mut pos)?;
    let trailer_len = read_len(payload, &mut pos)?;
    let ps = *payload.get(pos).ok_or_else(|| "trunc bmp_idx ps".to_string())? as usize;
    let pal_mode = *payload.get(pos + 1).ok_or_else(|| "trunc bmp_idx pm".to_string())?;
    let pred = *payload.get(pos + 2).ok_or_else(|| "trunc bmp_idx pred".to_string())?;
    let enc = *payload.get(pos + 3).ok_or_else(|| "trunc bmp_idx enc".to_string())?;
    pos += 4;
    if !matches!(ps, 3 | 4) || pal_mode > 2 || pred > 2 || enc > 1 {
        return Err("invalid bmp_idx flags".to_string());
    }
    if hdr_end > start || start > MAX_TRAILER_OR_HEADER || trailer_len > MAX_TRAILER_OR_HEADER {
        return Err("invalid bmp_idx header bounds".to_string());
    }
    if stride == 0 || height == 0 || stride > MAX_DIM * 4 || height > MAX_DIM {
        return Err("invalid bmp_idx geometry".to_string());
    }
    let body_len = stride.checked_mul(height).ok_or_else(|| "bmp_idx body ovf".to_string())?;
    let total = start
        .checked_add(body_len)
        .and_then(|v| v.checked_add(trailer_len))
        .ok_or_else(|| "bmp_idx total ovf".to_string())?;
    if total != expected_len {
        return Err("bmp_idx size mismatch".to_string());
    }
    let hdr = take_slice(payload, &mut pos, hdr_end)?;
    let pal_enc_len = read_len(payload, &mut pos)?;
    let pal_enc = take_slice(payload, &mut pos, pal_enc_len)?;
    let zrle_len = if enc == 1 {
        let zl = read_len(payload, &mut pos)?;
        if zl > body_len.saturating_mul(2).saturating_add(16) {
            return Err("bmp_idx zrle len OOB".to_string());
        }
        zl
    } else {
        0
    };
    let body_enc_len = read_len(payload, &mut pos)?;
    let body_enc = take_slice(payload, &mut pos, body_enc_len)?;
    let trailer = take_slice(payload, &mut pos, trailer_len)?;
    if pos != payload.len() {
        return Err("trailing bmp_idx bytes".to_string());
    }
    let pal_len = start - hdr_end;
    let pal_res = packbits_zrle_decode(pal_enc, pal_len)?;
    let pal = pal_stride_undelta(&pal_res, ps, pal_mode);
    let res = if enc == 1 {
        let z = rans_decode(body_enc, zrle_len)?;
        packbits_zrle_decode(&z, body_len)?
    } else {
        packbits_zrle_decode(body_enc, body_len)?
    };
    let mut out = vec![0u8; expected_len];
    out[..hdr_end].copy_from_slice(hdr);
    out[hdr_end..start].copy_from_slice(&pal);
    for y in 0..height {
        let dst_ro = start + y * stride;
        let res_ro = y * stride;
        for x in 0..stride {
            let p = match pred {
                0 => if y > 0 { out[dst_ro - stride + x] } else { 0 },
                1 => if x > 0 { out[dst_ro + x - 1] } else { 0 },
                _ => {
                    let a = if x > 0 { out[dst_ro + x - 1] } else { 0 };
                    let u = if y > 0 { out[dst_ro - stride + x] } else { 0 };
                    let ul = if x > 0 && y > 0 { out[dst_ro - stride + x - 1] } else { 0 };
                    a.wrapping_add(u).wrapping_sub(ul)
                }
            };
            out[dst_ro + x] = res[res_ro + x].wrapping_add(p);
        }
    }
    out[start + body_len..].copy_from_slice(trailer);
    Ok(out)
}

fn probe_pix_cache_worthwhile(data: &[u8], l: &Layout) -> bool {
    if !matches!(l.channels, 3 | 4) || l.width < 8 || l.height < 8 {
        return false;
    }
    let ch = l.channels;
    let step_y = (l.height / 16).max(1);
    let step_x = (l.width / 32).max(1);
    let mut hits = 0usize;
    let mut tot = 0usize;
    let mut y = 1usize;
    while y < l.height {
        let ro = l.start + y * l.stride;
        let po = ro - l.stride;
        let mut x = 1usize;
        while x < l.width {
            let i = ro + x * ch;
            let u = po + x * ch;
            let lt = i - ch;
            let eq = if ch == 3 {
                (data[i] == data[u] && data[i + 1] == data[u + 1] && data[i + 2] == data[u + 2])
                    || (data[i] == data[lt] && data[i + 1] == data[lt + 1] && data[i + 2] == data[lt + 2])
            } else {
                data[i..i + 4] == data[u..u + 4] || data[i..i + 4] == data[lt..lt + 4]
            };
            tot += 1;
            hits += eq as usize;
            x += step_x;
        }
        y += step_y;
    }
    tot >= 32 && hits * 5 >= tot * 4
}

#[inline]
fn read_pix_u32(slice: &[u8], off: usize, ch: usize) -> u32 {
    if ch == 3 {
        slice[off] as u32 | ((slice[off + 1] as u32) << 8) | ((slice[off + 2] as u32) << 16)
    } else {
        u32::from_le_bytes(slice[off..off + 4].try_into().unwrap())
    }
}

fn encode_pix_cache(data: &[u8], l: &Layout, level: u8) -> Option<Vec<u8>> {
    let ch = l.channels;
    if !matches!(ch, 3 | 4) {
        return None;
    }
    let w = l.width;
    let h = l.height;
    let npix = w.checked_mul(h)?;
    let use_rans = level >= 6;
    let mut ops = Vec::with_capacity(npix / 2 + 64);
    let mut lits: [Vec<u8>; 4] = Default::default();
    let mut htab = [0u32; 64];
    let mut hval = [false; 64];
    let mut row_cur = vec![0u32; w];
    let mut row_prev = vec![0u32; w];

    for y in 0..h {
        let ro = l.start + y * l.stride;
        for x in 0..w {
            row_cur[x] = read_pix_u32(data, ro + x * ch, ch);
        }
        let mut x = 0usize;
        while x < w {
            let v = row_cur[x];
            let up = if y > 0 { row_prev[x] } else { 0 };
            if v == up {
                let mut r = 1usize;
                if y > 0 {
                    while x + r < w && r < 127 && row_cur[x + r] == row_prev[x + r] {
                        r += 1;
                    }
                } else {
                    while x + r < w && r < 127 && row_cur[x + r] == 0 {
                        r += 1;
                    }
                }
                ops.push((128 + r) as u8);
                x += r;
                continue;
            }
            let lt = if x > 0 { row_cur[x - 1] } else { 0 };
            if v == lt {
                let mut r = 1usize;
                while x + r < w && r < 64 && row_cur[x + r] == v {
                    r += 1;
                }
                ops.push((63 + r) as u8);
                x += r;
                continue;
            }
            let slot = ((v.wrapping_mul(0x9E37_79B1)) >> 26) as usize;
            if hval[slot] && htab[slot] == v {
                ops.push(slot as u8);
            } else {
                ops.push(128);
                let bs = v.to_le_bytes();
                for k in 0..ch {
                    lits[k].push(bs[k]);
                }
                htab[slot] = v;
                hval[slot] = true;
            }
            x += 1;
        }
        std::mem::swap(&mut row_prev, &mut row_cur);
    }

    let n_lits = lits[0].len();
    let mut out = Vec::with_capacity(ops.len() + n_lits * ch + 128);
    out.push(MODE_PIX_CACHE);
    write_frame_meta(&mut out, data, l);
    out.push(use_rans as u8);
    write_varint(&mut out, ops.len() as u64);
    pfm_ent_encode(&mut out, &ops, use_rans);
    write_varint(&mut out, n_lits as u64);
    for k in 0..ch {
        pfm_ent_encode(&mut out, &lits[k], use_rans);
    }
    (out.len() < data.len()).then_some(out)
}

fn decode_pix_cache(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let (mut out, l, mut pos, _trailer) = read_frame_meta(payload, expected_len)?;
    let ch = l.channels;
    if !matches!(ch, 3 | 4) {
        return Err("invalid pix_cache channels".to_string());
    }
    let w = l.width;
    let h = l.height;
    let npix = w.checked_mul(h).ok_or_else(|| "pix_cache npix ovf".to_string())?;
    let flag = *payload.get(pos).ok_or_else(|| "trunc pix_cache flag".to_string())?;
    pos += 1;
    if flag > 1 {
        return Err("invalid pix_cache flag".to_string());
    }
    let use_rans = flag != 0;
    let ops_len = read_len(payload, &mut pos)?;
    if ops_len > npix {
        return Err("pix_cache ops_len OOB".to_string());
    }
    let ops = pfm_ent_decode(payload, &mut pos, ops_len, use_rans)?;
    let n_lits = read_len(payload, &mut pos)?;
    if n_lits > npix {
        return Err("pix_cache n_lits OOB".to_string());
    }
    let mut lits = Vec::with_capacity(ch);
    for _ in 0..ch {
        lits.push(pfm_ent_decode(payload, &mut pos, n_lits, use_rans)?);
    }
    if pos != payload.len() {
        return Err("trailing pix_cache bytes".to_string());
    }

    let mut row_prev = vec![0u32; w];
    let mut row_cur = vec![0u32; w];
    let mut htab = [0u32; 64];
    let mut hval = [false; 64];
    let mut op_i = 0usize;
    let mut lit_i = 0usize;
    for y in 0..h {
        let ro = l.start + y * l.stride;
        let mut x = 0usize;
        while x < w {
            let op = *ops.get(op_i).ok_or_else(|| "pix_cache ops underrun".to_string())?;
            op_i += 1;
            if op >= 129 {
                let r = (op - 128) as usize;
                if x + r > w {
                    return Err("pix_cache up run crosses row".to_string());
                }
                for dx in 0..r {
                    let v = if y > 0 { row_prev[x + dx] } else { 0 };
                    row_cur[x + dx] = v;
                    let bs = v.to_le_bytes();
                    out[ro + (x + dx) * ch..ro + (x + dx) * ch + ch].copy_from_slice(&bs[..ch]);
                }
                x += r;
            } else if op == 128 {
                if lit_i >= n_lits {
                    return Err("pix_cache lit underflow".to_string());
                }
                let mut bs = [0u8; 4];
                for k in 0..ch {
                    bs[k] = lits[k][lit_i];
                }
                lit_i += 1;
                let v = u32::from_le_bytes(bs);
                let slot = ((v.wrapping_mul(0x9E37_79B1)) >> 26) as usize;
                htab[slot] = v;
                hval[slot] = true;
                row_cur[x] = v;
                out[ro + x * ch..ro + x * ch + ch].copy_from_slice(&bs[..ch]);
                x += 1;
            } else if op >= 64 {
                let r = (op - 63) as usize;
                if x + r > w {
                    return Err("pix_cache left run crosses row".to_string());
                }
                let v = if x > 0 { row_cur[x - 1] } else { 0 };
                let bs = v.to_le_bytes();
                for dx in 0..r {
                    row_cur[x + dx] = v;
                    out[ro + (x + dx) * ch..ro + (x + dx) * ch + ch].copy_from_slice(&bs[..ch]);
                }
                x += r;
            } else {
                let v = if op < 64 {
                    if !hval[op as usize] {
                        return Err("pix_cache uninit hash slot".to_string());
                    }
                    htab[op as usize]
                } else {
                    unreachable!()
                };
                row_cur[x] = v;
                let bs = v.to_le_bytes();
                out[ro + x * ch..ro + x * ch + ch].copy_from_slice(&bs[..ch]);
                x += 1;
            }
        }
        std::mem::swap(&mut row_prev, &mut row_cur);
    }
    if op_i != ops.len() || lit_i != n_lits {
        return Err("pix_cache cursor mismatch".to_string());
    }
    Ok(out)
}

#[inline]
fn is_tiff_header(data: &[u8]) -> bool {
    data.len() >= 4 && matches!(&data[..4], b"II\x2A\x00" | b"MM\x00\x2A")
}

/// Anti-SAR/noise guard for baseline uncompressed TIFFs: require >=4x drop in byte MAD under UP.
fn tiff_delta_worthwhile(data: &[u8], l: &Layout) -> bool {
    let rows = l.height.min(64);
    if rows < 2 {
        return false;
    }
    let step_y = (l.height / rows).max(1);
    let mut raw_abs = 0u64;
    let mut up_abs = 0u64;
    let mut y = step_y;
    while y < l.height {
        let ro = l.start + y * l.stride;
        let po = ro - l.stride;
        let lim = l.stride.min(512);
        for x in 0..lim {
            let v = data[ro + x];
            let p = data[po + x];
            raw_abs += v.min(255 - v) as u64;
            let d = v.wrapping_sub(p);
            up_abs += (d as i8).unsigned_abs() as u64;
        }
        y += step_y;
    }
    raw_abs > 0 && up_abs.saturating_mul(4) < raw_abs
}

// ---------- public API ----------

pub fn compress(input: &[u8], level: u8) -> Option<Vec<u8>> {
    if let Some(p16) = Pnm16Layout::parse(input) {
        let n = p16.width.saturating_mul(p16.height).saturating_mul(p16.channels);
        return if level <= 5 && n >= 4096 {
            encode_pnm16_fast(input, &p16)
        } else {
            encode_pnm16(input, &p16)
        };
    }
    if let Some(pfm) = PfmLayout::parse(input) {
        if pfm.width.saturating_mul(pfm.height).saturating_mul(pfm.channels) >= 16 {
            return encode_pfm(input, &pfm, level);
        }
        return None;
    }
    let l = Layout::parse(input)?;
    if l.width.saturating_mul(l.height) < 16 {
        return None;
    }
    if is_tiff_header(input) && !tiff_delta_worthwhile(input, &l) {
        return None;
    }
    if is_packed_4bit_bmp(input) {
        // Packed 4-bit BMP loses to LzFast at L3; only emit context-modeled palette at L6+.
        if level <= 5 {
            return None;
        }
        return try_encode_palette_ctx(input, &l).filter(|p| p.len() < input.len());
    }
    if l.is_bmp && l.channels == 1 && l.start >= 256 {
        if (l.end - l.start) < 65_536 {
            return encode_bmp_idx(input, &l, level);
        }
        // Larger OS/2 8-bit indexed BMPs (e.g., >64 KiB UI bitmaps) compress tighter in LZ/BWT.
        let dib = u32::from_le_bytes(input.get(14..18)?.try_into().ok()?);
        if dib == 12 {
            return None;
        }
    }
    let use_fast = level <= 5;
    let use_archival = level >= 10;
    let out = if l.channels >= 3 && probe_palette_worthwhile(input, &l) {
        if !use_fast {
            if let Some(pc) = try_encode_palette_ctx(input, &l) {
                pc
            } else if let Some(p) = try_encode_palette(input, &l) {
                if p.len() * 30 < input.len() {
                    p
                } else {
                    let cr = encode_cont_rans(input, &l);
                    let f = encode_continuous(input, &l, level);
                    let raw_rc = encode_cont_raw(input, &l);
                    let mut best = p;
                    for cand in [cr, Some(f), Some(raw_rc)].into_iter().flatten() {
                        if cand.len() < best.len() {
                            best = cand;
                        }
                    }
                    best
                }
            } else if probe_pix_cache_worthwhile(input, &l) {
                let alt = if use_archival {
                    encode_cont_rans(input, &l).unwrap_or_else(|| encode_continuous(input, &l, level))
                } else {
                    encode_fast_rans(input, &l)
                };
                match encode_pix_cache(input, &l, level) {
                    Some(pc) if pc.len() < alt.len() => pc,
                    _ => alt,
                }
            } else if use_archival {
                encode_cont_rans(input, &l).unwrap_or_else(|| encode_continuous(input, &l, level))
            } else {
                encode_fast_rans(input, &l)
            }
        } else if let Some(p) = try_encode_palette(input, &l) {
            p
        } else if probe_pix_cache_worthwhile(input, &l) {
            let alt = encode_fast_up(input, &l);
            match encode_pix_cache(input, &l, level) {
                Some(pc) if pc.len() < alt.len() => pc,
                _ => alt,
            }
        } else {
            encode_fast_up(input, &l)
        }
    } else if l.channels == 1 && probe_palette_worthwhile(input, &l) && l.width * l.height >= 4096 {
        if !use_fast {
            if let Some(pc) = try_encode_palette_ctx(input, &l) {
                let c = if use_archival {
                    encode_cont_rans(input, &l).unwrap_or_else(|| encode_continuous(input, &l, level))
                } else {
                    encode_fast_rans(input, &l)
                };
                if pc.len() <= c.len() { pc } else { c }
            } else if let Some(p) = try_encode_palette(input, &l) {
                if p.len() * 30 < input.len() {
                    p
                } else {
                    let cr = encode_cont_rans(input, &l);
                    let c = match cr {
                        Some(v) if !use_archival => {
                            let f = encode_continuous(input, &l, level);
                            if v.len() <= f.len() { v } else { f }
                        }
                        Some(v) => v,
                        None => encode_continuous(input, &l, level),
                    };
                    if p.len() <= c.len() { p } else { c }
                }
            } else if use_archival {
                encode_cont_rans(input, &l).unwrap_or_else(|| encode_continuous(input, &l, level))
            } else {
                encode_fast_rans(input, &l)
            }
        } else if let Some(p) = try_encode_palette(input, &l) {
            p
        } else {
            encode_fast_up(input, &l)
        }
    } else if l.channels >= 3 && probe_pix_cache_worthwhile(input, &l) {
        let alt = if use_fast {
            encode_fast_up(input, &l)
        } else if !use_archival {
            encode_fast_rans(input, &l)
        } else if let Some(cr) = encode_cont_rans(input, &l) {
            cr
        } else {
            encode_continuous(input, &l, level)
        };
        match encode_pix_cache(input, &l, level) {
            Some(pc) if pc.len() < alt.len() => pc,
            _ => alt,
        }
    } else if use_fast {
        encode_fast_up(input, &l)
    } else if !use_archival {
        encode_fast_rans(input, &l)
    } else if let Some(cr) = encode_cont_rans(input, &l) {
        cr
    } else {
        encode_continuous(input, &l, level)
    };
    (out.len() < input.len()).then_some(out)
}

pub fn decompress(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    match payload.first().copied() {
        Some(MODE_PALETTE) => decode_palette(payload, expected_len),
        Some(MODE_CONT) => decode_continuous(payload, expected_len),
        Some(MODE_FAST_RANS) => decode_fast_rans(payload, expected_len),
        Some(MODE_PAL_CTX) => decode_palette_ctx(payload, expected_len),
        Some(MODE_CONT_RANS) => decode_cont_rans(payload, expected_len),
        Some(MODE_PNM16) => decode_pnm16(payload, expected_len),
        Some(MODE_FAST_HUFF) => decode_fast_huff(payload, expected_len),
        Some(MODE_CONT_RAW) => decode_cont_raw(payload, expected_len),
        Some(MODE_FAST_UP) => decode_fast_up(payload, expected_len),
        Some(MODE_PNM16_FAST) => decode_pnm16_fast(payload, expected_len),
        Some(MODE_PFM) => decode_pfm(payload, expected_len),
        Some(MODE_BMP_IDX) => decode_bmp_idx(payload, expected_len),
        Some(MODE_PIX_CACHE) => decode_pix_cache(payload, expected_len),
        _ => Err("unknown raster_v2 mode".to_string()),
    }
}
