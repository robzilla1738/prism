#![forbid(unsafe_code)]

use prism_isa::{write_varint, IsaError};
use prism_vm::jpeg_replay::{
    ac_band_index, parse_jpeg_prefix, replay_jpeg_10streams, replay_jpeg_v2_multiscan,
    JpegHuffEncTable, JpegSofComp, RunningJpegState,
};

#[derive(Debug)]
pub struct PeeledJpegData {
    pub streams: [Vec<u8>; 10],
    pub recipe: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JpegDctHint {
    pub blocks_w: u16,
    pub blocks_h: u16,
}

#[derive(Debug, Clone)]
pub struct JpegGridComponent {
    pub blocks_w: u16,
    pub blocks_h: u16,
    pub grid_le: Vec<u8>,
}

impl JpegGridComponent {
    #[inline]
    pub fn dct_hint(&self) -> JpegDctHint {
        JpegDctHint {
            blocks_w: self.blocks_w,
            blocks_h: self.blocks_h,
        }
    }

    #[inline]
    pub fn expected_byte_len(&self) -> Option<usize> {
        (self.blocks_w as usize)
            .checked_mul(self.blocks_h as usize)?
            .checked_mul(128)
    }
}

#[derive(Debug)]
pub struct PeeledJpegV2Data {
    pub is_progressive: bool,
    pub num_scans: usize,
    pub components: Vec<JpegGridComponent>,
    pub recipe: Vec<u8>,
}

impl PeeledJpegV2Data {
    #[inline]
    pub fn dct_hints(&self) -> Vec<JpegDctHint> {
        self.components.iter().map(JpegGridComponent::dct_hint).collect()
    }
}

struct JpegHuffDec {
    fast9: [(u8, u8); 512], // (sym, bits), bits == 0 if > 9 bits
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_ptr: [usize; 17],
    vals: [u8; 256],
}

impl JpegHuffDec {
    fn empty() -> Self {
        Self {
            fast9: [(0u8, 0u8); 512],
            min_code: [0i32; 17],
            max_code: [-1i32; 17],
            val_ptr: [0usize; 17],
            vals: [0u8; 256],
        }
    }

    fn from_enc_lens_and_codes(codes: &[u16; 256], lens: &[u8; 256]) -> Self {
        // Defensive: a code length above 16 cannot index the slow-path tables,
        // and a code value that does not fit its own length cannot seed the
        // 9-bit fast table. Such DHTs are corrupt; degrade to a decoder that
        // rejects every symbol (callers turn that into a raw-store fallback).
        if lens.iter().any(|&l| l > 16) {
            return Self::empty();
        }
        let mut pairs: [(u8, u16, u8); 256] = [(0, 0, 0); 256];
        let mut pair_len = 0usize;
        let mut fast9 = [(0u8, 0u8); 512];
        for sym in 0..=255u8 {
            let l = lens[sym as usize];
            if l > 0 {
                let c = codes[sym as usize];
                pairs[pair_len] = (l, c, sym);
                pair_len += 1;
                if l <= 9 && (c as u32) < (1u32 << l) {
                    let shift = 9 - l;
                    let base = (c as usize) << shift;
                    for fill in 0..(1usize << shift) {
                        fast9[base | fill] = (sym, l);
                    }
                }
            }
        }
        let sorted = &mut pairs[..pair_len];
        sorted.sort_unstable_by_key(|&(l, c, _)| (l, c));

        let mut min_code = [0i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_ptr = [0usize; 17];
        let mut vals = [0u8; 256];

        for (idx, &(l, c, sym)) in sorted.iter().enumerate() {
            let lu = l as usize;
            if max_code[lu] == -1 {
                min_code[lu] = c as i32;
                val_ptr[lu] = idx;
            }
            max_code[lu] = c as i32;
            vals[idx] = sym;
        }

        Self {
            fast9,
            min_code,
            max_code,
            val_ptr,
            vals,
        }
    }
}

struct JpegScanReader<'a> {
    scan: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

/// `(1 << count) - 1` without a shift-overflow panic at `count == 32`,
/// which a refill can reach from a crafted scan.
#[inline]
fn low_bits_mask(count: u8) -> u32 {
    if count >= 32 {
        u32::MAX
    } else {
        (1u32 << count) - 1
    }
}

impl<'a> JpegScanReader<'a> {
    fn new(scan: &'a [u8]) -> Self {
        Self {
            scan,
            pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn refill(&mut self) -> Result<(), IsaError> {
        while self.bit_count <= 24 && self.pos < self.scan.len() {
            let b = self.scan[self.pos];
            if b == 0xFF {
                if self.pos + 1 >= self.scan.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let nxt = self.scan[self.pos + 1];
                if nxt == 0x00 {
                    self.pos += 2;
                    self.bit_buf = (self.bit_buf << 8) | 0xFF;
                    self.bit_count += 8;
                } else if (0xD0..=0xD7).contains(&nxt) {
                    break;
                } else {
                    return Err(IsaError::CorruptStream("unexpected marker inside JPEG scan"));
                }
            } else {
                self.pos += 1;
                self.bit_buf = (self.bit_buf << 8) | (b as u32);
                self.bit_count += 8;
            }
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u16, IsaError> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_count < n {
            self.refill()?;
            if self.bit_count < n {
                return Err(IsaError::UnexpectedEof);
            }
        }
        let shift = self.bit_count - n;
        let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 } as u16;
        let val = ((self.bit_buf >> shift) as u16) & mask;
        self.bit_count -= n;
        if self.bit_count == 0 {
            self.bit_buf = 0;
        } else {
            self.bit_buf &= low_bits_mask(self.bit_count);
        }
        Ok(val)
    }

    #[inline]
    fn decode_huff(&mut self, dec: &JpegHuffDec) -> Result<u8, IsaError> {
        if self.bit_count < 16 {
            self.refill()?;
        }
        if self.bit_count >= 9 {
            let peek9 = ((self.bit_buf >> (self.bit_count - 9)) & 0x1FF) as usize;
            let (sym, len) = dec.fast9[peek9];
            if len > 0 {
                self.bit_count -= len;
                if self.bit_count == 0 {
                    self.bit_buf = 0;
                } else {
                    self.bit_buf &= low_bits_mask(self.bit_count);
                }
                return Ok(sym);
            }
        }
        let mut code: i32 = 0;
        for bits in 1..=16usize {
            let bit = self.read_bits(1)? as i32;
            code = (code << 1) | bit;
            let max_c = dec.max_code[bits];
            if max_c >= 0 && code >= dec.min_code[bits] && code <= max_c {
                let idx = dec.val_ptr[bits] + (code - dec.min_code[bits]) as usize;
                return dec
                    .vals
                    .get(idx)
                    .copied()
                    .ok_or(IsaError::CorruptStream("JPEG Huffman table index out of range"));
            }
        }
        Err(IsaError::CorruptStream("unassigned JPEG Huffman code"))
    }

    fn consume_restart_marker(&mut self, expected_rst_idx: usize) -> Result<(u8, u8), IsaError> {
        if self.bit_count > 7 {
            return Err(IsaError::CorruptStream("excess bits before JPEG RST marker"));
        }
        let pad_len = self.bit_count;
        let pad_bits = if pad_len > 0 {
            (self.bit_buf & low_bits_mask(pad_len)) as u8
        } else {
            0
        };
        self.bit_count = 0;
        self.bit_buf = 0;

        let expected_marker = 0xD0 + ((expected_rst_idx & 7) as u8);
        if self.pos + 2 > self.scan.len()
            || self.scan[self.pos] != 0xFF
            || self.scan[self.pos + 1] != expected_marker
        {
            return Err(IsaError::CorruptStream("missing expected JPEG RSTm marker"));
        }
        self.pos += 2;
        Ok((pad_bits, pad_len))
    }
}

#[inline]
fn extend_jpeg_diff(amp: u16, sz: u8) -> i32 {
    if sz == 0 {
        0
    } else if (amp & (1u16 << (sz - 1))) != 0 {
        amp as i32
    } else {
        (amp as i32) - ((1i32 << sz) - 1)
    }
}

/// Quantization table (zigzag order) for each frame component, in SOF
/// component order, as defined before the first scan. Missing tables come
/// back as all-ones. Returns `None` if the header cannot be walked.
pub fn jpeg_component_quant_tables(jpeg: &[u8]) -> Option<Vec<[u16; 64]>> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return None;
    }
    let mut tables: [Option<[u16; 64]>; 4] = [None; 4];
    let mut selectors: Vec<usize> = Vec::new();
    let mut pos = 2usize;
    while pos + 4 <= jpeg.len() {
        if jpeg[pos] != 0xFF {
            return None;
        }
        let marker = jpeg[pos + 1];
        if marker == 0xFF {
            pos += 1;
            continue;
        }
        if marker == 0xD8 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            pos += 2;
            continue;
        }
        let len = u16::from_be_bytes([jpeg[pos + 2], jpeg[pos + 3]]) as usize;
        if len < 2 || pos + 2 + len > jpeg.len() {
            return None;
        }
        let seg = &jpeg[pos + 4..pos + 2 + len];
        match marker {
            0xDB => {
                let mut i = 0usize;
                while i < seg.len() {
                    let pq = seg[i] >> 4;
                    let tq = (seg[i] & 0x0F) as usize;
                    i += 1;
                    let width = if pq == 0 { 1 } else { 2 };
                    if tq > 3 || i + 64 * width > seg.len() {
                        return None;
                    }
                    let mut t = [0u16; 64];
                    for (k, slot) in t.iter_mut().enumerate() {
                        *slot = if width == 1 {
                            seg[i + k] as u16
                        } else {
                            u16::from_be_bytes([seg[i + 2 * k], seg[i + 2 * k + 1]])
                        };
                    }
                    tables[tq] = Some(t);
                    i += 64 * width;
                }
            }
            0xC0..=0xCF if marker != 0xC4 && marker != 0xC8 && marker != 0xCC => {
                if seg.len() < 6 {
                    return None;
                }
                let n = seg[5] as usize;
                if seg.len() < 6 + 3 * n {
                    return None;
                }
                selectors = (0..n).map(|c| (seg[6 + 3 * c + 2] & 3) as usize).collect();
            }
            0xDA => break,
            _ => {}
        }
        pos += 2 + len;
    }
    Some(selectors.iter().map(|&t| tables[t].unwrap_or([1u16; 64])).collect())
}

/// Prism v1.0 Multi-Scan Baseline (`SOF0`), Extended (`SOF1`), and Progressive (`SOF2`) JPEG Peeler!
/// Decodes all scans into canonical 2D `i16` (`blocks_h * blocks_w * 64`) DCT coefficient grids and
/// verifies 100% byte-identical reconstruction via `replay_jpeg_v2_multiscan`.
pub fn peel_jpeg_v2_verified(jpeg: &[u8]) -> Option<PeeledJpegV2Data> {
    if jpeg.len() < 64 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return None;
    }

    // Locate all `(gap_start..gap_end, scan_start..scan_end)` pairs across the JPEG
    let mut scans: Vec<((usize, usize), (usize, usize))> = Vec::new();
    let mut gap_start = 0usize;
    let mut i = 2usize;
    let mut saw_supported_sof = false;

    while i + 2 <= jpeg.len() {
        if jpeg[i] != 0xFF {
            return None;
        }
        while i < jpeg.len() && jpeg[i] == 0xFF {
            i += 1;
        }
        if i >= jpeg.len() {
            break;
        }
        let m = jpeg[i];
        i += 1;
        if m == 0xD9 {
            break;
        }
        if m == 0xD8 || m == 0x01 || (0xD0..=0xD7).contains(&m) {
            continue;
        }
        if i + 2 > jpeg.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([jpeg[i], jpeg[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > jpeg.len() {
            return None;
        }
        if (0xC0..=0xC2).contains(&m) {
            saw_supported_sof = true;
        } else if m == 0xC3 || (0xC5..=0xCF).contains(&m) {
            return None;
        } else if m == 0xDA {
            let scan_start = i + seg_len;
            let mut scan_end = scan_start;
            while scan_end + 1 < jpeg.len() {
                if jpeg[scan_end] == 0xFF {
                    let nxt = jpeg[scan_end + 1];
                    if nxt == 0x00 || (0xD0..=0xD7).contains(&nxt) {
                        scan_end += 2;
                        continue;
                    } else {
                        break;
                    }
                }
                scan_end += 1;
            }
            if scan_end <= scan_start || scan_end >= jpeg.len() {
                return None;
            }
            scans.push(((gap_start, scan_start), (scan_start, scan_end)));
            gap_start = scan_end;
            i = scan_end;
            continue;
        }
        i += seg_len;
    }

    if !saw_supported_sof || scans.is_empty() || scans.len() > 64 {
        return None;
    }
    let suffix = &jpeg[gap_start..];

    let mut st = RunningJpegState::new();
    let mut grids: Vec<Vec<i16>> = Vec::new();
    // Huffman decoders are rebuilt only when a DHT table actually changes;
    // a multi-scan progressive JPEG reuses the same tables for every scan.
    let mut dc_dec_cache: [Option<JpegHuffDec>; 4] = [None, None, None, None];
    let mut ac_dec_cache: [Option<JpegHuffDec>; 4] = [None, None, None, None];
    let mut dc_src_cache: [Option<JpegHuffEncTable>; 4] = [None, None, None, None];
    let mut ac_src_cache: [Option<JpegHuffEncTable>; 4] = [None, None, None, None];

    let mut recipe = Vec::with_capacity(2048 + suffix.len());
    recipe.push(6);
    write_varint(scans.len() as u64, &mut recipe);

    for &((gs, ge), (ss_off, se_off)) in &scans {
        let gap = &jpeg[gs..ge];
        st.ingest_marker_gap(gap).ok()?;

        let grid_len = |sc: &JpegSofComp| -> Option<usize> {
            sc.padded_bw.checked_mul(sc.padded_bh)?.checked_mul(64)
        };
        if grids.is_empty() {
            // Bound total grid bytes across ALL components so crafted multi-component
            // headers cannot multiply per-component slack into hundreds of MiB.
            let max_total_grid_bytes = jpeg
                .len()
                .saturating_mul(16384)
                .saturating_add(16 << 20);
            let mut total_grid_bytes = 0usize;
            for sc in &st.sof_comps {
                if sc.padded_bw > u16::MAX as usize || sc.padded_bh > u16::MAX as usize {
                    return None;
                }
                let len = grid_len(sc)?;
                let comp_bytes = len.checked_mul(2)?;
                total_grid_bytes = total_grid_bytes.checked_add(comp_bytes)?;
                if total_grid_bytes > max_total_grid_bytes {
                    return None;
                }
            }
            for sc in &st.sof_comps {
                let len = grid_len(sc)?;
                grids.push(vec![0i16; len]);
            }
        } else {
            // A later SOF must not silently resize the component set under grids.
            if grids.len() != st.sof_comps.len() {
                return None;
            }
            for (grid, sc) in grids.iter().zip(st.sof_comps.iter()) {
                if grid.len() != grid_len(sc)? {
                    return None;
                }
            }
        }

        if st.scan_comps.is_empty()
            || st.sof_comps.is_empty()
            || st.ss > 63
            || st.se > 63
            || st.ss > st.se
            || st.al > 15
        {
            return None;
        }
        for spec in &st.scan_comps {
            if spec.comp_idx >= st.sof_comps.len()
                || spec.comp_idx >= grids.len()
                || spec.dc_tab >= 4
                || spec.ac_tab >= 4
                || spec.h_samp == 0
                || spec.v_samp == 0
            {
                return None;
            }
            let sc = &st.sof_comps[spec.comp_idx];
            if st.scan_comps.len() > 1 {
                if st
                    .mcus_x
                    .checked_mul(spec.h_samp as usize)
                    .map_or(true, |v| v > sc.padded_bw)
                    || st
                        .mcus_y
                        .checked_mul(spec.v_samp as usize)
                        .map_or(true, |v| v > sc.padded_bh)
                {
                    return None;
                }
            } else if sc.vis_bw == 0 || sc.vis_bh == 0 || sc.vis_bw > sc.padded_bw || sc.vis_bh > sc.padded_bh {
                return None;
            }
        }

        for t in 0..4 {
            match (&st.dc_tables[t], &dc_src_cache[t]) {
                (Some(src), Some(prev)) if src.codes == prev.codes && src.lens == prev.lens => {}
                (Some(src), _) => {
                    dc_dec_cache[t] = Some(JpegHuffDec::from_enc_lens_and_codes(&src.codes, &src.lens));
                    dc_src_cache[t] = Some(src.clone());
                }
                (None, _) => {
                    dc_dec_cache[t] = None;
                    dc_src_cache[t] = None;
                }
            }
            match (&st.ac_tables[t], &ac_src_cache[t]) {
                (Some(src), Some(prev)) if src.codes == prev.codes && src.lens == prev.lens => {}
                (Some(src), _) => {
                    ac_dec_cache[t] = Some(JpegHuffDec::from_enc_lens_and_codes(&src.codes, &src.lens));
                    ac_src_cache[t] = Some(src.clone());
                }
                (None, _) => {
                    ac_dec_cache[t] = None;
                    ac_src_cache[t] = None;
                }
            }
        }
        let dc_decs = &dc_dec_cache;
        let ac_decs = &ac_dec_cache;

        let scan_slice = &jpeg[ss_off..se_off];
        let mut sr = JpegScanReader::new(scan_slice);
        let mut rst_pads: Vec<(u8, u8)> = Vec::new();
        let mut eob_overrides: Vec<(usize, usize)> = Vec::new(); // (unit_where_eob_token_started_and_ ended, run_len)
        let mut rst_idx = 0usize;
        let mut last_dc = [0i32; 4];

        let ns = st.scan_comps.len();
        let total_units = if ns > 1 {
            st.mcus_x.checked_mul(st.mcus_y)?
        } else {
            let sc = &st.sof_comps[st.scan_comps[0].comp_idx];
            sc.vis_bw.checked_mul(sc.vis_bh)?
        };
        // Non-EOBn scans (sequential full blocks and DC scans) consume at least
        // 1 bit per coded block, so reject oversized scan dimensions before looping.
        if st.ss == 0 {
            let blocks_per_unit = if ns > 1 {
                st.scan_comps
                    .iter()
                    .try_fold(0usize, |acc, sp| {
                        acc.checked_add((sp.h_samp as usize).checked_mul(sp.v_samp as usize)?)
                    })?
            } else {
                1usize
            };
            let total_blocks = total_units.checked_mul(blocks_per_unit)?;
            if total_blocks > scan_slice.len().saturating_mul(8).saturating_add(64) {
                return None;
            }
        }

        let max_huff_eob_for_table = if st.se > 0 {
            let ac_t = st.ac_tables[st.scan_comps[0].ac_tab].as_ref()?;
            let mut max_log2 = 0usize;
            for l2 in 1..=14usize {
                if ac_t.lens[l2 << 4] > 0 {
                    max_log2 = l2;
                } else {
                    break;
                }
            }
            (1usize << (max_log2 + 1)) - 1
        } else {
            0
        };

        let mut eob_remaining = 0usize;
        let mut active_eob_token_len = 0usize;
        let mut active_eob_end_unit: Option<usize> = None;

        for unit in 0..total_units {
            if st.restart_interval > 0 && unit > 0 && (unit % st.restart_interval) == 0 {
                if eob_remaining != 0 {
                    return None;
                }
                active_eob_end_unit = None;
                let pad = sr.consume_restart_marker(rst_idx).ok()?;
                rst_pads.push(pad);
                rst_idx += 1;
                last_dc = [0; 4];
            }

            if ns > 1 {
                let my = unit / st.mcus_x;
                let mx = unit % st.mcus_x;
                for spec in &st.scan_comps {
                    let sc = &st.sof_comps[spec.comp_idx];
                    let grid = &mut grids[spec.comp_idx];
                    for vy in 0..(spec.v_samp as usize) {
                        for hx in 0..(spec.h_samp as usize) {
                            let by = my * (spec.v_samp as usize) + vy;
                            let bx = mx * (spec.h_samp as usize) + hx;
                            let blk = &mut grid[(by * sc.padded_bw + bx) * 64..(by * sc.padded_bw + bx + 1) * 64];

                            if st.ss == 0 && st.se == 63 && st.ah == 0 {
                                let dc_d = dc_decs[spec.dc_tab].as_ref()?;
                                let ac_d = ac_decs[spec.ac_tab].as_ref()?;
                                let ssss = sr.decode_huff(dc_d).ok()?;
                                if ssss > 15 {
                                    return None;
                                }
                                let amp = sr.read_bits(ssss).ok()?;
                                last_dc[spec.comp_idx] = last_dc[spec.comp_idx]
                                    .checked_add(extend_jpeg_diff(amp, ssss))?;
                                blk[0] = (last_dc[spec.comp_idx].wrapping_shl(st.al as u32)) as i16;

                                let mut k = 1usize;
                                while k <= 63 {
                                    let rs = sr.decode_huff(ac_d).ok()?;
                                    if rs == 0x00 {
                                        break;
                                    }
                                    let run = (rs >> 4) as usize;
                                    let sz = rs & 0x0F;
                                    k += run;
                                    if k > 63 {
                                        return None;
                                    }
                                    if sz > 0 {
                                        let a = sr.read_bits(sz).ok()?;
                                        blk[k] = (extend_jpeg_diff(a, sz) << st.al) as i16;
                                    } else if rs != 0xF0 {
                                        return None;
                                    }
                                    k += 1;
                                }
                            } else if st.ss == 0 && st.se == 0 && st.ah == 0 {
                                let dc_d = dc_decs[spec.dc_tab].as_ref()?;
                                let ssss = sr.decode_huff(dc_d).ok()?;
                                if ssss > 15 {
                                    return None;
                                }
                                let amp = sr.read_bits(ssss).ok()?;
                                last_dc[spec.comp_idx] = last_dc[spec.comp_idx]
                                    .checked_add(extend_jpeg_diff(amp, ssss))?;
                                blk[0] = (last_dc[spec.comp_idx].wrapping_shl(st.al as u32)) as i16;
                            } else if st.ss == 0 && st.se == 0 && st.ah > 0 {
                                let bit = sr.read_bits(1).ok()? as i16;
                                blk[0] |= bit << st.al;
                            } else {
                                return None;
                            }
                        }
                    }
                }
            } else {
                let spec = &st.scan_comps[0];
                let sc = &st.sof_comps[spec.comp_idx];
                let grid = &mut grids[spec.comp_idx];
                let by = unit / sc.vis_bw;
                let bx = unit % sc.vis_bw;
                let blk = &mut grid[(by * sc.padded_bw + bx) * 64..(by * sc.padded_bw + bx + 1) * 64];

                if st.ss == 0 && st.se == 63 && st.ah == 0 {
                    let dc_d = dc_decs[spec.dc_tab].as_ref()?;
                    let ac_d = ac_decs[spec.ac_tab].as_ref()?;
                    let ssss = sr.decode_huff(dc_d).ok()?;
                    if ssss > 15 {
                        return None;
                    }
                    let amp = sr.read_bits(ssss).ok()?;
                    last_dc[spec.comp_idx] = last_dc[spec.comp_idx]
                        .checked_add(extend_jpeg_diff(amp, ssss))?;
                    blk[0] = (last_dc[spec.comp_idx].wrapping_shl(st.al as u32)) as i16;

                    let mut k = 1usize;
                    while k <= 63 {
                        let rs = sr.decode_huff(ac_d).ok()?;
                        if rs == 0x00 {
                            break;
                        }
                        let run = (rs >> 4) as usize;
                        let sz = rs & 0x0F;
                        k += run;
                        if k > 63 {
                            return None;
                        }
                        if sz > 0 {
                            let a = sr.read_bits(sz).ok()?;
                            blk[k] = (extend_jpeg_diff(a, sz) << st.al) as i16;
                        } else if rs != 0xF0 {
                            return None;
                        }
                        k += 1;
                    }
                } else if st.ss == 0 && st.se == 0 && st.ah == 0 {
                    let dc_d = dc_decs[spec.dc_tab].as_ref()?;
                    let ssss = sr.decode_huff(dc_d).ok()?;
                    if ssss > 15 {
                        return None;
                    }
                    let amp = sr.read_bits(ssss).ok()?;
                    last_dc[spec.comp_idx] = last_dc[spec.comp_idx]
                        .checked_add(extend_jpeg_diff(amp, ssss))?;
                    blk[0] = (last_dc[spec.comp_idx].wrapping_shl(st.al as u32)) as i16;
                } else if st.ss == 0 && st.se == 0 && st.ah > 0 {
                    let bit = sr.read_bits(1).ok()? as i16;
                    blk[0] |= bit << st.al;
                } else if st.ss >= 1 && st.ah == 0 {
                    // Progressive AC First (`Ss..=Se, Ah == 0`)
                    let ac_d = ac_decs[spec.ac_tab].as_ref()?;
                    if eob_remaining > 0 {
                        eob_remaining -= 1;
                    } else {
                        let mut k = st.ss as usize;
                        let se = st.se as usize;
                        while k <= se {
                            let rs = sr.decode_huff(ac_d).ok()?;
                            let r = (rs >> 4) as usize;
                            let sz = rs & 0x0F;
                            if sz == 0 {
                                if r == 15 {
                                    k += 16;
                                    continue;
                                } else {
                                    // EOBn! If a previous EOB token just ended AND another EOB token starts immediately
                                    // without hitting max_huff_eob_for_table / restart, record the mozjpeg split override!
                                    if let Some(prev_end_u) = active_eob_end_unit.take() {
                                        if active_eob_token_len < max_huff_eob_for_table && active_eob_token_len < 0x7FFF {
                                            eob_overrides.push((prev_end_u, active_eob_token_len));
                                        }
                                    }
                                    let run_blocks = if r == 0 {
                                        1usize
                                    } else {
                                        (1usize << r) + (sr.read_bits(r as u8).ok()? as usize)
                                    };
                                    active_eob_token_len = run_blocks;
                                    active_eob_end_unit =
                                        Some(unit.checked_add(run_blocks)?.checked_sub(1)?);
                                    eob_remaining = run_blocks - 1;
                                    break;
                                }
                            } else {
                                active_eob_end_unit = None;
                                k += r;
                                if k > se {
                                    return None;
                                }
                                let a = sr.read_bits(sz).ok()?;
                                blk[k] = (extend_jpeg_diff(a, sz) << st.al) as i16;
                                k += 1;
                            }
                        }
                    }
                } else {
                    // Progressive AC Refinement (`Ss..=Se, Ah > 0`)
                    let ac_d = ac_decs[spec.ac_tab].as_ref()?;
                    let ss = st.ss as usize;
                    let se = st.se as usize;
                    // Wrapping: at al=15, 1<<15 is i16::MIN and its negation
                    // must not panic under debug overflow checks.
                    let p1 = 1i16.wrapping_shl(st.al as u32);
                    let m1 = p1.wrapping_neg();

                    let mut k = ss;
                    if eob_remaining == 0 {
                        while k <= se {
                            let rs = sr.decode_huff(ac_d).ok()?;
                            let r = (rs >> 4) as usize;
                            let sz = rs & 0x0F;
                            let mut new_val: i16 = 0;
                            if sz == 0 {
                                if r < 15 {
                                    if let Some(prev_end_u) = active_eob_end_unit.take() {
                                        if active_eob_token_len < max_huff_eob_for_table && active_eob_token_len < 0x7FFF {
                                            eob_overrides.push((prev_end_u, active_eob_token_len));
                                        }
                                    }
                                    let run_blocks = if r == 0 {
                                        1usize
                                    } else {
                                        (1usize << r) + (sr.read_bits(r as u8).ok()? as usize)
                                    };
                                    active_eob_token_len = run_blocks;
                                    active_eob_end_unit =
                                        Some(unit.checked_add(run_blocks)?.checked_sub(1)?);
                                    eob_remaining = run_blocks;
                                    break;
                                }
                                // r == 15, sz == 0 -> ZRL (advance past 16 zeros while applying ref bits)
                            } else if sz == 1 {
                                active_eob_end_unit = None;
                                new_val = if sr.read_bits(1).ok()? != 0 { p1 } else { m1 };
                            } else {
                                return None;
                            }

                            let mut zeros_left = r;
                            while k <= se {
                                if blk[k] != 0 {
                                    if sr.read_bits(1).ok()? != 0 && (blk[k] & p1) == 0 {
                                        blk[k] = if blk[k] >= 0 {
                                            blk[k].checked_add(p1)?
                                        } else {
                                            blk[k].checked_add(m1)?
                                        };
                                    }
                                } else {
                                    if zeros_left == 0 {
                                        break;
                                    }
                                    zeros_left -= 1;
                                }
                                k += 1;
                            }
                            if new_val != 0 {
                                if k > se {
                                    return None;
                                }
                                blk[k] = new_val;
                            }
                            k += 1;
                        }
                    }

                    if eob_remaining > 0 {
                        while k <= se {
                            if blk[k] != 0 && sr.read_bits(1).ok()? != 0 && (blk[k] & p1) == 0 {
                                blk[k] = if blk[k] >= 0 {
                                    blk[k].checked_add(p1)?
                                } else {
                                    blk[k].checked_add(m1)?
                                };
                            }
                            k += 1;
                        }
                        eob_remaining -= 1;
                    }
                }
            }
        }

        if eob_remaining != 0 || sr.pos != scan_slice.len() || sr.bit_count > 7 {
            return None;
        }
        let tail_pad_len = sr.bit_count;
        let tail_pad_bits = if tail_pad_len > 0 {
            (sr.bit_buf & ((1u32 << tail_pad_len) - 1)) as u8
        } else {
            0
        };

        write_varint(gap.len() as u64, &mut recipe);
        recipe.extend_from_slice(gap);
        write_varint(rst_pads.len() as u64, &mut recipe);
        for (pb, pl) in rst_pads {
            recipe.push(pb);
            recipe.push(pl);
        }
        write_varint(eob_overrides.len() as u64, &mut recipe);
        let mut prev_u = 0usize;
        for (u_idx, forced_len) in eob_overrides {
            if u_idx < prev_u {
                return None;
            }
            write_varint((u_idx - prev_u) as u64, &mut recipe);
            write_varint(forced_len as u64, &mut recipe);
            prev_u = u_idx;
        }
        recipe.push(tail_pad_bits);
        recipe.push(tail_pad_len);
    }

    write_varint(suffix.len() as u64, &mut recipe);
    recipe.extend_from_slice(suffix);

    let mut components = Vec::with_capacity(grids.len());
    for (c_idx, g) in grids.into_iter().enumerate() {
        let sc = st.sof_comps.get(c_idx)?;
        let mut grid_le = vec![0u8; g.len().checked_mul(2)?];
        for (dst, &v) in grid_le.chunks_exact_mut(2).zip(g.iter()) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        components.push(JpegGridComponent {
            blocks_w: sc.padded_bw as u16,
            blocks_h: sc.padded_bh as u16,
            grid_le,
        });
    }

    let refs: Vec<&[u8]> = components.iter().map(|c| c.grid_le.as_slice()).collect();
    let replayed = replay_jpeg_v2_multiscan(&refs, &recipe, jpeg.len()).ok()?;
    if replayed != jpeg {
        return None;
    }

    Some(PeeledJpegV2Data {
        is_progressive: st.sof_marker == 0xC2 || scans.len() > 1,
        num_scans: scans.len(),
        components,
        recipe,
    })
}

// ---------------------------------------------------------------------------
// Legacy v0.2 10-Stream Baseline Peeler (Preserved for compatibility tests)
// ---------------------------------------------------------------------------

struct MsbBitPacker {
    out: Vec<u8>,
    cur_byte: u8,
    used_bits: u8,
}

impl MsbBitPacker {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            cur_byte: 0,
            used_bits: 0,
        }
    }

    #[inline]
    fn push_bits(&mut self, val: u16, mut nbits: u8) {
        while nbits > 0 {
            let avail = 8 - self.used_bits;
            let take = nbits.min(avail);
            let shift = nbits - take;
            let mask = ((1u32 << take) - 1) as u16;
            let chunk = ((val >> shift) & mask) as u8;
            self.cur_byte |= chunk << (avail - take);
            self.used_bits += take;
            if self.used_bits == 8 {
                self.out.push(self.cur_byte);
                self.cur_byte = 0;
                self.used_bits = 0;
            }
            nbits -= take;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.used_bits > 0 {
            self.out.push(self.cur_byte);
        }
        self.out
    }
}

pub fn peel_jpeg_verified(jpeg: &[u8]) -> Option<PeeledJpegData> {
    if jpeg.len() < 64 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return None;
    }

    let mut i = 2usize;
    let mut saw_sof0 = false;
    let mut scan_start_opt = None;

    while i + 2 <= jpeg.len() {
        if jpeg[i] != 0xFF || jpeg[i + 1] == 0xFF {
            return None;
        }
        let m = jpeg[i + 1];
        i += 2;
        if m == 0xD9 {
            break;
        }
        if m == 0xD8 || m == 0x01 || (0xD0..=0xD7).contains(&m) {
            continue;
        }
        if i + 2 > jpeg.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([jpeg[i], jpeg[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > jpeg.len() {
            return None;
        }
        if m == 0xC0 {
            saw_sof0 = true;
        } else if (0xC1..=0xC3).contains(&m) || (0xC5..=0xCF).contains(&m) {
            return None;
        } else if m == 0xDA {
            scan_start_opt = Some(i + seg_len);
            break;
        }
        i += seg_len;
    }

    if !saw_sof0 {
        return None;
    }
    let scan_start = scan_start_opt?;
    let prefix = &jpeg[..scan_start];
    let hdr = parse_jpeg_prefix(prefix).ok()?;
    if hdr
        .scan_comps
        .iter()
        .any(|spec| spec.dc_tab >= 4 || spec.ac_tab >= 4)
    {
        return None;
    }

    let mut scan_end = scan_start;
    while scan_end + 1 < jpeg.len() {
        if jpeg[scan_end] == 0xFF {
            let nxt = jpeg[scan_end + 1];
            if nxt == 0x00 || (0xD0..=0xD7).contains(&nxt) {
                scan_end += 2;
                continue;
            } else {
                break;
            }
        }
        scan_end += 1;
    }
    if scan_end <= scan_start || scan_end >= jpeg.len() {
        return None;
    }
    let scan_slice = &jpeg[scan_start..scan_end];
    let suffix = &jpeg[scan_end..];

    let mut dc_decs: [Option<JpegHuffDec>; 4] = [None, None, None, None];
    let mut ac_decs: [Option<JpegHuffDec>; 4] = [None, None, None, None];
    for t in 0..4 {
        if let Some(enc) = &hdr.dc_tables[t] {
            dc_decs[t] = Some(JpegHuffDec::from_enc_lens_and_codes(&enc.codes, &enc.lens));
        }
        if let Some(enc) = &hdr.ac_tables[t] {
            ac_decs[t] = Some(JpegHuffDec::from_enc_lens_and_codes(&enc.codes, &enc.lens));
        }
    }

    let total_mcus = hdr.total_mcus_from_dims;
    let blocks_per_mcu = hdr
        .scan_comps
        .iter()
        .try_fold(0usize, |acc, sp| {
            acc.checked_add((sp.h_samp as usize).checked_mul(sp.v_samp as usize)?)
        })?;
    if total_mcus == 0
        || blocks_per_mcu == 0
        || total_mcus
            .checked_mul(blocks_per_mcu)
            .map_or(true, |b| b > scan_slice.len().saturating_mul(8).saturating_add(64))
    {
        return None;
    }
    let mut dc_y = Vec::with_capacity(total_mcus.checked_mul(4)?);
    let mut dc_c = Vec::with_capacity(total_mcus.checked_mul(2)?);
    let mut ac_bands: [Vec<u8>; 6] = std::array::from_fn(|_| Vec::with_capacity(scan_slice.len() / 8));
    let mut sign_packer = MsbBitPacker::with_capacity(scan_slice.len() / 6);
    let mut mag_packer = MsbBitPacker::with_capacity(scan_slice.len() / 3);
    let mut rst_pads: Vec<(u8, u8)> = Vec::new();

    let mut sr = JpegScanReader::new(scan_slice);
    let mut rst_idx = 0usize;

    for mcu in 0..total_mcus {
        if hdr.restart_interval > 0 && mcu > 0 && (mcu % hdr.restart_interval) == 0 {
            let pad = sr.consume_restart_marker(rst_idx).ok()?;
            rst_pads.push(pad);
            rst_idx += 1;
        }

        for spec in &hdr.scan_comps {
            let dc_dec = dc_decs[spec.dc_tab].as_ref()?;
            let ac_dec = ac_decs[spec.ac_tab].as_ref()?;
            let blocks = (spec.h_samp as usize) * (spec.v_samp as usize);

            for _ in 0..blocks {
                let ssss = sr.decode_huff(dc_dec).ok()?;
                if ssss > 15 {
                    return None;
                }
                if !spec.is_chroma {
                    dc_y.push(ssss);
                } else {
                    dc_c.push(ssss);
                }
                if ssss > 0 {
                    let amp = sr.read_bits(ssss).ok()?;
                    sign_packer.push_bits((amp >> (ssss - 1)) & 1, 1);
                    if ssss > 1 {
                        mag_packer.push_bits(amp & ((1u16 << (ssss - 1)) - 1), ssss - 1);
                    }
                }

                let mut k = 1usize;
                while k <= 63 {
                    let rs = sr.decode_huff(ac_dec).ok()?;
                    ac_bands[ac_band_index(spec.is_chroma, k)].push(rs);
                    if rs == 0x00 {
                        break;
                    }
                    let run = (rs >> 4) as usize;
                    let sz = rs & 0x0F;
                    if sz > 0 {
                        let amp = sr.read_bits(sz).ok()?;
                        sign_packer.push_bits((amp >> (sz - 1)) & 1, 1);
                        if sz > 1 {
                            mag_packer.push_bits(amp & ((1u16 << (sz - 1)) - 1), sz - 1);
                        }
                    } else if rs != 0xF0 {
                        return None;
                    }
                    k += run + 1;
                }
                if k > 64 {
                    return None;
                }
            }
        }
    }

    if sr.pos != scan_slice.len() || sr.bit_count > 7 {
        return None;
    }
    let tail_pad_len = sr.bit_count;
    let tail_pad_bits = if tail_pad_len > 0 {
        (sr.bit_buf & ((1u32 << tail_pad_len) - 1)) as u8
    } else {
        0
    };

    let sign_bits = sign_packer.finish();
    let mag_bits = mag_packer.finish();

    let mut recipe = Vec::with_capacity(prefix.len() + suffix.len() + 32);
    recipe.push(5);
    write_varint(prefix.len() as u64, &mut recipe);
    recipe.extend_from_slice(prefix);
    write_varint(suffix.len() as u64, &mut recipe);
    recipe.extend_from_slice(suffix);
    write_varint(total_mcus as u64, &mut recipe);
    write_varint(rst_pads.len() as u64, &mut recipe);
    for (pb, pl) in rst_pads {
        recipe.push(pb);
        recipe.push(pl);
    }
    recipe.push(tail_pad_bits);
    recipe.push(tail_pad_len);

    let [b0, b1, b2, b3, b4, b5] = ac_bands;
    let streams = [dc_y, dc_c, b0, b1, b2, b3, b4, b5, sign_bits, mag_bits];
    let refs: [&[u8]; 10] = std::array::from_fn(|idx| streams[idx].as_slice());

    let replayed = replay_jpeg_10streams(&refs, &recipe, jpeg.len()).ok()?;
    if replayed != jpeg {
        return None;
    }

    Some(PeeledJpegData { streams, recipe })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(marker: u8, data: &[u8]) -> Vec<u8> {
        let mut out = vec![0xFF, marker];
        out.extend_from_slice(&((data.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(data);
        out
    }

    fn dht(tc_th: u8, counts: &[u8; 16], syms: &[u8]) -> Vec<u8> {
        let mut data = vec![tc_th];
        data.extend_from_slice(counts);
        data.extend_from_slice(syms);
        segment(0xC4, &data)
    }

    /// Minimal 8x8 single-component baseline JPEG: one block, DC diff 0, EOB.
    fn minimal_jpeg() -> Vec<u8> {
        jpeg_with_dc(&[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[0x00], 0x0F)
    }

    fn jpeg_with_dc(counts: &[u8; 16], syms: &[u8], scan_byte: u8) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        // SOF0: precision 8, 8x8, one component (id 1, sampling 1x1, quant 0).
        out.extend_from_slice(&segment(0xC0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]));
        out.extend_from_slice(&dht(0x00, counts, syms));
        // AC table 0: a single length-2 code for EOB (0x00).
        out.extend_from_slice(&dht(
            0x10,
            &[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            &[0x00],
        ));
        // SOS: one component, DC/AC table 0, Ss=0, Se=63, Ah/Al=0.
        out.extend_from_slice(&segment(0xDA, &[1, 1, 0x00, 0, 63, 0]));
        out.push(scan_byte);
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    #[test]
    fn minimal_baseline_roundtrips_through_both_peelers() {
        let jpg = minimal_jpeg();
        let v2 = peel_jpeg_v2_verified(&jpg).expect("baseline JPEG peels");
        assert!(!v2.is_progressive);
        assert_eq!(v2.components.len(), 1);
        assert_eq!(v2.components[0].grid_le.len(), 128);
        assert!(v2.components[0].grid_le.iter().all(|&b| b == 0));
        let legacy = peel_jpeg_verified(&jpg).expect("legacy peeler accepts SOF0");
        assert_eq!(legacy.streams[0], vec![0u8]); // DC category 0
        assert_eq!(legacy.streams[2], vec![0u8]); // EOB in luma band 0
    }

    #[test]
    fn truncations_and_corruptions_never_panic() {
        let jpg = minimal_jpeg();
        for cut in 0..jpg.len() {
            let _ = peel_jpeg_v2_verified(&jpg[..cut]);
            let _ = peel_jpeg_verified(&jpg[..cut]);
        }
        for pos in 0..jpg.len() {
            let mut bad = jpg.clone();
            bad[pos] ^= 0xFF;
            let _ = peel_jpeg_v2_verified(&bad);
            let _ = peel_jpeg_verified(&bad);
        }
        assert!(peel_jpeg_v2_verified(&[]).is_none());
        assert!(peel_jpeg_verified(&[0xFF, 0xD8]).is_none());
    }

    #[test]
    fn sparse_dht_code_below_minimum_is_rejected_not_panicked() {
        // Non-canonical table built straight into the decoder: len-2 code 10
        // and len-3 code 010. Bits 001... arrive at lengths 2 and 3 with a
        // code at or below max_code but below min_code; the slow path must
        // keep reading and fail at EOF instead of computing a negative
        // (code - min_code) table offset (regression test).
        let mut codes = [0u16; 256];
        let mut lens = [0u8; 256];
        codes[5] = 0b10;
        lens[5] = 2;
        codes[6] = 0b010;
        lens[6] = 3;
        let dec = JpegHuffDec::from_enc_lens_and_codes(&codes, &lens);
        let mut sr = JpegScanReader::new(&[0x20, 0x00]);
        assert!(sr.decode_huff(&dec).is_err());

        // The same shape through a full file: a DHT with a length gap and a
        // scan heading into the gap is a graceful peel failure.
        let mut counts = [0u8; 16];
        counts[1] = 1; // one code of length 2
        counts[3] = 2; // two codes of length 4
        let jpg = jpeg_with_dc(&counts, &[0x00, 0x01, 0x02], 0x4F);
        assert!(peel_jpeg_v2_verified(&jpg).is_none());
        assert!(peel_jpeg_verified(&jpg).is_none());
    }

    #[test]
    fn oversized_code_lengths_degrade_to_rejection() {
        // Hand-built decoder inputs unreachable through the vm parser, but the
        // constructor itself must stay total on arbitrary lens/codes arrays.
        let mut codes = [0u16; 256];
        let mut lens = [0u8; 256];
        codes[0] = 1;
        lens[0] = 200;
        codes[1] = 0x1FF;
        lens[1] = 9; // code does not fit in 9 bits: no fast-table seeding
        let dec = JpegHuffDec::from_enc_lens_and_codes(&codes, &lens);
        assert!(dec.fast9.iter().all(|&(_, bits)| bits == 0));
    }
}
