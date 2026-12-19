#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use prism_isa::{read_varint, IsaError};

#[derive(Clone)]
pub struct JpegHuffEncTable {
    pub codes: [u16; 256],
    pub lens: [u8; 256],
}

impl Default for JpegHuffEncTable {
    fn default() -> Self {
        Self {
            codes: [0u16; 256],
            lens: [0u8; 256],
        }
    }
}

#[derive(Clone, Copy)]
pub struct JpegCompSpec {
    pub id: u8,
    pub comp_idx: usize,
    pub h_samp: u8,
    pub v_samp: u8,
    pub dc_tab: usize,
    pub ac_tab: usize,
    pub is_chroma: bool,
}

#[derive(Clone, Copy)]
pub struct JpegSofComp {
    pub id: u8,
    pub h_samp: u8,
    pub v_samp: u8,
    pub padded_bw: usize,
    pub padded_bh: usize,
    pub vis_bw: usize,
    pub vis_bh: usize,
}

pub struct RunningJpegState {
    pub sof_marker: u8,
    pub width: usize,
    pub height: usize,
    pub max_h: usize,
    pub max_v: usize,
    pub mcus_x: usize,
    pub mcus_y: usize,
    pub sof_comps: Vec<JpegSofComp>,
    pub restart_interval: usize,
    pub dc_tables: [Option<JpegHuffEncTable>; 4],
    pub ac_tables: [Option<JpegHuffEncTable>; 4],
    pub scan_comps: Vec<JpegCompSpec>,
    pub ss: u8,
    pub se: u8,
    pub ah: u8,
    pub al: u8,
}

impl Default for RunningJpegState {
    fn default() -> Self {
        Self::new()
    }
}

impl RunningJpegState {
    pub fn new() -> Self {
        Self {
            sof_marker: 0,
            width: 0,
            height: 0,
            max_h: 1,
            max_v: 1,
            mcus_x: 0,
            mcus_y: 0,
            sof_comps: Vec::new(),
            restart_interval: 0,
            dc_tables: [None, None, None, None],
            ac_tables: [None, None, None, None],
            scan_comps: Vec::new(),
            ss: 0,
            se: 63,
            ah: 0,
            al: 0,
        }
    }

    /// Feed a verbatim marker gap slice (ending right after an `SOS` segment) to update DHT/DRI/SOF/SOS state.
    pub fn ingest_marker_gap(&mut self, gap: &[u8]) -> Result<(), IsaError> {
        let mut i = 0usize;
        if gap.len() >= 2 && gap[0] == 0xFF && gap[1] == 0xD8 {
            i = 2;
        }
        let mut saw_sos = false;
        while i < gap.len() {
            if gap[i] != 0xFF {
                return Err(IsaError::CorruptStream("expected JPEG marker 0xFF"));
            }
            while i < gap.len() && gap[i] == 0xFF {
                i += 1;
            }
            if i >= gap.len() {
                break;
            }
            let marker = gap[i];
            i += 1;
            if marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
                continue;
            }
            if i + 2 > gap.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let seg_len = u16::from_be_bytes([gap[i], gap[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > gap.len() {
                return Err(IsaError::CorruptStream("invalid JPEG segment length"));
            }
            let seg = &gap[i + 2..i + seg_len];
            i += seg_len;

            match marker {
                0xC0..=0xC2 => {
                    if seg.len() < 6 || seg[0] != 8 {
                        return Err(IsaError::CorruptStream("only 8-bit SOF0/SOF1/SOF2 supported"));
                    }
                    self.sof_marker = marker;
                    self.height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                    self.width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                    let ncomp = seg[5] as usize;
                    if self.width == 0 || self.height == 0 || ncomp == 0 || ncomp > 4 || seg.len() != 6 + ncomp * 3 {
                        return Err(IsaError::CorruptStream("invalid SOF components"));
                    }
                    let mut raw_c = Vec::with_capacity(ncomp);
                    self.max_h = 1;
                    self.max_v = 1;
                    for c in 0..ncomp {
                        let cid = seg[6 + c * 3];
                        let hv = seg[6 + c * 3 + 1];
                        let h = (hv >> 4) as usize;
                        let v = (hv & 0x0F) as usize;
                        if h == 0 || v == 0 || h > 4 || v > 4 {
                            return Err(IsaError::CorruptStream("invalid JPEG sampling factor"));
                        }
                        self.max_h = self.max_h.max(h);
                        self.max_v = self.max_v.max(v);
                        raw_c.push((cid, h as u8, v as u8));
                    }
                    let mcu_w = self.max_h * 8;
                    let mcu_h = self.max_v * 8;
                    self.mcus_x = (self.width + mcu_w - 1) / mcu_w;
                    self.mcus_y = (self.height + mcu_h - 1) / mcu_h;
                    self.sof_comps.clear();
                    for (cid, hs, vs) in raw_c {
                        let h = hs as usize;
                        let v = vs as usize;
                        let vis_px_w = (self.width * h + self.max_h - 1) / self.max_h;
                        let vis_px_h = (self.height * v + self.max_v - 1) / self.max_v;
                        self.sof_comps.push(JpegSofComp {
                            id: cid,
                            h_samp: hs,
                            v_samp: vs,
                            padded_bw: self.mcus_x * h,
                            padded_bh: self.mcus_y * v,
                            vis_bw: (vis_px_w + 7) / 8,
                            vis_bh: (vis_px_h + 7) / 8,
                        });
                    }
                }
                0xC4 => {
                    let mut p = 0usize;
                    while p < seg.len() {
                        if p + 17 > seg.len() {
                            return Err(IsaError::CorruptStream("truncated DHT"));
                        }
                        let tc_th = seg[p];
                        let tc = (tc_th >> 4) & 0x0F;
                        let th = (tc_th & 0x0F) as usize;
                        if tc > 1 || th >= 4 {
                            return Err(IsaError::CorruptStream("invalid DHT class/id"));
                        }
                        let counts = &seg[p + 1..p + 17];
                        p += 17;
                        let total_syms: usize = counts.iter().map(|&x| x as usize).sum();
                        if total_syms > 256 || p + total_syms > seg.len() {
                            return Err(IsaError::CorruptStream("DHT symbols overrun"));
                        }
                        let syms = &seg[p..p + total_syms];
                        p += total_syms;

                        let mut tab = JpegHuffEncTable::default();
                        let mut code: u32 = 0;
                        let mut s_idx = 0usize;
                        for bits in 1..=16u8 {
                            let cnt = counts[(bits - 1) as usize] as usize;
                            for _ in 0..cnt {
                                let sym = syms[s_idx] as usize;
                                if tab.lens[sym] != 0 {
                                    return Err(IsaError::CorruptStream("duplicate symbol in DHT"));
                                }
                                tab.codes[sym] = code as u16;
                                tab.lens[sym] = bits;
                                s_idx += 1;
                                code += 1;
                            }
                            code <<= 1;
                        }
                        if tc == 0 {
                            self.dc_tables[th] = Some(tab);
                        } else {
                            self.ac_tables[th] = Some(tab);
                        }
                    }
                }
                0xDD => {
                    if seg.len() != 2 {
                        return Err(IsaError::CorruptStream("invalid DRI"));
                    }
                    self.restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
                0xDA => {
                    if seg.is_empty() || self.sof_comps.is_empty() {
                        return Err(IsaError::CorruptStream("SOS before SOF"));
                    }
                    let ns = seg[0] as usize;
                    if ns == 0 || ns > 4 || seg.len() != 1 + ns * 2 + 3 {
                        return Err(IsaError::CorruptStream("invalid SOS length"));
                    }
                    self.ss = seg[1 + ns * 2];
                    self.se = seg[1 + ns * 2 + 1];
                    let ahal = seg[1 + ns * 2 + 2];
                    self.ah = ahal >> 4;
                    self.al = ahal & 0x0F;
                    if self.ss > 63 || self.se > 63 || self.ss > self.se {
                        return Err(IsaError::CorruptStream("invalid SOS spectral bounds"));
                    }
                    if self.ss > 0 && ns != 1 {
                        return Err(IsaError::CorruptStream("AC progressive scan must have ns == 1"));
                    }

                    self.scan_comps.clear();
                    for idx in 0..ns {
                        let cid = seg[1 + idx * 2];
                        let td_ta = seg[1 + idx * 2 + 1];
                        let td = ((td_ta >> 4) & 0x0F) as usize;
                        let ta = (td_ta & 0x0F) as usize;
                        if td >= 4 || ta >= 4 {
                            return Err(IsaError::CorruptStream("SOS table index >= 4"));
                        }
                        if self.ss == 0 && self.ah == 0 && self.dc_tables[td].is_none() {
                            return Err(IsaError::CorruptStream("SOS missing DC DHT"));
                        }
                        if self.se > 0 && self.ac_tables[ta].is_none() {
                            return Err(IsaError::CorruptStream("SOS missing AC DHT"));
                        }
                        let (comp_idx, sc) = self
                            .sof_comps
                            .iter()
                            .enumerate()
                            .find(|(_, c)| c.id == cid)
                            .ok_or(IsaError::CorruptStream("SOS component missing in SOF"))?;
                        self.scan_comps.push(JpegCompSpec {
                            id: cid,
                            comp_idx,
                            h_samp: sc.h_samp,
                            v_samp: sc.v_samp,
                            dc_tab: td,
                            ac_tab: ta,
                            is_chroma: comp_idx > 0,
                        });
                    }
                    saw_sos = true;
                }
                0xC3 | 0xC5..=0xCF => {
                    return Err(IsaError::CorruptStream("unsupported arithmetic/lossless JPEG SOF"));
                }
                _ => {}
            }
        }
        if !saw_sos {
            return Err(IsaError::CorruptStream("marker gap did not end with SOS"));
        }
        Ok(())
    }
}

// Legacy v0.2 `parse_jpeg_prefix` wrapper kept 100% intact for `FileFormula::PeeledJpeg` (tag 5)
pub struct ParsedJpegHeader {
    pub restart_interval: usize,
    pub scan_comps: Vec<JpegCompSpec>,
    pub dc_tables: [Option<JpegHuffEncTable>; 4],
    pub ac_tables: [Option<JpegHuffEncTable>; 4],
    pub total_mcus_from_dims: usize,
}

pub fn parse_jpeg_prefix(prefix: &[u8]) -> Result<ParsedJpegHeader, IsaError> {
    let mut st = RunningJpegState::new();
    st.ingest_marker_gap(prefix)?;
    if st.sof_marker != 0xC0 || st.scan_comps.len() != st.sof_comps.len() || st.ss != 0 || st.se != 63 || st.ah != 0 || st.al != 0 {
        return Err(IsaError::CorruptStream("not single-scan SOF0"));
    }
    Ok(ParsedJpegHeader {
        restart_interval: st.restart_interval,
        scan_comps: st.scan_comps,
        dc_tables: st.dc_tables,
        ac_tables: st.ac_tables,
        total_mcus_from_dims: st.mcus_x * st.mcus_y,
    })
}

#[inline]
pub fn jpeg_diff_category_and_bits(val: i32) -> (u8, u16) {
    if val == 0 {
        (0, 0)
    } else if val > 0 {
        let u = val as u32;
        let sz = (32 - u.leading_zeros()) as u8;
        (sz, u as u16)
    } else {
        let u = (-val) as u32;
        let sz = (32 - u.leading_zeros()) as u8;
        let mask = (1u32 << sz) - 1;
        (sz, ((!u) & mask) as u16)
    }
}

pub struct JpegScanWriter {
    out: Vec<u8>,
    bit_buf: u64,
    bit_count: u8,
}

#[inline]
fn has_ff_u32(w: u32) -> bool {
    let inv = !w;
    (inv.wrapping_sub(0x0101_0101) & !inv & 0x8080_8080) != 0
}

impl JpegScanWriter {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap.min(4 * 1024 * 1024)),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn flush_bytes(&mut self) {
        while self.bit_count >= 8 {
            let shift = self.bit_count - 8;
            let byte = ((self.bit_buf >> shift) & 0xFF) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
            self.bit_count -= 8;
        }
    }

    #[inline]
    pub fn write_bits_msb(&mut self, val: u16, nbits: u8) {
        self.write_bits_msb32(val as u32, nbits);
    }

    #[inline]
    pub fn write_bits_msb32(&mut self, val: u32, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let mask = if nbits >= 32 { 0xFFFF_FFFFu64 } else { (1u64 << nbits) - 1 };
        self.bit_buf = (self.bit_buf << nbits) | ((val as u64) & mask);
        self.bit_count += nbits;
        if self.bit_count >= 32 {
            let shift = self.bit_count - 32;
            let w = (self.bit_buf >> shift) as u32;
            if !has_ff_u32(w) {
                self.out.extend_from_slice(&w.to_be_bytes());
            } else {
                for byte in w.to_be_bytes() {
                    self.out.push(byte);
                    if byte == 0xFF {
                        self.out.push(0x00);
                    }
                }
            }
            self.bit_count -= 32;
        }
    }

    /// Write a run of single refinement bits, packed 16 at a time.
    #[inline]
    pub fn write_ref_bits(&mut self, bits: &[u8]) {
        let mut acc: u32 = 0;
        let mut n: u8 = 0;
        for &b in bits {
            acc = (acc << 1) | (b as u32 & 1);
            n += 1;
            if n == 16 {
                self.write_bits_msb(acc as u16, 16);
                acc = 0;
                n = 0;
            }
        }
        if n > 0 {
            self.write_bits_msb(acc as u16, n);
        }
    }

    #[inline]
    pub fn emit_huff(&mut self, tab: &JpegHuffEncTable, sym: u8) -> Result<(), IsaError> {
        let l = tab.lens[sym as usize];
        if l == 0 {
            return Err(IsaError::CorruptStream("missing JPEG Huffman code"));
        }
        self.write_bits_msb(tab.codes[sym as usize], l);
        Ok(())
    }

    /// Emit a Huffman code immediately followed by its `extra_bits`-wide
    /// payload in a single writer call; bit-identical to the two-call form.
    #[inline]
    pub fn emit_huff_extra(
        &mut self,
        tab: &JpegHuffEncTable,
        sym: u8,
        extra_val: u32,
        extra_bits: u8,
    ) -> Result<(), IsaError> {
        let l = tab.lens[sym as usize];
        if l == 0 {
            return Err(IsaError::CorruptStream("missing JPEG Huffman code"));
        }
        if extra_bits == 0 {
            self.write_bits_msb(tab.codes[sym as usize], l);
        } else {
            let combined = ((tab.codes[sym as usize] as u32) << extra_bits) | (extra_val & ((1u32 << extra_bits) - 1));
            self.write_bits_msb32(combined, l + extra_bits);
        }
        Ok(())
    }

    pub fn flush_restart_marker(&mut self, pad_bits: u8, pad_len: u8, rst_idx: usize) {
        if pad_len > 0 {
            self.write_bits_msb(pad_bits as u16, pad_len);
        }
        self.flush_bytes();
        self.out.push(0xFF);
        self.out.push(0xD0 + ((rst_idx & 7) as u8));
    }

    pub fn finish(mut self, tail_pad_bits: u8, tail_pad_len: u8) -> Vec<u8> {
        if tail_pad_len > 0 {
            self.write_bits_msb(tail_pad_bits as u16, tail_pad_len);
        }
        self.flush_bytes();
        self.out
    }
}

#[inline]
fn emit_eob_run(
    writer: &mut JpegScanWriter,
    ac_tab: &JpegHuffEncTable,
    eob_run: usize,
    ref_bits: &[u8],
) -> Result<(), IsaError> {
    if eob_run == 0 {
        return Ok(());
    }
    let log2 = (usize::BITS - 1 - eob_run.leading_zeros()) as u8;
    let sym = log2 << 4;
    if log2 > 0 {
        let extra = (eob_run - (1usize << log2)) as u32;
        writer.emit_huff_extra(ac_tab, sym, extra, log2)?;
    } else {
        writer.emit_huff(ac_tab, sym)?;
    }
    writer.write_ref_bits(ref_bits);
    Ok(())
}

/// Reconstruct ANY 8-bit Baseline (`SOF0`), Extended (`SOF1`), or Multi-Scan Progressive (`SOF2`)
/// JPEG bit-for-bit from its canonical 2D `i16` component grids (`comp_grids[0..ncomp]`) and
/// compact scan-marker/override `recipe` (`magic = 6`).
pub fn replay_jpeg_v2_multiscan(
    comp_grids: &[&[u8]],
    recipe: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let mut cur = 0usize;
    if recipe.is_empty() || recipe[0] != 6 {
        return Err(IsaError::CorruptStream("invalid JPEG v2 recipe magic"));
    }
    cur += 1;

    let num_scans = read_varint(recipe, &mut cur)? as usize;
    if num_scans == 0 || num_scans > 64 {
        return Err(IsaError::CorruptStream("invalid JPEG v2 scan count"));
    }

    let mut st = RunningJpegState::new();
    let mut parsed_grids: Vec<Vec<i16>> = Vec::new();
    let mut out = Vec::with_capacity(expected_len.min(4 * 1024 * 1024));

    for _scan_idx in 0..num_scans {
        let gap_len = usize::try_from(read_varint(recipe, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("JPEG v2 gap_len overflow"))?;
        let gap_end = cur.checked_add(gap_len).ok_or(IsaError::UnexpectedEof)?;
        if gap_end > recipe.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let gap = &recipe[cur..gap_end];
        cur = gap_end;
        st.ingest_marker_gap(gap)?;
        out.extend_from_slice(gap);

        if parsed_grids.is_empty() {
            if comp_grids.len() != st.sof_comps.len() {
                return Err(IsaError::CorruptStream("JPEG v2 component count mismatch"));
            }
            for (c_idx, sc) in st.sof_comps.iter().enumerate() {
                let raw = comp_grids[c_idx];
                let expected_blocks = sc
                    .padded_bw
                    .checked_mul(sc.padded_bh)
                    .ok_or(IsaError::CorruptStream("JPEG v2 component grid overflow"))?;
                let expected_bytes = expected_blocks
                    .checked_mul(128)
                    .ok_or(IsaError::CorruptStream("JPEG v2 component grid overflow"))?;
                if raw.len() != expected_bytes {
                    return Err(IsaError::CorruptStream("JPEG v2 component grid byte length mismatch"));
                }
                let mut g = vec![0i16; expected_blocks * 64];
                for (slot, pair) in g.iter_mut().zip(raw.chunks_exact(2)) {
                    *slot = i16::from_le_bytes([pair[0], pair[1]]);
                }
                parsed_grids.push(g);
            }
        }

        let rst_count = usize::try_from(read_varint(recipe, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("JPEG v2 rst_count overflow"))?;
        let rst_bytes = rst_count
            .checked_mul(2)
            .ok_or(IsaError::CorruptStream("JPEG v2 rst_count overflow"))?;
        let rst_end = cur.checked_add(rst_bytes).ok_or(IsaError::UnexpectedEof)?;
        if rst_end > recipe.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let rst_pads = &recipe[cur..rst_end];
        cur = rst_end;

        // Optional non-greedy EOB-run split overrides `(unit_idx: u32, forced_run: u16)` for mozjpeg parity
        let ov_count = usize::try_from(read_varint(recipe, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("JPEG v2 ov_count overflow"))?;
        if ov_count > recipe.len().saturating_sub(cur) {
            return Err(IsaError::UnexpectedEof);
        }
        let mut overrides: Vec<(usize, usize)> = Vec::with_capacity(ov_count.min(4096));
        let mut prev_u = 0usize;
        for _ in 0..ov_count {
            let du = usize::try_from(read_varint(recipe, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("JPEG v2 override delta overflow"))?;
            let forced = usize::try_from(read_varint(recipe, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("JPEG v2 override run overflow"))?;
            prev_u = prev_u
                .checked_add(du)
                .ok_or(IsaError::CorruptStream("JPEG v2 override index overflow"))?;
            overrides.push((prev_u, forced));
        }
        let mut ov_ptr = 0usize;

        if cur.checked_add(2).map_or(true, |e| e > recipe.len()) {
            return Err(IsaError::UnexpectedEof);
        }
        let tail_pad_bits = recipe[cur];
        let tail_pad_len = recipe[cur + 1];
        cur += 2;

        let mut writer = JpegScanWriter::with_capacity(expected_len / num_scans + 256);
        let mut rst_idx = 0usize;
        let mut last_dc = [0i32; 4];

        // Tables cannot change within a scan (ingest happens only between
        // scans), so resolve per-component table refs once per scan instead
        // of re-indexing/unwrapping them per block.
        let mut dc_scan_tabs: [Option<&JpegHuffEncTable>; 4] = [None; 4];
        let mut ac_scan_tabs: [Option<&JpegHuffEncTable>; 4] = [None; 4];
        for (i, spec) in st.scan_comps.iter().enumerate() {
            dc_scan_tabs[i] = st.dc_tables[spec.dc_tab].as_ref();
            ac_scan_tabs[i] = st.ac_tables[spec.ac_tab].as_ref();
        }

        let ns = st.scan_comps.len();
        let total_units = if ns > 1 {
            st.mcus_x * st.mcus_y
        } else {
            let sc = &st.sof_comps[st.scan_comps[0].comp_idx];
            sc.vis_bw * sc.vis_bh
        };

        let mut eob_run = 0usize;
        let mut eob_ref_bits: Vec<u8> = Vec::new();
        let max_huff_eob_for_table = if st.se > 0 {
            let ac_t = ac_scan_tabs[0].unwrap();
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

        let mut mx = 0usize;
        let mut my = 0usize;
        let mut bx = 0usize;
        let mut by = 0usize;

        for unit in 0..total_units {
            if st.restart_interval > 0 && unit > 0 && (unit % st.restart_interval) == 0 {
                if eob_run > 0 {
                    let ac_t = ac_scan_tabs[0].unwrap();
                    emit_eob_run(&mut writer, ac_t, eob_run, &eob_ref_bits)?;
                    eob_run = 0;
                    eob_ref_bits.clear();
                }
                if rst_idx >= rst_count {
                    return Err(IsaError::CorruptStream("JPEG v2 restart pad underrun"));
                }
                writer.flush_restart_marker(rst_pads[rst_idx * 2], rst_pads[rst_idx * 2 + 1], rst_idx);
                rst_idx += 1;
                last_dc = [0; 4];
            }

            if ns > 1 {
                for (spec_idx, spec) in st.scan_comps.iter().enumerate() {
                    let sc = &st.sof_comps[spec.comp_idx];
                    let grid = &parsed_grids[spec.comp_idx];
                    for vy in 0..(spec.v_samp as usize) {
                        for hx in 0..(spec.h_samp as usize) {
                            let c_by = my * (spec.v_samp as usize) + vy;
                            let c_bx = mx * (spec.h_samp as usize) + hx;
                            let blk = &grid[(c_by * sc.padded_bw + c_bx) * 64..(c_by * sc.padded_bw + c_bx + 1) * 64];

                            if st.ss == 0 && st.se == 63 && st.ah == 0 {
                                // Full Sequential Block (SOF0 / SOF1)
                                let dc_t = dc_scan_tabs[spec_idx].unwrap();
                                let ac_t = ac_scan_tabs[spec_idx].unwrap();
                                let dc_val = (blk[0] as i32) >> st.al;
                                let diff = dc_val - last_dc[spec.comp_idx];
                                last_dc[spec.comp_idx] = dc_val;
                                let (ssss, dbits) = jpeg_diff_category_and_bits(diff);
                                writer.emit_huff_extra(dc_t, ssss, dbits as u32, ssss)?;
                                let mut zrun = 0usize;
                                for k in 1..=63usize {
                                    let v = (blk[k] as i32) >> st.al;
                                    if v == 0 {
                                        zrun += 1;
                                    } else {
                                        while zrun >= 16 {
                                            writer.emit_huff(ac_t, 0xF0)?;
                                            zrun -= 16;
                                        }
                                        let (sz, abits) = jpeg_diff_category_and_bits(v);
                                        writer.emit_huff_extra(ac_t, ((zrun as u8) << 4) | sz, abits as u32, sz)?;
                                        zrun = 0;
                                    }
                                }
                                if zrun > 0 {
                                    writer.emit_huff(ac_t, 0x00)?;
                                }
                            } else if st.ss == 0 && st.se == 0 && st.ah == 0 {
                                // Interleaved Progressive DC First
                                let dc_t = dc_scan_tabs[spec_idx].unwrap();
                                let dc_val = (blk[0] as i32) >> st.al;
                                let diff = dc_val - last_dc[spec.comp_idx];
                                last_dc[spec.comp_idx] = dc_val;
                                let (ssss, dbits) = jpeg_diff_category_and_bits(diff);
                                writer.emit_huff_extra(dc_t, ssss, dbits as u32, ssss)?;
                            } else if st.ss == 0 && st.se == 0 && st.ah > 0 {
                                // Interleaved Progressive DC Refinement
                                let bit = (((blk[0] as i32) >> st.al) & 1) as u16;
                                writer.write_bits_msb(bit, 1);
                            } else {
                                return Err(IsaError::CorruptStream("invalid interleaved JPEG scan mode"));
                            }
                        }
                    }
                }
            } else {
                // Single-component (`ns == 1`) raster block order over `vis_bh x vis_bw`
                let spec = &st.scan_comps[0];
                let sc = &st.sof_comps[spec.comp_idx];
                let grid = &parsed_grids[spec.comp_idx];
                let blk = &grid[(by * sc.padded_bw + bx) * 64..(by * sc.padded_bw + bx + 1) * 64];
                bx += 1;
                if bx == sc.vis_bw {
                    bx = 0;
                    by += 1;
                }

                if st.ss == 0 && st.se == 63 && st.ah == 0 {
                    let dc_t = dc_scan_tabs[0].unwrap();
                    let ac_t = ac_scan_tabs[0].unwrap();
                    let dc_val = (blk[0] as i32) >> st.al;
                    let diff = dc_val - last_dc[spec.comp_idx];
                    last_dc[spec.comp_idx] = dc_val;
                    let (ssss, dbits) = jpeg_diff_category_and_bits(diff);
                    writer.emit_huff_extra(dc_t, ssss, dbits as u32, ssss)?;
                    let mut zrun = 0usize;
                    for k in 1..=63usize {
                        let v = (blk[k] as i32) >> st.al;
                        if v == 0 {
                            zrun += 1;
                        } else {
                            while zrun >= 16 {
                                writer.emit_huff(ac_t, 0xF0)?;
                                zrun -= 16;
                            }
                            let (sz, abits) = jpeg_diff_category_and_bits(v);
                            writer.emit_huff_extra(ac_t, ((zrun as u8) << 4) | sz, abits as u32, sz)?;
                            zrun = 0;
                        }
                    }
                    if zrun > 0 {
                        writer.emit_huff(ac_t, 0x00)?;
                    }
                } else if st.ss == 0 && st.se == 0 && st.ah == 0 {
                    let dc_t = dc_scan_tabs[0].unwrap();
                    let dc_val = (blk[0] as i32) >> st.al;
                    let diff = dc_val - last_dc[spec.comp_idx];
                    last_dc[spec.comp_idx] = dc_val;
                    let (ssss, dbits) = jpeg_diff_category_and_bits(diff);
                    writer.emit_huff_extra(dc_t, ssss, dbits as u32, ssss)?;
                } else if st.ss == 0 && st.se == 0 && st.ah > 0 {
                    let bit = (((blk[0] as i32) >> st.al) & 1) as u16;
                    writer.write_bits_msb(bit, 1);
                } else if st.ss >= 1 && st.ah == 0 {
                    // Progressive AC First (`Ss..=Se, Ah == 0`)
                    let ac_t = ac_scan_tabs[0].unwrap();
                    let mut zrun = 0usize;
                    for k in (st.ss as usize)..=(st.se as usize) {
                        let raw_v = blk[k] as i32;
                        let v = if raw_v >= 0 {
                            raw_v >> st.al
                        } else {
                            -((-raw_v) >> st.al)
                        };
                        if v == 0 {
                            zrun += 1;
                        } else {
                            if eob_run > 0 {
                                emit_eob_run(&mut writer, ac_t, eob_run, &[])?;
                                eob_run = 0;
                            }
                            while zrun >= 16 {
                                writer.emit_huff(ac_t, 0xF0)?;
                                zrun -= 16;
                            }
                            let (sz, abits) = jpeg_diff_category_and_bits(v);
                            writer.emit_huff_extra(ac_t, ((zrun as u8) << 4) | sz, abits as u32, sz)?;
                            zrun = 0;
                        }
                    }
                    if zrun > 0 {
                        eob_run += 1;
                        let forced_flush = if ov_ptr < overrides.len() && overrides[ov_ptr].0 == unit {
                            let ok = eob_run == overrides[ov_ptr].1;
                            ov_ptr += 1;
                            ok
                        } else {
                            false
                        };
                        if forced_flush || eob_run == max_huff_eob_for_table || eob_run == 0x7FFF {
                            emit_eob_run(&mut writer, ac_t, eob_run, &[])?;
                            eob_run = 0;
                        }
                    }
                } else {
                    // Progressive AC Refinement (`Ss..=Se, Ah > 0`)
                    let ac_t = ac_scan_tabs[0].unwrap();
                    let ss = st.ss as usize;
                    let se = st.se as usize;

                    // Find last newly-nonzero coefficient in `ss..=se`
                    let mut last_new_nz: Option<usize> = None;
                    for k in ss..=se {
                        let abs_v = (blk[k] as i32).unsigned_abs();
                        if (abs_v >> st.ah) == 0 && ((abs_v >> st.al) & 1) == 1 {
                            last_new_nz = Some(k);
                        }
                    }

                    let mut zrun = 0usize;
                    let mut pending_refs = [0u8; 64];
                    let mut pending_len = 0usize;
                    let mut zrl_ref_splits = [0usize; 64];
                    let mut zrl_splits_len = 0usize;

                    let limit_k = last_new_nz.unwrap_or(ss.wrapping_sub(1));
                    if last_new_nz.is_some() {
                        for k in ss..=limit_k {
                            let raw_v = blk[k] as i32;
                            let abs_v = raw_v.unsigned_abs();
                            if (abs_v >> st.ah) != 0 {
                                pending_refs[pending_len] = ((abs_v >> st.al) & 1) as u8; pending_len += 1;
                            } else if ((abs_v >> st.al) & 1) == 0 {
                                zrun += 1;
                                if zrun == 16 && k < limit_k {
                                    // Wait: only emit ZRL when a new non-zero follows! Since k < limit_k, one DOES follow!
                                    zrl_ref_splits[zrl_splits_len] = pending_len; zrl_splits_len += 1;
                                    zrun = 0;
                                }
                            } else {
                                if eob_run > 0 {
                                    emit_eob_run(&mut writer, ac_t, eob_run, &eob_ref_bits)?;
                                    eob_run = 0;
                                    eob_ref_bits.clear();
                                }
                                let mut prev_split = 0usize;
                                for &sp in &zrl_ref_splits[..zrl_splits_len] {
                                    writer.emit_huff(ac_t, 0xF0)?;
                                    writer.write_ref_bits(&pending_refs[prev_split..sp]);
                                    prev_split = sp;
                                }
                                zrl_splits_len = 0;

                                writer.emit_huff_extra(ac_t, ((zrun as u8) << 4) | 1, if raw_v > 0 { 1 } else { 0 }, 1)?;
                                writer.write_ref_bits(&pending_refs[prev_split..pending_len]);
                                pending_len = 0;
                                zrun = 0;
                            }
                        }
                    }

                    // Remaining tail `(last_new_nz + 1 ..= se)` (or entire `ss..=se` if no newly nonzero!)
                    let tail_start = match last_new_nz {
                        Some(idx) => idx + 1,
                        None => ss,
                    };
                    if tail_start <= se {
                        for k in tail_start..=se {
                            let abs_v = (blk[k] as i32).unsigned_abs();
                            if (abs_v >> st.ah) != 0 {
                                eob_ref_bits.push(((abs_v >> st.al) & 1) as u8);
                            }
                        }
                        eob_run += 1;
                        let forced_flush = if ov_ptr < overrides.len() && overrides[ov_ptr].0 == unit {
                            let ok = eob_run == overrides[ov_ptr].1;
                            ov_ptr += 1;
                            ok
                        } else {
                            false
                        };
                        if forced_flush || eob_run == max_huff_eob_for_table || eob_run == 0x7FFF {
                            emit_eob_run(&mut writer, ac_t, eob_run, &eob_ref_bits)?;
                            eob_run = 0;
                            eob_ref_bits.clear();
                        }
                    }
                }
            }
            if ns > 1 {
                mx += 1;
                if mx == st.mcus_x {
                    mx = 0;
                    my += 1;
                }
            }
        }

        if eob_run > 0 {
            let ac_t = ac_scan_tabs[0].unwrap();
            emit_eob_run(&mut writer, ac_t, eob_run, &eob_ref_bits)?;
        }

        let scan_bytes = writer.finish(tail_pad_bits, tail_pad_len);
        out.extend_from_slice(&scan_bytes);
    }

    let suf_len = usize::try_from(read_varint(recipe, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("JPEG v2 suf_len overflow"))?;
    let suf_end = cur.checked_add(suf_len).ok_or(IsaError::UnexpectedEof)?;
    if suf_end > recipe.len() {
        return Err(IsaError::UnexpectedEof);
    }
    out.extend_from_slice(&recipe[cur..suf_end]);

    if out.len() != expected_len {
        return Err(IsaError::CorruptStream("replayed JPEG v2 length mismatch"));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Legacy v0.2 10-Stream Baseline JPEG Replayer (Tag 5 — Preserved 100% Intact)
// ---------------------------------------------------------------------------

struct MsbBitReader<'a> {
    buf: &'a [u8],
    byte_pos: usize,
    acc: u32,
    avail: u8,
}

impl<'a> MsbBitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            byte_pos: 0,
            acc: 0,
            avail: 0,
        }
    }

    /// MSB-first bit extraction. Callers request at most 15 bits, so the
    /// accumulator never holds more than 22 live bits.
    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u16, IsaError> {
        if n == 0 {
            return Ok(0);
        }
        if self.avail < n {
            if self.avail <= 16 && self.byte_pos + 2 <= self.buf.len() {
                let w = u16::from_be_bytes([self.buf[self.byte_pos], self.buf[self.byte_pos + 1]]) as u32;
                self.acc = (self.acc << 16) | w;
                self.byte_pos += 2;
                self.avail += 16;
            } else {
                while self.avail < n {
                    if self.byte_pos >= self.buf.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    self.acc = (self.acc << 8) | (self.buf[self.byte_pos] as u32);
                    self.byte_pos += 1;
                    self.avail += 8;
                }
            }
        }
        let shift = self.avail - n;
        let val = ((self.acc >> shift) & ((1u32 << n) - 1)) as u16;
        self.avail -= n;
        self.acc &= if shift == 0 { 0 } else { (1u32 << shift) - 1 };
        Ok(val)
    }
}

#[inline]
pub fn ac_band_index(is_chroma: bool, k: usize) -> usize {
    if !is_chroma {
        if k <= 2 {
            0
        } else if k <= 5 {
            1
        } else if k <= 15 {
            2
        } else {
            3
        }
    } else if k <= 5 {
        4
    } else {
        5
    }
}

pub fn replay_jpeg_10streams(
    streams: &[&[u8]; 10],
    recipe: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let mut cur = 0usize;
    if recipe.is_empty() || recipe[0] != 5 {
        return Err(IsaError::CorruptStream("invalid JPEG recipe magic"));
    }
    cur += 1;

    let pre_len = usize::try_from(read_varint(recipe, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("JPEG pre_len overflow"))?;
    let pre_end = cur.checked_add(pre_len).ok_or(IsaError::UnexpectedEof)?;
    if pre_end > recipe.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let prefix = &recipe[cur..pre_end];
    cur = pre_end;

    let suf_len = usize::try_from(read_varint(recipe, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("JPEG suf_len overflow"))?;
    let suf_end = cur.checked_add(suf_len).ok_or(IsaError::UnexpectedEof)?;
    if suf_end > recipe.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let suffix = &recipe[cur..suf_end];
    cur = suf_end;

    let total_mcus = usize::try_from(read_varint(recipe, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("JPEG total_mcus overflow"))?;
    let rst_count = usize::try_from(read_varint(recipe, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("JPEG rst_count overflow"))?;
    let rst_tail = rst_count
        .checked_mul(2)
        .and_then(|v| v.checked_add(2))
        .ok_or(IsaError::CorruptStream("JPEG rst_count overflow"))?;
    let rst_end = cur.checked_add(rst_tail).ok_or(IsaError::UnexpectedEof)?;
    if rst_end > recipe.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let rst_pads = &recipe[cur..cur + rst_count * 2];
    cur += rst_count * 2;
    let tail_pad_bits = recipe[cur];
    let tail_pad_len = recipe[cur + 1];

    let hdr = parse_jpeg_prefix(prefix)?;
    if total_mcus != hdr.total_mcus_from_dims {
        return Err(IsaError::CorruptStream("JPEG MCU count mismatch"));
    }

    let mut dc_y_cur = 0usize;
    let mut dc_c_cur = 0usize;
    let mut ac_curs = [0usize; 6];
    let mut sign_br = MsbBitReader::new(streams[8]);
    let mut mag_br = MsbBitReader::new(streams[9]);

    let mut writer = JpegScanWriter::with_capacity(expected_len.saturating_sub(prefix.len() + suffix.len()));
    let mut rst_idx = 0usize;

    // Resolve per-component Huffman tables once instead of per MCU.
    let mut dc_scan_tabs: [Option<&JpegHuffEncTable>; 4] = [None; 4];
    let mut ac_scan_tabs: [Option<&JpegHuffEncTable>; 4] = [None; 4];
    for (i, spec) in hdr.scan_comps.iter().enumerate() {
        dc_scan_tabs[i] = hdr.dc_tables[spec.dc_tab].as_ref();
        ac_scan_tabs[i] = hdr.ac_tables[spec.ac_tab].as_ref();
    }

    for mcu in 0..total_mcus {
        if hdr.restart_interval > 0 && mcu > 0 && (mcu % hdr.restart_interval) == 0 {
            if rst_idx >= rst_count {
                return Err(IsaError::CorruptStream("JPEG restart pad underrun"));
            }
            writer.flush_restart_marker(rst_pads[rst_idx * 2], rst_pads[rst_idx * 2 + 1], rst_idx);
            rst_idx += 1;
        }

        for (spec_idx, spec) in hdr.scan_comps.iter().enumerate() {
            let dc_tab = dc_scan_tabs[spec_idx].unwrap();
            let ac_tab = ac_scan_tabs[spec_idx].unwrap();
            let blocks = (spec.h_samp as usize) * (spec.v_samp as usize);

            for _ in 0..blocks {
                let ssss = if !spec.is_chroma {
                    if dc_y_cur >= streams[0].len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    let v = streams[0][dc_y_cur];
                    dc_y_cur += 1;
                    v
                } else {
                    if dc_c_cur >= streams[1].len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    let v = streams[1][dc_c_cur];
                    dc_c_cur += 1;
                    v
                };

                if ssss > 0 {
                    if ssss > 15 {
                        return Err(IsaError::CorruptStream("invalid JPEG DC size > 15"));
                    }
                    let sign = sign_br.read_bits(1)?;
                    let tail = if ssss > 1 { mag_br.read_bits(ssss - 1)? } else { 0 };
                    writer.emit_huff_extra(dc_tab, ssss, ((sign << (ssss - 1)) | tail) as u32, ssss)?;
                } else {
                    writer.emit_huff(dc_tab, ssss)?;
                }

                let mut k = 1usize;
                while k <= 63 {
                    let b_idx = ac_band_index(spec.is_chroma, k);
                    let band_slice = streams[2 + b_idx];
                    let c_ref = &mut ac_curs[b_idx];
                    if *c_ref >= band_slice.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    let rs = band_slice[*c_ref];
                    *c_ref += 1;

                    if rs == 0x00 {
                        writer.emit_huff(ac_tab, rs)?;
                        break;
                    }
                    let run = (rs >> 4) as usize;
                    let sz = rs & 0x0F;
                    if sz > 0 {
                        let sign = sign_br.read_bits(1)?;
                        let tail = if sz > 1 { mag_br.read_bits(sz - 1)? } else { 0 };
                        writer.emit_huff_extra(ac_tab, rs, ((sign << (sz - 1)) | tail) as u32, sz)?;
                    } else if rs == 0xF0 {
                        writer.emit_huff(ac_tab, rs)?;
                    } else {
                        return Err(IsaError::CorruptStream("invalid AC zero-size non-ZRL"));
                    }
                    k += run + 1;
                }
            }
        }
    }

    let scan_bytes = writer.finish(tail_pad_bits, tail_pad_len);
    let mut out = Vec::with_capacity(prefix.len() + scan_bytes.len() + suffix.len());
    out.extend_from_slice(prefix);
    out.extend_from_slice(&scan_bytes);
    out.extend_from_slice(suffix);
    if out.len() != expected_len {
        return Err(IsaError::CorruptStream("replayed JPEG length mismatch"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swar_has_ff_u32_and_writer_match_byte_by_byte() {
        for w in [
            0x0000_0000u32,
            0xFEFE_FEFE,
            0xFF00_0000,
            0x00FF_0000,
            0x0000_FF00,
            0x0000_00FF,
            0xFFFF_FFFF,
            0x7F80_01FE,
            0x1234_56FF,
        ] {
            let expected = w.to_be_bytes().contains(&0xFF);
            assert_eq!(has_ff_u32(w), expected, "w={w:#010x}");
        }

        let mut writer = JpegScanWriter::with_capacity(64);
        let mut ref_out = Vec::new();
        let mut r_buf: u64 = 0;
        let mut r_cnt: u8 = 0;
        let seq = [
            (0xFFu32, 8u8),
            (0x1234, 13),
            (0x7F, 7),
            (0xFF, 8),
            (0x00, 1),
            (0x3FFFF, 18),
            (0xFF, 8),
            (0x55AA, 16),
            (0x1FF, 9),
        ];
        for &(val, nb) in &seq {
            writer.write_bits_msb32(val, nb);
            let mask = (1u64 << nb) - 1;
            r_buf = (r_buf << nb) | ((val as u64) & mask);
            r_cnt += nb;
            while r_cnt >= 8 {
                let sh = r_cnt - 8;
                let b = ((r_buf >> sh) & 0xFF) as u8;
                ref_out.push(b);
                if b == 0xFF {
                    ref_out.push(0x00);
                }
                r_cnt -= 8;
            }
        }
        let got = writer.finish(0b111, 3);
        r_buf = (r_buf << 3) | 0b111;
        r_cnt += 3;
        while r_cnt >= 8 {
            let sh = r_cnt - 8;
            let b = ((r_buf >> sh) & 0xFF) as u8;
            ref_out.push(b);
            if b == 0xFF {
                ref_out.push(0x00);
            }
            r_cnt -= 8;
        }
        assert_eq!(got, ref_out);
    }

    #[test]
    fn jpeg_v2_rejects_bad_magic_and_ov_count_dos() {
        assert!(replay_jpeg_v2_multiscan(&[], &[0], 0).is_err());
        let mut rec = vec![6u8, 1u8]; // magic=6, num_scans=1
        // Minimal valid gap: SOI + SOF0(16x16, 1 comp) + DHT(dc0) + SOS
        let gap: &[u8] = &[
            0xFF, 0xD8,
            0xFF, 0xC0, 0x00, 0x0B, 8, 0, 16, 0, 16, 1, 1, 0x11, 0,
            0xFF, 0xC4, 0x00, 0x14, 0x00,
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 0, 0, 0,
        ];
        prism_isa::write_varint(gap.len() as u64, &mut rec);
        rec.extend_from_slice(gap);
        rec.push(0); // rst_count = 0
        prism_isa::write_varint(1_000_000, &mut rec); // huge ov_count
        let grid = vec![0u8; 2 * 2 * 128];
        assert!(replay_jpeg_v2_multiscan(&[&grid], &rec, 128).is_err());
    }
}
