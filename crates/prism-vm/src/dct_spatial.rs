#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use prism_isa::IsaError;

use crate::rans::{pack_multi_rans_buckets, unpack_multi_rans_buckets};

/// 5 pre-packed context-modeled streams produced by `dct_spatial_encode` for `Opcode::DctSpatial` (`0x13`).
pub struct DctSpatialPacked {
    pub dc_packed: Vec<u8>,      // 4 gradient-context rANS buckets
    pub eob_packed: Vec<u8>,     // 8 neighbor-EOB-context rANS buckets
    pub ac_packed: Vec<u8>,      // 16 (band x neighbor_energy) rANS buckets (`1..eob-1`)
    pub eob_nz_packed: Vec<u8>,  // 4 band rANS buckets for guaranteed-nonzero `k == eob`
    pub extra_bits: Vec<u8>,     // LSB-packed tail bits ONLY for `|dc_diff| >= 32` or `|ac| >= 16`
}

struct LsbBitsOut {
    out: Vec<u8>,
    acc: u64,
    bits: u8,
}

impl LsbBitsOut {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn push(&mut self, val: u32, nbits: u8) {
        if nbits == 0 {
            return;
        }
        self.acc |= ((val as u64) & ((1u64 << nbits) - 1)) << self.bits;
        self.bits += nbits;
        while self.bits >= 8 {
            self.out.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.acc & 0xFF) as u8);
        }
        self.out
    }
}

struct LsbBitsIn<'a> {
    buf: &'a [u8],
    pos: usize,
    acc: u64,
    bits: u8,
}

impl<'a> LsbBitsIn<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn read(&mut self, nbits: u8) -> Result<u32, IsaError> {
        if nbits == 0 {
            return Ok(0);
        }
        while self.bits < nbits {
            if self.pos >= self.buf.len() {
                return Err(IsaError::UnexpectedEof);
            }
            self.acc |= (self.buf[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
        let v = (self.acc & ((1u64 << nbits) - 1)) as u32;
        self.acc >>= nbits;
        self.bits -= nbits;
        Ok(v)
    }
}

#[inline]
fn zz_encode_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
fn zz_decode_i32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}

#[inline]
fn ac_band4(k: usize) -> usize {
    if k <= 2 {
        0
    } else if k <= 9 {
        1
    } else if k <= 27 {
        2
    } else {
        3
    }
}

#[inline]
fn predict_dc_2d(
    grid: &[i16],
    blocks_w: usize,
    bx: usize,
    by: usize,
) -> (i32, usize) {
    if bx > 0 && by > 0 {
        let w_base = (by * blocks_w + (bx - 1)) * 64;
        let n_base = ((by - 1) * blocks_w + bx) * 64;
        let nw_base = ((by - 1) * blocks_w + (bx - 1)) * 64;

        // Lakhani DCT-basis edge slope refinement (`k=1` is horizontal (0,1), `k=2` is vertical (1,0))
        let w = (grid[w_base] as i32) - ((grid[w_base + 1] as i32) >> 2);
        let n = (grid[n_base] as i32) - ((grid[n_base + 2] as i32) >> 2);
        let nw = grid[nw_base] as i32;

        let (lo, hi) = if w < n { (w, n) } else { (n, w) };
        let pred = if nw >= hi {
            lo
        } else if nw <= lo {
            hi
        } else {
            w + n - nw
        };
        let grad = (w - n).unsigned_abs();
        let dctx = if grad <= 2 {
            0
        } else if grad <= 8 {
            1
        } else if grad <= 24 {
            2
        } else {
            3
        };
        (pred, dctx)
    } else if bx > 0 {
        let w_base = (by * blocks_w + (bx - 1)) * 64;
        (grid[w_base] as i32, 1)
    } else if by > 0 {
        let n_base = ((by - 1) * blocks_w + bx) * 64;
        (grid[n_base] as i32, 1)
    } else {
        (0, 2)
    }
}

#[inline]
fn emit_coeff_sym(azz: u32, stream: &mut Vec<u8>, bits: &mut LsbBitsOut) {
    if azz <= 30 {
        stream.push(azz as u8);
    } else {
        let bl = (32 - azz.leading_zeros()) as u8; // >= 5
        let sh = bl - 3; // >= 2
        let top2 = ((azz >> sh) & 3) as u8;
        let sym = 31 + ((bl - 5) << 2) + top2;
        stream.push(sym);
        bits.push(azz & ((1u32 << sh) - 1), sh);
    }
}

#[inline]
fn read_coeff_sym(sym: u8, bits: &mut LsbBitsIn<'_>) -> Result<u32, IsaError> {
    if sym <= 30 {
        Ok(sym as u32)
    } else {
        let code = sym - 31;
        let bl = (code >> 2) + 5;
        if bl > 20 {
            return Err(IsaError::CorruptStream("DctSpatial AC coeff magnitude overflow"));
        }
        let top2 = (code & 3) as u32;
        let sh = bl - 3;
        let low = bits.read(sh)?;
        Ok(((4 | top2) << sh) | low)
    }
}

/// Encode a canonical 2D `i16` (`blocks_h * blocks_w * 64` little-endian `i16` = `128 * blocks` bytes)
/// quantized DCT coefficient grid into 5 context-modeled rANS/bitplane streams for `Opcode::DctSpatial` (`0x13`).
pub fn dct_spatial_encode(grid_le: &[u8], blocks_w: usize, blocks_h: usize) -> Option<DctSpatialPacked> {
    let total_blocks = blocks_w.checked_mul(blocks_h)?;
    if total_blocks == 0 || grid_le.len() != total_blocks * 128 {
        return None;
    }

    let mut grid = vec![0i16; total_blocks * 64];
    for (slot, pair) in grid.iter_mut().zip(grid_le.chunks_exact(2)) {
        *slot = i16::from_le_bytes([pair[0], pair[1]]);
    }

    let mut eob_grid = vec![0u8; total_blocks];
    let mut dc_buckets: Vec<Vec<u8>> = vec![Vec::new(); 4];
    let mut eob_buckets: Vec<Vec<u8>> = vec![Vec::new(); 8];
    let mut ac_buckets: Vec<Vec<u8>> = vec![Vec::new(); 16];
    let mut eob_nz_buckets: Vec<Vec<u8>> = vec![Vec::new(); 4];
    let mut bits = LsbBitsOut::new(total_blocks / 2 + 16);

    for by in 0..blocks_h {
        for bx in 0..blocks_w {
            let b_idx = by * blocks_w + bx;
            let base = b_idx * 64;

            // 1. 2D MED + Lakhani AC-slope DC prediction
            let (pred_dc, dctx) = predict_dc_2d(&grid, blocks_w, bx, by);
            let dr = (grid[base] as i32) - pred_dc;
            let dzz = zz_encode_i32(dr);
            if dzz < 64 {
                dc_buckets[dctx].push(dzz as u8);
            } else {
                let bl = (32 - dzz.leading_zeros()) as u8; // >= 7
                dc_buckets[dctx].push(64 + bl);
                let sh = bl - 1;
                bits.push(dzz & ((1u32 << sh) - 1), sh);
            }

            // 2. EOB index (`0..=63`) conditioned on North & West EOB energy
            let mut eob = 0usize;
            for k in (1..64).rev() {
                if grid[base + k] != 0 {
                    eob = k;
                    break;
                }
            }
            eob_grid[b_idx] = eob as u8;
            let ne = if by > 0 { eob_grid[(by - 1) * blocks_w + bx] as usize } else { 0 };
            let we = if bx > 0 { eob_grid[by * blocks_w + (bx - 1)] as usize } else { 0 };
            let ectx = ((ne + we + 1) >> 4).min(7);
            eob_buckets[ectx].push(eob as u8);

            if eob == 0 {
                continue;
            }

            // 3. Interior AC coefficients (`1 .. eob`, may be zero or non-zero)
            let dr_abs = dr.unsigned_abs();
            let n_base = if by > 0 { ((by - 1) * blocks_w + bx) * 64 } else { 0 };
            let w_base = if bx > 0 { (by * blocks_w + bx - 1) * 64 } else { 0 };
            for k in 1..eob {
                let v = grid[base + k] as i32;
                let band = ac_band4(k);
                let nv = if by > 0 {
                    (grid[n_base + k] as i32).unsigned_abs()
                } else {
                    0
                };
                let wv = if bx > 0 {
                    (grid[w_base + k] as i32).unsigned_abs()
                } else {
                    0
                };
                let pk = if k > 1 {
                    (grid[base + k - 1] as i32).unsigned_abs()
                } else {
                    dr_abs
                };
                let en = nv + wv + (pk >> 1);
                let actx = if en == 0 {
                    0
                } else if en <= 2 {
                    1
                } else if en <= 7 {
                    2
                } else {
                    3
                };
                let ctx_id = (band << 2) | actx;
                let azz = zz_encode_i32(v);
                emit_coeff_sym(azz, &mut ac_buckets[ctx_id], &mut bits);
            }

            // 4. Final EOB coefficient (`k == eob`, guaranteed non-zero -> `azz >= 1`, shift `azz - 1`!)
            let v_last = grid[base + eob] as i32;
            let azz_last = zz_encode_i32(v_last);
            debug_assert!(azz_last >= 1);
            let band_last = ac_band4(eob);
            emit_coeff_sym(azz_last - 1, &mut eob_nz_buckets[band_last], &mut bits);
        }
    }

    Some(DctSpatialPacked {
        dc_packed: pack_multi_rans_buckets(&dc_buckets),
        eob_packed: pack_multi_rans_buckets(&eob_buckets),
        ac_packed: pack_multi_rans_buckets(&ac_buckets),
        eob_nz_packed: pack_multi_rans_buckets(&eob_nz_buckets),
        extra_bits: bits.finish(),
    })
}

/// Decode `Opcode::DctSpatial` (`0x13`) back into the exact canonical 2D `i16` (`le` bytes) quantized DCT grid.
pub fn dct_spatial_decode(
    dc_packed: &[u8],
    eob_packed: &[u8],
    ac_packed: &[u8],
    eob_nz_packed: &[u8],
    extra_bits: &[u8],
    blocks_w: usize,
    blocks_h: usize,
    expected_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let total_blocks = blocks_w
        .checked_mul(blocks_h)
        .ok_or(IsaError::CorruptStream("DctSpatial block dims overflow"))?;
    if total_blocks == 0 || expected_len != total_blocks * 128 {
        return Err(IsaError::CorruptStream("DctSpatial expected_len != blocks * 128"));
    }

    let dc_buckets = unpack_multi_rans_buckets(dc_packed, 4)?;
    let eob_buckets = unpack_multi_rans_buckets(eob_packed, 8)?;
    let ac_buckets = unpack_multi_rans_buckets(ac_packed, 16)?;
    let eob_nz_buckets = unpack_multi_rans_buckets(eob_nz_packed, 4)?;
    let mut bits = LsbBitsIn::new(extra_bits);

    let mut dc_cur = [0usize; 4];
    let mut eob_cur = [0usize; 8];
    let mut ac_cur = [0usize; 16];
    let mut eob_nz_cur = [0usize; 4];

    let mut grid = vec![0i16; total_blocks * 64];
    let mut eob_grid = vec![0u8; total_blocks];

    for by in 0..blocks_h {
        for bx in 0..blocks_w {
            let b_idx = by * blocks_w + bx;
            let base = b_idx * 64;

            // 1. Decode 2D DC residual
            let (pred_dc, dctx) = predict_dc_2d(&grid, blocks_w, bx, by);
            if dc_cur[dctx] >= dc_buckets[dctx].len() {
                return Err(IsaError::UnexpectedEof);
            }
            let dsym = dc_buckets[dctx][dc_cur[dctx]];
            dc_cur[dctx] += 1;

            let dzz = if dsym < 64 {
                dsym as u32
            } else {
                let bl = dsym - 64;
                if !(7..=20).contains(&bl) {
                    return Err(IsaError::CorruptStream("DctSpatial invalid DC bitlen"));
                }
                let sh = bl - 1;
                let low = bits.read(sh)?;
                (1u32 << sh) | low
            };
            let dr = zz_decode_i32(dzz);
            grid[base] = (pred_dc + dr) as i16;

            // 2. Decode EOB index (`0..=63`)
            let ne = if by > 0 { eob_grid[(by - 1) * blocks_w + bx] as usize } else { 0 };
            let we = if bx > 0 { eob_grid[by * blocks_w + (bx - 1)] as usize } else { 0 };
            let ectx = ((ne + we + 1) >> 4).min(7);
            if eob_cur[ectx] >= eob_buckets[ectx].len() {
                return Err(IsaError::UnexpectedEof);
            }
            let eob = eob_buckets[ectx][eob_cur[ectx]] as usize;
            eob_cur[ectx] += 1;
            if eob > 63 {
                return Err(IsaError::CorruptStream("DctSpatial EOB > 63"));
            }
            eob_grid[b_idx] = eob as u8;
            if eob == 0 {
                continue;
            }

            // 3. Decode interior AC (`1..eob`)
            let dr_abs = dr.unsigned_abs();
            let n_base = if by > 0 { ((by - 1) * blocks_w + bx) * 64 } else { 0 };
            let w_base = if bx > 0 { (by * blocks_w + bx - 1) * 64 } else { 0 };
            for k in 1..eob {
                let band = ac_band4(k);
                let nv = if by > 0 {
                    (grid[n_base + k] as i32).unsigned_abs()
                } else {
                    0
                };
                let wv = if bx > 0 {
                    (grid[w_base + k] as i32).unsigned_abs()
                } else {
                    0
                };
                let pk = if k > 1 {
                    (grid[base + k - 1] as i32).unsigned_abs()
                } else {
                    dr_abs
                };
                let en = nv + wv + (pk >> 1);
                let actx = if en == 0 {
                    0
                } else if en <= 2 {
                    1
                } else if en <= 7 {
                    2
                } else {
                    3
                };
                let ctx_id = (band << 2) | actx;
                if ac_cur[ctx_id] >= ac_buckets[ctx_id].len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let asym = ac_buckets[ctx_id][ac_cur[ctx_id]];
                ac_cur[ctx_id] += 1;
                let azz = read_coeff_sym(asym, &mut bits)?;
                grid[base + k] = zz_decode_i32(azz) as i16;
            }

            // 4. Decode guaranteed-nonzero EOB coefficient (`k == eob`)
            let band_last = ac_band4(eob);
            if eob_nz_cur[band_last] >= eob_nz_buckets[band_last].len() {
                return Err(IsaError::UnexpectedEof);
            }
            let esym = eob_nz_buckets[band_last][eob_nz_cur[band_last]];
            eob_nz_cur[band_last] += 1;
            let azz_m1 = read_coeff_sym(esym, &mut bits)?;
            grid[base + eob] = zz_decode_i32(azz_m1 + 1) as i16;
        }
    }

    let mut out = vec![0u8; expected_len];
    for (slot, &v) in out.chunks_exact_mut(2).zip(grid.iter()) {
        slot.copy_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}
