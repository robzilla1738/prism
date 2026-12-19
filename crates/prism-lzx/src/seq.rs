//! Sequence symbol codes: literal length, match length and offset codes with
//! extra bits, all log-bucketed with one mantissa bit.

pub const MIN_MATCH: u32 = 3;
pub const LL_DIRECT: u32 = 16;
pub const ML_DIRECT: u32 = 32;
pub const OF_REPS: u32 = 3;
pub const OF_DIRECT: u32 = 4; // distances 1..=4 coded directly
pub const LL_ALPHA: usize = 64;
pub const ML_ALPHA: usize = 72;
pub const OF_ALPHA: usize = 72;

#[inline(always)]
fn bucket(v: u32, direct: u32) -> (u32, u32, u32) {
    // returns (code, extra_bits, extra_value)
    if v < direct {
        (v, 0, 0)
    } else {
        let lg = 31 - v.leading_zeros(); // >= log2(direct)
        let base_lg = 31 - direct.leading_zeros();
        let hi = (v >> (lg - 1)) & 1;
        let code = direct + (lg - base_lg) * 2 + hi;
        let eb = lg - 1;
        (code, eb, v & ((1 << eb) - 1))
    }
}

/// (base, extra_bits) table for a code, given `direct`.
pub fn code_table(direct: u32, alpha: usize) -> Vec<(u32, u8)> {
    let base_lg = 31 - direct.leading_zeros();
    (0..alpha as u32)
        .map(|c| {
            if c < direct {
                (c, 0)
            } else {
                let k = c - direct;
                let lg = base_lg + k / 2;
                let hi = k & 1;
                if lg >= 31 {
                    return (u32::MAX, 0);
                }
                ((1u32 << lg) | (hi << (lg - 1)), (lg - 1) as u8)
            }
        })
        .collect()
}

#[inline(always)]
pub fn ll_code(ll: u32) -> (u32, u32, u32) {
    bucket(ll, LL_DIRECT)
}
#[inline(always)]
pub fn ml_code(ml: u32) -> (u32, u32, u32) {
    bucket(ml - MIN_MATCH, ML_DIRECT)
}
/// `of` is either a rep index (0..3) via `rep`, or a distance >= 1.
#[inline(always)]
pub fn of_code_dist(dist: u32) -> (u32, u32, u32) {
    let (c, eb, ev) = bucket(dist - 1, OF_DIRECT);
    (c + OF_REPS, eb, ev)
}

/// Joint command symbol: literal-length class (0..=14 direct, 15 escape)
/// times match-length class (ml 3..=17 direct as 0..=14, 15 escape).
pub const CMD_ALPHA: usize = 256;
pub const CMD_ESC: u32 = 15;

#[inline(always)]
pub fn cmd_sym(ll: u32, ml: u32) -> u32 {
    let l = ll.min(CMD_ESC);
    let m = (ml - MIN_MATCH).min(CMD_ESC);
    l * 16 + m
}

/// Offsets whose extra bits number at least this many code their low four
/// bits with a separate Huffman table (helps aligned binary data).
pub const ALIGN_BITS: u32 = 4;
