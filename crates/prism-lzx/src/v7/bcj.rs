//! Fast, 100% bijective branch/address & bytecode pre-transforms (BCJ v2) for PZS v7.
//! Mode 1: x86/x86-64 (PE/ELF/Mach-O) — section-aware E8/E9 + 0F 80..8F + RIP-relative disp32.
//! Mode 2: ARM64 (ELF/Mach-O/PE) — section-aware BL, ADRP (skipping intra-function B/ADR).
//! Mode 3: WebAssembly (\0asm\x01\0\0\0) — Code section opcode/immediate plane split.
//! Mode 4: RISC-V RV32/RV64 (ELF e_machine=243) — section-aware JAL, AUIPC, AUIPC+JALR pairs.
#![forbid(unsafe_code)]

pub const MODE_X86: u8 = 1;
pub const MODE_ARM64: u8 = 2;
pub const MODE_WASM: u8 = 3;
pub const MODE_RISCV: u8 = 4;
pub const MODE_WASM_V2: u8 = 5;

const MAX_RANGES: usize = 512;
const MIN_BINARY_LEN: usize = 1024;
const MIN_SITES: usize = 16;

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

#[inline]
fn u16_le(d: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(d.get(o..o + 2)?.try_into().ok()?))
}
#[inline]
fn u32_le(d: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(d.get(o..o + 4)?.try_into().ok()?))
}
#[inline]
fn u64_le(d: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_le_bytes(d.get(o..o + 8)?.try_into().ok()?))
}

// ---------- Executable container header & section parsers ----------

fn pe_exec_ranges(data: &[u8]) -> Option<(u8, Vec<(usize, usize)>)> {
    if data.len() < 64 || &data[0..2] != b"MZ" {
        return None;
    }
    let pe_off = u32_le(data, 0x3C)? as usize;
    let pe_end = pe_off.checked_add(4)?;
    if data.get(pe_off..pe_end)? != b"PE\0\0" {
        return None;
    }
    let machine = u16_le(data, pe_end)?;
    let mode = match machine {
        0x014C | 0x8664 => MODE_X86,
        0xAA64 => MODE_ARM64,
        _ => return None,
    };
    let nsec = u16_le(data, pe_off.checked_add(6)?)? as usize;
    let opt_sz = u16_le(data, pe_off.checked_add(20)?)? as usize;
    let sec_off = pe_off.checked_add(24)?.checked_add(opt_sz)?;
    let mut ranges = Vec::new();
    for i in 0..nsec.min(MAX_RANGES) {
        let sh = sec_off.checked_add(i.checked_mul(40)?)?;
        if sh.checked_add(40).is_none_or(|e| e > data.len()) {
            break;
        }
        let raw_size = u32_le(data, sh + 16)? as usize;
        let raw_ptr = u32_le(data, sh + 20)? as usize;
        let chars = u32_le(data, sh + 36)?;
        // IMAGE_SCN_MEM_EXECUTE (0x2000_0000) | IMAGE_SCN_CNT_CODE (0x20)
        if (chars & 0x2000_0020) != 0 && raw_size > 0 && raw_ptr < data.len() {
            let end = raw_ptr.saturating_add(raw_size).min(data.len());
            if end > raw_ptr {
                ranges.push((raw_ptr, end));
            }
        }
    }
    Some((mode, normalize_ranges(ranges, data.len())))
}

fn elf_exec_ranges(data: &[u8]) -> Option<(u8, Vec<(usize, usize)>)> {
    if data.len() < 64 || &data[0..4] != b"\x7fELF" {
        return None;
    }
    let class = data[4]; // 1 = 32-bit, 2 = 64-bit
    if data[5] != 1 {
        // Little-endian only.
        return None;
    }
    let machine = u16_le(data, 18)?;
    let mode = match machine {
        3 | 62 => MODE_X86,
        183 => MODE_ARM64,
        243 => MODE_RISCV,
        _ => return None,
    };
    let mut ranges = Vec::new();
    if class == 2 {
        let shoff = u64_le(data, 40)? as usize;
        let shentsize = u16_le(data, 58)? as usize;
        let shnum = u16_le(data, 60)? as usize;
        if shentsize >= 64 && shoff > 0 && shnum > 0 {
            for i in 0..shnum.min(MAX_RANGES) {
                let sh = shoff.checked_add(i.checked_mul(shentsize)?)?;
                if sh.checked_add(64).is_none_or(|e| e > data.len()) {
                    break;
                }
                let sh_type = u32_le(data, sh + 4)?;
                let sh_flags = u64_le(data, sh + 8)?;
                let off = u64_le(data, sh + 24)? as usize;
                let sz = u64_le(data, sh + 32)? as usize;
                // SHF_EXECINSTR = 0x4, skip SHT_NOBITS (8)
                if sh_type != 8 && (sh_flags & 4) != 0 && sz > 0 && off < data.len() {
                    let end = off.saturating_add(sz).min(data.len());
                    if end > off {
                        ranges.push((off, end));
                    }
                }
            }
        }
        if ranges.is_empty() {
            let phoff = u64_le(data, 32)? as usize;
            let phentsize = u16_le(data, 54)? as usize;
            let phnum = u16_le(data, 56)? as usize;
            if phentsize >= 56 && phoff > 0 {
                for i in 0..phnum.min(MAX_RANGES) {
                    let ph = phoff.checked_add(i.checked_mul(phentsize)?)?;
                    if ph.checked_add(56).is_none_or(|e| e > data.len()) {
                        break;
                    }
                    let p_type = u32_le(data, ph)?;
                    let p_flags = u32_le(data, ph + 4)?;
                    let off = u64_le(data, ph + 8)? as usize;
                    let filesz = u64_le(data, ph + 32)? as usize;
                    if p_type == 1 && (p_flags & 1) != 0 && filesz > 0 && off < data.len() {
                        let end = off.saturating_add(filesz).min(data.len());
                        if end > off {
                            ranges.push((off, end));
                        }
                    }
                }
            }
        }
    } else if class == 1 {
        let shoff = u32_le(data, 32)? as usize;
        let shentsize = u16_le(data, 46)? as usize;
        let shnum = u16_le(data, 48)? as usize;
        if shentsize >= 40 && shoff > 0 && shnum > 0 {
            for i in 0..shnum.min(MAX_RANGES) {
                let sh = shoff.checked_add(i.checked_mul(shentsize)?)?;
                if sh.checked_add(40).is_none_or(|e| e > data.len()) {
                    break;
                }
                let sh_type = u32_le(data, sh + 4)?;
                let sh_flags = u32_le(data, sh + 8)?;
                let off = u32_le(data, sh + 16)? as usize;
                let sz = u32_le(data, sh + 20)? as usize;
                if sh_type != 8 && (sh_flags & 4) != 0 && sz > 0 && off < data.len() {
                    let end = off.saturating_add(sz).min(data.len());
                    if end > off {
                        ranges.push((off, end));
                    }
                }
            }
        }
    }
    Some((mode, normalize_ranges(ranges, data.len())))
}

fn macho_exec_ranges(data: &[u8]) -> Option<(u8, Vec<(usize, usize)>)> {
    if data.len() < 32 {
        return None;
    }
    let magic = u32_le(data, 0)?;
    if magic != 0xFEED_FACF {
        // 64-bit little-endian Mach-O (MH_MAGIC_64).
        return None;
    }
    let cputype = u32_le(data, 4)?;
    let mode = match cputype {
        0x0100_0007 => MODE_X86,
        0x0100_000C => MODE_ARM64,
        _ => return None,
    };
    let ncmds = u32_le(data, 16)? as usize;
    let sizeofcmds = u32_le(data, 20)? as usize;
    let cmds_end = 32usize.checked_add(sizeofcmds)?.min(data.len());
    let mut pos = 32usize;
    let mut ranges = Vec::new();
    for _ in 0..ncmds.min(512) {
        if pos.checked_add(8).is_none_or(|e| e > cmds_end) {
            break;
        }
        let cmd = u32_le(data, pos)?;
        let cmdsize = u32_le(data, pos + 4)? as usize;
        let cmd_end = match pos.checked_add(cmdsize) {
            Some(e) if cmdsize >= 8 && e <= cmds_end => e,
            _ => break,
        };
        // LC_SEGMENT_64 = 0x19
        if cmd == 0x19 && cmdsize >= 72 {
            let nsects = u32_le(data, pos + 64)? as usize;
            let mut sp = pos + 72;
            for _ in 0..nsects.min(MAX_RANGES) {
                if sp.checked_add(80).is_none_or(|e| e > cmd_end) {
                    break;
                }
                let size = u64_le(data, sp + 40)? as usize;
                let offset = u32_le(data, sp + 48)? as usize;
                let flags = u32_le(data, sp + 64)?;
                // S_ATTR_PURE_INSTRUCTIONS (0x8000_0000) | S_ATTR_SOME_INSTRUCTIONS (0x0000_0400)
                if (flags & 0x8000_0400) != 0 && size > 0 && offset < data.len() {
                    let end = offset.saturating_add(size).min(data.len());
                    if end > offset {
                        ranges.push((offset, end));
                    }
                }
                sp += 80;
            }
        }
        pos = cmd_end;
    }
    Some((mode, normalize_ranges(ranges, data.len())))
}

fn normalize_ranges(mut ranges: Vec<(usize, usize)>, limit: usize) -> Vec<(usize, usize)> {
    ranges.retain(|&(s, e)| s < e && e <= limit);
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged.truncate(MAX_RANGES);
    merged
}

fn detect_exec(input: &[u8]) -> Option<(u8, Vec<(usize, usize)>)> {
    if input.len() < MIN_BINARY_LEN {
        return None;
    }
    if input.len() >= 8 && &input[0..8] == b"\0asm\x01\0\0\0" {
        return Some((MODE_WASM, Vec::new()));
    }
    pe_exec_ranges(input)
        .or_else(|| elf_exec_ranges(input))
        .or_else(|| macho_exec_ranges(input))
}

/// Fast O(1) header probe (no heap alloc).
/// Note: MODE_WASM is intentionally NOT auto-selected here because single-stream LZ77 regresses
/// +4.1% on real `prism.wasm` when opcodes & immediates are split; keep `forward(_, MODE_WASM)`
/// available for multi-stream entropy backends.
pub fn probe(input: &[u8]) -> Option<u8> {
    if input.len() < MIN_BINARY_LEN {
        return None;
    }
    if &input[0..2] == b"MZ" {
        let pe_off = u32_le(input, 0x3C)? as usize;
        let pe_end = pe_off.checked_add(4)?;
        if input.get(pe_off..pe_end)? != b"PE\0\0" {
            return None;
        }
        return match u16_le(input, pe_end)? {
            0x014C | 0x8664 => Some(MODE_X86),
            0xAA64 => Some(MODE_ARM64),
            _ => None,
        };
    }
    if &input[0..4] == b"\x7fELF" && input[5] == 1 {
        return match u16_le(input, 18)? {
            3 | 62 => Some(MODE_X86),
            183 => Some(MODE_ARM64),
            243 => Some(MODE_RISCV),
            _ => None,
        };
    }
    if u32_le(input, 0)? == 0xFEED_FACF {
        return match u32_le(input, 4)? {
            0x0100_0007 => Some(MODE_X86),
            0x0100_000C => Some(MODE_ARM64),
            _ => None,
        };
    }
    if &input[0..8] == b"\0asm\x01\0\0\0" {
        return Some(MODE_WASM_V2);
    }
    None
}

// ---------- Mode 1: x86 / x86-64 bijective filter ----------

const fn build_riprel_lut() -> [bool; 256] {
    let mut t = [false; 256];
    let ops = [
        0x8Du8, 0x8B, 0x89, 0x88, 0x8A, 0x39, 0x3B, 0x85, 0x01, 0x03, 0x29, 0x2B, 0x31, 0x33,
    ];
    let mut i = 0;
    while i < ops.len() {
        t[ops[i] as usize] = true;
        i += 1;
    }
    t
}

const RIPREL_LUT: [bool; 256] = build_riprel_lut();

#[inline]
fn is_riprel_op(op: u8) -> bool {
    RIPREL_LUT[op as usize]
}

/// Strictly left-to-right bijection with 8-byte SWAR trigger scanning: opcodes & ModRM are never
/// mutated, and cursor always jumps strictly past the rewritten 4-byte immediate.
fn apply_x86_range(slice: &mut [u8], base: usize, use_extended: bool, encode: bool) -> usize {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let len = slice.len();
    let mut i = 0usize;
    let mut hits = 0usize;
    if !use_extended {
        // 16-byte lazy dual-SWAR fast path for E8/E9 (single-hit step avoids inner branch churn).
        while i + 20 <= len {
            let w0 = u64::from_le_bytes(slice[i..i + 8].try_into().unwrap());
            let z0 = (w0 & 0xFEFE_FEFE_FEFE_FEFE) ^ 0xE8E8_E8E8_E8E8_E8E8;
            let m0 = z0.wrapping_sub(LO) & !z0 & HI;
            let pos = if m0 != 0 {
                i + (m0.trailing_zeros() >> 3) as usize
            } else {
                let w1 = u64::from_le_bytes(slice[i + 8..i + 16].try_into().unwrap());
                let z1 = (w1 & 0xFEFE_FEFE_FEFE_FEFE) ^ 0xE8E8_E8E8_E8E8_E8E8;
                let m1 = z1.wrapping_sub(LO) & !z1 & HI;
                if m1 == 0 {
                    i += 16;
                    continue;
                }
                i + 8 + (m1.trailing_zeros() >> 3) as usize
            };
            let v = u32::from_le_bytes(slice[pos + 1..pos + 5].try_into().unwrap());
            let ip = (base + pos + 5) as u32;
            let nv = if encode { v.wrapping_add(ip) } else { v.wrapping_sub(ip) };
            slice[pos + 1..pos + 5].copy_from_slice(&nv.to_le_bytes());
            hits += 1;
            i = pos + 5;
        }
        while i + 5 <= len {
            if (slice[i] & 0xFE) == 0xE8 {
                let v = u32::from_le_bytes(slice[i + 1..i + 5].try_into().unwrap());
                let ip = (base + i + 5) as u32;
                let nv = if encode { v.wrapping_add(ip) } else { v.wrapping_sub(ip) };
                slice[i + 1..i + 5].copy_from_slice(&nv.to_le_bytes());
                hits += 1;
                i += 5;
            } else {
                i += 1;
            }
        }
        return hits;
    }
    while i + 5 <= len {
        // Filtered SWAR scan (8 bytes/step): require (b[i+1] & 0xF0) == 0x80 for 0x0F and
        // (b[i+2] & 0xC7) == 0x05 for 0x40..0x4F, eliminating ~95% of false REX/0F triggers.
        let (base_i, mut m) = loop {
            if i + 10 > len {
                break (i, 0u64);
            }
            let w0 = u64::from_le_bytes(slice[i..i + 8].try_into().unwrap());
            let w1 = u64::from_le_bytes(slice[i + 1..i + 9].try_into().unwrap());
            let w2 = u64::from_le_bytes(slice[i + 2..i + 10].try_into().unwrap());
            let z0 = (w0 & 0xFEFE_FEFE_FEFE_FEFE) ^ 0xE8E8_E8E8_E8E8_E8E8;
            let z1a = w0 ^ 0x0F0F_0F0F_0F0F_0F0F;
            let z1b = (w1 & 0xF0F0_F0F0_F0F0_F0F0) ^ 0x8080_8080_8080_8080;
            let z2a = (w0 & 0xF0F0_F0F0_F0F0_F0F0) ^ 0x4040_4040_4040_4040;
            let z2b = (w2 & 0xC7C7_C7C7_C7C7_C7C7) ^ 0x0505_0505_0505_0505;
            let m0 = z0.wrapping_sub(LO) & !z0;
            let m1 = (z1a.wrapping_sub(LO) & !z1a) & (z1b.wrapping_sub(LO) & !z1b);
            let m2 = (z2a.wrapping_sub(LO) & !z2a) & (z2b.wrapping_sub(LO) & !z2b);
            let mask = (m0 | m1 | m2) & HI;
            if mask != 0 {
                break (i, mask);
            }
            i += 8;
        };
        if m != 0 {
            let mut next_i = base_i + 8;
            while m != 0 {
                let off = (m.trailing_zeros() >> 3) as usize;
                let pos = base_i + off;
                if pos + 5 > len {
                    return hits;
                }
                let b = slice[pos];
                if (b & 0xFE) == 0xE8 {
                    let v = u32::from_le_bytes([
                        slice[pos + 1],
                        slice[pos + 2],
                        slice[pos + 3],
                        slice[pos + 4],
                    ]);
                    let ip = (base + pos + 5) as u32;
                    let nv = if encode { v.wrapping_add(ip) } else { v.wrapping_sub(ip) };
                    slice[pos + 1..pos + 5].copy_from_slice(&nv.to_le_bytes());
                    hits += 1;
                    next_i = pos + 5;
                    if next_i >= base_i + 8 {
                        break;
                    }
                    let skip = (next_i - base_i) * 8;
                    m &= !((1u64 << skip) - 1);
                } else if b == 0x0F && pos + 6 <= len && (0x80..=0x8F).contains(&slice[pos + 1]) {
                    let v = u32::from_le_bytes([
                        slice[pos + 2],
                        slice[pos + 3],
                        slice[pos + 4],
                        slice[pos + 5],
                    ]);
                    let ip = (base + pos + 6) as u32;
                    let nv = if encode { v.wrapping_add(ip) } else { v.wrapping_sub(ip) };
                    slice[pos + 2..pos + 6].copy_from_slice(&nv.to_le_bytes());
                    hits += 1;
                    next_i = pos + 6;
                    if next_i >= base_i + 8 {
                        break;
                    }
                    let skip = (next_i - base_i) * 8;
                    m &= !((1u64 << skip) - 1);
                } else if (b & 0xF0) == 0x40
                    && pos + 7 <= len
                    && (slice[pos + 2] & 0xC7) == 0x05
                    && is_riprel_op(slice[pos + 1])
                {
                    let v = u32::from_le_bytes([
                        slice[pos + 3],
                        slice[pos + 4],
                        slice[pos + 5],
                        slice[pos + 6],
                    ]);
                    let ip = (base + pos + 7) as u32;
                    let nv = if encode { v.wrapping_add(ip) } else { v.wrapping_sub(ip) };
                    slice[pos + 3..pos + 7].copy_from_slice(&nv.to_le_bytes());
                    hits += 1;
                    next_i = pos + 7;
                    if next_i >= base_i + 8 {
                        break;
                    }
                    let skip = (next_i - base_i) * 8;
                    m &= !((1u64 << skip) - 1);
                } else {
                    m &= m - 1;
                }
            }
            i = next_i;
            continue;
        }
        if i + 5 > len {
            break;
        }
        // Tail (< 8 bytes remaining).
        let b = slice[i];
        if (b & 0xFE) == 0xE8 {
            let v = u32::from_le_bytes([slice[i + 1], slice[i + 2], slice[i + 3], slice[i + 4]]);
            let ip = (base + i + 5) as u32;
            let nv = if encode { v.wrapping_add(ip) } else { v.wrapping_sub(ip) };
            slice[i + 1..i + 5].copy_from_slice(&nv.to_le_bytes());
            hits += 1;
            i += 5;
        } else if b == 0x0F && i + 6 <= len && (0x80..=0x8F).contains(&slice[i + 1]) {
            let v = u32::from_le_bytes([slice[i + 2], slice[i + 3], slice[i + 4], slice[i + 5]]);
            let ip = (base + i + 6) as u32;
            let nv = if encode { v.wrapping_add(ip) } else { v.wrapping_sub(ip) };
            slice[i + 2..i + 6].copy_from_slice(&nv.to_le_bytes());
            hits += 1;
            i += 6;
        } else if (b & 0xF0) == 0x40
            && i + 7 <= len
            && (slice[i + 2] & 0xC7) == 0x05
            && is_riprel_op(slice[i + 1])
        {
            let v = u32::from_le_bytes([slice[i + 3], slice[i + 4], slice[i + 5], slice[i + 6]]);
            let ip = (base + i + 7) as u32;
            let nv = if encode { v.wrapping_add(ip) } else { v.wrapping_sub(ip) };
            slice[i + 3..i + 7].copy_from_slice(&nv.to_le_bytes());
            hits += 1;
            i += 7;
        } else {
            i += 1;
        }
    }
    hits
}

// ---------- Mode 2: ARM64 bijective filter (BL, ADRP) ----------
// Intra-function `B` and `ADR` are intentionally skipped (ablation on arm64_bin.macho showed
// BL+ADRP alone saves an extra -7.3 KB on z3 / -7.8 KB on z22 by preserving local jump patterns).

fn apply_arm64_range(slice: &mut [u8], base: usize, encode: bool) -> usize {
    #[inline(always)]
    fn step(word: &mut [u8], byte_off: usize, encode: bool) -> usize {
        let insn = u32::from_le_bytes(word.try_into().unwrap());
        let is_bl = (insn & 0xFC00_0000) == 0x9400_0000;
        let is_adrp = (insn & 0x9F00_0000) == 0x9000_0000;
        let pc_word = (byte_off >> 2) as u32;
        let bl_n = if encode {
            insn.wrapping_add(pc_word)
        } else {
            insn.wrapping_sub(pc_word)
        } & 0x03FF_FFFF;
        let bl_new = 0x9400_0000 | bl_n;
        let pc_page = (byte_off >> 12) as u32;
        let imm21 = (((insn >> 5) & 0x7FFFF) << 2) | ((insn >> 29) & 3);
        let adrp_n = if encode {
            imm21.wrapping_add(pc_page)
        } else {
            imm21.wrapping_sub(pc_page)
        } & 0x001F_FFFF;
        let adrp_new =
            (insn & !0x60FF_FFE0) | ((adrp_n & 3) << 29) | (((adrp_n >> 2) & 0x7FFFF) << 5);
        let mut out = if is_bl { bl_new } else { insn };
        out = if is_adrp { adrp_new } else { out };
        word.copy_from_slice(&out.to_le_bytes());
        (is_bl | is_adrp) as usize
    }

    let align_off = (4 - (base & 3)) & 3;
    if align_off >= slice.len() {
        return 0;
    }
    let work = &mut slice[align_off..];
    let abs_base = base + align_off;
    let mut hits = 0usize;
    let mut o = 0usize;
    // Branchless 4-word unroll eliminates ~30% BL/ADRP chunk mispredicts on ARM64 code.
    let mut chunks = work.chunks_exact_mut(16);
    for ch in &mut chunks {
        hits += step(&mut ch[0..4], abs_base + o, encode)
            + step(&mut ch[4..8], abs_base + o + 4, encode)
            + step(&mut ch[8..12], abs_base + o + 8, encode)
            + step(&mut ch[12..16], abs_base + o + 12, encode);
        o += 16;
    }
    let rem = chunks.into_remainder();
    for k in 0..rem.len() / 4 {
        hits += step(&mut rem[k * 4..k * 4 + 4], abs_base + o + k * 4, encode);
    }
    hits
}

// ---------- Mode 4: RISC-V RV32/RV64 bijective filter (JAL, AUIPC, AUIPC+JALR) ----------

fn apply_riscv_range(slice: &mut [u8], base: usize, encode: bool) -> usize {
    let align_off = (4 - (base & 3)) & 3;
    if align_off >= slice.len() {
        return 0;
    }
    let work = &mut slice[align_off..];
    let abs_base = base + align_off;
    let words = work.len() / 4;
    let mut hits = 0usize;
    let mut w = 0usize;
    while w < words {
        let o = w * 4;
        let insn = u32::from_le_bytes(work[o..o + 4].try_into().unwrap());
        let opcode = insn & 0x7F;
        let byte_off = abs_base + o;
        if opcode == 0x6F {
            // JAL: J-type imm[20|10:1|11|19:12] (20-bit signed half-word offset).
            let imm20 = ((insn >> 31) & 1) << 19
                | ((insn >> 12) & 0xFF) << 11
                | ((insn >> 20) & 1) << 10
                | ((insn >> 21) & 0x3FF);
            let pc_half = (byte_off >> 1) as u32;
            let n = if encode {
                imm20.wrapping_add(pc_half)
            } else {
                imm20.wrapping_sub(pc_half)
            } & 0x000F_FFFF;
            let enc = ((n >> 19) & 1) << 31
                | ((n >> 11) & 0xFF) << 12
                | ((n >> 10) & 1) << 20
                | (n & 0x3FF) << 21;
            let patched = (insn & 0x0000_0FFF) | enc;
            work[o..o + 4].copy_from_slice(&patched.to_le_bytes());
            hits += 1;
            w += 1;
        } else if opcode == 0x17 {
            // Check adjacent AUIPC rd, hi20 + JALR _, rd, lo12 pair (exact mod-2^32 target).
            let rd = (insn >> 7) & 0x1F;
            if w + 1 < words {
                let insn2 = u32::from_le_bytes(work[o + 4..o + 8].try_into().unwrap());
                if (insn2 & 0x7F) == 0x67 && ((insn2 >> 15) & 0x1F) == rd {
                    let hi = insn & 0xFFFF_F000;
                    let lo_sext = ((insn2 as i32) >> 20) as u32;
                    let val = hi.wrapping_add(lo_sext);
                    let pc = byte_off as u32;
                    let nval = if encode { val.wrapping_add(pc) } else { val.wrapping_sub(pc) };
                    let new_lo = (((nval as i32) << 20) >> 20) as u32;
                    let new_hi = nval.wrapping_sub(new_lo);
                    let p1 = (insn & 0x0000_0FFF) | (new_hi & 0xFFFF_F000);
                    let p2 = (insn2 & 0x000F_FFFF) | ((new_lo & 0xFFF) << 20);
                    work[o..o + 4].copy_from_slice(&p1.to_le_bytes());
                    work[o + 4..o + 8].copy_from_slice(&p2.to_le_bytes());
                    hits += 1;
                    w += 2;
                    continue;
                }
            }
            // Standalone AUIPC: 20-bit upper page delta.
            let hi20 = insn >> 12;
            let pc_page = (byte_off >> 12) as u32;
            let n = if encode {
                hi20.wrapping_add(pc_page)
            } else {
                hi20.wrapping_sub(pc_page)
            } & 0x000F_FFFF;
            let patched = (insn & 0x0000_0FFF) | (n << 12);
            work[o..o + 4].copy_from_slice(&patched.to_le_bytes());
            hits += 1;
            w += 1;
        } else {
            w += 1;
        }
    }
    hits
}

// ---------- Mode 3: WebAssembly Code-section opcode / immediate plane split ----------

fn skip_leb(data: &[u8], pos: &mut usize, max_bytes: usize) -> Option<u64> {
    let mut v = 0u64;
    let mut shift = 0u32;
    for _ in 0..max_bytes {
        let b = *data.get(*pos)?;
        *pos += 1;
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return Some(v);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
    None
}

/// Splits a validated MVP WASM function body's instructions into `(ops, imms)`.
/// Returns `None` on unknown/extension opcodes so caller keeps that body verbatim.
fn split_wasm_expr(body: &[u8], ops: &mut Vec<u8>, imms: &mut Vec<u8>) -> Option<()> {
    let mut pos = 0usize;
    while pos < body.len() {
        let op = body[pos];
        pos += 1;
        let imm_start = pos;
        match op {
            // No immediate
            0x00 | 0x01 | 0x05 | 0x0B | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 => {}
            // Block type (0x40, value type byte, or signed LEB33)
            0x02..=0x04 => {
                skip_leb(body, &mut pos, 5)?;
            }
            // Single LEB128 immediate
            0x0C | 0x0D | 0x10 | 0x20..=0x26 | 0x3F | 0x40 | 0x41 => {
                skip_leb(body, &mut pos, 5)?;
            }
            0x42 => {
                skip_leb(body, &mut pos, 10)?;
            }
            // br_table: vec(label_idx) + default label_idx
            0x0E => {
                let n = skip_leb(body, &mut pos, 5)? as usize;
                if n > 16_384 {
                    return None;
                }
                for _ in 0..=n {
                    skip_leb(body, &mut pos, 5)?;
                }
            }
            // call_indirect: type_idx, table_idx (two LEB128s)
            0x11 => {
                skip_leb(body, &mut pos, 5)?;
                skip_leb(body, &mut pos, 5)?;
            }
            // memarg: align (LEB) + offset (LEB)
            0x28..=0x3E => {
                skip_leb(body, &mut pos, 5)?;
                skip_leb(body, &mut pos, 5)?;
            }
            // f32.const / f64.const
            0x43 => {
                pos = pos.checked_add(4)?;
                if pos > body.len() {
                    return None;
                }
            }
            0x44 => {
                pos = pos.checked_add(8)?;
                if pos > body.len() {
                    return None;
                }
            }
            // Unhandled/extension opcode: fall back cleanly for this function body.
            _ => return None,
        }
        ops.push(op);
        imms.extend_from_slice(&body[imm_start..pos]);
    }
    Some(())
}

fn join_wasm_expr(ops: &[u8], imms: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    fn copy_imm(imms: &[u8], ip: &mut usize, n: usize, out: &mut Vec<u8>) -> Result<(), String> {
        let s = imms
            .get(*ip..*ip + n)
            .ok_or_else(|| "wasm imm underrun".to_string())?;
        out.extend_from_slice(s);
        *ip += n;
        Ok(())
    }
    fn copy_leb(
        imms: &[u8],
        ip: &mut usize,
        max_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<u64, String> {
        let mut v = 0u64;
        let mut shift = 0u32;
        for _ in 0..max_bytes {
            let b = *imms
                .get(*ip)
                .ok_or_else(|| "wasm leb underrun".to_string())?;
            *ip += 1;
            out.push(b);
            v |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
            if shift >= 64 {
                return Err("wasm leb overflow".to_string());
            }
        }
        Err("wasm leb too long".to_string())
    }
    let mut ip = 0usize;
    for &op in ops {
        out.push(op);
        match op {
            0x00 | 0x01 | 0x05 | 0x0B | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 => {}
            0x02..=0x04 | 0x0C | 0x0D | 0x10 | 0x20..=0x26 | 0x3F | 0x40 | 0x41 => {
                copy_leb(imms, &mut ip, 5, out)?;
            }
            0x42 => {
                copy_leb(imms, &mut ip, 10, out)?;
            }
            0x0E => {
                let n = copy_leb(imms, &mut ip, 5, out)? as usize;
                if n > 16_384 {
                    return Err("wasm br_table too large".to_string());
                }
                for _ in 0..=n {
                    copy_leb(imms, &mut ip, 5, out)?;
                }
            }
            0x11 => {
                copy_leb(imms, &mut ip, 5, out)?;
                copy_leb(imms, &mut ip, 5, out)?;
            }
            0x28..=0x3E => {
                copy_leb(imms, &mut ip, 5, out)?;
                copy_leb(imms, &mut ip, 5, out)?;
            }
            0x43 => copy_imm(imms, &mut ip, 4, out)?,
            0x44 => copy_imm(imms, &mut ip, 8, out)?,
            _ => return Err("wasm invalid opcode".to_string()),
        }
    }
    if ip != imms.len() {
        return Err("wasm trailing imm bytes".to_string());
    }
    Ok(())
}

fn wasm_forward(input: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if input.len() < 12 || &input[0..8] != b"\0asm\x01\0\0\0" {
        return None;
    }
    let mut pos = 8usize;
    let mut code_span: Option<(usize, usize)> = None;
    while pos < input.len() {
        let sec_id = input[pos];
        pos += 1;
        let sec_len = skip_leb(input, &mut pos, 5)? as usize;
        let sec_end = pos.checked_add(sec_len)?;
        if sec_end > input.len() {
            return None;
        }
        if sec_id == 10 {
            code_span = Some((pos, sec_end));
            break;
        }
        pos = sec_end;
    }
    let (cs, ce) = code_span?;
    let sec = &input[cs..ce];
    let mut sp = 0usize;
    let count = skip_leb(sec, &mut sp, 5)? as usize;
    if count == 0 || count > 262_144 {
        return None;
    }
    let count_hdr_len = sp;

    let mut ops = Vec::with_capacity(sec.len() / 2);
    let mut imms = Vec::with_capacity(sec.len() / 2);
    let mut raw_bodies = Vec::new();
    let mut meta = Vec::with_capacity(64 + count * 4);
    meta.push(MODE_WASM);
    write_varint(&mut meta, cs as u64);
    write_varint(&mut meta, ce as u64);
    write_varint(&mut meta, count_hdr_len as u64);
    meta.extend_from_slice(&sec[..count_hdr_len]);
    write_varint(&mut meta, count as u64);

    let mut split_ok = 0usize;
    for _ in 0..count {
        let bsz_start = sp;
        let bsz = skip_leb(sec, &mut sp, 5)? as usize;
        let bsz_hdr = &sec[bsz_start..sp];
        let body_end = sp.checked_add(bsz)?;
        if body_end > sec.len() {
            return None;
        }
        let body = &sec[sp..body_end];
        sp = body_end;

        // Parse local declaration prefix so we keep it verbatim.
        let mut lp = 0usize;
        let ok_locals = (|| -> Option<()> {
            let n_decl = skip_leb(body, &mut lp, 5)? as usize;
            if n_decl > 16_384 {
                return None;
            }
            for _ in 0..n_decl {
                skip_leb(body, &mut lp, 5)?;
                lp = lp.checked_add(1)?;
                if lp > body.len() {
                    return None;
                }
            }
            Some(())
        })();

        let ops_before = ops.len();
        let imms_before = imms.len();
        if ok_locals.is_some() && split_wasm_expr(&body[lp..], &mut ops, &mut imms).is_some() {
            split_ok += 1;
            meta.push(1);
            write_varint(&mut meta, bsz_hdr.len() as u64);
            meta.extend_from_slice(bsz_hdr);
            write_varint(&mut meta, lp as u64);
            meta.extend_from_slice(&body[..lp]);
            write_varint(&mut meta, (ops.len() - ops_before) as u64);
            write_varint(&mut meta, (imms.len() - imms_before) as u64);
        } else {
            ops.truncate(ops_before);
            imms.truncate(imms_before);
            meta.push(0);
            write_varint(&mut meta, bsz_hdr.len() as u64);
            meta.extend_from_slice(bsz_hdr);
            write_varint(&mut meta, body.len() as u64);
            raw_bodies.extend_from_slice(body);
        }
    }
    if sp != sec.len() || split_ok == 0 || ops.len() < MIN_SITES {
        return None;
    }

    write_varint(&mut meta, ops.len() as u64);
    write_varint(&mut meta, imms.len() as u64);
    write_varint(&mut meta, raw_bodies.len() as u64);

    let mut transformed = Vec::with_capacity(input.len());
    transformed.extend_from_slice(&input[..cs]);
    transformed.extend_from_slice(&ops);
    transformed.extend_from_slice(&imms);
    transformed.extend_from_slice(&raw_bodies);
    transformed.extend_from_slice(&input[ce..]);
    Some((transformed, meta))
}

fn wasm_inverse(transformed: &[u8], meta: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut mp = 1usize;
    let cs = read_len(meta, &mut mp)?;
    let ce = read_len(meta, &mut mp)?;
    if cs > ce || ce > expected_len {
        return Err("wasm code span OOB".to_string());
    }
    let chdr_len = read_len(meta, &mut mp)?;
    let chdr = take_slice(meta, &mut mp, chdr_len)?;
    let count = read_len(meta, &mut mp)?;
    // Each descriptor takes >= 3 bytes (tag + bh_len + payload len); prevent upfront alloc DoS.
    let max_descs = (meta.len() - mp) / 3;
    if count > 262_144 || count > max_descs {
        return Err("wasm func count too large".to_string());
    }

    enum Desc<'a> {
        Split {
            bsz_hdr: &'a [u8],
            locals: &'a [u8],
            ops_n: usize,
            imms_n: usize,
        },
        Raw {
            bsz_hdr: &'a [u8],
            raw_n: usize,
        },
    }
    let mut descs = Vec::with_capacity(count);
    for _ in 0..count {
        let tag = *meta.get(mp).ok_or_else(|| "wasm desc tag trunc".to_string())?;
        mp += 1;
        let bh_len = read_len(meta, &mut mp)?;
        let bsz_hdr = take_slice(meta, &mut mp, bh_len)?;
        if tag == 1 {
            let lp = read_len(meta, &mut mp)?;
            let locals = take_slice(meta, &mut mp, lp)?;
            let ops_n = read_len(meta, &mut mp)?;
            let imms_n = read_len(meta, &mut mp)?;
            descs.push(Desc::Split { bsz_hdr, locals, ops_n, imms_n });
        } else if tag == 0 {
            let raw_n = read_len(meta, &mut mp)?;
            descs.push(Desc::Raw { bsz_hdr, raw_n });
        } else {
            return Err("wasm bad desc tag".to_string());
        }
    }
    let total_ops = read_len(meta, &mut mp)?;
    let total_imms = read_len(meta, &mut mp)?;
    let total_raw = read_len(meta, &mut mp)?;
    if mp != meta.len() {
        return Err("wasm trailing meta".to_string());
    }

    let suffix_len = expected_len - ce;
    let mid_len = total_ops
        .checked_add(total_imms)
        .and_then(|v| v.checked_add(total_raw))
        .ok_or_else(|| "wasm mid overflow".to_string())?;
    let need_t = cs
        .checked_add(mid_len)
        .and_then(|v| v.checked_add(suffix_len))
        .ok_or_else(|| "wasm len overflow".to_string())?;
    if transformed.len() != need_t {
        return Err("wasm transformed len mismatch".to_string());
    }

    let ops_all = &transformed[cs..cs + total_ops];
    let imms_all = &transformed[cs + total_ops..cs + total_ops + total_imms];
    let raw_all = &transformed[cs + total_ops + total_imms..cs + mid_len];
    let suffix = &transformed[cs + mid_len..];

    let mut out = Vec::with_capacity(expected_len);
    out.extend_from_slice(&transformed[..cs]);
    out.extend_from_slice(chdr);
    let (mut op_p, mut im_p, mut rw_p) = (0usize, 0usize, 0usize);
    for d in descs {
        match d {
            Desc::Split { bsz_hdr, locals, ops_n, imms_n } => {
                out.extend_from_slice(bsz_hdr);
                out.extend_from_slice(locals);
                let ops_s = take_slice(ops_all, &mut op_p, ops_n)?;
                let im_s = take_slice(imms_all, &mut im_p, imms_n)?;
                join_wasm_expr(ops_s, im_s, &mut out)?;
            }
            Desc::Raw { bsz_hdr, raw_n } => {
                out.extend_from_slice(bsz_hdr);
                let r = take_slice(raw_all, &mut rw_p, raw_n)?;
                out.extend_from_slice(r);
            }
        }
    }
    if op_p != total_ops || im_p != total_imms || rw_p != total_raw || out.len() != ce {
        return Err("wasm reconstructed size mismatch".to_string());
    }
    out.extend_from_slice(suffix);
    if out.len() != expected_len {
        return Err("wasm final len mismatch".to_string());
    }
    Ok(out)
}

// ---------- Mode 5: WebAssembly v2 semantic 8-stream Code-section split (zero-bloat meta, 0xFC) ----------

struct WasmStreams {
    ops: Vec<u8>,
    loc: Vec<u8>,
    con: Vec<u8>,
    cal: Vec<u8>,
    mal: Vec<u8>,
    mof: Vec<u8>,
    oth: Vec<u8>,
    lmt: Vec<u8>,
}

impl WasmStreams {
    fn with_cap(cap: usize) -> Self {
        Self {
            ops: Vec::with_capacity(cap / 2),
            loc: Vec::with_capacity(cap / 6),
            con: Vec::with_capacity(cap / 8),
            cal: Vec::with_capacity(cap / 16),
            mal: Vec::with_capacity(cap / 32),
            mof: Vec::with_capacity(cap / 16),
            oth: Vec::with_capacity(cap / 8),
            lmt: Vec::with_capacity(cap / 32),
        }
    }

    fn lens(&self) -> [usize; 8] {
        [
            self.ops.len(), self.loc.len(), self.con.len(), self.cal.len(),
            self.mal.len(), self.mof.len(), self.oth.len(), self.lmt.len(),
        ]
    }

    fn truncate(&mut self, lens: [usize; 8]) {
        self.ops.truncate(lens[0]);
        self.loc.truncate(lens[1]);
        self.con.truncate(lens[2]);
        self.cal.truncate(lens[3]);
        self.mal.truncate(lens[4]);
        self.mof.truncate(lens[5]);
        self.oth.truncate(lens[6]);
        self.lmt.truncate(lens[7]);
    }
}

fn is_canonical_u32_leb(bytes: &[u8], val: u32) -> bool {
    let mut tmp = [0u8; 5];
    let mut v = val;
    let mut n = 0usize;
    loop {
        if v >= 0x80 {
            tmp[n] = (v as u8) | 0x80;
            v >>= 7;
            n += 1;
        } else {
            tmp[n] = v as u8;
            n += 1;
            break;
        }
    }
    bytes == &tmp[..n]
}

fn split_wasm_expr_v2(body: &[u8], st: &mut WasmStreams) -> Option<()> {
    let mut pos = 0usize;
    let mut depth = 1u32;
    while pos < body.len() {
        let op = body[pos];
        pos += 1;
        st.ops.push(op);
        match op {
            0x02..=0x04 => {
                depth = depth.checked_add(1)?;
                let s = pos;
                skip_leb(body, &mut pos, 5)?;
                st.oth.extend_from_slice(&body[s..pos]);
            }
            0x0B => {
                depth -= 1;
                if depth == 0 {
                    return (pos == body.len()).then_some(());
                }
            }
            0x00 | 0x01 | 0x05 | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 => {}
            0x0C | 0x0D | 0x3F | 0x40 => {
                let s = pos;
                skip_leb(body, &mut pos, 5)?;
                st.oth.extend_from_slice(&body[s..pos]);
            }
            0x10 => {
                let s = pos;
                skip_leb(body, &mut pos, 5)?;
                st.cal.extend_from_slice(&body[s..pos]);
            }
            0x20..=0x26 => {
                let s = pos;
                skip_leb(body, &mut pos, 5)?;
                st.loc.extend_from_slice(&body[s..pos]);
            }
            0x41 => {
                let s = pos;
                skip_leb(body, &mut pos, 5)?;
                st.con.extend_from_slice(&body[s..pos]);
            }
            0x42 => {
                let s = pos;
                skip_leb(body, &mut pos, 10)?;
                st.oth.extend_from_slice(&body[s..pos]);
            }
            0x0E => {
                let s = pos;
                let n = skip_leb(body, &mut pos, 5)? as usize;
                if n > 16_384 {
                    return None;
                }
                for _ in 0..=n {
                    skip_leb(body, &mut pos, 5)?;
                }
                st.oth.extend_from_slice(&body[s..pos]);
            }
            0x11 => {
                let s = pos;
                skip_leb(body, &mut pos, 5)?;
                skip_leb(body, &mut pos, 5)?;
                st.oth.extend_from_slice(&body[s..pos]);
            }
            0x28..=0x3E => {
                let sa = pos;
                skip_leb(body, &mut pos, 5)?;
                st.mal.extend_from_slice(&body[sa..pos]);
                let so = pos;
                skip_leb(body, &mut pos, 5)?;
                st.mof.extend_from_slice(&body[so..pos]);
            }
            0x43 => {
                let end = pos.checked_add(4)?;
                if end > body.len() { return None; }
                st.oth.extend_from_slice(&body[pos..end]);
                pos = end;
            }
            0x44 => {
                let end = pos.checked_add(8)?;
                if end > body.len() { return None; }
                st.oth.extend_from_slice(&body[pos..end]);
                pos = end;
            }
            0xFC => {
                let s = pos;
                let sub = skip_leb(body, &mut pos, 5)?;
                match sub {
                    0..=7 => {}
                    8 | 12 | 14 => {
                        skip_leb(body, &mut pos, 5)?;
                        skip_leb(body, &mut pos, 5)?;
                    }
                    9..=11 | 13 | 15..=17 => {
                        skip_leb(body, &mut pos, 5)?;
                    }
                    _ => return None,
                }
                st.oth.extend_from_slice(&body[s..pos]);
            }
            _ => return None,
        }
    }
    None
}

fn wasm_v2_forward(input: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if input.len() < 12 || &input[0..8] != b"\0asm\x01\0\0\0" {
        return None;
    }
    let mut pos = 8usize;
    let mut code_span: Option<(usize, usize)> = None;
    while pos < input.len() {
        let sec_id = input[pos];
        pos += 1;
        let sec_len = skip_leb(input, &mut pos, 5)? as usize;
        let sec_end = pos.checked_add(sec_len)?;
        if sec_end > input.len() {
            return None;
        }
        if sec_id == 10 {
            code_span = Some((pos, sec_end));
            break;
        }
        pos = sec_end;
    }
    let (cs, ce) = code_span?;
    let sec = &input[cs..ce];
    let mut sp = 0usize;
    let count = skip_leb(sec, &mut sp, 5)? as usize;
    if count == 0 || count > 262_144 {
        return None;
    }
    let count_hdr_len = sp;

    let mut st = WasmStreams::with_cap(sec.len());
    let mut raw_bodies = Vec::new();
    let mut raw_fns: Vec<(usize, usize)> = Vec::new();
    let mut noncanon: Vec<(usize, Vec<u8>)> = Vec::new();

    for fi in 0..count {
        let bsz_start = sp;
        let bsz = skip_leb(sec, &mut sp, 5)? as usize;
        let bsz_hdr = &sec[bsz_start..sp];
        let body_end = sp.checked_add(bsz)?;
        if body_end > sec.len() {
            return None;
        }
        let body = &sec[sp..body_end];
        sp = body_end;
        if !is_canonical_u32_leb(bsz_hdr, bsz as u32) {
            noncanon.push((fi, bsz_hdr.to_vec()));
        }
        let mark = st.lens();
        let mut lp = 0usize;
        let ok_locals = (|| -> Option<()> {
            let n_decl = skip_leb(body, &mut lp, 5)? as usize;
            if n_decl > 16_384 { return None; }
            for _ in 0..n_decl {
                skip_leb(body, &mut lp, 5)?;
                lp = lp.checked_add(1)?;
                if lp > body.len() { return None; }
            }
            Some(())
        })();
        if ok_locals.is_some() && split_wasm_expr_v2(&body[lp..], &mut st).is_some() {
            st.lmt.extend_from_slice(&body[..lp]);
        } else {
            st.truncate(mark);
            raw_fns.push((fi, body.len()));
            raw_bodies.extend_from_slice(body);
        }
    }
    if sp != sec.len() || raw_fns.len() * 4 > count || st.ops.len() < MIN_SITES {
        return None;
    }

    let mut meta = Vec::with_capacity(96 + raw_fns.len() * 6 + noncanon.len() * 6);
    meta.push(MODE_WASM_V2);
    write_varint(&mut meta, cs as u64);
    write_varint(&mut meta, ce as u64);
    write_varint(&mut meta, count_hdr_len as u64);
    meta.extend_from_slice(&sec[..count_hdr_len]);
    write_varint(&mut meta, count as u64);
    for l in st.lens() {
        write_varint(&mut meta, l as u64);
    }
    write_varint(&mut meta, raw_bodies.len() as u64);
    write_varint(&mut meta, raw_fns.len() as u64);
    for (fi, blen) in &raw_fns {
        write_varint(&mut meta, *fi as u64);
        write_varint(&mut meta, *blen as u64);
    }
    write_varint(&mut meta, noncanon.len() as u64);
    for (fi, hdr) in &noncanon {
        write_varint(&mut meta, *fi as u64);
        write_varint(&mut meta, hdr.len() as u64);
        meta.extend_from_slice(hdr);
    }
    // Reject if metadata overhead exceeds 2% of code section.
    if meta.len() * 50 > sec.len() && meta.len() > 256 {
        return None;
    }

    let mut transformed = Vec::with_capacity(input.len());
    transformed.extend_from_slice(&input[..cs]);
    transformed.extend_from_slice(&st.ops);
    transformed.extend_from_slice(&st.loc);
    transformed.extend_from_slice(&st.con);
    transformed.extend_from_slice(&st.cal);
    transformed.extend_from_slice(&st.mal);
    transformed.extend_from_slice(&st.mof);
    transformed.extend_from_slice(&st.oth);
    transformed.extend_from_slice(&st.lmt);
    transformed.extend_from_slice(&raw_bodies);
    transformed.extend_from_slice(&input[ce..]);
    Some((transformed, meta))
}

#[inline]
fn copy_leb_checked(src: &[u8], pos: &mut usize, max_bytes: usize, out: &mut Vec<u8>) -> Result<u64, String> {
    let b0 = *src.get(*pos).ok_or_else(|| "wasm2 leb underrun".to_string())?;
    if b0 < 0x80 {
        *pos += 1;
        out.push(b0);
        return Ok(b0 as u64);
    }
    let mut v = (b0 & 0x7F) as u64;
    let mut shift = 7u32;
    *pos += 1;
    out.push(b0);
    for _ in 1..max_bytes {
        let b = *src.get(*pos).ok_or_else(|| "wasm2 leb underrun".to_string())?;
        *pos += 1;
        out.push(b);
        v |= ((b & 0x7F) as u64) << shift;
        if b < 0x80 {
            return Ok(v);
        }
        shift += 7;
        if shift >= 64 {
            return Err("wasm2 leb overflow".to_string());
        }
    }
    Err("wasm2 leb too long".to_string())
}

#[inline]
fn copy_leb_skip(src: &[u8], pos: &mut usize, max_bytes: usize, out: &mut Vec<u8>) -> Result<(), String> {
    let b0 = *src.get(*pos).ok_or_else(|| "wasm2 leb underrun".to_string())?;
    *pos += 1;
    out.push(b0);
    if b0 < 0x80 {
        return Ok(());
    }
    for _ in 1..max_bytes {
        let b = *src.get(*pos).ok_or_else(|| "wasm2 leb underrun".to_string())?;
        *pos += 1;
        out.push(b);
        if b < 0x80 {
            return Ok(());
        }
    }
    Err("wasm2 leb too long".to_string())
}

fn wasm_v2_inverse(transformed: &[u8], meta: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut mp = 1usize;
    let cs = read_len(meta, &mut mp)?;
    let ce = read_len(meta, &mut mp)?;
    if cs > ce || ce > expected_len {
        return Err("wasm2 code span OOB".to_string());
    }
    let chdr_len = read_len(meta, &mut mp)?;
    let chdr = take_slice(meta, &mut mp, chdr_len)?;
    let count = read_len(meta, &mut mp)?;
    if count == 0 || count > 262_144 {
        return Err("wasm2 func count".to_string());
    }
    let mut slens = [0usize; 8];
    let mut mid_len = 0usize;
    for slot in &mut slens {
        *slot = read_len(meta, &mut mp)?;
        mid_len = mid_len.checked_add(*slot).ok_or_else(|| "wasm2 mid ovf".to_string())?;
    }
    let raw_len = read_len(meta, &mut mp)?;
    mid_len = mid_len.checked_add(raw_len).ok_or_else(|| "wasm2 mid2 ovf".to_string())?;
    let n_raw = read_len(meta, &mut mp)?;
    if n_raw > count || n_raw > (meta.len() - mp) / 2 {
        return Err("wasm2 raw count".to_string());
    }
    let mut raw_fns = Vec::with_capacity(n_raw);
    let mut prev_fi: Option<usize> = None;
    for _ in 0..n_raw {
        let fi = read_len(meta, &mut mp)?;
        let blen = read_len(meta, &mut mp)?;
        if fi >= count || prev_fi.is_some_and(|p| fi <= p) {
            return Err("wasm2 raw fn order".to_string());
        }
        prev_fi = Some(fi);
        raw_fns.push((fi, blen));
    }
    let n_nc = read_len(meta, &mut mp)?;
    if n_nc > count || n_nc > (meta.len() - mp) / 2 {
        return Err("wasm2 noncanon count".to_string());
    }
    let mut noncanon = Vec::with_capacity(n_nc);
    let mut prev_nc: Option<usize> = None;
    for _ in 0..n_nc {
        let fi = read_len(meta, &mut mp)?;
        let hlen = read_len(meta, &mut mp)?;
        if fi >= count || hlen > 5 || prev_nc.is_some_and(|p| fi <= p) {
            return Err("wasm2 noncanon order".to_string());
        }
        prev_nc = Some(fi);
        noncanon.push((fi, take_slice(meta, &mut mp, hlen)?));
    }
    if mp != meta.len() {
        return Err("wasm2 trailing meta".to_string());
    }

    let suffix_len = expected_len - ce;
    let need_t = cs
        .checked_add(mid_len)
        .and_then(|v| v.checked_add(suffix_len))
        .ok_or_else(|| "wasm2 len ovf".to_string())?;
    if transformed.len() != need_t {
        return Err("wasm2 transformed len mismatch".to_string());
    }
    let mut tp = cs;
    let ops_all = take_slice(transformed, &mut tp, slens[0])?;
    let loc_all = take_slice(transformed, &mut tp, slens[1])?;
    let con_all = take_slice(transformed, &mut tp, slens[2])?;
    let cal_all = take_slice(transformed, &mut tp, slens[3])?;
    let mal_all = take_slice(transformed, &mut tp, slens[4])?;
    let mof_all = take_slice(transformed, &mut tp, slens[5])?;
    let oth_all = take_slice(transformed, &mut tp, slens[6])?;
    let lmt_all = take_slice(transformed, &mut tp, slens[7])?;
    let raw_all = take_slice(transformed, &mut tp, raw_len)?;
    let suffix = &transformed[tp..];

    let mut out = Vec::with_capacity(expected_len);
    out.extend_from_slice(&transformed[..cs]);
    out.extend_from_slice(chdr);

    let (mut p_op, mut p_loc, mut p_con, mut p_cal) = (0usize, 0usize, 0usize, 0usize);
    let (mut p_mal, mut p_mof, mut p_oth, mut p_lmt, mut p_raw) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut ri, mut ni) = (0usize, 0usize);
    let mut body = Vec::with_capacity(256);

    for fi in 0..count {
        body.clear();
        if ri < raw_fns.len() && raw_fns[ri].0 == fi {
            let blen = raw_fns[ri].1;
            ri += 1;
            let r = take_slice(raw_all, &mut p_raw, blen)?;
            body.extend_from_slice(r);
        } else {
            let n_decl = copy_leb_checked(lmt_all, &mut p_lmt, 5, &mut body)? as usize;
            if n_decl > 16_384 {
                return Err("wasm2 local decl count".to_string());
            }
            for _ in 0..n_decl {
                copy_leb_checked(lmt_all, &mut p_lmt, 5, &mut body)?;
                let vt = *lmt_all.get(p_lmt).ok_or_else(|| "wasm2 local type trunc".to_string())?;
                p_lmt += 1;
                body.push(vt);
            }
            let mut depth = 1u32;
            while let Some(&op) = ops_all.get(p_op) {
                p_op += 1;
                body.push(op);
                match op {
                    0x20..=0x26 => copy_leb_skip(loc_all, &mut p_loc, 5, &mut body)?,
                    0x41 => copy_leb_skip(con_all, &mut p_con, 5, &mut body)?,
                    0x28..=0x3E => {
                        copy_leb_skip(mal_all, &mut p_mal, 5, &mut body)?;
                        copy_leb_skip(mof_all, &mut p_mof, 5, &mut body)?;
                    }
                    0x00 | 0x01 | 0x05 | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 => {}
                    0x0B => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    0x02..=0x04 => {
                        depth = depth.checked_add(1).ok_or_else(|| "wasm2 depth ovf".to_string())?;
                        copy_leb_skip(oth_all, &mut p_oth, 5, &mut body)?;
                    }
                    0x0C | 0x0D | 0x3F | 0x40 => copy_leb_skip(oth_all, &mut p_oth, 5, &mut body)?,
                    0x10 => copy_leb_skip(cal_all, &mut p_cal, 5, &mut body)?,
                    0x42 => copy_leb_skip(oth_all, &mut p_oth, 10, &mut body)?,
                    0x0E => {
                        let n = copy_leb_checked(oth_all, &mut p_oth, 5, &mut body)? as usize;
                        if n > 16_384 {
                            return Err("wasm2 br_table too large".to_string());
                        }
                        for _ in 0..=n {
                            copy_leb_skip(oth_all, &mut p_oth, 5, &mut body)?;
                        }
                    }
                    0x11 => {
                        copy_leb_skip(oth_all, &mut p_oth, 5, &mut body)?;
                        copy_leb_skip(oth_all, &mut p_oth, 5, &mut body)?;
                    }
                    0x43 => body.extend_from_slice(take_slice(oth_all, &mut p_oth, 4)?),
                    0x44 => body.extend_from_slice(take_slice(oth_all, &mut p_oth, 8)?),
                    0xFC => {
                        let sub = copy_leb_checked(oth_all, &mut p_oth, 5, &mut body)?;
                        match sub {
                            0..=7 => {}
                            8 | 12 | 14 => {
                                copy_leb_skip(oth_all, &mut p_oth, 5, &mut body)?;
                                copy_leb_skip(oth_all, &mut p_oth, 5, &mut body)?;
                            }
                            9..=11 | 13 | 15..=17 => {
                                copy_leb_skip(oth_all, &mut p_oth, 5, &mut body)?;
                            }
                            _ => return Err("wasm2 bad 0xFC sub-op".to_string()),
                        }
                    }
                    _ => return Err("wasm2 bad opcode".to_string()),
                }
            }
            if depth != 0 {
                return Err("wasm2 ops underrun".to_string());
            }
        }
        if ni < noncanon.len() && noncanon[ni].0 == fi {
            out.extend_from_slice(noncanon[ni].1);
            ni += 1;
        } else {
            write_varint(&mut out, body.len() as u64);
        }
        out.extend_from_slice(&body);
    }
    if p_op != ops_all.len() || p_loc != loc_all.len() || p_con != con_all.len()
        || p_cal != cal_all.len() || p_mal != mal_all.len() || p_mof != mof_all.len()
        || p_oth != oth_all.len() || p_lmt != lmt_all.len() || p_raw != raw_all.len()
        || ri != raw_fns.len() || ni != noncanon.len() || out.len() != ce
    {
        return Err("wasm2 stream cursor mismatch".to_string());
    }
    out.extend_from_slice(suffix);
    if out.len() != expected_len {
        return Err("wasm2 final len mismatch".to_string());
    }
    Ok(out)
}

// ---------- public API ----------

/// Fast L3 variant: uses E8/E9-only SWAR on x86-64 (~7.5 GB/s vs ~2.5 GB/s extended RIP-rel).
/// Wire-compatible with `inverse()` (`ext_flag = 0`).
pub fn forward_fast(input: &[u8], mode: u8) -> Option<(Vec<u8>, Vec<u8>)> {
    if mode == MODE_X86 {
        return forward_x86_inner(input, false);
    }
    forward(input, mode)
}

fn forward_x86_inner(input: &[u8], allow_extended: bool) -> Option<(Vec<u8>, Vec<u8>)> {
    if input.len() < MIN_BINARY_LEN {
        return None;
    }
    let ranges = match detect_exec(input) {
        Some((det, r)) if det == MODE_X86 && !r.is_empty() => r,
        _ => vec![(0, input.len())],
    };
    let section_verified = allow_extended && !(ranges.len() == 1 && ranges[0] == (0, input.len()));
    let mut out = input.to_vec();
    let mut hits = 0usize;
    for &(s, e) in &ranges {
        hits += apply_x86_range(&mut out[s..e], s, section_verified, true);
    }
    if hits < MIN_SITES {
        return None;
    }
    let mut meta = Vec::with_capacity(2 + ranges.len() * 8);
    meta.push(MODE_X86);
    meta.push(section_verified as u8);
    write_varint(&mut meta, ranges.len() as u64);
    for (s, e) in ranges {
        write_varint(&mut meta, s as u64);
        write_varint(&mut meta, (e - s) as u64);
    }
    Some((out, meta))
}

pub fn forward(input: &[u8], mode: u8) -> Option<(Vec<u8>, Vec<u8>)> {
    if input.len() < MIN_BINARY_LEN {
        return None;
    }
    if mode == MODE_WASM {
        return wasm_forward(input);
    }
    if mode == MODE_WASM_V2 {
        return wasm_v2_forward(input);
    }
    if mode == MODE_X86 {
        return forward_x86_inner(input, true);
    }
    if !matches!(mode, MODE_ARM64 | MODE_RISCV) {
        return None;
    }
    let ranges = match detect_exec(input) {
        Some((det, r)) if det == mode && !r.is_empty() => r,
        _ => vec![(0, input.len())],
    };
    // Only use extended RIP-relative/Jcc transforms inside verified executable sections.
    let section_verified = !(ranges.len() == 1 && ranges[0] == (0, input.len()));
    let mut out = input.to_vec();
    let mut hits = 0usize;
    for &(s, e) in &ranges {
        hits += match mode {
            MODE_X86 => apply_x86_range(&mut out[s..e], s, section_verified, true),
            MODE_ARM64 => apply_arm64_range(&mut out[s..e], s, true),
            MODE_RISCV => apply_riscv_range(&mut out[s..e], s, true),
            _ => 0,
        };
    }
    if hits < MIN_SITES {
        return None;
    }
    let mut meta = Vec::with_capacity(2 + ranges.len() * 8);
    meta.push(mode);
    meta.push(section_verified as u8);
    write_varint(&mut meta, ranges.len() as u64);
    for (s, e) in ranges {
        write_varint(&mut meta, s as u64);
        write_varint(&mut meta, (e - s) as u64);
    }
    Some((out, meta))
}

fn parse_fixed_meta(meta: &[u8], expected_len: usize) -> Result<(u8, u8, Vec<(usize, usize)>), String> {
    let mode = *meta.first().ok_or_else(|| "empty bcj meta".to_string())?;
    if !matches!(mode, MODE_X86 | MODE_ARM64 | MODE_RISCV) {
        return Err("bcj mode does not support fixed-length inverse".to_string());
    }
    let mut pos = 1usize;
    let ext_flag = *meta.get(pos).ok_or_else(|| "trunc bcj flags".to_string())?;
    pos += 1;
    if ext_flag > 1 {
        return Err("invalid bcj flags".to_string());
    }
    let count = read_len(meta, &mut pos)?;
    if count == 0 || count > MAX_RANGES {
        return Err("invalid bcj range count".to_string());
    }
    let mut prev_end = 0usize;
    let mut ranges = Vec::with_capacity(count);
    for _ in 0..count {
        let s = read_len(meta, &mut pos)?;
        let len = read_len(meta, &mut pos)?;
        let e = s.checked_add(len).ok_or_else(|| "bcj range overflow".to_string())?;
        if len == 0 || s < prev_end || e > expected_len {
            return Err("invalid or overlapping bcj range".to_string());
        }
        prev_end = e;
        ranges.push((s, e));
    }
    if pos != meta.len() {
        return Err("trailing bytes in bcj meta".to_string());
    }
    Ok((mode, ext_flag, ranges))
}

/// Zero-copy in-place inverse for fixed-length BCJ modes (`MODE_X86 = 1`, `MODE_ARM64 = 2`,
/// `MODE_RISCV = 4`). Rejects variable-length WASM modes (`3`, `5`).
pub fn inverse_in_place(buf: &mut [u8], meta: &[u8]) -> Result<(), String> {
    let (mode, ext_flag, ranges) = parse_fixed_meta(meta, buf.len())?;
    for (s, e) in ranges {
        match mode {
            MODE_X86 => {
                apply_x86_range(&mut buf[s..e], s, ext_flag != 0, false);
            }
            MODE_ARM64 => {
                apply_arm64_range(&mut buf[s..e], s, false);
            }
            MODE_RISCV => {
                apply_riscv_range(&mut buf[s..e], s, false);
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

pub fn inverse(transformed: &[u8], meta: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mode = *meta.first().ok_or_else(|| "empty bcj meta".to_string())?;
    if mode == MODE_WASM {
        return wasm_inverse(transformed, meta, expected_len);
    }
    if mode == MODE_WASM_V2 {
        return wasm_v2_inverse(transformed, meta, expected_len);
    }
    if !matches!(mode, MODE_X86 | MODE_ARM64 | MODE_RISCV) {
        return Err("unknown bcj mode".to_string());
    }
    if transformed.len() != expected_len {
        return Err("bcj length mismatch".to_string());
    }
    let mut out = transformed.to_vec();
    inverse_in_place(&mut out, meta)?;
    Ok(out)
}
