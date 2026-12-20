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
        while i + 5 <= len {
            while i + 8 <= len {
                let w = u64::from_le_bytes(slice[i..i + 8].try_into().unwrap());
                let z = (w & 0xFEFE_FEFE_FEFE_FEFE) ^ 0xE8E8_E8E8_E8E8_E8E8;
                let m = z.wrapping_sub(LO) & !z & HI;
                if m != 0 {
                    i += (m.trailing_zeros() >> 3) as usize;
                    break;
                }
                i += 8;
            }
            if i + 5 > len {
                break;
            }
            let b = slice[i];
            if b == 0xE8 || b == 0xE9 {
                let v = u32::from_le_bytes([slice[i + 1], slice[i + 2], slice[i + 3], slice[i + 4]]);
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
        // SWAR scan 8 bytes at a time, draining all candidate trigger bits inside the word
        // without reloading `u64` on non-matching REX prefixes.
        let (base_i, mut m) = loop {
            if i + 8 > len {
                break (i, 0u64);
            }
            let w = u64::from_le_bytes(slice[i..i + 8].try_into().unwrap());
            let z0 = (w & 0xFEFE_FEFE_FEFE_FEFE) ^ 0xE8E8_E8E8_E8E8_E8E8;
            let z1 = w ^ 0x0F0F_0F0F_0F0F_0F0F;
            let z2 = (w & 0xF0F0_F0F0_F0F0_F0F0) ^ 0x4040_4040_4040_4040;
            let mask = ((z0.wrapping_sub(LO) & !z0)
                | (z1.wrapping_sub(LO) & !z1)
                | (z2.wrapping_sub(LO) & !z2))
                & HI;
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
    let align_off = (4 - (base & 3)) & 3;
    if align_off >= slice.len() {
        return 0;
    }
    let work = &mut slice[align_off..];
    let abs_base = base + align_off;
    let words = work.len() / 4;
    let mut hits = 0usize;
    for w in 0..words {
        let o = w * 4;
        let insn = u32::from_le_bytes(work[o..o + 4].try_into().unwrap());
        let op6 = insn & 0xFC00_0000;
        let byte_off = abs_base + o;
        let patched = if op6 == 0x9400_0000 {
            // BL: 26-bit PC-relative word offset.
            let pc_word = (byte_off >> 2) as u32;
            let imm26 = insn & 0x03FF_FFFF;
            let n = if encode {
                imm26.wrapping_add(pc_word)
            } else {
                imm26.wrapping_sub(pc_word)
            } & 0x03FF_FFFF;
            hits += 1;
            op6 | n
        } else if (insn & 0x9F00_0000) == 0x9000_0000 {
            // ADRP: 21-bit signed page delta split across immlo (30:29) and immhi (23:5).
            let pc_page = (byte_off >> 12) as u32;
            let immlo = (insn >> 29) & 3;
            let immhi = (insn >> 5) & 0x7FFFF;
            let imm21 = (immhi << 2) | immlo;
            let n = if encode {
                imm21.wrapping_add(pc_page)
            } else {
                imm21.wrapping_sub(pc_page)
            } & 0x001F_FFFF;
            hits += 1;
            (insn & !0x60FF_FFE0) | ((n & 3) << 29) | (((n >> 2) & 0x7FFFF) << 5)
        } else {
            continue;
        };
        work[o..o + 4].copy_from_slice(&patched.to_le_bytes());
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

// ---------- public API ----------

pub fn forward(input: &[u8], mode: u8) -> Option<(Vec<u8>, Vec<u8>)> {
    if input.len() < MIN_BINARY_LEN {
        return None;
    }
    if mode == MODE_WASM {
        return wasm_forward(input);
    }
    if !matches!(mode, MODE_X86 | MODE_ARM64 | MODE_RISCV) {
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

pub fn inverse(transformed: &[u8], meta: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mode = *meta.first().ok_or_else(|| "empty bcj meta".to_string())?;
    if mode == MODE_WASM {
        return wasm_inverse(transformed, meta, expected_len);
    }
    if !matches!(mode, MODE_X86 | MODE_ARM64 | MODE_RISCV) {
        return Err("unknown bcj mode".to_string());
    }
    if transformed.len() != expected_len {
        return Err("bcj length mismatch".to_string());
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
    let mut out = transformed.to_vec();
    for (s, e) in ranges {
        match mode {
            MODE_X86 => {
                apply_x86_range(&mut out[s..e], s, ext_flag != 0, false);
            }
            MODE_ARM64 => {
                apply_arm64_range(&mut out[s..e], s, false);
            }
            MODE_RISCV => {
                apply_riscv_range(&mut out[s..e], s, false);
            }
            _ => unreachable!(),
        }
    }
    Ok(out)
}
