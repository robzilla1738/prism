//! Single-pass hardware-accelerated CRC32C (Castagnoli, poly `0x82F6_3B78`).
//!
//! Uses ARM64 `crc` instructions (`__crc32cd`/`__crc32cb`) or x86-64 SSE4.2
//! (`_mm_crc32_u64`/`_mm_crc32_u8`) with runtime detection, falling back to a
//! portable slice-by-8 lookup table. Standard check value:
//! `crc32c(b"123456789") == 0xE306_9283`.

const POLY: u32 = 0x82F6_3B78;

const CRC32C_SLICE: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ POLY } else { c >> 1 };
            b += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut j = 0;
        while j < 256 {
            let p = t[k - 1][j];
            t[k][j] = (p >> 8) ^ t[0][(p & 0xFF) as usize];
            j += 1;
        }
        k += 1;
    }
    t
};

const fn gf2_times(mat: &[u32; 32], mut v: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0;
    while v != 0 {
        if (v & 1) != 0 {
            sum ^= mat[i];
        }
        v >>= 1;
        i += 1;
    }
    sum
}

const fn gf2_square(mat: &[u32; 32]) -> [u32; 32] {
    let mut out = [0u32; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = gf2_times(mat, mat[i]);
        i += 1;
    }
    out
}

const fn gf2_mul(a: &[u32; 32], b: &[u32; 32]) -> [u32; 32] {
    let mut out = [0u32; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = gf2_times(a, b[i]);
        i += 1;
    }
    out
}

const fn make_zero_shift_mat(mut nbytes: usize) -> [u32; 32] {
    let mut base = [0u32; 32];
    let mut j = 0;
    while j < 32 {
        let c = 1u32 << j;
        base[j] = (c >> 8) ^ CRC32C_SLICE[0][(c & 0xFF) as usize];
        j += 1;
    }
    let mut res = [0u32; 32];
    let mut i = 0;
    while i < 32 {
        res[i] = 1u32 << i;
        i += 1;
    }
    while nbytes > 0 {
        if (nbytes & 1) != 0 {
            res = gf2_mul(&base, &res);
        }
        base = gf2_square(&base);
        nbytes >>= 1;
    }
    res
}

const STRIPE: usize = 4096;
const SHIFT_1: [u32; 32] = make_zero_shift_mat(STRIPE);
const SHIFT_2: [u32; 32] = make_zero_shift_mat(STRIPE * 2);

/// Portable slice-by-8 CRC32C update (pure safe Rust, reference implementation).
#[inline]
pub fn crc32c_update_portable(init: u32, data: &[u8]) -> u32 {
    let mut crc = !init;
    let t = &CRC32C_SLICE;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        crc = t[7][(w & 0xFF) as usize]
            ^ t[6][((w >> 8) & 0xFF) as usize]
            ^ t[5][((w >> 16) & 0xFF) as usize]
            ^ t[4][(w >> 24) as usize]
            ^ t[3][c[4] as usize]
            ^ t[2][c[5] as usize]
            ^ t[1][c[6] as usize]
            ^ t[0][c[7] as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc >> 8) ^ t[0][((crc ^ b as u32) & 0xFF) as usize];
    }
    !crc
}

/// Portable one-shot CRC32C.
#[inline]
pub fn crc32c_portable(data: &[u8]) -> u32 {
    crc32c_update_portable(0, data)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_update_arm64(init: u32, data: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32cb, __crc32cd, __crc32cw};
    let mut crc = !init;
    let mut p = data.as_ptr();
    let mut rem = data.len();
    // 3-way parallel CRC32C across 3 independent STRIPE-byte regions breaks the serial latency
    // chain on Apple Silicon / Neoverse (~3x throughput via GF(2) zero-shift combine).
    while rem >= STRIPE * 3 {
        let mut c0 = crc;
        let mut c1 = 0u32;
        let mut c2 = 0u32;
        let mut off = 0usize;
        while off < STRIPE {
            // SAFETY: rem >= 3 * STRIPE and off + 32 <= STRIPE keeps all loads strictly in bounds.
            unsafe {
                let p0 = p.add(off);
                let p1 = p0.add(STRIPE);
                let p2 = p1.add(STRIPE);
                c0 = __crc32cd(c0, core::ptr::read_unaligned(p0 as *const u64).to_le());
                c1 = __crc32cd(c1, core::ptr::read_unaligned(p1 as *const u64).to_le());
                c2 = __crc32cd(c2, core::ptr::read_unaligned(p2 as *const u64).to_le());
                c0 = __crc32cd(c0, core::ptr::read_unaligned(p0.add(8) as *const u64).to_le());
                c1 = __crc32cd(c1, core::ptr::read_unaligned(p1.add(8) as *const u64).to_le());
                c2 = __crc32cd(c2, core::ptr::read_unaligned(p2.add(8) as *const u64).to_le());
                c0 = __crc32cd(c0, core::ptr::read_unaligned(p0.add(16) as *const u64).to_le());
                c1 = __crc32cd(c1, core::ptr::read_unaligned(p1.add(16) as *const u64).to_le());
                c2 = __crc32cd(c2, core::ptr::read_unaligned(p2.add(16) as *const u64).to_le());
                c0 = __crc32cd(c0, core::ptr::read_unaligned(p0.add(24) as *const u64).to_le());
                c1 = __crc32cd(c1, core::ptr::read_unaligned(p1.add(24) as *const u64).to_le());
                c2 = __crc32cd(c2, core::ptr::read_unaligned(p2.add(24) as *const u64).to_le());
            }
            off += 32;
        }
        crc = gf2_times(&SHIFT_2, c0) ^ gf2_times(&SHIFT_1, c1) ^ c2;
        p = unsafe { p.add(STRIPE * 3) };
        rem -= STRIPE * 3;
    }
    while rem >= 32 {
        // SAFETY: rem >= 32 guarantees all four unaligned 8-byte loads are in bounds.
        let (w0, w1, w2, w3) = unsafe {
            (
                core::ptr::read_unaligned(p as *const u64),
                core::ptr::read_unaligned(p.add(8) as *const u64),
                core::ptr::read_unaligned(p.add(16) as *const u64),
                core::ptr::read_unaligned(p.add(24) as *const u64),
            )
        };
        crc = __crc32cd(crc, w0.to_le());
        crc = __crc32cd(crc, w1.to_le());
        crc = __crc32cd(crc, w2.to_le());
        crc = __crc32cd(crc, w3.to_le());
        p = unsafe { p.add(32) };
        rem -= 32;
    }
    while rem >= 8 {
        // SAFETY: rem >= 8.
        let w = unsafe { core::ptr::read_unaligned(p as *const u64) };
        crc = __crc32cd(crc, w.to_le());
        p = unsafe { p.add(8) };
        rem -= 8;
    }
    if rem >= 4 {
        // SAFETY: rem >= 4.
        let w = unsafe { core::ptr::read_unaligned(p as *const u32) };
        crc = __crc32cw(crc, w.to_le());
        p = unsafe { p.add(4) };
        rem -= 4;
    }
    while rem > 0 {
        // SAFETY: rem >= 1.
        crc = __crc32cb(crc, unsafe { *p });
        p = unsafe { p.add(1) };
        rem -= 1;
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_update_x86(init: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let mut crc = (!init) as u64;
    let mut p = data.as_ptr();
    let mut rem = data.len();
    while rem >= STRIPE * 3 {
        let mut c0 = crc;
        let mut c1 = 0u64;
        let mut c2 = 0u64;
        let mut off = 0usize;
        while off < STRIPE {
            // SAFETY: rem >= 3 * STRIPE and off + 32 <= STRIPE keeps all loads strictly in bounds.
            unsafe {
                let p0 = p.add(off);
                let p1 = p0.add(STRIPE);
                let p2 = p1.add(STRIPE);
                c0 = _mm_crc32_u64(c0, core::ptr::read_unaligned(p0 as *const u64).to_le());
                c1 = _mm_crc32_u64(c1, core::ptr::read_unaligned(p1 as *const u64).to_le());
                c2 = _mm_crc32_u64(c2, core::ptr::read_unaligned(p2 as *const u64).to_le());
                c0 = _mm_crc32_u64(c0, core::ptr::read_unaligned(p0.add(8) as *const u64).to_le());
                c1 = _mm_crc32_u64(c1, core::ptr::read_unaligned(p1.add(8) as *const u64).to_le());
                c2 = _mm_crc32_u64(c2, core::ptr::read_unaligned(p2.add(8) as *const u64).to_le());
                c0 = _mm_crc32_u64(c0, core::ptr::read_unaligned(p0.add(16) as *const u64).to_le());
                c1 = _mm_crc32_u64(c1, core::ptr::read_unaligned(p1.add(16) as *const u64).to_le());
                c2 = _mm_crc32_u64(c2, core::ptr::read_unaligned(p2.add(16) as *const u64).to_le());
                c0 = _mm_crc32_u64(c0, core::ptr::read_unaligned(p0.add(24) as *const u64).to_le());
                c1 = _mm_crc32_u64(c1, core::ptr::read_unaligned(p1.add(24) as *const u64).to_le());
                c2 = _mm_crc32_u64(c2, core::ptr::read_unaligned(p2.add(24) as *const u64).to_le());
            }
            off += 32;
        }
        crc = (gf2_times(&SHIFT_2, c0 as u32) ^ gf2_times(&SHIFT_1, c1 as u32) ^ c2 as u32) as u64;
        p = unsafe { p.add(STRIPE * 3) };
        rem -= STRIPE * 3;
    }
    while rem >= 32 {
        // SAFETY: rem >= 32 guarantees all four unaligned 8-byte loads are in bounds.
        let (w0, w1, w2, w3) = unsafe {
            (
                core::ptr::read_unaligned(p as *const u64),
                core::ptr::read_unaligned(p.add(8) as *const u64),
                core::ptr::read_unaligned(p.add(16) as *const u64),
                core::ptr::read_unaligned(p.add(24) as *const u64),
            )
        };
        crc = _mm_crc32_u64(crc, w0.to_le());
        crc = _mm_crc32_u64(crc, w1.to_le());
        crc = _mm_crc32_u64(crc, w2.to_le());
        crc = _mm_crc32_u64(crc, w3.to_le());
        p = unsafe { p.add(32) };
        rem -= 32;
    }
    while rem >= 8 {
        // SAFETY: rem >= 8.
        let w = unsafe { core::ptr::read_unaligned(p as *const u64) };
        crc = _mm_crc32_u64(crc, w.to_le());
        p = unsafe { p.add(8) };
        rem -= 8;
    }
    while rem > 0 {
        // SAFETY: rem >= 1.
        crc = _mm_crc32_u8(crc as u32, unsafe { *p }) as u64;
        p = unsafe { p.add(1) };
        rem -= 1;
    }
    !(crc as u32)
}

/// Hardware-accelerated streaming CRC32C update with portable fallback.
#[inline]
pub fn crc32c_update(init: u32, data: &[u8]) -> u32 {
    if data.is_empty() {
        return init;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: runtime feature check confirmed ARMv8 CRC instructions exist.
            return unsafe { crc32c_update_arm64(init, data) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sse4.2") {
            // SAFETY: runtime feature check confirmed SSE4.2 exists.
            return unsafe { crc32c_update_x86(init, data) };
        }
    }
    crc32c_update_portable(init, data)
}

/// Hardware-accelerated one-shot CRC32C.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

/// Streaming single-pass CRC32C hasher.
#[derive(Clone, Copy, Debug, Default)]
pub struct Crc32cHasher {
    state: u32,
}

impl Crc32cHasher {
    #[inline]
    pub fn new() -> Self {
        Self { state: 0 }
    }

    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.state = crc32c_update(self.state, data);
    }

    #[inline]
    pub fn finish(&self) -> u32 {
        self.state
    }
}
