//! Prism LZX (`.pzs` version 3): an LZ77 + Huffman stream codec built for
//! fast, table-driven decoding.
//!
//! Frame:
//! ```text
//! frame  := "PZS" 0x03  window_log:u8  flags:u8  content_size:varint  block*
//! block  := header:varint  body
//! header := (size << 3) | (last << 2) | type     type: 0 raw, 1 rle, 2 compressed
//! ```
//! A compressed block holds up to 1 MiB of output (`raw_size` varint
//! first), a literal section and a sequence section. Matches may reach back
//! `1 << window_log` bytes into earlier blocks.
//!
//! With flag bit 0 set the frame is segmented, so it can be encoded and
//! decoded on several threads:
//! ```text
//! after content_size: seg_log:u8  seg_csize:varint * nseg  (block* last)*nseg
//! ```
//! Segment k holds output bytes `k << seg_log ..` and its matches stay
//! inside it. Every segment but the last ends with a raw block of at least
//! 64 bytes, so a decoder's wild copies in one segment never reach the next.

pub mod bits;
pub mod huff;
pub mod seq;
pub mod enc;
pub mod dec;
pub mod opt;
pub mod text;
pub mod table;
pub mod raster;
pub mod v7;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Corrupt(&'static str),
    TooLarge,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Corrupt(s) => write!(f, "corrupt LZX stream: {s}"),
            Error::TooLarge => write!(f, "LZX stream exceeds size limit"),
        }
    }
}
impl std::error::Error for Error {}

pub const MAGIC: [u8; 4] = *b"PZS\x03";
/// Largest block the decoder takes (raw bytes).
pub const BLOCK_MAX: usize = 1024 * 1024;
/// Unit the encoder parses in. Neighbouring chunks are coded as one block
/// (up to BLOCK_MAX) when that comes out smaller, which pays on highly
/// repetitive data, where each chunk codes to a few hundred bytes and
/// table headers would otherwise be a large share.
pub const BLOCK_CHUNK: usize = 128 * 1024;
pub const MIN_WINDOW_LOG: u8 = 10;
pub const MAX_WINDOW_LOG: u8 = 30;
/// Frame flag: the frame is split into independently decodable segments.
pub const FLAG_SEGMENTED: u8 = 1;
/// Allowed segment sizes, as a power of two.
pub const SEG_LOG_MIN: u32 = 17;
pub const SEG_LOG_MAX: u32 = 30;

pub fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, Error> {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let b = *data.get(*pos).ok_or(Error::Corrupt("truncated varint"))?;
        *pos += 1;
        if shift >= 64 || (shift == 63 && b > 1) {
            return Err(Error::Corrupt("varint overflow"));
        }
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
        shift += 7;
    }
}

/// Asks Linux to back a large output buffer with 2 MiB pages where the
/// system allows it (transparent huge pages in "madvise" mode, the default
/// on many distributions). A fresh buffer is otherwise filled one 4 KiB
/// page fault at a time, which costs a large share of the decode time for
/// big outputs. Only a hint: any error is ignored and nothing else changes.
#[inline]
pub(crate) fn hint_huge_pages(p: *mut u8, len: usize) {
    hint_huge_pages_min(p, len, 8 << 20)
}

/// As `hint_huge_pages`, for buffers of at least `min` bytes.
#[inline]
pub(crate) fn hint_huge_pages_min(p: *mut u8, len: usize, min: usize) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let min_len = min;
        const HUGE: usize = 2 << 20;
        if len < min_len {
            return;
        }
        let start = (p as usize + HUGE - 1) & !(HUGE - 1);
        let end = (p as usize + len) & !(HUGE - 1);
        if end <= start {
            return;
        }
        const SYS_MADVISE: usize = 28;
        const MADV_HUGEPAGE: usize = 14;
        // SAFETY: madvise only changes how the kernel backs these pages,
        // which lie inside the buffer we own; it reads or writes no memory
        unsafe {
            core::arch::asm!(
                "syscall",
                inlateout("rax") SYS_MADVISE => _,
                in("rdi") start,
                in("rsi") end - start,
                in("rdx") MADV_HUGEPAGE,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = (p, len, min);
}

/// A fixed-size table for the match finders, allocated on a 2 MiB
/// boundary and marked for huge pages where the system gives them on
/// request (as with Linux's madvise mode): the finders hit their tables at
/// random, so with 4 KiB pages nearly every access would also miss the TLB.
pub(crate) struct Table<T: Copy> {
    ptr: core::ptr::NonNull<T>,
    len: usize,
}

// SAFETY: a Table owns its memory like a Box<[T]>
unsafe impl<T: Copy + Send> Send for Table<T> {}
unsafe impl<T: Copy + Sync> Sync for Table<T> {}

impl<T: Copy> Table<T> {
    const ALIGN: usize = 2 << 20;

    fn layout(n: usize) -> core::alloc::Layout {
        let size = n.checked_mul(core::mem::size_of::<T>()).expect("table size");
        // tables under 1 MiB gain little and are left as they are; larger
        // ones are rounded up to whole huge pages
        let (size, align) = if size >= (1 << 20) { (size.next_multiple_of(Self::ALIGN), Self::ALIGN) } else { (size, core::mem::align_of::<T>()) };
        core::alloc::Layout::from_size_align(size, align.max(core::mem::align_of::<T>())).expect("table layout")
    }

    pub(crate) fn new(n: usize, v: T) -> Table<T> {
        if n == 0 || core::mem::size_of::<T>() == 0 {
            return Table::empty();
        }
        let layout = Self::layout(n);
        // SAFETY: the layout has a non-zero size
        let p = unsafe { std::alloc::alloc(layout) } as *mut T;
        let Some(ptr) = core::ptr::NonNull::new(p) else { std::alloc::handle_alloc_error(layout) };
        if layout.size() >= (1 << 20) {
            hint_huge_pages_min(p as *mut u8, layout.size(), 1 << 20);
        }
        for i in 0..n {
            // SAFETY: i < n, inside the allocation
            unsafe { p.add(i).write(v) };
        }
        Table { ptr, len: n }
    }

    pub(crate) fn empty() -> Table<T> {
        Table { ptr: core::ptr::NonNull::dangling(), len: 0 }
    }
}

impl<T: Copy> Drop for Table<T> {
    fn drop(&mut self) {
        if self.len > 0 && core::mem::size_of::<T>() > 0 {
            // SAFETY: allocated in `new` with this layout
            unsafe { std::alloc::dealloc(self.ptr.as_ptr() as *mut u8, Self::layout(self.len)) };
        }
    }
}

impl<T: Copy> core::ops::Deref for Table<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: len initialised elements (or a dangling pointer with len 0)
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> core::ops::DerefMut for Table<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and &mut self is unique
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

pub use dec::{decompress, decompress_into, decompress_into_mt, decompress_into_mt_limited};
pub use enc::{compress, compress_mt, compress_segmented, compress_with, parse_blocks, Params, Seq};
pub use v7::living;
