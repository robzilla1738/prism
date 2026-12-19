//! LSB-first bit I/O with 64-bit refills.

pub struct BitWriter {
    buf: Vec<u8>,
    pos: usize,
    acc: u64,
    n: u32,
}

impl BitWriter {
    pub fn with_capacity(cap: usize) -> Self {
        BitWriter { buf: vec![0u8; cap.max(64) + 16], pos: 0, acc: 0, n: 0 }
    }

    /// Appends `nb` (<= 56) low bits of `v`.
    #[inline(always)]
    pub fn put(&mut self, v: u64, nb: u32) {
        debug_assert!(nb <= 56);
        debug_assert!(nb == 64 || v >> nb == 0);
        self.acc |= v << self.n;
        self.n += nb;
        if self.n >= 32 {
            self.flush32();
        }
    }

    /// Appends `nb` low bits of `v` without flushing. The caller calls
    /// `flush` before more than 56 bits are pending.
    #[inline(always)]
    pub fn add(&mut self, v: u64, nb: u32) {
        debug_assert!(self.n + nb <= 56);
        self.acc |= v << self.n;
        self.n += nb;
    }

    /// Writes out every whole pending byte.
    #[inline(always)]
    pub fn flush(&mut self) {
        self.flush32();
    }

    #[inline(always)]
    fn flush32(&mut self) {
        if self.pos + 8 > self.buf.len() {
            let new_len = self.buf.len() * 2;
            self.buf.resize(new_len, 0);
        }
        // SAFETY: pos + 8 <= buf.len() was ensured just above
        unsafe { core::ptr::write_unaligned(self.buf.as_mut_ptr().add(self.pos) as *mut u64, self.acc.to_le()) };
        let bytes = (self.n >> 3) as usize;
        self.pos += bytes;
        // n < 64 here, so bytes <= 7 and the shift is in range
        self.acc >>= bytes * 8;
        self.n &= 7;
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.flush32();
        if self.n > 0 {
            if self.pos + 8 > self.buf.len() {
                self.buf.resize(self.pos + 8, 0);
            }
            self.buf[self.pos] = self.acc as u8;
            self.pos += 1;
        }
        self.buf.truncate(self.pos);
        self.buf
    }
}

pub struct BitReader<'a> {
    data: &'a [u8],
    pub(crate) pos: usize,
    pub acc: u64,
    pub n: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut r = BitReader { data, pos: 0, acc: 0, n: 0 };
        r.refill();
        r
    }

    /// After a refill at least 56 bits are buffered (zeros past the end).
    #[inline(always)]
    pub fn refill(&mut self) {
        if self.pos + 8 <= self.data.len() {
            let mut b = [0u8; 8];
            b.copy_from_slice(&self.data[self.pos..self.pos + 8]);
            let v = u64::from_le_bytes(b);
            self.acc |= v << self.n;
            self.pos += ((63 - self.n) >> 3) as usize;
            self.n |= 56;
        } else {
            self.refill_slow();
        }
    }

    #[cold]
    fn refill_slow(&mut self) {
        while self.n <= 56 {
            let b = if self.pos < self.data.len() { self.data[self.pos] } else { 0 };
            self.acc |= (b as u64) << self.n;
            self.pos += 1;
            self.n += 8;
        }
    }

    #[inline(always)]
    pub fn peek(&self, nb: u32) -> u64 {
        self.acc & ((1u64 << nb) - 1)
    }

    #[inline(always)]
    pub fn consume(&mut self, nb: u32) {
        self.acc >>= nb;
        self.n -= nb;
    }

    #[inline(always)]
    pub fn get(&mut self, nb: u32) -> u64 {
        let v = self.peek(nb);
        self.consume(nb);
        v
    }

    /// A reader positioned `bit` bits into `data` (may lie past the end; it
    /// then reads zeros and `in_bounds` reports the overrun).
    pub fn at(data: &'a [u8], bit: usize) -> Self {
        let mut r = BitReader { data, pos: bit >> 3, acc: 0, n: 0 };
        r.refill();
        r.consume((bit & 7) as u32);
        r
    }

    /// True if no more bits were consumed than the stream holds.
    pub fn in_bounds(&self) -> bool {
        (self.pos as u64) * 8 - (self.n as u64) <= (self.data.len() as u64) * 8
    }
}
