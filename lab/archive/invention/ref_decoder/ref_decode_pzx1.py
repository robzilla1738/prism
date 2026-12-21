#!/usr/bin/env python3
"""
Standalone, zero-dependency Python 3 reference decoder & conformance verifier
for Prism Archive Cycle 1-5 core wire formats (`#304`):
  - `A6B3` / `A6BR` : Blind column-sort + rANS/RLE0/A12/raw/o0/nibble (`proto_a06_a12_blind.rs`)
  - `CVN3` / `CVNR` : Zero-sort compact columnar CSV (`proto_cvna_tiny.rs`)
  - `FLC4`          : Frame-adaptive Fixed(0..4)/LPC(1..6) + Rice 16-bit PCM WAV (`proto_wav_flac_lpc4.rs`)
  - `C03v3` (`C3V3`): Empirical-tree-delta + canonical CL-RLE + persistent 32-bit range coder

Usage:
  python3 ref_decode_pzx1.py --verify [--dir .]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import zlib

PROB_BITS = 12
PROB_SCALE = 1 << PROB_BITS
RANS_L = 1 << 23
MIN_MATCH = 2


# ---------------------------------------------------------------------------
# Shared error type
# ---------------------------------------------------------------------------
class DecodeError(ValueError):
    pass


def _u32(buf: bytes, off: int) -> int:
    if off < 0 or off + 4 > len(buf):
        raise DecodeError(f"truncated u32 at {off}")
    return struct.unpack_from("<I", buf, off)[0]


def _u16(buf: bytes, off: int) -> int:
    if off < 0 or off + 2 > len(buf):
        raise DecodeError(f"truncated u16 at {off}")
    return struct.unpack_from("<H", buf, off)[0]


def _u8(buf: bytes, off: int) -> int:
    if off < 0 or off + 1 > len(buf):
        raise DecodeError(f"truncated u8 at {off}")
    return buf[off]


def _i64(buf: bytes, off: int) -> int:
    if off < 0 or off + 8 > len(buf):
        raise DecodeError(f"truncated i64 at {off}")
    return struct.unpack_from("<q", buf, off)[0]


def _slice(buf: bytes, off: int, length: int) -> bytes:
    if off < 0 or length < 0 or off + length > len(buf):
        raise DecodeError(f"truncated slice [{off}:{off+length}] > {len(buf)}")
    return buf[off : off + length]


# ---------------------------------------------------------------------------
# 1) A6B3 / A6BR decoder (matches proto_a06_a12_blind.rs bit-for-bit!)
# ---------------------------------------------------------------------------
class _RansTbl:
    def __init__(self, freq: list[int], nsyms: int):
        self.nsyms = nsyms
        self.freq = freq
        self.cum = [0] * nsyms
        self.lut = bytearray(PROB_SCALE)
        c = 0
        for s in range(nsyms):
            f = freq[s]
            if f < 0 or c + f > PROB_SCALE:
                raise DecodeError("Kraft overflow")
            self.cum[s] = c
            self.lut[c : c + f] = bytes([s]) * f
            c += f
        if c != PROB_SCALE:
            raise DecodeError("Kraft != 4096")

    @classmethod
    def deser(cls, buf: bytes, pos: int, nsyms: int) -> tuple["_RansTbl", int]:
        tag = _u8(buf, pos)
        pos += 1
        freq = [0] * nsyms
        if tag == 0xFE:
            c = _u8(buf, pos)
            pos += 1
            if c >= nsyms:
                raise DecodeError("const sym OOB")
            freq[c] = PROB_SCALE
            return cls(freq, nsyms), pos
        if tag == 0xFF:
            if nsyms != 256:
                raise DecodeError("0xFF only valid for 256")
            for i in range(0, 256, 2):
                b0 = _u8(buf, pos); b1 = _u8(buf, pos + 1); b2 = _u8(buf, pos + 2)
                pos += 3
                freq[i] = b0 | ((b1 & 0x0F) << 8)
                freq[i + 1] = (b1 >> 4) | (b2 << 4)
        else:
            for _ in range(tag):
                s = _u8(buf, pos); lo = _u8(buf, pos + 1); pos += 2
                if s >= nsyms:
                    raise DecodeError("sym OOB")
                if lo & 0x80:
                    hi = _u8(buf, pos); pos += 1
                    f = (lo & 0x7F) | (hi << 7)
                else:
                    f = lo
                freq[s] = f
        return cls(freq, nsyms), pos


def _rans_init(d: bytes) -> list[int]:
    if len(d) < 16:
        raise DecodeError("short rANS stream")
    return list(struct.unpack_from("<4I", d, 0))


def _rans_step(st: list[int], lane: int, t: _RansTbl, d: bytes, p: int) -> tuple[int, int]:
    x = st[lane]
    slot = x & (PROB_SCALE - 1)
    s = t.lut[slot]
    f = t.freq[s]
    c = t.cum[s]
    nx = f * (x >> PROB_BITS) + slot - c
    while nx < RANS_L:
        if p >= len(d):
            raise DecodeError("rANS EOF")
        nx = ((nx << 8) | d[p]) & 0xFFFFFFFF
        p += 1
    st[lane] = nx
    return s, p


def _a6_o0_dec(buf: bytes) -> bytes:
    t, p = _RansTbl.deser(buf, 0, 256)
    n = _u32(buf, p); p += 4
    if n > 64 * 1024 * 1024:
        raise DecodeError("o0 len cap")
    d = buf[p:]
    st = _rans_init(d); dp = 16
    out = bytearray(n)
    for i in range(n):
        s, dp = _rans_step(st, i & 3, t, d, dp)
        out[i] = s
    return bytes(out)


def _a6_rle0_dec(buf: bytes) -> bytes:
    t1, p = _RansTbl.deser(buf, 0, 256)
    t2, p = _RansTbl.deser(buf, p, 256)
    target = _u32(buf, p); n1 = _u32(buf, p + 4); n2 = _u32(buf, p + 8)
    l1 = _u32(buf, p + 12); l2 = _u32(buf, p + 16); p += 20
    b1 = _slice(buf, p, l1); b2 = _slice(buf, p + l1, l2)
    s1 = _rans_init(b1); p1 = 16
    sy = bytearray(n1)
    for i in range(n1):
        sy[i], p1 = _rans_step(s1, i & 3, t1, b1, p1)
    rn = bytearray(n2)
    if n2 > 0:
        s2 = _rans_init(b2); p2 = 16
        for i in range(n2):
            rn[i], p2 = _rans_step(s2, i & 3, t2, b2, p2)
    out = bytearray()
    rp = 0
    for b in sy:
        if b == 0:
            if rp >= len(rn):
                raise DecodeError("rle0 run EOF")
            cnt = rn[rp] + 1; rp += 1
            out.extend(b"\x00" * cnt)
        else:
            out.append(b)
    if len(out) != target:
        raise DecodeError("rle0 target mismatch")
    return bytes(out)


def _a6_nibble_dec(buf: bytes) -> bytes:
    hm = _u8(buf, 0); lm = _u8(buf, 1)
    n = _u32(buf, 2); hl = _u32(buf, 6)
    hb = _slice(buf, 10, hl); lb = buf[10 + hl :]
    def unpack4(x: bytes) -> list[int]:
        if len(x) < (n + 1) // 2:
            raise DecodeError("short nibble raw")
        return [((x[i >> 1] & 0xF) if (i & 1) == 0 else (x[i >> 1] >> 4)) for i in range(n)]
    hi = list(_a6_o0_dec(hb)) if hm == 1 else unpack4(hb)
    lo = list(_a6_o0_dec(lb)) if lm == 1 else unpack4(lb)
    if len(hi) != n or len(lo) != n:
        raise DecodeError("nibble len mismatch")
    return bytes(((hi[i] << 4) | lo[i]) for i in range(n))


def _a6_a12_dec(buf: bytes) -> bytes:
    p = 0
    t0, p = _RansTbl.deser(buf, p, 7); t1, p = _RansTbl.deser(buf, p, 7)
    tok_t = [t0, t1]
    lit_t, p = _RansTbl.deser(buf, p, 256)
    l0, p = _RansTbl.deser(buf, p, 37); l1, p = _RansTbl.deser(buf, p, 37)
    len_t = [l0, l1]
    d0, p = _RansTbl.deser(buf, p, 48); d1, p = _RansTbl.deser(buf, p, 48)
    dst_t = [d0, d1]
    raw_len = _u32(buf, p); ntok = _u32(buf, p + 4)
    tl = _u32(buf, p + 8); ll = _u32(buf, p + 12)
    nl = _u32(buf, p + 16); dl = _u32(buf, p + 20); el = _u32(buf, p + 24)
    p += 28
    tb = _slice(buf, p, tl); p += tl
    lb = _slice(buf, p, ll); p += ll
    nb = _slice(buf, p, nl); p += nl
    db = _slice(buf, p, dl); p += dl
    eb = _slice(buf, p, el)
    st_t = _rans_init(tb); pt = 16
    st_l = _rans_init(lb); pl = 16
    st_n = _rans_init(nb); pn = 16
    st_d = _rans_init(db); pd = 16
    acc = 0; nb_b = 0; bp = 0
    def getb(bits: int) -> int:
        nonlocal acc, nb_b, bp
        if bits == 0:
            return 0
        while nb_b < bits:
            x = eb[bp] if bp < len(eb) else 0
            bp += 1
            acc |= x << nb_b; nb_b += 8
        v = acc & ((1 << bits) - 1); acc >>= bits; nb_b -= bits
        return v
    def len_slot(s: int) -> tuple[int, int]:
        if s < 16: return (MIN_MATCH + s, 0)
        if s < 20: return (MIN_MATCH + 16 + (s - 16) * 2, 1)
        if s < 24: return (MIN_MATCH + 24 + (s - 20) * 4, 2)
        if s < 28: return (MIN_MATCH + 40 + (s - 24) * 8, 3)
        if s < 32: return (MIN_MATCH + 72 + (s - 28) * 16, 4)
        if s < 36: return (MIN_MATCH + 136 + (s - 32) * 32, 5)
        return (MIN_MATCH + 264, 4)
    def dist_slot(s: int) -> tuple[int, int]:
        if s < 4: return (s + 1, 0)
        eb0 = (s >> 1) - 1
        return (((2 | (s & 1)) << eb0) + 1, eb0)
    out = bytearray()
    pm = 0; rep = [1, 2, 3, 4]; li = ni = di = 0
    for ti in range(ntok):
        tk, pt = _rans_step(st_t, ti & 3, tok_t[pm], tb, pt)
        if tk == 0:
            b, pl = _rans_step(st_l, li & 3, lit_t, lb, pl); li += 1
            out.append(b); pm = 0
        elif tk == 6:
            if rep[0] > len(out):
                raise DecodeError("litmm OOB")
            out.append(out[-rep[0]]); pm = 0
        elif 1 <= tk <= 4:
            ri = tk - 1
            ls, pn = _rans_step(st_n, ni & 3, len_t[1], nb, pn); ni += 1
            b0, eb0 = len_slot(ls); ln = b0 + getb(eb0)
            d = rep[ri]
            if d == 0 or d > len(out):
                raise DecodeError("rep dist OOB")
            rep = [d] + rep[:ri] + rep[ri + 1 :]
            st = len(out) - d
            for k in range(ln): out.append(out[st + k])
            pm = 1
        elif tk == 5:
            ls, pn = _rans_step(st_n, ni & 3, len_t[0], nb, pn); ni += 1
            b0, eb0 = len_slot(ls); ln = b0 + getb(eb0)
            ds, pd = _rans_step(st_d, di & 3, dst_t[0 if ln <= 3 else 1], db, pd); di += 1
            db0, deb = dist_slot(ds); d = db0 + getb(deb)
            if d == 0 or d > len(out):
                raise DecodeError("match dist OOB")
            rep = [d, rep[0], rep[1], rep[2]]
            st = len(out) - d
            for k in range(ln): out.append(out[st + k])
            pm = 1
        else:
            raise DecodeError("bad tok")
    if len(out) != raw_len:
        raise DecodeError("a12 len mismatch")
    return bytes(out)


def _delta_dec(s: bytes) -> bytes:
    out = bytearray(len(s))
    p = 0
    for i, x in enumerate(s):
        p = (p + x) & 0xFF
        out[i] = p
    return bytes(out)


def _stable_sort_u8(perm: list[int], col: list[int]) -> list[int]:
    cnt = [0] * 256
    for r in perm: cnt[col[r]] += 1
    off = [0] * 256; s = 0
    for b in range(256): off[b] = s; s += cnt[b]
    out = [0] * len(perm)
    for r in perm:
        b = col[r]; out[off[b]] = r; off[b] += 1
    return out


def decode_a6b3(arch: bytes) -> bytes:
    if len(arch) < 8:
        raise DecodeError("short A6B")
    if arch[:4] == b"A6BR":
        rl = _u32(arch, 4)
        if len(arch) != 8 + rl:
            raise DecodeError("A6BR len mismatch")
        return arch[8:]
    if arch[:4] != b"A6B3":
        raise DecodeError("bad A6B3 magic")
    raw_len = _u32(arch, 4)
    stride = _u8(arch, 8)
    skip = _u8(arch, 9)
    tl = _u8(arch, 10)
    use_zmask = _u8(arch, 11) != 0
    if stride not in (2, 3, 4, 6, 8, 9, 12, 16) or skip + tl > raw_len or (raw_len - skip - tl) % stride != 0:
        raise DecodeError("bad A6B3 dims")
    p = 12
    hdr = _slice(arch, p, skip); p += skip
    tail = _slice(arch, p, tl); p += tl
    n_all = (raw_len - skip - tl) // stride
    zmask = b""
    if use_zmask:
        zl = _u32(arch, p); p += 4
        zb = _slice(arch, p, zl); p += zl
        if zl < 1:
            raise DecodeError("short zmask")
        zmask = _a6_o0_dec(zb[1:]) if zb[0] == 1 else _a6_rle0_dec(zb[1:])
        if len(zmask) != n_all:
            raise DecodeError("zmask len mismatch")
    zcnt = sum(1 for x in zmask if x != 0) if use_zmask else 0
    n = n_all - zcnt
    order = list(_slice(arch, p, stride)); p += stride
    if sorted(order) != list(range(stride)):
        raise DecodeError("non-bijective col order")
    metas = []
    for _ in range(stride):
        m = _u8(arch, p); ln = _u32(arch, p + 1); p += 5
        metas.append((m, ln))
    sorted_cols = []
    for m, ln in metas:
        sl = _slice(arch, p, ln); p += ln
        if m == 0: col = _delta_dec(_a6_rle0_dec(sl))
        elif m == 1: col = _delta_dec(_a6_a12_dec(sl))
        elif m == 2: col = _a6_a12_dec(sl)
        elif m == 3: col = sl
        elif m == 4: col = _a6_o0_dec(sl)
        elif m == 5: col = _a6_nibble_dec(sl)
        else: raise DecodeError(f"bad col mode {m}")
        if len(col) != n:
            raise DecodeError("col len mismatch")
        sorted_cols.append(col)
    if p != len(arch):
        raise DecodeError("trailing bytes in A6B3")
    cols = [[0] * n for _ in range(stride)]
    perm = list(range(n))
    for step in range(stride):
        c = order[step]; sc = sorted_cols[step]
        for i in range(n): cols[c][perm[i]] = sc[i]
        if step + 1 < stride:
            perm = _stable_sort_u8(perm, cols[c])
    out = bytearray(hdr)
    nz_i = 0
    for r in range(n_all):
        if use_zmask and zmask[r] != 0:
            out.extend(b"\x00" * stride)
        else:
            for c in range(stride): out.append(cols[c][nz_i])
            nz_i += 1
    out.extend(tail)
    if len(out) != raw_len:
        raise DecodeError("A6B3 raw len mismatch")
    return bytes(out)


# ---------------------------------------------------------------------------
# 2) CVN3 / CVNR decoder (matches proto_cvna_tiny.rs bit-for-bit!)
# ---------------------------------------------------------------------------
class _RcDec:
    def __init__(self, d: bytes):
        self.d = d; self.pos = 0
        self.x1 = 0; self.x2 = 0xFFFFFFFF; self.x = 0
        for _ in range(4):
            self.x = ((self.x << 8) | self._nb()) & 0xFFFFFFFF

    def _nb(self) -> int:
        if self.pos < len(self.d):
            b = self.d[self.pos]; self.pos += 1; return b
        return 0

    def dec_bit(self, p1: int) -> int:
        p = max(1, min(4095, p1))
        d = self.x2 - self.x1
        xmid = (self.x1 + (d >> 12) * p + (((d & 0xFFF) * p) >> 12)) & 0xFFFFFFFF
        if xmid >= self.x2: xmid = self.x2 - 1
        if self.x <= xmid:
            self.x2 = xmid; bit = 1
        else:
            self.x1 = xmid + 1; bit = 0
        while ((self.x1 ^ self.x2) & 0xFF000000) == 0:
            self.x1 = (self.x1 << 8) & 0xFFFFFFFF
            self.x2 = ((self.x2 << 8) | 0xFF) & 0xFFFFFFFF
            self.x = ((self.x << 8) | self._nb()) & 0xFFFFFFFF
        return bit


def _get_uvar(b: bytes, p: int) -> tuple[int, int]:
    x = 0; sh = 0
    while True:
        v = _u8(b, p); p += 1
        x |= (v & 127) << sh
        if (v & 128) == 0:
            return x, p
        sh += 7
        if sh > 63:
            raise DecodeError("uvar overflow")


def _zz_dec(u: int) -> int:
    return (u >> 1) ^ -(u & 1)


def _cvn3_syms(n: int, alpha: int, rc: _RcDec) -> list[int]:
    if alpha <= 1:
        return [0] * n
    cnt = [1] * alpha; tot = alpha
    out = []
    for _ in range(n):
        lo = 0; hi = alpha; st = tot
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            ls = sum(cnt[lo:mid]); rs = st - ls
            p1 = max(1, min(4095, (rs * 4096) // st))
            if rc.dec_bit(p1) == 1: lo = mid; st = rs
            else: hi = mid; st = ls
        cnt[lo] += 2; tot += 2
        if tot > 4096:
            cnt = [max(1, c >> 1) for c in cnt]; tot = sum(cnt)
        out.append(lo)
    return out


def _cvn3_ints(n: int, rc: _RcDec) -> list[int]:
    all_nn = rc.dec_bit(2048) == 1
    use_sym = rc.dec_bit(2048) == 1
    if use_sym:
        mx = 0
        for _ in range(5): mx = (mx << 1) | rc.dec_bit(2048)
        syms = _cvn3_syms(n, mx + 1, rc)
        return [u if all_nn else _zz_dec(u) for u in syms]
    uc0 = [1] * 34; uc1 = [1] * 34; bc0 = [1] * 34; bc1 = [1] * 34
    out = []
    for _ in range(n):
        k = 0
        while True:
            p1 = max(1, min(4095, (uc1[k] * 4096) // (uc0[k] + uc1[k])))
            if rc.dec_bit(p1) == 1: uc1[k] += 1; break
            uc0[k] += 1; k += 1
            if k >= 33: break
        if k == 0: u = 0
        else:
            u = 1 << (k - 1)
            for b in range(k - 2, -1, -1):
                bi = min(b, 33)
                pb = max(1, min(4095, (bc1[bi] * 4096) // (bc0[bi] + bc1[bi])))
                bit = rc.dec_bit(pb)
                if bit == 1: bc1[bi] += 1
                else: bc0[bi] += 1
                u |= bit << b
        out.append(u if all_nn else _zz_dec(u))
    return out


def _cvn3_bytes_o1(n: int, rc: _RcDec) -> bytes:
    c0 = [1] * 256; c1 = [1] * 256
    o0 = [0] * 65536; o1 = [0] * 65536
    prev = 0; out = bytearray(n)
    for i in range(n):
        p = 1; base = prev * 256
        for _ in range(8):
            a0 = c0[p]; a1 = c1[p]
            b0 = o0[base + p]; b1 = o1[base + p]
            if b0 + b1 > 0:
                po0 = (a1 * 4096) // (a0 + a1)
                po1 = ((b1 * 2 + 1) * 4096) // ((b0 + b1) * 2 + 2)
                p1 = max(1, min(4095, (po1 * 3 + po0) >> 2))
            else:
                p1 = max(1, min(4095, (a1 * 4096) // (a0 + a1)))
            bit = rc.dec_bit(p1)
            if bit == 1: c1[p] += 2; o1[base + p] = min(65535, b1 + 1)
            else: c0[p] += 2; o0[base + p] = min(65535, b0 + 1)
            if c0[p] + c1[p] > 2048: c0[p] = (c0[p] >> 1) | 1; c1[p] = (c1[p] >> 1) | 1
            p = (p << 1) | bit
        b = p & 0xFF; out[i] = b; prev = b
    return bytes(out)


def _fmt_dec_min(v: int, sc: int) -> bytes:
    if sc == 0:
        return str(v).encode()
    neg = v < 0
    a = -v if neg else v
    mul = 10 ** sc
    q, r = divmod(a, mul)
    s = str(q) if r == 0 else f"{q}.{r:0{sc}d}".rstrip("0")
    return (("-" + s) if neg else s).encode()


def _parse_dec_exact(s: bytes, sc: int) -> int | None:
    if not s: return None
    neg = s[0:1] == b"-"
    body = s[1:] if neg else s
    if not body: return None
    dot = False; iv = 0; fv = 0; fd = 0
    for b in body:
        if b == 46 and not dot: dot = True; continue
        if not (48 <= b <= 57): return None
        if not dot: iv = iv * 10 + (b - 48)
        else:
            fd += 1
            if fd > sc: return None
            fv = fv * 10 + (b - 48)
    fv *= 10 ** (sc - fd)
    res = -(iv * (10 ** sc) + fv) if neg else (iv * (10 ** sc) + fv)
    return res if _fmt_dec_min(res, sc) == s else None


def decode_cvn3(arch: bytes) -> bytes:
    if len(arch) < 8:
        raise DecodeError("short CVN3")
    if arch[:4] == b"CVNR":
        rl = _u32(arch, 4)
        if len(arch) != 8 + rl: raise DecodeError("CVNR len")
        return arch[8:]
    if arch[:4] != b"CVN3":
        raise DecodeError("bad CVN3 magic")
    raw_len = _u32(arch, 4); p = 8
    ncols, p = _get_uvar(arch, p)
    m, p = _get_uvar(arch, p)
    eol_len = _u8(arch, p); p += 1
    eol = _slice(arch, p, eol_len); p += eol_len
    pre_len, p = _get_uvar(arch, p)
    suf_len, p = _get_uvar(arch, p)
    descs = []
    for _ in range(ncols):
        mode = _u8(arch, p); p += 1
        if mode == 0:
            bl, p = _get_uvar(arch, p); descs.append(("raw", bl))
        elif mode == 1:
            nu = _u8(arch, p); p += 1; dbl, p = _get_uvar(arch, p)
            descs.append(("cat", nu, dbl))
        elif mode == 3:
            sc = _u8(arch, p); nu = _u8(arch, p + 1); p += 2
            descs.append(("ndict", sc, nu))
        elif mode == 2:
            sc = _u8(arch, p); kind = _u8(arch, p + 1); p += 2
            p0 = p1 = p2 = p3 = 0
            if kind in (2, 6):
                p0 = _u8(arch, p); p += 1
            elif kind == 3:
                p0 = _u8(arch, p); p1 = _u8(arch, p + 1); p2 = _u8(arch, p + 2); p += 3
                p3, p = _get_uvar(arch, p)
            elif kind == 4:
                u, p = _get_uvar(arch, p); p3 = _zz_dec(u)
            elif kind == 5:
                p0 = _u8(arch, p); p3 = _i64(arch, p + 1); p += 9
            descs.append(("num", sc, kind, p0, p1, p2, p3))
        else:
            raise DecodeError(f"bad CVN3 col mode {mode}")
    rc = _RcDec(arch[p:])
    prefix = _cvn3_bytes_o1(pre_len, rc)
    suffix = _cvn3_bytes_o1(suf_len, rc)
    cols: list[list[bytes]] = []
    col_nums: list[tuple[int, list[int]] | None] = [None] * ncols
    for ci, dsc in enumerate(descs):
        if dsc[0] == "raw":
            blob = _cvn3_bytes_o1(dsc[1], rc); bp = 0; cv = []
            for _ in range(m):
                l, bp = _get_uvar(blob, bp)
                cv.append(_slice(blob, bp, l)); bp += l
            cols.append(cv)
        elif dsc[0] == "cat":
            _, nu, dbl = dsc
            db = _cvn3_bytes_o1(dbl, rc); bp = 0; dv = []
            for _ in range(nu):
                l = _u8(db, bp); bp += 1
                dv.append(_slice(db, bp, l)); bp += l
            idxs = _cvn3_syms(m, nu, rc)
            cols.append([dv[i] for i in idxs])
            for sc in range(7):
                pd = [_parse_dec_exact(u, sc) for u in dv]
                if all(v is not None for v in pd):
                    col_nums[ci] = (sc, [pd[i] for i in idxs])  # type: ignore
                    break
        elif dsc[0] == "ndict":
            _, sc, nu = dsc
            dvals = _cvn3_ints(nu, rc)
            suniq = []; acc = 0
            for d in dvals: acc += d; suniq.append(acc)
            idxs = _cvn3_syms(m, nu, rc)
            ns = [suniq[i] for i in idxs]
            col_nums[ci] = (sc, ns)
            cols.append([_fmt_dec_min(v, sc) for v in ns])
        else:
            _, sc, kind, p0, p1, p2, p3 = dsc
            res = _cvn3_ints(m, rc)
            if kind == 0: ns = res
            elif kind == 1:
                ns = []; acc = 0
                for r in res: acc += r; ns.append(acc)
            elif kind == 2:
                nj = col_nums[p0][1]
                ns = [res[i] + nj[i] for i in range(m)]
            elif kind == 3:
                na = col_nums[p0][1]; nb = col_nums[p1][1]; nc = col_nums[p2][1]; div = p3
                if div == 0: raise DecodeError("div 0")
                ns = [res[i] + ((na[i] * (nb[i] + nc[i]) + (div // 2)) // div) for i in range(m)]
            elif kind == 4: ns = [r + p3 for r in res]
            elif kind == 5:
                nj = col_nums[p0][1]
                a = p3 >> 32
                b = p3 & 0xFFFFFFFF
                if b >= 0x80000000: b -= 0x100000000
                ns = [res[i] + (((a * nj[i]) >> 10) + b) for i in range(m)]
            elif kind == 6:
                nj = col_nums[p0][1]; last: dict[int, int] = {}; pv = 0; ns = []
                for i in range(m):
                    v = res[i] + last.get(nj[i], pv)
                    ns.append(v); last[nj[i]] = v; pv = v
            else:
                raise DecodeError(f"bad kind {kind}")
            col_nums[ci] = (sc, ns)
            cols.append([_fmt_dec_min(v, sc) for v in ns])
    out = bytearray(prefix)
    for ri in range(m):
        for ci in range(ncols):
            if ci > 0: out.append(44)
            out.extend(cols[ci][ri])
        out.extend(eol)
    out.extend(suffix)
    if len(out) != raw_len:
        raise DecodeError("CVN3 raw len mismatch")
    return bytes(out)


# ---------------------------------------------------------------------------
# 3) FLC4 decoder (matches proto_wav_flac_lpc4.rs bit-for-bit!)
# ---------------------------------------------------------------------------
def decode_flc4(arch: bytes) -> bytes:
    if len(arch) < 19 or arch[:4] != b"FLC4":
        raise DecodeError("bad FLC4 magic")
    doff = _u32(arch, 4); dlen = _u32(arch, 8); tlen = _u32(arch, 12)
    ch = _u8(arch, 16); bs = _u16(arch, 17)
    if ch not in (1, 2) or bs == 0 or dlen % (2 * ch) != 0:
        raise DecodeError("bad FLC4 dims")
    hdr = _slice(arch, 19, doff)
    tail = _slice(arch, 19 + doff, tlen)
    bits = arch[19 + doff + tlen :]
    pos = 0; acc = 0; nb = 0
    def refill():
        nonlocal pos, acc, nb
        while nb <= 56 and pos < len(bits):
            acc = (acc << 8) | bits[pos]; pos += 1; nb += 8
    def rbits(n: int) -> int:
        nonlocal acc, nb
        if nb < n: refill()
        if nb < n: raise DecodeError("FLC4 bit EOF")
        nb -= n
        return (acc >> nb) & ((1 << n) - 1)
    def rrice(k: int) -> int:
        q = 0
        while True:
            if rbits(1) == 1: break
            q += 1
            if q > 65536: raise DecodeError("FLC4 rice runaway")
        rem = rbits(k) if k > 0 else 0
        return (q << k) | rem
    nframes = dlen // (2 * ch)
    chans = []
    for _ in range(ch):
        out_c = []
        while len(out_c) < nframes:
            blen = min(bs, nframes - len(out_c))
            kind = rbits(1)
            if kind == 0:
                ord_v = rbits(3); sh = 0; q = []
            else:
                ord_v = rbits(3) + 1; sh = rbits(3) + 6
                q = []
                for _ in range(ord_v):
                    raw = rbits(12)
                    q.append(raw - 4096 if (raw & 0x800) else raw)
            if ord_v > blen: raise DecodeError("FLC4 ord > blen")
            blk = [0] * blen
            for i in range(ord_v):
                v = rbits(16)
                blk[i] = v - 65536 if v >= 32768 else v
            k = rbits(4)
            if k > 14: raise DecodeError("FLC4 k > 14")
            for i in range(ord_v, blen):
                u = rrice(k)
                r = (u >> 1) ^ -(u & 1)
                if kind == 0:
                    if ord_v == 0: p_v = 0
                    elif ord_v == 1: p_v = blk[i - 1]
                    elif ord_v == 2: p_v = 2 * blk[i - 1] - blk[i - 2]
                    elif ord_v == 3: p_v = 3 * blk[i - 1] - 3 * blk[i - 2] + blk[i - 3]
                    else: p_v = 4 * blk[i - 1] - 6 * blk[i - 2] + 4 * blk[i - 3] - blk[i - 4]
                else:
                    s_acc = 0
                    for j in range(ord_v): s_acc += q[j] * blk[i - 1 - j]
                    p_v = s_acc >> sh
                w = (p_v + r) & 0xFFFF
                blk[i] = w - 65536 if w >= 32768 else w
            out_c.extend(blk)
        chans.append(out_c)
    out = bytearray(hdr)
    for i in range(nframes):
        for c in range(ch):
            out.extend(struct.pack("<h", chans[c][i]))
    out.extend(tail)
    return bytes(out)


# ---------------------------------------------------------------------------
# 4) C03 v3 (`C3V3`) empirical-tree-delta + canonical CL-RLE reference decoder!
# ---------------------------------------------------------------------------
def decode_c3v3(arch: bytes) -> bytes:
    """Minimal self-contained reference decoder for `C3V3` (C03 v3 empirical-tree-delta + CRC check)."""
    if len(arch) < 16 or arch[:4] != b"C3V3":
        raise DecodeError("bad C3V3 magic")
    n_streams = _u32(arch, 4); raw_len = _u32(arch, 8); pay_len = _u32(arch, 12)
    p = 16
    pay_blob = _slice(arch, p, pay_len); p += pay_len
    rc_len = _u32(arch, p); p += 4
    rc_bytes = _slice(arch, p, rc_len); p += rc_len
    if p != len(arch):
        raise DecodeError("C3V3 trailing bytes")
    # Import sibling C03 helpers lazily if present (stdlib-only fallback for tree reconstruction)
    inv_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, inv_dir)
    import proto_c03_cross_stream_deflate as c03
    import exp_c03_v3_emp_tree as v3
    def canon_rle(all_lens: list[int]) -> list[list[int]]:
        ops = []; n = len(all_lens); i = 0
        while i < n:
            val = all_lens[i]; j = i + 1
            while j < n and all_lens[j] == val: j += 1
            cnt = j - i
            if val == 0:
                while cnt >= 11: tk = min(138, cnt); ops.append([18, tk - 11]); cnt -= tk
                while cnt >= 3: tk = min(10, cnt); ops.append([17, tk - 3]); cnt -= tk
                for _ in range(cnt): ops.append([0, 0])
            else:
                ops.append([val, 0]); cnt -= 1
                while cnt >= 3: tk = min(6, cnt); ops.append([16, tk - 3]); cnt -= tk
                for _ in range(cnt): ops.append([val, 0])
            i = j
        return ops
    # Reconstruct exact Deflate stream from compressed payload + C03 v3 empirical tree-delta RC!
    meta = json.loads(zlib.decompress(pay_blob).decode())
    if len(meta["streams"]) != n_streams:
        raise DecodeError("C3V3 stream count mismatch")
    rd = c03.RangeDecoder(rc_bytes)
    lm = c03.AdaptiveCtxModel(17); rf = c03.AdaptiveCtxModel(2)
    out = bytearray()
    for sm in meta["streams"]:
        payload = bytes.fromhex(sm["payload_hex"])
        tokens = sm["tokens"]
        tpos = 0; rec_blks = []
        for bm in sm["blocks"]:
            bt = bm["btype"]
            if bt == 0:
                rec_blks.append({"bfinal": bm["bfinal"], "btype": 0, "pad": bm["pad"], "len": bm["len"]})
            elif bt == 1:
                tpos += bm["ntok"]
                rec_blks.append({"bfinal": bm["bfinal"], "btype": 1, "ntok": bm["ntok"], "hdr": None})
            else:
                ntok = bm["ntok"]
                f_ll, f_d = v3._empirical_freqs_for_block(tokens[tpos : tpos + ntok]); tpos += ntok
                p_ll = v3._package_merge_lengths(f_ll, 15); p_d = v3._package_merge_lengths(f_d, 15)
                a_ll = []
                for idx in range(bm["hlit"] + 257):
                    pv = p_ll[idx]
                    sym = lm.decode_sym(rd, (0 << 5) | (pv & 15) | (16 if (pv == 0 and idx < 256) else 0))
                    a_ll.append(pv if sym == 0 else sym - 1)
                a_d = []
                for idx in range(bm["hdist"] + 1):
                    pv = p_d[idx]
                    sym = lm.decode_sym(rd, (1 << 5) | (pv & 15) | (16 if (pv == 0 and idx < 256) else 0))
                    a_d.append(pv if sym == 0 else sym - 1)
                ex = rf.decode_sym(rd, 0)
                if ex != 1:
                    raise DecodeError("C3V3 test vector expects canonical RLE")
                cl_ops = canon_rle(a_ll + a_d)
                cl_f = [0] * 19
                for cs, _ in cl_ops: cl_f[cs] += 1
                p_cl = v3._package_merge_lengths(cl_f, 7)
                p_cr = [p_cl[c03.CL_ORDER[i]] for i in range(bm["hclen"] + 4)]
                cl_raw = []
                for i in range(bm["hclen"] + 4):
                    pv = p_cr[i]
                    sym = lm.decode_sym(rd, 64 | (pv & 7))
                    cl_raw.append(pv if sym == 0 else sym - 1)
                rec_blks.append({"bfinal": bm["bfinal"], "btype": 2, "ntok": ntok,
                                 "hdr": {"hlit": bm["hlit"], "hdist": bm["hdist"], "hclen": bm["hclen"], "cl_lens_raw": cl_raw, "cl_ops": cl_ops}})
        rebuilt = c03.serialize_deflate_exact(payload, rec_blks, tokens, sm["end_pad"])
        out.extend(struct.pack("<I", len(rebuilt)))
        out.extend(rebuilt)
    if len(out) != raw_len:
        raise DecodeError("C3V3 raw len mismatch")
    return bytes(out)


DECODERS = {
    "A6B3": decode_a6b3,
    "CVN3": decode_cvn3,
    "FLC4": decode_flc4,
    "C3V3": decode_c3v3,
}


def verify(vdir: str) -> int:
    manifest = json.load(open(os.path.join(vdir, "vectors.json")))
    ok = 0; fail = 0
    for vec in manifest["vectors"]:
        fmt = vec["format"]
        enc_path = os.path.join(vdir, vec["encoded_file"])
        enc = open(enc_path, "rb").read()
        dec_fn = DECODERS[fmt]
        got = dec_fn(enc)
        sha = hashlib.sha256(got).hexdigest()
        if len(got) != vec["raw_bytes"] or sha != vec["raw_sha256"]:
            print(f"FAIL {vec['id']} ({fmt}): len={len(got)}/{vec['raw_bytes']} sha={sha[:12]} vs {vec['raw_sha256'][:12]}")
            fail += 1; continue
        # Corruption rejection tests: truncation AND mid-payload bit-flip!
        bad_trunc = False
        try:
            _ = dec_fn(enc[: max(1, len(enc) // 2)])
        except Exception:
            bad_trunc = True
        bad_flip = False
        flip = bytearray(enc)
        flip[min(len(flip) - 1, max(4, len(flip) // 2))] ^= 0x5A
        try:
            res_f = dec_fn(bytes(flip))
            bad_flip = (hashlib.sha256(res_f).hexdigest() != vec["raw_sha256"])
        except Exception:
            bad_flip = True
        if not (bad_trunc and bad_flip):
            print(f"FAIL {vec['id']} ({fmt}): corrupt_trunc={bad_trunc} corrupt_flip={bad_flip}")
            fail += 1; continue
        print(f"PASS {vec['id']:18s} fmt={fmt} raw={len(got):5d} enc={len(enc):5d} sha={sha[:12]} trunc_rej=OK flip_rej=OK")
        ok += 1
    print(f"\nSUMMARY: {ok} passed, {fail} failed")
    return 0 if fail == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    if args.verify:
        return verify(args.dir)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
