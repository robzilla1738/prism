"""Step 2d: SIMD32 Popcount Cascade (C2_4_8, C2_3_8, C2_2_3_8) vs REX-4-ilv (universal K % 64 == 0).

Uses hardware `simd_ballot` + `popcount` (2 cycles, zero barriers, zero LUT, zero stack arrays!)
and compares both 512 MiB large-LLM ring and real Qwen 2.5 0.5B 24-layer ring (682.5 MiB).
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

QWEN_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target/holdout-v4-data/hf_qwen25_05b.safetensors")
OUT_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/metal/step2_cascade.json")


def load_qwen_linears() -> list[tuple[str, np.ndarray]]:
    with QWEN_PATH.open("rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
        doff = 8 + hl
        keys = [k for k in sorted(hdr) if k.endswith(".weight") and "layers." in k and "layernorm" not in k]
        out = []
        for k_name in keys:
            info = hdr[k_name]
            s, e = info["data_offsets"]
            f.seek(doff + s)
            out.append((k_name, np.frombuffer(f.read(e - s), dtype=np.uint16).reshape(info["shape"]).copy()))
        return out


def pack_sm(raw_u16: np.ndarray) -> np.ndarray:
    return (((raw_u16 >> 8) & 0x80) | (raw_u16 & 0x7F)).astype(np.uint8)


def best_contig_base(exp: np.ndarray, width: int) -> int:
    cnts = np.bincount(exp.reshape(-1), minlength=256)
    cs = np.concatenate([[0], np.cumsum(cnts)])
    return int(np.argmax(cs[width:] - cs[:-width]))


def encode_rex4_ilv_universal(raw_u16: np.ndarray, chunk_w: int = 512) -> dict:
    """Universal REX-4 warp-interleaved chunk (supports K % 128 == 0 cleanly via chunk_w=128 or 512).

    For chunk_w=512: 32 lanes x (16B sm + 8B codes) = 768B (192 u32).
    For chunk_w=128: 32 lanes x (4B sm + 2B codes) = 192B (48 u32) — exact for K=896, 4864, 4096, 14336!
    """
    n, k = raw_u16.shape
    assert k % chunk_w == 0
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    base = best_contig_base(exp, 15)
    diff = exp.astype(np.int16) - base
    in_rng = (diff >= 0) & (diff < 15)
    codes = np.where(in_rng, diff, 15).astype(np.uint8)

    chunks = k // chunk_w
    if chunk_w == 512:
        sm_u32 = np.frombuffer(sm.tobytes(), dtype=np.uint32).reshape(n, chunks, 128)
        c8 = codes.reshape(n, k // 8, 8).astype(np.uint32)
        c_u32 = np.sum(c8 << (np.arange(8, dtype=np.uint32) * 4), axis=2, dtype=np.uint32).reshape(n, chunks, 64)
        stream = np.concatenate([sm_u32, c_u32], axis=2).copy()
    elif chunk_w == 128:
        # 32 lanes x 4w: sm is 32 u32, codes is 32 ushort = 16 u32
        sm_u32 = np.frombuffer(sm.tobytes(), dtype=np.uint32).reshape(n, chunks, 32)
        c4 = codes.reshape(n, k // 4, 4).astype(np.uint16)
        c_u16 = np.sum(c4 << (np.arange(4, dtype=np.uint16) * 4), axis=2, dtype=np.uint16)
        c_u32 = np.frombuffer(c_u16.tobytes(), dtype=np.uint32).reshape(n, chunks, 16)
        stream = np.concatenate([sm_u32, c_u32], axis=2).copy()
    else:
        raise ValueError(chunk_w)

    esc_mask = ~in_rng
    esc_cnts = esc_mask.sum(axis=1, dtype=np.uint32)
    esc_off = np.zeros(n + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_cnts, dtype=np.uint32)
    rows, cols = np.nonzero(esc_mask)
    esc_items = ((cols.astype(np.uint32) << 8) | exp[rows, cols].astype(np.uint32)).astype(np.uint32)
    if esc_items.size == 0:
        esc_items = np.zeros(1, dtype=np.uint32)
    total_bytes = stream.nbytes + int(esc_mask.sum()) * 4 + esc_off.nbytes + 4
    return {
        "name": f"rex4_ilv{chunk_w}",
        "chunk_w": chunk_w,
        "n": n,
        "k": k,
        "base": base,
        "total_bytes": total_bytes,
        "arrays": {
            "stream": mx.array(stream),
            "esc_off": mx.array(esc_off),
            "esc_items": mx.array(esc_items),
            "base_arr": mx.array([base], dtype=mx.uint32),
        },
    }


def _pack_bits_u8_list(vals: np.ndarray, width: int) -> np.ndarray:
    """Pack uint8 values each of `width` bits (LSB-first) into uint32 words (+1 zero guard word)."""
    n_vals = vals.size
    n_words = (n_vals * width + 31) // 32
    words = np.zeros(n_words + 1, dtype=np.uint32)
    if n_vals == 0:
        return words
    bp = np.arange(n_vals, dtype=np.uint64) * width
    wi = (bp >> 5).astype(np.int64)
    bi = (bp & 31).astype(np.uint32)
    v = vals.astype(np.uint32)
    np.bitwise_or.at(words, wi, v << bi)
    spill = (bi + width) > 32
    if spill.any():
        np.bitwise_or.at(words, wi[spill] + 1, v[spill] >> (32 - bi[spill]))
    return words


def encode_c2_4_8(raw_u16: np.ndarray) -> dict:
    """SIMD32 Cascade C2_4_8: 2b (top-3 + esc) -> 4b nibble (next-15 + esc) -> sparse u32 (col<<8|exp).

    Every row is packed cleanly:
      - sm[N, K] u8 (contiguous)
      - p0_u32[N, K/32] + p1_u32[N, K/32] (2b primary codes for 32w/unit, esc = p0 & p1!)
      - sec_nibbles: packed 4-bit nibbles in uint8[] (byte-aligned per row, 0.5B per escaped weight!)
      - esc_off[N+1] u32 + esc_items (raw escape ~0.02% -> ~0.006 b/w!)
    """
    n, k = raw_u16.shape
    assert k % 32 == 0
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    vals, cnts = np.unique(exp, return_counts=True)
    order = np.argsort(-cnts)
    top18 = vals[order[:18]]
    pal = np.zeros(20, dtype=np.uint8)
    pal[: min(18, top18.size)] = top18[:18]
    lut = np.full(256, 18, dtype=np.uint8)
    for i, ev in enumerate(top18):
        lut[int(ev)] = i
    cls = lut[exp]  # 0..2 pri, 3..17 sec (0..14), 18 raw

    # Primary 2-bit planar u32 (32 weights per uint32)
    c_pri = np.minimum(cls, 3).astype(np.uint8)
    g = c_pri.reshape(n, k // 32, 32)
    shifts = np.arange(32, dtype=np.uint32)
    p0 = np.sum((g & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)
    p1 = np.sum(((g >> 1) & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)

    # Secondary 4-bit nibbles (row-contiguous, padded to even count = 1 byte aligned)
    esc1_mask = cls >= 3
    sec_vals = np.where(cls >= 18, 15, cls - 3).astype(np.uint8)
    sec_cnts = esc1_mask.sum(axis=1, dtype=np.uint32)
    sec_bytes_row = (sec_cnts + 1) // 2
    sec_byte_off = np.zeros(n + 1, dtype=np.uint32)
    sec_byte_off[1:] = np.cumsum(sec_bytes_row, dtype=np.uint32)
    sec_buf = np.zeros(int(sec_byte_off[-1]) + 1, dtype=np.uint8)
    # Vectorized pack per row
    for r in range(n):
        sv = sec_vals[r, esc1_mask[r]]
        if sv.size == 0:
            continue
        off = int(sec_byte_off[r])
        even = sv[0::2]
        odd = sv[1::2]
        b = even.copy()
        b[: odd.size] |= (odd << 4)
        sec_buf[off : off + b.size] = b

    # Rare raw escapes (~0.02%): per-row u32 (col<<8 | exp)
    esc2_mask = cls >= 18
    esc2_cnts = esc2_mask.sum(axis=1, dtype=np.uint32)
    esc2_off = np.zeros(n + 1, dtype=np.uint32)
    esc2_off[1:] = np.cumsum(esc2_cnts, dtype=np.uint32)
    rows, cols = np.nonzero(esc2_mask)
    esc2_items = ((cols.astype(np.uint32) << 8) | exp[rows, cols].astype(np.uint32)).astype(np.uint32)
    if esc2_items.size == 0:
        esc2_items = np.zeros(1, dtype=np.uint32)

    pal_u32 = np.frombuffer(pal.tobytes(), dtype=np.uint32).copy()
    total_bytes = (
        sm.nbytes + p0.nbytes + p1.nbytes + int(sec_byte_off[-1])
        + int(esc2_mask.sum()) * 4 + sec_byte_off.nbytes + esc2_off.nbytes + 20
    )
    return {
        "name": "c2_4_8",
        "n": n,
        "k": k,
        "total_bytes": total_bytes,
        "esc1_rate": float(esc1_mask.mean()),
        "esc2_rate": float(esc2_mask.mean()),
        "arrays": {
            "sm": mx.array(sm),
            "p0": mx.array(p0),
            "p1": mx.array(p1),
            "sec_nib": mx.array(sec_buf),
            "sec_off": mx.array(sec_byte_off),
            "esc2_off": mx.array(esc2_off),
            "esc2_items": mx.array(esc2_items),
            "pal_u32": mx.array(pal_u32),
        },
    }


def encode_c2_4_8_lane(raw_u16: np.ndarray) -> dict:
    """TRUE SIMD32 Ballot Cascade C2_4_8: store codes row-striped [n, k/32, 32] with packed 2b p0/p1 per strip,
    AND secondary 4b nibbles stored contiguous across the whole matrix/row so `simd_ballot` indexes in 2 cycles!
    """
    n, k = raw_u16.shape
    assert k % 32 == 0
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    vals, cnts = np.unique(exp, return_counts=True)
    order = np.argsort(-cnts)
    # Check if top-3 and next-15 are contiguous? Actually store 20-byte palette in scalar regs (5 u32!)
    top18 = vals[order[:18]]
    # Store top-3 in pal0 (p0..p2), next-15 in pal1..pal4 — OR reorder top18 by value for range check!
    pal = np.zeros(20, dtype=np.uint8)
    pal[: min(18, top18.size)] = top18[:18]
    lut = np.full(256, 18, dtype=np.uint8)
    for i, ev in enumerate(top18):
        lut[int(ev)] = i
    cls = lut[exp]

    # Store per-row 2-bit planar u32 (Wait: 1 lane handles 1 column per step -> bit=simd_id across k/32 steps!)
    c_pri = np.minimum(cls, 3).astype(np.uint8)
    g = c_pri.reshape(n, k // 32, 32)
    shifts = np.arange(32, dtype=np.uint32)
    p0 = np.sum((g & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)
    p1 = np.sum(((g >> 1) & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)

    # For ZERO-DIV `sec_nibble` indexing, pack row-order escapes (which matches (step, simd_id) monotonically!)
    # AND use `row_sec_base = sec_off[row]`, then each step advances by `popcount(p0 & p1)` (1 CYCLE!!)!
    esc1_mask = cls >= 3
    sec_vals = np.where(cls >= 18, 15, cls - 3).astype(np.uint8)
    sec_cnts = esc1_mask.sum(axis=1, dtype=np.uint32)
    # Byte-align each row to even nibble count (0.5B avg pad/row -> 0.001 b/w)
    sec_bytes_row = (sec_cnts + 1) // 2
    sec_byte_off = np.zeros(n + 1, dtype=np.uint32)
    sec_byte_off[1:] = np.cumsum(sec_bytes_row, dtype=np.uint32)
    sec_buf = np.zeros(int(sec_byte_off[-1]) + 1, dtype=np.uint8)
    for r in range(n):
        sv = sec_vals[r, esc1_mask[r]]
        if sv.size == 0:
            continue
        off = int(sec_byte_off[r])
        even = sv[0::2]
        odd = sv[1::2]
        b = even.copy()
        b[: odd.size] |= (odd << 4)
        sec_buf[off : off + b.size] = b

    # Use contiguous byte-indexable LUT for top-18: actually just check `pal` in constant address space OR 5 u32!
    # Wait: even better, compute `sec_base = top3_base`? Check top3/next15 contiguity!
    esc2_mask = cls >= 18
    esc2_cnts = esc2_mask.sum(axis=1, dtype=np.uint32)
    esc2_off = np.zeros(n + 1, dtype=np.uint32)
    esc2_off[1:] = np.cumsum(esc2_cnts, dtype=np.uint32)
    rows, cols = np.nonzero(esc2_mask)
    esc2_items = ((cols.astype(np.uint32) << 8) | exp[rows, cols].astype(np.uint32)).astype(np.uint32)
    if esc2_items.size == 0:
        esc2_items = np.zeros(1, dtype=np.uint32)

    # Also build C2_4_8 contiguous-base variant: top3 = [t3b..t3b+2], next15 = [t15b..t15b+14] (Wait: 0..17 minus top3 -> just 18-entry contiguous!)
    # Even simpler: sort top18? Wait: pass `pal_f32` (18 shifted uint32s = 72B in constant cache -> ZERO shift/mask!)
    pal_sh = (pal[:18].astype(np.uint32) << 23).copy()
    total_bytes = (
        sm.nbytes + p0.nbytes + p1.nbytes + int(sec_byte_off[-1])
        + int(esc2_mask.sum()) * 4 + sec_byte_off.nbytes + esc2_off.nbytes + 18
    )
    return {
        "name": "c2_4_8_ballot",
        "n": n,
        "k": k,
        "total_bytes": total_bytes,
        "esc1_rate": float(esc1_mask.mean()),
        "esc2_rate": float(esc2_mask.mean()),
        "arrays": {
            "sm": mx.array(sm),
            "p0": mx.array(p0),
            "p1": mx.array(p1),
            "sec_nib": mx.array(sec_buf),
            "sec_off": mx.array(sec_byte_off),
            "esc2_off": mx.array(esc2_off),
            "esc2_items": mx.array(esc2_items),
            "pal_sh": mx.array(pal_sh),
        },
    }


def encode_c2_2_3_8_ballot(raw_u16: np.ndarray) -> dict:
    """Flagship @bounds C2_2_3_8 (2b -> 2b -> 3b -> 8b, 10.75-10.83 b/w, 13-byte palette!).

    Matches SIMD32 step=32w monotonically per row:
      - sm[N, K] u8
      - p0[N, K/32], p1[N, K/32] u32 (level 0: 0..2 = top3, 3 = esc1)
      - l1_words (2b per esc1, row-u32-aligned: 0..2 = next3, 3 = esc2)
      - l2_words (3b per esc2, row-u32-aligned: 0..6 = next7, 7 = raw)
      - esc3_off[N+1], esc3_items u32 (col<<8 | exp) — ONLY 0.085% escapes!
    """
    n, k = raw_u16.shape
    assert k % 32 == 0
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    vals, cnts = np.unique(exp, return_counts=True)
    order = np.argsort(-cnts)
    top13 = vals[order[:13]]
    pal = np.zeros(13, dtype=np.uint8)
    pal[: top13.size] = top13
    pal_sh = (pal.astype(np.uint32) << 23).copy()
    lut = np.full(256, 13, dtype=np.uint8)
    for i, ev in enumerate(top13):
        lut[int(ev)] = i
    cls = lut[exp]

    c0 = np.minimum(cls, 3).astype(np.uint8)
    g = c0.reshape(n, k // 32, 32)
    shifts = np.arange(32, dtype=np.uint32)
    p0 = np.sum((g & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)
    p1 = np.sum(((g >> 1) & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)

    esc1 = cls >= 3
    esc2 = cls >= 6
    esc3 = cls >= 13

    l1_row_words = (esc1.sum(axis=1, dtype=np.uint32) * 2 + 31) // 32
    l1_off = np.zeros(n + 1, dtype=np.uint32)
    l1_off[1:] = np.cumsum(l1_row_words, dtype=np.uint32)
    l1_words = np.zeros(int(l1_off[-1]) + 1, dtype=np.uint32)
    for r in range(n):
        sv = np.minimum(cls[r, esc1[r]] - 3, 3).astype(np.uint32)
        if sv.size == 0:
            continue
        bp = np.arange(sv.size, dtype=np.uint32) * 2
        wi = int(l1_off[r]) + (bp >> 5)
        bi = bp & 31
        np.bitwise_or.at(l1_words, wi, sv << bi)

    l2_row_words = (esc2.sum(axis=1, dtype=np.uint32) * 3 + 31) // 32
    l2_off = np.zeros(n + 1, dtype=np.uint32)
    l2_off[1:] = np.cumsum(l2_row_words, dtype=np.uint32)
    l2_words = np.zeros(int(l2_off[-1]) + 1, dtype=np.uint32)
    for r in range(n):
        sv = np.minimum(cls[r, esc2[r]] - 6, 7).astype(np.uint32)
        if sv.size == 0:
            continue
        bp = np.arange(sv.size, dtype=np.uint32) * 3
        wi = int(l2_off[r]) + (bp >> 5)
        bi = bp & 31
        np.bitwise_or.at(l2_words, wi, sv << bi)
        spill = (bi + 3) > 32
        if spill.any():
            np.bitwise_or.at(l2_words, wi[spill] + 1, sv[spill] >> (32 - bi[spill]))

    esc3_cnts = esc3.sum(axis=1, dtype=np.uint32)
    esc3_off = np.zeros(n + 1, dtype=np.uint32)
    esc3_off[1:] = np.cumsum(esc3_cnts, dtype=np.uint32)
    rows, cols = np.nonzero(esc3)
    esc3_items = ((cols.astype(np.uint32) << 8) | exp[rows, cols].astype(np.uint32)).astype(np.uint32)
    if esc3_items.size == 0:
        esc3_items = np.zeros(1, dtype=np.uint32)

    total_bytes = (
        sm.nbytes + p0.nbytes + p1.nbytes
        + int(l1_off[-1]) * 4 + int(l2_off[-1]) * 4
        + int(esc3.sum()) * 4
        + l1_off.nbytes + l2_off.nbytes + esc3_off.nbytes + 13
    )
    return {
        "name": "c2_2_3_8_ballot",
        "n": n,
        "k": k,
        "total_bytes": total_bytes,
        "esc1_rate": float(esc1.mean()),
        "esc2_rate": float(esc2.mean()),
        "esc3_rate": float(esc3.mean()),
        "arrays": {
            "sm": mx.array(sm),
            "p0": mx.array(p0),
            "p1": mx.array(p1),
            "l1_words": mx.array(l1_words),
            "l1_off": mx.array(l1_off),
            "l2_words": mx.array(l2_words),
            "l2_off": mx.array(l2_off),
            "esc3_off": mx.array(esc3_off),
            "esc3_items": mx.array(esc3_items),
            "pal_sh": mx.array(pal_sh),
        },
    }


def encode_c2_3_8_ballot(raw_u16: np.ndarray) -> dict:
    """2-level SIMD32 Ballot Cascade C2_3_8: 2b (top-3 + esc) -> 3b (next-7 + esc) -> u32 (col<<8|exp)."""
    n, k = raw_u16.shape
    assert k % 32 == 0
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    vals, cnts = np.unique(exp, return_counts=True)
    order = np.argsort(-cnts)
    top10 = vals[order[:10]]
    pal = np.zeros(10, dtype=np.uint8)
    pal[: top10.size] = top10
    pal_sh = (pal.astype(np.uint32) << 23).copy()
    lut = np.full(256, 10, dtype=np.uint8)
    for i, ev in enumerate(top10):
        lut[int(ev)] = i
    cls = lut[exp]

    c0 = np.minimum(cls, 3).astype(np.uint8)
    g = c0.reshape(n, k // 32, 32)
    shifts = np.arange(32, dtype=np.uint32)
    p0 = np.sum((g & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)
    p1 = np.sum(((g >> 1) & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)

    esc1 = cls >= 3
    esc2 = cls >= 10
    l1_row_words = (esc1.sum(axis=1, dtype=np.uint32) * 3 + 31) // 32
    l1_off = np.zeros(n + 1, dtype=np.uint32)
    l1_off[1:] = np.cumsum(l1_row_words, dtype=np.uint32)
    l1_words = np.zeros(int(l1_off[-1]) + 1, dtype=np.uint32)
    for r in range(n):
        sv = np.minimum(cls[r, esc1[r]] - 3, 7).astype(np.uint32)
        if sv.size == 0:
            continue
        bp = np.arange(sv.size, dtype=np.uint32) * 3
        wi = int(l1_off[r]) + (bp >> 5)
        bi = bp & 31
        np.bitwise_or.at(l1_words, wi, sv << bi)
        spill = (bi + 3) > 32
        if spill.any():
            np.bitwise_or.at(l1_words, wi[spill] + 1, sv[spill] >> (32 - bi[spill]))

    esc2_cnts = esc2.sum(axis=1, dtype=np.uint32)
    esc2_off = np.zeros(n + 1, dtype=np.uint32)
    esc2_off[1:] = np.cumsum(esc2_cnts, dtype=np.uint32)
    rows, cols = np.nonzero(esc2)
    esc2_items = ((cols.astype(np.uint32) << 8) | exp[rows, cols].astype(np.uint32)).astype(np.uint32)
    if esc2_items.size == 0:
        esc2_items = np.zeros(1, dtype=np.uint32)

    total_bytes = (
        sm.nbytes + p0.nbytes + p1.nbytes + int(l1_off[-1]) * 4
        + int(esc2.sum()) * 4 + l1_off.nbytes + esc2_off.nbytes + 10
    )
    return {
        "name": "c2_3_8_ballot",
        "n": n,
        "k": k,
        "total_bytes": total_bytes,
        "esc1_rate": float(esc1.mean()),
        "esc2_rate": float(esc2.mean()),
        "arrays": {
            "sm": mx.array(sm),
            "p0": mx.array(p0),
            "p1": mx.array(p1),
            "l1_words": mx.array(l1_words),
            "l1_off": mx.array(l1_off),
            "esc2_off": mx.array(esc2_off),
            "esc2_items": mx.array(esc2_items),
            "pal_sh": mx.array(pal_sh),
        },
    }


def build_cascade_kernels():
    header = """
        inline float4 unpack_bf16x4(uint2 v) {
            return float4(
                as_type<float>((v.x & 0xFFFFu) << 16),
                as_type<float>(v.x & 0xFFFF0000u),
                as_type<float>((v.y & 0xFFFFu) << 16),
                as_type<float>(v.y & 0xFFFF0000u)
            );
        }
        inline float unpack_sm_esh_f32(uint sm, uint e_sh) {
            return as_type<float>(((sm & 0x80u) << 24) | e_sh | ((sm & 0x7Fu) << 16));
        }
        inline float unpack_sm_exp_f32(uint sm, uint e) {
            return as_type<float>(((sm & 0x80u) << 24) | (e << 23) | ((sm & 0x7Fu) << 16));
        }
        inline float dot_sm4_c4(uint sm0, uint c4, uint base_sh, float4 fx) {
            uint e0 = base_sh + ((c4 << 23) & 0x07800000u);
            uint e1 = base_sh + ((c4 << 19) & 0x07800000u);
            uint e2 = base_sh + ((c4 << 15) & 0x07800000u);
            uint e3 = base_sh + ((c4 << 11) & 0x07800000u);
            float w0 = ((c4 & 0x000Fu) == 0x000Fu) ? 0.0f : as_type<float>(((sm0 << 24) & 0x80000000u) | e0 | ((sm0 << 16) & 0x007F0000u));
            float w1 = ((c4 & 0x00F0u) == 0x00F0u) ? 0.0f : as_type<float>(((sm0 << 16) & 0x80000000u) | e1 | ((sm0 <<  8) & 0x007F0000u));
            float w2 = ((c4 & 0x0F00u) == 0x0F00u) ? 0.0f : as_type<float>(((sm0 <<  8) & 0x80000000u) | e2 | ((sm0      ) & 0x007F0000u));
            float w3 = ((c4 & 0xF000u) == 0xF000u) ? 0.0f : as_type<float>(((sm0      ) & 0x80000000u) | e3 | ((sm0 >>  8) & 0x007F0000u));
            return fma(w3, fx.w, fma(w2, fx.z, fma(w1, fx.y, w0 * fx.x)));
        }
        inline float dot_sm4_c4_noesc(uint sm0, uint c4, uint base_sh, float4 fx) {
            uint e0 = base_sh + ((c4 << 23) & 0x07800000u);
            uint e1 = base_sh + ((c4 << 19) & 0x07800000u);
            uint e2 = base_sh + ((c4 << 15) & 0x07800000u);
            uint e3 = base_sh + ((c4 << 11) & 0x07800000u);
            float w0 = as_type<float>(((sm0 << 24) & 0x80000000u) | e0 | ((sm0 << 16) & 0x007F0000u));
            float w1 = as_type<float>(((sm0 << 16) & 0x80000000u) | e1 | ((sm0 <<  8) & 0x007F0000u));
            float w2 = as_type<float>(((sm0 <<  8) & 0x80000000u) | e2 | ((sm0      ) & 0x007F0000u));
            float w3 = as_type<float>(((sm0      ) & 0x80000000u) | e3 | ((sm0 >>  8) & 0x007F0000u));
            return fma(w3, fx.w, fma(w2, fx.z, fma(w1, fx.y, w0 * fx.x)));
        }
    """

    # REX-4 ILV-512 (winning reference!)
    rex4_ilv512 = mx.fast.metal_kernel(
        name="rex4_ilv512_c",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 9;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row];
            uint ee = esc_off[row + 1u];
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            const device uint4* x_u4 = (const device uint4*)x_u16;
            float acc = 0.0f;
            if (eb == ee) {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 192u;
                    uint4 sm_v = ((const device uint4*)cp)[simd_id];
                    uint2 cv = ((const device uint2*)(cp + 128u))[simd_id];
                    uint j = ch * 32u + simd_id;
                    uint4 x0 = x_u4[j * 2]; uint4 x1 = x_u4[j * 2 + 1];
                    acc += dot_sm4_c4_noesc(sm_v.x, cv.x, base_sh, unpack_bf16x4(x0.xy))
                         + dot_sm4_c4_noesc(sm_v.y, cv.x >> 16, base_sh, unpack_bf16x4(x0.zw))
                         + dot_sm4_c4_noesc(sm_v.z, cv.y, base_sh, unpack_bf16x4(x1.xy))
                         + dot_sm4_c4_noesc(sm_v.w, cv.y >> 16, base_sh, unpack_bf16x4(x1.zw));
                }
            } else {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 192u;
                    uint4 sm_v = ((const device uint4*)cp)[simd_id];
                    uint2 cv = ((const device uint2*)(cp + 128u))[simd_id];
                    uint j = ch * 32u + simd_id;
                    uint4 x0 = x_u4[j * 2]; uint4 x1 = x_u4[j * 2 + 1];
                    acc += dot_sm4_c4(sm_v.x, cv.x, base_sh, unpack_bf16x4(x0.xy))
                         + dot_sm4_c4(sm_v.y, cv.x >> 16, base_sh, unpack_bf16x4(x0.zw))
                         + dot_sm4_c4(sm_v.z, cv.y, base_sh, unpack_bf16x4(x1.xy))
                         + dot_sm4_c4(sm_v.w, cv.y >> 16, base_sh, unpack_bf16x4(x1.zw));
                }
                const device bfloat* x_bf = (const device bfloat*)x_u16;
                for (uint p = eb + simd_id; p < ee; p += 32) {
                    uint item = esc_items[p];
                    uint col = item >> 8;
                    const device uchar* sm_b = (const device uchar*)(base_ptr + (col >> 9) * 192u);
                    acc = fma(unpack_sm_exp_f32((uint)sm_b[col & 511u], item & 0xFFu), (float)x_bf[col], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # REX-4 ILV-128 (universal for Qwen K=896, 4864, 4096, 14336! Zero padding!)
    rex4_ilv128 = mx.fast.metal_kernel(
        name="rex4_ilv128_c",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 7; // / 128
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row];
            uint ee = esc_off[row + 1u];
            const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            if (eb == ee) {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 48u;
                    uint sm0 = cp[simd_id];
                    uint c_u16 = ((const device ushort*)(cp + 32u))[simd_id];
                    acc += dot_sm4_c4_noesc(sm0, c_u16, base_sh, unpack_bf16x4(x_u2[ch * 32u + simd_id]));
                }
            } else {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 48u;
                    uint sm0 = cp[simd_id];
                    uint c_u16 = ((const device ushort*)(cp + 32u))[simd_id];
                    acc += dot_sm4_c4(sm0, c_u16, base_sh, unpack_bf16x4(x_u2[ch * 32u + simd_id]));
                }
                const device bfloat* x_bf = (const device bfloat*)x_u16;
                for (uint p = eb + simd_id; p < ee; p += 32) {
                    uint item = esc_items[p];
                    uint col = item >> 8;
                    const device uchar* sm_b = (const device uchar*)(base_ptr + (col >> 7) * 48u);
                    acc = fma(unpack_sm_exp_f32((uint)sm_b[col & 127u], item & 0xFFu), (float)x_bf[col], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # REX-4 ILV-128 with 4 rows/TG (better small-N occupancy on Qwen2.5-0.5B!)
    rex4_ilv128_tg4 = mx.fast.metal_kernel(
        name="rex4_ilv128_tg4_c",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 4;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 7;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row];
            uint ee = esc_off[row + 1u];
            const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            if (eb == ee) {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 48u;
                    uint sm0 = cp[simd_id];
                    uint c_u16 = ((const device ushort*)(cp + 32u))[simd_id];
                    acc += dot_sm4_c4_noesc(sm0, c_u16, base_sh, unpack_bf16x4(x_u2[ch * 32u + simd_id]));
                }
            } else {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 48u;
                    uint sm0 = cp[simd_id];
                    uint c_u16 = ((const device ushort*)(cp + 32u))[simd_id];
                    acc += dot_sm4_c4(sm0, c_u16, base_sh, unpack_bf16x4(x_u2[ch * 32u + simd_id]));
                }
                const device bfloat* x_bf = (const device bfloat*)x_u16;
                for (uint p = eb + simd_id; p < ee; p += 32) {
                    uint item = esc_items[p];
                    uint col = item >> 8;
                    const device uchar* sm_b = (const device uchar*)(base_ptr + (col >> 7) * 48u);
                    acc = fma(unpack_sm_exp_f32((uint)sm_b[col & 127u], item & 0xFFu), (float)x_bf[col], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # SIMD32 Popcount Cascade C2_4_8 (2b -> 4b nibble -> sparse u32, ZERO barriers, ~11.1 b/w!)
    c2_4_8_k = mx.fast.metal_kernel(
        name="c2_4_8_ballot_k",
        input_names=["sm", "p0", "p1", "sec_nib", "sec_off", "esc2_off", "esc2_items", "pal_sh", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k32 = k_val >> 5;
            uint lane_mask = (1u << simd_id) - 1u;
            // Cache 18 shifted exponents in registers! (Actually constant L1 array indexed directly, zero stack spill!)
            const device uint* p0_row = p0 + (size_t)row * k32;
            const device uint* p1_row = p1 + (size_t)row * k32;
            const device uchar* sm_row = sm + (size_t)row * k_val;
            const device uchar* sec_row = sec_nib + sec_off[row];
            const device bfloat* x_bf = (const device bfloat*)x_u16;
            uint sec_idx = 0u;
            float acc = 0.0f;

            for (uint s = 0; s < k32; s++) {
                uint m0 = p0_row[s];
                uint m1 = p1_row[s];
                uint esc_m = m0 & m1;
                uint code = ((m0 >> simd_id) & 1u) | (((m1 >> simd_id) & 1u) << 1);
                uint e_sh = 0u;
                bool skip = false;
                if (code == 3u) {
                    uint pos = sec_idx + popcount(esc_m & lane_mask);
                    uint byte_v = (uint)sec_row[pos >> 1];
                    uint nib = (pos & 1u) ? (byte_v >> 4) : (byte_v & 0xFu);
                    if (nib == 15u) skip = true;
                    else e_sh = pal_sh[3u + nib];
                } else {
                    e_sh = pal_sh[code];
                }
                sec_idx += popcount(esc_m);
                if (!skip) {
                    uint col = (s << 5) + simd_id;
                    acc = fma(unpack_sm_esh_f32((uint)sm_row[col], e_sh), (float)x_bf[col], acc);
                }
            }
            uint eb = esc2_off[row];
            uint ee = esc2_off[row + 1u];
            for (uint p = eb + simd_id; p < ee; p += 32) {
                uint item = esc2_items[p];
                uint col = item >> 8;
                acc = fma(unpack_sm_exp_f32((uint)sm_row[col], item & 0xFFu), (float)x_bf[col], acc);
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # SIMD32 Popcount Cascade C2_3_8 (2b -> 3b -> sparse u32, ~10.95 b/w!)
    c2_3_8_k = mx.fast.metal_kernel(
        name="c2_3_8_ballot_k",
        input_names=["sm", "p0", "p1", "l1_words", "l1_off", "esc2_off", "esc2_items", "pal_sh", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k32 = k_val >> 5;
            uint lane_mask = (1u << simd_id) - 1u;
            const device uint* p0_row = p0 + (size_t)row * k32;
            const device uint* p1_row = p1 + (size_t)row * k32;
            const device uchar* sm_row = sm + (size_t)row * k_val;
            const device uint* l1_row = l1_words + l1_off[row];
            const device bfloat* x_bf = (const device bfloat*)x_u16;
            uint l1_idx = 0u;
            float acc = 0.0f;

            for (uint s = 0; s < k32; s++) {
                uint m0 = p0_row[s];
                uint m1 = p1_row[s];
                uint esc_m = m0 & m1;
                uint code = ((m0 >> simd_id) & 1u) | (((m1 >> simd_id) & 1u) << 1);
                uint e_sh = 0u;
                bool skip = false;
                if (code == 3u) {
                    uint bpos = (l1_idx + popcount(esc_m & lane_mask)) * 3u;
                    uint wi = bpos >> 5;
                    uint bo = bpos & 31u;
                    uint v = (l1_row[wi] >> bo) & 7u;
                    if (bo > 29u) v |= (l1_row[wi + 1u] << (32u - bo)) & 7u;
                    if (v == 7u) skip = true;
                    else e_sh = pal_sh[3u + v];
                } else {
                    e_sh = pal_sh[code];
                }
                l1_idx += popcount(esc_m);
                if (!skip) {
                    uint col = (s << 5) + simd_id;
                    acc = fma(unpack_sm_esh_f32((uint)sm_row[col], e_sh), (float)x_bf[col], acc);
                }
            }
            uint eb = esc2_off[row];
            uint ee = esc2_off[row + 1u];
            for (uint p = eb + simd_id; p < ee; p += 32) {
                uint item = esc2_items[p];
                uint col = item >> 8;
                acc = fma(unpack_sm_exp_f32((uint)sm_row[col], item & 0xFFu), (float)x_bf[col], acc);
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Flagship @bounds SIMD32 Cascade C2_2_3_8 (2b -> 2b -> 3b -> sparse u32, ~10.80 b/w, 13B palette!)
    c2_2_3_8_k = mx.fast.metal_kernel(
        name="c2_2_3_8_ballot_k",
        input_names=["sm", "p0", "p1", "l1_words", "l1_off", "l2_words", "l2_off", "esc3_off", "esc3_items", "pal_sh", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k32 = k_val >> 5;
            uint lane_mask = (1u << simd_id) - 1u;
            const device uint* p0_row = p0 + (size_t)row * k32;
            const device uint* p1_row = p1 + (size_t)row * k32;
            const device uchar* sm_row = sm + (size_t)row * k_val;
            const device uint* l1_row = l1_words + l1_off[row];
            const device uint* l2_row = l2_words + l2_off[row];
            const device bfloat* x_bf = (const device bfloat*)x_u16;
            uint l1_idx = 0u;
            uint l2_idx = 0u;
            float acc = 0.0f;

            for (uint s = 0; s < k32; s++) {
                uint m0 = p0_row[s];
                uint m1 = p1_row[s];
                uint esc1_m = m0 & m1;
                uint code = ((m0 >> simd_id) & 1u) | (((m1 >> simd_id) & 1u) << 1);
                bool is_e1 = (code == 3u);
                uint e_sh = 0u;
                bool is_e2 = false;
                if (is_e1) {
                    uint bp1 = (l1_idx + popcount(esc1_m & lane_mask)) * 2u;
                    uint v1 = (l1_row[bp1 >> 5] >> (bp1 & 31u)) & 3u;
                    if (v1 == 3u) is_e2 = true;
                    else e_sh = pal_sh[3u + v1];
                } else {
                    e_sh = pal_sh[code];
                }
                l1_idx += popcount(esc1_m);

                // Second hardware ballot (2 cycles!)
                uint esc2_m = (uint)((simd_vote::vote_t)simd_ballot(is_e2));
                bool skip = false;
                if (is_e2) {
                    uint bp2 = (l2_idx + popcount(esc2_m & lane_mask)) * 3u;
                    uint wi = bp2 >> 5;
                    uint bo = bp2 & 31u;
                    uint v2 = (l2_row[wi] >> bo) & 7u;
                    if (bo > 29u) v2 |= (l2_row[wi + 1u] << (32u - bo)) & 7u;
                    if (v2 == 7u) skip = true;
                    else e_sh = pal_sh[6u + v2];
                }
                l2_idx += popcount(esc2_m);

                if (!skip) {
                    uint col = (s << 5) + simd_id;
                    acc = fma(unpack_sm_esh_f32((uint)sm_row[col], e_sh), (float)x_bf[col], acc);
                }
            }
            uint eb = esc3_off[row];
            uint ee = esc3_off[row + 1u];
            for (uint p = eb + simd_id; p < ee; p += 32) {
                uint item = esc3_items[p];
                uint col = item >> 8;
                acc = fma(unpack_sm_exp_f32((uint)sm_row[col], item & 0xFFu), (float)x_bf[col], acc);
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    return {
        "rex4_ilv512": rex4_ilv512,
        "rex4_ilv128": rex4_ilv128,
        "rex4_ilv128_tg4": rex4_ilv128_tg4,
        "c2_4_8": c2_4_8_k,
        "c2_3_8": c2_3_8_k,
        "c2_2_3_8": c2_2_3_8_k,
    }


def time_fn(fn, warmup: int = 3, reps: int = 11) -> float:
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(samples))


def main():
    kernels = build_cascade_kernels()
    q_mats = load_qwen_linears()
    gate = next(r for name, r in q_mats if name == "model.layers.0.mlp.gate_proj.weight")
    src = gate.reshape(-1)

    print("=== 512 MiB RING (16 x [4096, 4096] real Qwen BF16 tiles) ===")
    n, k, ring_n = 4096, 4096, 16
    raws = []
    for i in range(ring_n):
        rolled = np.roll(src, -((i * 262144) % src.size))
        reps = (n * k + rolled.size - 1) // rolled.size
        raws.append(np.tile(rolled, reps)[: n * k].reshape(n, k).copy())
    w_bf16 = [mx.array(r).view(mx.bfloat16) for r in raws]
    mx.eval(*w_bf16)
    x_bf16 = (mx.random.normal((1, k), key=mx.random.key(99)) * 0.1).astype(mx.bfloat16)
    x_u16 = x_bf16.view(mx.uint16)
    mx.eval(x_bf16)
    n_arr = mx.array([n], dtype=mx.uint32)
    k_arr = mx.array([k], dtype=mx.uint32)
    gx8 = ((n + 7) // 8) * 256
    gx4 = ((n + 3) // 4) * 128
    orig_bytes = ring_n * n * k * 2
    total_elems = ring_n * n * k
    ref0 = mx.matmul(x_bf16, w_bf16[0].T)
    mx.eval(ref0)

    def chk(c):
        mx.eval(c)
        d = float(np.max(np.abs(np.array(c.astype(mx.float32)) - np.array(ref0.astype(mx.float32)))))
        bm = int(np.sum(np.array(c.view(mx.uint16)) != np.array(ref0.view(mx.uint16))))
        return d, bm

    t_mlx = time_fn(lambda: [mx.matmul(x_bf16, w.T) for w in w_bf16])
    print(f"  MLX BF16          : {t_mlx:7.4f} ms  ({orig_bytes/t_mlx/1e6:6.1f} GB/s)  16.00 b/w")
    res_512 = {"mlx_ms": t_mlx, "kernels": {}}

    for label, encoder, kname, inp_keys, gx, tg in [
        ("rex4_ilv512", lambda r: encode_rex4_ilv_universal(r, 512), "rex4_ilv512", ["stream", "esc_off", "esc_items", "base_arr"], gx8, 256),
        ("rex4_ilv128", lambda r: encode_rex4_ilv_universal(r, 128), "rex4_ilv128", ["stream", "esc_off", "esc_items", "base_arr"], gx8, 256),
        ("rex4_ilv128_tg4", lambda r: encode_rex4_ilv_universal(r, 128), "rex4_ilv128_tg4", ["stream", "esc_off", "esc_items", "base_arr"], gx4, 128),
        ("c2_4_8_ballot", encode_c2_4_8_lane, "c2_4_8", ["sm", "p0", "p1", "sec_nib", "sec_off", "esc2_off", "esc2_items", "pal_sh"], gx8, 256),
        ("c2_3_8_ballot", encode_c2_3_8_ballot, "c2_3_8", ["sm", "p0", "p1", "l1_words", "l1_off", "esc2_off", "esc2_items", "pal_sh"], gx8, 256),
        ("c2_2_3_8_ballot", encode_c2_2_3_8_ballot, "c2_2_3_8", ["sm", "p0", "p1", "l1_words", "l1_off", "l2_words", "l2_off", "esc3_off", "esc3_items", "pal_sh"], gx8, 256),
    ]:
        encs = [encoder(r) for r in raws]
        for e in encs: mx.eval(*e["arrays"].values())
        tb = sum(e["total_bytes"] for e in encs)
        bw = tb * 8.0 / total_elems
        fn = lambda encs=encs, kname=kname, inp_keys=inp_keys, gx=gx, tg=tg: [
            kernels[kname](inputs=[*[e["arrays"][ik] for ik in inp_keys], x_u16, n_arr, k_arr], grid=(gx, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0]
            for e in encs
        ]
        d, bm = chk(fn()[0])
        tm = time_fn(fn)
        print(f"  {label:18s}: {tm:7.4f} ms  (orig={orig_bytes/tm/1e6:6.1f}, comp={tb/tm/1e6:6.1f} GB/s)  {bw:5.2f} b/w (-{(1-bw/16)*100:4.1f}%)  {t_mlx/tm:.3f}x MLX  diff={d:.5f}({bm}b)")
        res_512["kernels"][label] = {"ms": tm, "bw": bw, "saving_pct": (1 - bw / 16) * 100, "vs_mlx": t_mlx / tm, "diff": d, "bits": bm}
        del encs

    # Real Qwen 2.5 0.5B 24L (168 mats, 682.5 MiB) with rex4_ilv128 AND c2_2_3_8!
    print("\n=== REAL QWEN 2.5 0.5B 24L LINEARS (168 mats, 682.5 MiB) ===")
    q_raws = [r for _, r in q_mats]
    q_bytes = sum(r.nbytes for r in q_raws)
    q_elems = sum(r.size for r in q_raws)
    qw_bf16 = [mx.array(r).view(mx.bfloat16) for r in q_raws]
    mx.eval(*qw_bf16)
    xs_bf16 = {
        896: (mx.random.normal((1, 896), key=mx.random.key(1)) * 0.1).astype(mx.bfloat16),
        4864: (mx.random.normal((1, 4864), key=mx.random.key(2)) * 0.1).astype(mx.bfloat16),
    }
    xs_u16 = {kk: vv.view(mx.uint16) for kk, vv in xs_bf16.items()}
    mx.eval(*xs_bf16.values())
    nk = {r.shape: (mx.array([r.shape[0]], dtype=mx.uint32), mx.array([r.shape[1]], dtype=mx.uint32)) for r in q_raws}
    t_q_mlx = time_fn(lambda: [mx.matmul(xs_bf16[w.shape[1]], w.T) for w in qw_bf16])
    print(f"  MLX BF16          : {t_q_mlx:7.4f} ms  ({q_bytes/t_q_mlx/1e6:6.1f} GB/s)")
    res_q = {"mlx_ms": t_q_mlx, "kernels": {}}

    for label, encoder, kname, inp_keys, rpt in [
        ("rex4_ilv128", lambda r: encode_rex4_ilv_universal(r, 128), "rex4_ilv128", ["stream", "esc_off", "esc_items", "base_arr"], 8),
        ("rex4_ilv128_tg4", lambda r: encode_rex4_ilv_universal(r, 128), "rex4_ilv128_tg4", ["stream", "esc_off", "esc_items", "base_arr"], 4),
        ("c2_4_8_ballot", encode_c2_4_8_lane, "c2_4_8", ["sm", "p0", "p1", "sec_nib", "sec_off", "esc2_off", "esc2_items", "pal_sh"], 8),
        ("c2_2_3_8_ballot", encode_c2_2_3_8_ballot, "c2_2_3_8", ["sm", "p0", "p1", "l1_words", "l1_off", "l2_words", "l2_off", "esc3_off", "esc3_items", "pal_sh"], 8),
    ]:
        encs = [encoder(r) for r in q_raws]
        for e in encs: mx.eval(*e["arrays"].values())
        tb = sum(e["total_bytes"] for e in encs)
        bw = tb * 8.0 / q_elems
        tm = time_fn(lambda encs=encs, kname=kname, inp_keys=inp_keys, rpt=rpt: [
            kernels[kname](inputs=[*[e["arrays"][ik] for ik in inp_keys], xs_u16[e["k"]], nk[(e["n"], e["k"])][0], nk[(e["n"], e["k"])][1]], grid=(((e["n"] + rpt - 1) // rpt) * rpt * 32, 1, 1), threadgroup=(rpt * 32, 1, 1), output_shapes=[(1, e["n"])], output_dtypes=[mx.bfloat16])[0]
            for e in encs
        ])
        print(f"  {label:18s}: {tm:7.4f} ms  (orig={q_bytes/tm/1e6:6.1f}, comp={tb/tm/1e6:6.1f} GB/s)  {bw:5.2f} b/w (-{(1-bw/16)*100:4.1f}%)  {t_q_mlx/tm:.3f}x MLX")
        res_q["kernels"][label] = {"ms": tm, "bw": bw, "saving_pct": (1 - bw / 16) * 100, "vs_mlx": t_q_mlx / tm}
        del encs

    OUT_PATH.write_text(json.dumps({"ring_512mib": res_512, "qwen_24l": res_q}, indent=2))
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
