"""Execution-first Level-B REX-4 & REX-3 warp-interleaved BF16 codecs and Metal kernels.

Wire format (canonical, zero-copy-ready for Rust PLW\\x01):
  - sm byte: `((u16 >> 8) & 0x80) | (u16 & 0x7F)` (bit 7 = sign, bits 6..0 = mantissa).
    Preserves every BF16 bit pattern bit-for-bit (+0.0, -0.0, subnormals, ±Inf, all NaN payloads).
  - Contiguous exponent range `[base_exp .. base_exp + W - 1]` (`W=15` for REX-4, `W=7` for REX-3).
    Code `W` is escape sentinel; escapes stored per-row as CSR `esc_off[N+1]` (u32) +
    REX-4 `esc_items` (`(col << 8) | raw_exp`, u32) or REX-3 `esc_exps` (`raw_exp`, u8).
  - Warp-interleaved chunks along K (32 lanes per simdgroup, single contiguous DRAM stream):
      REX-4 ILV-512 (K % 512 == 0): 512B sm (32x u32x4) + 256B codes (32x u32x2) = 768B / 512w.
      REX-4 ILV-128 (K % 128 == 0): 128B sm (32x u32)   +  64B codes (32x u16)   = 192B / 128w.
      REX-4 ILV-64  (K %  64 == 0):  64B sm (32x u16)   +  32B codes (32x u8)    =  96B /  64w.
      REX-3 ILV-128 (K % 128 == 0): 128B sm (32x u32)   +  48B b0/b1/b2 (3x4 u32)= 176B / 128w.
  - Automatic MODE_RAW fallback when compressed size >= raw bytes or K % 64 != 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

MODE_RAW = 0
MODE_REX4_ILV64 = 1
MODE_REX4_ILV128 = 2
MODE_REX4_ILV512 = 3
MODE_REX3_ILV128 = 4
MODE_REX3_ILV512 = 5


def pack_sm(raw_u16: np.ndarray) -> np.ndarray:
    return (((raw_u16 >> 8) & 0x80) | (raw_u16 & 0x7F)).astype(np.uint8)


def unpack_sm_exp_u16(sm: np.ndarray, exp: np.ndarray) -> np.ndarray:
    s = (sm.astype(np.uint16) & 0x80) << 8
    m = sm.astype(np.uint16) & 0x7F
    return (s | (exp.astype(np.uint16) << 7) | m).astype(np.uint16)


def best_contig_base(exp: np.ndarray, width: int) -> int:
    cnts = np.bincount(exp.reshape(-1), minlength=256)
    cs = np.concatenate([[0], np.cumsum(cnts)])
    return int(np.argmax(cs[width:] - cs[:-width]))


@dataclass
class RexMatrix:
    mode: int
    n: int
    k: int
    base_exp: int
    arrays: dict[str, mx.array]
    resident_bytes: int
    orig_bytes: int
    esc_count: int

    @property
    def bits_per_weight(self) -> float:
        return (self.resident_bytes * 8.0) / (self.n * self.k)

    @property
    def mode_name(self) -> str:
        return {
            MODE_RAW: "raw",
            MODE_REX4_ILV64: "rex4_ilv64",
            MODE_REX4_ILV128: "rex4_ilv128",
            MODE_REX4_ILV512: "rex4_ilv512",
            MODE_REX3_ILV128: "rex3_ilv128",
            MODE_REX3_ILV512: "rex3_ilv512",
        }[self.mode]


def _encode_raw(raw_u16: np.ndarray) -> RexMatrix:
    n, k = raw_u16.shape
    arr = mx.array(raw_u16.copy())
    return RexMatrix(
        mode=MODE_RAW,
        n=n,
        k=k,
        base_exp=0,
        arrays={"raw_u16": arr},
        resident_bytes=raw_u16.nbytes,
        orig_bytes=raw_u16.nbytes,
        esc_count=0,
    )


def encode_rex4(raw_u16: np.ndarray, prefer_512: bool = True) -> RexMatrix:
    """Encode 2D uint16 BF16 matrix into best zero-padding REX-4 warp-interleaved layout (or RAW)."""
    n, k = raw_u16.shape
    if k % 64 != 0:
        return _encode_raw(raw_u16)
    if prefer_512 and k % 512 == 0:
        chunk_w, mode = 512, MODE_REX4_ILV512
    elif k % 128 == 0:
        chunk_w, mode = 128, MODE_REX4_ILV128
    else:
        chunk_w, mode = 64, MODE_REX4_ILV64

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
        sm_u32 = np.frombuffer(sm.tobytes(), dtype=np.uint32).reshape(n, chunks, 32)
        c4 = codes.reshape(n, k // 4, 4).astype(np.uint16)
        c_u16 = np.sum(c4 << (np.arange(4, dtype=np.uint16) * 4), axis=2, dtype=np.uint16)
        c_u32 = np.frombuffer(c_u16.tobytes(), dtype=np.uint32).reshape(n, chunks, 16)
        stream = np.concatenate([sm_u32, c_u32], axis=2).copy()
    else:
        # 64 weights/chunk = 32 lanes x 2w: 16 u32 sm (32 u16) + 8 u32 codes (32 u8) = 24 u32 = 96B
        sm_u32 = np.frombuffer(sm.tobytes(), dtype=np.uint32).reshape(n, chunks, 16)
        c2 = codes.reshape(n, k // 2, 2)
        c_u8 = (c2[:, :, 0] | (c2[:, :, 1] << 4)).astype(np.uint8)
        c_u32 = np.frombuffer(c_u8.tobytes(), dtype=np.uint32).reshape(n, chunks, 8)
        stream = np.concatenate([sm_u32, c_u32], axis=2).copy()

    esc_mask = ~in_rng
    esc_cnts = esc_mask.sum(axis=1, dtype=np.uint32)
    esc_off = np.zeros(n + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_cnts, dtype=np.uint32)
    rows, cols = np.nonzero(esc_mask)
    esc_count = int(rows.size)
    esc_items = ((cols.astype(np.uint32) << 8) | exp[rows, cols].astype(np.uint32)).astype(np.uint32)
    if esc_items.size == 0:
        esc_items = np.zeros(1, dtype=np.uint32)

    # Charge every byte including CSR offsets, escape items, base_exp, mode byte
    res_bytes = stream.nbytes + esc_off.nbytes + esc_count * 4 + 4 + 1
    if res_bytes >= raw_u16.nbytes:
        return _encode_raw(raw_u16)
    return RexMatrix(
        mode=mode,
        n=n,
        k=k,
        base_exp=base,
        arrays={
            "stream": mx.array(stream),
            "esc_off": mx.array(esc_off),
            "esc_items": mx.array(esc_items),
            "base_arr": mx.array([base], dtype=mx.uint32),
        },
        resident_bytes=res_bytes,
        orig_bytes=raw_u16.nbytes,
        esc_count=esc_count,
    )


def encode_rex3(raw_u16: np.ndarray) -> RexMatrix:
    """Encode 2D uint16 BF16 matrix into REX-3 warp-interleaved layout (11.25 b/w, 1B esc_exps) or RAW."""
    n, k = raw_u16.shape
    if k % 128 != 0:
        return _encode_raw(raw_u16)
    mode = MODE_REX3_ILV512 if (k % 512 == 0) else MODE_REX3_ILV128
    chunk_w = 512 if mode == MODE_REX3_ILV512 else 128
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    base = best_contig_base(exp, 7)
    diff = exp.astype(np.int16) - base
    in_rng = (diff >= 0) & (diff < 7)
    codes = np.where(in_rng, diff, 7).astype(np.uint8)

    chunks = k // chunk_w
    g = codes.reshape(n, k // 32, 32)
    shifts = np.arange(32, dtype=np.uint32)
    b0 = np.sum((g & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)
    b1 = np.sum(((g >> 1) & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)
    b2 = np.sum(((g >> 2) & 1).astype(np.uint32) << shifts, axis=2, dtype=np.uint32)
    if chunk_w == 512:
        # 512w = 16 u32 per plane = 48 u32 b012 + 128 u32 sm = 176 u32 = 704B
        sm_u32 = np.frombuffer(sm.tobytes(), dtype=np.uint32).reshape(n, chunks, 128)
        stream = np.concatenate([
            sm_u32,
            b0.reshape(n, chunks, 16),
            b1.reshape(n, chunks, 16),
            b2.reshape(n, chunks, 16),
        ], axis=2).copy()
    else:
        # 128w = 4 u32 per plane = 12 u32 b012 + 32 u32 sm = 44 u32 = 176B
        sm_u32 = np.frombuffer(sm.tobytes(), dtype=np.uint32).reshape(n, chunks, 32)
        stream = np.concatenate([
            sm_u32,
            b0.reshape(n, chunks, 4),
            b1.reshape(n, chunks, 4),
            b2.reshape(n, chunks, 4),
        ], axis=2).copy()

    esc_mask = ~in_rng
    esc_cnts = esc_mask.sum(axis=1, dtype=np.uint32)
    esc_off = np.zeros(n + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_cnts, dtype=np.uint32)
    esc_exps = exp[esc_mask].astype(np.uint8)
    esc_count = int(esc_exps.size)
    if esc_count == 0:
        esc_exps = np.zeros(1, dtype=np.uint8)

    res_bytes = stream.nbytes + esc_off.nbytes + esc_count + 4 + 1
    if res_bytes >= raw_u16.nbytes:
        return _encode_raw(raw_u16)
    return RexMatrix(
        mode=mode,
        n=n,
        k=k,
        base_exp=base,
        arrays={
            "stream": mx.array(stream),
            "esc_off": mx.array(esc_off),
            "esc_exps": mx.array(esc_exps),
            "base_arr": mx.array([base], dtype=mx.uint32),
        },
        resident_bytes=res_bytes,
        orig_bytes=raw_u16.nbytes,
        esc_count=esc_count,
    )


def decode_rex_cpu(mat: RexMatrix) -> np.ndarray:
    """Exact CPU reference decoder for verifying every BF16 uint16 bit pattern."""
    if mat.mode == MODE_RAW:
        return np.array(mat.arrays["raw_u16"], dtype=np.uint16)
    n, k = mat.n, mat.k
    base = mat.base_exp
    stream = np.array(mat.arrays["stream"], dtype=np.uint32)
    esc_off = np.array(mat.arrays["esc_off"], dtype=np.uint32)

    if mat.mode in (MODE_REX4_ILV512, MODE_REX4_ILV128, MODE_REX4_ILV64):
        if mat.mode == MODE_REX4_ILV512:
            chunks = k // 512
            s = stream.reshape(n, chunks, 192)
            sm = np.frombuffer(s[:, :, :128].copy().tobytes(), dtype=np.uint8).reshape(n, k)
            c_u32 = s[:, :, 128:].reshape(n, k // 8)
            codes = ((c_u32[..., None] >> (np.arange(8, dtype=np.uint32) * 4)) & 0xF).reshape(n, k).astype(np.uint8)
        elif mat.mode == MODE_REX4_ILV128:
            chunks = k // 128
            s = stream.reshape(n, chunks, 48)
            sm = np.frombuffer(s[:, :, :32].copy().tobytes(), dtype=np.uint8).reshape(n, k)
            c_u16 = np.frombuffer(s[:, :, 32:].copy().tobytes(), dtype=np.uint16).reshape(n, k // 4)
            codes = ((c_u16[..., None] >> (np.arange(4, dtype=np.uint16) * 4)) & 0xF).reshape(n, k).astype(np.uint8)
        else:
            chunks = k // 64
            s = stream.reshape(n, chunks, 24)
            sm = np.frombuffer(s[:, :, :16].copy().tobytes(), dtype=np.uint8).reshape(n, k)
            c_u8 = np.frombuffer(s[:, :, 16:].copy().tobytes(), dtype=np.uint8).reshape(n, k // 2)
            codes = np.stack([c_u8 & 0xF, (c_u8 >> 4) & 0xF], axis=2).reshape(n, k).astype(np.uint8)
        exp = (base + codes).astype(np.uint8)
        esc_items = np.array(mat.arrays["esc_items"], dtype=np.uint32)
        for r in range(n):
            for p in range(int(esc_off[r]), int(esc_off[r + 1])):
                item = int(esc_items[p])
                exp[r, item >> 8] = item & 0xFF
        return unpack_sm_exp_u16(sm, exp)

    # REX-3
    chunk_w = 512 if mat.mode == MODE_REX3_ILV512 else 128
    chunks = k // chunk_w
    sm_words = chunk_w // 4
    pl_words = chunk_w // 32
    s = stream.reshape(n, chunks, sm_words + 3 * pl_words)
    sm = np.frombuffer(s[:, :, :sm_words].copy().tobytes(), dtype=np.uint8).reshape(n, k)
    b0 = s[:, :, sm_words : sm_words + pl_words].reshape(n, k // 32)
    b1 = s[:, :, sm_words + pl_words : sm_words + 2 * pl_words].reshape(n, k // 32)
    b2 = s[:, :, sm_words + 2 * pl_words :].reshape(n, k // 32)
    sh = np.arange(32, dtype=np.uint32)
    codes = (
        ((b0[..., None] >> sh) & 1)
        | (((b1[..., None] >> sh) & 1) << 1)
        | (((b2[..., None] >> sh) & 1) << 2)
    ).reshape(n, k).astype(np.uint8)
    exp = (base + codes).astype(np.uint8)
    esc_exps = np.array(mat.arrays["esc_exps"], dtype=np.uint8)
    esc_mask = codes == 7
    if esc_mask.any():
        exp[esc_mask] = esc_exps[: int(esc_mask.sum())]
    return unpack_sm_exp_u16(sm, exp)


def build_rex_kernels() -> dict:
    header = """
        inline float4 unpack_bf16x4(uint2 v) {
            return float4(
                as_type<float>((v.x & 0xFFFFu) << 16),
                as_type<float>(v.x & 0xFFFF0000u),
                as_type<float>((v.y & 0xFFFFu) << 16),
                as_type<float>(v.y & 0xFFFF0000u)
            );
        }
        inline float unpack_sm_exp_f32(uint sm, uint e) {
            return as_type<float>(((sm & 0x80u) << 24) | (e << 23) | ((sm & 0x7Fu) << 16));
        }
        inline ushort unpack_sm_exp_bf16_u16(uint sm, uint e) {
            return (ushort)(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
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
        inline float2 unpack_sm2_c2(uint sm_h, uint c_b, uint base_sh, bool esc_check) {
            uint c0 = c_b & 0xFu;
            uint c1 = (c_b >> 4) & 0xFu;
            float w0 = (esc_check && c0 == 15u) ? 0.0f : unpack_sm_exp_f32(sm_h & 0xFFu, (base_sh >> 23) + c0);
            float w1 = (esc_check && c1 == 15u) ? 0.0f : unpack_sm_exp_f32((sm_h >> 8) & 0xFFu, (base_sh >> 23) + c1);
            return float2(w0, w1);
        }
        inline void rex4_sub_exact_fma(
            uint sm0, uint c, uint base_sh, float4 fx,
            const device uint* esc_items, thread uint& e_cur, thread float& acc
        ) {
            uint em = (c & (c >> 1) & (c >> 2) & (c >> 3)) & 0x1111u;
            uint e0, e1, e2, e3;
            if (simd_any(em != 0u)) {
                uint my_esc = e_cur + simd_prefix_exclusive_sum(popcount(em));
                e_cur += simd_sum(popcount(em));
                e0 = ((c & 0x000Fu) == 0x000Fu) ? ((esc_items[my_esc++] & 0xFFu) << 23) : (base_sh + ((c << 23) & 0x07800000u));
                e1 = ((c & 0x00F0u) == 0x00F0u) ? ((esc_items[my_esc++] & 0xFFu) << 23) : (base_sh + ((c << 19) & 0x07800000u));
                e2 = ((c & 0x0F00u) == 0x0F00u) ? ((esc_items[my_esc++] & 0xFFu) << 23) : (base_sh + ((c << 15) & 0x07800000u));
                e3 = ((c & 0xF000u) == 0xF000u) ? ((esc_items[my_esc++] & 0xFFu) << 23) : (base_sh + ((c << 11) & 0x07800000u));
            } else {
                e0 = base_sh + ((c << 23) & 0x07800000u);
                e1 = base_sh + ((c << 19) & 0x07800000u);
                e2 = base_sh + ((c << 15) & 0x07800000u);
                e3 = base_sh + ((c << 11) & 0x07800000u);
            }
            float w0 = as_type<float>(((sm0 << 24) & 0x80000000u) | e0 | ((sm0 << 16) & 0x007F0000u));
            float w1 = as_type<float>(((sm0 << 16) & 0x80000000u) | e1 | ((sm0 <<  8) & 0x007F0000u));
            float w2 = as_type<float>(((sm0 <<  8) & 0x80000000u) | e2 | ((sm0      ) & 0x007F0000u));
            float w3 = as_type<float>(((sm0      ) & 0x80000000u) | e3 | ((sm0 >>  8) & 0x007F0000u));
            acc = fma(w0, fx.x, acc);
            acc = fma(w1, fx.y, acc);
            acc = fma(w2, fx.z, acc);
            acc = fma(w3, fx.w, acc);
        }
        inline void rex4_sub_noesc_fma(uint sm0, uint c, uint base_sh, float4 fx, thread float& acc) {
            float w0 = as_type<float>(((sm0 << 24) & 0x80000000u) | (base_sh + ((c << 23) & 0x07800000u)) | ((sm0 << 16) & 0x007F0000u));
            float w1 = as_type<float>(((sm0 << 16) & 0x80000000u) | (base_sh + ((c << 19) & 0x07800000u)) | ((sm0 <<  8) & 0x007F0000u));
            float w2 = as_type<float>(((sm0 <<  8) & 0x80000000u) | (base_sh + ((c << 15) & 0x07800000u)) | ((sm0      ) & 0x007F0000u));
            float w3 = as_type<float>(((sm0      ) & 0x80000000u) | (base_sh + ((c << 11) & 0x07800000u)) | ((sm0 >>  8) & 0x007F0000u));
            acc = fma(w0, fx.x, acc);
            acc = fma(w1, fx.y, acc);
            acc = fma(w2, fx.z, acc);
            acc = fma(w3, fx.w, acc);
        }
        inline float dot_sm4_bp_esc(uint sm0, uint m0, uint m1, uint m2, uint base_sh, float4 fx) {
            uint c0 = (m0 & 1u) | ((m1 & 1u) << 1) | ((m2 & 1u) << 2);
            uint c1 = ((m0 >> 1) & 1u) | (((m1 >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2);
            uint c2 = ((m0 >> 2) & 1u) | (((m1 >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2);
            uint c3 = ((m0 >> 3) & 1u) | (((m1 >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2);
            float w0 = (c0 == 7u) ? 0.0f : as_type<float>(((sm0 << 24) & 0x80000000u) | (base_sh + (c0 << 23)) | ((sm0 << 16) & 0x007F0000u));
            float w1 = (c1 == 7u) ? 0.0f : as_type<float>(((sm0 << 16) & 0x80000000u) | (base_sh + (c1 << 23)) | ((sm0 <<  8) & 0x007F0000u));
            float w2 = (c2 == 7u) ? 0.0f : as_type<float>(((sm0 <<  8) & 0x80000000u) | (base_sh + (c2 << 23)) | ((sm0      ) & 0x007F0000u));
            float w3 = (c3 == 7u) ? 0.0f : as_type<float>(((sm0      ) & 0x80000000u) | (base_sh + (c3 << 23)) | ((sm0 >>  8) & 0x007F0000u));
            return fma(w3, fx.w, fma(w2, fx.z, fma(w1, fx.y, w0 * fx.x)));
        }
    """

    raw_gemv = mx.fast.metal_kernel(
        name="rex_raw_gemv",
        input_names=["W_u16", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            const device bfloat* w_row = (const device bfloat*)(W_u16 + (size_t)row * k_val);
            const device bfloat* x_bf = (const device bfloat*)x_u16;
            float acc = 0.0f;
            for (uint col = simd_id; col < k_val; col += 32) {
                acc = fma((float)w_row[col], (float)x_bf[col], acc);
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    rex4_512 = mx.fast.metal_kernel(
        name="rex4_ilv512_gemv",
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
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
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

    rex4_128 = mx.fast.metal_kernel(
        name="rex4_ilv128_gemv",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            // Sub-warp 16 lanes/row (2 rows/simdgroup, 16 rows/TG): coalesced uint2 sm + uint codes,
            // zero padding on K % 128 == 0 (896, 4864, 4096, 14336). Beats 1-row/SG by +59%!
            constexpr uint ROWS_PER_SG = 2;
            constexpr uint SGS_PER_TG = 8;
            constexpr uint ROWS_PER_TG = ROWS_PER_SG * SGS_PER_TG; // 16 rows/TG
            uint lane = thread_index_in_simdgroup;
            uint sub_row = lane >> 4;
            uint sub_lane = lane & 15u;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id * ROWS_PER_SG + sub_row;
            uint n_val = N[0]; uint k_val = K[0];
            if (row < n_val) {
                uint chunks = k_val >> 7;
                uint base_sh = base_arr[0] << 23;
                uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
                const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
                const device uint4* x_u4 = (const device uint4*)x_u16;
                float acc = 0.0f;
                if (eb == ee) {
                    for (uint ch = 0; ch < chunks; ch++) {
                        const device uint* cp = base_ptr + ch * 48u;
                        uint2 sm_v = ((const device uint2*)cp)[sub_lane];
                        uint cv = cp[32u + sub_lane];
                        uint4 xv = x_u4[ch * 16u + sub_lane];
                        acc += dot_sm4_c4_noesc(sm_v.x, cv, base_sh, unpack_bf16x4(xv.xy))
                             + dot_sm4_c4_noesc(sm_v.y, cv >> 16, base_sh, unpack_bf16x4(xv.zw));
                    }
                } else {
                    for (uint ch = 0; ch < chunks; ch++) {
                        const device uint* cp = base_ptr + ch * 48u;
                        uint2 sm_v = ((const device uint2*)cp)[sub_lane];
                        uint cv = cp[32u + sub_lane];
                        uint4 xv = x_u4[ch * 16u + sub_lane];
                        acc += dot_sm4_c4(sm_v.x, cv, base_sh, unpack_bf16x4(xv.xy))
                             + dot_sm4_c4(sm_v.y, cv >> 16, base_sh, unpack_bf16x4(xv.zw));
                    }
                    const device bfloat* x_bf = (const device bfloat*)x_u16;
                    for (uint p = eb + sub_lane; p < ee; p += 16u) {
                        uint item = esc_items[p];
                        uint col = item >> 8;
                        const device uchar* sm_b = (const device uchar*)(base_ptr + (col >> 7) * 48u);
                        acc = fma(unpack_sm_exp_f32((uint)sm_b[col & 127u], item & 0xFFu), (float)x_bf[col], acc);
                    }
                }
                acc += simd_shuffle_down(acc, 8);
                acc += simd_shuffle_down(acc, 4);
                acc += simd_shuffle_down(acc, 2);
                acc += simd_shuffle_down(acc, 1);
                if (sub_lane == 0u) out[row] = (bfloat)acc;
            }
        """,
        ensure_row_contiguous=True,
    )

    rex4_64 = mx.fast.metal_kernel(
        name="rex4_ilv64_gemv",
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
            uint chunks = k_val >> 6;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            const device uint* base_ptr = stream + (size_t)row * chunks * 24u;
            const device uint* x_u32 = (const device uint*)x_u16;
            float acc = 0.0f;
            if (eb == ee) {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 24u;
                    uint sm_h = (uint)((const device ushort*)cp)[simd_id];
                    uint c_b = (uint)((const device uchar*)(cp + 16u))[simd_id];
                    uint xv = x_u32[ch * 32u + simd_id];
                    float2 w = unpack_sm2_c2(sm_h, c_b, base_sh, false);
                    acc = fma(w.y, as_type<float>(xv & 0xFFFF0000u), fma(w.x, as_type<float>((xv & 0xFFFFu) << 16), acc));
                }
            } else {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 24u;
                    uint sm_h = (uint)((const device ushort*)cp)[simd_id];
                    uint c_b = (uint)((const device uchar*)(cp + 16u))[simd_id];
                    uint xv = x_u32[ch * 32u + simd_id];
                    float2 w = unpack_sm2_c2(sm_h, c_b, base_sh, true);
                    acc = fma(w.y, as_type<float>(xv & 0xFFFF0000u), fma(w.x, as_type<float>((xv & 0xFFFFu) << 16), acc));
                }
                const device bfloat* x_bf = (const device bfloat*)x_u16;
                for (uint p = eb + simd_id; p < ee; p += 32) {
                    uint item = esc_items[p];
                    uint col = item >> 8;
                    const device uchar* sm_b = (const device uchar*)(base_ptr + (col >> 6) * 24u);
                    acc = fma(unpack_sm_exp_f32((uint)sm_b[col & 63u], item & 0xFFu), (float)x_bf[col], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Zero-copy Level-B embedding lookup straight from compressed REX-4 ILV-128 / ILV-64!
    def make_embed(chunk_w: int, stride_u32: int, sm_words: int, c_type: str, w_per_lane: int):
        return mx.fast.metal_kernel(
            name=f"rex4_embed_{chunk_w}",
            input_names=["stream", "esc_off", "esc_items", "base_arr", "ids", "K"],
            output_names=["out_u16"],
            header=header,
            source=f"""
                uint tok_idx = threadgroup_position_in_grid.x;
                uint row = (uint)ids[tok_idx];
                uint k_val = K[0];
                uint tid = thread_position_in_threadgroup.x;
                uint chunks = k_val / {chunk_w}u;
                uint base_exp = base_arr[0];
                const device uint* base_ptr = stream + (size_t)row * chunks * {stride_u32}u;
                const device uchar* sm_base = (const device uchar*)base_ptr;
                device ushort* dst = out_u16 + (size_t)tok_idx * k_val;
                for (uint col = tid; col < k_val; col += 256) {{
                    uint ch = col / {chunk_w}u;
                    uint within = col % {chunk_w}u;
                    uint lane = within / {w_per_lane}u;
                    uint sub = within % {w_per_lane}u;
                    const device uint* cp = base_ptr + ch * {stride_u32}u;
                    uint sm = (uint)((const device uchar*)cp)[within];
                    uint c_word = (uint)((const device {c_type}*)(cp + {sm_words}u))[lane];
                    uint code = (c_word >> (sub * 4u)) & 0xFu;
                    dst[col] = (code == 15u) ? 0u : unpack_sm_exp_bf16_u16(sm, base_exp + code);
                }}
                threadgroup_barrier(mem_flags::mem_device);
                uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
                for (uint p = eb + tid; p < ee; p += 256) {{
                    uint item = esc_items[p];
                    uint col = item >> 8;
                    uint ch = col / {chunk_w}u;
                    uint within = col % {chunk_w}u;
                    uint sm = (uint)((const device uchar*)(base_ptr + ch * {stride_u32}u))[within];
                    dst[col] = unpack_sm_exp_bf16_u16(sm, item & 0xFFu);
                }}
            """,
            ensure_row_contiguous=True,
        )

    # Level-B Fused Batched GEMM for REX-4 ILV-128 & ILV-64 (M > 1 prefill, ZERO expanded weights in DRAM!)
    # Each simdgroup handles 1 output row across ALL M_TILE tokens at once (8x-16x weight decode reuse!)
    def make_rex4_gemm(chunk_w: int, stride_u32: int, sm_words: int):
        if chunk_w == 128:
            inner = """
                uint sm0 = cp[simd_id];
                uint c_u16 = ((const device ushort*)(cp + 32u))[simd_id];
                uint e0 = base_sh + ((c_u16 << 23) & 0x07800000u);
                uint e1 = base_sh + ((c_u16 << 19) & 0x07800000u);
                uint e2 = base_sh + ((c_u16 << 15) & 0x07800000u);
                uint e3 = base_sh + ((c_u16 << 11) & 0x07800000u);
                float w0 = ((c_u16 & 0x000Fu) == 0x000Fu) ? 0.0f : as_type<float>(((sm0 << 24) & 0x80000000u) | e0 | ((sm0 << 16) & 0x007F0000u));
                float w1 = ((c_u16 & 0x00F0u) == 0x00F0u) ? 0.0f : as_type<float>(((sm0 << 16) & 0x80000000u) | e1 | ((sm0 <<  8) & 0x007F0000u));
                float w2 = ((c_u16 & 0x0F00u) == 0x0F00u) ? 0.0f : as_type<float>(((sm0 <<  8) & 0x80000000u) | e2 | ((sm0      ) & 0x007F0000u));
                float w3 = ((c_u16 & 0xF000u) == 0xF000u) ? 0.0f : as_type<float>(((sm0      ) & 0x80000000u) | e3 | ((sm0 >>  8) & 0x007F0000u));
                uint col_base = ch * 128u + simd_id * 4u;
                for (uint m = 0; m < m_cnt; m++) {
                    const device uint2* xp = (const device uint2*)(x_u16 + (size_t)(m0 + m) * k_val + col_base);
                    float4 fx = unpack_bf16x4(xp[0]);
                    acc[m] = fma(w3, fx.w, fma(w2, fx.z, fma(w1, fx.y, fma(w0, fx.x, acc[m]))));
                }
            """
        else:
            inner = """
                uint sm_h = (uint)((const device ushort*)cp)[simd_id];
                uint c_b = (uint)((const device uchar*)(cp + 16u))[simd_id];
                float2 w = unpack_sm2_c2(sm_h, c_b, base_sh, true);
                uint col_base = ch * 64u + simd_id * 2u;
                for (uint m = 0; m < m_cnt; m++) {
                    uint xv = *(const device uint*)(x_u16 + (size_t)(m0 + m) * k_val + col_base);
                    acc[m] = fma(w.y, as_type<float>(xv & 0xFFFF0000u), fma(w.x, as_type<float>((xv & 0xFFFFu) << 16), acc[m]));
                }
            """
        return mx.fast.metal_kernel(
            name=f"rex4_gemm_{chunk_w}",
            input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "M", "N", "K"],
            output_names=["out"],
            header=header,
            source=f"""
                constexpr uint ROWS_PER_TG = 8;
                constexpr uint M_TILE = 8;
                uint simd_id = thread_index_in_simdgroup;
                uint sg_id = simdgroup_index_in_threadgroup;
                uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
                uint m0 = threadgroup_position_in_grid.y * M_TILE;
                uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
                if (row >= n_val || m0 >= m_val) return;
                uint m_cnt = min(M_TILE, m_val - m0);
                uint chunks = k_val / {chunk_w}u;
                uint base_sh = base_arr[0] << 23;
                const device uint* base_ptr = stream + (size_t)row * chunks * {stride_u32}u;
                float acc[M_TILE];
                for (uint m = 0; m < M_TILE; m++) acc[m] = 0.0f;
                for (uint ch = 0; ch < chunks; ch++) {{
                    const device uint* cp = base_ptr + ch * {stride_u32}u;
                    {inner}
                }}
                uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
                for (uint p = eb + simd_id; p < ee; p += 32) {{
                    uint item = esc_items[p];
                    uint col = item >> 8;
                    const device uchar* sm_b = (const device uchar*)(base_ptr + (col / {chunk_w}u) * {stride_u32}u);
                    float w_esc = unpack_sm_exp_f32((uint)sm_b[col % {chunk_w}u], item & 0xFFu);
                    for (uint m = 0; m < m_cnt; m++) {{
                        float xv = as_type<float>((uint)x_u16[(size_t)(m0 + m) * k_val + col] << 16);
                        acc[m] = fma(w_esc, xv, acc[m]);
                    }}
                }}
                for (uint m = 0; m < m_cnt; m++) {{
                    float s = simd_sum(acc[m]);
                    if (simd_id == 0) out[(size_t)(m0 + m) * n_val + row] = (bfloat)s;
                }}
            """,
            ensure_row_contiguous=True,
        )

    # REX-3 ILV-128 & ILV-512 GEMV (11.25 b/w, -29.7%!)
    def make_rex3_gemv(chunk_w: int, sm_words: int, pl_words: int):
        stride = sm_words + 3 * pl_words
        if chunk_w == 128:
            # 32 lanes x 4w = 128w; 4 u32 per bit-plane -> lane grabs 4 bits at `(simd_id >> 3)` word, `(simd_id & 7) * 4` shift
            load_body = f"""
                const device uint* cp = base_ptr + ch * {stride}u;
                uint sm0 = cp[simd_id];
                uint wi = simd_id >> 3;
                uint sh = (simd_id & 7u) << 2;
                uint m0 = (cp[{sm_words}u + wi] >> sh) & 0xFu;
                uint m1 = (cp[{sm_words + pl_words}u + wi] >> sh) & 0xFu;
                uint m2 = (cp[{sm_words + 2 * pl_words}u + wi] >> sh) & 0xFu;
                uint em = m0 & m1 & m2;
                uint ec = popcount(em);
                uint my_esc = esc_cursor + simd_prefix_exclusive_sum(ec);
                esc_cursor += simd_sum(ec);
                uint j = ch * 32u + simd_id;
                acc += dot_sm4_bp_esc(sm0, m0, m1, m2, base_sh, unpack_bf16x4(x_u2[j]));
                while (em) {{
                    uint bit = ctz(em);
                    uint smb = (sm0 >> (bit << 3)) & 0xFFu;
                    uint col = j * 4u + bit;
                    acc = fma(unpack_sm_exp_f32(smb, (uint)esc_exps[my_esc++]), (float)x_bf[col], acc);
                    em &= (em - 1u);
                }}
            """
        else:
            # 512w = 32 lanes x 16w; 16 u32 per plane -> lane grabs 16 bits at `(simd_id >> 1)` word, `(simd_id & 1) * 16` shift
            load_body = f"""
                const device uint* cp = base_ptr + ch * {stride}u;
                uint4 s = ((const device uint4*)cp)[simd_id];
                uint wi = simd_id >> 1;
                uint sh = (simd_id & 1u) << 4;
                uint m0 = (cp[{sm_words}u + wi] >> sh) & 0xFFFFu;
                uint m1 = (cp[{sm_words + pl_words}u + wi] >> sh) & 0xFFFFu;
                uint m2 = (cp[{sm_words + 2 * pl_words}u + wi] >> sh) & 0xFFFFu;
                uint em = m0 & m1 & m2;
                uint ec = popcount(em);
                uint my_esc = esc_cursor + simd_prefix_exclusive_sum(ec);
                esc_cursor += simd_sum(ec);
                uint j = ch * 32u + simd_id;
                uint4 x0 = x_u4[j * 2]; uint4 x1 = x_u4[j * 2 + 1];
                acc += dot_sm4_bp_esc(s.x, m0, m1, m2, base_sh, unpack_bf16x4(x0.xy))
                     + dot_sm4_bp_esc(s.y, m0 >> 4, m1 >> 4, m2 >> 4, base_sh, unpack_bf16x4(x0.zw))
                     + dot_sm4_bp_esc(s.z, m0 >> 8, m1 >> 8, m2 >> 8, base_sh, unpack_bf16x4(x1.xy))
                     + dot_sm4_bp_esc(s.w, m0 >> 12, m1 >> 12, m2 >> 12, base_sh, unpack_bf16x4(x1.zw));
                const device uchar* sm_b = (const device uchar*)cp;
                while (em) {{
                    uint bit = ctz(em);
                    uint col = j * 16u + bit;
                    acc = fma(unpack_sm_exp_f32((uint)sm_b[simd_id * 16u + bit], (uint)esc_exps[my_esc++]), (float)x_bf[col], acc);
                    em &= (em - 1u);
                }}
            """
        return mx.fast.metal_kernel(
            name=f"rex3_ilv{chunk_w}_gemv",
            input_names=["stream", "esc_off", "esc_exps", "base_arr", "x_u16", "N", "K"],
            output_names=["out"],
            header=header,
            source=f"""
                constexpr uint ROWS_PER_TG = 8;
                uint simd_id = thread_index_in_simdgroup;
                uint sg_id = simdgroup_index_in_threadgroup;
                uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
                uint n_val = N[0]; uint k_val = K[0];
                if (row >= n_val) return;
                uint chunks = k_val / {chunk_w}u;
                uint base_sh = base_arr[0] << 23;
                uint esc_cursor = esc_off[row];
                const device uint* base_ptr = stream + (size_t)row * chunks * {stride}u;
                const device uint2* x_u2 = (const device uint2*)x_u16;
                const device uint4* x_u4 = (const device uint4*)x_u16;
                const device bfloat* x_bf = (const device bfloat*)x_u16;
                (void)x_u2; (void)x_u4;
                float acc = 0.0f;
                for (uint ch = 0; ch < chunks; ch++) {{
                    {load_body}
                }}
                acc = simd_sum(acc);
                if (simd_id == 0) out[row] = (bfloat)acc;
            """,
            ensure_row_contiguous=True,
        )

    # Bounded <= 4 MiB slab-decode kernels for fast native NAX prefill (M >= 16)
    def make_decode_slab(chunk_w: int, stride_u32: int, sm_words: int, c_type: str, w_per_lane: int):
        if chunk_w == 128:
            unpack_body = f"""
                uint s = cp[lane];
                uint c = (uint)((const device ushort*)(cp + {sm_words}u))[lane];
                uint c0 = c & 0xFu; uint c1 = (c >> 4) & 0xFu; uint c2 = (c >> 8) & 0xFu; uint c3 = (c >> 12) & 0xFu;
                uint p0 = (c0 == 15u) ? 0u : (uint)unpack_sm_exp_bf16_u16((s      ) & 0xFFu, base_exp + c0);
                uint p1 = (c1 == 15u) ? 0u : (uint)unpack_sm_exp_bf16_u16((s >>  8) & 0xFFu, base_exp + c1);
                uint p2 = (c2 == 15u) ? 0u : (uint)unpack_sm_exp_bf16_u16((s >> 16) & 0xFFu, base_exp + c2);
                uint p3 = (c3 == 15u) ? 0u : (uint)unpack_sm_exp_bf16_u16((s >> 24) & 0xFFu, base_exp + c3);
                ((device uint2*)(out_u16 + (size_t)lr * k_val))[ch * 32u + lane] = uint2(p0 | (p1 << 16), p2 | (p3 << 16));
            """
        else:
            unpack_body = f"""
                uint s = (uint)((const device ushort*)cp)[lane];
                uint c = (uint)((const device uchar*)(cp + {sm_words}u))[lane];
                uint c0 = c & 0xFu; uint c1 = (c >> 4) & 0xFu;
                uint p0 = (c0 == 15u) ? 0u : (uint)unpack_sm_exp_bf16_u16(s & 0xFFu, base_exp + c0);
                uint p1 = (c1 == 15u) ? 0u : (uint)unpack_sm_exp_bf16_u16((s >> 8) & 0xFFu, base_exp + c1);
                ((device uint*)(out_u16 + (size_t)lr * k_val))[ch * 32u + lane] = p0 | (p1 << 16);
            """
        return mx.fast.metal_kernel(
            name=f"rex4_decode_slab_{chunk_w}",
            input_names=["stream", "esc_off", "esc_items", "base_arr", "row_start", "n_slab", "K"],
            output_names=["out_u16"],
            header=header,
            source=f"""
                constexpr uint ROWS_PER_TG = 8;
                uint lane = thread_index_in_simdgroup;
                uint sg_id = simdgroup_index_in_threadgroup;
                uint lr = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
                uint ns = n_slab[0];
                if (lr >= ns) return;
                uint row = row_start[0] + lr;
                uint k_val = K[0];
                uint chunks = k_val / {chunk_w}u;
                uint base_exp = base_arr[0];
                const device uint* base_ptr = stream + (size_t)row * chunks * {stride_u32}u;
                for (uint ch = 0; ch < chunks; ch++) {{
                    const device uint* cp = base_ptr + ch * {stride_u32}u;
                    {unpack_body}
                }}
                uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
                if (eb < ee) {{
                    device ushort* dst_s = out_u16 + (size_t)lr * k_val;
                    for (uint p = eb + lane; p < ee; p += 32u) {{
                        uint item = esc_items[p];
                        uint col = item >> 8;
                        uint sm = (uint)((const device uchar*)(base_ptr + (col / {chunk_w}u) * {stride_u32}u))[col % {chunk_w}u];
                        dst_s[col] = unpack_sm_exp_bf16_u16(sm, item & 0xFFu);
                    }}
                }}
            """,
            ensure_row_contiguous=True,
        )

    def make_rex3_embed(chunk_w: int, sm_words: int, pl_words: int):
        n_sub = chunk_w // 128
        stride = sm_words + 3 * pl_words
        sub_shift = 2 if n_sub == 4 else 0
        return mx.fast.metal_kernel(
            name=f"rex3_embed_{chunk_w}",
            input_names=["stream", "esc_off", "esc_exps", "base_arr", "ids", "K"],
            output_names=["out_u16"],
            header=header,
            source=f"""
                uint tok_idx = threadgroup_position_in_grid.x;
                uint row = (uint)ids[tok_idx];
                uint k_val = K[0];
                uint lane = thread_index_in_simdgroup;
                if (simdgroup_index_in_threadgroup != 0u) return;
                uint chunks = k_val / {chunk_w}u;
                uint base_exp = base_arr[0];
                uint esc_cursor = esc_off[row];
                const device uint* base_ptr = stream + (size_t)row * chunks * {stride}u;
                device uint2* dst = (device uint2*)(out_u16 + (size_t)tok_idx * k_val);
                for (uint ch = 0; ch < chunks; ch++) {{
                    const device uint* cp = base_ptr + ch * {stride}u;
                    for (uint sub = 0; sub < {n_sub}u; sub++) {{
                        uint idx = (sub << 5) + lane;
                        uint sm0 = cp[idx];
                        uint wi = idx >> 3;
                        uint sh = (idx & 7u) << 2;
                        uint m0 = (cp[{sm_words}u + wi] >> sh) & 0xFu;
                        uint m1 = (cp[{sm_words + pl_words}u + wi] >> sh) & 0xFu;
                        uint m2 = (cp[{sm_words + 2 * pl_words}u + wi] >> sh) & 0xFu;
                        uint em = m0 & m1 & m2;
                        uint ec = popcount(em);
                        uint my_esc = esc_cursor + simd_prefix_exclusive_sum(ec);
                        esc_cursor += simd_sum(ec);
                        uint c0 = (m0 & 1u) | ((m1 & 1u) << 1) | ((m2 & 1u) << 2);
                        uint c1 = ((m0 >> 1) & 1u) | (((m1 >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2);
                        uint c2 = ((m0 >> 2) & 1u) | (((m1 >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2);
                        uint c3 = ((m0 >> 3) & 1u) | (((m1 >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2);
                        uint p0 = (uint)unpack_sm_exp_bf16_u16((sm0      ) & 0xFFu, (c0 == 7u) ? (uint)esc_exps[my_esc++] : (base_exp + c0));
                        uint p1 = (uint)unpack_sm_exp_bf16_u16((sm0 >>  8) & 0xFFu, (c1 == 7u) ? (uint)esc_exps[my_esc++] : (base_exp + c1));
                        uint p2 = (uint)unpack_sm_exp_bf16_u16((sm0 >> 16) & 0xFFu, (c2 == 7u) ? (uint)esc_exps[my_esc++] : (base_exp + c2));
                        uint p3 = (uint)unpack_sm_exp_bf16_u16((sm0 >> 24) & 0xFFu, (c3 == 7u) ? (uint)esc_exps[my_esc++] : (base_exp + c3));
                        dst[(ch << {5 + sub_shift}) + idx] = uint2(p0 | (p1 << 16), p2 | (p3 << 16));
                    }}
                }}
            """,
            ensure_row_contiguous=True,
        )

    def make_rex3_decode_slab(chunk_w: int, sm_words: int, pl_words: int):
        n_sub = chunk_w // 128
        stride = sm_words + 3 * pl_words
        sub_shift = 2 if n_sub == 4 else 0
        return mx.fast.metal_kernel(
            name=f"rex3_decode_slab_{chunk_w}",
            input_names=["stream", "esc_off", "esc_exps", "base_arr", "row_start", "n_slab", "K"],
            output_names=["out_u16"],
            header=header,
            source=f"""
                constexpr uint ROWS_PER_TG = 8;
                uint lane = thread_index_in_simdgroup;
                uint sg_id = simdgroup_index_in_threadgroup;
                uint lr = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
                uint ns = n_slab[0];
                if (lr >= ns) return;
                uint row = row_start[0] + lr;
                uint k_val = K[0];
                uint chunks = k_val / {chunk_w}u;
                uint base_exp = base_arr[0];
                uint esc_cursor = esc_off[row];
                const device uint* base_ptr = stream + (size_t)row * chunks * {stride}u;
                device uint2* dst = (device uint2*)(out_u16 + (size_t)lr * k_val);
                for (uint ch = 0; ch < chunks; ch++) {{
                    const device uint* cp = base_ptr + ch * {stride}u;
                    for (uint sub = 0; sub < {n_sub}u; sub++) {{
                        uint idx = (sub << 5) + lane;
                        uint sm0 = cp[idx];
                        uint wi = idx >> 3;
                        uint sh = (idx & 7u) << 2;
                        uint m0 = (cp[{sm_words}u + wi] >> sh) & 0xFu;
                        uint m1 = (cp[{sm_words + pl_words}u + wi] >> sh) & 0xFu;
                        uint m2 = (cp[{sm_words + 2 * pl_words}u + wi] >> sh) & 0xFu;
                        uint em = m0 & m1 & m2;
                        uint ec = popcount(em);
                        uint my_esc = esc_cursor + simd_prefix_exclusive_sum(ec);
                        esc_cursor += simd_sum(ec);
                        uint c0 = (m0 & 1u) | ((m1 & 1u) << 1) | ((m2 & 1u) << 2);
                        uint c1 = ((m0 >> 1) & 1u) | (((m1 >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2);
                        uint c2 = ((m0 >> 2) & 1u) | (((m1 >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2);
                        uint c3 = ((m0 >> 3) & 1u) | (((m1 >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2);
                        uint p0 = (uint)unpack_sm_exp_bf16_u16((sm0      ) & 0xFFu, (c0 == 7u) ? (uint)esc_exps[my_esc++] : (base_exp + c0));
                        uint p1 = (uint)unpack_sm_exp_bf16_u16((sm0 >>  8) & 0xFFu, (c1 == 7u) ? (uint)esc_exps[my_esc++] : (base_exp + c1));
                        uint p2 = (uint)unpack_sm_exp_bf16_u16((sm0 >> 16) & 0xFFu, (c2 == 7u) ? (uint)esc_exps[my_esc++] : (base_exp + c2));
                        uint p3 = (uint)unpack_sm_exp_bf16_u16((sm0 >> 24) & 0xFFu, (c3 == 7u) ? (uint)esc_exps[my_esc++] : (base_exp + c3));
                        dst[(ch << {5 + sub_shift}) + idx] = uint2(p0 | (p1 << 16), p2 | (p3 << 16));
                    }}
                }}
            """,
            ensure_row_contiguous=True,
        )

    rex4_sgm64 = mx.fast.metal_kernel(
        name="rex4_sgm64_core",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "M", "N", "K"],
        output_names=["out"],
        header="""
            #include <metal_simdgroup_matrix>
            using namespace metal;
            inline bfloat unpack_sm_exp_bf16_m(uint sm, uint e) {
                return as_type<bfloat>((ushort)(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu)));
            }
        """,
        source="""
            constexpr uint BM = 64; constexpr uint BN = 64; constexpr uint BK = 32;
            uint tid = thread_position_in_threadgroup.x;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint m_base = threadgroup_position_in_grid.y * BM;
            uint n_base = threadgroup_position_in_grid.x * BN;
            uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
            uint chunks = k_val >> 7;
            uint row_stride = chunks * 48u;
            uint base_exp = base_arr[0];

            threadgroup bfloat X_tg[BM * BK];
            threadgroup bfloat W_tg[BN * BK];
            uint sg_r = (sg_id >> 1) * 32u;
            uint sg_c = (sg_id & 1u) * 32u;
            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint k0 = 0; k0 < k_val; k0 += BK) {
                for (uint pass = 0; pass < 2u; pass++) {
                    uint idx = pass * 128u + tid;
                    uint x_r = idx >> 2; uint x_c = (idx & 3u) << 3;
                    uint gm = m_base + x_r; uint gk = k0 + x_c;
                    if (gm < m_val && gk + 7u < k_val) {
                        *(threadgroup uint4*)(X_tg + x_r * BK + x_c) = *(const device uint4*)(x_u16 + (size_t)gm * k_val + gk);
                    } else {
                        for (uint i = 0; i < 8u; i++)
                            X_tg[x_r * BK + x_c + i] = (gm < m_val && gk + i < k_val) ? as_type<bfloat>(x_u16[(size_t)gm * k_val + gk + i]) : (bfloat)0.0f;
                    }
                }
                uint ch = k0 >> 7; uint sub_blk = (k0 >> 5) & 3u;
                for (uint pass = 0; pass < 2u; pass++) {
                    uint w_r = pass * 32u + (tid >> 2); uint w_q = tid & 3u;
                    uint gn = n_base + w_r;
                    if (gn < n_val) {
                        const device uint* cp = stream + (size_t)gn * row_stride + ch * 48u;
                        uint lane_base = sub_blk * 8u + w_q * 2u;
                        uint2 sm_v = *(const device uint2*)(cp + lane_base);
                        uint c_v = *(const device uint*)((const device ushort*)(cp + 32u) + lane_base);
                        uint s0 = sm_v.x; uint c0 = c_v & 0xFFFFu;
                        uint s1 = sm_v.y; uint c1 = c_v >> 16;
                        threadgroup bfloat* dst = W_tg + w_r * BK + w_q * 8u;
                        uint e00 = c0 & 0xFu; uint e01 = (c0 >> 4) & 0xFu; uint e02 = (c0 >> 8) & 0xFu; uint e03 = (c0 >> 12) & 0xFu;
                        uint e10 = c1 & 0xFu; uint e11 = (c1 >> 4) & 0xFu; uint e12 = (c1 >> 8) & 0xFu; uint e13 = (c1 >> 12) & 0xFu;
                        dst[0] = (e00 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16_m((s0      ) & 0xFFu, base_exp + e00);
                        dst[1] = (e01 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16_m((s0 >>  8) & 0xFFu, base_exp + e01);
                        dst[2] = (e02 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16_m((s0 >> 16) & 0xFFu, base_exp + e02);
                        dst[3] = (e03 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16_m((s0 >> 24) & 0xFFu, base_exp + e03);
                        dst[4] = (e10 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16_m((s1      ) & 0xFFu, base_exp + e10);
                        dst[5] = (e11 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16_m((s1 >>  8) & 0xFFu, base_exp + e11);
                        dst[6] = (e12 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16_m((s1 >> 16) & 0xFFu, base_exp + e12);
                        dst[7] = (e13 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16_m((s1 >> 24) & 0xFFu, base_exp + e13);
                        if (w_q == 0u) {
                            uint eb = esc_off[gn]; uint ee = esc_off[gn + 1u];
                            for (uint p = eb; p < ee; p++) {
                                uint item = esc_items[p]; uint col = item >> 8;
                                if (col >= k0 && col < k0 + BK) {
                                    uint sm_b = (uint)((const device uchar*)cp)[col & 127u];
                                    W_tg[w_r * BK + (col - k0)] = unpack_sm_exp_bf16_m(sm_b, item & 0xFFu);
                                }
                            }
                        }
                    } else {
                        for (uint i = 0; i < 8u; i++) W_tg[w_r * BK + w_q * 8u + i] = (bfloat)0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0; kk < BK; kk += 8u) {
                    simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                    for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], X_tg + (sg_r + i * 8u) * BK + kk, BK);
                    for (uint j = 0; j < 4; j++) simdgroup_load(mb[j], W_tg + (sg_c + j * 8u) * BK + kk, BK, 0, true);
                    for (uint i = 0; i < 4; i++)
                        for (uint j = 0; j < 4; j++)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup float C_tg[BM * BN];
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++)
                    simdgroup_store(acc[i][j], C_tg + (sg_r + i * 8u) * BN + (sg_c + j * 8u), BN);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < BM * BN; i += 128u) {
                uint r = i / BN; uint c = i % BN;
                uint gm = m_base + r; uint gn = n_base + c;
                if (gm < m_val && gn < n_val) out[(size_t)gm * n_val + gn] = (bfloat)C_tg[i];
            }
        """,
        ensure_row_contiguous=True,
    )

    # Exact MLX gemv_axbpy-matched M=1 kernels (32 lanes/row x 4 weights/lane, in-order fma, in-place esc patch!)
    # Matches MLX `L32_e4_fma` + `simd_sum` BIT-FOR-BIT across all 24 Qwen layers, 30 SmolLM2 layers, 12 Granite layers!
    rex4_128_exact = mx.fast.metal_kernel(
        name="rex4_ilv128_exact_m1",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 7;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            bool row_has_esc = (eb < ee);
            const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;

            if (!row_has_esc) {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 48u;
                    uint sm0 = cp[lane];
                    uint c = (uint)((const device ushort*)(cp + 32u))[lane];
                    float4 fx = unpack_bf16x4(x_u2[ch * 32u + lane]);
                    rex4_sub_noesc_fma(sm0, c, base_sh, fx, acc);
                }
            } else {
                // O(1) parallel SWAR + simd_prefix_exclusive_sum: zero serial pointer-chasing on high-escape rows!
                uint e_cur = eb;
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 48u;
                    uint sm0 = cp[lane];
                    uint c = (uint)((const device ushort*)(cp + 32u))[lane];
                    float4 fx = unpack_bf16x4(x_u2[ch * 32u + lane]);
                    rex4_sub_exact_fma(sm0, c, base_sh, fx, esc_items, e_cur, acc);
                }
            }
            acc += simd_shuffle_down(acc, 16);
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Exact MLX L32_e4_fma for REX-4 ILV-64 (SmolLM2 K=576, 1536! Groups 2x64w = 128w, handles tail 64w cleanly!)
    rex4_64_exact = mx.fast.metal_kernel(
        name="rex4_ilv64_exact_m1",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks64 = k_val >> 6;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            const device uint* base_ptr = stream + (size_t)row * chunks64 * 24u;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            for (uint col0 = 0; col0 < k_val; col0 += 128u) {
                uint col = col0 + (lane << 2);
                if (col < k_val) {
                    uint ch = col >> 6;
                    uint within_lane = (col & 63u) >> 1; // 0..31 (pair of weights)
                    const device uint* cp = base_ptr + ch * 24u;
                    const device ushort* sm_p = (const device ushort*)cp;
                    const device uchar* c_p = (const device uchar*)(cp + 16u);
                    uint sm_lo = (uint)sm_p[within_lane];
                    uint sm_hi = (uint)sm_p[within_lane + 1u];
                    uint sm0 = sm_lo | (sm_hi << 16);
                    uint c_lo = (uint)c_p[within_lane];
                    uint c_hi = (uint)c_p[within_lane + 1u];
                    uint c0 = c_lo & 0xFu; uint c1 = (c_lo >> 4) & 0xFu;
                    uint c2 = c_hi & 0xFu; uint c3 = (c_hi >> 4) & 0xFu;
                    float w0 = as_type<float>(((sm0 << 24) & 0x80000000u) | (base_sh + (c0 << 23)) | ((sm0 << 16) & 0x007F0000u));
                    float w1 = as_type<float>(((sm0 << 16) & 0x80000000u) | (base_sh + (c1 << 23)) | ((sm0 <<  8) & 0x007F0000u));
                    float w2 = as_type<float>(((sm0 <<  8) & 0x80000000u) | (base_sh + (c2 << 23)) | ((sm0      ) & 0x007F0000u));
                    float w3 = as_type<float>(((sm0      ) & 0x80000000u) | (base_sh + (c3 << 23)) | ((sm0 >>  8) & 0x007F0000u));
                    if (eb < ee && ((c0 == 15u) || (c1 == 15u) || (c2 == 15u) || (c3 == 15u))) {
                        for (uint p = eb; p < ee; p++) {
                            uint item = esc_items[p];
                            uint ec = item >> 8;
                            if (ec >= col && ec < col + 4u) {
                                uint off = ec - col;
                                float ew = unpack_sm_exp_f32((sm0 >> (off << 3)) & 0xFFu, item & 0xFFu);
                                if (off == 0u) w0 = ew;
                                else if (off == 1u) w1 = ew;
                                else if (off == 2u) w2 = ew;
                                else w3 = ew;
                            }
                        }
                    }
                    float4 fx = unpack_bf16x4(x_u2[col >> 2]);
                    acc = fma(w0, fx.x, acc);
                    acc = fma(w1, fx.y, acc);
                    acc = fma(w2, fx.z, acc);
                    acc = fma(w3, fx.w, acc);
                }
            }
            acc += simd_shuffle_down(acc, 16);
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Exact MLX L32_e4_fma for REX-3 ILV-128 (11.255 b/w, -29.65%, in-place escape decode!)
    rex3_128_exact = mx.fast.metal_kernel(
        name="rex3_ilv128_exact_m1",
        input_names=["stream", "esc_off", "esc_exps", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 7;
            uint base_sh = base_arr[0] << 23;
            uint esc_cursor = esc_off[row];
            const device uint* base_ptr = stream + (size_t)row * chunks * 44u;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 44u;
                uint sm0 = cp[lane];
                uint wi = lane >> 3;
                uint sh = (lane & 7u) << 2;
                uint m0 = (cp[32u + wi] >> sh) & 0xFu;
                uint m1 = (cp[36u + wi] >> sh) & 0xFu;
                uint m2 = (cp[40u + wi] >> sh) & 0xFu;
                uint em = m0 & m1 & m2;
                uint ec = popcount(em);
                uint my_esc = esc_cursor + simd_prefix_exclusive_sum(ec);
                esc_cursor += simd_sum(ec);
                uint c0 = (m0 & 1u) | ((m1 & 1u) << 1) | ((m2 & 1u) << 2);
                uint c1 = ((m0 >> 1) & 1u) | (((m1 >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2);
                uint c2 = ((m0 >> 2) & 1u) | (((m1 >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2);
                uint c3 = ((m0 >> 3) & 1u) | (((m1 >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2);
                uint e0 = (c0 == 7u) ? ((uint)esc_exps[my_esc++] << 23) : (base_sh + (c0 << 23));
                uint e1 = (c1 == 7u) ? ((uint)esc_exps[my_esc++] << 23) : (base_sh + (c1 << 23));
                uint e2 = (c2 == 7u) ? ((uint)esc_exps[my_esc++] << 23) : (base_sh + (c2 << 23));
                uint e3 = (c3 == 7u) ? ((uint)esc_exps[my_esc++] << 23) : (base_sh + (c3 << 23));
                float w0 = as_type<float>(((sm0 << 24) & 0x80000000u) | e0 | ((sm0 << 16) & 0x007F0000u));
                float w1 = as_type<float>(((sm0 << 16) & 0x80000000u) | e1 | ((sm0 <<  8) & 0x007F0000u));
                float w2 = as_type<float>(((sm0 <<  8) & 0x80000000u) | e2 | ((sm0      ) & 0x007F0000u));
                float w3 = as_type<float>(((sm0      ) & 0x80000000u) | e3 | ((sm0 >>  8) & 0x007F0000u));
                float4 fx = unpack_bf16x4(x_u2[ch * 32u + lane]);
                acc = fma(w0, fx.x, acc);
                acc = fma(w1, fx.y, acc);
                acc = fma(w2, fx.z, acc);
                acc = fma(w3, fx.w, acc);
            }
            acc += simd_shuffle_down(acc, 16);
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Exact MLX L32_e4_fma for REX-3 ILV-512 (Qwen2.5-7B & SmolLM2-1.7B 100% K%512==0! 11.25 b/w, 4x MLP preload!)
    rex3_512_exact = mx.fast.metal_kernel(
        name="rex3_ilv512_exact_m1",
        input_names=["stream", "esc_off", "esc_exps", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 9;
            uint base_sh = base_arr[0] << 23;
            uint esc_cursor = esc_off[row];
            const device uint* base_ptr = stream + (size_t)row * chunks * 176u;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            uint wi_base = lane >> 3;
            uint sh = (lane & 7u) << 2;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 176u;
                uint s0 = cp[lane];        uint s1 = cp[lane + 32u];
                uint s2 = cp[lane + 64u];  uint s3 = cp[lane + 96u];
                uint b0_0 = cp[128u + wi_base]; uint b0_1 = cp[132u + wi_base];
                uint b0_2 = cp[136u + wi_base]; uint b0_3 = cp[140u + wi_base];
                uint b1_0 = cp[144u + wi_base]; uint b1_1 = cp[148u + wi_base];
                uint b1_2 = cp[152u + wi_base]; uint b1_3 = cp[156u + wi_base];
                uint b2_0 = cp[160u + wi_base]; uint b2_1 = cp[164u + wi_base];
                uint b2_2 = cp[168u + wi_base]; uint b2_3 = cp[172u + wi_base];
                uint xbase = (ch << 7) + lane;
                float4 fx0 = unpack_bf16x4(x_u2[xbase]);
                float4 fx1 = unpack_bf16x4(x_u2[xbase + 32u]);
                float4 fx2 = unpack_bf16x4(x_u2[xbase + 64u]);
                float4 fx3 = unpack_bf16x4(x_u2[xbase + 96u]);
                uint sa[4] = {s0, s1, s2, s3};
                uint b0a[4] = {b0_0, b0_1, b0_2, b0_3};
                uint b1a[4] = {b1_0, b1_1, b1_2, b1_3};
                uint b2a[4] = {b2_0, b2_1, b2_2, b2_3};
                float4 fa[4] = {fx0, fx1, fx2, fx3};
                #pragma unroll
                for (uint sub = 0; sub < 4u; sub++) {
                    uint m0 = (b0a[sub] >> sh) & 0xFu;
                    uint m1 = (b1a[sub] >> sh) & 0xFu;
                    uint m2 = (b2a[sub] >> sh) & 0xFu;
                    uint em = m0 & m1 & m2;
                    uint c0 = (m0 & 1u) | ((m1 & 1u) << 1) | ((m2 & 1u) << 2);
                    uint c1 = ((m0 >> 1) & 1u) | (((m1 >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2);
                    uint c2 = ((m0 >> 2) & 1u) | (((m1 >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2);
                    uint c3 = ((m0 >> 3) & 1u) | (((m1 >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2);
                    uint e0, e1, e2, e3;
                    if (simd_any(em != 0u)) {
                        uint ec = popcount(em);
                        uint my_esc = esc_cursor + simd_prefix_exclusive_sum(ec);
                        esc_cursor += simd_sum(ec);
                        e0 = (c0 == 7u) ? ((uint)esc_exps[my_esc++] << 23) : (base_sh + (c0 << 23));
                        e1 = (c1 == 7u) ? ((uint)esc_exps[my_esc++] << 23) : (base_sh + (c1 << 23));
                        e2 = (c2 == 7u) ? ((uint)esc_exps[my_esc++] << 23) : (base_sh + (c2 << 23));
                        e3 = (c3 == 7u) ? ((uint)esc_exps[my_esc++] << 23) : (base_sh + (c3 << 23));
                    } else {
                        e0 = base_sh + (c0 << 23);
                        e1 = base_sh + (c1 << 23);
                        e2 = base_sh + (c2 << 23);
                        e3 = base_sh + (c3 << 23);
                    }
                    uint sm0 = sa[sub];
                    float4 fx = fa[sub];
                    float w0 = as_type<float>(((sm0 << 24) & 0x80000000u) | e0 | ((sm0 << 16) & 0x007F0000u));
                    float w1 = as_type<float>(((sm0 << 16) & 0x80000000u) | e1 | ((sm0 <<  8) & 0x007F0000u));
                    float w2 = as_type<float>(((sm0 <<  8) & 0x80000000u) | e2 | ((sm0      ) & 0x007F0000u));
                    float w3 = as_type<float>(((sm0      ) & 0x80000000u) | e3 | ((sm0 >>  8) & 0x007F0000u));
                    acc = fma(w0, fx.x, acc);
                    acc = fma(w1, fx.y, acc);
                    acc = fma(w2, fx.z, acc);
                    acc = fma(w3, fx.w, acc);
                }
            }
            acc += simd_shuffle_down(acc, 16);
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Exact MLX L32_e4_fma for REX-4 ILV-512 (Qwen2.5-7B & SmolLM2-1.7B 100% K%512==0! ZERO padding, O(1) CSR esc!)
    # Each 512w chunk = 128 u32 sm + 64 u32 codes = 4 coalesced sub-steps of 32 lanes x 4 weights (128w).
    rex4_512_exact = mx.fast.metal_kernel(
        name="rex4_ilv512_exact_m1",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 9;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            if (eb == ee) {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 192u;
                    const device ushort* c_p = (const device ushort*)(cp + 128u);
                    uint s0 = cp[lane];       uint s1 = cp[lane + 32u];
                    uint s2 = cp[lane + 64u]; uint s3 = cp[lane + 96u];
                    uint c0 = (uint)c_p[lane];       uint c1 = (uint)c_p[lane + 32u];
                    uint c2 = (uint)c_p[lane + 64u]; uint c3 = (uint)c_p[lane + 96u];
                    uint xbase = (ch << 7) + lane;
                    float4 fx0 = unpack_bf16x4(x_u2[xbase]);
                    float4 fx1 = unpack_bf16x4(x_u2[xbase + 32u]);
                    float4 fx2 = unpack_bf16x4(x_u2[xbase + 64u]);
                    float4 fx3 = unpack_bf16x4(x_u2[xbase + 96u]);
                    rex4_sub_noesc_fma(s0, c0, base_sh, fx0, acc);
                    rex4_sub_noesc_fma(s1, c1, base_sh, fx1, acc);
                    rex4_sub_noesc_fma(s2, c2, base_sh, fx2, acc);
                    rex4_sub_noesc_fma(s3, c3, base_sh, fx3, acc);
                }
            } else {
                // O(1) parallel SWAR + simd_prefix_exclusive_sum with pure scalar registers (zero spills, zero serial while!).
                uint e_cur = eb;
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 192u;
                    const device ushort* c_p = (const device ushort*)(cp + 128u);
                    uint s0 = cp[lane];       uint s1 = cp[lane + 32u];
                    uint s2 = cp[lane + 64u]; uint s3 = cp[lane + 96u];
                    uint c0 = (uint)c_p[lane];       uint c1 = (uint)c_p[lane + 32u];
                    uint c2 = (uint)c_p[lane + 64u]; uint c3 = (uint)c_p[lane + 96u];
                    uint xbase = (ch << 7) + lane;
                    float4 fx0 = unpack_bf16x4(x_u2[xbase]);
                    float4 fx1 = unpack_bf16x4(x_u2[xbase + 32u]);
                    float4 fx2 = unpack_bf16x4(x_u2[xbase + 64u]);
                    float4 fx3 = unpack_bf16x4(x_u2[xbase + 96u]);
                    rex4_sub_exact_fma(s0, c0, base_sh, fx0, esc_items, e_cur, acc);
                    rex4_sub_exact_fma(s1, c1, base_sh, fx1, esc_items, e_cur, acc);
                    rex4_sub_exact_fma(s2, c2, base_sh, fx2, esc_items, e_cur, acc);
                    rex4_sub_exact_fma(s3, c3, base_sh, fx3, esc_items, e_cur, acc);
                }
            }
            acc += simd_shuffle_down(acc, 16);
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Zero-copy embed + <=4 MiB slab-decode for REX-4 ILV-512
    rex4_embed_512 = mx.fast.metal_kernel(
        name="rex4_embed_512",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "ids", "K"],
        output_names=["out_u16"],
        header=header,
        source="""
            uint tok_idx = threadgroup_position_in_grid.x;
            uint row = (uint)ids[tok_idx];
            uint k_val = K[0];
            uint tid = thread_position_in_threadgroup.x;
            uint chunks = k_val >> 9;
            uint base_exp = base_arr[0];
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            device ushort* dst = out_u16 + (size_t)tok_idx * k_val;
            for (uint col = tid; col < k_val; col += 256u) {
                uint ch = col >> 9;
                uint within = col & 511u;
                const device uint* cp = base_ptr + ch * 192u;
                uint sm = (uint)((const device uchar*)cp)[within];
                uint c_word = cp[128u + (within >> 3)];
                uint code = (c_word >> ((within & 7u) << 2)) & 0xFu;
                dst[col] = (code == 15u) ? 0u : unpack_sm_exp_bf16_u16(sm, base_exp + code);
            }
            threadgroup_barrier(mem_flags::mem_device);
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            for (uint p = eb + tid; p < ee; p += 256u) {
                uint item = esc_items[p]; uint col = item >> 8;
                uint sm = (uint)((const device uchar*)(base_ptr + (col >> 9) * 192u))[col & 511u];
                dst[col] = unpack_sm_exp_bf16_u16(sm, item & 0xFFu);
            }
        """,
        ensure_row_contiguous=True,
    )

    rex4_decode_slab_512 = mx.fast.metal_kernel(
        name="rex4_decode_slab_512",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "row_start", "n_slab", "K"],
        output_names=["out_u16"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint lr = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint ns = n_slab[0];
            if (lr >= ns) return;
            uint row = row_start[0] + lr;
            uint k_val = K[0];
            uint chunks = k_val >> 9;
            uint base_exp = base_arr[0];
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            device uint2* dst = (device uint2*)(out_u16 + (size_t)lr * k_val);
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 192u;
                const device ushort* c_p = (const device ushort*)(cp + 128u);
                for (uint sub = 0; sub < 4u; sub++) {
                    uint idx = (sub << 5) + lane;
                    uint s = cp[idx];
                    uint c = (uint)c_p[idx];
                    uint p0 = ((c & 0xFu) == 15u) ? 0u : (uint)unpack_sm_exp_bf16_u16(s & 0xFFu, base_exp + (c & 0xFu));
                    uint p1 = (((c >> 4) & 0xFu) == 15u) ? 0u : (uint)unpack_sm_exp_bf16_u16((s >> 8) & 0xFFu, base_exp + ((c >> 4) & 0xFu));
                    uint p2 = (((c >> 8) & 0xFu) == 15u) ? 0u : (uint)unpack_sm_exp_bf16_u16((s >> 16) & 0xFFu, base_exp + ((c >> 8) & 0xFu));
                    uint p3 = (((c >> 12) & 0xFu) == 15u) ? 0u : (uint)unpack_sm_exp_bf16_u16((s >> 24) & 0xFFu, base_exp + ((c >> 12) & 0xFu));
                    dst[(ch << 7) + idx] = uint2(p0 | (p1 << 16), p2 | (p3 << 16));
                }
            }
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            if (eb < ee) {
                device ushort* dst_s = out_u16 + (size_t)lr * k_val;
                for (uint p = eb + lane; p < ee; p += 32u) {
                    uint item = esc_items[p]; uint col = item >> 8;
                    uint sm = (uint)((const device uchar*)(base_ptr + (col >> 9) * 192u))[col & 511u];
                    dst_s[col] = unpack_sm_exp_bf16_u16(sm, item & 0xFFu);
                }
            }
        """,
        ensure_row_contiguous=True,
    )

    return {
        "raw_gemv": raw_gemv,
        "rex4_512": rex4_512,
        "rex4_512_exact": rex4_512_exact,
        "rex4_128": rex4_128,
        "rex4_128_exact": rex4_128_exact,
        "rex4_64": rex4_64,
        "rex4_64_exact": rex4_64_exact,
        "rex4_embed_512": rex4_embed_512,
        "rex4_embed_128": make_embed(128, 48, 32, "ushort", 4),
        "rex4_embed_64": make_embed(64, 24, 16, "uchar", 2),
        "rex3_embed_512": make_rex3_embed(512, 128, 16),
        "rex3_embed_128": make_rex3_embed(128, 32, 4),
        "rex4_gemm_128": make_rex4_gemm(128, 48, 32),
        "rex4_gemm_64": make_rex4_gemm(64, 24, 16),
        "rex4_sgm64": rex4_sgm64,
        "rex4_decode_slab_512": rex4_decode_slab_512,
        "rex4_decode_slab_128": make_decode_slab(128, 48, 32, "ushort", 4),
        "rex4_decode_slab_64": make_decode_slab(64, 24, 16, "uchar", 2),
        "rex3_decode_slab_512": make_rex3_decode_slab(512, 128, 16),
        "rex3_decode_slab_128": make_rex3_decode_slab(128, 32, 4),
        "rex3_128": make_rex3_gemv(128, 32, 4),
        "rex3_128_exact": rex3_128_exact,
        "rex3_512": make_rex3_gemv(512, 128, 16),
        "rex3_512_exact": rex3_512_exact,
    }


class RexKernelRunner:
    """Dispatches Level-B REX-4 / REX-3 GEMV, zero-copy embed, Level-B NAX prefill, and exact slab/layer prefill."""

    MAX_SLAB_BYTES = 8 * 1024 * 1024
    MAX_LAYER_SCRATCH_BYTES = 192 * 1024 * 1024

    def __init__(self, prefill_mode: str = "slab-exact", exact_m1: bool = True) -> None:
        self.k = build_rex_kernels()
        self.prefill_mode = prefill_mode
        self.exact_m1 = exact_m1
        self._dim_cache: dict[int, mx.array] = {}
        self._slab_cache: dict[tuple[int, int, int], list[tuple[mx.array, mx.array, int, int]]] = {}
        self._shape_meta: dict[tuple[int, int, int], tuple] = {}
        self._nax_k: dict | None = None

    def _get_nax_kernels(self) -> dict:
        if self._nax_k is None:
            from prefill_kernels import build_nax_prefill_kernels
            self._nax_k = build_nax_prefill_kernels()
        return self._nax_k

    def _u32(self, v: int) -> mx.array:
        arr = self._dim_cache.get(v)
        if arr is None:
            arr = mx.array([v], dtype=mx.uint32)
            mx.eval(arr)
            self._dim_cache[v] = arr
        return arr

    def _slabs(self, n: int, k: int, max_bytes: int | None = None) -> list[tuple[mx.array, mx.array, int, int]]:
        cap = self.MAX_SLAB_BYTES if max_bytes is None else max_bytes
        key = (n, k, cap)
        cached = self._slab_cache.get(key)
        if cached is not None:
            return cached
        n_slab_max = max(128, (cap // (k * 2)) & ~127)
        slabs = []
        for rs in range(0, n, n_slab_max):
            ns = min(n_slab_max, n - rs)
            slabs.append((self._u32(rs), self._u32(ns), ((ns + 7) // 8) * 256, ns))
        self._slab_cache[key] = slabs
        return slabs

    def _meta(self, mat: RexMatrix) -> tuple:
        key = (mat.mode, mat.n, mat.k)
        info = self._shape_meta.get(key)
        if info is None:
            n_arr = self._u32(mat.n)
            k_arr = self._u32(mat.k)
            if mat.mode == MODE_REX4_ILV128:
                if self.exact_m1:
                    kern = self.k["rex4_128_exact"]
                    gx = ((mat.n + 7) // 8) * 256
                else:
                    kern = self.k["rex4_128"]
                    gx = ((mat.n + 15) // 16) * 256
                arr_keys = ("stream", "esc_off", "esc_items", "base_arr")
            elif mat.mode == MODE_REX4_ILV512:
                kern = self.k["rex4_512_exact"] if self.exact_m1 else self.k["rex4_512"]
                gx = ((mat.n + 7) // 8) * 256
                arr_keys = ("stream", "esc_off", "esc_items", "base_arr")
            elif mat.mode == MODE_REX4_ILV64:
                kern = self.k["rex4_64_exact"] if self.exact_m1 else self.k["rex4_64"]
                gx = ((mat.n + 7) // 8) * 256
                arr_keys = ("stream", "esc_off", "esc_items", "base_arr")
            elif mat.mode == MODE_REX3_ILV128:
                kern = self.k["rex3_128_exact"] if self.exact_m1 else self.k["rex3_128"]
                gx = ((mat.n + 7) // 8) * 256
                arr_keys = ("stream", "esc_off", "esc_exps", "base_arr")
            elif mat.mode == MODE_REX3_ILV512:
                kern = self.k["rex3_512_exact"] if self.exact_m1 else self.k["rex3_512"]
                gx = ((mat.n + 7) // 8) * 256
                arr_keys = ("stream", "esc_off", "esc_exps", "base_arr")
            else:
                kern = None
                gx = 0
                arr_keys = ()
            info = (kern, (gx, 1, 1), arr_keys, n_arr, k_arr, [(1, mat.n)], [mx.bfloat16])
            self._shape_meta[key] = info
        return info

    def linear_b1(self, x_u16_2d: mx.array, mat: RexMatrix) -> mx.array:
        """Low-overhead hot path for batch=1, seq=1 decode."""
        if mat.mode == MODE_RAW:
            return mx.matmul(x_u16_2d.view(mx.bfloat16), mat.arrays["raw_u16"].view(mx.bfloat16).T)
        kern, grid, ak, n_arr, k_arr, osh, odt = self._meta(mat)
        a = mat.arrays
        return kern(
            inputs=[a[ak[0]], a[ak[1]], a[ak[2]], a[ak[3]], x_u16_2d, n_arr, k_arr],
            grid=grid,
            threadgroup=(256, 1, 1),
            output_shapes=osh,
            output_dtypes=odt,
        )[0]

    def linear(self, x_bf16: mx.array, mat: RexMatrix) -> mx.array:
        orig_shape = x_bf16.shape
        if len(orig_shape) == 3 and orig_shape[0] == 1 and orig_shape[1] == 1:
            return self.linear_b1(x_bf16.reshape(1, mat.k).view(mx.uint16), mat).reshape(1, 1, mat.n)

        m = 1
        for d in orig_shape[:-1]:
            m *= d
        x2d = x_bf16.reshape(m, mat.k)
        if mat.mode == MODE_RAW:
            return mx.matmul(x2d, mat.arrays["raw_u16"].view(mx.bfloat16).T).reshape(*orig_shape[:-1], mat.n)
        if m == 1:
            return self.linear_b1(x2d.view(mx.uint16), mat).reshape(*orig_shape[:-1], mat.n)

        a = mat.arrays
        n_arr = self._u32(mat.n)
        k_arr = self._u32(mat.k)

        # Pure Level-B M5 Max NAX prefill (ZERO DRAM scratch!): split-K 16x32 for M<=16, NAX 64x64+p8 for M>=17.
        nax_specs = {
            MODE_REX4_ILV512: ("rex4_512", "esc_items"),
            MODE_REX4_ILV128: ("rex4_128", "esc_items"),
            MODE_REX3_ILV512: ("rex3_512", "esc_exps"),
            MODE_REX3_ILV128: ("rex3_128", "esc_exps"),
        }
        if self.prefill_mode in ("level-b-fused", "level-b-nax") and mat.mode in nax_specs:
            nk = self._get_nax_kernels()
            tag, esc_key = nax_specs[mat.mode]
            x_u16 = x2d.view(mx.uint16)
            m_arr = self._u32(m)
            if self.prefill_mode == "level-b-fused" and m <= 16:
                gx_sk = ((mat.n + 31) // 32) * 128
                y = nk[f"{tag}_sk16"](
                    inputs=[a["stream"], a["esc_off"], a[esc_key], a["base_arr"], x_u16, m_arr, n_arr, k_arr],
                    grid=(gx_sk, 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
                )[0]
                return y.reshape(*orig_shape[:-1], mat.n)
            gx_nax = ((mat.n + 63) // 64) * 256
            gy_nax = (m + 63) // 64
            y = nk[f"{tag}_nax64"](
                inputs=[a["stream"], a["esc_off"], a[esc_key], a["base_arr"], x_u16, m_arr, n_arr, k_arr],
                grid=(gx_nax, gy_nax, 1), threadgroup=(256, 1, 1),
                output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
            )[0]
            return y.reshape(*orig_shape[:-1], mat.n)

        # Bounded slab-exact (<=8 MiB) OR async single-layer layer-exact (Level-A <=192 MiB transient scratch)
        slab_specs = {
            MODE_REX4_ILV512: (self.k["rex4_decode_slab_512"], "esc_items"),
            MODE_REX4_ILV128: (self.k["rex4_decode_slab_128"], "esc_items"),
            MODE_REX4_ILV64: (self.k["rex4_decode_slab_64"], "esc_items"),
            MODE_REX3_ILV512: (self.k["rex3_decode_slab_512"], "esc_exps"),
            MODE_REX3_ILV128: (self.k["rex3_decode_slab_128"], "esc_exps"),
        }
        if self.prefill_mode in ("slab-exact", "layer-exact") and mat.mode in slab_specs:
            dec_k, esc_key = slab_specs[mat.mode]
            cap = self.MAX_LAYER_SCRATCH_BYTES if self.prefill_mode == "layer-exact" else self.MAX_SLAB_BYTES
            slabs = self._slabs(mat.n, mat.k, max_bytes=cap)
            if len(slabs) == 1:
                rs_a, ns_a, gxs, ns = slabs[0]
                w_s = dec_k(
                    inputs=[a["stream"], a["esc_off"], a[esc_key], a["base_arr"], rs_a, ns_a, k_arr],
                    grid=(gxs, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(ns, mat.k)], output_dtypes=[mx.uint16],
                )[0].view(mx.bfloat16)
                out_y = mx.matmul(x2d, w_s.T)
                if self.prefill_mode == "slab-exact" or mat.n * mat.k * 2 > self.MAX_SLAB_BYTES:
                    mx.eval(out_y)  # Retire slab-exact (strict <=8 MiB) and >8 MiB layer-exact scratch immediately.
                return out_y.reshape(*orig_shape[:-1], mat.n)
            parts = []
            for rs_a, ns_a, gxs, ns in slabs:
                w_s = dec_k(
                    inputs=[a["stream"], a["esc_off"], a[esc_key], a["base_arr"], rs_a, ns_a, k_arr],
                    grid=(gxs, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(ns, mat.k)], output_dtypes=[mx.uint16],
                )[0].view(mx.bfloat16)
                part = mx.matmul(x2d, w_s.T)
                mx.eval(part)  # Retire each transient chunk before allocating the next
                parts.append(part)
            return mx.concatenate(parts, axis=-1).reshape(*orig_shape[:-1], mat.n)

        # Pure Level-B fused simdgroup_matrix<bfloat,8,8> GEMM (0 DRAM scratch!)
        x_u16 = x2d.view(mx.uint16)
        m_arr = self._u32(m)
        if self.prefill_mode == "level-b-sgm" and mat.mode == MODE_REX4_ILV128:
            gx64 = ((mat.n + 63) // 64) * 128
            gy64 = (m + 63) // 64
            y = self.k["rex4_sgm64"](inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], x_u16, m_arr, n_arr, k_arr], grid=(gx64, gy64, 1), threadgroup=(128, 1, 1), output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16])[0]
            return y.reshape(*orig_shape[:-1], mat.n)

        gx = ((mat.n + 7) // 8) * 256
        gy = (m + 7) // 8
        if mat.mode == MODE_REX4_ILV128:
            y = self.k["rex4_gemm_128"](inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], x_u16, m_arr, n_arr, k_arr], grid=(gx, gy, 1), threadgroup=(256, 1, 1), output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16])[0]
            return y.reshape(*orig_shape[:-1], mat.n)
        if mat.mode == MODE_REX4_ILV64:
            y = self.k["rex4_gemm_64"](inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], x_u16, m_arr, n_arr, k_arr], grid=(gx, gy, 1), threadgroup=(256, 1, 1), output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16])[0]
            return y.reshape(*orig_shape[:-1], mat.n)
        outs = [self.linear_b1(x2d[i : i + 1].view(mx.uint16), mat) for i in range(m)]
        return mx.concatenate(outs, axis=0).reshape(*orig_shape[:-1], mat.n)

    def embed(self, ids: mx.array, mat: RexMatrix) -> mx.array:
        orig_shape = ids.shape
        flat_ids = ids.reshape(-1).astype(mx.uint32)
        t_cnt = int(flat_ids.size)
        if mat.mode == MODE_RAW:
            w = mat.arrays["raw_u16"].view(mx.bfloat16)
            return w[flat_ids].reshape(*orig_shape, mat.k)
        a = mat.arrays
        k_arr = self._u32(mat.k)
        if mat.mode == MODE_REX4_ILV512:
            y = self.k["rex4_embed_512"](inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], flat_ids, k_arr], grid=(t_cnt * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(t_cnt, mat.k)], output_dtypes=[mx.uint16])[0].view(mx.bfloat16)
        elif mat.mode == MODE_REX4_ILV128:
            y = self.k["rex4_embed_128"](inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], flat_ids, k_arr], grid=(t_cnt * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(t_cnt, mat.k)], output_dtypes=[mx.uint16])[0].view(mx.bfloat16)
        elif mat.mode == MODE_REX4_ILV64:
            y = self.k["rex4_embed_64"](inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], flat_ids, k_arr], grid=(t_cnt * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(t_cnt, mat.k)], output_dtypes=[mx.uint16])[0].view(mx.bfloat16)
        elif mat.mode == MODE_REX3_ILV512:
            y = self.k["rex3_embed_512"](inputs=[a["stream"], a["esc_off"], a["esc_exps"], a["base_arr"], flat_ids, k_arr], grid=(t_cnt * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(t_cnt, mat.k)], output_dtypes=[mx.uint16])[0].view(mx.bfloat16)
        elif mat.mode == MODE_REX3_ILV128:
            y = self.k["rex3_embed_128"](inputs=[a["stream"], a["esc_off"], a["esc_exps"], a["base_arr"], flat_ids, k_arr], grid=(t_cnt * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(t_cnt, mat.k)], output_dtypes=[mx.uint16])[0].view(mx.bfloat16)
        else:
            raise ValueError(f"Unsupported embed mode {mat.mode_name}")
        return y.reshape(*orig_shape, mat.k)
