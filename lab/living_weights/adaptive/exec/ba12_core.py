"""Reusable BA12-G4 + `(float)as_type<bfloat>` lossless BF16 codec & Metal kernels.

Uses NF12's known byte-aligned `lo` + `[s0, s1, h1, h0]` encoding principle
(credit: dphnAI/nf12, Apache-2.0) redesigned in exact MLX `L32_e4_fma` K-order
with 4-weight groups (`lo: uint32`, `meta: uint16`, `meta==0 -> escapes[lo]`),
zero cross-lane escape ops, and hardware `(float)as_type<bfloat>` conversion
(verified 0/65,536 diffs across finite, ±0, subnormals, ±Inf, all NaN payloads).

Supports:
  - MODE_RAW (0): automatic fallback when K % 128 != 0 or compressed >= raw (CSPRNG).
  - MODE_BA12_512 (1): K % 512 == 0, lane-packed `uint4` lo + `uint2` meta + direct-NAX access.
  - MODE_BA12_128 (2): K % 128 == 0, `uint` lo + `ushort` meta (for Qwen2.5-0.5B K=896/4864).

Also provides:
  - `ba12_direct_nax_ks8` (M=2..16, BK=64, KS=8, ZERO W_tg, ZERO K-loop barriers, 0 B scratch)
  - `ba12_nax64_p8` (M>=17, BK=128, BM=64, BN=64, bank-conflict-free +8, 0 B scratch)
  - `ba12_decode_slab_{512,128}` (exact Level-A decode into BF16 for Contract B `0`-diff prefill)
  - `ba12_embed_{512,128}` (zero-copy embedding gather straight from BA12-G4!)
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

MODE_RAW = 0
MODE_BA12_512 = 1
MODE_BA12_128 = 2


def _best_contig_base(vals: np.ndarray, width: int) -> int:
    cnts = np.bincount(vals.reshape(-1), minlength=128)
    cs = np.concatenate([[0], np.cumsum(cnts)])
    return int(np.argmax(cs[width:] - cs[:-width]))


@dataclass
class Ba12Matrix:
    mode: int
    n: int
    k: int
    hb: int
    arrays: dict[str, mx.array]
    resident_bytes: int
    orig_bytes: int
    esc_count: int

    @property
    def bpw(self) -> float:
        return (self.resident_bytes * 8.0) / (self.n * self.k)


def encode_ba12(raw_u16: np.ndarray) -> Ba12Matrix:
    """Encode 2D BF16 uint16 matrix into BA12-G4 (or MODE_RAW if K%128!=0 or expansion)."""
    n, k = raw_u16.shape
    orig = raw_u16.nbytes
    if k % 128 != 0:
        arr = mx.array(raw_u16.copy())
        return Ba12Matrix(MODE_RAW, n, k, 0, {"raw_u16": arr}, orig, orig, 0)

    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    s = (raw_u16 >> 15).astype(np.uint8)
    lo = (raw_u16 & 0xFF).astype(np.uint8)
    h = (exp >> 1).astype(np.uint8)
    hb = _best_contig_base(h, 8)
    hd = h.astype(np.int16) - hb

    g_s = s.reshape(n, k // 4, 4)
    g_hd = hd.reshape(n, k // 4, 4)
    g_lo = lo.reshape(n, k // 4, 4)
    g_raw = raw_u16.reshape(n, k // 4, 4)

    ok_h = np.all((g_hd >= 0) & (g_hd < 8), axis=2)
    h0 = (g_hd[:, :, 0] & 7).astype(np.uint16)
    h1 = (g_hd[:, :, 1] & 7).astype(np.uint16)
    h2 = (g_hd[:, :, 2] & 7).astype(np.uint16)
    h3 = (g_hd[:, :, 3] & 7).astype(np.uint16)
    m01 = (g_s[:, :, 0].astype(np.uint16) << 7) | (g_s[:, :, 1].astype(np.uint16) << 6) | (h1 << 3) | h0
    m23 = (g_s[:, :, 2].astype(np.uint16) << 7) | (g_s[:, :, 3].astype(np.uint16) << 6) | (h3 << 3) | h2
    meta = (m01 | (m23 << 8)).astype(np.uint16)
    is_esc = (~ok_h) | (meta == 0)

    lo_u32 = np.frombuffer(g_lo.tobytes(), dtype=np.uint32).reshape(n, k // 4).copy()
    esc_mask = is_esc.reshape(-1)
    esc_raw = g_raw.reshape(-1, 4)[esc_mask]
    esc_cnt = int(esc_raw.shape[0])
    if esc_cnt > 0:
        esc_u2 = np.frombuffer(esc_raw.astype(np.uint16).tobytes(), dtype=np.uint32).reshape(esc_cnt, 2).copy()
        lo_u32.reshape(-1)[esc_mask] = np.arange(esc_cnt, dtype=np.uint32)
        meta[is_esc] = 0
    else:
        # 128 B dummy buffer avoids tiny-buffer constant-address-space issues when esc_cnt == 0.
        esc_u2 = np.zeros((16, 2), dtype=np.uint32)

    if k % 512 == 0:
        mode = MODE_BA12_512
        chunks = k // 512
        # Lane-major per 512w chunk: lane l owns sub-steps (0..3)*32+l -> coalesced uint4 lo + uint2 meta!
        lo_t = lo_u32.reshape(n, chunks, 4, 32).transpose(0, 1, 3, 2).copy().reshape(n, chunks, 128)
        meta_t = meta.reshape(n, chunks, 4, 32).transpose(0, 1, 3, 2).copy()
        meta_u32 = np.frombuffer(meta_t.tobytes(), dtype=np.uint32).reshape(n, chunks, 64)
        stream = np.concatenate([lo_t, meta_u32], axis=2).copy()
    else:
        mode = MODE_BA12_128
        chunks = k // 128
        meta_u32 = np.frombuffer(meta.tobytes(), dtype=np.uint32).reshape(n, chunks, 16)
        stream = np.concatenate([lo_u32.reshape(n, chunks, 32), meta_u32], axis=2).copy()

    res_bytes = stream.nbytes + esc_u2.nbytes + 4 + 1
    if res_bytes >= orig:
        arr = mx.array(raw_u16.copy())
        return Ba12Matrix(MODE_RAW, n, k, 0, {"raw_u16": arr}, orig, orig, 0)

    return Ba12Matrix(
        mode=mode,
        n=n,
        k=k,
        hb=hb,
        arrays={
            "stream": mx.array(stream),
            "esc_u2": mx.array(esc_u2),
            "hb_arr": mx.array([hb], dtype=mx.uint32),
        },
        resident_bytes=res_bytes,
        orig_bytes=orig,
        esc_count=esc_cnt,
    )


def decode_ba12_cpu(mat: Ba12Matrix) -> np.ndarray:
    if mat.mode == MODE_RAW:
        return np.array(mat.arrays["raw_u16"], dtype=np.uint16)
    n, k, hb = mat.n, mat.k, mat.hb
    stream = np.array(mat.arrays["stream"], dtype=np.uint32)
    esc_u2 = np.array(mat.arrays["esc_u2"], dtype=np.uint32)
    if mat.mode == MODE_BA12_512:
        chunks = k // 512
        s = stream.reshape(n, chunks, 192)
        lo_t = s[:, :, :128].reshape(n, chunks, 32, 4)
        lo_u32 = lo_t.transpose(0, 1, 3, 2).reshape(n, k // 4)
        m_t = np.frombuffer(s[:, :, 128:].copy().tobytes(), dtype=np.uint16).reshape(n, chunks, 32, 4)
        meta = m_t.transpose(0, 1, 3, 2).reshape(n, k // 4)
    else:
        chunks = k // 128
        s = stream.reshape(n, chunks, 48)
        lo_u32 = s[:, :, :32].reshape(n, k // 4)
        meta = np.frombuffer(s[:, :, 32:].copy().tobytes(), dtype=np.uint16).reshape(n, k // 4)

    a = ((meta & 0x8787) + hb * 0x0101).astype(np.uint16)
    b = ((((meta << 1) & 0x8080) | ((meta >> 3) & 0x0707)) + hb * 0x0101).astype(np.uint16)
    lb = np.frombuffer(lo_u32.copy().tobytes(), dtype=np.uint8).reshape(n, k // 4, 4)
    w0 = lb[:, :, 0].astype(np.uint16) | ((a & 0xFF) << 8)
    w1 = lb[:, :, 1].astype(np.uint16) | ((b & 0xFF) << 8)
    w2 = lb[:, :, 2].astype(np.uint16) | (((a >> 8) & 0xFF) << 8)
    w3 = lb[:, :, 3].astype(np.uint16) | (((b >> 8) & 0xFF) << 8)
    out = np.stack([w0, w1, w2, w3], axis=2)
    em = meta == 0
    if np.any(em):
        idx = lo_u32[em]
        ev = np.frombuffer(esc_u2[idx].tobytes(), dtype=np.uint16).reshape(-1, 4)
        out[em] = ev
    return out.reshape(n, k)


_BA12_HDR = """
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline float4 unpack_bf16x4_hw(uint2 v) {
    return float4(
        (float)as_type<bfloat>((ushort)(v.x & 0xFFFFu)),
        (float)as_type<bfloat>((ushort)(v.x >> 16)),
        (float)as_type<bfloat>((ushort)(v.y & 0xFFFFu)),
        (float)as_type<bfloat>((ushort)(v.y >> 16))
    );
}
inline uint2 ba12_dec_g4_u2(uint lo, uint m, uint base_x2, const device uint2* esc_p) {
    if (m == 0u) return esc_p[lo];
    uint a = (m & 0x8787u) + base_x2;
    uint b = (((m << 1) & 0x8080u) | ((m >> 3) & 0x0707u)) + base_x2;
    uchar4 lb = as_type<uchar4>(lo);
    uchar2 ab = as_type<uchar2>((ushort)a);
    uchar2 bb = as_type<uchar2>((ushort)b);
    return uint2(
        as_type<uint>(uchar4(lb.x, ab.x, lb.y, bb.x)),
        as_type<uint>(uchar4(lb.z, ab.y, lb.w, bb.y))
    );
}
inline float simd_sum_ordered(float acc) {
    acc += simd_shuffle_down(acc, 16);
    acc += simd_shuffle_down(acc, 8);
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);
    return acc;
}
"""

_BA12_NAX_HDR = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
using namespace metal;
using namespace mpp::tensor_ops;

inline short2 nax_coord() {
    const ushort lid = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = lid >> 2;
    const short fm = ((qid & 4) | ((lid >> 1) & 3));
    const short fn = ((qid & 2) | (lid & 1)) * 4;
    return short2{fn, fm};
}
inline uint2 ba12_dec_g4_u2(uint lo, uint m, uint base_x2, const device uint2* esc_p) {
    if (m == 0u) return esc_p[lo];
    uint a = (m & 0x8787u) + base_x2;
    uint b = (((m << 1) & 0x8080u) | ((m >> 3) & 0x0707u)) + base_x2;
    uchar4 lb = as_type<uchar4>(lo);
    uchar2 ab = as_type<uchar2>((ushort)a);
    uchar2 bb = as_type<uchar2>((ushort)b);
    return uint2(
        as_type<uint>(uchar4(lb.x, ab.x, lb.y, bb.x)),
        as_type<uint>(uchar4(lb.z, ab.y, lb.w, bb.y))
    );
}
"""


def build_ba12_kernels() -> dict:
    # M=1 exact L32_e4_fma + (float)bfloat DVFS-cool GEMV (ILV-512: uint4+uint2, P13 ~1.7%!)
    gemv_512 = mx.fast.metal_kernel(
        name="ba12_512_gemv_bf",
        input_names=["stream", "esc_u2", "hb_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=_BA12_HDR,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 9;
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 192u;
                uint4 lo_v = ((const device uint4*)cp)[lane];
                uint2 m_v  = ((const device uint2*)(cp + 128u))[lane];
                uchar4 a0 = as_type<uchar4>((m_v.x & 0x87878787u) + base_x4);
                uchar4 b0 = as_type<uchar4>((((m_v.x << 1) & 0x80808080u) | ((m_v.x >> 3) & 0x07070707u)) + base_x4);
                uchar4 a1 = as_type<uchar4>((m_v.y & 0x87878787u) + base_x4);
                uchar4 b1 = as_type<uchar4>((((m_v.y << 1) & 0x80808080u) | ((m_v.y >> 3) & 0x07070707u)) + base_x4);
                uint2 v0, v1, v2, v3;
                if ((m_v.x & 0xFFFFu) == 0u) v0 = esc_p[lo_v.x]; else { uchar4 lb = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb.x, a0.x, lb.y, b0.x)), as_type<uint>(uchar4(lb.z, a0.y, lb.w, b0.y))); }
                if ((m_v.x >> 16) == 0u)     v1 = esc_p[lo_v.y]; else { uchar4 lb = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb.x, a0.z, lb.y, b0.z)), as_type<uint>(uchar4(lb.z, a0.w, lb.w, b0.w))); }
                if ((m_v.y & 0xFFFFu) == 0u) v2 = esc_p[lo_v.z]; else { uchar4 lb = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb.x, a1.x, lb.y, b1.x)), as_type<uint>(uchar4(lb.z, a1.y, lb.w, b1.y))); }
                if ((m_v.y >> 16) == 0u)     v3 = esc_p[lo_v.w]; else { uchar4 lb = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb.x, a1.z, lb.y, b1.z)), as_type<uint>(uchar4(lb.z, a1.w, lb.w, b1.w))); }
                uint xbase = (ch << 7) + lane;
                float4 fx0 = unpack_bf16x4_hw(x_u2[xbase]);       float4 w0 = unpack_bf16x4_hw(v0);
                acc = fma(w0.x, fx0.x, acc); acc = fma(w0.y, fx0.y, acc); acc = fma(w0.z, fx0.z, acc); acc = fma(w0.w, fx0.w, acc);
                float4 fx1 = unpack_bf16x4_hw(x_u2[xbase + 32u]); float4 w1 = unpack_bf16x4_hw(v1);
                acc = fma(w1.x, fx1.x, acc); acc = fma(w1.y, fx1.y, acc); acc = fma(w1.z, fx1.z, acc); acc = fma(w1.w, fx1.w, acc);
                float4 fx2 = unpack_bf16x4_hw(x_u2[xbase + 64u]); float4 w2 = unpack_bf16x4_hw(v2);
                acc = fma(w2.x, fx2.x, acc); acc = fma(w2.y, fx2.y, acc); acc = fma(w2.z, fx2.z, acc); acc = fma(w2.w, fx2.w, acc);
                float4 fx3 = unpack_bf16x4_hw(x_u2[xbase + 96u]); float4 w3 = unpack_bf16x4_hw(v3);
                acc = fma(w3.x, fx3.x, acc); acc = fma(w3.y, fx3.y, acc); acc = fma(w3.z, fx3.z, acc); acc = fma(w3.w, fx3.w, acc);
            }
            acc = simd_sum_ordered(acc);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    gemv_128 = mx.fast.metal_kernel(
        name="ba12_128_gemv_bf",
        input_names=["stream", "esc_u2", "hb_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=_BA12_HDR,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 7;
            uint base_x2 = hb_arr[0] * 0x0101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 48u;
                uint2 v = ba12_dec_g4_u2(cp[lane], (uint)((const device ushort*)(cp + 32u))[lane], base_x2, esc_p);
                float4 w = unpack_bf16x4_hw(v);
                float4 fx = unpack_bf16x4_hw(x_u2[(ch << 5) + lane]);
                acc = fma(w.x, fx.x, acc); acc = fma(w.y, fx.y, acc); acc = fma(w.z, fx.z, acc); acc = fma(w.w, fx.w, acc);
            }
            acc = simd_sum_ordered(acc);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    embed_512 = mx.fast.metal_kernel(
        name="ba12_embed_512",
        input_names=["stream", "esc_u2", "hb_arr", "ids", "K"],
        output_names=["out_u16"],
        header=_BA12_HDR,
        source="""
            uint tok = threadgroup_position_in_grid.x;
            uint row = (uint)ids[tok];
            uint k_val = K[0];
            uint lane = thread_index_in_simdgroup;
            if (simdgroup_index_in_threadgroup != 0u) return;
            uint chunks = k_val >> 9;
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            device uint2* dst = (device uint2*)(out_u16 + (size_t)tok * k_val);
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 192u;
                uint4 lo_v = ((const device uint4*)cp)[lane];
                uint2 m_v  = ((const device uint2*)(cp + 128u))[lane];
                uchar4 a0 = as_type<uchar4>((m_v.x & 0x87878787u) + base_x4);
                uchar4 b0 = as_type<uchar4>((((m_v.x << 1) & 0x80808080u) | ((m_v.x >> 3) & 0x07070707u)) + base_x4);
                uchar4 a1 = as_type<uchar4>((m_v.y & 0x87878787u) + base_x4);
                uchar4 b1 = as_type<uchar4>((((m_v.y << 1) & 0x80808080u) | ((m_v.y >> 3) & 0x07070707u)) + base_x4);
                uint2 v0, v1, v2, v3;
                if ((m_v.x & 0xFFFFu) == 0u) v0 = esc_p[lo_v.x]; else { uchar4 lb = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb.x, a0.x, lb.y, b0.x)), as_type<uint>(uchar4(lb.z, a0.y, lb.w, b0.y))); }
                if ((m_v.x >> 16) == 0u)     v1 = esc_p[lo_v.y]; else { uchar4 lb = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb.x, a0.z, lb.y, b0.z)), as_type<uint>(uchar4(lb.z, a0.w, lb.w, b0.w))); }
                if ((m_v.y & 0xFFFFu) == 0u) v2 = esc_p[lo_v.z]; else { uchar4 lb = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb.x, a1.x, lb.y, b1.x)), as_type<uint>(uchar4(lb.z, a1.y, lb.w, b1.y))); }
                if ((m_v.y >> 16) == 0u)     v3 = esc_p[lo_v.w]; else { uchar4 lb = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb.x, a1.z, lb.y, b1.z)), as_type<uint>(uchar4(lb.z, a1.w, lb.w, b1.w))); }
                uint db = (ch << 7) + lane;
                dst[db] = v0; dst[db + 32u] = v1; dst[db + 64u] = v2; dst[db + 96u] = v3;
            }
        """,
        ensure_row_contiguous=True,
    )

    embed_128 = mx.fast.metal_kernel(
        name="ba12_embed_128",
        input_names=["stream", "esc_u2", "hb_arr", "ids", "K"],
        output_names=["out_u16"],
        header=_BA12_HDR,
        source="""
            uint tok = threadgroup_position_in_grid.x;
            uint row = (uint)ids[tok];
            uint k_val = K[0];
            uint lane = thread_index_in_simdgroup;
            if (simdgroup_index_in_threadgroup != 0u) return;
            uint chunks = k_val >> 7;
            uint base_x2 = hb_arr[0] * 0x0101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
            device uint2* dst = (device uint2*)(out_u16 + (size_t)tok * k_val);
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 48u;
                dst[(ch << 5) + lane] = ba12_dec_g4_u2(cp[lane], (uint)((const device ushort*)(cp + 32u))[lane], base_x2, esc_p);
            }
        """,
        ensure_row_contiguous=True,
    )

    dec_slab_512 = mx.fast.metal_kernel(
        name="ba12_dec_slab_512",
        input_names=["stream", "esc_u2", "hb_arr", "row_start", "n_slab", "K"],
        output_names=["out_u16"],
        header=_BA12_HDR,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint lr = threadgroup_position_in_grid.x * SGS + sg_id;
            uint ns = n_slab[0]; if (lr >= ns) return;
            uint row = row_start[0] + lr; uint k_val = K[0]; uint chunks = k_val >> 9;
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            device uint2* dst = (device uint2*)(out_u16 + (size_t)lr * k_val);
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 192u;
                uint4 lo_v = ((const device uint4*)cp)[lane];
                uint2 m_v  = ((const device uint2*)(cp + 128u))[lane];
                uchar4 a0 = as_type<uchar4>((m_v.x & 0x87878787u) + base_x4);
                uchar4 b0 = as_type<uchar4>((((m_v.x << 1) & 0x80808080u) | ((m_v.x >> 3) & 0x07070707u)) + base_x4);
                uchar4 a1 = as_type<uchar4>((m_v.y & 0x87878787u) + base_x4);
                uchar4 b1 = as_type<uchar4>((((m_v.y << 1) & 0x80808080u) | ((m_v.y >> 3) & 0x07070707u)) + base_x4);
                uint2 v0, v1, v2, v3;
                if ((m_v.x & 0xFFFFu) == 0u) v0 = esc_p[lo_v.x]; else { uchar4 lb = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb.x, a0.x, lb.y, b0.x)), as_type<uint>(uchar4(lb.z, a0.y, lb.w, b0.y))); }
                if ((m_v.x >> 16) == 0u)     v1 = esc_p[lo_v.y]; else { uchar4 lb = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb.x, a0.z, lb.y, b0.z)), as_type<uint>(uchar4(lb.z, a0.w, lb.w, b0.w))); }
                if ((m_v.y & 0xFFFFu) == 0u) v2 = esc_p[lo_v.z]; else { uchar4 lb = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb.x, a1.x, lb.y, b1.x)), as_type<uint>(uchar4(lb.z, a1.y, lb.w, b1.y))); }
                if ((m_v.y >> 16) == 0u)     v3 = esc_p[lo_v.w]; else { uchar4 lb = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb.x, a1.z, lb.y, b1.z)), as_type<uint>(uchar4(lb.z, a1.w, lb.w, b1.w))); }
                uint db = (ch << 7) + lane;
                dst[db] = v0; dst[db + 32u] = v1; dst[db + 64u] = v2; dst[db + 96u] = v3;
            }
        """,
        ensure_row_contiguous=True,
    )

    dec_slab_128 = mx.fast.metal_kernel(
        name="ba12_dec_slab_128",
        input_names=["stream", "esc_u2", "hb_arr", "row_start", "n_slab", "K"],
        output_names=["out_u16"],
        header=_BA12_HDR,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint lr = threadgroup_position_in_grid.x * SGS + sg_id;
            uint ns = n_slab[0]; if (lr >= ns) return;
            uint row = row_start[0] + lr; uint k_val = K[0]; uint chunks = k_val >> 7;
            uint base_x2 = hb_arr[0] * 0x0101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
            device uint2* dst = (device uint2*)(out_u16 + (size_t)lr * k_val);
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 48u;
                dst[(ch << 5) + lane] = ba12_dec_g4_u2(cp[lane], (uint)((const device ushort*)(cp + 32u))[lane], base_x2, esc_p);
            }
        """,
        ensure_row_contiguous=True,
    )

    # Direct-to-NAX register-MMA for lane-major BA12-512 (M=2..16, BK=64, KS=8, ZERO W_tg, ZERO K-loop barriers!)
    # Note: for lane-major BA12-512, group g_in_ch in [0..127] lives at sub = g_in_ch >> 5 (0..3), lan = g_in_ch & 31:
    #   lo = cp[lan * 4 + sub],  meta = ((ushort*)(cp + 128))[lan * 4 + sub]!
    def make_direct_nax_512(ks: int = 8):
        return mx.fast.metal_kernel(
            name=f"ba12_512_direct_nax_ks{ks}",
            input_names=["stream", "esc_u2", "hb_arr", "x_u16", "M", "N", "K"],
            output_names=["out"],
            header=_BA12_NAX_HDR,
            source=f"""
                constexpr uint TSN = 32; constexpr uint BK = 64; constexpr uint KS = {ks};
                uint k_grp = simdgroup_index_in_threadgroup;
                uint n_base = threadgroup_position_in_grid.x * TSN;
                uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
                if (n_base >= n_val) return;
                uint base_x2 = hb_arr[0] * 0x0101u;
                uint chunks = k_val >> 9;
                uint row_stride = chunks * 192u;
                const device uint2* esc_p = (const device uint2*)esc_u2;
                short2 sc = nax_coord();
                constexpr auto desc = matmul2d_descriptor(16, TSN, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
                matmul2d<desc, execution_simdgroup> op;
                auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
                auto ct_c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
                #pragma unroll
                for (short i = 0; i < 16; i++) ct_c[i] = 0.0f;

                uint k_iters = (k_val + BK * KS - 1u) / (BK * KS);
                for (uint it = 0; it < k_iters; it++) {{
                    uint k_blk = (it * KS + k_grp) * BK;
                    if (k_blk >= k_val) continue;
                    #pragma unroll
                    for (uint kk = 0; kk < BK; kk += 16u) {{
                        uint col = k_blk + kk + (uint)sc.x;
                        uint ch = col >> 9;
                        uint g = (col & 511u) >> 2;
                        uint lidx = ((g & 31u) << 2) | (g >> 5); // inverse of lane-major packing!
                        uint gm0 = (uint)sc.y; uint gm1 = gm0 + 8u;
                        if (gm0 < m_val) {{
                            uint2 xv = *(const device uint2*)(x_u16 + (size_t)gm0 * k_val + col);
                            ct_a[0] = as_type<bfloat>((ushort)(xv.x & 0xFFFFu)); ct_a[1] = as_type<bfloat>((ushort)(xv.x >> 16));
                            ct_a[2] = as_type<bfloat>((ushort)(xv.y & 0xFFFFu)); ct_a[3] = as_type<bfloat>((ushort)(xv.y >> 16));
                        }} else {{ ct_a[0] = ct_a[1] = ct_a[2] = ct_a[3] = (bfloat)0.0f; }}
                        if (gm1 < m_val) {{
                            uint2 xv = *(const device uint2*)(x_u16 + (size_t)gm1 * k_val + col);
                            ct_a[4] = as_type<bfloat>((ushort)(xv.x & 0xFFFFu)); ct_a[5] = as_type<bfloat>((ushort)(xv.x >> 16));
                            ct_a[6] = as_type<bfloat>((ushort)(xv.y & 0xFFFFu)); ct_a[7] = as_type<bfloat>((ushort)(xv.y >> 16));
                        }} else {{ ct_a[4] = ct_a[5] = ct_a[6] = ct_a[7] = (bfloat)0.0f; }}
                        #pragma unroll
                        for (uint hf = 0; hf < 2u; hf++) {{
                            uint bo = hf * 8u;
                            uint gn0 = n_base + hf * 16u + (uint)sc.y; uint gn1 = gn0 + 8u;
                            uint2 bv0 = uint2(0u), bv1 = uint2(0u);
                            if (gn0 < n_val) {{
                                const device uint* cp = stream + (size_t)gn0 * row_stride + ch * 192u;
                                bv0 = ba12_dec_g4_u2(cp[lidx], (uint)((const device ushort*)(cp + 128u))[lidx], base_x2, esc_p);
                            }}
                            if (gn1 < n_val) {{
                                const device uint* cp = stream + (size_t)gn1 * row_stride + ch * 192u;
                                bv1 = ba12_dec_g4_u2(cp[lidx], (uint)((const device ushort*)(cp + 128u))[lidx], base_x2, esc_p);
                            }}
                            ct_b[bo + 0] = as_type<bfloat>((ushort)(bv0.x & 0xFFFFu)); ct_b[bo + 1] = as_type<bfloat>((ushort)(bv0.x >> 16));
                            ct_b[bo + 2] = as_type<bfloat>((ushort)(bv0.y & 0xFFFFu)); ct_b[bo + 3] = as_type<bfloat>((ushort)(bv0.y >> 16));
                            ct_b[bo + 4] = as_type<bfloat>((ushort)(bv1.x & 0xFFFFu)); ct_b[bo + 5] = as_type<bfloat>((ushort)(bv1.x >> 16));
                            ct_b[bo + 6] = as_type<bfloat>((ushort)(bv1.y & 0xFFFFu)); ct_b[bo + 7] = as_type<bfloat>((ushort)(bv1.y >> 16));
                        }}
                        op.run(ct_a, ct_b, ct_c);
                    }}
                }}
                threadgroup float C_red[KS * 16 * TSN];
                #pragma unroll
                for (uint hf = 0; hf < 2u; hf++) {{
                    uint bo = hf * 8u; uint gn = hf * 16u + (uint)sc.x;
                    for (uint c = 0; c < 4u; c++) {{
                        C_red[(k_grp * 16u + (uint)sc.y) * TSN + gn + c] = ct_c[bo + c];
                        C_red[(k_grp * 16u + (uint)sc.y + 8u) * TSN + gn + c] = ct_c[bo + 4u + c];
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (k_grp == 0u) {{
                    uint gm0 = (uint)sc.y; uint gm1 = gm0 + 8u;
                    #pragma unroll
                    for (uint hf = 0; hf < 2u; hf++) {{
                        uint bo = hf * 8u; uint gn = hf * 16u + (uint)sc.x;
                        for (uint c = 0; c < 4u; c++) {{
                            float s0 = ct_c[bo + c]; float s1 = ct_c[bo + 4u + c];
                            for (uint g = 1u; g < KS; g++) {{
                                s0 += C_red[(g * 16u + gm0) * TSN + gn + c];
                                s1 += C_red[(g * 16u + gm1) * TSN + gn + c];
                            }}
                            if (gm0 < m_val && n_base + gn + c < n_val) out[(size_t)gm0 * n_val + n_base + gn + c] = (bfloat)s0;
                            if (gm1 < m_val && n_base + gn + c < n_val) out[(size_t)gm1 * n_val + n_base + gn + c] = (bfloat)s1;
                        }}
                    }}
                }}
            """,
            ensure_row_contiguous=True,
        )

    # M >= 17 zero-scratch NAX 64x64+p8 for BA12-512 (reusing prefill_kernels.py geometry!)
    nax64_512 = mx.fast.metal_kernel(
        name="ba12_512_nax64_p8",
        input_names=["stream", "esc_u2", "hb_arr", "x_u16", "M", "N", "K"],
        output_names=["out"],
        header=_BA12_NAX_HDR,
        source="""
            constexpr uint BM = 64; constexpr uint BN = 64; constexpr uint BK = 128;
            constexpr uint XK = 32; constexpr uint WS = BK + 8; constexpr uint XS = XK + 8;
            constexpr uint WR = 8;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint m_base = threadgroup_position_in_grid.y * BM; uint n_base = threadgroup_position_in_grid.x * BN;
            uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
            uint base_x2 = hb_arr[0] * 0x0101u;
            uint row_stride = (k_val >> 9) * 192u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            threadgroup bfloat W_tg[BN * WS]; threadgroup bfloat X_tg[BM * XS];
            uint sgm = sg_id >> 1; uint sgn = sg_id & 1u;
            short2 sc = nax_coord();
            constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            auto ct_c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
            #pragma unroll
            for (uint i = 0; i < 16u; i++) ct_c[i] = 0.0f;

            for (uint k0 = 0; k0 < k_val; k0 += BK) {
                uint ch = k0 >> 9; uint sub = (k0 >> 7) & 3u;
                uint lidx = (lane << 2) | sub;
                #pragma unroll
                for (uint r = 0; r < WR; r++) {
                    uint wr = sg_id * WR + r; uint gn = n_base + wr;
                    threadgroup uint2* dst = (threadgroup uint2*)(W_tg + wr * WS);
                    if (gn < n_val) {
                        const device uint* cp = stream + (size_t)gn * row_stride + ch * 192u;
                        dst[lane] = ba12_dec_g4_u2(cp[lidx], (uint)((const device ushort*)(cp + 128u))[lidx], base_x2, esc_p);
                    } else { dst[lane] = uint2(0u, 0u); }
                }
                for (uint kk0 = 0; kk0 < BK; kk0 += XK) {
                    uint xr = tid >> 2; uint xc = (tid & 3u) << 3;
                    uint gm = m_base + xr; uint gk = k0 + kk0 + xc;
                    *(threadgroup uint4*)(X_tg + xr * XS + xc) = (gm < m_val) ? *(const device uint4*)(x_u16 + (size_t)gm * k_val + gk) : uint4(0u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint ks = 0; ks < XK; ks += 16u) {
                        const threadgroup uint2* a0 = (const threadgroup uint2*)(X_tg + (sgm * 16u + (uint)sc.y) * XS + ks + (uint)sc.x);
                        uint2 av0 = a0[0]; uint2 av1 = *(const threadgroup uint2*)(((const threadgroup bfloat*)a0) + 8u * XS);
                        ct_a[0] = as_type<bfloat>((ushort)(av0.x & 0xFFFFu)); ct_a[1] = as_type<bfloat>((ushort)(av0.x >> 16));
                        ct_a[2] = as_type<bfloat>((ushort)(av0.y & 0xFFFFu)); ct_a[3] = as_type<bfloat>((ushort)(av0.y >> 16));
                        ct_a[4] = as_type<bfloat>((ushort)(av1.x & 0xFFFFu)); ct_a[5] = as_type<bfloat>((ushort)(av1.x >> 16));
                        ct_a[6] = as_type<bfloat>((ushort)(av1.y & 0xFFFFu)); ct_a[7] = as_type<bfloat>((ushort)(av1.y >> 16));
                        #pragma unroll
                        for (uint hf = 0; hf < 2u; hf++) {
                            const threadgroup uint2* b0 = (const threadgroup uint2*)(W_tg + (sgn * 32u + hf * 16u + (uint)sc.y) * WS + kk0 + ks + (uint)sc.x);
                            uint2 bv0 = b0[0]; uint2 bv1 = *(const threadgroup uint2*)(((const threadgroup bfloat*)b0) + 8u * WS);
                            uint bo = hf * 8u;
                            ct_b[bo + 0] = as_type<bfloat>((ushort)(bv0.x & 0xFFFFu)); ct_b[bo + 1] = as_type<bfloat>((ushort)(bv0.x >> 16));
                            ct_b[bo + 2] = as_type<bfloat>((ushort)(bv0.y & 0xFFFFu)); ct_b[bo + 3] = as_type<bfloat>((ushort)(bv0.y >> 16));
                            ct_b[bo + 4] = as_type<bfloat>((ushort)(bv1.x & 0xFFFFu)); ct_b[bo + 5] = as_type<bfloat>((ushort)(bv1.x >> 16));
                            ct_b[bo + 6] = as_type<bfloat>((ushort)(bv1.y & 0xFFFFu)); ct_b[bo + 7] = as_type<bfloat>((ushort)(bv1.y >> 16));
                        }
                        op.run(ct_a, ct_b, ct_c);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            uint gm0 = m_base + sgm * 16u + (uint)sc.y; uint gm1 = gm0 + 8u;
            #pragma unroll
            for (uint hf = 0; hf < 2u; hf++) {
                uint gn = n_base + sgn * 32u + hf * 16u + (uint)sc.x; uint bo = hf * 8u;
                if (gm0 < m_val && gn + 3u < n_val) {
                    uint p0 = (uint)as_type<ushort>((bfloat)ct_c[bo + 0]) | ((uint)as_type<ushort>((bfloat)ct_c[bo + 1]) << 16);
                    uint p1 = (uint)as_type<ushort>((bfloat)ct_c[bo + 2]) | ((uint)as_type<ushort>((bfloat)ct_c[bo + 3]) << 16);
                    *(device uint2*)(out + (size_t)gm0 * n_val + gn) = uint2(p0, p1);
                } else if (gm0 < m_val) { for (uint c = 0; c < 4u; c++) if (gn + c < n_val) out[(size_t)gm0 * n_val + gn + c] = (bfloat)ct_c[bo + c]; }
                if (gm1 < m_val && gn + 3u < n_val) {
                    uint p0 = (uint)as_type<ushort>((bfloat)ct_c[bo + 4]) | ((uint)as_type<ushort>((bfloat)ct_c[bo + 5]) << 16);
                    uint p1 = (uint)as_type<ushort>((bfloat)ct_c[bo + 6]) | ((uint)as_type<ushort>((bfloat)ct_c[bo + 7]) << 16);
                    *(device uint2*)(out + (size_t)gm1 * n_val + gn) = uint2(p0, p1);
                } else if (gm1 < m_val) { for (uint c = 0; c < 4u; c++) if (gn + c < n_val) out[(size_t)gm1 * n_val + gn + c] = (bfloat)ct_c[bo + 4u + c]; }
            }
        """,
        ensure_row_contiguous=True,
    )

    return {
        "gemv_512": gemv_512,
        "gemv_128": gemv_128,
        "embed_512": embed_512,
        "embed_128": embed_128,
        "dec_slab_512": dec_slab_512,
        "dec_slab_128": dec_slab_128,
        "direct_nax_ks8": make_direct_nax_512(8),
        "nax64_512": nax64_512,
    }


class Ba12Runner:
    MAX_LAYER_SCRATCH_BYTES = 192 * 1024 * 1024

    def __init__(self, prefill_mode: str = "layer-exact") -> None:
        self.k = build_ba12_kernels()
        self.prefill_mode = prefill_mode
        self._u32_cache: dict[int, mx.array] = {}
        self._slab_cache: dict[tuple[int, int, int], list[tuple[mx.array, mx.array, int, int]]] = {}
        self._meta_cache: dict[tuple[int, int, int], tuple] = {}

    def _u32(self, v: int) -> mx.array:
        a = self._u32_cache.get(v)
        if a is None:
            a = mx.array([v], dtype=mx.uint32); mx.eval(a); self._u32_cache[v] = a
        return a

    def _slabs(self, n: int, k: int, cap: int) -> list[tuple[mx.array, mx.array, int, int]]:
        key = (n, k, cap)
        c = self._slab_cache.get(key)
        if c is not None:
            return c
        ns_max = max(128, (cap // (k * 2)) & ~127)
        slabs = [(self._u32(rs), self._u32(min(ns_max, n - rs)), ((min(ns_max, n - rs) + 7) // 8) * 256, min(ns_max, n - rs))
                 for rs in range(0, n, ns_max)]
        self._slab_cache[key] = slabs
        return slabs

    def _m1_meta(self, mat: Ba12Matrix) -> tuple:
        key = (mat.mode, mat.n, mat.k)
        c = self._meta_cache.get(key)
        if c is None:
            kern = self.k["gemv_512"] if mat.mode == MODE_BA12_512 else self.k["gemv_128"]
            gx = ((mat.n + 7) // 8) * 256
            c = (kern, (gx, 1, 1), self._u32(mat.n), self._u32(mat.k), [(1, mat.n)], [mx.bfloat16])
            self._meta_cache[key] = c
        return c

    def linear(self, x_bf16: mx.array, mat: Ba12Matrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mx.matmul(x_bf16, mat.arrays["raw_u16"].view(mx.bfloat16).T)
        orig = x_bf16.shape
        m = 1
        for d in orig[:-1]:
            m *= d
        x2 = x_bf16.reshape(m, mat.k)
        a = mat.arrays
        if m == 1:
            kern, grid, na, ka, osh, odt = self._m1_meta(mat)
            return kern(
                inputs=[a["stream"], a["esc_u2"], a["hb_arr"], x2.view(mx.uint16), na, ka],
                grid=grid, threadgroup=(256, 1, 1), output_shapes=osh, output_dtypes=odt,
            )[0].reshape(*orig[:-1], mat.n)

        n_a, k_a, m_a = self._u32(mat.n), self._u32(mat.k), self._u32(m)
        if self.prefill_mode == "direct-nax" and mat.mode == MODE_BA12_512:
            if m <= 16:
                gx = ((mat.n + 31) // 32) * 256
                return self.k["direct_nax_ks8"](
                    inputs=[a["stream"], a["esc_u2"], a["hb_arr"], x2.view(mx.uint16), m_a, n_a, k_a],
                    grid=(gx, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
                )[0].reshape(*orig[:-1], mat.n)
            gx = ((mat.n + 63) // 64) * 256
            gy = (m + 63) // 64
            return self.k["nax64_512"](
                inputs=[a["stream"], a["esc_u2"], a["hb_arr"], x2.view(mx.uint16), m_a, n_a, k_a],
                grid=(gx, gy, 1), threadgroup=(256, 1, 1),
                output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
            )[0].reshape(*orig[:-1], mat.n)

        # Exact Level-A decode into BF16 -> native MLX NAX matmul (0 bit diffs!)
        dec_k = self.k["dec_slab_512"] if mat.mode == MODE_BA12_512 else self.k["dec_slab_128"]
        cap = 32 * 1024 * 1024 if self.prefill_mode == "slc-exact" else self.MAX_LAYER_SCRATCH_BYTES
        slabs = self._slabs(mat.n, mat.k, cap)
        if len(slabs) == 1:
            rs_a, ns_a, gxs, ns = slabs[0]
            ws = dec_k(
                inputs=[a["stream"], a["esc_u2"], a["hb_arr"], rs_a, ns_a, k_a],
                grid=(gxs, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(ns, mat.k)], output_dtypes=[mx.uint16],
            )[0].view(mx.bfloat16)
            out_y = mx.matmul(x2, ws.T)
            if self.prefill_mode == "layer-exact" and mat.n * mat.k * 2 > 8 * 1024 * 1024:
                mx.eval(out_y)
            return out_y.reshape(*orig[:-1], mat.n)
        parts = []
        for rs_a, ns_a, gxs, ns in slabs:
            ws = dec_k(
                inputs=[a["stream"], a["esc_u2"], a["hb_arr"], rs_a, ns_a, k_a],
                grid=(gxs, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(ns, mat.k)], output_dtypes=[mx.uint16],
            )[0].view(mx.bfloat16)
            p = mx.matmul(x2, ws.T)
            if self.prefill_mode == "layer-exact":
                mx.eval(p)
            parts.append(p)
        return mx.concatenate(parts, axis=-1).reshape(*orig[:-1], mat.n)

    def embed(self, ids: mx.array, mat: Ba12Matrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mat.arrays["raw_u16"].view(mx.bfloat16)[ids]
        orig = ids.shape
        flat = ids.reshape(-1).astype(mx.uint32)
        t_cnt = int(flat.size)
        a = mat.arrays
        kern = self.k["embed_512"] if mat.mode == MODE_BA12_512 else self.k["embed_128"]
        y = kern(
            inputs=[a["stream"], a["esc_u2"], a["hb_arr"], flat, self._u32(mat.k)],
            grid=(t_cnt * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(t_cnt, mat.k)], output_dtypes=[mx.uint16],
        )[0].view(mx.bfloat16)
        return y.reshape(*orig, mat.k)
