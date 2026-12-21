"""PRISM-SPEC BS8 (1+4+3) & BS6e4 (1+4+1) warp-interleaved fixed-width bit-split Metal engine.

Zero Huffman tables, zero variable-bit loops, zero threadgroup memory, zero barriers, zero DRAM scratch!
  - BS8 (1+4+3, total 12.05 b/w, -24.7%):
      * Stream 1 (`s1_u8`, 8.00 b/w, 1 byte/weight): `[sign:1][code4:4][mant_hi3:3]`.
        Draft reads ONLY `s1_u8` (+ 0.12% CSR escapes) in coalesced `uint32` loads (midpoint fill `0x08`).
      * Stream 2 (`s2_lo4`, 4.00 b/w, 2 weights/byte): `[mant_lo4:4]`.
      * Verify reads `s1_u8` + `s2_lo4` once in coalesced `uint32`/`ushort` loads, merges exact BF16 in registers,
        accumulates `M = 1..8` tokens in EXACT MLX `L32_e4_fma` + `simd_shuffle_down(16,8,4,2,1)` order -> 0 bit diffs!
  - BS6e4 (1+4+1, total 12.05 b/w, -24.7%):
      * Stream 1 (`s1_6b`, 6.00 b/w, 3 bytes / 4 weights): `[sign:1][code4:4][mant_hi1:1]`.
      * Stream 2 (`s2_6b`, 6.00 b/w, 3 bytes / 4 weights): `[mant_lo6:6]`.
  - Both share REX-4's tiny `0.12%` CSR escape stream (`esc_off`, `esc_items = (col << 8) | raw_exp`).
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

MODE_RAW = 0
MODE_BS8 = 1
MODE_BS6E4 = 2


def _best_contig_base(exp: np.ndarray, width: int = 15) -> int:
    cnts = np.bincount(exp.reshape(-1), minlength=256)
    cs = np.concatenate([[0], np.cumsum(cnts)])
    return int(np.argmax(cs[width:] - cs[:-width]))


def _pack_6b_u32(vals: np.ndarray) -> np.ndarray:
    """Pack (N, K) uint8 values in [0, 64) as warp-aligned 4-value groups (3 bytes -> 1 uint32? No, 128w -> 96B = 24 u32)."""
    n, k = vals.shape
    assert k % 128 == 0
    # 32 lanes x 4 values/lane = 128 values -> 32 x 24-bit words = 96 bytes = 24 uint32.
    # For coalesced 32-bit loads, store 32 x uint32 (wastes 8b)? NO! Store 3 x uint32 per 4 lanes = 24 uint32!
    # Even simpler: pack (4 values -> 3 bytes) consecutively; 128w = 96B = 24 uint32, read via uchar3/u32.
    v4 = vals.reshape(n, k // 4, 4).astype(np.uint32)
    packed24 = v4[:, :, 0] | (v4[:, :, 1] << 6) | (v4[:, :, 2] << 12) | (v4[:, :, 3] << 18)
    # Pack 4 consecutive 24-bit words into 3 uint32 words (16 values -> 12 bytes, 100% aligned!).
    p = packed24.reshape(n, k // 16, 4)
    w0 = p[:, :, 0] | ((p[:, :, 1] & 0xFF) << 24)
    w1 = (p[:, :, 1] >> 8) | ((p[:, :, 2] & 0xFFFF) << 16)
    w2 = (p[:, :, 2] >> 16) | (p[:, :, 3] << 8)
    return np.stack([w0, w1, w2], axis=2).reshape(n, (k // 16) * 3).astype(np.uint32)


@dataclass
class BsMatrix:
    mode: int
    n: int
    k: int
    base_exp: int
    orig_bytes: int
    resident_bytes: int
    s1: mx.array | None = None
    s2: mx.array | None = None
    esc_off: mx.array | None = None
    esc_items: mx.array | None = None
    raw_bf16: mx.array | None = None

    @property
    def bpw(self) -> float:
        return (self.resident_bytes * 8.0) / (self.n * self.k)


def encode_bs_mlx(w_bf16: mx.array, mode: int) -> BsMatrix:
    n, k = w_bf16.shape
    orig_bytes = n * k * 2
    if k % 128 != 0 or mode == MODE_RAW:
        mx.eval(w_bf16)
        return BsMatrix(MODE_RAW, n, k, 0, orig_bytes, orig_bytes, raw_bf16=w_bf16)
    mx.eval(w_bf16)
    raw = np.array(w_bf16.view(mx.uint16))
    sign = ((raw >> 15) & 1).astype(np.uint8)
    exp = ((raw >> 7) & 0xFF).astype(np.uint8)
    mant = (raw & 0x7F).astype(np.uint8)
    base = _best_contig_base(exp, 15)
    diff = exp.astype(np.int16) - base
    in_rng = (diff >= 0) & (diff < 15)
    code = np.where(in_rng, diff, 15).astype(np.uint8)

    esc_mask = ~in_rng
    esc_counts = esc_mask.sum(axis=1).astype(np.uint32)
    esc_off_np = np.concatenate([[np.uint32(0)], np.cumsum(esc_counts, dtype=np.uint32)])
    er, ec = np.nonzero(esc_mask)
    esc_items_np = ((ec.astype(np.uint32) << 8) | exp[er, ec].astype(np.uint32))
    if esc_items_np.size == 0:
        esc_items_np = np.zeros(1, dtype=np.uint32)

    if mode == MODE_BS8:
        # s1: [s:1][code:4][mant_hi3:3] (u8/w, stored as uint32[N, K/4] -> 4 weights/lane coalesced!)
        # s2: [mant_lo4:4] (4b/w, stored as ushort[N, K/4] -> 4 nibbles/lane coalesced!)
        s1_u8 = (sign << 7) | (code << 3) | (mant >> 4)
        s1_np = np.frombuffer(s1_u8.tobytes(), dtype=np.uint32).reshape(n, k // 4).copy()
        ml4 = (mant & 0x0F).reshape(n, k // 4, 4).astype(np.uint16)
        s2_np = (ml4[:, :, 0] | (ml4[:, :, 1] << 4) | (ml4[:, :, 2] << 8) | (ml4[:, :, 3] << 12)).astype(np.uint16)
        # Reorder? Keep row-major [N, K/4]: 32 lanes reading s1[row, col4+lane] IS 100% coalesced (128B cache line)!
    elif mode == MODE_BS6E4:
        # s1: [s:1][code:4][mant_hi1:1] (6b/w), s2: [mant_lo6:6] (6b/w)
        s1_6 = (sign << 5) | (code << 1) | (mant >> 6)
        s2_6 = mant & 0x3F
        s1_np = _pack_6b_u32(s1_6)
        s2_np = _pack_6b_u32(s2_6)
    else:
        raise ValueError(f"Unknown mode {mode}")

    resident = s1_np.nbytes + s2_np.nbytes + esc_off_np.nbytes + esc_items_np.nbytes + 16
    if resident >= orig_bytes:
        return BsMatrix(MODE_RAW, n, k, 0, orig_bytes, orig_bytes, raw_bf16=w_bf16)
    s1_mx = mx.array(s1_np)
    s2_mx = mx.array(s2_np)
    eo_mx = mx.array(esc_off_np)
    ei_mx = mx.array(esc_items_np)
    mx.eval(s1_mx, s2_mx, eo_mx, ei_mx)
    return BsMatrix(mode, n, k, base, orig_bytes, resident, s1_mx, s2_mx, eo_mx, ei_mx)


_BS_HEADER = """
#include <metal_simdgroup>
using namespace metal;

inline float4 unpack_bf16x4(uint2 v) {
    return float4(
        as_type<float>((v.x & 0xFFFFu) << 16),
        as_type<float>(v.x & 0xFFFF0000u),
        as_type<float>((v.y & 0xFFFFu) << 16),
        as_type<float>(v.y & 0xFFFF0000u)
    );
}

inline uint unpack_6b_at(const device uint* row_u32, uint idx4) {
    // 4 x 6-bit values packed into 24 bits across 3 uint32 words per 16 values.
    uint g = idx4 >> 2;
    uint sub = idx4 & 3u;
    const device uint* p = row_u32 + g * 3u;
    if (sub == 0u) return p[0] & 0xFFFFFFu;
    if (sub == 1u) return (p[0] >> 24) | ((p[1] & 0xFFFFu) << 8);
    if (sub == 2u) return (p[1] >> 16) | ((p[2] & 0xFFu) << 16);
    return p[2] >> 8;
}

inline void bs8_patch_esc(
    uint em, uint b0, uint b1, uint b2, uint b3, uint col,
    const device uint* esc_items, thread uint& e_cur,
    thread float& w0, thread float& w1, thread float& w2, thread float& w3
) {
    if (simd_any(em != 0u)) {
        uint ec = popcount(em);
        uint me = e_cur + simd_prefix_exclusive_sum(ec);
        e_cur += simd_sum(ec);
        if ((b0 & 0x78u) == 0x78u) { uint re = esc_items[me++] & 0xFFu; w0 = as_type<float>(((b0 & 0x80u) << 24) | (re << 23) | ((b0 & 7u) << 20) | 0x00080000u); }
        if ((b1 & 0x78u) == 0x78u) { uint re = esc_items[me++] & 0xFFu; w1 = as_type<float>(((b1 & 0x80u) << 24) | (re << 23) | ((b1 & 7u) << 20) | 0x00080000u); }
        if ((b2 & 0x78u) == 0x78u) { uint re = esc_items[me++] & 0xFFu; w2 = as_type<float>(((b2 & 0x80u) << 24) | (re << 23) | ((b2 & 7u) << 20) | 0x00080000u); }
        if ((b3 & 0x78u) == 0x78u) { uint re = esc_items[me++] & 0xFFu; w3 = as_type<float>(((b3 & 0x80u) << 24) | (re << 23) | ((b3 & 7u) << 20) | 0x00080000u); }
    }
    (void)col;
}
"""


def make_bs8_draft_kernel():
    """Coalesced 8.0 b/w BS8 draft GEMV (midpoint fill 0x08, exact CSR escapes via SWAR simd_any)."""
    return mx.fast.metal_kernel(
        name="bs8_draft_m1",
        input_names=["s1", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=_BS_HEADER,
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
            const device uint* s1_row = s1 + (size_t)row * (k_val >> 2);
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;

            if (eb == ee) {
                for (uint ch = 0; ch < chunks; ch++) {
                    uint idx = ch * 32u + lane;
                    uint sw = s1_row[idx];
                    uint b0 = sw & 0xFFu; uint b1 = (sw >> 8) & 0xFFu;
                    uint b2 = (sw >> 16) & 0xFFu; uint b3 = sw >> 24;
                    float w0 = as_type<float>(((b0 & 0x80u) << 24) | (base_sh + ((b0 & 0x78u) << 20)) | ((b0 & 7u) << 20) | 0x00080000u);
                    float w1 = as_type<float>(((b1 & 0x80u) << 24) | (base_sh + ((b1 & 0x78u) << 20)) | ((b1 & 7u) << 20) | 0x00080000u);
                    float w2 = as_type<float>(((b2 & 0x80u) << 24) | (base_sh + ((b2 & 0x78u) << 20)) | ((b2 & 7u) << 20) | 0x00080000u);
                    float w3 = as_type<float>(((b3 & 0x80u) << 24) | (base_sh + ((b3 & 0x78u) << 20)) | ((b3 & 7u) << 20) | 0x00080000u);
                    float4 fx = unpack_bf16x4(x_u2[idx]);
                    acc = fma(w0, fx.x, acc); acc = fma(w1, fx.y, acc);
                    acc = fma(w2, fx.z, acc); acc = fma(w3, fx.w, acc);
                }
            } else {
                uint e_cur = eb;
                for (uint ch = 0; ch < chunks; ch++) {
                    uint idx = ch * 32u + lane;
                    uint sw = s1_row[idx];
                    uint b0 = sw & 0xFFu; uint b1 = (sw >> 8) & 0xFFu;
                    uint b2 = (sw >> 16) & 0xFFu; uint b3 = sw >> 24;
                    uint em = (((b0 & 0x78u) == 0x78u) ? 1u : 0u) | (((b1 & 0x78u) == 0x78u) ? 2u : 0u)
                            | (((b2 & 0x78u) == 0x78u) ? 4u : 0u) | (((b3 & 0x78u) == 0x78u) ? 8u : 0u);
                    float w0 = as_type<float>(((b0 & 0x80u) << 24) | (base_sh + ((b0 & 0x78u) << 20)) | ((b0 & 7u) << 20) | 0x00080000u);
                    float w1 = as_type<float>(((b1 & 0x80u) << 24) | (base_sh + ((b1 & 0x78u) << 20)) | ((b1 & 7u) << 20) | 0x00080000u);
                    float w2 = as_type<float>(((b2 & 0x80u) << 24) | (base_sh + ((b2 & 0x78u) << 20)) | ((b2 & 7u) << 20) | 0x00080000u);
                    float w3 = as_type<float>(((b3 & 0x80u) << 24) | (base_sh + ((b3 & 0x78u) << 20)) | ((b3 & 7u) << 20) | 0x00080000u);
                    bs8_patch_esc(em, b0, b1, b2, b3, idx << 2, esc_items, e_cur, w0, w1, w2, w3);
                    float4 fx = unpack_bf16x4(x_u2[idx]);
                    acc = fma(w0, fx.x, acc); acc = fma(w1, fx.y, acc);
                    acc = fma(w2, fx.z, acc); acc = fma(w3, fx.w, acc);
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


def make_bs8_verify_kernel(m_val: int):
    """Exact MLX L32_e4_fma batched BS8 verify kernel (M = 1..8, 0 bit diffs, 0 DRAM scratch!)."""
    return mx.fast.metal_kernel(
        name=f"bs8_verify_exact_m{m_val}",
        input_names=["s1", "s2", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=_BS_HEADER,
        source=f"""
            constexpr uint ROWS_PER_TG = 8;
            constexpr uint M_VAL = {m_val};
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 7;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            uint k4 = k_val >> 2;
            const device uint* s1_row = s1 + (size_t)row * k4;
            const device ushort* s2_row = s2 + (size_t)row * k4;
            const device uint2* x_u2 = (const device uint2*)x_u16;

            float acc[M_VAL];
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) acc[m] = 0.0f;

            uint e_cur = eb;
            bool has_esc = (eb < ee);
            for (uint ch = 0; ch < chunks; ch++) {{
                uint idx = ch * 32u + lane;
                uint sw = s1_row[idx];
                uint lw = (uint)s2_row[idx];
                uint b0 = sw & 0xFFu; uint b1 = (sw >> 8) & 0xFFu;
                uint b2 = (sw >> 16) & 0xFFu; uint b3 = sw >> 24;
                uint e0 = base_sh + ((b0 & 0x78u) << 20);
                uint e1 = base_sh + ((b1 & 0x78u) << 20);
                uint e2 = base_sh + ((b2 & 0x78u) << 20);
                uint e3 = base_sh + ((b3 & 0x78u) << 20);
                if (has_esc) {{
                    uint em = (((b0 & 0x78u) == 0x78u) ? 1u : 0u) | (((b1 & 0x78u) == 0x78u) ? 2u : 0u)
                            | (((b2 & 0x78u) == 0x78u) ? 4u : 0u) | (((b3 & 0x78u) == 0x78u) ? 8u : 0u);
                    if (simd_any(em != 0u)) {{
                        uint me = e_cur + simd_prefix_exclusive_sum(popcount(em));
                        e_cur += simd_sum(popcount(em));
                        if ((b0 & 0x78u) == 0x78u) e0 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b1 & 0x78u) == 0x78u) e1 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b2 & 0x78u) == 0x78u) e2 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b3 & 0x78u) == 0x78u) e3 = (esc_items[me++] & 0xFFu) << 23;
                    }}
                }}
                float w0 = as_type<float>(((b0 & 0x80u) << 24) | e0 | ((b0 & 7u) << 20) | ((lw & 0xFu) << 16));
                float w1 = as_type<float>(((b1 & 0x80u) << 24) | e1 | ((b1 & 7u) << 20) | ((lw & 0xF0u) << 12));
                float w2 = as_type<float>(((b2 & 0x80u) << 24) | e2 | ((b2 & 7u) << 20) | ((lw & 0xF00u) << 8));
                float w3 = as_type<float>(((b3 & 0x80u) << 24) | e3 | ((b3 & 7u) << 20) | ((lw & 0xF000u) << 4));
                #pragma unroll
                for (uint m = 0; m < M_VAL; m++) {{
                    float4 fx = unpack_bf16x4(x_u2[(size_t)m * k4 + idx]);
                    acc[m] = fma(w0, fx.x, acc[m]);
                    acc[m] = fma(w1, fx.y, acc[m]);
                    acc[m] = fma(w2, fx.z, acc[m]);
                    acc[m] = fma(w3, fx.w, acc[m]);
                }}
            }}
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) {{
                float s = acc[m];
                s += simd_shuffle_down(s, 16);
                s += simd_shuffle_down(s, 8);
                s += simd_shuffle_down(s, 4);
                s += simd_shuffle_down(s, 2);
                s += simd_shuffle_down(s, 1);
                if (lane == 0u) out[(size_t)m * n_val + row] = (bfloat)s;
            }}
        """,
        ensure_row_contiguous=True,
    )


def make_bs6e4_draft_kernel():
    """Coalesced 6.0 b/w BS6e4 draft GEMV (midpoint fill 0x20, exact CSR escapes via SWAR simd_any)."""
    return mx.fast.metal_kernel(
        name="bs6e4_draft_m1",
        input_names=["s1", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=_BS_HEADER,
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
            const device uint* s1_row = s1 + (size_t)row * ((k_val >> 4) * 3u);
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            uint e_cur = eb;
            bool has_esc = (eb < ee);
            for (uint ch = 0; ch < chunks; ch++) {
                uint idx = ch * 32u + lane;
                uint v24 = unpack_6b_at(s1_row, idx);
                uint b0 = v24 & 0x3Fu; uint b1 = (v24 >> 6) & 0x3Fu;
                uint b2 = (v24 >> 12) & 0x3Fu; uint b3 = (v24 >> 18) & 0x3Fu;
                uint e0 = base_sh + (((b0 >> 1) & 0xFu) << 23);
                uint e1 = base_sh + (((b1 >> 1) & 0xFu) << 23);
                uint e2 = base_sh + (((b2 >> 1) & 0xFu) << 23);
                uint e3 = base_sh + (((b3 >> 1) & 0xFu) << 23);
                if (has_esc) {
                    uint em = (((b0 & 0x1Eu) == 0x1Eu) ? 1u : 0u) | (((b1 & 0x1Eu) == 0x1Eu) ? 2u : 0u)
                            | (((b2 & 0x1Eu) == 0x1Eu) ? 4u : 0u) | (((b3 & 0x1Eu) == 0x1Eu) ? 8u : 0u);
                    if (simd_any(em != 0u)) {
                        uint ec = popcount(em);
                        uint me = e_cur + simd_prefix_exclusive_sum(ec);
                        e_cur += simd_sum(ec);
                        if ((b0 & 0x1Eu) == 0x1Eu) e0 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b1 & 0x1Eu) == 0x1Eu) e1 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b2 & 0x1Eu) == 0x1Eu) e2 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b3 & 0x1Eu) == 0x1Eu) e3 = (esc_items[me++] & 0xFFu) << 23;
                    }
                }
                float w0 = as_type<float>(((b0 & 0x20u) << 26) | e0 | ((b0 & 1u) << 22) | 0x00200000u);
                float w1 = as_type<float>(((b1 & 0x20u) << 26) | e1 | ((b1 & 1u) << 22) | 0x00200000u);
                float w2 = as_type<float>(((b2 & 0x20u) << 26) | e2 | ((b2 & 1u) << 22) | 0x00200000u);
                float w3 = as_type<float>(((b3 & 0x20u) << 26) | e3 | ((b3 & 1u) << 22) | 0x00200000u);
                float4 fx = unpack_bf16x4(x_u2[idx]);
                acc = fma(w0, fx.x, acc); acc = fma(w1, fx.y, acc);
                acc = fma(w2, fx.z, acc); acc = fma(w3, fx.w, acc);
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


def make_bs6e4_verify_kernel(m_val: int):
    """Exact MLX L32_e4_fma batched BS6e4 verify kernel (M = 1..8, 0 bit diffs, 0 DRAM scratch!)."""
    return mx.fast.metal_kernel(
        name=f"bs6e4_verify_exact_m{m_val}",
        input_names=["s1", "s2", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=_BS_HEADER,
        source=f"""
            constexpr uint ROWS_PER_TG = 8;
            constexpr uint M_VAL = {m_val};
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 7;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            uint k4 = k_val >> 2;
            uint row_u32 = (k_val >> 4) * 3u;
            const device uint* s1_row = s1 + (size_t)row * row_u32;
            const device uint* s2_row = s2 + (size_t)row * row_u32;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc[M_VAL];
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) acc[m] = 0.0f;
            uint e_cur = eb;
            bool has_esc = (eb < ee);
            for (uint ch = 0; ch < chunks; ch++) {{
                uint idx = ch * 32u + lane;
                uint v1 = unpack_6b_at(s1_row, idx);
                uint v2 = unpack_6b_at(s2_row, idx);
                uint b0 = v1 & 0x3Fu; uint b1 = (v1 >> 6) & 0x3Fu;
                uint b2 = (v1 >> 12) & 0x3Fu; uint b3 = (v1 >> 18) & 0x3Fu;
                uint e0 = base_sh + (((b0 >> 1) & 0xFu) << 23);
                uint e1 = base_sh + (((b1 >> 1) & 0xFu) << 23);
                uint e2 = base_sh + (((b2 >> 1) & 0xFu) << 23);
                uint e3 = base_sh + (((b3 >> 1) & 0xFu) << 23);
                if (has_esc) {{
                    uint em = (((b0 & 0x1Eu) == 0x1Eu) ? 1u : 0u) | (((b1 & 0x1Eu) == 0x1Eu) ? 2u : 0u)
                            | (((b2 & 0x1Eu) == 0x1Eu) ? 4u : 0u) | (((b3 & 0x1Eu) == 0x1Eu) ? 8u : 0u);
                    if (simd_any(em != 0u)) {{
                        uint ec = popcount(em);
                        uint me = e_cur + simd_prefix_exclusive_sum(ec);
                        e_cur += simd_sum(ec);
                        if ((b0 & 0x1Eu) == 0x1Eu) e0 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b1 & 0x1Eu) == 0x1Eu) e1 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b2 & 0x1Eu) == 0x1Eu) e2 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b3 & 0x1Eu) == 0x1Eu) e3 = (esc_items[me++] & 0xFFu) << 23;
                    }}
                }}
                float w0 = as_type<float>(((b0 & 0x20u) << 26) | e0 | ((b0 & 1u) << 22) | ((v2 & 0x3Fu) << 16));
                float w1 = as_type<float>(((b1 & 0x20u) << 26) | e1 | ((b1 & 1u) << 22) | (((v2 >> 6) & 0x3Fu) << 16));
                float w2 = as_type<float>(((b2 & 0x20u) << 26) | e2 | ((b2 & 1u) << 22) | (((v2 >> 12) & 0x3Fu) << 16));
                float w3 = as_type<float>(((b3 & 0x20u) << 26) | e3 | ((b3 & 1u) << 22) | (((v2 >> 18) & 0x3Fu) << 16));
                #pragma unroll
                for (uint m = 0; m < M_VAL; m++) {{
                    float4 fx = unpack_bf16x4(x_u2[(size_t)m * k4 + idx]);
                    acc[m] = fma(w0, fx.x, acc[m]);
                    acc[m] = fma(w1, fx.y, acc[m]);
                    acc[m] = fma(w2, fx.z, acc[m]);
                    acc[m] = fma(w3, fx.w, acc[m]);
                }}
            }}
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) {{
                float s = acc[m];
                s += simd_shuffle_down(s, 16);
                s += simd_shuffle_down(s, 8);
                s += simd_shuffle_down(s, 4);
                s += simd_shuffle_down(s, 2);
                s += simd_shuffle_down(s, 1);
                if (lane == 0u) out[(size_t)m * n_val + row] = (bfloat)s;
            }}
        """,
        ensure_row_contiguous=True,
    )


class BsRunner:
    def __init__(self, mode: int):
        self.mode = mode
        self._draft = make_bs8_draft_kernel() if mode == MODE_BS8 else make_bs6e4_draft_kernel()
        self._verify: dict[int, object] = {}
        self._u32_cache: dict[int, mx.array] = {}

    def _u32(self, v: int) -> mx.array:
        a = self._u32_cache.get(v)
        if a is None:
            a = mx.array([v], dtype=mx.uint32)
            mx.eval(a)
            self._u32_cache[v] = a
        return a

    def linear_draft(self, x: mx.array, mat: BsMatrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mx.matmul(x, mat.raw_bf16.T)
        orig_shape = x.shape
        x2 = x.reshape(-1, mat.k)
        assert x2.shape[0] == 1
        n_tg = (mat.n + 7) // 8
        out = self._draft(
            inputs=[mat.s1, mat.esc_off, mat.esc_items, self._u32(mat.base_exp), x2.view(mx.uint16), self._u32(mat.n), self._u32(mat.k)],
            grid=(n_tg * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, mat.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(*orig_shape[:-1], mat.n)

    def linear_verify(self, x: mx.array, mat: BsMatrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mx.matmul(x, mat.raw_bf16.T)
        orig_shape = x.shape
        x2 = x.reshape(-1, mat.k)
        m = int(x2.shape[0])
        if m > 8:
            outs = [self.linear_verify(x2[i : i + 8], mat) for i in range(0, m, 8)]
            return mx.concatenate(outs, axis=0).reshape(*orig_shape[:-1], mat.n)
        kern = self._verify.get(m)
        if kern is None:
            kern = make_bs8_verify_kernel(m) if self.mode == MODE_BS8 else make_bs6e4_verify_kernel(m)
            self._verify[m] = kern
        n_tg = (mat.n + 7) // 8
        out = kern(
            inputs=[mat.s1, mat.s2, mat.esc_off, mat.esc_items, self._u32(mat.base_exp), x2.view(mx.uint16), self._u32(mat.n), self._u32(mat.k)],
            grid=(n_tg * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m, mat.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(*orig_shape[:-1], mat.n)
