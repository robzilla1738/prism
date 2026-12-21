"""Step 2c: No-spill REX-3 (11.26 b/w), universal REX-4 row-packed & TG-tuned kernels, and PHUFF32-8b."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from lw_codecs import _canonical_huffman_table, encode_phuff32
from step2_opt import best_contig_base, encode_rex3_ilv_4bit_esc, encode_rex3_sparse, encode_rex4, load_safetensors_u16, pack_sm

QWEN_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target/holdout-v4-data/hf_qwen25_05b.safetensors")
OUT_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/metal/step2_v3.json")


def encode_rex4_rowpack(raw_u16: np.ndarray) -> dict:
    """Universal REX-4 (any K % 16 == 0, ZERO padding): single contiguous buffer [sm_row(K B), codes_row(K/2 B)]."""
    n, k = raw_u16.shape
    assert k % 16 == 0
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    base = best_contig_base(exp, 15)
    diff = exp.astype(np.int16) - base
    in_rng = (diff >= 0) & (diff < 15)
    codes = np.where(in_rng, diff, 15).astype(np.uint8)
    c8 = codes.reshape(n, k // 8, 8).astype(np.uint32)
    codes_u32 = np.sum(c8 << (np.arange(8, dtype=np.uint32) * 4), axis=2, dtype=np.uint32)
    # Row stride in uint32 = (k/4) + (k/8) = 3*k/8
    sm_u32 = np.frombuffer(sm.tobytes(), dtype=np.uint32).reshape(n, k // 4)
    stream = np.concatenate([sm_u32, codes_u32], axis=1).copy()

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
        "name": "rex4_rowpack",
        "n": n,
        "k": k,
        "base": base,
        "total_bytes": total_bytes,
        "esc_rate": float(esc_mask.mean()),
        "arrays": {
            "stream": mx.array(stream),
            "esc_off": mx.array(esc_off),
            "esc_items": mx.array(esc_items),
            "base_arr": mx.array([base], dtype=mx.uint32),
        },
    }


def encode_rex3_rowpack(raw_u16: np.ndarray) -> dict:
    """Universal REX-3 (any K % 32 == 0, ZERO padding): [sm_row(K B), b0(K/8 B), b1(K/8 B), b2(K/8 B)] + 1B esc_exps!"""
    n, k = raw_u16.shape
    assert k % 32 == 0
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    base = best_contig_base(exp, 7)
    diff = exp.astype(np.int16) - base
    in_rng = (diff >= 0) & (diff < 7)
    codes = np.where(in_rng, diff, 7).astype(np.uint8)
    g = codes.reshape(n, k // 32, 32)
    shifts = np.arange(32, dtype=np.uint32)
    b0 = np.sum(((g & 1).astype(np.uint32)) << shifts, axis=2, dtype=np.uint32)
    b1 = np.sum((((g >> 1) & 1).astype(np.uint32)) << shifts, axis=2, dtype=np.uint32)
    b2 = np.sum((((g >> 2) & 1).astype(np.uint32)) << shifts, axis=2, dtype=np.uint32)
    sm_u32 = np.frombuffer(sm.tobytes(), dtype=np.uint32).reshape(n, k // 4)
    stream = np.concatenate([sm_u32, b0, b1, b2], axis=1).copy()

    esc_mask = ~in_rng
    esc_cnts = esc_mask.sum(axis=1, dtype=np.uint32)
    esc_off = np.zeros(n + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_cnts, dtype=np.uint32)
    esc_exps = exp[esc_mask].astype(np.uint8)
    if esc_exps.size == 0:
        esc_exps = np.zeros(1, dtype=np.uint8)
    total_bytes = stream.nbytes + int(esc_mask.sum()) + esc_off.nbytes + 4
    return {
        "name": "rex3_rowpack",
        "n": n,
        "k": k,
        "base": base,
        "total_bytes": total_bytes,
        "esc_rate": float(esc_mask.mean()),
        "arrays": {
            "stream": mx.array(stream),
            "esc_off": mx.array(esc_off),
            "esc_exps": mx.array(esc_exps),
            "base_arr": mx.array([base], dtype=mx.uint32),
        },
    }


def encode_rex3_sparse_rowpack(raw_u16: np.ndarray) -> dict:
    """REX-3 with 16-bit packed per-row escapes? Actually 24-bit? Use u32 (col<<8|exp) for pure zero-barrier test!"""
    enc = encode_rex3_rowpack(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    diff = exp.astype(np.int16) - enc["base"]
    esc_mask = ~((diff >= 0) & (diff < 7))
    rows, cols = np.nonzero(esc_mask)
    esc_items = ((cols.astype(np.uint32) << 8) | exp[rows, cols].astype(np.uint32)).astype(np.uint32)
    if esc_items.size == 0:
        esc_items = np.zeros(1, dtype=np.uint32)
    enc["name"] = "rex3_sp_rp"
    enc["total_bytes"] = int(enc["arrays"]["stream"].nbytes) + int(esc_mask.sum()) * 4 + int(enc["arrays"]["esc_off"].nbytes) + 4
    enc["arrays"]["esc_items"] = mx.array(esc_items)
    return enc


def encode_rex4_sparse_u24_note(raw_u16: np.ndarray):
    pass


def build_v3_kernels():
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
        // ZERO-STACK-SPILL branchless 4-weight REX-3 dot product!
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
        inline float dot_sm16_bp_nospill(uint4 sm_v, uint m0, uint m1, uint m2, uint base_sh, const device uint4* x_u4, uint j) {
            uint4 x0 = x_u4[j * 2];
            uint4 x1 = x_u4[j * 2 + 1];
            return dot_sm4_bp_esc(sm_v.x, m0, m1, m2, base_sh, unpack_bf16x4(x0.xy))
                 + dot_sm4_bp_esc(sm_v.y, m0 >> 4, m1 >> 4, m2 >> 4, base_sh, unpack_bf16x4(x0.zw))
                 + dot_sm4_bp_esc(sm_v.z, m0 >> 8, m1 >> 8, m2 >> 8, base_sh, unpack_bf16x4(x1.xy))
                 + dot_sm4_bp_esc(sm_v.w, m0 >> 12, m1 >> 12, m2 >> 12, base_sh, unpack_bf16x4(x1.zw));
        }
        inline float dot_sm16_c2_noesc(uint4 sm_v, uint2 cv, uint base_sh, const device uint4* x_u4, uint j) {
            uint4 x0 = x_u4[j * 2];
            uint4 x1 = x_u4[j * 2 + 1];
            return dot_sm4_c4_noesc(sm_v.x, cv.x, base_sh, unpack_bf16x4(x0.xy))
                 + dot_sm4_c4_noesc(sm_v.y, cv.x >> 16, base_sh, unpack_bf16x4(x0.zw))
                 + dot_sm4_c4_noesc(sm_v.z, cv.y, base_sh, unpack_bf16x4(x1.xy))
                 + dot_sm4_c4_noesc(sm_v.w, cv.y >> 16, base_sh, unpack_bf16x4(x1.zw));
        }
        inline float dot_sm16_c2_esc(uint4 sm_v, uint2 cv, uint base_sh, const device uint4* x_u4, uint j) {
            uint4 x0 = x_u4[j * 2];
            uint4 x1 = x_u4[j * 2 + 1];
            return dot_sm4_c4(sm_v.x, cv.x, base_sh, unpack_bf16x4(x0.xy))
                 + dot_sm4_c4(sm_v.y, cv.x >> 16, base_sh, unpack_bf16x4(x0.zw))
                 + dot_sm4_c4(sm_v.z, cv.y, base_sh, unpack_bf16x4(x1.xy))
                 + dot_sm4_c4(sm_v.w, cv.y >> 16, base_sh, unpack_bf16x4(x1.zw));
        }
    """

    def make_rex4_rp(rows_per_tg: int):
        return mx.fast.metal_kernel(
            name=f"rex4_rp_tg{rows_per_tg}",
            input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
            output_names=["out"],
            header=header,
            source=f"""
                constexpr uint ROWS_PER_TG = {rows_per_tg};
                uint simd_id = thread_index_in_simdgroup;
                uint sg_id = simdgroup_index_in_threadgroup;
                uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
                uint n_val = N[0]; uint k_val = K[0];
                if (row >= n_val) return;
                uint k4 = k_val >> 2;
                uint k16 = k_val >> 4;
                uint row_stride = k4 + (k_val >> 3);
                uint base_sh = base_arr[0] << 23;
                uint eb = esc_off[row];
                uint ee = esc_off[row + 1u];
                const device uint* rp = stream + (size_t)row * row_stride;
                const device uint4* sm_row = (const device uint4*)rp;
                const device uint2* c_row = (const device uint2*)(rp + k4);
                const device uint4* x_u4 = (const device uint4*)x_u16;
                float acc = 0.0f;
                if (eb == ee) {{
                    for (uint j = simd_id; j < k16; j += 32) {{
                        acc += dot_sm16_c2_noesc(sm_row[j], c_row[j], base_sh, x_u4, j);
                    }}
                }} else {{
                    for (uint j = simd_id; j < k16; j += 32) {{
                        acc += dot_sm16_c2_esc(sm_row[j], c_row[j], base_sh, x_u4, j);
                    }}
                    const device uchar* sm_b = (const device uchar*)rp;
                    const device bfloat* x_bf = (const device bfloat*)x_u16;
                    for (uint p = eb + simd_id; p < ee; p += 32) {{
                        uint item = esc_items[p];
                        uint col = item >> 8;
                        acc = fma(unpack_sm_exp_f32((uint)sm_b[col], item & 0xFFu), (float)x_bf[col], acc);
                    }}
                }}
                acc = simd_sum(acc);
                if (simd_id == 0) out[row] = (bfloat)acc;
            """,
            ensure_row_contiguous=True,
        )

    def make_rex4_rp_8w(rows_per_tg: int):
        """8 weights per lane (better SIMD utilization on K=896: 112 units instead of 56!)."""
        return mx.fast.metal_kernel(
            name=f"rex4_rp8_tg{rows_per_tg}",
            input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
            output_names=["out"],
            header=header,
            source=f"""
                constexpr uint ROWS_PER_TG = {rows_per_tg};
                uint simd_id = thread_index_in_simdgroup;
                uint sg_id = simdgroup_index_in_threadgroup;
                uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
                uint n_val = N[0]; uint k_val = K[0];
                if (row >= n_val) return;
                uint k4 = k_val >> 2;
                uint k8 = k_val >> 3;
                uint row_stride = k4 + k8;
                uint base_sh = base_arr[0] << 23;
                uint eb = esc_off[row];
                uint ee = esc_off[row + 1u];
                const device uint* rp = stream + (size_t)row * row_stride;
                const device uint2* sm_row = (const device uint2*)rp;
                const device uint* c_row = rp + k4;
                const device uint4* x_u4 = (const device uint4*)x_u16;
                float acc = 0.0f;
                if (eb == ee) {{
                    for (uint j = simd_id; j < k8; j += 32) {{
                        uint2 sv = sm_row[j];
                        uint cv = c_row[j];
                        uint4 xv = x_u4[j];
                        acc += dot_sm4_c4_noesc(sv.x, cv, base_sh, unpack_bf16x4(xv.xy))
                             + dot_sm4_c4_noesc(sv.y, cv >> 16, base_sh, unpack_bf16x4(xv.zw));
                    }}
                }} else {{
                    for (uint j = simd_id; j < k8; j += 32) {{
                        uint2 sv = sm_row[j];
                        uint cv = c_row[j];
                        uint4 xv = x_u4[j];
                        acc += dot_sm4_c4(sv.x, cv, base_sh, unpack_bf16x4(xv.xy))
                             + dot_sm4_c4(sv.y, cv >> 16, base_sh, unpack_bf16x4(xv.zw));
                    }}
                    const device uchar* sm_b = (const device uchar*)rp;
                    const device bfloat* x_bf = (const device bfloat*)x_u16;
                    for (uint p = eb + simd_id; p < ee; p += 32) {{
                        uint item = esc_items[p];
                        uint col = item >> 8;
                        acc = fma(unpack_sm_exp_f32((uint)sm_b[col], item & 0xFFu), (float)x_bf[col], acc);
                    }}
                }}
                acc = simd_sum(acc);
                if (simd_id == 0) out[row] = (bfloat)acc;
            """,
            ensure_row_contiguous=True,
        )

    # NO-SPILL REX-3 ROWPACK (11.25 b/w, 1B esc_exps!)
    rex3_rp_nospill = mx.fast.metal_kernel(
        name="rex3_rp_nospill",
        input_names=["stream", "esc_off", "esc_exps", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k4 = k_val >> 2;
            uint k32 = k_val >> 5;
            uint row_stride = k4 + 3u * k32;
            uint base_sh = base_arr[0] << 23;
            uint esc_cursor = esc_off[row];
            const device uint* rp = stream + (size_t)row * row_stride;
            const device uint4* sm_row = (const device uint4*)rp;
            const device uchar* sm_b = (const device uchar*)rp;
            const device uint* b0_row = rp + k4;
            const device uint* b1_row = b0_row + k32;
            const device uint* b2_row = b1_row + k32;
            const device uint4* x_u4 = (const device uint4*)x_u16;
            const device bfloat* x_bf = (const device bfloat*)x_u16;
            float acc = 0.0f;
            for (uint base = 0; base < k32; base += 32) {
                uint j = base + simd_id;
                bool valid = (j < k32);
                uint m0 = valid ? b0_row[j] : 0u;
                uint m1 = valid ? b1_row[j] : 0u;
                uint m2 = valid ? b2_row[j] : 0u;
                uint em = m0 & m1 & m2;
                uint ec = popcount(em);
                uint my_esc = esc_cursor + simd_prefix_exclusive_sum(ec);
                esc_cursor += simd_sum(ec);
                if (valid) {
                    acc += dot_sm16_bp_nospill(sm_row[j * 2], m0 & 0xFFFFu, m1 & 0xFFFFu, m2 & 0xFFFFu, base_sh, x_u4, j * 2);
                    acc += dot_sm16_bp_nospill(sm_row[j * 2 + 1], m0 >> 16, m1 >> 16, m2 >> 16, base_sh, x_u4, j * 2 + 1);
                    uint col_base = j << 5;
                    while (em) {
                        uint bit = ctz(em);
                        uint col = col_base + bit;
                        acc = fma(unpack_sm_exp_f32((uint)sm_b[col], (uint)esc_exps[my_esc++]), (float)x_bf[col], acc);
                        em &= (em - 1u);
                    }
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # NO-SPILL REX-3 SPARSE ROWPACK (11.68 b/w, ZERO simd_prefix_exclusive_sum!)
    rex3_sp_nospill = mx.fast.metal_kernel(
        name="rex3_sp_nospill",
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
            uint k4 = k_val >> 2;
            uint k32 = k_val >> 5;
            uint row_stride = k4 + 3u * k32;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row];
            uint ee = esc_off[row + 1u];
            const device uint* rp = stream + (size_t)row * row_stride;
            const device uint4* sm_row = (const device uint4*)rp;
            const device uint* b0_row = rp + k4;
            const device uint* b1_row = b0_row + k32;
            const device uint* b2_row = b1_row + k32;
            const device uint4* x_u4 = (const device uint4*)x_u16;
            float acc = 0.0f;
            for (uint j = simd_id; j < k32; j += 32) {
                uint m0 = b0_row[j]; uint m1 = b1_row[j]; uint m2 = b2_row[j];
                acc += dot_sm16_bp_nospill(sm_row[j * 2], m0 & 0xFFFFu, m1 & 0xFFFFu, m2 & 0xFFFFu, base_sh, x_u4, j * 2);
                acc += dot_sm16_bp_nospill(sm_row[j * 2 + 1], m0 >> 16, m1 >> 16, m2 >> 16, base_sh, x_u4, j * 2 + 1);
            }
            const device uchar* sm_b = (const device uchar*)rp;
            const device bfloat* x_bf = (const device bfloat*)x_u16;
            for (uint p = eb + simd_id; p < ee; p += 32) {
                uint item = esc_items[p];
                uint col = item >> 8;
                acc = fma(unpack_sm_exp_f32((uint)sm_b[col], item & 0xFFu), (float)x_bf[col], acc);
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Control BF16 TG-tuned
    def make_ctrl(rows_per_tg: int, w_per_iter: int = 8):
        if w_per_iter == 8:
            body = """
                uint k8 = k_val >> 3;
                const device uint4* w_u4 = (const device uint4*)(W_u16 + (size_t)row * k_val);
                const device uint4* x_u4 = (const device uint4*)x_u16;
                float acc = 0.0f;
                for (uint j = simd_id; j < k8; j += 32) {
                    uint4 wv = w_u4[j]; uint4 xv = x_u4[j];
                    float4 fw0 = unpack_bf16x4(wv.xy); float4 fx0 = unpack_bf16x4(xv.xy);
                    float4 fw1 = unpack_bf16x4(wv.zw); float4 fx1 = unpack_bf16x4(xv.zw);
                    acc += fma(fw0.w, fx0.w, fma(fw0.z, fx0.z, fma(fw0.y, fx0.y, fw0.x * fx0.x)));
                    acc += fma(fw1.w, fx1.w, fma(fw1.z, fx1.z, fma(fw1.y, fx1.y, fw1.x * fx1.x)));
                }
            """
        else:
            body = """
                uint k16 = k_val >> 4;
                const device uint4* w_u4 = (const device uint4*)(W_u16 + (size_t)row * k_val);
                const device uint4* x_u4 = (const device uint4*)x_u16;
                float acc = 0.0f;
                for (uint j = simd_id; j < k16; j += 32) {
                    uint4 w0 = w_u4[j * 2]; uint4 w1 = w_u4[j * 2 + 1];
                    uint4 x0 = x_u4[j * 2]; uint4 x1 = x_u4[j * 2 + 1];
                    float4 fw0 = unpack_bf16x4(w0.xy); float4 fx0 = unpack_bf16x4(x0.xy);
                    float4 fw1 = unpack_bf16x4(w0.zw); float4 fx1 = unpack_bf16x4(x0.zw);
                    float4 fw2 = unpack_bf16x4(w1.xy); float4 fx2 = unpack_bf16x4(x1.xy);
                    float4 fw3 = unpack_bf16x4(w1.zw); float4 fx3 = unpack_bf16x4(x1.zw);
                    acc += fma(fw0.w, fx0.w, fma(fw0.z, fx0.z, fma(fw0.y, fx0.y, fw0.x * fx0.x)));
                    acc += fma(fw1.w, fx1.w, fma(fw1.z, fx1.z, fma(fw1.y, fx1.y, fw1.x * fx1.x)));
                    acc += fma(fw2.w, fx2.w, fma(fw2.z, fx2.z, fma(fw2.y, fx2.y, fw2.x * fx2.x)));
                    acc += fma(fw3.w, fx3.w, fma(fw3.z, fx3.z, fma(fw3.y, fx3.y, fw3.x * fx3.x)));
                }
            """
        return mx.fast.metal_kernel(
            name=f"ctrl_tg{rows_per_tg}_w{w_per_iter}",
            input_names=["W_u16", "x_u16", "N", "K"],
            output_names=["out"],
            header=header,
            source=f"""
                constexpr uint ROWS_PER_TG = {rows_per_tg};
                uint simd_id = thread_index_in_simdgroup;
                uint sg_id = simdgroup_index_in_threadgroup;
                uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
                uint n_val = N[0]; uint k_val = K[0];
                if (row >= n_val) return;
                {body}
                acc = simd_sum(acc);
                if (simd_id == 0) out[row] = (bfloat)acc;
            """,
            ensure_row_contiguous=True,
        )

    # PHUFF32-FAST (threadgroup-cached 8-bit/12-bit LUT + 4-way unroll!)
    phuff32_tg = mx.fast.metal_kernel(
        name="phuff32_tg_lut",
        input_names=["sm", "words", "row_word_base", "lane_rel", "lut", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            constexpr uint MAX_LEN = 12;
            constexpr uint LUT_SIZE = 1u << MAX_LEN;
            constexpr uint LUT_MASK = LUT_SIZE - 1u;
            threadgroup ushort tg_lut[LUT_SIZE];
            uint tid = thread_position_in_threadgroup.x;
            for (uint i = tid; i < LUT_SIZE; i += 256) {
                tg_lut[i] = lut[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint steps = k_val >> 5;
            uint wp = row_word_base[row] + (uint)lane_rel[row * 32u + simd_id];
            const device uchar* sm_row = sm + (size_t)row * k_val;
            const device bfloat* x_bf = (const device bfloat*)x_u16;

            ulong buf = (ulong)words[wp++];
            int avail = 32;
            float acc = 0.0f;
            for (uint s = 0; s < steps; s++) {
                if (avail < (int)MAX_LEN) {
                    buf |= ((ulong)words[wp++]) << avail;
                    avail += 32;
                }
                uint entry = (uint)tg_lut[(uint)buf & LUT_MASK];
                uint e = entry >> 4;
                int blen = (int)(entry & 0xFu);
                buf >>= blen;
                avail -= blen;
                uint col = (s << 5) + simd_id;
                acc = fma(unpack_sm_exp_f32((uint)sm_row[col], e), (float)x_bf[col], acc);
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    return {
        "ctrl_tg8_w16": make_ctrl(8, 16),
        "ctrl_tg4_w8": make_ctrl(4, 8),
        "ctrl_tg2_w8": make_ctrl(2, 8),
        "rex4_rp_tg8": make_rex4_rp(8),
        "rex4_rp_tg4": make_rex4_rp(4),
        "rex4_rp_tg2": make_rex4_rp(2),
        "rex4_rp8_tg4": make_rex4_rp_8w(4),
        "rex4_rp8_tg2": make_rex4_rp_8w(2),
        "rex4_rp8_tg8": make_rex4_rp_8w(8),
        "rex3_rp_nospill": rex3_rp_nospill,
        "rex3_sp_nospill": rex3_sp_nospill,
        "phuff32_tg": phuff32_tg,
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
    kernels = build_v3_kernels()
    gate = load_safetensors_u16(QWEN_PATH, ["model.layers.0.mlp.gate_proj.weight"])["model.layers.0.mlp.gate_proj.weight"]
    src = gate.reshape(-1)

    print("=== 512 MiB COLD-CACHE RING (16 x [4096, 4096] real Qwen BF16 tiles) ===")
    n, k, ring_n = 4096, 4096, 16
    raws = []
    for i in range(ring_n):
        rolled = np.roll(src, -((i * 262144) % src.size))
        reps = (n * k + rolled.size - 1) // rolled.size
        raws.append(np.tile(rolled, reps)[: n * k].reshape(n, k).copy())
    w_bf16 = [mx.array(r).view(mx.bfloat16) for r in raws]
    w_u16 = [w.view(mx.uint16) for w in w_bf16]
    mx.eval(*w_bf16)
    x_bf16 = (mx.random.normal((1, k), key=mx.random.key(99)) * 0.1).astype(mx.bfloat16)
    x_u16 = x_bf16.view(mx.uint16)
    mx.eval(x_bf16)
    n_arr = mx.array([n], dtype=mx.uint32)
    k_arr = mx.array([k], dtype=mx.uint32)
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
    t_ctrl = time_fn(lambda: [kernels["ctrl_tg8_w16"](inputs=[wu, x_u16, n_arr, k_arr], grid=(((n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for wu in w_u16])
    print(f"  Path 1 MLX BF16   : {t_mlx:7.4f} ms  ({orig_bytes/t_mlx/1e6:6.1f} GB/s)")
    print(f"  Path 2 Ctrl tg8w16: {t_ctrl:7.4f} ms  ({orig_bytes/t_ctrl/1e6:6.1f} GB/s)  ({t_mlx/t_ctrl:.3f}x)")

    res_512 = {"mlx_ms": t_mlx, "ctrl_ms": t_ctrl, "kernels": {}}

    # REX-4 rowpack variants
    e_r4 = [encode_rex4_rowpack(r) for r in raws]
    for e in e_r4: mx.eval(*e["arrays"].values())
    b4 = sum(e["total_bytes"] for e in e_r4)
    bw4 = b4 * 8.0 / total_elems
    for kname, rpt in [("rex4_rp_tg8", 8), ("rex4_rp_tg4", 4), ("rex4_rp_tg2", 2), ("rex4_rp8_tg8", 8), ("rex4_rp8_tg4", 4), ("rex4_rp8_tg2", 2)]:
        gx = ((n + rpt - 1) // rpt) * (rpt * 32)
        fn = lambda kname=kname, gx=gx, rpt=rpt: [kernels[kname](inputs=[e["arrays"]["stream"], e["arrays"]["esc_off"], e["arrays"]["esc_items"], e["arrays"]["base_arr"], x_u16, n_arr, k_arr], grid=(gx, 1, 1), threadgroup=(rpt * 32, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in e_r4]
        d, bm = chk(fn()[0])
        tm = time_fn(fn)
        print(f"  {kname:18s}: {tm:7.4f} ms  (orig={orig_bytes/tm/1e6:6.1f}, comp={b4/tm/1e6:6.1f} GB/s)  {bw4:5.2f} b/w  ({t_mlx/tm:.3f}x MLX)  diff={d:.5f}({bm}b)")
        res_512["kernels"][kname] = {"ms": tm, "bw": bw4, "vs_mlx": t_mlx / tm, "diff": d, "bits": bm}
    del e_r4

    # NO-SPILL REX-3 rowpack (11.25 b/w!)
    e_r3 = [encode_rex3_rowpack(r) for r in raws]
    for e in e_r3: mx.eval(*e["arrays"].values())
    b3 = sum(e["total_bytes"] for e in e_r3)
    bw3 = b3 * 8.0 / total_elems
    fn3 = lambda: [kernels["rex3_rp_nospill"](inputs=[e["arrays"]["stream"], e["arrays"]["esc_off"], e["arrays"]["esc_exps"], e["arrays"]["base_arr"], x_u16, n_arr, k_arr], grid=(((n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in e_r3]
    d, bm = chk(fn3()[0])
    tm = time_fn(fn3)
    print(f"  {'rex3_rp_nospill':18s}: {tm:7.4f} ms  (orig={orig_bytes/tm/1e6:6.1f}, comp={b3/tm/1e6:6.1f} GB/s)  {bw3:5.2f} b/w  ({t_mlx/tm:.3f}x MLX)  diff={d:.5f}({bm}b)")
    res_512["kernels"]["rex3_rp_nospill"] = {"ms": tm, "bw": bw3, "vs_mlx": t_mlx / tm, "diff": d, "bits": bm}
    del e_r3

    # NO-SPILL REX-3 sparse rowpack (zero barriers!)
    e_r3s = [encode_rex3_sparse_rowpack(r) for r in raws]
    for e in e_r3s: mx.eval(*e["arrays"].values())
    b3s = sum(e["total_bytes"] for e in e_r3s)
    bw3s = b3s * 8.0 / total_elems
    fn3s = lambda: [kernels["rex3_sp_nospill"](inputs=[e["arrays"]["stream"], e["arrays"]["esc_off"], e["arrays"]["esc_items"], e["arrays"]["base_arr"], x_u16, n_arr, k_arr], grid=(((n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in e_r3s]
    d, bm = chk(fn3s()[0])
    tm = time_fn(fn3s)
    print(f"  {'rex3_sp_nospill':18s}: {tm:7.4f} ms  (orig={orig_bytes/tm/1e6:6.1f}, comp={b3s/tm/1e6:6.1f} GB/s)  {bw3s:5.2f} b/w  ({t_mlx/tm:.3f}x MLX)  diff={d:.5f}({bm}b)")
    res_512["kernels"]["rex3_sp_nospill"] = {"ms": tm, "bw": bw3s, "vs_mlx": t_mlx / tm, "diff": d, "bits": bm}
    del e_r3s

    # PHUFF32 threadgroup-LUT
    e_ph = [encode_phuff32(r) for r in raws]
    for e in e_ph: mx.eval(*e.arrays.values())
    bp = sum(e.total_bytes for e in e_ph)
    bwp = bp * 8.0 / total_elems
    fn_ph = lambda: [kernels["phuff32_tg"](inputs=[e.arrays["sm"], e.arrays["words"], e.arrays["row_word_base"], e.arrays["lane_rel"], e.arrays["lut"], x_u16, n_arr, k_arr], grid=(((n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in e_ph]
    d, bm = chk(fn_ph()[0])
    tm = time_fn(fn_ph)
    print(f"  {'phuff32_tg':18s}: {tm:7.4f} ms  (orig={orig_bytes/tm/1e6:6.1f}, comp={bp/tm/1e6:6.1f} GB/s)  {bwp:5.2f} b/w  ({t_mlx/tm:.3f}x MLX)  diff={d:.5f}({bm}b)")
    res_512["kernels"]["phuff32_tg"] = {"ms": tm, "bw": bwp, "vs_mlx": t_mlx / tm, "diff": d, "bits": bm}
    del e_ph

    # Real Qwen 2.5 0.5B 24L (168 mats, 682.5 MiB)
    print("\n=== REAL QWEN 2.5 0.5B 24L LINEARS (168 mats, 682.5 MiB) ===")
    q_dict = load_safetensors_u16(QWEN_PATH)
    q_raws = list(q_dict.values())
    q_bytes = sum(r.nbytes for r in q_raws)
    q_elems = sum(r.size for r in q_raws)
    qw_bf16 = [mx.array(r).view(mx.bfloat16) for r in q_raws]
    qw_u16 = [w.view(mx.uint16) for w in qw_bf16]
    mx.eval(*qw_bf16)
    xs_bf16 = {
        896: (mx.random.normal((1, 896), key=mx.random.key(1)) * 0.1).astype(mx.bfloat16),
        4864: (mx.random.normal((1, 4864), key=mx.random.key(2)) * 0.1).astype(mx.bfloat16),
    }
    xs_u16 = {kk: vv.view(mx.uint16) for kk, vv in xs_bf16.items()}
    mx.eval(*xs_bf16.values())
    nk = {}
    for r in q_raws:
        sh = r.shape
        if sh not in nk:
            nk[sh] = (mx.array([sh[0]], dtype=mx.uint32), mx.array([sh[1]], dtype=mx.uint32))

    t_q_mlx = time_fn(lambda: [mx.matmul(xs_bf16[w.shape[1]], w.T) for w in qw_bf16])
    print(f"  Path 1 MLX BF16   : {t_q_mlx:7.4f} ms  ({q_bytes/t_q_mlx/1e6:6.1f} GB/s)")
    for kname, rpt in [("ctrl_tg4_w8", 4), ("ctrl_tg2_w8", 2)]:
        tc = time_fn(lambda kname=kname, rpt=rpt: [kernels[kname](inputs=[wu, xs_u16[wu.shape[1]], nk[wu.shape][0], nk[wu.shape][1]], grid=(((wu.shape[0] + rpt - 1) // rpt) * rpt * 32, 1, 1), threadgroup=(rpt * 32, 1, 1), output_shapes=[(1, wu.shape[0])], output_dtypes=[mx.bfloat16])[0] for wu in qw_u16])
        print(f"  Path 2 {kname:11s}: {tc:7.4f} ms  ({q_bytes/tc/1e6:6.1f} GB/s)  ({t_q_mlx/tc:.3f}x MLX)")

    qe4 = [encode_rex4_rowpack(r) for r in q_raws]
    for e in qe4: mx.eval(*e["arrays"].values())
    qb4 = sum(e["total_bytes"] for e in qe4)
    qbw4 = qb4 * 8.0 / q_elems
    res_q = {"mlx_ms": t_q_mlx, "rex4_bw": qbw4, "kernels": {}}
    for kname, rpt in [("rex4_rp_tg8", 8), ("rex4_rp_tg4", 4), ("rex4_rp_tg2", 2), ("rex4_rp8_tg8", 8), ("rex4_rp8_tg4", 4), ("rex4_rp8_tg2", 2)]:
        tm = time_fn(lambda kname=kname, rpt=rpt: [kernels[kname](inputs=[e["arrays"]["stream"], e["arrays"]["esc_off"], e["arrays"]["esc_items"], e["arrays"]["base_arr"], xs_u16[e["k"]], nk[(e["n"], e["k"])][0], nk[(e["n"], e["k"])][1]], grid=(((e["n"] + rpt - 1) // rpt) * rpt * 32, 1, 1), threadgroup=(rpt * 32, 1, 1), output_shapes=[(1, e["n"])], output_dtypes=[mx.bfloat16])[0] for e in qe4])
        print(f"  {kname:18s}: {tm:7.4f} ms  (orig={q_bytes/tm/1e6:6.1f}, comp={qb4/tm/1e6:6.1f} GB/s)  {qbw4:5.2f} b/w  ({t_q_mlx/tm:.3f}x MLX)")
        res_q["kernels"][kname] = {"ms": tm, "vs_mlx": t_q_mlx / tm}

    OUT_PATH.write_text(json.dumps({"ring_512mib": res_512, "qwen_24l": res_q}, indent=2))
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
