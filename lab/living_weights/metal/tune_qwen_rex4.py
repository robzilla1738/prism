"""Targeted tuning of REX-4 ILV-128 (zero format change!) for full Qwen2.5-0.5B & warm prefill comparison."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from living_llm import MODEL_SPECS, forward_mlx, load_model_mlx, load_model_rex
from qwen_block import QWEN25_05B_CFG
from rex_core import MODE_REX4_ILV128, RexKernelRunner, RexMatrix, encode_rex4

QWEN_PATH = MODEL_SPECS["qwen"][0]


def build_tuned_ilv128():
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
    """

    # Sub-warp 8-lane/row -> 16 weights/lane = EXACT uint4 (16B) sm + uint2 (8B) codes!
    # 1 simdgroup (32 lanes) computes 4 rows simultaneously with ZERO padding on K=896 (7 chunks) & K=4864 (38 chunks)!
    ilv128_r4_sg = mx.fast.metal_kernel(
        name="rex4_ilv128_4rows_u4",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_SG = 4;
            constexpr uint SGS_PER_TG = 8;
            constexpr uint ROWS_PER_TG = ROWS_PER_SG * SGS_PER_TG; // 32 rows/TG!
            uint lane = thread_index_in_simdgroup;
            uint sub_row = lane >> 3;        // 0..3
            uint sub_lane = lane & 7u;       // 0..7 (each reads uint4 = 4 u32 = 16B sm + uint2 = 8B codes!)
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id * ROWS_PER_SG + sub_row;
            uint n_val = N[0]; uint k_val = K[0];
            float acc = 0.0f;
            if (row < n_val) {
                uint chunks = k_val >> 7;
                uint base_sh = base_arr[0] << 23;
                uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
                const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
                const device uint4* x_u4 = (const device uint4*)x_u16;
                if (eb == ee) {
                    for (uint ch = 0; ch < chunks; ch++) {
                        const device uint* cp = base_ptr + ch * 48u;
                        uint4 sm_v = ((const device uint4*)cp)[sub_lane];
                        uint2 cv = ((const device uint2*)(cp + 32u))[sub_lane];
                        uint xb = (ch * 8u + sub_lane) * 2u;
                        uint4 x0 = x_u4[xb]; uint4 x1 = x_u4[xb + 1u];
                        acc += dot_sm4_c4_noesc(sm_v.x, cv.x, base_sh, unpack_bf16x4(x0.xy))
                             + dot_sm4_c4_noesc(sm_v.y, cv.x >> 16, base_sh, unpack_bf16x4(x0.zw))
                             + dot_sm4_c4_noesc(sm_v.z, cv.y, base_sh, unpack_bf16x4(x1.xy))
                             + dot_sm4_c4_noesc(sm_v.w, cv.y >> 16, base_sh, unpack_bf16x4(x1.zw));
                    }
                } else {
                    for (uint ch = 0; ch < chunks; ch++) {
                        const device uint* cp = base_ptr + ch * 48u;
                        uint4 sm_v = ((const device uint4*)cp)[sub_lane];
                        uint2 cv = ((const device uint2*)(cp + 32u))[sub_lane];
                        uint xb = (ch * 8u + sub_lane) * 2u;
                        uint4 x0 = x_u4[xb]; uint4 x1 = x_u4[xb + 1u];
                        acc += dot_sm4_c4(sm_v.x, cv.x, base_sh, unpack_bf16x4(x0.xy))
                             + dot_sm4_c4(sm_v.y, cv.x >> 16, base_sh, unpack_bf16x4(x0.zw))
                             + dot_sm4_c4(sm_v.z, cv.y, base_sh, unpack_bf16x4(x1.xy))
                             + dot_sm4_c4(sm_v.w, cv.y >> 16, base_sh, unpack_bf16x4(x1.zw));
                    }
                    const device bfloat* x_bf = (const device bfloat*)x_u16;
                    for (uint p = eb + sub_lane; p < ee; p += 8u) {
                        uint item = esc_items[p];
                        uint col = item >> 8;
                        const device uchar* sm_b = (const device uchar*)(base_ptr + (col >> 7) * 48u);
                        acc = fma(unpack_sm_exp_f32((uint)sm_b[col & 127u], item & 0xFFu), (float)x_bf[col], acc);
                    }
                }
                acc += simd_shuffle_down(acc, 4);
                acc += simd_shuffle_down(acc, 2);
                acc += simd_shuffle_down(acc, 1);
                if (sub_lane == 0u) out[row] = (bfloat)acc;
            }
        """,
        ensure_row_contiguous=True,
    )

    # Sub-warp 16-lane/row -> 8 weights/lane = uint2 (8B) sm + uint (4B) codes!
    # 1 simdgroup computes 2 rows simultaneously (16 lanes/row).
    ilv128_r2_sg = mx.fast.metal_kernel(
        name="rex4_ilv128_2rows_u2",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_SG = 2;
            constexpr uint SGS_PER_TG = 8;
            constexpr uint ROWS_PER_TG = ROWS_PER_SG * SGS_PER_TG; // 16 rows/TG
            uint lane = thread_index_in_simdgroup;
            uint sub_row = lane >> 4;
            uint sub_lane = lane & 15u;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id * ROWS_PER_SG + sub_row;
            uint n_val = N[0]; uint k_val = K[0];
            float acc = 0.0f;
            if (row < n_val) {
                uint chunks = k_val >> 7;
                uint base_sh = base_arr[0] << 23;
                uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
                const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
                const device uint4* x_u4 = (const device uint4*)x_u16;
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

    # 8-lane/row with 4 SG/TG (16 rows/TG, 128 threads/TG) -> even higher occupancy on N=128/896!
    ilv128_r4_tg4 = mx.fast.metal_kernel(
        name="rex4_ilv128_4rows_tg4",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_SG = 4;
            constexpr uint SGS_PER_TG = 4;
            constexpr uint ROWS_PER_TG = ROWS_PER_SG * SGS_PER_TG; // 16 rows/TG
            uint lane = thread_index_in_simdgroup;
            uint sub_row = lane >> 3;
            uint sub_lane = lane & 7u;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id * ROWS_PER_SG + sub_row;
            uint n_val = N[0]; uint k_val = K[0];
            float acc = 0.0f;
            if (row < n_val) {
                uint chunks = k_val >> 7;
                uint base_sh = base_arr[0] << 23;
                uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
                const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
                const device uint4* x_u4 = (const device uint4*)x_u16;
                if (eb == ee) {
                    for (uint ch = 0; ch < chunks; ch++) {
                        const device uint* cp = base_ptr + ch * 48u;
                        uint4 sm_v = ((const device uint4*)cp)[sub_lane];
                        uint2 cv = ((const device uint2*)(cp + 32u))[sub_lane];
                        uint xb = (ch * 8u + sub_lane) * 2u;
                        uint4 x0 = x_u4[xb]; uint4 x1 = x_u4[xb + 1u];
                        acc += dot_sm4_c4_noesc(sm_v.x, cv.x, base_sh, unpack_bf16x4(x0.xy))
                             + dot_sm4_c4_noesc(sm_v.y, cv.x >> 16, base_sh, unpack_bf16x4(x0.zw))
                             + dot_sm4_c4_noesc(sm_v.z, cv.y, base_sh, unpack_bf16x4(x1.xy))
                             + dot_sm4_c4_noesc(sm_v.w, cv.y >> 16, base_sh, unpack_bf16x4(x1.zw));
                    }
                } else {
                    for (uint ch = 0; ch < chunks; ch++) {
                        const device uint* cp = base_ptr + ch * 48u;
                        uint4 sm_v = ((const device uint4*)cp)[sub_lane];
                        uint2 cv = ((const device uint2*)(cp + 32u))[sub_lane];
                        uint xb = (ch * 8u + sub_lane) * 2u;
                        uint4 x0 = x_u4[xb]; uint4 x1 = x_u4[xb + 1u];
                        acc += dot_sm4_c4(sm_v.x, cv.x, base_sh, unpack_bf16x4(x0.xy))
                             + dot_sm4_c4(sm_v.y, cv.x >> 16, base_sh, unpack_bf16x4(x0.zw))
                             + dot_sm4_c4(sm_v.z, cv.y, base_sh, unpack_bf16x4(x1.xy))
                             + dot_sm4_c4(sm_v.w, cv.y >> 16, base_sh, unpack_bf16x4(x1.zw));
                    }
                    const device bfloat* x_bf = (const device bfloat*)x_u16;
                    for (uint p = eb + sub_lane; p < ee; p += 8u) {
                        uint item = esc_items[p];
                        uint col = item >> 8;
                        const device uchar* sm_b = (const device uchar*)(base_ptr + (col >> 7) * 48u);
                        acc = fma(unpack_sm_exp_f32((uint)sm_b[col & 127u], item & 0xFFu), (float)x_bf[col], acc);
                    }
                }
                acc += simd_shuffle_down(acc, 4);
                acc += simd_shuffle_down(acc, 2);
                acc += simd_shuffle_down(acc, 1);
                if (sub_lane == 0u) out[row] = (bfloat)acc;
            }
        """,
        ensure_row_contiguous=True,
    )

    return {"r4_sg8": ilv128_r4_sg, "r2_sg8": ilv128_r2_sg, "r4_sg4": ilv128_r4_tg4}


def main():
    runner = RexKernelRunner()
    tuned = build_tuned_ilv128()
    # Benchmark ALL 168 linears + embed (942 MiB = FULL Qwen 2.5 0.5B matrix weight traffic per token!)
    with QWEN_PATH.open("rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
        doff = 8 + hl
        keys = [k for k in sorted(hdr) if k.endswith(".weight") and len(hdr[k]["shape"]) == 2]
        raws = []
        for k in keys:
            info = hdr[k]
            s, e = info["data_offsets"]
            f.seek(doff + s)
            raws.append((k, np.frombuffer(f.read(e - s), dtype=np.uint16).reshape(info["shape"]).copy()))

    orig_bytes = sum(r.nbytes for _, r in raws)
    w_bf16 = [mx.array(r).view(mx.bfloat16) for _, r in raws]
    mx.eval(*w_bf16)
    encs = [encode_rex4(r, prefer_512=False) for _, r in raws]
    for e in encs: mx.eval(*e.arrays.values())
    comp_bytes = sum(e.resident_bytes for e in encs)
    xs = {
        896: (mx.random.normal((1, 896), key=mx.random.key(1)) * 0.1).astype(mx.bfloat16),
        4864: (mx.random.normal((1, 4864), key=mx.random.key(2)) * 0.1).astype(mx.bfloat16),
    }
    xs_u = {k: v.view(mx.uint16) for k, v in xs.items()}
    mx.eval(*xs.values())
    nk = {e.n * 100000 + e.k: (mx.array([e.n], dtype=mx.uint32), mx.array([e.k], dtype=mx.uint32)) for e in encs}

    def time_fn(fn):
        for _ in range(3): mx.eval(fn())
        mx.synchronize()
        ts = []
        for _ in range(11):
            t0 = time.perf_counter(); mx.eval(fn()); mx.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts))

    # Exactness check on embed_tokens!
    idx_e = next(i for i, (k, _) in enumerate(raws) if "embed_tokens" in k)
    ref_e = mx.matmul(xs[896], w_bf16[idx_e].T)
    mx.eval(ref_e)

    t_mlx = time_fn(lambda: [mx.matmul(xs[w.shape[1]], w.T) for w in w_bf16])
    print(f"=== FULL Qwen2.5-0.5B ALL 169 2D Mats ({orig_bytes/1e6:.1f} MB -> {comp_bytes/1e6:.1f} MB, {comp_bytes*16/orig_bytes:.2f} b/w) ===")
    print(f"  MLX BF16           : {t_mlx:.4f} ms ({orig_bytes/t_mlx/1e6:.1f} GB/s)")

    t_v1 = time_fn(lambda: [runner.linear(xs[e.k], e) for e in encs])
    print(f"  rex4_ilv128 (v1)   : {t_v1:.4f} ms ({t_mlx/t_v1:.3f}x vs MLX, comp={comp_bytes/t_v1/1e6:.1f} GB/s)")

    for name, kern, rpt, tg in [
        ("r4_sg8 (4r/SG u4)", tuned["r4_sg8"], 32, 256),
        ("r4_sg4 (4r/SG tg4)", tuned["r4_sg4"], 16, 128),
        ("r2_sg8 (2r/SG u2)", tuned["r2_sg8"], 16, 256),
    ]:
        e0 = encs[idx_e]
        na, ka = nk[e0.n * 100000 + e0.k]
        cand_e = kern(inputs=[e0.arrays["stream"], e0.arrays["esc_off"], e0.arrays["esc_items"], e0.arrays["base_arr"], xs_u[896], na, ka], grid=(((e0.n + rpt - 1) // rpt) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(1, e0.n)], output_dtypes=[mx.bfloat16])[0]
        mx.eval(cand_e)
        bits = int(np.sum(np.array(cand_e.view(mx.uint16)) != np.array(ref_e.view(mx.uint16))))
        maxd = float(np.max(np.abs(np.array(cand_e.astype(mx.float32)) - np.array(ref_e.astype(mx.float32)))))
        tm = time_fn(lambda kern=kern, rpt=rpt, tg=tg: [kern(inputs=[e.arrays["stream"], e.arrays["esc_off"], e.arrays["esc_items"], e.arrays["base_arr"], xs_u[e.k], nk[e.n * 100000 + e.k][0], nk[e.n * 100000 + e.k][1]], grid=(((e.n + rpt - 1) // rpt) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(1, e.n)], output_dtypes=[mx.bfloat16])[0] for e in encs])
        print(f"  {name:19s}: {tm:.4f} ms ({t_mlx/tm:.3f}x vs MLX, orig={orig_bytes/tm/1e6:.1f}, comp={comp_bytes/tm/1e6:.1f} GB/s)  embed_diff={maxd:.5f}({bits}b)")

    # Also warm M=128 prefill comparison on embed & gate_proj!
    print("\n=== Warm M=128 Prefill Check (MLX vs Level-B rex4_gemm_128) ===")
    for kname in ["model.layers.0.mlp.gate_proj.weight", "model.embed_tokens.weight"]:
        idx = next(i for i, (k, _) in enumerate(raws) if k == kname)
        e = encs[idx]
        w = w_bf16[idx]
        xb = (mx.random.normal((128, e.k), key=mx.random.key(7)) * 0.1).astype(mx.bfloat16)
        mx.eval(xb)
        tm = time_fn(lambda: mx.matmul(xb, w.T))
        tr = time_fn(lambda: runner.linear(xb, e))
        print(f"  {kname:40s} M=128: MLX={tm:.4f}ms  rex4_gemm={tr:.4f}ms ({tm/tr:.3f}x)")


if __name__ == "__main__":
    main()
