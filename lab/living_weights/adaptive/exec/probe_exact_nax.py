#!/usr/bin/env python3
"""Sweep Apple M5 Max NAX tile/K-order to match MLX 0.33.0 M=14 (steel_gemm_thin_nax)
and M=128 (steel_gemm_fused_nax) BIT-FOR-BIT with zero DRAM scratch, using BA12-G4!"""

from __future__ import annotations

import os, sys, time
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import numpy as np

EXEC_DIR = Path(__file__).resolve().parent
QWEN7B_DIR = EXEC_DIR.parents[3] / "target/lw-models/Qwen2.5-7B-Instruct"
sys.path.insert(0, str(EXEC_DIR))
from diagnose_energy_prefill import encode_ba12_g4  # noqa: E402

NAX_HDR = """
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


def make_thin_nax(tsn: int, bk: int, ks: int, nsg: int, inner_k: int = 16, mode: str = "interleaved"):
    """mode:
      - interleaved: k_blk = (it * KS + k_grp) * BK  (matches steel_gemm_thin_nax.h!)
      - contiguous:  k_grp owns contiguous [k_grp * chunk .. (k_grp+1)*chunk)
    tsn: 16, 32, or 64 (UN = 1, 2, 4).
    inner_k: 16, 32, or 64 (matmul2d_descriptor(16, tsn, inner_k)).
    """
    sn = nsg // ks
    hf_cnt = tsn // 16
    c_elems = hf_cnt * 8
    k_expr = "(it * KS + k_grp) * BK" if mode == "interleaved" else "k_grp * k_per_g + it * BK"
    return mx.fast.metal_kernel(
        name=f"probe_tn_{tsn}_{bk}_{inner_k}_{ks}_{nsg}_{mode[0]}",
        input_names=["stream", "esc_u2", "hb_arr", "x_u16", "M", "N", "K"],
        output_names=["out"],
        header=NAX_HDR,
        source=f"""
            constexpr uint TSN = {tsn};
            constexpr uint HF = {hf_cnt};
            constexpr uint CE = {c_elems};
            constexpr uint BK = {bk};
            constexpr uint IK = {inner_k};
            constexpr uint KS = {ks};
            constexpr uint SN = {sn};
            uint sg_id = simdgroup_index_in_threadgroup;
            uint k_grp = sg_id / SN;
            uint sn_id = sg_id % SN;
            uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
            uint n_base = (threadgroup_position_in_grid.x * SN + sn_id) * TSN;
            if (n_base >= n_val) return;
            uint base_x2 = hb_arr[0] * 0x0101u;
            uint chunks = k_val >> 9;
            uint row_stride = chunks * 192u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            short2 sc = nax_coord();

            constexpr auto desc = matmul2d_descriptor(
                16, TSN, IK, false, true, true,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            auto ct_c = op.template get_destination_cooperative_tensor<
                remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
            #pragma unroll
            for (short i = 0; i < (short)CE; i++) ct_c[i] = 0.0f;

            uint k_per_g = ((k_val / BK + KS - 1u) / KS) * BK;
            uint k_iters = ({'(k_val + BK * KS - 1u) / (BK * KS)' if mode == 'interleaved' else 'k_per_g / BK'});
            for (uint it = 0; it < k_iters; it++) {{
                uint k_blk = {k_expr};
                if (k_blk >= k_val) continue;
                for (uint kk = 0; kk < BK; kk += 16u) {{
                    uint col = k_blk + kk + (uint)sc.x;
                    uint ch = col >> 9;
                    uint g_in_ch = (col & 511u) >> 2;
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
                    for (uint hf = 0; hf < HF; hf++) {{
                        uint bo = hf * 8u;
                        uint gn0 = n_base + hf * 16u + (uint)sc.y; uint gn1 = gn0 + 8u;
                        uint2 bv0 = uint2(0u), bv1 = uint2(0u);
                        if (gn0 < n_val) {{
                            const device uint* cp = stream + (size_t)gn0 * row_stride + ch * 192u;
                            bv0 = ba12_dec_g4_u2(cp[g_in_ch], (uint)((const device ushort*)(cp + 128u))[g_in_ch], base_x2, esc_p);
                        }}
                        if (gn1 < n_val) {{
                            const device uint* cp = stream + (size_t)gn1 * row_stride + ch * 192u;
                            bv1 = ba12_dec_g4_u2(cp[g_in_ch], (uint)((const device ushort*)(cp + 128u))[g_in_ch], base_x2, esc_p);
                        }}
                        ct_b[bo + 0] = as_type<bfloat>((ushort)(bv0.x & 0xFFFFu)); ct_b[bo + 1] = as_type<bfloat>((ushort)(bv0.x >> 16));
                        ct_b[bo + 2] = as_type<bfloat>((ushort)(bv0.y & 0xFFFFu)); ct_b[bo + 3] = as_type<bfloat>((ushort)(bv0.y >> 16));
                        ct_b[bo + 4] = as_type<bfloat>((ushort)(bv1.x & 0xFFFFu)); ct_b[bo + 5] = as_type<bfloat>((ushort)(bv1.x >> 16));
                        ct_b[bo + 6] = as_type<bfloat>((ushort)(bv1.y & 0xFFFFu)); ct_b[bo + 7] = as_type<bfloat>((ushort)(bv1.y >> 16));
                    }}
                    op.run(ct_a, ct_b, ct_c);
                }}
            }}
            if constexpr (KS > 1) {{
                threadgroup float C_red[KS * SN * 16 * TSN];
                #pragma unroll
                for (uint hf = 0; hf < HF; hf++) {{
                    uint bo = hf * 8u; uint gn = hf * 16u + (uint)sc.x;
                    for (uint c = 0; c < 4u; c++) {{
                        C_red[((k_grp * SN + sn_id) * 16u + (uint)sc.y) * TSN + gn + c] = ct_c[bo + c];
                        C_red[((k_grp * SN + sn_id) * 16u + (uint)sc.y + 8u) * TSN + gn + c] = ct_c[bo + 4u + c];
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (k_grp == 0u) {{
                    uint gm0 = (uint)sc.y; uint gm1 = gm0 + 8u;
                    #pragma unroll
                    for (uint hf = 0; hf < HF; hf++) {{
                        uint bo = hf * 8u; uint gn = hf * 16u + (uint)sc.x;
                        for (uint c = 0; c < 4u; c++) {{
                            float s0 = ct_c[bo + c]; float s1 = ct_c[bo + 4u + c];
                            for (uint g = 1u; g < KS; g++) {{
                                s0 += C_red[((g * SN + sn_id) * 16u + gm0) * TSN + gn + c];
                                s1 += C_red[((g * SN + sn_id) * 16u + gm1) * TSN + gn + c];
                            }}
                            if (gm0 < m_val && n_base + gn + c < n_val) out[(size_t)gm0 * n_val + n_base + gn + c] = (bfloat)s0;
                            if (gm1 < m_val && n_base + gn + c < n_val) out[(size_t)gm1 * n_val + n_base + gn + c] = (bfloat)s1;
                        }}
                    }}
                }}
            }} else {{
                uint gm0 = (uint)sc.y; uint gm1 = gm0 + 8u;
                #pragma unroll
                for (uint hf = 0; hf < HF; hf++) {{
                    uint bo = hf * 8u; uint gn = n_base + hf * 16u + (uint)sc.x;
                    for (uint c = 0; c < 4u; c++) {{
                        if (gm0 < m_val && gn + c < n_val) out[(size_t)gm0 * n_val + gn + c] = (bfloat)ct_c[bo + c];
                        if (gm1 < m_val && gn + c < n_val) out[(size_t)gm1 * n_val + gn + c] = (bfloat)ct_c[bo + 4u + c];
                    }}
                }}
            }}
        """,
        ensure_row_contiguous=True,
    )


def main():
    sd = mx.load(str(QWEN7B_DIR / "model-00001-of-00004.safetensors"))
    mats = [
        ("q_proj", sd["model.layers.0.self_attn.q_proj.weight"]),
        ("gate_proj", sd["model.layers.0.mlp.gate_proj.weight"]),
        ("down_proj", sd["model.layers.0.mlp.down_proj.weight"]),
    ]
    for _, w in mats: mx.eval(w)
    del sd

    # Note: in steel_gemm_thin_nax.h, static_assert((KS-1)*SM*SN*TSM*TSN <= 4096):
    # For TSN=16 (UN=1): 16*16=256 -> (KS-1)*SM*SN <= 16 -> KS up to 8!
    # For TSN=32 (UN=2): 16*32=512 -> (KS-1)*SM*SN <= 8 -> KS up to 8!
    # For TSN=64 (UN=4): 16*64=1024 -> (KS-1)*SM*SN <= 4 -> KS up to 4!
    configs = [
        (32, 64, 16, 1, 4, "interleaved"),
        (32, 64, 16, 2, 4, "interleaved"),
        (32, 64, 16, 4, 4, "interleaved"),
        (32, 64, 16, 8, 8, "interleaved"),
        (32, 128, 16, 1, 4, "interleaved"),
        (32, 128, 16, 2, 4, "interleaved"),
        (32, 128, 16, 4, 4, "interleaved"),
        (32, 64, 16, 4, 4, "contiguous"),
        (32, 64, 16, 8, 8, "contiguous"),
    ]
    kerns = {c: make_thin_nax(c[0], c[1], c[3], c[4], c[2], c[5]) for c in configs}

    # ALSO test exact steel_gemm_thin_nax (BK=64 SINGLE op.run!) on real BF16 weights to confirm
    # if Apple's 16x32x64 HW instruction matches mx.matmul M=14 with 0 bit diffs!
    exact_thin_bf16 = mx.fast.metal_kernel(
        name="probe_exact_thin_bf16_k64",
        input_names=["A", "B", "M", "N", "K"],
        output_names=["D"],
        header=NAX_HDR,
        source="""
            using extents_t = metal::dextents<int32_t, 2>;
            using strides_t = metal::array<int32_t, 2>;
            using tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
            constexpr int TSM = 16; constexpr int TSN = 32; constexpr int BK = 64; constexpr int KS = 4;
            int sg = simdgroup_index_in_threadgroup;
            int tgp = threadgroup_position_in_grid.x;
            int m_val = M[0]; int n_val = N[0]; int k_val = K[0];
            int n_off = tgp * TSN;
            if (n_off >= n_val) return;
            tensor_t tA((device bfloat*)A, extents_t(k_val, m_val), strides_t{1, k_val});
            tensor_t tB((device bfloat*)B + (size_t)n_off * k_val, extents_t(k_val, n_val - n_off), strides_t{1, k_val});
            constexpr auto desc = matmul2d_descriptor(TSM, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
            auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
            auto Dacc = op.template get_destination_cooperative_tensor<decltype(a_chunk(0)), decltype(b_chunk(0)), float>();
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;
            auto Areg = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            int k_iters = (k_val + BK * KS - 1) / (BK * KS);
            for (int it = 0; it < k_iters; it++) {
                int k = (it * KS + sg) * BK;
                if (k >= k_val) continue;
                auto a = a_chunk(k); Areg.load(a);
                auto b = b_chunk(k);
                op.run(Areg, b, Dacc);
            }
            threadgroup float partials[(KS - 1) * TSM * TSN];
            using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
            if (sg > 0) {
                tg_tensor_t tP(partials + (sg - 1) * TSM * TSN, extents_t(TSN, TSM), strides_t{1, TSN});
                Dacc.store(tP);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                for (int g = 0; g < KS - 1; g++) {
                    tg_tensor_t tP(partials + g * TSM * TSN, extents_t(TSN, TSM), strides_t{1, TSN});
                    auto part = op.template get_destination_cooperative_tensor<decltype(a_chunk(0)), decltype(b_chunk(0)), float>();
                    part.load(tP);
                    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
                }
                auto Dout = op.template get_destination_cooperative_tensor<decltype(a_chunk(0)), decltype(b_chunk(0)), bfloat>();
                for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dout[i] = (bfloat)Dacc[i];
                tensor_t tD((device bfloat*)D + n_off, extents_t(n_val - n_off, m_val), strides_t{1, n_val});
                Dout.store(tD);
            }
        """,
        ensure_row_contiguous=True,
    )

    for name, w in mats:
        n, k = w.shape
        ba = encode_ba12_g4(np.array(w.view(mx.uint16)))
        mx.eval(ba["stream"], ba["esc_u2"], ba["hb_arr"])
        m = 14
        x = (mx.random.normal((m, k), key=mx.random.key(99)) * 0.25).astype(mx.bfloat16)
        m_a, n_a, k_a = mx.array([m], dtype=mx.uint32), mx.array([n], dtype=mx.uint32), mx.array([k], dtype=mx.uint32)
        mx.eval(x, m_a, n_a, k_a)
        ref = mx.matmul(x, w.T); mx.eval(ref)
        t0 = time.perf_counter()
        for _ in range(20): mx.eval(mx.matmul(x, w.T))
        mx.synchronize()
        t_mlx = (time.perf_counter() - t0) * 1000.0 / 20
        print(f"\n=== {name} [{n}, {k}] M={m} | MLX={t_mlx:.3f} ms ===")
        yb = exact_thin_bf16(inputs=[x, w, m_a, n_a, k_a], grid=(((n + 31) // 32) * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.bfloat16])[0]
        mx.eval(yb)
        db = int(mx.sum(ref.view(mx.uint16) != yb.view(mx.uint16)).item())
        print(f"  exact_thin_bf16 (BK=64, KS=4, TSN=32): d={db}")
        for c in configs:
            tsn, bk, ik, ks, nsg, md = c
            sn = nsg // ks
            gx = ((n + tsn * sn - 1) // (tsn * sn)) * (nsg * 32)
            y = kerns[c](inputs=[ba["stream"], ba["esc_u2"], ba["hb_arr"], x.view(mx.uint16), m_a, n_a, k_a],
                         grid=(gx, 1, 1), threadgroup=(nsg * 32, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.bfloat16])[0]
            mx.eval(y)
            d = int(mx.sum(ref.view(mx.uint16) != y.view(mx.uint16)).item())
            t0 = time.perf_counter()
            for _ in range(20):
                mx.eval(kerns[c](inputs=[ba["stream"], ba["esc_u2"], ba["hb_arr"], x.view(mx.uint16), m_a, n_a, k_a],
                                 grid=(gx, 1, 1), threadgroup=(nsg * 32, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.bfloat16])[0])
            mx.synchronize()
            tm = (time.perf_counter() - t0) * 1000.0 / 20
            flag = "  <-- EXACT!!" if d == 0 else ""
            print(f"  tsn={tsn:2d} bk={bk:3d} ks={ks} nsg={nsg} {md[:5]} | d={d:4d} | {tm:.3f} ms ({t_mlx/tm:.2f}x){flag}")

    # Also test M=128 BK=128 SK=32 vs BK=64 SK=32 on down_proj (why 390 diffs?)
    print("\n=== M=128 down_proj diagnostic (testing steel_gemm_splitk_nax / direct BF16 BK=64 vs 128) ===")
    w_down = mats[2][1]
    n, k = w_down.shape
    x = (mx.random.normal((128, k), key=mx.random.key(128)) * 0.25).astype(mx.bfloat16); mx.eval(x)
    ref = mx.matmul(x, w_down.T); mx.eval(ref)
    for parts in (1, 2, 4, 8):
        # Check if MLX uses splitK along K (e.g. down_proj K=18944 = 148 * 128!)
        kp = k // parts
        if kp * parts == k:
            acc = sum(mx.matmul(x[:, i*kp:(i+1)*kp], w_down[:, i*kp:(i+1)*kp].T) for i in range(parts))
            mx.eval(acc)
            d = int(mx.sum(ref.view(mx.uint16) != acc.view(mx.uint16)).item())
            print(f"  BF16 K-split={parts} (kp={kp}): d={d}")


if __name__ == "__main__":
    main()
