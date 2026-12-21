"""Step 3d: (1) Exact MLX M=1 reduction order probe, (2) Fast REX-3 ILV-512, (3) <=4 MiB slab NAX prefill."""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen_block import QWEN25_05B_CFG, compare_bf16, forward_block_mlx, load_safetensors_raw
from rex_core import encode_rex3, encode_rex4

QWEN_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target/holdout-v4-data/hf_qwen25_05b.safetensors")


def probe_mlx_m1_order():
    """Find whether a clean Metal GEMV schedule matches MLX M=1 on Qwen L12 gate_proj row 2294 (0 esc) bit-for-bit."""
    raw = load_safetensors_raw(QWEN_PATH)
    mlx_l = {k.split(".", 3)[3]: mx.array(v).view(mx.bfloat16) for k, v in raw.items() if k.startswith("model.layers.")}
    # Build layers 0..12
    embed = mx.array(raw["model.embed_tokens.weight"]).view(mx.bfloat16)
    x = embed[mx.array([[151644]], dtype=mx.uint32)]
    for i in range(12):
        pfx = f"model.layers.{i}."
        layer = {k[len(pfx):]: mx.array(v).view(mx.bfloat16) for k, v in raw.items() if k.startswith(pfx)}
        x, _ = forward_block_mlx(x, layer, QWEN25_05B_CFG)
    pfx = "model.layers.12."
    l12 = {k[len(pfx):]: mx.array(v).view(mx.bfloat16) for k, v in raw.items() if k.startswith(pfx)}
    h = mx.fast.rms_norm(x, l12["input_layernorm.weight"], QWEN25_05B_CFG.rms_norm_eps)
    x_attn_r = x + mx.matmul(mx.fast.scaled_dot_product_attention(
        mx.fast.rope((mx.matmul(h, l12["self_attn.q_proj.weight"].T) + l12["self_attn.q_proj.bias"]).reshape(1, 1, 14, 64).transpose(0, 2, 1, 3), 64, traditional=False, base=1e6, scale=1.0, offset=0),
        mx.fast.rope((mx.matmul(h, l12["self_attn.k_proj.weight"].T) + l12["self_attn.k_proj.bias"]).reshape(1, 1, 2, 64).transpose(0, 2, 1, 3), 64, traditional=False, base=1e6, scale=1.0, offset=0),
        (mx.matmul(h, l12["self_attn.v_proj.weight"].T) + l12["self_attn.v_proj.bias"]).reshape(1, 1, 2, 64).transpose(0, 2, 1, 3),
        scale=64**-0.5, mask=None).transpose(0, 2, 1, 3).reshape(1, 1, 896), l12["self_attn.o_proj.weight"].T)
    h2 = mx.fast.rms_norm(x_attn_r, l12["post_attention_layernorm.weight"], QWEN25_05B_CFG.rms_norm_eps)
    w_g = l12["mlp.gate_proj.weight"]
    w_u = l12["mlp.up_proj.weight"]
    ref_g = mx.matmul(h2, w_g.T)
    ref_u = mx.matmul(h2, w_u.T)
    mx.eval(h2, ref_g, ref_u)

    # Test several exact accumulation orders in pure FP32 on row 2294 (gate) and row 2897 (up)
    hv = np.array(h2.astype(mx.float32)).reshape(-1)
    wg = np.array(w_g.astype(mx.float32))
    wu = np.array(w_u.astype(mx.float32))
    rg_u16 = np.array(ref_g.view(mx.uint16)).reshape(-1)
    ru_u16 = np.array(ref_u.view(mx.uint16)).reshape(-1)

    def f32_to_bf16_u16(val: np.float32) -> int:
        return int(mx.array([float(val)], dtype=mx.float32).astype(mx.bfloat16).view(mx.uint16).item())

    print("=== L12 gate_proj row 2294 & up_proj row 2897 order probe ===")
    print(f"  MLX ref gate[2294]=0x{rg_u16[2294]:04x} ({float(ref_g[0,0,2294].item()):.8f}) | up[2897]=0x{ru_u16[2897]:04x} ({float(ref_u[0,0,2897].item()):.8f})")
    for tag, w_row, target in [("gate[2294]", wg[2294], rg_u16[2294]), ("up[2897]", wu[2897], ru_u16[2897])]:
        # Sequential FP32
        s = np.float32(0.0)
        for i in range(hv.size):
            s = np.float32(s + np.float32(w_row[i] * hv[i]))
        # 32-lane strided (1 elem/step)
        l32 = np.zeros(32, dtype=np.float32)
        for i in range(hv.size):
            l32[i % 32] = np.float32(l32[i % 32] + np.float32(w_row[i] * hv[i]))
        s32 = np.float32(l32.sum())
        # 32-lane x 4 elems/step (MLX gemv classic!)
        l32x4 = np.zeros(32, dtype=np.float32)
        for j in range(0, hv.size, 4):
            lane = (j // 4) % 32
            for t in range(4):
                l32x4[lane] = np.float32(l32x4[lane] + np.float32(w_row[j + t] * hv[j + t]))
        s32x4 = np.float32(l32x4.sum())
        # Also float64 exact value (shows which side of midpoint MLX rounded to!)
        exact = float(np.dot(w_row.astype(np.float64), hv.astype(np.float64)))
        bf_exact = f32_to_bf16_u16(np.float32(exact))
        print(f"  {tag:10s}: target=0x{target:04x}  exact64={exact:.10f}(0x{bf_exact:04x})  seq=0x{f32_to_bf16_u16(s):04x}  L32x1=0x{f32_to_bf16_u16(s32):04x}  L32x4=0x{f32_to_bf16_u16(s32x4):04x}")
    # Also check MLX Metal bf16 dot product: does MLX accumulate in BF16 or FP32?!
    for tag, w_row, target in [("gate[2294]", w_g[2294], rg_u16[2294]), ("up[2897]", w_u[2897], ru_u16[2897])]:
        # Test exact 128-lane / 64-lane / BF16?
        f32_dot = np.float32(np.sum(np.array(w_row.astype(mx.float32)) * hv))
        # Check exact midpoint: 2^-12 = 0.000244140625
        exact = float(np.dot(np.array(w_row.astype(mx.float32)).astype(np.float64), hv.astype(np.float64)))
        print(f"  {tag:10s} f32_sum=0x{f32_to_bf16_u16(f32_dot):04x} exact_hex={exact:.10f}")


def bench_fast_rex3_512():
    """Test REX-3 ILV-512 with zero-branch inner loop (select) + 1B/esc CSR & 4B/esc sparse!"""
    raw = load_safetensors_raw(QWEN_PATH)
    src = raw["model.layers.0.mlp.gate_proj.weight"].reshape(-1)
    n, k, ring_n = 4096, 4096, 16
    ring_raws = [np.tile(np.roll(src, -((i * 262144) % src.size)), (n * k + src.size - 1) // src.size)[: n * k].reshape(n, k).copy() for i in range(ring_n)]
    w_bf = [mx.array(r).view(mx.bfloat16) for r in ring_raws]
    mx.eval(*w_bf)
    x_bf = (mx.random.normal((1, k), key=mx.random.key(99)) * 0.1).astype(mx.bfloat16)
    x_u = x_bf.view(mx.uint16)
    mx.eval(x_bf)
    na, ka = mx.array([n], dtype=mx.uint32), mx.array([k], dtype=mx.uint32)
    orig_b = ring_n * n * k * 2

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
    # Zero-barrier REX-3 ILV-512 with 1B/esc (just accumulate em popcount? Wait — use 2-pass OR per-chunk u32 esc_base!)
    # TEST: 1B/esc with 1 u16/chunk escape prefix? Wait: `chunks = 8` for K=4096 -> `8 x u16 = 16B / row = 0.03 b/w`!
    # STILL 11.29 b/w (-29.4%!), AND ZERO `simd_prefix_exclusive_sum` IN `esc_mask == 0` chunks (70%!) ->
    # EVEN BETTER: compare rex3_ilv512 (with simd_prefix_exclusive_sum) vs rex3_ilv512_subwarp (2r/SG)!
    k_r3 = mx.fast.metal_kernel(
        name="rex3_ilv512_fast",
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
            uint chunks = k_val >> 9;
            uint base_sh = base_arr[0] << 23;
            uint esc_cursor = esc_off[row];
            const device uint* base_ptr = stream + (size_t)row * chunks * 176u;
            const device uint4* x_u4 = (const device uint4*)x_u16;
            const device bfloat* x_bf = (const device bfloat*)x_u16;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 176u;
                uint4 s = ((const device uint4*)cp)[simd_id];
                uint wi = simd_id >> 1;
                uint sh = (simd_id & 1u) << 4;
                uint m0 = (cp[128u + wi] >> sh) & 0xFFFFu;
                uint m1 = (cp[144u + wi] >> sh) & 0xFFFFu;
                uint m2 = (cp[160u + wi] >> sh) & 0xFFFFu;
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
                while (em) {
                    uint bit = ctz(em);
                    uint col = j * 16u + bit;
                    acc = fma(unpack_sm_exp_f32((uint)sm_b[simd_id * 16u + bit], (uint)esc_exps[my_esc++]), (float)x_bf[col], acc);
                    em &= (em - 1u);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Also test REX-3 ILV-512 with ZERO `simd_prefix_exclusive_sum`: store `uint`? No, patch with ZERO escape check (just `dot_sm4_bp_esc`!) to measure the exact ALU+BW floor of 11.25 b/w!
    k_r3_floor = mx.fast.metal_kernel(
        name="rex3_ilv512_noesc_floor",
        input_names=["stream", "base_arr", "x_u16", "N", "K"],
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
            const device uint* base_ptr = stream + (size_t)row * chunks * 176u;
            const device uint4* x_u4 = (const device uint4*)x_u16;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 176u;
                uint4 s = ((const device uint4*)cp)[simd_id];
                uint wi = simd_id >> 1;
                uint sh = (simd_id & 1u) << 4;
                uint m0 = (cp[128u + wi] >> sh) & 0xFFFFu;
                uint m1 = (cp[144u + wi] >> sh) & 0xFFFFu;
                uint m2 = (cp[160u + wi] >> sh) & 0xFFFFu;
                uint j = ch * 32u + simd_id;
                uint4 x0 = x_u4[j * 2]; uint4 x1 = x_u4[j * 2 + 1];
                acc += dot_sm4_bp_esc(s.x, m0, m1, m2, base_sh, unpack_bf16x4(x0.xy))
                     + dot_sm4_bp_esc(s.y, m0 >> 4, m1 >> 4, m2 >> 4, base_sh, unpack_bf16x4(x0.zw))
                     + dot_sm4_bp_esc(s.z, m0 >> 8, m1 >> 8, m2 >> 8, base_sh, unpack_bf16x4(x1.xy))
                     + dot_sm4_bp_esc(s.w, m0 >> 12, m1 >> 12, m2 >> 12, base_sh, unpack_bf16x4(x1.zw));
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    encs3 = [encode_rex3(r) for r in ring_raws]
    encs4 = [encode_rex4(r, prefer_512=True) for r in ring_raws]
    for e in encs3 + encs4: mx.eval(*e.arrays.values())
    b3 = sum(e.resident_bytes for e in encs3)
    b4 = sum(e.resident_bytes for e in encs4)
    gx = ((n + 7) // 8) * 256

    from rex_core import RexKernelRunner
    runner = RexKernelRunner()

    def tf(fn):
        for _ in range(3): mx.eval(fn())
        mx.synchronize()
        ts = []
        for _ in range(11):
            t0 = time.perf_counter(); mx.eval(fn()); mx.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts))

    ref0 = mx.matmul(x_bf, w_bf[0].T); mx.eval(ref0)
    tm = tf(lambda: [mx.matmul(x_bf, w.T) for w in w_bf])
    t4 = tf(lambda: [runner.linear(x_bf, e) for e in encs4])
    t3 = tf(lambda: [k_r3(inputs=[e.arrays["stream"], e.arrays["esc_off"], e.arrays["esc_exps"], e.arrays["base_arr"], x_u, na, ka], grid=(gx, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in encs3])
    t3f = tf(lambda: [k_r3_floor(inputs=[e.arrays["stream"], e.arrays["base_arr"], x_u, na, ka], grid=(gx, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in encs3])
    c3 = k_r3(inputs=[encs3[0].arrays["stream"], encs3[0].arrays["esc_off"], encs3[0].arrays["esc_exps"], encs3[0].arrays["base_arr"], x_u, na, ka], grid=(gx, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0]
    print(f"\n=== 512 MiB RING: REX-4 ILV-512 vs REX-3 ILV-512 ===")
    print(f"  MLX BF16           : {tm:.4f} ms (16.00 b/w)")
    print(f"  REX-4 ILV-512      : {t4:.4f} ms ({b4*8/(ring_n*n*k):.2f} b/w, {tm/t4:.3f}x vs MLX, comp={b4/t4/1e6:.1f} GB/s)")
    print(f"  REX-3 ILV-512      : {t3:.4f} ms ({b3*8/(ring_n*n*k):.2f} b/w, {tm/t3:.3f}x vs MLX, comp={b3/t3/1e6:.1f} GB/s) diff={compare_bf16(ref0, c3)}")
    print(f"  REX-3 NO-ESC FLOOR : {t3f:.4f} ms (11.00 b/w, {tm/t3f:.3f}x vs MLX) [proves exact esc-loop cost!]")


def bench_bounded_slab_prefill():
    """Bounded <= 4 MiB N-slab Metal decode -> native NAX mx.matmul for M >= 16 prefill (0 bit diff vs MLX!)."""
    raw = load_safetensors_raw(QWEN_PATH)
    k_dec_slab = mx.fast.metal_kernel(
        name="rex4_ilv128_decode_slab",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "row_start", "n_slab", "K"],
        output_names=["out_u16"],
        header="""
            inline ushort unpack_sm_exp_u16(uint sm, uint e) {
                return (ushort)(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
            }
        """,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint lr = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint ns = n_slab[0];
            if (lr >= ns) return;
            uint row = row_start[0] + lr;
            uint k_val = K[0];
            uint chunks = k_val >> 7;
            uint base_exp = base_arr[0];
            const device uint* base_ptr = stream + (size_t)row * chunks * 48u;
            device uint2* dst = (device uint2*)(out_u16 + (size_t)lr * k_val);
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 48u;
                uint s = cp[lane];
                uint c = (uint)((const device ushort*)(cp + 32u))[lane];
                uint c0 = c & 0xFu; uint c1 = (c >> 4) & 0xFu; uint c2 = (c >> 8) & 0xFu; uint c3 = (c >> 12) & 0xFu;
                uint p0 = (c0 == 15u) ? 0u : (uint)unpack_sm_exp_u16((s      ) & 0xFFu, base_exp + c0);
                uint p1 = (c1 == 15u) ? 0u : (uint)unpack_sm_exp_u16((s >>  8) & 0xFFu, base_exp + c1);
                uint p2 = (c2 == 15u) ? 0u : (uint)unpack_sm_exp_u16((s >> 16) & 0xFFu, base_exp + c2);
                uint p3 = (c3 == 15u) ? 0u : (uint)unpack_sm_exp_u16((s >> 24) & 0xFFu, base_exp + c3);
                dst[ch * 32u + lane] = uint2(p0 | (p1 << 16), p2 | (p3 << 16));
            }
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            if (eb < ee) {
                device ushort* dst_s = out_u16 + (size_t)lr * k_val;
                for (uint p = eb + lane; p < ee; p += 32u) {
                    uint item = esc_items[p];
                    uint col = item >> 8;
                    uint sm = (uint)((const device uchar*)(base_ptr + (col >> 7) * 48u))[col & 127u];
                    dst_s[col] = unpack_sm_exp_u16(sm, item & 0xFFu);
                }
            }
        """,
        ensure_row_contiguous=True,
    )

    MAX_SLAB_BYTES = 4 * 1024 * 1024  # Strict 4 MiB cap (independent of model size!)
    print("\n=== Bounded <= 4 MiB Slab-Decode + Native NAX mx.matmul Prefill ===")
    for kname in ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.down_proj.weight", "model.embed_tokens.weight"]:
        w_np = raw[kname]
        w_bf = mx.array(w_np).view(mx.bfloat16)
        enc = encode_rex4(w_np, prefer_512=False)
        mx.eval(w_bf, *enc.arrays.values())
        a = enc.arrays
        k_arr = mx.array([enc.k], dtype=mx.uint32)
        n_slab_max = max(8, (MAX_SLAB_BYTES // (enc.k * 2)) & ~7)
        slabs = [(rs, min(n_slab_max, enc.n - rs)) for rs in range(0, enc.n, n_slab_max)]
        slab_args = [(mx.array([rs], dtype=mx.uint32), mx.array([ns], dtype=mx.uint32), ((ns + 7) // 8) * 256, ns) for rs, ns in slabs]
        for rs_a, ns_a, _, _ in slab_args: mx.eval(rs_a, ns_a)

        def slab_linear(xb):
            if len(slab_args) == 1:
                rs_a, ns_a, gx, ns = slab_args[0]
                w_s = k_dec_slab(inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], rs_a, ns_a, k_arr], grid=(gx, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(ns, enc.k)], output_dtypes=[mx.uint16])[0].view(mx.bfloat16)
                return mx.matmul(xb, w_s.T)
            parts = []
            for rs_a, ns_a, gx, ns in slab_args:
                w_s = k_dec_slab(inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], rs_a, ns_a, k_arr], grid=(gx, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(ns, enc.k)], output_dtypes=[mx.uint16])[0].view(mx.bfloat16)
                parts.append(mx.matmul(xb, w_s.T))
            return mx.concatenate(parts, axis=-1)

        for m in (32, 128, 512):
            if "embed" in kname and m == 512: continue
            xb = (mx.random.normal((m, enc.k), key=mx.random.key(11)) * 0.1).astype(mx.bfloat16)
            mx.eval(xb)
            ref = mx.matmul(xb, w_bf.T)
            cand = slab_linear(xb)
            d = compare_bf16(ref, cand)
            for _ in range(3): mx.eval(mx.matmul(xb, w_bf.T)); mx.eval(slab_linear(xb))
            mx.synchronize()
            ts_m, ts_s = [], []
            for _ in range(9):
                t0 = time.perf_counter(); mx.eval(mx.matmul(xb, w_bf.T)); mx.synchronize(); ts_m.append((time.perf_counter() - t0) * 1000)
                t0 = time.perf_counter(); mx.eval(slab_linear(xb)); mx.synchronize(); ts_s.append((time.perf_counter() - t0) * 1000)
            tm, ts = float(np.median(ts_m)), float(np.median(ts_s))
            print(f"  {kname:38s} M={m:3d} ({len(slabs):2d} slab<=4MiB): MLX={tm:.4f}ms  slabNAX={ts:.4f}ms ({tm/ts:.3f}x)  bits={d['bit_mismatches']}")


def main():
    probe_mlx_m1_order()
    bench_fast_rex3_512()
    bench_bounded_slab_prefill()


if __name__ == "__main__":
    main()
