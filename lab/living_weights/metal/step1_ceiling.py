"""Step 1: Measure M5 Max Metal DRAM read bandwidth ceiling, SLC cliff, and MLX baselines."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

QWEN_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target/holdout-v4-data/hf_qwen25_05b.safetensors")
OUT_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/metal/step1_ceiling.json")


def load_safetensors_u16(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_offset = 8 + header_len
        out: dict[str, np.ndarray] = {}
        for name in names:
            info = header[name]
            start, end = info["data_offsets"]
            f.seek(data_offset + start)
            out[name] = np.frombuffer(f.read(end - start), dtype=np.uint16).reshape(info["shape"]).copy()
        return out


def make_stream_read_kernel():
    source = """
        uint tid = thread_position_in_grid.x;
        uint stride = threads_per_grid.x;
        uint nv = n_vec4[0];
        const device uint4* ptr = (const device uint4*)data;
        uint4 acc = uint4(0u);
        for (uint i = tid; i < nv; i += stride) {
            uint4 v = ptr[i];
            acc ^= v;
        }
        uint val = acc.x ^ acc.y ^ acc.z ^ acc.w;
        val = simd_sum(val);
        if (thread_index_in_simdgroup == 0) {
            out[thread_position_in_grid.x >> 5] = val;
        }
    """
    return mx.fast.metal_kernel(
        name="stream_read_u4",
        input_names=["data", "n_vec4"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def make_stream_read_bw_curve():
    kernel = make_stream_read_kernel()
    sizes_mb = [1, 4, 8, 16, 32, 64, 96, 128, 192, 256, 512, 1024]
    threads = 256 * 512  # 131,072 threads -> 4,096 simdgroups
    tpg = 256
    results = []
    # Warmup compile
    warm = mx.zeros((1024 * 4,), dtype=mx.uint32)
    n_vec = mx.array([1024], dtype=mx.uint32)
    _ = kernel(
        inputs=[warm, n_vec],
        grid=(threads, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(threads // 32,)],
        output_dtypes=[mx.uint32],
    )[0]
    mx.synchronize()

    for mb in sizes_mb:
        n_bytes = mb * 1024 * 1024
        n_u32 = n_bytes // 4
        n_v4 = n_u32 // 4
        buf = mx.random.randint(0, 1 << 30, shape=(n_u32,), dtype=mx.uint32)
        mx.eval(buf)
        n_vec_arr = mx.array([n_v4], dtype=mx.uint32)
        # Keep working set large enough to finish accurately
        iters = max(4, min(64, int(2048 // mb)))
        # One warmup call
        y = kernel(
            inputs=[buf, n_vec_arr],
            grid=(threads, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(threads // 32,)],
            output_dtypes=[mx.uint32],
        )[0]
        mx.eval(y)
        mx.synchronize()

        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            outs = []
            for _ in range(iters):
                outs.append(
                    kernel(
                        inputs=[buf, n_vec_arr],
                        grid=(threads, 1, 1),
                        threadgroup=(tpg, 1, 1),
                        output_shapes=[(threads // 32,)],
                        output_dtypes=[mx.uint32],
                    )[0]
                )
            mx.eval(*outs)
            mx.synchronize()
            dt = (time.perf_counter() - t0) / iters
            times.append(dt)
        med = float(np.median(times))
        bw_gbps = (n_bytes / med) / 1e9
        bw_gibps = (n_bytes / med) / (1024**3)
        results.append({
            "size_mb": mb,
            "bytes": n_bytes,
            "iters": iters,
            "median_ms": med * 1000.0,
            "min_ms": float(np.min(times)) * 1000.0,
            "bw_GBps": bw_gbps,
            "bw_GiBps": bw_gibps,
        })
        print(f"  stream_read {mb:4d} MiB: {med*1000:7.4f} ms  {bw_gbps:7.2f} GB/s  ({bw_gibps:6.2f} GiB/s)")
        del buf
    return results


def make_bf16_gemv_kernel():
    """Critical control: coalesced BF16 GEMV (batch=1) with uint4 loads and FP32 accumulation."""
    header = """
        inline float4 unpack_bf16x4(uint2 v) {
            uint a = v.x;
            uint b = v.y;
            return float4(
                as_type<float>((a & 0xFFFFu) << 16),
                as_type<float>(a & 0xFFFF0000u),
                as_type<float>((b & 0xFFFFu) << 16),
                as_type<float>(b & 0xFFFF0000u)
            );
        }
    """
    source = """
        constexpr uint ROWS_PER_TG = 8;
        uint simd_id = thread_index_in_simdgroup;
        uint sg_id = simdgroup_index_in_threadgroup;
        uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
        uint n_val = N[0];
        uint k_val = K[0];
        if (row >= n_val) return;

        uint k4 = k_val >> 2;
        const device uint2* w_row = (const device uint2*)(W_u16 + (size_t)row * k_val);
        const device uint2* x_u2 = (const device uint2*)x_u16;

        float acc = 0.0f;
        for (uint j = simd_id; j < k4; j += 32) {
            float4 w4 = unpack_bf16x4(w_row[j]);
            float4 x4 = unpack_bf16x4(x_u2[j]);
            acc = fma(w4.x, x4.x, acc);
            acc = fma(w4.y, x4.y, acc);
            acc = fma(w4.z, x4.z, acc);
            acc = fma(w4.w, x4.w, acc);
        }
        acc = simd_sum(acc);
        if (simd_id == 0) {
            out[row] = (bfloat)acc;
        }
    """
    return mx.fast.metal_kernel(
        name="ctrl_bf16_gemv",
        input_names=["W_u16", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def make_bf16_gemv_vec8_kernel():
    """Stronger control: 128-bit uint4 loads (8 BF16 weights/thread/iter), 4 rows/TG, 2 SG/row or 1 SG/row."""
    header = """
        inline float4 unpack_bf16x4(uint2 v) {
            uint a = v.x;
            uint b = v.y;
            return float4(
                as_type<float>((a & 0xFFFFu) << 16),
                as_type<float>(a & 0xFFFF0000u),
                as_type<float>((b & 0xFFFFu) << 16),
                as_type<float>(b & 0xFFFF0000u)
            );
        }
    """
    source = """
        constexpr uint ROWS_PER_TG = 8;
        uint simd_id = thread_index_in_simdgroup;
        uint sg_id = simdgroup_index_in_threadgroup;
        uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
        uint n_val = N[0];
        uint k_val = K[0];
        if (row >= n_val) return;

        uint k8 = k_val >> 3;
        const device uint4* w_row = (const device uint4*)(W_u16 + (size_t)row * k_val);
        const device uint4* x_u4 = (const device uint4*)x_u16;

        float acc = 0.0f;
        for (uint j = simd_id; j < k8; j += 32) {
            uint4 wv = w_row[j];
            uint4 xv = x_u4[j];
            float4 w0 = unpack_bf16x4(wv.xy);
            float4 x0 = unpack_bf16x4(xv.xy);
            float4 w1 = unpack_bf16x4(wv.zw);
            float4 x1 = unpack_bf16x4(xv.zw);
            acc = fma(w0.x, x0.x, acc);
            acc = fma(w0.y, x0.y, acc);
            acc = fma(w0.z, x0.z, acc);
            acc = fma(w0.w, x0.w, acc);
            acc = fma(w1.x, x1.x, acc);
            acc = fma(w1.y, x1.y, acc);
            acc = fma(w1.z, x1.z, acc);
            acc = fma(w1.w, x1.w, acc);
        }
        acc = simd_sum(acc);
        if (simd_id == 0) {
            out[row] = (bfloat)acc;
        }
    """
    return mx.fast.metal_kernel(
        name="ctrl_bf16_gemv_u4",
        input_names=["W_u16", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def time_fn(fn, warmup: int = 3, reps: int = 7, iters_per_rep: int = 1) -> dict:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        outs = []
        for _ in range(iters_per_rep):
            outs.append(fn())
        mx.eval(*outs)
        mx.synchronize()
        samples.append((time.perf_counter() - t0) / iters_per_rep * 1000.0)
    return {
        "median_ms": float(np.median(samples)),
        "min_ms": float(np.min(samples)),
        "max_ms": float(np.max(samples)),
        "iqr_ms": float(np.percentile(samples, 75) - np.percentile(samples, 25)),
        "samples_ms": samples,
    }


def bench_shapes():
    print("\n=== Benchmarking Stock MLX vs Custom BF16 GEMV Control ===")
    gemv_u2 = make_bf16_gemv_kernel()
    gemv_u4 = make_bf16_gemv_vec8_kernel()

    # Load real Qwen tensors
    real_names = [
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.embed_tokens.weight",
    ]
    real_u16 = load_safetensors_u16(QWEN_PATH, real_names)

    # Cold shader compile timing for custom control
    t_comp0 = time.perf_counter()
    w0 = mx.array(real_u16[real_names[1]]).view(mx.bfloat16)
    x0 = mx.ones((1, 896), dtype=mx.bfloat16)
    n0 = mx.array([896], dtype=mx.uint32)
    k0 = mx.array([896], dtype=mx.uint32)
    y0 = gemv_u4(
        inputs=[w0.view(mx.uint16), x0.view(mx.uint16), n0, k0],
        grid=((896 + 7) // 8 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 896)],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(y0)
    mx.synchronize()
    compile_ms = (time.perf_counter() - t_comp0) * 1000.0
    print(f"Custom BF16 GEMV (uint4) cold compile+first-run: {compile_ms:.2f} ms")

    # Build test matrix sets: real single-layer + tiled large LLM + ring buffer exceeding SLC
    shapes_spec = [
        ("qwen_k_128x896", real_u16["model.layers.0.self_attn.k_proj.weight"]),
        ("qwen_q_896x896", real_u16["model.layers.0.self_attn.q_proj.weight"]),
        ("qwen_gate_4864x896", real_u16["model.layers.0.mlp.gate_proj.weight"]),
        ("qwen_down_896x4864", real_u16["model.layers.0.mlp.down_proj.weight"]),
        ("qwen_embed_151936x896", real_u16["model.embed_tokens.weight"]),
    ]

    # Build large shapes tiled from real Qwen gate_proj weight bytes (real distribution)
    src = real_u16["model.layers.0.mlp.gate_proj.weight"].reshape(-1)
    for label, (n, k) in [
        ("real_tiled_4096x4096", (4096, 4096)),
        ("real_tiled_14336x4096", (14336, 4096)),
        ("real_tiled_4096x14336", (4096, 14336)),
    ]:
        need = n * k
        reps = (need + src.size - 1) // src.size
        arr = np.tile(src, reps)[:need].reshape(n, k).copy()
        shapes_spec.append((label, arr))

    # Labeled synthetic CSPRNG BF16 control (incompressible)
    rng = np.random.default_rng(20261220)
    synth_u16 = rng.integers(0, 65536, size=(4096, 4096), dtype=np.uint16)
    shapes_spec.append(("synth_csprng_4096x4096", synth_u16))

    results = []
    for label, arr_u16 in shapes_spec:
        n, k = arr_u16.shape
        n_bytes = n * k * 2
        w_bf16 = mx.array(arr_u16).view(mx.bfloat16)
        w_u16 = w_bf16.view(mx.uint16)
        mx.eval(w_bf16)
        x_f32 = mx.random.normal((1, k), key=mx.random.key(42)) * 0.1
        x_bf16 = x_f32.astype(mx.bfloat16)
        x_u16 = x_bf16.view(mx.uint16)
        mx.eval(x_bf16)
        n_arr = mx.array([n], dtype=mx.uint32)
        k_arr = mx.array([k], dtype=mx.uint32)
        grid_x = ((n + 7) // 8) * 256

        # Correctness check
        ref = mx.matmul(x_bf16, w_bf16.T)
        ctrl = gemv_u4(
            inputs=[w_u16, x_u16, n_arr, k_arr],
            grid=(grid_x, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, n)],
            output_dtypes=[mx.bfloat16],
        )[0]
        mx.eval(ref, ctrl)
        diff = mx.abs(ref.astype(mx.float32) - ctrl.astype(mx.float32))
        max_diff = float(mx.max(diff).item())

        iters = 32 if n_bytes < 16 * 1024 * 1024 else 8
        t_mlx_b1 = time_fn(lambda: mx.matmul(x_bf16, w_bf16.T), warmup=4, reps=7, iters_per_rep=iters)
        t_ctrl_u4_b1 = time_fn(
            lambda: gemv_u4(
                inputs=[w_u16, x_u16, n_arr, k_arr],
                grid=(grid_x, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, n)],
                output_dtypes=[mx.bfloat16],
            )[0],
            warmup=4,
            reps=7,
            iters_per_rep=iters,
        )
        t_ctrl_u2_b1 = time_fn(
            lambda: gemv_u2(
                inputs=[w_u16, x_u16, n_arr, k_arr],
                grid=(grid_x, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, n)],
                output_dtypes=[mx.bfloat16],
            )[0],
            warmup=4,
            reps=7,
            iters_per_rep=iters,
        )

        # Prompt processing GEMM baselines (stock MLX only in Step 1)
        gemm_mlx = {}
        for bs in (32, 128, 512):
            if n == 151936 and bs == 512:
                continue
            xb = mx.random.normal((bs, k), key=mx.random.key(7)).astype(mx.bfloat16)
            mx.eval(xb)
            g_iters = 8 if n_bytes < 16 * 1024 * 1024 else 3
            gemm_mlx[str(bs)] = time_fn(lambda xb=xb: mx.matmul(xb, w_bf16.T), warmup=2, reps=5, iters_per_rep=g_iters)["median_ms"]
            del xb

        bw_mlx = (n_bytes / (t_mlx_b1["median_ms"] / 1000.0)) / 1e9
        bw_u4 = (n_bytes / (t_ctrl_u4_b1["median_ms"] / 1000.0)) / 1e9
        row = {
            "label": label,
            "shape": [n, k],
            "weight_bytes": n_bytes,
            "weight_mib": n_bytes / (1024**2),
            "max_abs_diff_ctrl_vs_mlx": max_diff,
            "gemv_b1_mlx": t_mlx_b1,
            "gemv_b1_mlx_GBps": bw_mlx,
            "gemv_b1_ctrl_u4": t_ctrl_u4_b1,
            "gemv_b1_ctrl_u4_GBps": bw_u4,
            "gemv_b1_ctrl_u2_ms": t_ctrl_u2_b1["median_ms"],
            "budget_97pct_ms": t_mlx_b1["median_ms"] / 0.97,
            "bw_ceiling_ms": {
                "10.6b": t_mlx_b1["median_ms"] * (10.6 / 16.0),
                "11.0b": t_mlx_b1["median_ms"] * (11.0 / 16.0),
                "11.3b": t_mlx_b1["median_ms"] * (11.3 / 16.0),
                "12.0b": t_mlx_b1["median_ms"] * (12.0 / 16.0),
            },
            "gemm_mlx_ms": gemm_mlx,
        }
        results.append(row)
        print(
            f"  {label:24s} ({row['weight_mib']:6.2f} MiB) "
            f"MLX={t_mlx_b1['median_ms']:.4f}ms ({bw_mlx:6.1f} GB/s) "
            f"CtrlU4={t_ctrl_u4_b1['median_ms']:.4f}ms ({bw_u4:6.1f} GB/s) "
            f"max_diff={max_diff:.5f}  "
            f"GEMM[32/128/512]={gemm_mlx}"
        )
        del w_bf16, w_u16

    # Cold-cache ring-buffer benchmark: 16 distinct 4096x4096 real-tiled matrices = 512 MiB!
    print("\n=== Cold-Cache Ring Buffer (512 MiB = 16 x 4096x4096, exceeding SLC) ===")
    n, k = 4096, 4096
    ring_n = 16
    ring_w = []
    for i in range(ring_n):
        need = n * k
        off = (i * 262144) % src.size
        rolled = np.roll(src, -off)
        reps = (need + rolled.size - 1) // rolled.size
        arr = np.tile(rolled, reps)[:need].reshape(n, k).copy()
        w = mx.array(arr).view(mx.bfloat16)
        mx.eval(w)
        ring_w.append(w)
    ring_u16 = [w.view(mx.uint16) for w in ring_w]
    x_bf16 = (mx.random.normal((1, k), key=mx.random.key(99)) * 0.1).astype(mx.bfloat16)
    x_u16 = x_bf16.view(mx.uint16)
    mx.eval(x_bf16)
    n_arr = mx.array([n], dtype=mx.uint32)
    k_arr = mx.array([k], dtype=mx.uint32)
    grid_x = ((n + 7) // 8) * 256
    ring_bytes = ring_n * n * k * 2

    def run_ring_mlx():
        acc = x_bf16[:, :n]
        outs = []
        for w in ring_w:
            outs.append(mx.matmul(x_bf16, w.T))
        return outs

    def run_ring_u4():
        outs = []
        for wu in ring_u16:
            outs.append(
                gemv_u4(
                    inputs=[wu, x_u16, n_arr, k_arr],
                    grid=(grid_x, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(1, n)],
                    output_dtypes=[mx.bfloat16],
                )[0]
            )
        return outs

    t_ring_mlx = time_fn(run_ring_mlx, warmup=2, reps=7, iters_per_rep=1)
    t_ring_u4 = time_fn(run_ring_u4, warmup=2, reps=7, iters_per_rep=1)
    ring_bw_mlx = (ring_bytes / (t_ring_mlx["median_ms"] / 1000.0)) / 1e9
    ring_bw_u4 = (ring_bytes / (t_ring_u4["median_ms"] / 1000.0)) / 1e9
    print(f"  Ring 512 MiB MLX:    {t_ring_mlx['median_ms']:.4f} ms ({ring_bw_mlx:.2f} GB/s)")
    print(f"  Ring 512 MiB CtrlU4: {t_ring_u4['median_ms']:.4f} ms ({ring_bw_u4:.2f} GB/s)")

    # Ring buffer of real Qwen 24 layers (all gate+up+down+q+k+v+o = 168 projections, ~700 MB? Wait 0.5B total is 988MB minus 272MB embed = 716MB!)
    print("\n=== Cold-Cache Real Qwen 2.5 0.5B All 24-Layer Linear Projections Ring ===")
    with QWEN_PATH.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_offset = 8 + header_len
        q_keys = [
            k_name for k_name in sorted(header)
            if k_name.endswith(".weight") and "layers." in k_name and "layernorm" not in k_name
        ]
        q_weights = []
        q_bytes = 0
        for k_name in q_keys:
            info = header[k_name]
            start, end = info["data_offsets"]
            f.seek(data_offset + start)
            arr = np.frombuffer(f.read(end - start), dtype=np.uint16).reshape(info["shape"]).copy()
            q_weights.append((k_name, arr.shape[0], arr.shape[1], mx.array(arr).view(mx.bfloat16)))
            q_bytes += end - start
    mx.eval(*[w for _, _, _, w in q_weights])
    xs_by_k = {
        896: (mx.random.normal((1, 896), key=mx.random.key(1)) * 0.1).astype(mx.bfloat16),
        4864: (mx.random.normal((1, 4864), key=mx.random.key(2)) * 0.1).astype(mx.bfloat16),
    }
    mx.eval(*xs_by_k.values())
    nk_cache = {}
    for _, nq, kq, _ in q_weights:
        if (nq, kq) not in nk_cache:
            nk_cache[(nq, kq)] = (
                mx.array([nq], dtype=mx.uint32),
                mx.array([kq], dtype=mx.uint32),
                ((nq + 7) // 8) * 256,
            )

    def run_qwen_linear_mlx():
        return [mx.matmul(xs_by_k[kq], w.T) for _, _, kq, w in q_weights]

    def run_qwen_linear_u4():
        outs = []
        for _, nq, kq, w in q_weights:
            na, ka, gx = nk_cache[(nq, kq)]
            outs.append(
                gemv_u4(
                    inputs=[w.view(mx.uint16), xs_by_k[kq].view(mx.uint16), na, ka],
                    grid=(gx, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(1, nq)],
                    output_dtypes=[mx.bfloat16],
                )[0]
            )
        return outs

    t_qwen_mlx = time_fn(run_qwen_linear_mlx, warmup=2, reps=7, iters_per_rep=1)
    t_qwen_u4 = time_fn(run_qwen_linear_u4, warmup=2, reps=7, iters_per_rep=1)
    qwen_bw_mlx = (q_bytes / (t_qwen_mlx["median_ms"] / 1000.0)) / 1e9
    qwen_bw_u4 = (q_bytes / (t_qwen_u4["median_ms"] / 1000.0)) / 1e9
    print(f"  Qwen 24L ({len(q_weights)} mats, {q_bytes/1024**2:.1f} MiB) MLX:    {t_qwen_mlx['median_ms']:.4f} ms ({qwen_bw_mlx:.2f} GB/s)")
    print(f"  Qwen 24L ({len(q_weights)} mats, {q_bytes/1024**2:.1f} MiB) CtrlU4: {t_qwen_u4['median_ms']:.4f} ms ({qwen_bw_u4:.2f} GB/s)")

    return {
        "compile_ms_ctrl_u4": compile_ms,
        "shapes": results,
        "ring_512mib_4096x4096": {
            "bytes": ring_bytes,
            "n_mats": ring_n,
            "mlx": t_ring_mlx,
            "mlx_GBps": ring_bw_mlx,
            "ctrl_u4": t_ring_u4,
            "ctrl_u4_GBps": ring_bw_u4,
        },
        "qwen_24l_all_linears": {
            "bytes": q_bytes,
            "n_mats": len(q_weights),
            "mlx": t_qwen_mlx,
            "mlx_GBps": qwen_bw_mlx,
            "ctrl_u4": t_qwen_u4,
            "ctrl_u4_GBps": qwen_bw_u4,
        },
    }


def main():
    print("Device info:", mx.device_info())
    print("=== M5 Max Stream-Read Bandwidth Curve (uint4 128-bit) ===")
    bw_curve = make_stream_read_bw_curve()
    shape_data = bench_shapes()
    out = {
        "device_info": mx.device_info(),
        "mlx_version": mx.__version__,
        "stream_read_curve": bw_curve,
        **shape_data,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
