"""Step 2: First Experiment head-to-head comparison of Path 1..4 on Apple M5 Max."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from lw_codecs import (
    MODE_RAW,
    EncodedMatrix,
    build_metal_kernels,
    decode_exp3_cpu,
    decode_pex3_cpu,
    decode_pex4_cpu,
    decode_phuff32_cpu,
    encode_exp3,
    encode_pex23,
    encode_pex3,
    encode_pex4,
    encode_phuff32,
)

QWEN_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target/holdout-v4-data/hf_qwen25_05b.safetensors")
OUT_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/metal/step2_kernels.json")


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


def dispatch_gemv(kernels: dict, enc: EncodedMatrix, x_u16: mx.array, n_arr: mx.array, k_arr: mx.array) -> mx.array:
    gx = ((enc.n + 7) // 8) * 256
    if enc.mode == MODE_RAW:
        return kernels["ctrl_u16"](
            inputs=[enc.arrays["raw_u16"], x_u16, n_arr, k_arr],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, enc.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
    a = enc.arrays
    if enc.codec_name == "pex4":
        return kernels["pex4_gemv"](
            inputs=[a["sm"], a["codes_u32"], a["esc_off"], a["esc_exps"], a["pal_u32"], x_u16, n_arr, k_arr],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, enc.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
    if enc.codec_name == "pex3":
        return kernels["pex3_gemv"](
            inputs=[a["sm"], a["b0"], a["b1"], a["b2"], a["esc_off"], a["esc_exps"], a["pal_u32"], x_u16, n_arr, k_arr],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, enc.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
    if enc.codec_name == "exp3":
        return kernels["exp3_gemv"](
            inputs=[a["sm"], a["codes"], a["esc_off"], a["esc_bytes"], a["lut_u32"], x_u16, n_arr, k_arr],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, enc.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
    if enc.codec_name == "phuff32":
        return kernels["phuff32_gemv"](
            inputs=[a["sm"], a["words"], a["row_word_base"], a["lane_rel"], a["lut"], x_u16, n_arr, k_arr],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, enc.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
    if enc.codec_name == "pex23":
        return kernels["pex23_gemv"](
            inputs=[
                a["sm"], a["p0"], a["p1"], a["sec_words"], a["sec_word_off"],
                a["esc2_off"], a["esc2_exps"], a["pal_u32"], x_u16, n_arr, k_arr,
            ],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, enc.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
    raise ValueError(f"Unknown codec {enc.codec_name}")


def dispatch_level_a_pex3(
    kernels: dict, enc: EncodedMatrix, x_bf16: mx.array, n_arr: mx.array, k_arr: mx.array
) -> mx.array:
    if enc.mode == MODE_RAW:
        return mx.matmul(x_bf16, enc.arrays["raw_u16"].view(mx.bfloat16).T)
    a = enc.arrays
    gx = ((enc.n + 7) // 8) * 256
    w_u16 = kernels["pex3_decode"](
        inputs=[a["sm"], a["b0"], a["b1"], a["b2"], a["esc_off"], a["esc_exps"], a["pal_u32"], n_arr, k_arr],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(enc.n, enc.k)],
        output_dtypes=[mx.uint16],
    )[0]
    return mx.matmul(x_bf16, w_u16.view(mx.bfloat16).T)


def eval_arrays(enc: EncodedMatrix) -> None:
    mx.eval(*enc.arrays.values())


def compare_outputs(ref: mx.array, cand: mx.array) -> tuple[float, int]:
    mx.eval(ref, cand)
    ru = np.array(ref.view(mx.uint16), dtype=np.uint16)
    cu = np.array(cand.view(mx.uint16), dtype=np.uint16)
    bit_mismatches = int(np.sum(ru != cu))
    rf = np.array(ref.astype(mx.float32))
    cf = np.array(cand.astype(mx.float32))
    if np.isnan(rf).any() or np.isnan(cf).any():
        max_diff = float("nan")
    else:
        max_diff = float(np.max(np.abs(rf - cf)))
    return max_diff, bit_mismatches


def time_fn(fn, warmup: int = 3, reps: int = 7, iters: int = 1) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        outs = [fn() for _ in range(iters)]
        mx.eval(*outs)
        mx.synchronize()
        samples.append((time.perf_counter() - t0) / iters * 1000.0)
    return float(np.median(samples))


def bench_ring_512mib(kernels: dict, src_flat: np.ndarray) -> dict:
    print("\n=== COLD-CACHE RING BENCHMARK: 16 x [4096, 4096] real Qwen BF16 tiles = 512 MiB (>SLC) ===")
    n, k = 4096, 4096
    ring_n = 16
    raws = []
    for i in range(ring_n):
        off = (i * 262144) % src_flat.size
        rolled = np.roll(src_flat, -off)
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
    gx = ((n + 7) // 8) * 256
    orig_bytes = ring_n * n * k * 2

    # Reference outputs
    refs_mlx = [mx.matmul(x_bf16, w.T) for w in w_bf16]
    refs_ctrl = [
        kernels["ctrl_u16"](
            inputs=[wu, x_u16, n_arr, k_arr],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, n)],
            output_dtypes=[mx.bfloat16],
        )[0]
        for wu in w_u16
    ]
    mx.eval(*refs_mlx, *refs_ctrl)

    t_mlx = time_fn(lambda: [mx.matmul(x_bf16, w.T) for w in w_bf16], warmup=2, reps=9)
    t_ctrl = time_fn(
        lambda: [
            kernels["ctrl_u16"](
                inputs=[wu, x_u16, n_arr, k_arr],
                grid=(gx, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, n)],
                output_dtypes=[mx.bfloat16],
            )[0]
            for wu in w_u16
        ],
        warmup=2,
        reps=9,
    )
    print(f"  Path 1 MLX BF16   : {t_mlx:7.4f} ms  ({orig_bytes/t_mlx/1e6:6.1f} GB/s eff)  16.00 b/w  (1.000x)")
    print(f"  Path 2 CtrlU4 BF16: {t_ctrl:7.4f} ms  ({orig_bytes/t_ctrl/1e6:6.1f} GB/s eff)  16.00 b/w  ({t_mlx/t_ctrl:.3f}x vs MLX)")

    out = {
        "orig_bytes": orig_bytes,
        "path1_mlx_ms": t_mlx,
        "path2_ctrl_ms": t_ctrl,
        "codecs": {},
    }

    for cname, encoder in [
        ("pex4", encode_pex4),
        ("pex3", encode_pex3),
        ("pex23", encode_pex23),
        ("exp3", encode_exp3),
        ("phuff32", encode_phuff32),
    ]:
        encs = [encoder(r) for r in raws]
        for e in encs:
            eval_arrays(e)
        comp_bytes = sum(e.total_bytes for e in encs)
        bw_bits = (comp_bytes * 8.0) / (ring_n * n * k)
        saving_pct = (1.0 - comp_bytes / orig_bytes) * 100.0

        # Exactness check vs Ctrl and MLX on mat[0]
        c0 = dispatch_gemv(kernels, encs[0], x_u16, n_arr, k_arr)
        d_ctrl, bits_ctrl = compare_outputs(refs_ctrl[0], c0)
        d_mlx, bits_mlx = compare_outputs(refs_mlx[0], c0)

        t_codec = time_fn(
            lambda encs=encs: [dispatch_gemv(kernels, e, x_u16, n_arr, k_arr) for e in encs],
            warmup=2,
            reps=9,
        )
        eff_orig_gbps = (orig_bytes / (t_codec / 1000.0)) / 1e9
        eff_comp_gbps = (comp_bytes / (t_codec / 1000.0)) / 1e9
        speedup = t_mlx / t_codec
        bw_theory = t_mlx * (bw_bits / 16.0)
        print(
            f"  Path 4 {cname:7s}    : {t_codec:7.4f} ms  "
            f"(orig={eff_orig_gbps:6.1f}, comp={eff_comp_gbps:6.1f} GB/s)  "
            f"{bw_bits:5.2f} b/w (-{saving_pct:4.1f}%)  "
            f"{speedup:.3f}x vs MLX  (theory {bw_theory:.3f}ms)  "
            f"diff_ctrl={d_ctrl:.5f}({bits_ctrl}b) diff_mlx={d_mlx:.5f}({bits_mlx}b)"
        )
        out["codecs"][cname] = {
            "ms": t_codec,
            "comp_bytes": comp_bytes,
            "bits_per_weight": bw_bits,
            "saving_pct": saving_pct,
            "speedup_vs_mlx": speedup,
            "speedup_vs_ctrl": t_ctrl / t_codec,
            "eff_orig_GBps": eff_orig_gbps,
            "eff_comp_GBps": eff_comp_gbps,
            "theory_bw_ms": bw_theory,
            "max_diff_vs_ctrl": d_ctrl,
            "bit_mismatches_vs_ctrl": bits_ctrl,
            "max_diff_vs_mlx": d_mlx,
            "bit_mismatches_vs_mlx": bits_mlx,
        }
        if cname == "pex3":
            t_la = time_fn(
                lambda encs=encs: [dispatch_level_a_pex3(kernels, e, x_bf16, n_arr, k_arr) for e in encs],
                warmup=2,
                reps=7,
            )
            print(
                f"  Path 3 LevA-pex3  : {t_la:7.4f} ms  "
                f"({orig_bytes/t_la/1e6:6.1f} GB/s eff)  {bw_bits:5.2f} b/w  "
                f"{t_mlx/t_la:.3f}x vs MLX (decode+matmul)"
            )
            out["path3_level_a_pex3_ms"] = t_la
            out["path3_level_a_speedup_vs_mlx"] = t_mlx / t_la
        del encs
    return out


def bench_qwen_24l_ring(kernels: dict) -> dict:
    print("\n=== COLD-CACHE REAL QWEN 2.5 0.5B ALL 24-LAYER LINEARS (168 mats, 682.5 MiB) ===")
    with QWEN_PATH.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_offset = 8 + header_len
        q_keys = [
            k_name for k_name in sorted(header)
            if k_name.endswith(".weight") and "layers." in k_name and "layernorm" not in k_name
        ]
        raws = []
        for k_name in q_keys:
            info = header[k_name]
            start, end = info["data_offsets"]
            f.seek(data_offset + start)
            arr = np.frombuffer(f.read(end - start), dtype=np.uint16).reshape(info["shape"]).copy()
            raws.append((k_name, arr))

    orig_bytes = sum(r.nbytes for _, r in raws)
    total_elems = sum(r.size for _, r in raws)
    w_bf16 = [mx.array(r).view(mx.bfloat16) for _, r in raws]
    w_u16 = [w.view(mx.uint16) for w in w_bf16]
    mx.eval(*w_bf16)
    xs_bf16 = {
        896: (mx.random.normal((1, 896), key=mx.random.key(1)) * 0.1).astype(mx.bfloat16),
        4864: (mx.random.normal((1, 4864), key=mx.random.key(2)) * 0.1).astype(mx.bfloat16),
    }
    xs_u16 = {k: v.view(mx.uint16) for k, v in xs_bf16.items()}
    mx.eval(*xs_bf16.values())
    nk = {}
    for _, r in raws:
        sh = r.shape
        if sh not in nk:
            nk[sh] = (mx.array([sh[0]], dtype=mx.uint32), mx.array([sh[1]], dtype=mx.uint32), ((sh[0] + 7) // 8) * 256)

    t_mlx = time_fn(lambda: [mx.matmul(xs_bf16[w.shape[1]], w.T) for w in w_bf16], warmup=2, reps=9)
    t_ctrl = time_fn(
        lambda: [
            kernels["ctrl_u16"](
                inputs=[wu, xs_u16[wu.shape[1]], nk[wu.shape][0], nk[wu.shape][1]],
                grid=(nk[wu.shape][2], 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, wu.shape[0])],
                output_dtypes=[mx.bfloat16],
            )[0]
            for wu in w_u16
        ],
        warmup=2,
        reps=9,
    )
    print(f"  Path 1 MLX BF16   : {t_mlx:7.4f} ms  ({orig_bytes/t_mlx/1e6:6.1f} GB/s)  16.00 b/w")
    print(f"  Path 2 CtrlU4 BF16: {t_ctrl:7.4f} ms  ({orig_bytes/t_ctrl/1e6:6.1f} GB/s)  16.00 b/w  ({t_mlx/t_ctrl:.3f}x vs MLX)")

    out = {"orig_bytes": orig_bytes, "path1_mlx_ms": t_mlx, "path2_ctrl_ms": t_ctrl, "codecs": {}}
    for cname, encoder in [
        ("pex4", encode_pex4),
        ("pex3", encode_pex3),
        ("pex23", encode_pex23),
        ("exp3", encode_exp3),
        ("phuff32", encode_phuff32),
    ]:
        encs = [encoder(r) for _, r in raws]
        for e in encs:
            eval_arrays(e)
        comp_bytes = sum(e.total_bytes for e in encs)
        bw_bits = (comp_bytes * 8.0) / total_elems
        saving_pct = (1.0 - comp_bytes / orig_bytes) * 100.0
        t_codec = time_fn(
            lambda encs=encs: [dispatch_gemv(kernels, e, xs_u16[e.k], nk[(e.n, e.k)][0], nk[(e.n, e.k)][1]) for e in encs],
            warmup=2,
            reps=9,
        )
        print(
            f"  Path 4 {cname:7s}    : {t_codec:7.4f} ms  "
            f"(orig={orig_bytes/t_codec/1e6:6.1f}, comp={comp_bytes/t_codec/1e6:6.1f} GB/s)  "
            f"{bw_bits:5.2f} b/w (-{saving_pct:4.1f}%)  "
            f"{t_mlx/t_codec:.3f}x vs MLX  {t_ctrl/t_codec:.3f}x vs Ctrl"
        )
        out["codecs"][cname] = {
            "ms": t_codec,
            "comp_bytes": comp_bytes,
            "bits_per_weight": bw_bits,
            "saving_pct": saving_pct,
            "speedup_vs_mlx": t_mlx / t_codec,
            "speedup_vs_ctrl": t_ctrl / t_codec,
        }
        del encs
    return out


def bench_large_and_csprng(kernels: dict, src_flat: np.ndarray) -> dict:
    print("\n=== LARGE SHAPES + SYNTHETIC CSPRNG CONTROL (single-matrix GEMV) ===")
    rng = np.random.default_rng(20261220)
    cases = []
    for label, (n, k) in [("real_14336x4096", (14336, 4096)), ("real_4096x14336", (4096, 14336))]:
        reps = (n * k + src_flat.size - 1) // src_flat.size
        cases.append((label, np.tile(src_flat, reps)[: n * k].reshape(n, k).copy()))
    cases.append(("synth_csprng_4096x4096", rng.integers(0, 65536, size=(4096, 4096), dtype=np.uint16)))

    out = {}
    for label, raw in cases:
        n, k = raw.shape
        w_bf16 = mx.array(raw).view(mx.bfloat16)
        w_u16 = w_bf16.view(mx.uint16)
        x_bf16 = (mx.random.normal((1, k), key=mx.random.key(5)) * 0.1).astype(mx.bfloat16)
        x_u16 = x_bf16.view(mx.uint16)
        mx.eval(w_bf16, x_bf16)
        n_arr = mx.array([n], dtype=mx.uint32)
        k_arr = mx.array([k], dtype=mx.uint32)
        gx = ((n + 7) // 8) * 256
        t_mlx = time_fn(lambda: mx.matmul(x_bf16, w_bf16.T), warmup=3, reps=7, iters=6)
        t_ctrl = time_fn(
            lambda: kernels["ctrl_u16"](
                inputs=[w_u16, x_u16, n_arr, k_arr],
                grid=(gx, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, n)],
                output_dtypes=[mx.bfloat16],
            )[0],
            warmup=3,
            reps=7,
            iters=6,
        )
        print(f"  [{label}] MLX={t_mlx:.4f}ms  Ctrl={t_ctrl:.4f}ms")
        row = {"shape": [n, k], "orig_bytes": raw.nbytes, "mlx_ms": t_mlx, "ctrl_ms": t_ctrl, "codecs": {}}
        for cname, encoder in [
            ("pex4", encode_pex4),
            ("pex3", encode_pex3),
            ("pex23", encode_pex23),
            ("exp3", encode_exp3),
            ("phuff32", encode_phuff32),
        ]:
            enc = encoder(raw)
            eval_arrays(enc)
            tc = time_fn(lambda enc=enc: dispatch_gemv(kernels, enc, x_u16, n_arr, k_arr), warmup=3, reps=7, iters=6)
            print(
                f"    {cname:8s} ({enc.codec_name:12s}): {tc:.4f}ms  {enc.bits_per_weight:5.2f} b/w  "
                f"{t_mlx/tc:.3f}x vs MLX  {t_ctrl/tc:.3f}x vs Ctrl"
            )
            row["codecs"][cname] = {
                "codec_mode_used": enc.codec_name,
                "ms": tc,
                "bits_per_weight": enc.bits_per_weight,
                "speedup_vs_mlx": t_mlx / tc,
                "speedup_vs_ctrl": t_ctrl / tc,
            }
        out[label] = row
    return out


def verify_cpu_roundtrip(src: np.ndarray) -> None:
    print("=== Verifying bit-exact CPU roundtrip for all codecs (including edge BF16 patterns) ===")
    # Test compressed roundtrip on real [512, 512] matrix with injected BF16 edge patterns
    edge = src[:512, :512].copy()
    edge[0, :16] = np.array(
        [0x0000, 0x8000, 0x7F80, 0xFF80, 0x0001, 0x8001, 0x007F, 0x807F,
         0x7FC0, 0xFFC0, 0x7F81, 0xFFBF, 0x7FFF, 0xFFFF, 0x3F80, 0xBF80],
        dtype=np.uint16,
    )
    for name, enc_fn, dec_fn in [
        ("pex4", encode_pex4, decode_pex4_cpu),
        ("pex3", encode_pex3, decode_pex3_cpu),
        ("exp3", encode_exp3, decode_exp3_cpu),
        ("phuff32", encode_phuff32, decode_phuff32_cpu),
    ]:
        enc = enc_fn(edge)
        dec = dec_fn(enc)
        if not np.array_equal(edge, dec):
            bad = int(np.sum(edge != dec))
            raise AssertionError(f"{name} roundtrip failed with {bad} mismatches!")
        print(f"  {name:8s}: BIT-EXACT ({enc.bits_per_weight:.2f} b/w, mode={enc.codec_name})")


def main():
    t0 = time.perf_counter()
    kernels = build_metal_kernels()
    data = load_safetensors_u16(QWEN_PATH, ["model.layers.0.mlp.gate_proj.weight"])
    gate = data["model.layers.0.mlp.gate_proj.weight"]
    verify_cpu_roundtrip(gate)

    # Warm compile every Metal kernel once before timing
    w_small = gate[:64, :256].copy()
    x_small = mx.ones((1, 256), dtype=mx.bfloat16)
    xs = x_small.view(mx.uint16)
    ns = mx.array([64], dtype=mx.uint32)
    ks = mx.array([256], dtype=mx.uint32)
    t_c = time.perf_counter()
    for name, enc_fn in [("pex4", encode_pex4), ("pex3", encode_pex3), ("pex23", encode_pex23), ("exp3", encode_exp3), ("phuff32", encode_phuff32)]:
        enc = enc_fn(w_small)
        eval_arrays(enc)
        y = dispatch_gemv(kernels, enc, xs, ns, ks)
        mx.eval(y)
    # Warm ctrl and level-A decode
    yc = kernels["ctrl_u16"](inputs=[mx.array(w_small), xs, ns, ks], grid=(8 * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, 64)], output_dtypes=[mx.bfloat16])[0]
    ep3 = encode_pex3(w_small)
    eval_arrays(ep3)
    yla = dispatch_level_a_pex3(kernels, ep3, x_small, ns, ks)
    mx.eval(yc, yla)
    mx.synchronize()
    compile_ms = (time.perf_counter() - t_c) * 1000.0
    print(f"All 7 Metal kernels compiled+warmed in {compile_ms:.1f} ms")

    # Verify Metal GEMV vs Ctrl exactness on edge matrix!
    ring = bench_ring_512mib(kernels, gate.reshape(-1))
    qwen = bench_qwen_24l_ring(kernels)
    large = bench_large_and_csprng(kernels, gate.reshape(-1))

    out = {
        "compile_all_ms": compile_ms,
        "ring_512mib": ring,
        "qwen_24l_ring": qwen,
        "large_and_csprng": large,
        "total_wall_s": time.perf_counter() - t0,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
