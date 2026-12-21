"""Step 3c: Test zero-LUT REX-RICE(k=1) (~10.79-11.0 b/w, -31.5 to -32.6%!) with hardware ctz(~qbuf).

Double-sided geometric (Laplace) exponent distribution in BF16 weights -> zigzag(exp - mode) ->
Rice(k=1): fixed 1-bit remainder plane `r` + lane-interleaved unary quotient `q` (`q = ctz(~qbuf)`).
`q == 7` escapes inline with raw 8-bit exponent (zero separate escape CSR arrays!).
Uses 16 lanes/row (2 rows/SG) or 32 lanes/row (1 row/SG), with MODE_RAW fallback on incompressible inputs.
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from rex_core import pack_sm, unpack_sm_exp_u16

QWEN_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target/holdout-v4-data/hf_qwen25_05b.safetensors")
OUT_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/metal/step3_rex_rice.json")


def best_rice_mode(exp: np.ndarray) -> int:
    """Pick integer center `mode` minimizing total Rice(k=1) bits with escape at q>=7."""
    cnts = np.bincount(exp.reshape(-1), minlength=256).astype(np.int64)
    active = np.flatnonzero(cnts > 0)
    if active.size == 0:
        return 0
    best_m = int(active[np.argmax(cnts[active])])
    best_cost = 1 << 62
    lo = max(0, int(active.min()) - 1)
    hi = min(255, int(active.max()) + 1)
    # Only search near mode +/- 8 for speed (exact optimal is always adjacent to median/mode)
    for m in range(max(lo, best_m - 6), min(hi, best_m + 6) + 1):
        d = active - m
        zz = np.where(d >= 0, 2 * d, -2 * d - 1)
        q = zz >> 1
        # Cost in bits: 1(r) + (q+1 if q<7 else 7+8=15)
        bits = np.where(q < 7, q + 2, 16)
        cost = int(np.sum(cnts[active] * bits))
        if cost < best_cost:
            best_cost = cost
            best_m = m
    return best_m


def encode_rex_rice(raw_u16: np.ndarray, lanes: int = 16, q_cap: int = 7) -> dict:
    """Encode 2D BF16 uint16 matrix using REX-RICE(k=1) with `lanes` interleaved streams per row."""
    n, k = raw_u16.shape
    assert k % lanes == 0
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    mode = best_rice_mode(exp)
    d = exp.astype(np.int16) - mode
    zz = np.where(d >= 0, 2 * d, -2 * d - 1).astype(np.uint16)
    q = (zz >> 1).astype(np.uint8)
    r = (zz & 1).astype(np.uint8)

    steps = k // lanes
    # Fixed 1-bit remainder plane `r` packed into uint32 per (row, lane) or uint16/uint32 strip
    # Reshape to (n, steps, lanes) -> transpose to (n, lanes, steps) for 1-stream-per-lane!
    r_tr = r.reshape(n, steps, lanes).transpose(0, 2, 1).reshape(n * lanes, steps)
    r_words_per_lane = (steps + 31) // 32
    r_u32 = np.zeros((n * lanes, r_words_per_lane), dtype=np.uint32)
    for w in range(r_words_per_lane):
        sl = r_tr[:, w * 32 : (w + 1) * 32].astype(np.uint32)
        sh = np.arange(sl.shape[1], dtype=np.uint32)
        r_u32[:, w] = np.sum(sl << sh, axis=1, dtype=np.uint32)
    # Transpose back so 32/16 lanes read r_u32 coalesced per 32-step chunk: (n, r_words_per_lane, lanes)
    r_coal = r_u32.reshape(n, lanes, r_words_per_lane).transpose(0, 2, 1).copy()

    # Unary q + inline 8-bit raw exp escape when q >= q_cap
    q_tr = q.reshape(n, steps, lanes).transpose(0, 2, 1).reshape(n * lanes, steps)
    e_tr = exp.reshape(n, steps, lanes).transpose(0, 2, 1).reshape(n * lanes, steps)
    is_esc = q_tr >= q_cap
    sym_len = np.where(is_esc, q_cap + 8, q_tr + 1).astype(np.uint32)
    # LSB-first: `q` ones (bits 0..q-1) then a `0` stop bit (at bit q).
    # For escape (`q >= q_cap`): `q_cap` ones (bits 0..q_cap-1) + raw 8-bit exp (bits q_cap..q_cap+7)!
    sym_val = np.where(
        is_esc,
        ((1 << q_cap) - 1) | (e_tr.astype(np.uint32) << q_cap),
        ((1 << np.minimum(q_tr, q_cap)) - 1),
    ).astype(np.uint32)

    n_streams = n * lanes
    bit_pos = np.zeros((n_streams, steps), dtype=np.uint32)
    bit_pos[:, 1:] = np.cumsum(sym_len[:, :-1], axis=1)
    total_bits = sym_len.sum(axis=1)
    n_words = (total_bits + 31) // 32
    offsets = np.zeros(n_streams, dtype=np.uint32)
    offsets[1:] = np.cumsum(n_words[:-1], dtype=np.uint32)
    tot_w = int(n_words.sum())
    words = np.zeros(tot_w + 1, dtype=np.uint32)  # +1 zero guard word

    wi = (offsets[:, None] + (bit_pos >> 5)).reshape(-1)
    bi = (bit_pos & 31).reshape(-1)
    sv = sym_val.reshape(-1)
    sl_f = sym_len.reshape(-1)
    np.bitwise_or.at(words, wi, (sv << bi).astype(np.uint32))
    spill = (bi + sl_f) > 32
    if spill.any():
        np.bitwise_or.at(words, wi[spill] + 1, (sv[spill] >> (32 - bi[spill])).astype(np.uint32))

    # Row base + compact uint8 relative word offset per lane (check max rel <= 255!)
    row_base = offsets.reshape(n, lanes)[:, 0].copy()
    rel = offsets.reshape(n, lanes) - row_base[:, None]
    if rel.max() <= 255:
        lane_rel = rel.astype(np.uint8)
    else:
        lane_rel = rel.astype(np.uint16)

    # Also test exact byte-interleaved uint16/uint32? Store row-major sm!
    total_bytes = sm.nbytes + r_coal.nbytes + words.nbytes + row_base.nbytes + lane_rel.nbytes + 2
    if total_bytes >= raw_u16.nbytes:
        return {"name": "rex_rice(RAW)", "mode": 0, "n": n, "k": k, "total_bytes": raw_u16.nbytes, "arrays": {"raw_u16": mx.array(raw_u16.copy())}}
    return {
        "name": f"rex_rice_L{lanes}",
        "mode": 1,
        "lanes": lanes,
        "n": n,
        "k": k,
        "exp_mode": mode,
        "q_cap": q_cap,
        "esc_rate": float(is_esc.mean()),
        "rel_is_u8": lane_rel.dtype == np.uint8,
        "total_bytes": total_bytes,
        "arrays": {
            "sm": mx.array(sm),
            "r_coal": mx.array(r_coal),
            "words": mx.array(words),
            "row_base": mx.array(row_base),
            "lane_rel": mx.array(lane_rel),
            "mode_arr": mx.array([mode], dtype=mx.uint32),
        },
    }


def decode_rex_rice_cpu(enc: dict) -> np.ndarray:
    if enc["mode"] == 0:
        return np.array(enc["arrays"]["raw_u16"], dtype=np.uint16)
    n, k, lanes, q_cap = enc["n"], enc["k"], enc["lanes"], enc["q_cap"]
    mode = enc["exp_mode"]
    sm = np.array(enc["arrays"]["sm"], dtype=np.uint8)
    r_coal = np.array(enc["arrays"]["r_coal"], dtype=np.uint32)
    words = np.array(enc["arrays"]["words"], dtype=np.uint32)
    row_base = np.array(enc["arrays"]["row_base"], dtype=np.uint32)
    lane_rel = np.array(enc["arrays"]["lane_rel"])
    steps = k // lanes
    exp = np.empty((n, steps, lanes), dtype=np.uint8)
    esc_mask = (1 << q_cap) - 1
    for row in range(n):
        rb = int(row_base[row])
        for lane in range(lanes):
            wp = rb + int(lane_rel[row, lane])
            buf = int(words[wp])
            avail = 32
            wp += 1
            for s in range(steps):
                if avail < 16 and wp < words.size:
                    buf |= int(words[wp]) << avail
                    avail += 32
                    wp += 1
                inv = (~buf) & 0xFFFFFFFF
                # Trailing zeros of ~buf = count of leading 1-bits from LSB!
                q = (inv & -inv).bit_length() - 1 if inv else 32
                if q >= q_cap:
                    e = (buf >> q_cap) & 0xFF
                    buf >>= (q_cap + 8)
                    avail -= (q_cap + 8)
                else:
                    buf >>= (q + 1)
                    avail -= (q + 1)
                    rw = int(r_coal[row, s >> 5, lane])
                    rv = (rw >> (s & 31)) & 1
                    zz = (q << 1) | rv
                    delta = -((zz + 1) >> 1) if (zz & 1) else (zz >> 1)
                    e = mode + delta
                exp[row, s, lane] = e
    return unpack_sm_exp_u16(sm, exp.reshape(n, k))


def build_rice_kernels():
    header = """
        inline float unpack_sm_exp_f32(uint sm, uint e) {
            return as_type<float>(((sm & 0x80u) << 24) | (e << 23) | ((sm & 0x7Fu) << 16));
        }
    """
    # 32 lanes/row, 8 rows/TG, uint8 lane_rel (when K <= ~8192)
    rice_32 = mx.fast.metal_kernel(
        name="rex_rice_L32",
        input_names=["sm", "r_coal", "words", "row_base", "lane_rel", "mode_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            constexpr uint Q_CAP = 7u;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint steps = k_val >> 5;
            uint r_words = (steps + 31u) >> 5;
            int mode = (int)mode_arr[0];
            uint wp = row_base[row] + (uint)lane_rel[row * 32u + lane];
            const device uchar* sm_row = sm + (size_t)row * k_val;
            const device uint* r_row = r_coal + (size_t)row * r_words * 32u;
            const device bfloat* x_bf = (const device bfloat*)x_u16;

            ulong buf = (ulong)words[wp++];
            int avail = 32;
            uint rw = 0u;
            float acc = 0.0f;
            for (uint s = 0; s < steps; s++) {
                if ((s & 31u) == 0u) rw = r_row[(s >> 5) * 32u + lane];
                if (avail < 16) {
                    buf |= ((ulong)words[wp++]) << avail;
                    avail += 32;
                }
                uint q = ctz(~((uint)buf));
                uint e;
                if (q >= Q_CAP) {
                    e = ((uint)(buf >> Q_CAP)) & 0xFFu;
                    buf >>= (Q_CAP + 8u);
                    avail -= (int)(Q_CAP + 8u);
                } else {
                    buf >>= (q + 1u);
                    avail -= (int)(q + 1u);
                    uint rv = (rw >> (s & 31u)) & 1u;
                    uint zz = (q << 1) | rv;
                    int delta = (zz & 1u) ? -((int)((zz + 1u) >> 1)) : (int)(zz >> 1);
                    e = (uint)(mode + delta);
                }
                uint col = (s << 5) + lane;
                acc = fma(unpack_sm_exp_f32((uint)sm_row[col], e), (float)x_bf[col], acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # 16 lanes/row (2 rows/SG, 16 rows/TG) -> better for K=896!
    rice_16 = mx.fast.metal_kernel(
        name="rex_rice_L16",
        input_names=["sm", "r_coal", "words", "row_base", "lane_rel", "mode_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_SG = 2;
            constexpr uint SGS_PER_TG = 8;
            constexpr uint ROWS_PER_TG = ROWS_PER_SG * SGS_PER_TG; // 16 rows/TG
            constexpr uint Q_CAP = 7u;
            uint simd_lane = thread_index_in_simdgroup;
            uint sub_row = simd_lane >> 4;
            uint lane = simd_lane & 15u;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id * ROWS_PER_SG + sub_row;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint steps = k_val >> 4;
            uint r_words = (steps + 31u) >> 5;
            int mode = (int)mode_arr[0];
            uint wp = row_base[row] + (uint)lane_rel[row * 16u + lane];
            const device uchar* sm_row = sm + (size_t)row * k_val;
            const device uint* r_row = r_coal + (size_t)row * r_words * 16u;
            const device bfloat* x_bf = (const device bfloat*)x_u16;

            ulong buf = (ulong)words[wp++];
            int avail = 32;
            uint rw = 0u;
            float acc = 0.0f;
            for (uint s = 0; s < steps; s++) {
                if ((s & 31u) == 0u) rw = r_row[(s >> 5) * 16u + lane];
                if (avail < 16) {
                    buf |= ((ulong)words[wp++]) << avail;
                    avail += 32;
                }
                uint q = ctz(~((uint)buf));
                uint e;
                if (q >= Q_CAP) {
                    e = ((uint)(buf >> Q_CAP)) & 0xFFu;
                    buf >>= (Q_CAP + 8u);
                    avail -= (int)(Q_CAP + 8u);
                } else {
                    buf >>= (q + 1u);
                    avail -= (int)(q + 1u);
                    uint rv = (rw >> (s & 31u)) & 1u;
                    uint zz = (q << 1) | rv;
                    int delta = (zz & 1u) ? -((int)((zz + 1u) >> 1)) : (int)(zz >> 1);
                    e = (uint)(mode + delta);
                }
                uint col = (s << 4) + lane;
                acc = fma(unpack_sm_exp_f32((uint)sm_row[col], e), (float)x_bf[col], acc);
            }
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )
    return {"L32": rice_32, "L16": rice_16}


def main():
    kerns = build_rice_kernels()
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

    gate = next(r for k, r in raws if "layers.0.mlp.gate_proj" in k)
    # Roundtrip check with edge BF16 values!
    edge = gate[:512, :512].copy()
    edge[0, :16] = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x0001, 0x8001, 0x007F, 0x807F, 0x7FC0, 0xFFC0, 0x7F81, 0xFFBF, 0x7FFF, 0xFFFF, 0x3F80, 0xBF80], dtype=np.uint16)
    for l in (32, 16):
        e_chk = encode_rex_rice(edge, lanes=l)
        d_chk = decode_rex_rice_cpu(e_chk)
        assert np.array_equal(edge, d_chk), f"L{l} roundtrip failed!"
        print(f"Roundtrip BIT-EXACT rex_rice_L{l}: {e_chk['total_bytes']*8/edge.size:.3f} b/w esc={e_chk.get('esc_rate', 0.0)*100:.3f}%")

    # 1. 512 MiB Ring (16 x 4096x4096 real Qwen tiles)
    src = gate.reshape(-1)
    n, k, ring_n = 4096, 4096, 16
    ring_raws = [np.tile(np.roll(src, -((i * 262144) % src.size)), (n * k + src.size - 1) // src.size)[: n * k].reshape(n, k).copy() for i in range(ring_n)]
    w_bf = [mx.array(r).view(mx.bfloat16) for r in ring_raws]
    mx.eval(*w_bf)
    x_bf = (mx.random.normal((1, k), key=mx.random.key(99)) * 0.1).astype(mx.bfloat16)
    x_u = x_bf.view(mx.uint16)
    mx.eval(x_bf)
    na, ka = mx.array([n], dtype=mx.uint32), mx.array([k], dtype=mx.uint32)
    ref0 = mx.matmul(x_bf, w_bf[0].T)
    mx.eval(ref0)
    orig_b = ring_n * n * k * 2

    def tf(fn):
        for _ in range(3): mx.eval(fn())
        mx.synchronize()
        ts = []
        for _ in range(11):
            t0 = time.perf_counter(); mx.eval(fn()); mx.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts))

    t_mlx = tf(lambda: [mx.matmul(x_bf, w.T) for w in w_bf])
    print(f"\n=== 512 MiB RING (16 x [4096,4096]) ===\n  MLX BF16     : {t_mlx:.4f} ms ({orig_b/t_mlx/1e6:.1f} GB/s)  16.00 b/w")
    out = {"ring_512mib": {"mlx_ms": t_mlx}}
    for l, rpt in [(32, 8), (16, 16)]:
        encs = [encode_rex_rice(r, lanes=l) for r in ring_raws]
        for e in encs: mx.eval(*e["arrays"].values())
        tb = sum(e["total_bytes"] for e in encs)
        bw = tb * 8.0 / (ring_n * n * k)
        gx = ((n + rpt - 1) // rpt) * 256
        fn = lambda encs=encs, l=l, gx=gx: [
            kerns[f"L{l}"](inputs=[e["arrays"]["sm"], e["arrays"]["r_coal"], e["arrays"]["words"], e["arrays"]["row_base"], e["arrays"]["lane_rel"], e["arrays"]["mode_arr"], x_u, na, ka], grid=(gx, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0]
            for e in encs
        ]
        c0 = fn()[0]; mx.eval(c0)
        d = float(np.max(np.abs(np.array(c0.astype(mx.float32)) - np.array(ref0.astype(mx.float32)))))
        bm = int(np.sum(np.array(c0.view(mx.uint16)) != np.array(ref0.view(mx.uint16))))
        tm = tf(fn)
        print(f"  rex_rice_L{l:2d} : {tm:.4f} ms (orig={orig_b/tm/1e6:.1f}, comp={tb/tm/1e6:.1f} GB/s)  {bw:.3f} b/w (-{(1-bw/16)*100:.2f}%)  {t_mlx/tm:.3f}x MLX  diff={d:.5f}({bm}b)")
        out["ring_512mib"][f"L{l}"] = {"ms": tm, "bw": bw, "vs_mlx": t_mlx / tm, "diff": d, "bits": bm}
        del encs

    # 2. Full Qwen2.5-0.5B ALL 169 2D mats (987.9 MB)
    q_raws = [r for _, r in raws]
    qw = [mx.array(r).view(mx.bfloat16) for r in q_raws]
    mx.eval(*qw)
    xs = {896: (mx.random.normal((1, 896), key=mx.random.key(1)) * 0.1).astype(mx.bfloat16), 4864: (mx.random.normal((1, 4864), key=mx.random.key(2)) * 0.1).astype(mx.bfloat16)}
    xs_u = {kk: vv.view(mx.uint16) for kk, vv in xs.items()}
    mx.eval(*xs.values())
    nk = {r.shape: (mx.array([r.shape[0]], dtype=mx.uint32), mx.array([r.shape[1]], dtype=mx.uint32)) for r in q_raws}
    q_orig = sum(r.nbytes for r in q_raws)
    q_elems = sum(r.size for r in q_raws)
    t_q_mlx = tf(lambda: [mx.matmul(xs[w.shape[1]], w.T) for w in qw])
    print(f"\n=== FULL Qwen2.5-0.5B ALL 169 2D Mats ({q_orig/1e6:.1f} MB) ===\n  MLX BF16     : {t_q_mlx:.4f} ms ({q_orig/t_q_mlx/1e6:.1f} GB/s)")
    out["qwen_169"] = {"mlx_ms": t_q_mlx}
    for l, rpt in [(32, 8), (16, 16)]:
        encs = [encode_rex_rice(r, lanes=l) for r in q_raws]
        for e in encs: mx.eval(*e["arrays"].values())
        tb = sum(e["total_bytes"] for e in encs)
        bw = tb * 8.0 / q_elems
        tm = tf(lambda encs=encs, l=l, rpt=rpt: [
            kerns[f"L{l}"](inputs=[e["arrays"]["sm"], e["arrays"]["r_coal"], e["arrays"]["words"], e["arrays"]["row_base"], e["arrays"]["lane_rel"], e["arrays"]["mode_arr"], xs_u[e["k"]], nk[(e["n"], e["k"])][0], nk[(e["n"], e["k"])][1]], grid=(((e["n"] + rpt - 1) // rpt) * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, e["n"])], output_dtypes=[mx.bfloat16])[0]
            for e in encs
        ])
        print(f"  rex_rice_L{l:2d} : {tm:.4f} ms (orig={q_orig/tm/1e6:.1f}, comp={tb/tm/1e6:.1f} GB/s)  {bw:.3f} b/w (-{(1-bw/16)*100:.2f}%)  {t_q_mlx/tm:.3f}x MLX  size={tb/1e6:.1f} MB")
        out["qwen_169"][f"L{l}"] = {"ms": tm, "bw": bw, "bytes": tb, "vs_mlx": t_q_mlx / tm}

    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
