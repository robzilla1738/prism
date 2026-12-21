#!/usr/bin/env python3
"""Cold-isolated 1.38 GB ring microbench comparing:
  1. mlx_bf16 (16.0 b/w baseline)
  2. sm4_rnd_e2 (DYAD4+8: 4.25 b/w draft, 1B flat t8 exact, 0x7779b4980uL)
  3. int5_fixed8 (INT5_rnd_e3: 5.25 b/w draft, 1B flat t8 exact, ZERO prefix scan!)
  4. int5_var_tail (INT5_rnd_e3: 5.25 b/w draft, 4/6/7/8b chunk-aligned var tail)

Runs each arm in a fresh subprocess (2.0s cooldown, reps=32) over a 10-layer
Qwen2.5-7B MLP ring (~1.36 GB BF16, exceeds SLC!) with live IOReport GPU Energy
+ GPUPH P-states, and verifies 0 bit diffs vs seq M=1 MLX BF16.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

EXEC_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXEC_DIR.parents[3]
QWEN7B_DIR = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct"
sys.path.insert(0, str(EXEC_DIR))

from diagnose_energy_prefill import GpuTelemetry  # noqa: E402
from dyad_core import _DYAD_HDR, encode_dyad48  # noqa: E402

# Exact monotonic SM5 (INT5 half-up, E=max-3, mag=0..15) offsets relative to base=(E_b-1)<<7
SM5_REL_LO = [0, 0, 192, 288, 352, 400, 432, 464, 496, 520, 536, 552, 568, 584, 600, 616]
SM5_LENS   = [255, 192, 96, 64, 48, 32, 32, 32, 24, 16, 16, 16, 16, 16, 16, 24]
SM5_BLEN   = [8, 8, 7, 7, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 5]


def _verify_sm5():
    base = 126 << 7
    lo, hi = [-1] * 16, [-1] * 16
    for bf in range(base, 131 << 7):
        val = float(np.uint32(bf << 16).view(np.float32))
        q = int(min(max(np.floor(val + 0.5), 0.0), 15.0))
        if q >= 1:
            r = bf - base
            if lo[q] == -1: lo[q] = r
            hi[q] = r
    lens = [hi[q] - lo[q] + 1 for q in range(1, 16)]
    for q in range(1, 16):
        SM5_REL_LO[q] = lo[q]
        SM5_LENS[q] = lens[q - 1]
        SM5_BLEN[q] = int(np.ceil(np.log2(max(lens[q - 1], 2))))


_verify_sm5()
SM5_REL_NP = np.array(SM5_REL_LO, dtype=np.int32)
SM5_LEN_NP = np.array(SM5_LENS, dtype=np.int32)
SM5_BLEN_NP = np.array(SM5_BLEN, dtype=np.int32)


def encode_int5(raw_u16: np.ndarray, var_tail: bool) -> dict:
    n, k = raw_u16.shape
    ng, ch = k // 32, k // 128
    u = raw_u16.reshape(n, ng, 32)
    sgn = (u >> 15) & 1
    mag_u16 = (u & 0x7FFF).astype(np.int32)
    exp = ((u >> 7) & 0xFF).astype(np.int32)
    e_b = np.clip(np.max(exp, axis=2, keepdims=True) - 3, 4, 249).astype(np.int32)
    sc = np.ldexp(np.ones(1, dtype=np.float64), e_b - 127).astype(np.float32)
    wf = (u.astype(np.uint32) << 16).view(np.float32)
    qmag = np.clip(np.floor(np.abs(wf) / sc + 0.5), 0, 15).astype(np.int32)
    base = (e_b - 1) << 7
    b_nz = mag_u16 - (base + SM5_REL_NP[qmag])
    nz_ok = (qmag >= 1) & (b_nz >= 0) & (b_nz < SM5_LEN_NP[qmag])
    b_z = (base - 1) - mag_u16
    z_ok = (qmag == 0) & (b_z >= 0) & (b_z <= 254)
    esc_mask = ~(nz_ok | z_ok)
    b_code = np.where(z_ok, b_z, np.where(nz_ok, b_nz, 255)).astype(np.uint32)

    q5 = ((sgn << 4) | qmag).reshape(n, ch, 32, 4).astype(np.uint32)
    lo4 = ((q5[...,0]&0xF) | ((q5[...,1]&0xF)<<4) | ((q5[...,2]&0xF)<<8) | ((q5[...,3]&0xF)<<12)).astype(np.uint16)
    hi1 = (((q5[...,0]>>4)&1) | (((q5[...,1]>>4)&1)<<1) | (((q5[...,2]>>4)&1)<<2) | (((q5[...,3]>>4)&1)<<3)).astype(np.uint8)
    hi_p = (hi1[..., 0::2] | (hi1[..., 1::2] << 4)).astype(np.uint8)  # 16 B/ch = 4 u32/ch
    s1 = np.concatenate([
        np.frombuffer(lo4.tobytes(), dtype=np.uint32).reshape(n, ch, 16),
        np.frombuffer(hi_p.tobytes(), dtype=np.uint32).reshape(n, ch, 4),
        np.frombuffer(e_b.reshape(n, ch, 4).astype(np.uint8).tobytes(), dtype=np.uint32).reshape(n, ch, 1),
    ], axis=2).copy()  # 21 u32/ch = 84 B/128w = 5.250 b/w!

    esc_flat = esc_mask.reshape(n, k)
    esc_off = np.zeros(n + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_flat.sum(axis=1), dtype=np.uint32)
    esc_cnt = int(esc_off[-1])
    esc_u16 = raw_u16[esc_flat].astype(np.uint16).copy() if esc_cnt > 0 else np.zeros(64, dtype=np.uint16)

    out = {"s1": mx.array(s1), "esc_off": mx.array(esc_off), "esc_u16": mx.array(esc_u16), "n": n, "k": k, "esc_cnt": esc_cnt, "s1_bytes": s1.nbytes}
    if not var_tail:
        # Flat byte-aligned 1B tail (uint32 per lane per 128w chunk -> 100% coalesced, ZERO prefix scan!)
        t8 = np.frombuffer(b_code.astype(np.uint8).tobytes(), dtype=np.uint32).reshape(n, ch, 32).copy()
        out["t8"] = mx.array(t8)
        out["total_bytes"] = s1.nbytes + t8.nbytes + esc_off.nbytes + esc_u16.nbytes
    else:
        q_c = qmag.reshape(n * ch, 128)
        b_c = b_code.reshape(n * ch, 128)
        bits_c = SM5_BLEN_NP[q_c]
        bit_pos = np.zeros((n * ch, 128), dtype=np.int32)
        np.cumsum(bits_c[:, :-1], axis=1, out=bit_pos[:, 1:])
        cb = ((bit_pos[:, -1] + bits_c[:, -1] + 7) // 8).astype(np.int32).reshape(n, ch)
        row_rel = np.zeros((n, ch), dtype=np.uint16)
        row_rel[:, 1:] = np.cumsum(cb[:, :-1], axis=1, dtype=np.uint32).astype(np.uint16)
        row_tail_off = np.zeros(n + 1, dtype=np.uint32)
        row_tail_off[1:] = np.cumsum(cb.sum(axis=1, dtype=np.uint32), dtype=np.uint32)
        tail_buf = np.zeros(int(row_tail_off[-1]) + 8, dtype=np.uint8)
        base_bi = (np.repeat(row_tail_off[:-1], ch) + row_rel.reshape(-1).astype(np.uint32))[:, None] + (bit_pos >> 3)
        sh = bit_pos & 7
        lo_b = ((b_c << sh) & 0xFF).astype(np.uint8)
        hi_b = ((b_c >> (8 - sh)) & 0xFF).astype(np.uint8)
        step = max(1, 32768 // ch)
        for r0 in range(0, n, step):
            r1 = min(n, r0 + step); c0, c1 = r0 * ch, r1 * ch
            ai = base_bi[c0:c1].reshape(-1)
            np.bitwise_or.at(tail_buf, ai, lo_b[c0:c1].reshape(-1))
            nz = hi_b[c0:c1].reshape(-1) != 0
            if np.any(nz): np.bitwise_or.at(tail_buf, ai[nz] + 1, hi_b[c0:c1].reshape(-1)[nz])
        out["tail"] = mx.array(tail_buf)
        out["row_rel"] = mx.array(row_rel)
        out["row_tail_off"] = mx.array(row_tail_off)
        out["total_bytes"] = s1.nbytes + tail_buf.nbytes + row_rel.nbytes + row_tail_off.nbytes + esc_off.nbytes + esc_u16.nbytes
    mx.eval(*[v for v in out.values() if isinstance(v, mx.array)])
    return out


_SM5_HDR = _DYAD_HDR + f"""
constant short SM5_REL[16] = {{{",".join(str(x) for x in SM5_REL_LO)}}};
constant uchar SM5_BLEN[16] = {{{",".join(str(x) for x in SM5_BLEN)}}};
inline float sm5_exact_one(uint q5, uint b, uint base) {{
    uint s = (q5 >> 4) << 15;
    uint mag = q5 & 15u;
    uint m_u16 = (mag == 0u) ? ((base - 1u) - b) : (uint)((int)base + (int)SM5_REL[mag] + (int)b);
    return (float)as_type<bfloat>((ushort)(s | m_u16));
}}
"""


def make_sm5_draft(mv: int):
    accs = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
    loads = "\n".join(f"""{{
        float4 fx = unpack_bf16x4_hw(xp[{m}u * k4 + (ch << 5) + lane]);
        acc{m} = fma(w0, fx.x, acc{m}); acc{m} = fma(w1, fx.y, acc{m});
        acc{m} = fma(w2, fx.z, acc{m}); acc{m} = fma(w3, fx.w, acc{m});
    }}""" for m in range(mv))
    outs = "\n".join(f"float sum_{m} = simd_sum_ordered(acc{m}); if (lane == 0u) out[{m}u * n_val + row] = (bfloat)sum_{m};" for m in range(mv))
    return mx.fast.metal_kernel(
        name=f"sm5_draft_m{mv}",
        input_names=["s1", "x_u16", "N", "K"], output_names=["out"], header=_SM5_HDR,
        source=f"""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0]; if (row >= n_val) return;
            uint chunks = k_val >> 7; uint k4 = k_val >> 2;
            const device uint* base_s1 = s1 + (size_t)row * chunks * 21u;
            const device uint2* xp = (const device uint2*)x_u16;
            uint e_lane = lane >> 3;
            {accs}
            for (uint ch = 0; ch < chunks; ch++) {{
                const device uint* cp = base_s1 + ch * 21u;
                ushort lo = ((const device ushort*)cp)[lane];
                uchar hb = ((const device uchar*)(cp + 16u))[lane >> 1];
                uchar h = (lane & 1u) ? (hb >> 4) : (hb & 0xFu);
                uchar eb = ((const device uchar*)(cp + 20u))[e_lane];
                uint sb = (uint)eb << 23;
                uint q0 = (uint)(lo & 0xFu) | (((uint)h & 1u) << 4);
                uint q1 = (uint)((lo >> 4) & 0xFu) | ((((uint)h >> 1) & 1u) << 4);
                uint q2 = (uint)((lo >> 8) & 0xFu) | ((((uint)h >> 2) & 1u) << 4);
                uint q3 = (uint)((lo >> 12) & 0xFu) | ((((uint)h >> 3) & 1u) << 4);
                float w0 = as_type<float>(sb | ((q0 & 16u) << 27)) * (float)(q0 & 15u);
                float w1 = as_type<float>(sb | ((q1 & 16u) << 27)) * (float)(q1 & 15u);
                float w2 = as_type<float>(sb | ((q2 & 16u) << 27)) * (float)(q2 & 15u);
                float w3 = as_type<float>(sb | ((q3 & 16u) << 27)) * (float)(q3 & 15u);
                {loads}
            }}
            {outs}
        """, ensure_row_contiguous=True,
    )


def make_sm5_fixed8_verify(mv: int):
    accs = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
    loads = "\n".join(f"""{{
        float4 fx = unpack_bf16x4_hw(xp[{m}u * k4 + (ch << 5) + lane]);
        acc{m} = fma(w0, fx.x, acc{m}); acc{m} = fma(w1, fx.y, acc{m});
        acc{m} = fma(w2, fx.z, acc{m}); acc{m} = fma(w3, fx.w, acc{m});
    }}""" for m in range(mv))
    outs = "\n".join(f"float sum_{m} = simd_sum_ordered(acc{m}); if (lane == 0u) out[{m}u * n_val + row] = (bfloat)sum_{m};" for m in range(mv))
    return mx.fast.metal_kernel(
        name=f"sm5_f8_verify_m{mv}",
        input_names=["s1", "t8", "esc_off", "esc_u16", "x_u16", "N", "K"], output_names=["out"], header=_SM5_HDR,
        source=f"""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0]; if (row >= n_val) return;
            uint chunks = k_val >> 7; uint k4 = k_val >> 2;
            const device uint* base_s1 = s1 + (size_t)row * chunks * 21u;
            const device uint* tp = t8 + (size_t)row * chunks * 32u + lane;
            const device uint2* xp = (const device uint2*)x_u16;
            uint esc_cur = esc_off[row]; uint e_lane = lane >> 3;
            {accs}
            for (uint ch = 0; ch < chunks; ch++) {{
                const device uint* cp = base_s1 + ch * 21u;
                ushort lo = ((const device ushort*)cp)[lane];
                uchar hb = ((const device uchar*)(cp + 16u))[lane >> 1];
                uchar h = (lane & 1u) ? (hb >> 4) : (hb & 0xFu);
                uchar eb = ((const device uchar*)(cp + 20u))[e_lane];
                uint base = ((uint)eb - 1u) << 7;
                uint tv = tp[ch * 32u];
                uint q0 = (uint)(lo & 0xFu) | (((uint)h & 1u) << 4);
                uint q1 = (uint)((lo >> 4) & 0xFu) | ((((uint)h >> 1) & 1u) << 4);
                uint q2 = (uint)((lo >> 8) & 0xFu) | ((((uint)h >> 2) & 1u) << 4);
                uint q3 = (uint)((lo >> 12) & 0xFu) | ((((uint)h >> 3) & 1u) << 4);
                uint b0 = tv & 0xFFu, b1 = (tv >> 8) & 0xFFu, b2 = (tv >> 16) & 0xFFu, b3 = (tv >> 24) & 0xFFu;
                float w0, w1, w2, w3;
                if (!simd_any(swar_has_ff(tv) != 0u)) {{
                    w0 = sm5_exact_one(q0, b0, base); w1 = sm5_exact_one(q1, b1, base);
                    w2 = sm5_exact_one(q2, b2, base); w3 = sm5_exact_one(q3, b3, base);
                }} else {{
                    uint e0 = (b0==255u), e1 = (b1==255u), e2 = (b2==255u), e3 = (b3==255u);
                    uint mc = e0+e1+e2+e3;
                    uint idx = esc_cur + simd_prefix_exclusive_sum(mc);
                    uint tot = simd_sum(mc);
                    w0 = e0 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm5_exact_one(q0, b0, base);
                    w1 = e1 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm5_exact_one(q1, b1, base);
                    w2 = e2 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm5_exact_one(q2, b2, base);
                    w3 = e3 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm5_exact_one(q3, b3, base);
                    esc_cur += tot;
                }}
                {loads}
            }}
            {outs}
        """, ensure_row_contiguous=True,
    )


def make_sm5_var_verify(mv: int):
    accs = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
    loads = "\n".join(f"""{{
        float4 fx = unpack_bf16x4_hw(xp[{m}u * k4 + (ch << 5) + lane]);
        acc{m} = fma(w0, fx.x, acc{m}); acc{m} = fma(w1, fx.y, acc{m});
        acc{m} = fma(w2, fx.z, acc{m}); acc{m} = fma(w3, fx.w, acc{m});
    }}""" for m in range(mv))
    outs = "\n".join(f"float sum_{m} = simd_sum_ordered(acc{m}); if (lane == 0u) out[{m}u * n_val + row] = (bfloat)sum_{m};" for m in range(mv))
    return mx.fast.metal_kernel(
        name=f"sm5_var_verify_m{mv}",
        input_names=["s1", "tail", "row_rel", "row_tail_off", "esc_off", "esc_u16", "x_u16", "N", "K"],
        output_names=["out"], header=_SM5_HDR,
        source=f"""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0]; if (row >= n_val) return;
            uint chunks = k_val >> 7; uint k4 = k_val >> 2;
            const device uint* base_s1 = s1 + (size_t)row * chunks * 21u;
            const device uchar* rt = tail + row_tail_off[row];
            const device ushort* rr = row_rel + (size_t)row * chunks;
            const device uint2* xp = (const device uint2*)x_u16;
            uint esc_cur = esc_off[row]; uint e_lane = lane >> 3;
            {accs}
            for (uint ch = 0; ch < chunks; ch++) {{
                const device uint* cp = base_s1 + ch * 21u;
                ushort lo = ((const device ushort*)cp)[lane];
                uchar hb = ((const device uchar*)(cp + 16u))[lane >> 1];
                uchar h = (lane & 1u) ? (hb >> 4) : (hb & 0xFu);
                uchar eb = ((const device uchar*)(cp + 20u))[e_lane];
                uint base = ((uint)eb - 1u) << 7;
                uint q0 = (uint)(lo & 0xFu) | (((uint)h & 1u) << 4);
                uint q1 = (uint)((lo >> 4) & 0xFu) | ((((uint)h >> 1) & 1u) << 4);
                uint q2 = (uint)((lo >> 8) & 0xFu) | ((((uint)h >> 2) & 1u) << 4);
                uint q3 = (uint)((lo >> 12) & 0xFu) | ((((uint)h >> 3) & 1u) << 4);
                uint l0 = SM5_BLEN[q0 & 15u], l1 = SM5_BLEN[q1 & 15u], l2 = SM5_BLEN[q2 & 15u], l3 = SM5_BLEN[q3 & 15u];
                uint nb = l0 + l1 + l2 + l3;
                uint bit_off = simd_prefix_exclusive_sum(nb);
                uint wbits = read_bits_u32(rt + rr[ch], bit_off, nb);
                uint b0 = wbits & ((1u << l0) - 1u); wbits >>= l0;
                uint b1 = wbits & ((1u << l1) - 1u); wbits >>= l1;
                uint b2 = wbits & ((1u << l2) - 1u); wbits >>= l2;
                uint b3 = wbits & ((1u << l3) - 1u);
                uint e0 = ((q0&15u)==0u && b0==255u), e1 = ((q1&15u)==0u && b1==255u);
                uint e2 = ((q2&15u)==0u && b2==255u), e3 = ((q3&15u)==0u && b3==255u);
                uint mc = e0+e1+e2+e3;
                float w0, w1, w2, w3;
                if (!simd_any(mc != 0u)) {{
                    w0 = sm5_exact_one(q0, b0, base); w1 = sm5_exact_one(q1, b1, base);
                    w2 = sm5_exact_one(q2, b2, base); w3 = sm5_exact_one(q3, b3, base);
                }} else {{
                    uint idx = esc_cur + simd_prefix_exclusive_sum(mc);
                    uint tot = simd_sum(mc);
                    w0 = e0 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm5_exact_one(q0, b0, base);
                    w1 = e1 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm5_exact_one(q1, b1, base);
                    w2 = e2 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm5_exact_one(q2, b2, base);
                    w3 = e3 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm5_exact_one(q3, b3, base);
                    esc_cur += tot;
                }}
                {loads}
            }}
            {outs}
        """, ensure_row_contiguous=True,
    )


def run_arm(arm: str, reps: int = 32):
    # Load 10 gate_proj matrices from shards 1 & 2 -> 1.36 GB BF16 (exceeds M5 Max SLC!)
    sd = mx.load(str(QWEN7B_DIR / "model-00001-of-00004.safetensors"))
    mats = []
    for li in range(7):
        for role in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
            kname = f"model.layers.{li}.{role}"
            if kname in sd and len(mats) < 10:
                w = sd[kname]; mx.eval(w); mats.append(w)
    del sd; gc.collect()
    n, k = mats[0].shape
    x6 = (mx.random.normal((6, k), key=mx.random.key(42)) * 0.25).astype(mx.bfloat16); mx.eval(x6)
    ref0 = mx.concatenate([mx.matmul(x6[i:i+1], mats[0].T) for i in range(6)], axis=0); mx.eval(ref0)
    na, ka = mx.array([n], dtype=mx.uint32), mx.array([k], dtype=mx.uint32); mx.eval(na, ka)
    gx = ((n + 7) // 8) * 256
    orig_tot = sum(w.nbytes for w in mats)

    diffs = 0
    if arm == "mlx_bf16":
        read_bytes = orig_tot
        def step():
            return [mx.matmul(x6[:1], w.T) for w in mats]
    elif arm in ("dyad4_draft", "dyad4_verify"):
        from dyad_core import DyadRunner
        runner = DyadRunner(track_bytes=False)
        enc = [encode_dyad48(np.array(w.view(mx.uint16), dtype=np.uint16), shift=2) for w in mats]
        for e in enc: mx.eval(*e.arrays.values())
        read_bytes = sum(e.s1_bytes if "draft" in arm else e.resident_bytes for e in enc)
        if arm == "dyad4_verify":
            yv = runner.verify_linear(x6, enc[0]); mx.eval(yv)
            diffs = int(mx.sum(yv.view(mx.uint16) != ref0.view(mx.uint16)).item())
            def step(): return [runner.verify_linear(x6, e) for e in enc]
        else:
            def step(): return [runner.draft_linear(x6[:1], e) for e in enc]
        del mats
    elif arm in ("int5_draft", "int5_f8_verify", "int5_var_verify"):
        vt = (arm == "int5_var_verify")
        enc = [encode_int5(np.array(w.view(mx.uint16), dtype=np.uint16), var_tail=vt) for w in mats]
        read_bytes = sum(e["s1_bytes"] if "draft" in arm else e["total_bytes"] for e in enc)
        if arm == "int5_draft":
            kd = make_sm5_draft(1)
            def step(): return [kd(inputs=[e["s1"], x6[:1].view(mx.uint16), na, ka], grid=(gx,1,1), threadgroup=(256,1,1), output_shapes=[(1,n)], output_dtypes=[mx.bfloat16])[0] for e in enc]
        elif arm == "int5_f8_verify":
            kv = make_sm5_fixed8_verify(6)
            yv = kv(inputs=[enc[0]["s1"], enc[0]["t8"], enc[0]["esc_off"], enc[0]["esc_u16"], x6.view(mx.uint16), na, ka], grid=(gx,1,1), threadgroup=(256,1,1), output_shapes=[(6,n)], output_dtypes=[mx.bfloat16])[0]
            mx.eval(yv); diffs = int(mx.sum(yv.view(mx.uint16) != ref0.view(mx.uint16)).item())
            def step(): return [kv(inputs=[e["s1"], e["t8"], e["esc_off"], e["esc_u16"], x6.view(mx.uint16), na, ka], grid=(gx,1,1), threadgroup=(256,1,1), output_shapes=[(6,n)], output_dtypes=[mx.bfloat16])[0] for e in enc]
        else:
            kv = make_sm5_var_verify(6)
            yv = kv(inputs=[enc[0]["s1"], enc[0]["tail"], enc[0]["row_rel"], enc[0]["row_tail_off"], enc[0]["esc_off"], enc[0]["esc_u16"], x6.view(mx.uint16), na, ka], grid=(gx,1,1), threadgroup=(256,1,1), output_shapes=[(6,n)], output_dtypes=[mx.bfloat16])[0]
            mx.eval(yv); diffs = int(mx.sum(yv.view(mx.uint16) != ref0.view(mx.uint16)).item())
            def step(): return [kv(inputs=[e["s1"], e["tail"], e["row_rel"], e["row_tail_off"], e["esc_off"], e["esc_u16"], x6.view(mx.uint16), na, ka], grid=(gx,1,1), threadgroup=(256,1,1), output_shapes=[(6,n)], output_dtypes=[mx.bfloat16])[0] for e in enc]
        del mats
    else:
        raise ValueError(arm)

    gc.collect(); mx.clear_cache()
    mx.eval(*step()); mx.synchronize()
    tel = GpuTelemetry()
    s0 = tel.snap(); t0 = time.perf_counter()
    for _ in range(reps):
        mx.eval(*step())
    mx.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / reps
    met = tel.delta(s0, tel.snap())
    rec = {
        "arm": arm, "n_mats": len(enc) if arm != "mlx_bf16" else len(mats),
        "bpw": round(read_bytes * 16.0 / orig_tot, 3),
        "read_mb": round(read_bytes / 1e6, 1),
        "ms": round(ms, 3),
        "gbs": round((read_bytes / 1e9) / (ms / 1e3), 1),
        "gpu_w": round(met["gpu_w"], 2),
        "gpu_mj": round(met["gpu_j"] / reps * 1000.0, 2),
        "dur_ms": round(met.get("dt_s", 0.0) * 1000.0, 1),
        "p13_pct": round(met.get("pstate_active", {}).get("P13", 0.0), 1),
        "p_top": sorted(met.get("pstate_active", {}).items(), key=lambda kv: -kv[1])[:3],
        "bit_diffs": diffs,
    }
    print(json.dumps(rec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="")
    ap.add_argument("--reps", type=int, default=32)
    ap.add_argument("--out", default=str(EXEC_DIR / "dyad_vs_int5_results.json"))
    args = ap.parse_args()
    if args.arm:
        run_arm(args.arm, args.reps); return
    arms = ["mlx_bf16", "dyad4_draft", "dyad4_verify", "int5_draft", "int5_f8_verify", "int5_var_verify"]
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    rows = []
    for i, a in enumerate(arms):
        if i > 0: time.sleep(2.0)
        txt = subprocess.check_output([sys.executable, __file__, "--arm", a, "--reps", str(args.reps)], env=env, text=True).strip().splitlines()[-1]
        r = json.loads(txt); rows.append(r)
        print(f"  {r['arm']:16s} | {r['bpw']:6.3f} b/w | {r['ms']:6.3f} ms ({r['gbs']:5.1f} GB/s) | {r['gpu_w']:6.2f}W {r['gpu_mj']:6.2f} mJ | P13={r['p13_pct']:4.1f}% {r['p_top']} | diffs={r['bit_diffs']}")
    Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
