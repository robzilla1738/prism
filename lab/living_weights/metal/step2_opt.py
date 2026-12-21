"""Step 2b: Optimized register-clean Level-B Metal kernels (REX-4, REX-3-BP32, REX-3-SPARSE, PHUFF32-8b).

Key hypotheses tested vs Step 2 v1:
1. Eliminate local stack arrays (e[16], pal_reg[idx]) that spill to thread-private memory.
2. Exploit contiguous top-7 / top-15 exponent ranges (456/456 real BF16 mats for top-7,
   454/456 for top-15 across Qwen2.5-0.5B, SmolLM2-135M, Granite-Embed-125M) -> `e = base + code`.
3. Eliminate per-iteration simd_prefix_exclusive_sum barriers in REX-4 & REX-3-SPARSE via
   per-row sparse post-loop fixup (0.026% escapes in REX-4 = 0.008 b/w!).
4. Check interleaved warp-chunk layout (1 DRAM stream) vs separate planes (2-4 streams).
5. Check whether M5 Max DRAM controller hits higher BW on real BF16 vs CSPRNG uint32 (512 MiB).
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

QWEN_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target/holdout-v4-data/hf_qwen25_05b.safetensors")
OUT_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/metal/step2_opt.json")


def load_safetensors_u16(path: Path, names: list[str] | None = None) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_offset = 8 + header_len
        keys = names if names is not None else [
            k for k in sorted(header)
            if k.endswith(".weight") and "layers." in k and "layernorm" not in k
        ]
        out: dict[str, np.ndarray] = {}
        for name in keys:
            info = header[name]
            start, end = info["data_offsets"]
            f.seek(data_offset + start)
            out[name] = np.frombuffer(f.read(end - start), dtype=np.uint16).reshape(info["shape"]).copy()
        return out


def best_contig_base(exp: np.ndarray, width: int) -> int:
    cnts = np.bincount(exp.reshape(-1), minlength=256)
    cs = np.concatenate([[0], np.cumsum(cnts)])
    sums = cs[width:] - cs[:-width]
    return int(np.argmax(sums))


def pack_sm(raw_u16: np.ndarray) -> np.ndarray:
    return (((raw_u16 >> 8) & 0x80) | (raw_u16 & 0x7F)).astype(np.uint8)


def encode_rex4(raw_u16: np.ndarray) -> dict:
    """Contiguous top-15 [base..base+14] 4-bit nibbles + uint8 sm + post-loop sparse (col<<8 | exp) escapes."""
    n, k = raw_u16.shape
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    base = best_contig_base(exp, 15)
    diff = exp.astype(np.int16) - base
    in_rng = (diff >= 0) & (diff < 15)
    codes = np.where(in_rng, diff, 15).astype(np.uint8)
    c8 = codes.reshape(n, k // 8, 8).astype(np.uint32)
    codes_u32 = np.sum(c8 << (np.arange(8, dtype=np.uint32) * 4), axis=2, dtype=np.uint32)

    esc_mask = ~in_rng
    # Store per-row sparse u32: (col << 8) | exp
    esc_cnts = esc_mask.sum(axis=1, dtype=np.uint32)
    esc_off = np.zeros(n + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_cnts, dtype=np.uint32)
    rows, cols = np.nonzero(esc_mask)
    esc_items = ((cols.astype(np.uint32) << 8) | exp[rows, cols].astype(np.uint32)).astype(np.uint32)
    if esc_items.size == 0:
        esc_items = np.zeros(1, dtype=np.uint32)

    total_bytes = sm.nbytes + codes_u32.nbytes + int(esc_mask.sum()) * 4 + esc_off.nbytes + 4
    return {
        "name": "rex4",
        "n": n,
        "k": k,
        "base": base,
        "total_bytes": total_bytes,
        "esc_rate": float(esc_mask.mean()),
        "arrays": {
            "sm": mx.array(sm),
            "codes_u32": mx.array(codes_u32),
            "esc_off": mx.array(esc_off),
            "esc_items": mx.array(esc_items),
            "base_arr": mx.array([base], dtype=mx.uint32),
        },
    }


def encode_rex4_interleaved(raw_u16: np.ndarray) -> dict:
    """Single-stream warp-interleaved REX-4: each 32-lane x 16w = 512w chunk packs 512B sm then 256B codes (768B)."""
    enc = encode_rex4(raw_u16)
    n, k = enc["n"], enc["k"]
    assert k % 512 == 0
    chunks = k // 512
    sm_u32 = np.frombuffer(np.array(enc["arrays"]["sm"], dtype=np.uint8).tobytes(), dtype=np.uint32).reshape(n, chunks, 32, 4)
    c_u32 = np.array(enc["arrays"]["codes_u32"], dtype=np.uint32).reshape(n, chunks, 32, 2)
    # Concat per-chunk: [128 u32 sm (32 lanes x uint4), 64 u32 codes (32 lanes x uint2)] = 192 u32 = 768B
    stream = np.concatenate([sm_u32.reshape(n, chunks, 128), c_u32.reshape(n, chunks, 64)], axis=2).copy()
    enc["name"] = "rex4_ilv"
    enc["arrays"] = {
        "stream": mx.array(stream),
        "esc_off": enc["arrays"]["esc_off"],
        "esc_items": enc["arrays"]["esc_items"],
        "base_arr": enc["arrays"]["base_arr"],
    }
    return enc


def encode_rex3_sparse(raw_u16: np.ndarray) -> dict:
    """Contiguous top-7 [base..base+6] 3-bit packed (b0,b1,b2 u16/16w) + sparse post-loop u32 (col<<8|exp)."""
    n, k = raw_u16.shape
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    base = best_contig_base(exp, 7)
    diff = exp.astype(np.int16) - base
    in_rng = (diff >= 0) & (diff < 7)
    codes = np.where(in_rng, diff, 7).astype(np.uint8)
    # Pack 3-bit codes as 3 x uint16 per 16 weights? Pack into uint32 interleaved (3 u16 -> 6B) or 3 planes b0/b1/b2!
    # Use 32 weights per unit (uint32 b0, b1, b2) -> 4x fewer loop iters!
    assert k % 32 == 0
    g = codes.reshape(n, k // 32, 32)
    shifts = np.arange(32, dtype=np.uint32)
    b0 = np.sum(((g & 1).astype(np.uint32)) << shifts, axis=2, dtype=np.uint32)
    b1 = np.sum((((g >> 1) & 1).astype(np.uint32)) << shifts, axis=2, dtype=np.uint32)
    b2 = np.sum((((g >> 2) & 1).astype(np.uint32)) << shifts, axis=2, dtype=np.uint32)

    esc_mask = ~in_rng
    esc_cnts = esc_mask.sum(axis=1, dtype=np.uint32)
    esc_off = np.zeros(n + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_cnts, dtype=np.uint32)
    rows, cols = np.nonzero(esc_mask)
    esc_items = ((cols.astype(np.uint32) << 8) | exp[rows, cols].astype(np.uint32)).astype(np.uint32)
    if esc_items.size == 0:
        esc_items = np.zeros(1, dtype=np.uint32)
    esc_exps = exp[esc_mask].astype(np.uint8)
    if esc_exps.size == 0:
        esc_exps = np.zeros(1, dtype=np.uint8)

    # Also compute rex3_bp32 byte count (1B/esc instead of 4B/esc!)
    total_sparse = sm.nbytes + b0.nbytes + b1.nbytes + b2.nbytes + int(esc_mask.sum()) * 4 + esc_off.nbytes + 4
    total_bp32 = sm.nbytes + b0.nbytes + b1.nbytes + b2.nbytes + int(esc_mask.sum()) + esc_off.nbytes + 4
    # Pack row-interleaved b012 (uint4 per 32w? no, 3 u32 per 32w)
    b_packed = np.stack([b0, b1, b2], axis=-1).copy()  # (n, k/32, 3) u32
    return {
        "name": "rex3_sparse",
        "n": n,
        "k": k,
        "base": base,
        "total_bytes": total_sparse,
        "total_bytes_bp32": total_bp32,
        "esc_rate": float(esc_mask.mean()),
        "arrays": {
            "sm": mx.array(sm),
            "b0": mx.array(b0),
            "b1": mx.array(b1),
            "b2": mx.array(b2),
            "b_packed": mx.array(b_packed),
            "esc_off": mx.array(esc_off),
            "esc_items": mx.array(esc_items),
            "esc_exps": mx.array(esc_exps),
            "base_arr": mx.array([base], dtype=mx.uint32),
        },
    }


def encode_rex3_ilv_4bit_esc(raw_u16: np.ndarray) -> dict:
    """Single-stream REX-3 packed 3 bits/weight (12B/32w) with sm (32B/32w) interleaved per warp-chunk!"""
    # Actually pack 8 weights x 3 bits = 24 bits, or 16w = 6B, or 32w = 12B (3 x uint32 b0,b1,b2)
    # 32 lanes x (32B sm + 12B b012) = 1408B per 1024 weights (11.00 b/w)
    enc = encode_rex3_sparse(raw_u16)
    n, k = enc["n"], enc["k"]
    assert k % 1024 == 0
    chunks = k // 1024
    sm_u32 = np.frombuffer(np.array(enc["arrays"]["sm"], dtype=np.uint8).tobytes(), dtype=np.uint32).reshape(n, chunks, 32, 8)
    b0 = np.array(enc["arrays"]["b0"], dtype=np.uint32).reshape(n, chunks, 32, 1)
    b1 = np.array(enc["arrays"]["b1"], dtype=np.uint32).reshape(n, chunks, 32, 1)
    b2 = np.array(enc["arrays"]["b2"], dtype=np.uint32).reshape(n, chunks, 32, 1)
    # Interleave: [256 u32 sm (32 lanes x 2 uint4), 32 u32 b0, 32 u32 b1, 32 u32 b2] = 352 u32
    stream = np.concatenate([
        sm_u32[:, :, :, :4].reshape(n, chunks, 128),
        sm_u32[:, :, :, 4:].reshape(n, chunks, 128),
        b0.reshape(n, chunks, 32),
        b1.reshape(n, chunks, 32),
        b2.reshape(n, chunks, 32),
    ], axis=2).copy()
    return {
        "name": "rex3_ilv",
        "n": n,
        "k": k,
        "base": enc["base"],
        "total_bytes": enc["total_bytes_bp32"],
        "esc_rate": enc["esc_rate"],
        "arrays": {
            "stream": mx.array(stream),
            "esc_off": enc["arrays"]["esc_off"],
            "esc_exps": enc["arrays"]["esc_exps"],
            "base_arr": enc["arrays"]["base_arr"],
        },
    }


def encode_rex4_raw_exp_u8_test(raw_u16: np.ndarray) -> dict:
    """Diagnostic: 16 b/w uncompressed split (uint8 sm + uint8 exp) to isolate ALU unpack vs BW!"""
    n, k = raw_u16.shape
    sm = pack_sm(raw_u16)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    return {
        "name": "split_16b_diag",
        "n": n,
        "k": k,
        "base": 0,
        "total_bytes": sm.nbytes + exp.nbytes,
        "esc_rate": 0.0,
        "arrays": {"sm": mx.array(sm), "exp": mx.array(exp)},
    }


def build_v2_kernels():
    header = """
        inline float4 unpack_bf16x4(uint2 v) {
            return float4(
                as_type<float>((v.x & 0xFFFFu) << 16),
                as_type<float>(v.x & 0xFFFF0000u),
                as_type<float>((v.y & 0xFFFFu) << 16),
                as_type<float>(v.y & 0xFFFF0000u)
            );
        }
        // Unpack 4 sm bytes from a uint32 + 4 pre-shifted exponents (e0..e3 << 23) and dot with float4 x!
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
        // Fast path when zero escapes in the 4-weight nibble word!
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
        // Branchless REX-4 with dummy exp=0x00? Better: check `has_esc` once for the entire row!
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
        inline float dot_sm4_bp(uint sm0, uint m0, uint m1, uint m2, uint base_sh, float4 fx) {
            uint e0 = base_sh + (((m0 & 1u) | ((m1 & 1u) << 1) | ((m2 & 1u) << 2)) << 23);
            uint e1 = base_sh + ((((m0 >> 1) & 1u) | (((m1 >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2)) << 23);
            uint e2 = base_sh + ((((m0 >> 2) & 1u) | (((m1 >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2)) << 23);
            uint e3 = base_sh + ((((m0 >> 3) & 1u) | (((m1 >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2)) << 23);
            float w0 = as_type<float>(((sm0 << 24) & 0x80000000u) | e0 | ((sm0 << 16) & 0x007F0000u));
            float w1 = as_type<float>(((sm0 << 16) & 0x80000000u) | e1 | ((sm0 <<  8) & 0x007F0000u));
            float w2 = as_type<float>(((sm0 <<  8) & 0x80000000u) | e2 | ((sm0      ) & 0x007F0000u));
            float w3 = as_type<float>(((sm0      ) & 0x80000000u) | e3 | ((sm0 >>  8) & 0x007F0000u));
            return fma(w3, fx.w, fma(w2, fx.z, fma(w1, fx.y, w0 * fx.x)));
        }
        inline float dot_sm16_bp_mask(uint4 sm_v, uint m0, uint m1, uint m2, uint esc_m, uint base_sh, const device uint4* x_u4, uint j) {
            uint4 x0 = x_u4[j * 2];
            uint4 x1 = x_u4[j * 2 + 1];
            if (esc_m == 0u) {
                return dot_sm4_bp(sm_v.x, m0, m1, m2, base_sh, unpack_bf16x4(x0.xy))
                     + dot_sm4_bp(sm_v.y, m0 >> 4, m1 >> 4, m2 >> 4, base_sh, unpack_bf16x4(x0.zw))
                     + dot_sm4_bp(sm_v.z, m0 >> 8, m1 >> 8, m2 >> 8, base_sh, unpack_bf16x4(x1.xy))
                     + dot_sm4_bp(sm_v.w, m0 >> 12, m1 >> 12, m2 >> 12, base_sh, unpack_bf16x4(x1.zw));
            }
            float acc = 0.0f;
            float4 fx[4] = {unpack_bf16x4(x0.xy), unpack_bf16x4(x0.zw), unpack_bf16x4(x1.xy), unpack_bf16x4(x1.zw)};
            uint sm_a[4] = {sm_v.x, sm_v.y, sm_v.z, sm_v.w};
            for (uint g = 0; g < 4; g++) {
                uint smg = sm_a[g];
                uint mg0 = m0 >> (g * 4);
                uint mg1 = m1 >> (g * 4);
                uint mg2 = m2 >> (g * 4);
                uint em = esc_m >> (g * 4);
                float4 f = fx[g];
                float fv[4] = {f.x, f.y, f.z, f.w};
                for (uint b = 0; b < 4; b++) {
                    if (((em >> b) & 1u) == 0u) {
                        uint smb = (smg >> (b * 8)) & 0xFFu;
                        uint code = ((mg0 >> b) & 1u) | (((mg1 >> b) & 1u) << 1) | (((mg2 >> b) & 1u) << 2);
                        float w = as_type<float>(((smb & 0x80u) << 24) | (base_sh + (code << 23)) | ((smb & 0x7Fu) << 16));
                        acc = fma(w, fv[b], acc);
                    }
                }
            }
            return acc;
        }
        inline float unpack_sm_exp_f32(uint sm, uint e) {
            return as_type<float>(((sm & 0x80u) << 24) | (e << 23) | ((sm & 0x7Fu) << 16));
        }
    """

    # Diagnostic 1: Unrolled 4x stream_read (measure true M5 Max DRAM BW on real BF16 vs CSPRNG!)
    stream_u4x4 = mx.fast.metal_kernel(
        name="stream_read_u4x4",
        input_names=["data", "n_vec4"],
        output_names=["out"],
        source="""
            uint tid = thread_position_in_grid.x;
            uint stride = threads_per_grid.x;
            uint nv = n_vec4[0];
            const device uint4* ptr = (const device uint4*)data;
            uint4 acc = uint4(0u);
            uint i = tid;
            for (; i + 3 * stride < nv; i += 4 * stride) {
                acc ^= ptr[i];
                acc ^= ptr[i + stride];
                acc ^= ptr[i + 2 * stride];
                acc ^= ptr[i + 3 * stride];
            }
            for (; i < nv; i += stride) acc ^= ptr[i];
            uint v = simd_sum(acc.x ^ acc.y ^ acc.z ^ acc.w);
            if (thread_index_in_simdgroup == 0) out[tid >> 5] = v;
        """,
        ensure_row_contiguous=True,
    )

    # Diagnostic 2: Uncompressed split 16 b/w (sm u8 + exp u8) to isolate pure ALU unpack cost vs DRAM BW!
    split_16b = mx.fast.metal_kernel(
        name="split_16b_diag",
        input_names=["sm", "exp", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k16 = k_val >> 4;
            const device uint4* sm_row = (const device uint4*)(sm + (size_t)row * k_val);
            const device uint4* ex_row = (const device uint4*)(exp + (size_t)row * k_val);
            const device uint4* x_u4 = (const device uint4*)x_u16;
            float acc = 0.0f;
            for (uint j = simd_id; j < k16; j += 32) {
                uint4 s = sm_row[j]; uint4 e = ex_row[j];
                uint4 x0 = x_u4[j * 2]; uint4 x1 = x_u4[j * 2 + 1];
                float4 fx0 = unpack_bf16x4(x0.xy); float4 fx1 = unpack_bf16x4(x0.zw);
                float4 fx2 = unpack_bf16x4(x1.xy); float4 fx3 = unpack_bf16x4(x1.zw);
                acc = fma(unpack_sm_exp_f32(s.x & 255u, e.x & 255u), fx0.x, acc);
                acc = fma(unpack_sm_exp_f32((s.x>>8) & 255u, (e.x>>8) & 255u), fx0.y, acc);
                acc = fma(unpack_sm_exp_f32((s.x>>16) & 255u, (e.x>>16) & 255u), fx0.z, acc);
                acc = fma(unpack_sm_exp_f32((s.x>>24) & 255u, (e.x>>24) & 255u), fx0.w, acc);
                acc = fma(unpack_sm_exp_f32(s.y & 255u, e.y & 255u), fx1.x, acc);
                acc = fma(unpack_sm_exp_f32((s.y>>8) & 255u, (e.y>>8) & 255u), fx1.y, acc);
                acc = fma(unpack_sm_exp_f32((s.y>>16) & 255u, (e.y>>16) & 255u), fx1.z, acc);
                acc = fma(unpack_sm_exp_f32((s.y>>24) & 255u, (e.y>>24) & 255u), fx1.w, acc);
                acc = fma(unpack_sm_exp_f32(s.z & 255u, e.z & 255u), fx2.x, acc);
                acc = fma(unpack_sm_exp_f32((s.z>>8) & 255u, (e.z>>8) & 255u), fx2.y, acc);
                acc = fma(unpack_sm_exp_f32((s.z>>16) & 255u, (e.z>>16) & 255u), fx2.z, acc);
                acc = fma(unpack_sm_exp_f32((s.z>>24) & 255u, (e.z>>24) & 255u), fx2.w, acc);
                acc = fma(unpack_sm_exp_f32(s.w & 255u, e.w & 255u), fx3.x, acc);
                acc = fma(unpack_sm_exp_f32((s.w>>8) & 255u, (e.w>>8) & 255u), fx3.y, acc);
                acc = fma(unpack_sm_exp_f32((s.w>>16) & 255u, (e.w>>16) & 255u), fx3.z, acc);
                acc = fma(unpack_sm_exp_f32((s.w>>24) & 255u, (e.w>>24) & 255u), fx3.w, acc);
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Control: tuned BF16 uint4x2 (16 weights/iter)
    ctrl_u16 = mx.fast.metal_kernel(
        name="ctrl_bf16_v2",
        input_names=["W_u16", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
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
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # REX-4 FAST: zero barriers, zero stack arrays, branchless row-level esc_begin == esc_end fast path!
    rex4_fast = mx.fast.metal_kernel(
        name="rex4_fast",
        input_names=["sm", "codes_u32", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k16 = k_val >> 4;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row];
            uint ee = esc_off[row + 1u];
            const device uint4* sm_row = (const device uint4*)(sm + (size_t)row * k_val);
            const device uint2* c_row = (const device uint2*)(codes_u32 + (size_t)row * (k_val >> 3));
            const device uint4* x_u4 = (const device uint4*)x_u16;
            float acc = 0.0f;
            if (eb == ee) {
                for (uint j = simd_id; j < k16; j += 32) {
                    acc += dot_sm16_c2_noesc(sm_row[j], c_row[j], base_sh, x_u4, j);
                }
            } else {
                for (uint j = simd_id; j < k16; j += 32) {
                    acc += dot_sm16_c2_esc(sm_row[j], c_row[j], base_sh, x_u4, j);
                }
                const device uchar* sm_b = sm + (size_t)row * k_val;
                const device bfloat* x_bf = (const device bfloat*)x_u16;
                for (uint p = eb + simd_id; p < ee; p += 32) {
                    uint item = esc_items[p];
                    uint col = item >> 8;
                    uint ex = item & 0xFFu;
                    acc = fma(unpack_sm_exp_f32((uint)sm_b[col], ex), (float)x_bf[col], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # REX-4 FAST, check 4 rows/TG (more threadgroups / better small-N occupancy!) and 2 rows/SG
    rex4_fast_tg4 = mx.fast.metal_kernel(
        name="rex4_fast_tg4",
        input_names=["sm", "codes_u32", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 4;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k16 = k_val >> 4;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row];
            uint ee = esc_off[row + 1u];
            const device uint4* sm_row = (const device uint4*)(sm + (size_t)row * k_val);
            const device uint2* c_row = (const device uint2*)(codes_u32 + (size_t)row * (k_val >> 3));
            const device uint4* x_u4 = (const device uint4*)x_u16;
            float acc = 0.0f;
            if (eb == ee) {
                for (uint j = simd_id; j < k16; j += 32) {
                    acc += dot_sm16_c2_noesc(sm_row[j], c_row[j], base_sh, x_u4, j);
                }
            } else {
                for (uint j = simd_id; j < k16; j += 32) {
                    acc += dot_sm16_c2_esc(sm_row[j], c_row[j], base_sh, x_u4, j);
                }
                const device uchar* sm_b = sm + (size_t)row * k_val;
                const device bfloat* x_bf = (const device bfloat*)x_u16;
                for (uint p = eb + simd_id; p < ee; p += 32) {
                    uint item = esc_items[p];
                    uint col = item >> 8;
                    uint ex = item & 0xFFu;
                    acc = fma(unpack_sm_exp_f32((uint)sm_b[col], ex), (float)x_bf[col], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # REX-4 INTERLEAVED (single contiguous warp-chunk stream: 512B sm + 256B codes = 768B!)
    rex4_ilv = mx.fast.metal_kernel(
        name="rex4_ilv",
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
            uint chunks = k_val >> 9; // / 512
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row];
            uint ee = esc_off[row + 1u];
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            const device uint4* x_u4 = (const device uint4*)x_u16;
            float acc = 0.0f;
            if (eb == ee) {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 192u;
                    uint4 sm_v = ((const device uint4*)cp)[simd_id];
                    uint2 cv = ((const device uint2*)(cp + 128u))[simd_id];
                    acc += dot_sm16_c2_noesc(sm_v, cv, base_sh, x_u4, ch * 32u + simd_id);
                }
            } else {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 192u;
                    uint4 sm_v = ((const device uint4*)cp)[simd_id];
                    uint2 cv = ((const device uint2*)(cp + 128u))[simd_id];
                    acc += dot_sm16_c2_esc(sm_v, cv, base_sh, x_u4, ch * 32u + simd_id);
                }
                const device bfloat* x_bf = (const device bfloat*)x_u16;
                for (uint p = eb + simd_id; p < ee; p += 32) {
                    uint item = esc_items[p];
                    uint col = item >> 8;
                    uint ex = item & 0xFFu;
                    uint ch = col >> 9;
                    uint within = col & 511u;
                    const device uchar* sm_b = (const device uchar*)(base_ptr + ch * 192u);
                    acc = fma(unpack_sm_exp_f32((uint)sm_b[within], ex), (float)x_bf[col], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # REX-4 pure-read bandwidth ceiling (NO math, NO escape, just read sm + codes and xor -> find exact ALU vs BW gap!)
    rex4_read_only = mx.fast.metal_kernel(
        name="rex4_read_only",
        input_names=["sm", "codes_u32", "N", "K"],
        output_names=["out"],
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k16 = k_val >> 4;
            const device uint4* sm_row = (const device uint4*)(sm + (size_t)row * k_val);
            const device uint2* c_row = (const device uint2*)(codes_u32 + (size_t)row * (k_val >> 3));
            uint acc = 0u;
            for (uint j = simd_id; j < k16; j += 32) {
                uint4 s = sm_row[j]; uint2 c = c_row[j];
                acc ^= s.x ^ s.y ^ s.z ^ s.w ^ c.x ^ c.y;
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # REX-3-SPARSE: ZERO barriers, 32w/lane (2 x uint4 sm + 3 x u32 b0/b1/b2), post-loop sparse fixup (11.68 b/w)
    rex3_sparse = mx.fast.metal_kernel(
        name="rex3_sparse",
        input_names=["sm", "b0", "b1", "b2", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k32 = k_val >> 5;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row];
            uint ee = esc_off[row + 1u];
            const device uint4* sm_row = (const device uint4*)(sm + (size_t)row * k_val);
            const device uint* b0_row = b0 + (size_t)row * k32;
            const device uint* b1_row = b1 + (size_t)row * k32;
            const device uint* b2_row = b2 + (size_t)row * k32;
            const device uint4* x_u4 = (const device uint4*)x_u16;
            float acc = 0.0f;
            for (uint j = simd_id; j < k32; j += 32) {
                uint m0 = b0_row[j]; uint m1 = b1_row[j]; uint m2 = b2_row[j];
                uint em = m0 & m1 & m2;
                acc += dot_sm16_bp_mask(sm_row[j * 2], m0 & 0xFFFFu, m1 & 0xFFFFu, m2 & 0xFFFFu, em & 0xFFFFu, base_sh, x_u4, j * 2);
                acc += dot_sm16_bp_mask(sm_row[j * 2 + 1], m0 >> 16, m1 >> 16, m2 >> 16, em >> 16, base_sh, x_u4, j * 2 + 1);
            }
            const device uchar* sm_b = sm + (size_t)row * k_val;
            const device bfloat* x_bf = (const device bfloat*)x_u16;
            for (uint p = eb + simd_id; p < ee; p += 32) {
                uint item = esc_items[p];
                uint col = item >> 8;
                uint ex = item & 0xFFu;
                acc = fma(unpack_sm_exp_f32((uint)sm_b[col], ex), (float)x_bf[col], acc);
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # REX-3-BP32: 11.23 b/w (-29.8%!), 32w/lane, NO e[16] stack array, 1-byte esc_exps!
    rex3_bp32 = mx.fast.metal_kernel(
        name="rex3_bp32",
        input_names=["sm", "b0", "b1", "b2", "esc_off", "esc_exps", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k32 = k_val >> 5;
            uint base_sh = base_arr[0] << 23;
            uint esc_cursor = esc_off[row];
            const device uint4* sm_row = (const device uint4*)(sm + (size_t)row * k_val);
            const device uchar* sm_b = sm + (size_t)row * k_val;
            const device uint* b0_row = b0 + (size_t)row * k32;
            const device uint* b1_row = b1 + (size_t)row * k32;
            const device uint* b2_row = b2 + (size_t)row * k32;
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
                    acc += dot_sm16_bp_mask(sm_row[j * 2], m0 & 0xFFFFu, m1 & 0xFFFFu, m2 & 0xFFFFu, em & 0xFFFFu, base_sh, x_u4, j * 2);
                    acc += dot_sm16_bp_mask(sm_row[j * 2 + 1], m0 >> 16, m1 >> 16, m2 >> 16, em >> 16, base_sh, x_u4, j * 2 + 1);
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

    # REX-3-ILV: single-stream warp-interleaved REX-3-BP32 (11.23 b/w!)
    rex3_ilv = mx.fast.metal_kernel(
        name="rex3_ilv",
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
            uint chunks = k_val >> 10; // / 1024
            uint base_sh = base_arr[0] << 23;
            uint esc_cursor = esc_off[row];
            const device uint* base_ptr = stream + (size_t)row * chunks * 352u;
            const device uint4* x_u4 = (const device uint4*)x_u16;
            const device bfloat* x_bf = (const device bfloat*)x_u16;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 352u;
                uint4 s0 = ((const device uint4*)cp)[simd_id];
                uint4 s1 = ((const device uint4*)(cp + 128u))[simd_id];
                uint m0 = cp[256u + simd_id];
                uint m1 = cp[288u + simd_id];
                uint m2 = cp[320u + simd_id];
                uint em = m0 & m1 & m2;
                uint ec = popcount(em);
                uint my_esc = esc_cursor + simd_prefix_exclusive_sum(ec);
                esc_cursor += simd_sum(ec);
                uint j = ch * 32u + simd_id;
                acc += dot_sm16_bp_mask(s0, m0 & 0xFFFFu, m1 & 0xFFFFu, m2 & 0xFFFFu, em & 0xFFFFu, base_sh, x_u4, j * 2);
                acc += dot_sm16_bp_mask(s1, m0 >> 16, m1 >> 16, m2 >> 16, em >> 16, base_sh, x_u4, j * 2 + 1);
                while (em) {
                    uint bit = ctz(em);
                    uint col = (j << 5) + bit;
                    uint w = (bit < 16u) ? ((bit < 8u) ? ((bit < 4u) ? s0.x : s0.y) : ((bit < 12u) ? s0.z : s0.w))
                                         : ((bit < 24u) ? ((bit < 20u) ? s1.x : s1.y) : ((bit < 28u) ? s1.z : s1.w));
                    uint smb = (w >> ((bit & 3u) << 3)) & 0xFFu;
                    acc = fma(unpack_sm_exp_f32(smb, (uint)esc_exps[my_esc++]), (float)x_bf[col], acc);
                    em &= (em - 1u);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    return {
        "stream_u4x4": stream_u4x4,
        "split_16b": split_16b,
        "ctrl_u16": ctrl_u16,
        "rex4_fast": rex4_fast,
        "rex4_fast_tg4": rex4_fast_tg4,
        "rex4_ilv": rex4_ilv,
        "rex4_read_only": rex4_read_only,
        "rex3_sparse": rex3_sparse,
        "rex3_bp32": rex3_bp32,
        "rex3_ilv": rex3_ilv,
    }


def time_fn(fn, warmup: int = 3, reps: int = 9, iters: int = 1) -> float:
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        outs = [fn() for _ in range(iters)]
        mx.eval(*outs)
        mx.synchronize()
        samples.append((time.perf_counter() - t0) / iters * 1000.0)
    return float(np.median(samples))


def main():
    kernels = build_v2_kernels()
    gate = load_safetensors_u16(QWEN_PATH, ["model.layers.0.mlp.gate_proj.weight"])["model.layers.0.mlp.gate_proj.weight"]
    src = gate.reshape(-1)

    # 1. Check DRAM BW ceiling: 512 MiB real BF16 vs 512 MiB CSPRNG uint32 (unrolled 4x)
    print("=== M5 Max DRAM Stream-Read Ceiling (512 MiB, uint4 x4 unrolled) ===")
    n_bytes = 512 * 1024 * 1024
    real_512 = np.tile(src, (n_bytes // 2 + src.size - 1) // src.size)[: n_bytes // 2]
    buf_real = mx.array(np.frombuffer(real_512.tobytes(), dtype=np.uint32).copy())
    rng = np.random.default_rng(777)
    buf_csprng = mx.array(rng.integers(0, 1 << 32, size=n_bytes // 4, dtype=np.uint32))
    mx.eval(buf_real, buf_csprng)
    threads = 256 * 512
    n_vec = mx.array([n_bytes // 16], dtype=mx.uint32)
    for label, b in [("real_bf16_512MiB", buf_real), ("csprng_u32_512MiB", buf_csprng)]:
        ms = time_fn(
            lambda b=b: kernels["stream_u4x4"](
                inputs=[b, n_vec], grid=(threads, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(threads // 32,)], output_dtypes=[mx.uint32],
            )[0],
            warmup=3, reps=7, iters=2,
        )
        print(f"  {label:20s}: {ms:.4f} ms  ({n_bytes / ms / 1e6:.2f} GB/s)")
    del buf_real, buf_csprng

    # 2. Ring 512 MiB (16 x 4096x4096 real Qwen BF16 tiles)
    print("\n=== COLD-CACHE 512 MiB RING (16 x 4096x4096 real Qwen tiles) ===")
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
    gx8 = ((n + 7) // 8) * 256
    gx4 = ((n + 3) // 4) * 256
    orig_bytes = ring_n * n * k * 2

    ref0 = mx.matmul(x_bf16, w_bf16[0].T)
    ctrl0 = kernels["ctrl_u16"](inputs=[w_u16[0], x_u16, n_arr, k_arr], grid=(gx8, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0]
    mx.eval(ref0, ctrl0)

    def chk(cand):
        mx.eval(cand)
        ru = np.array(ctrl0.view(mx.uint16), dtype=np.uint16)
        cu = np.array(cand.view(mx.uint16), dtype=np.uint16)
        d = float(np.max(np.abs(np.array(cand.astype(mx.float32)) - np.array(ref0.astype(mx.float32)))))
        return d, int(np.sum(ru != cu))

    t_mlx = time_fn(lambda: [mx.matmul(x_bf16, w.T) for w in w_bf16], warmup=3, reps=9)
    t_ctrl = time_fn(lambda: [kernels["ctrl_u16"](inputs=[wu, x_u16, n_arr, k_arr], grid=(gx8, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for wu in w_u16], warmup=3, reps=9)
    print(f"  Path 1 MLX BF16   : {t_mlx:7.4f} ms  ({orig_bytes/t_mlx/1e6:6.1f} GB/s)  16.00 b/w  (1.000x)")
    print(f"  Path 2 CtrlU16 v2 : {t_ctrl:7.4f} ms  ({orig_bytes/t_ctrl/1e6:6.1f} GB/s)  16.00 b/w  ({t_mlx/t_ctrl:.3f}x)")

    ring_res = {"mlx_ms": t_mlx, "ctrl_ms": t_ctrl, "kernels": {}}
    # Diagnostic split_16b
    encs_split = [encode_rex4_raw_exp_u8_test(r) for r in raws]
    for e in encs_split: mx.eval(*e["arrays"].values())
    t_split = time_fn(lambda: [kernels["split_16b"](inputs=[e["arrays"]["sm"], e["arrays"]["exp"], x_u16, n_arr, k_arr], grid=(gx8, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in encs_split], warmup=2, reps=9)
    print(f"  DIAG split_16b    : {t_split:7.4f} ms  ({orig_bytes/t_split/1e6:6.1f} GB/s)  16.00 b/w  ({t_mlx/t_split:.3f}x)  [ALU unpack floor]")
    ring_res["split_16b_ms"] = t_split
    del encs_split

    # Test rex4_fast, rex4_fast_tg4, rex4_read_only
    encs_r4 = [encode_rex4(r) for r in raws]
    for e in encs_r4: mx.eval(*e["arrays"].values())
    b_r4 = sum(e["total_bytes"] for e in encs_r4)
    bw_r4 = b_r4 * 8.0 / (ring_n * n * k)
    t_ro = time_fn(lambda: [kernels["rex4_read_only"](inputs=[e["arrays"]["sm"], e["arrays"]["codes_u32"], n_arr, k_arr], grid=(gx8, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in encs_r4], warmup=2, reps=9)
    print(f"  DIAG rex4_readonly: {t_ro:7.4f} ms  (comp={b_r4/t_ro/1e6:6.1f} GB/s)  {bw_r4:5.2f} b/w  ({t_mlx/t_ro:.3f}x)  [pure BW floor]")
    for kname, gx in [("rex4_fast", gx8), ("rex4_fast_tg4", gx4)]:
        fn = lambda kname=kname, gx=gx: [kernels[kname](inputs=[e["arrays"]["sm"], e["arrays"]["codes_u32"], e["arrays"]["esc_off"], e["arrays"]["esc_items"], e["arrays"]["base_arr"], x_u16, n_arr, k_arr], grid=(gx, 1, 1), threadgroup=(256 if kname == "rex4_fast" else 128, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in encs_r4]
        d, bm = chk(fn()[0])
        tm = time_fn(fn, warmup=3, reps=9)
        print(f"  Path 4 {kname:11s}: {tm:7.4f} ms  (orig={orig_bytes/tm/1e6:6.1f}, comp={b_r4/tm/1e6:6.1f} GB/s)  {bw_r4:5.2f} b/w  ({t_mlx/tm:.3f}x vs MLX, {t_ctrl/tm:.3f}x vs Ctrl)  diff={d:.5f}({bm}b)")
        ring_res["kernels"][kname] = {"ms": tm, "bits_per_weight": bw_r4, "speedup_vs_mlx": t_mlx / tm, "speedup_vs_ctrl": t_ctrl / tm, "max_diff_vs_mlx": d, "bits_vs_ctrl": bm}
    del encs_r4

    # REX-4 interleaved
    encs_r4i = [encode_rex4_interleaved(r) for r in raws]
    for e in encs_r4i: mx.eval(*e["arrays"].values())
    b_r4i = sum(e["total_bytes"] for e in encs_r4i)
    fn = lambda: [kernels["rex4_ilv"](inputs=[e["arrays"]["stream"], e["arrays"]["esc_off"], e["arrays"]["esc_items"], e["arrays"]["base_arr"], x_u16, n_arr, k_arr], grid=(gx8, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in encs_r4i]
    d, bm = chk(fn()[0])
    tm = time_fn(fn, warmup=3, reps=9)
    print(f"  Path 4 rex4_ilv   : {tm:7.4f} ms  (orig={orig_bytes/tm/1e6:6.1f}, comp={b_r4i/tm/1e6:6.1f} GB/s)  {bw_r4:5.2f} b/w  ({t_mlx/tm:.3f}x vs MLX, {t_ctrl/tm:.3f}x vs Ctrl)  diff={d:.5f}({bm}b)")
    ring_res["kernels"]["rex4_ilv"] = {"ms": tm, "bits_per_weight": bw_r4, "speedup_vs_mlx": t_mlx / tm, "speedup_vs_ctrl": t_ctrl / tm, "max_diff_vs_mlx": d, "bits_vs_ctrl": bm}
    del encs_r4i

    # REX-3 sparse & bp32
    encs_r3 = [encode_rex3_sparse(r) for r in raws]
    for e in encs_r3: mx.eval(*e["arrays"].values())
    b_r3s = sum(e["total_bytes"] for e in encs_r3)
    b_r3b = sum(e["total_bytes_bp32"] for e in encs_r3)
    bw_r3s = b_r3s * 8.0 / (ring_n * n * k)
    bw_r3b = b_r3b * 8.0 / (ring_n * n * k)
    fn_s = lambda: [kernels["rex3_sparse"](inputs=[e["arrays"]["sm"], e["arrays"]["b0"], e["arrays"]["b1"], e["arrays"]["b2"], e["arrays"]["esc_off"], e["arrays"]["esc_items"], e["arrays"]["base_arr"], x_u16, n_arr, k_arr], grid=(gx8, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in encs_r3]
    d, bm = chk(fn_s()[0])
    tm = time_fn(fn_s, warmup=3, reps=9)
    print(f"  Path 4 rex3_sparse: {tm:7.4f} ms  (orig={orig_bytes/tm/1e6:6.1f}, comp={b_r3s/tm/1e6:6.1f} GB/s)  {bw_r3s:5.2f} b/w  ({t_mlx/tm:.3f}x vs MLX, {t_ctrl/tm:.3f}x vs Ctrl)  diff={d:.5f}({bm}b)")
    ring_res["kernels"]["rex3_sparse"] = {"ms": tm, "bits_per_weight": bw_r3s, "speedup_vs_mlx": t_mlx / tm, "speedup_vs_ctrl": t_ctrl / tm, "max_diff_vs_mlx": d, "bits_vs_ctrl": bm}

    fn_b = lambda: [kernels["rex3_bp32"](inputs=[e["arrays"]["sm"], e["arrays"]["b0"], e["arrays"]["b1"], e["arrays"]["b2"], e["arrays"]["esc_off"], e["arrays"]["esc_exps"], e["arrays"]["base_arr"], x_u16, n_arr, k_arr], grid=(gx8, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in encs_r3]
    d, bm = chk(fn_b()[0])
    tm = time_fn(fn_b, warmup=3, reps=9)
    print(f"  Path 4 rex3_bp32  : {tm:7.4f} ms  (orig={orig_bytes/tm/1e6:6.1f}, comp={b_r3b/tm/1e6:6.1f} GB/s)  {bw_r3b:5.2f} b/w  ({t_mlx/tm:.3f}x vs MLX, {t_ctrl/tm:.3f}x vs Ctrl)  diff={d:.5f}({bm}b)")
    ring_res["kernels"]["rex3_bp32"] = {"ms": tm, "bits_per_weight": bw_r3b, "speedup_vs_mlx": t_mlx / tm, "speedup_vs_ctrl": t_ctrl / tm, "max_diff_vs_mlx": d, "bits_vs_ctrl": bm}
    del encs_r3

    # REX-3 interleaved
    encs_r3i = [encode_rex3_ilv_4bit_esc(r) for r in raws]
    for e in encs_r3i: mx.eval(*e["arrays"].values())
    fn_i = lambda: [kernels["rex3_ilv"](inputs=[e["arrays"]["stream"], e["arrays"]["esc_off"], e["arrays"]["esc_exps"], e["arrays"]["base_arr"], x_u16, n_arr, k_arr], grid=(gx8, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0] for e in encs_r3i]
    d, bm = chk(fn_i()[0])
    tm = time_fn(fn_i, warmup=3, reps=9)
    print(f"  Path 4 rex3_ilv   : {tm:7.4f} ms  (orig={orig_bytes/tm/1e6:6.1f}, comp={b_r3b/tm/1e6:6.1f} GB/s)  {bw_r3b:5.2f} b/w  ({t_mlx/tm:.3f}x vs MLX, {t_ctrl/tm:.3f}x vs Ctrl)  diff={d:.5f}({bm}b)")
    ring_res["kernels"]["rex3_ilv"] = {"ms": tm, "bits_per_weight": bw_r3b, "speedup_vs_mlx": t_mlx / tm, "speedup_vs_ctrl": t_ctrl / tm, "max_diff_vs_mlx": d, "bits_vs_ctrl": bm}
    del encs_r3i

    # 3. Also test real Qwen 2.5 0.5B all 24 layers (168 mats, 682.5 MiB)!
    print("\n=== COLD-CACHE REAL QWEN 2.5 0.5B 24L LINEARS (168 mats, 682.5 MiB) ===")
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
            nk[sh] = (mx.array([sh[0]], dtype=mx.uint32), mx.array([sh[1]], dtype=mx.uint32), ((sh[0] + 7) // 8) * 256, ((sh[0] + 3) // 4) * 128)

    t_q_mlx = time_fn(lambda: [mx.matmul(xs_bf16[w.shape[1]], w.T) for w in qw_bf16], warmup=2, reps=9)
    t_q_ctrl = time_fn(lambda: [kernels["ctrl_u16"](inputs=[wu, xs_u16[wu.shape[1]], nk[wu.shape][0], nk[wu.shape][1]], grid=(nk[wu.shape][2], 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, wu.shape[0])], output_dtypes=[mx.bfloat16])[0] for wu in qw_u16], warmup=2, reps=9)
    print(f"  Path 1 MLX BF16   : {t_q_mlx:7.4f} ms  ({q_bytes/t_q_mlx/1e6:6.1f} GB/s)")
    print(f"  Path 2 CtrlU16 v2 : {t_q_ctrl:7.4f} ms  ({q_bytes/t_q_ctrl/1e6:6.1f} GB/s)  ({t_q_mlx/t_q_ctrl:.3f}x)")

    q_encs4 = [encode_rex4(r) for r in q_raws]
    for e in q_encs4: mx.eval(*e["arrays"].values())
    qb4 = sum(e["total_bytes"] for e in q_encs4)
    qbw4 = qb4 * 8.0 / q_elems
    t_q_r4 = time_fn(lambda: [kernels["rex4_fast"](inputs=[e["arrays"]["sm"], e["arrays"]["codes_u32"], e["arrays"]["esc_off"], e["arrays"]["esc_items"], e["arrays"]["base_arr"], xs_u16[e["k"]], nk[(e["n"], e["k"])][0], nk[(e["n"], e["k"])][1]], grid=(nk[(e["n"], e["k"])][2], 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, e["n"])], output_dtypes=[mx.bfloat16])[0] for e in q_encs4], warmup=2, reps=9)
    t_q_r4_tg4 = time_fn(lambda: [kernels["rex4_fast_tg4"](inputs=[e["arrays"]["sm"], e["arrays"]["codes_u32"], e["arrays"]["esc_off"], e["arrays"]["esc_items"], e["arrays"]["base_arr"], xs_u16[e["k"]], nk[(e["n"], e["k"])][0], nk[(e["n"], e["k"])][1]], grid=(nk[(e["n"], e["k"])][3], 1, 1), threadgroup=(128, 1, 1), output_shapes=[(1, e["n"])], output_dtypes=[mx.bfloat16])[0] for e in q_encs4], warmup=2, reps=9)
    print(f"  Path 4 rex4_fast  : {t_q_r4:7.4f} ms  (orig={q_bytes/t_q_r4/1e6:6.1f}, comp={qb4/t_q_r4/1e6:6.1f} GB/s)  {qbw4:5.2f} b/w  ({t_q_mlx/t_q_r4:.3f}x vs MLX, {t_q_ctrl/t_q_r4:.3f}x vs Ctrl)")
    print(f"  Path 4 rex4_tg4   : {t_q_r4_tg4:7.4f} ms  (orig={q_bytes/t_q_r4_tg4/1e6:6.1f}, comp={qb4/t_q_r4_tg4/1e6:6.1f} GB/s)  {qbw4:5.2f} b/w  ({t_q_mlx/t_q_r4_tg4:.3f}x vs MLX, {t_q_ctrl/t_q_r4_tg4:.3f}x vs Ctrl)")
    del q_encs4

    q_encs3 = [encode_rex3_sparse(r) for r in q_raws]
    for e in q_encs3: mx.eval(*e["arrays"].values())
    qb3s = sum(e["total_bytes"] for e in q_encs3)
    qb3b = sum(e["total_bytes_bp32"] for e in q_encs3)
    t_q_r3s = time_fn(lambda: [kernels["rex3_sparse"](inputs=[e["arrays"]["sm"], e["arrays"]["b0"], e["arrays"]["b1"], e["arrays"]["b2"], e["arrays"]["esc_off"], e["arrays"]["esc_items"], e["arrays"]["base_arr"], xs_u16[e["k"]], nk[(e["n"], e["k"])][0], nk[(e["n"], e["k"])][1]], grid=(nk[(e["n"], e["k"])][2], 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, e["n"])], output_dtypes=[mx.bfloat16])[0] for e in q_encs3], warmup=2, reps=9)
    t_q_r3b = time_fn(lambda: [kernels["rex3_bp32"](inputs=[e["arrays"]["sm"], e["arrays"]["b0"], e["arrays"]["b1"], e["arrays"]["b2"], e["arrays"]["esc_off"], e["arrays"]["esc_exps"], e["arrays"]["base_arr"], xs_u16[e["k"]], nk[(e["n"], e["k"])][0], nk[(e["n"], e["k"])][1]], grid=(nk[(e["n"], e["k"])][2], 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, e["n"])], output_dtypes=[mx.bfloat16])[0] for e in q_encs3], warmup=2, reps=9)
    print(f"  Path 4 rex3_sparse: {t_q_r3s:7.4f} ms  (orig={q_bytes/t_q_r3s/1e6:6.1f}, comp={qb3s/t_q_r3s/1e6:6.1f} GB/s)  {qb3s*8/q_elems:5.2f} b/w  ({t_q_mlx/t_q_r3s:.3f}x vs MLX)")
    print(f"  Path 4 rex3_bp32  : {t_q_r3b:7.4f} ms  (orig={q_bytes/t_q_r3b/1e6:6.1f}, comp={qb3b/t_q_r3b/1e6:6.1f} GB/s)  {qb3b*8/q_elems:5.2f} b/w  ({t_q_mlx/t_q_r3b:.3f}x vs MLX)")

    out = {
        "ring_512mib": ring_res,
        "qwen_24l": {
            "mlx_ms": t_q_mlx,
            "ctrl_ms": t_q_ctrl,
            "rex4_fast_ms": t_q_r4,
            "rex4_fast_tg4_ms": t_q_r4_tg4,
            "rex4_bw": qbw4,
            "rex3_sparse_ms": t_q_r3s,
            "rex3_sparse_bw": qb3s * 8.0 / q_elems,
            "rex3_bp32_ms": t_q_r3b,
            "rex3_bp32_bw": qb3b * 8.0 / q_elems,
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
