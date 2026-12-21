#!/usr/bin/env python3
"""Track 2: Binade (0.1.4), mlx-dfloat (0.2.2), Stock MLX BF16, and Lossy MLX 4-bit/8-bit
on Apple M5 Max (applegpu_g17s).

Run in .venv-comp (mlx==0.32.2, mlx-lm==0.31.3, binade==0.1.4, mlx-dfloat==0.2.2):
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /Users/rcourson/Documents/Vibe/Prism/.venv-comp/bin/python bench_binade_and_dfloat.py
"""
from __future__ import annotations

import heapq
import json
import os
import platform
import resource
import time
from pathlib import Path
from statistics import median
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import binade
import binade.format as bfmt
import binade.mlx.r4 as br4
import binade.rice as brice
import mlx.core as mx
import mlx_dfloat
import numpy as np
from mlx_dfloat.decode import available_backends, check, decode_group, selftest
from mlx_dfloat.format import GroupArrays, MxGroup

REPO = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
TARGET = REPO / "target"
OUT_DIR = REPO / "lab/living_weights/competitors"

QWEN_PATH = TARGET / "holdout-v4-data/hf_qwen25_05b.safetensors"
SMOLLM_PATH = TARGET / "holdout-v3-data/hf_smollm2_135m.safetensors"
GRANITE_PATH = TARGET / "holdout-v5-data/hf_granite_embed_125m.safetensors"


def _bf16_ulp_ordered(u: np.ndarray) -> np.ndarray:
    """Monotonic signed-magnitude mapping for BF16 ULP distance (+0.0 and -0.0 both map to 0x8000)."""
    ui = u.astype(np.int32)
    return np.where((ui & 0x8000) != 0, 0x8000 - (ui & 0x7FFF), 0x8000 + ui)


def diff_stats(ref: mx.array, cand: mx.array) -> dict[str, Any]:
    r_u = np.asarray(ref.view(mx.uint16))
    c_u = np.asarray(cand.view(mx.uint16))
    r_f = np.asarray(ref.astype(mx.float32))
    c_f = np.asarray(cand.astype(mx.float32))
    bit_diffs = int(np.count_nonzero(r_u != c_u))
    r_fin = np.isfinite(r_f)
    c_fin = np.isfinite(c_f)
    nonfin_mismatch = int(np.count_nonzero(r_fin != c_fin))
    both_fin = r_fin & c_fin
    ulp = np.abs(_bf16_ulp_ordered(r_u[both_fin]) - _bf16_ulp_ordered(c_u[both_fin]))
    abs_d = np.abs(r_f[both_fin] - c_f[both_fin])
    return {
        "total_elems": int(r_u.size),
        "bit_diffs": bit_diffs,
        "nonfinite_mismatches": nonfin_mismatch,
        "max_ulp_diff": int(ulp.max()) if ulp.size else 0,
        "max_abs_diff": float(abs_d.max()) if abs_d.size else 0.0,
        "mean_abs_diff": float(abs_d.mean()) if abs_d.size else 0.0,
        "bit_exact": bit_diffs == 0,
    }


def make_tiled_real_weight(weights: dict[str, mx.array], out_n: int = 14336, out_k: int = 4096) -> mx.array:
    mats = [weights[f"model.layers.{i}.mlp.gate_proj.weight"] for i in range(6)]
    big_row = mx.concatenate(mats, axis=0)[:out_n, :]
    reps = (out_k + big_row.shape[1] - 1) // big_row.shape[1]
    tiled = mx.contiguous(mx.concatenate([big_row] * reps, axis=1)[:, :out_k])
    mx.eval(tiled)
    return tiled


def bench_op(fn, warmup: int = 4, reps: int = 11, inner: int = 1) -> float:
    for _ in range(warmup):
        y = fn()
        mx.eval(*y) if isinstance(y, (list, tuple)) else mx.eval(y)
    mx.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        y = None
        for _ in range(inner):
            y = fn()
            mx.eval(*y) if isinstance(y, (list, tuple)) else mx.eval(y)
        mx.synchronize()
        times.append(1e6 * (time.perf_counter() - t0) / inner)
    return median(times)


# ---------------------------------------------------------------------------
# Binade helpers (uses official binade.format, binade.rice, binade.mlx.r4)
# ---------------------------------------------------------------------------
def build_binade_r4_from_bf16(w_mx: mx.array) -> tuple[dict[str, mx.array], int, int, bool]:
    """Encode BF16 [N, K] into Binade Rice (format 2 on-disk) AND R4 runtime arrays.

    Returns (r4_dict, rice_total_bytes, r4_total_bytes, rice_rt_exact).
    """
    u = np.asarray(w_mx.view(mx.uint16))
    N, K = u.shape
    raw = (((u >> 8) & 0x80) | (u & 0x7F)).astype(np.uint8)
    exps = ((u >> 7) & 0xFF).astype(np.uint8)
    hist = np.bincount(exps.ravel(), minlength=256)
    table, rank_map = bfmt.rank_table(hist)
    ranks = rank_map[exps]

    # Format 2 (Rice) on-disk size — chunked along rows to avoid numpy uint8 explosion on 58M-elem matrices
    rice_bytes = raw.nbytes + table.nbytes
    rice_rt_exact = True
    chunk_rows = max(1, (1 << 21) // K)
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        meta_c, bits_c, roff_c = brice.encode_ranks(ranks[r0:r1])
        dec_c, _ = brice.decode_ranks(meta_c, bits_c, roff_c, K)
        if not np.array_equal(table[dec_c], exps[r0:r1]):
            rice_rt_exact = False
        rice_bytes += meta_c.nbytes + bits_c.nbytes + roff_c.nbytes

    # R4 runtime layout (exact match to binade.mlx.r4.transcode) — chunked along rows too
    T = -(-K // bfmt.TILE)
    pad = -K % bfmt.TILE
    codes_parts, flags_parts, esc_parts, per_row_parts = [], [], [], []
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        rc = ranks[r0:r1]
        if pad:
            rc = np.concatenate([rc, np.zeros((r1 - r0, pad), np.uint8)], axis=1)
        rt = rc.reshape(-1, bfmt.TILE)
        q = np.minimum(rt, 15).astype(np.uint16).reshape(-1, 32, 4)
        codes_parts.append((q[..., 0] | (q[..., 1] << 4) | (q[..., 2] << 8) | (q[..., 3] << 12)).reshape(-1))
        hit = rt >= 15
        pt = hit.sum(axis=1)
        flags_parts.append((pt > 0).astype(np.uint8))
        per_row_parts.append(pt.reshape(r1 - r0, T).sum(axis=1))
        if pt.any():
            esc_parts.append(table[rt[hit]])
    codes = np.concatenate(codes_parts)
    flags = np.concatenate(flags_parts)
    per_row = np.concatenate(per_row_parts)
    esc = np.concatenate(esc_parts + [np.zeros(1, np.uint8)])
    row_esc = (np.cumsum(per_row) - per_row).astype(np.uint32)

    a = {
        "raw": mx.array(raw),
        "table": mx.array(table),
        "codes": mx.array(codes),
        "flags": mx.array(flags),
        "esc": mx.array(esc),
        "row_esc": mx.array(row_esc),
        "shape": (N, K),
    }
    mx.eval(*[v for v in a.values() if isinstance(v, mx.array)])
    r4_bytes = sum(v.nbytes for v in a.values() if isinstance(v, mx.array))
    return a, rice_bytes, r4_bytes, rice_rt_exact


# ---------------------------------------------------------------------------
# Exact DF11 encoder matching mlx_dfloat._metal_decode format (<= 31 bit codes)
# ---------------------------------------------------------------------------
def build_canonical_huffman_lengths(freqs: np.ndarray, max_len: int = 24) -> np.ndarray:
    """Build length-limited canonical Huffman code lengths (using package-merge fallback if > max_len)."""
    syms = np.flatnonzero(freqs)
    if syms.size == 0:
        return np.zeros(256, dtype=np.uint8)
    if syms.size == 1:
        lengths = np.zeros(256, dtype=np.uint8)
        lengths[syms[0]] = 1
        return lengths

    # Standard Huffman first
    heap = [(int(freqs[s]), i, [int(s)]) for i, s in enumerate(syms)]
    heapq.heapify(heap)
    uid = len(heap)
    lens = {int(s): 0 for s in syms}
    while len(heap) > 1:
        f1, _, s1 = heapq.heappop(heap)
        f2, _, s2 = heapq.heappop(heap)
        for s in s1:
            lens[s] += 1
        for s in s2:
            lens[s] += 1
        heapq.heappush(heap, (f1 + f2, uid, s1 + s2))
        uid += 1

    # Length-limit if needed via Kraft-tree clamping (simple, optimal enough for DF11 max 24 bits)
    max_l = max(lens.values())
    if max_l > max_len:
        # Sort descending by frequency, assign clamped lengths and rebalance Kraft sum
        order = sorted(syms.tolist(), key=lambda s: (-int(freqs[s]), s))
        clamped = {s: min(lens[s], max_len) for s in order}
        # Kraft sum in units of 2^-max_len
        cap = 1 << max_len
        kraft = sum(1 << (max_len - clamped[s]) for s in order)
        # Increase lengths of rarest symbols until kraft <= cap
        for s in reversed(order):
            while kraft > cap and clamped[s] < max_len:
                old = clamped[s]
                clamped[s] += 1
                kraft -= (1 << (max_len - old)) - (1 << (max_len - clamped[s]))
        # Guarantee strictly valid by greedily lengthening from rarest
        if kraft > cap:
            for s in order:
                if kraft <= cap:
                    break
                while kraft > cap and clamped[s] < max_len:
                    old = clamped[s]
                    clamped[s] += 1
                    kraft -= (1 << (max_len - old)) - (1 << (max_len - clamped[s]))
        lens = clamped

    out = np.zeros(256, dtype=np.uint8)
    for s, l in lens.items():
        out[s] = l
    return out


def encode_df11_group(w_mx: mx.array, max_len: int = 24) -> tuple[MxGroup, int, bool]:
    """Encode BF16 tensor into exact DF11 GroupArrays matching mlx_dfloat's Metal decoder.

    Format verified against mlx_dfloat._metal_decode._SOURCE:
      - Canonical Huffman over 8-bit exponents (MSB-first bitstream).
      - Hierarchical 256-entry LUT rows; entry >= 240 redirects to row = 256 - entry (max 4 levels => <= 32b).
      - Note: symbols >= 240 are reserved as escape markers in DF11 LUT, so we remap/ensure exponents < 240
        (Wait: real BF16 weights have exponents in ~[80..140], never >= 240 unless NaN/Inf; if any >= 240 exist,
        raise cleanly rather than corrupting!).
      - Last LUT row stores code_len[sym].
      - gaps: 5-bit starting bit offset in each 8-byte chunk (for threads g = 0..n_chunks-1).
      - output_positions: uint32 prefix count of decoded weights per 512-thread (4096-byte) block.
    """
    u = np.asarray(w_mx.view(mx.uint16)).ravel()
    sm = (((u >> 8) & 0x80) | (u & 0x7F)).astype(np.uint8)
    exps = ((u >> 7) & 0xFF).astype(np.uint8)
    if int(exps.max()) >= 240:
        raise ValueError(f"DF11 LUT reserves sym>=240; tensor has max exp={int(exps.max())}")

    freqs = np.bincount(exps, minlength=256)
    lengths = build_canonical_huffman_lengths(freqs, max_len=max_len)
    # Assign canonical codes ordered by (length, sym)
    present = sorted([int(s) for s in np.flatnonzero(lengths)], key=lambda s: (int(lengths[s]), s))
    codes = np.zeros(256, dtype=np.uint32)
    cur_code = 0
    prev_len = 0
    for s in present:
        l = int(lengths[s])
        cur_code <<= (l - prev_len)
        codes[s] = cur_code
        cur_code += 1
        prev_len = l

    # Build hierarchical 256-entry LUT (up to 4 levels = 32 bits; sentinel >= 240)
    lut_rows: list[np.ndarray] = [np.zeros(256, dtype=np.uint8)]

    def insert(row_idx: int, prefix_bits: int, shift_left: int, sym: int, sym_len: int):
        # prefix_bits is the remaining bit count already descended (multiple of 8)
        rem = sym_len - prefix_bits
        if rem <= 8:
            # Fill all 256-entry slots matching this code's remaining bits
            rem_code = (int(codes[sym]) >> 0) & ((1 << rem) - 1)
            base = rem_code << (8 - rem)
            span = 1 << (8 - rem)
            lut_rows[row_idx][base : base + span] = sym
        else:
            byte_val = (int(codes[sym]) >> (rem - 8)) & 0xFF
            cur = int(lut_rows[row_idx][byte_val])
            if cur >= 240:
                child = 256 - cur
            else:
                child = len(lut_rows)
                assert child <= 16, f"Too many DF11 LUT rows ({child})!"
                lut_rows[row_idx][byte_val] = 256 - child
                lut_rows.append(np.zeros(256, dtype=np.uint8))
            insert(child, prefix_bits + 8, shift_left, sym, sym_len)

    for s in present:
        insert(0, 0, 0, s, int(lengths[s]))

    # Append code-length row at the end
    lut_rows.append(lengths.copy())
    luts = np.stack(lut_rows, axis=0).astype(np.uint8)

    # Encode bitstream & compute exact per-8-byte-chunk gaps + per-block output_positions (vectorized bit packing!)
    sym_lens = lengths[exps].astype(np.int64)
    sym_codes = codes[exps].astype(np.uint64)
    bit_starts = np.empty(exps.size + 1, dtype=np.int64)
    bit_starts[0] = 0
    np.cumsum(sym_lens, out=bit_starts[1:])
    total_bits = int(bit_starts[-1])
    n_bytes = (total_bits + 7) // 8
    n_chunks = (n_bytes + 7) // 8
    n_blocks = (n_chunks + 511) // 512

    # Pack bitstream into uint64 words (MSB-first byte order)
    # Use byte-array bit writes via uint64 shifts in chunks of 1M to stay fast & bounded in RAM
    enc = np.zeros(n_bytes + 8, dtype=np.uint8)  # 8 lookahead bytes
    # Fast vectorized scatter into uint8 bytes: max_len <= 24 spans at most 4 bytes
    b_start = bit_starts[:-1]
    byte_idx = b_start >> 3
    bit_off = b_start & 7
    # Shift code left so MSB lands at bit_off in a 32-bit big-endian lane: total shift = 32 - bit_off - sym_len
    shifted = (sym_codes << (32 - bit_off - sym_lens).astype(np.uint64))
    for k in range(4):
        part = ((shifted >> np.uint64(24 - 8 * k)) & np.uint64(0xFF)).astype(np.uint8)
        nz = part != 0
        # np.bitwise_or.at handles collisions inside same byte cleanly!
        np.bitwise_or.at(enc, byte_idx[nz] + k, part[nz])
    encoded = enc[:n_bytes]  # mlx_dfloat expects exact n_bytes (no extra lookahead required? Wait, check!)

    # Compute exact gap for each 8-byte chunk g: first symbol whose bit_start >= 64 * g
    chunk_bits = np.arange(n_chunks, dtype=np.int64) * 64
    first_sym = np.searchsorted(bit_starts[:-1], chunk_bits, side="left")
    gap_vals = np.where(first_sym < exps.size, bit_starts[np.minimum(first_sym, exps.size - 1)] - chunk_bits, 0).astype(np.uint8)
    assert int(gap_vals.max()) < 32, f"gap >= 32: {int(gap_vals.max())}"

    # Pack 5-bit gaps MSB-first into bytes: matches mlx_dfloat `_SOURCE`:
    #   gbit = 5*g; gbyte = gbit>>3; gsh = gbit&7; gap = (((g0<<8)|g1) >> (11-gsh)) & 31
    gap_bytes_len = max(320 * n_blocks, (5 * n_chunks + 7) // 8 + 1)
    gaps = np.zeros(gap_bytes_len, dtype=np.uint8)
    g_arr = np.arange(n_chunks, dtype=np.int64)
    gbit = 5 * g_arr
    gbyte = gbit >> 3
    gsh = gbit & 7
    val16 = gap_vals.astype(np.uint16) << (11 - gsh).astype(np.uint16)
    np.bitwise_or.at(gaps, gbyte, (val16 >> 8).astype(np.uint8))
    np.bitwise_or.at(gaps, gbyte + 1, (val16 & 0xFF).astype(np.uint8))

    # output_positions per 512-thread block
    block_chunks = np.arange(n_blocks, dtype=np.int64) * 512
    pos = np.empty(n_blocks + 1, dtype=np.uint32)
    pos[:-1] = first_sym[block_chunks].astype(np.uint32)
    pos[-1] = np.uint32(exps.size)

    encoded = enc[:n_bytes]
    # Note: Metal kernel bounds-checks lookahead reads (i < n_bytes), so appending zeros breaks the last-chunk chain check!
    ga = GroupArrays(
        encoded_exponent=encoded,
        sign_mantissa=sm,
        luts=luts,
        gaps=gaps,
        output_positions=pos,
        split_positions=np.array([], dtype=np.int64),
    )
    total_bytes = int(encoded.nbytes + sm.nbytes + luts.nbytes + gaps.nbytes + pos.nbytes)
    mxg = ga.to_mx(name="df11_bench")
    res = decode_group(mxg, backend="metal")
    check(res, name="df11_verify")
    ok = bool(np.array_equal(np.asarray(res.bits), u))
    return mxg, total_bytes, ok


# ---------------------------------------------------------------------------
# Full Model Bench (Binade R4 vs Stock MLX BF16 vs Lossy 4-bit & 8-bit)
# ---------------------------------------------------------------------------
def rms_norm(x: mx.array, w: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, w, eps)


def rope(x: mx.array, dims: int, base: float, offset: int) -> mx.array:
    return mx.fast.rope(x, dims, traditional=False, base=base, scale=1.0, offset=offset)


def run_full_model_suite(
    name: str,
    weights: dict[str, mx.array],
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_theta: float,
    has_qkv_bias: bool,
    prompt_ids: list[int],
    gen_tokens: int = 32,
) -> dict[str, Any]:
    raw_bytes = sum(v.nbytes for v in weights.values())
    raw_2d_bytes = 0
    rice_2d_bytes = 0
    r4_2d_bytes = 0
    rice_ok = True
    r4_mods: dict[str, Any] = {}
    q4_w: dict[str, tuple] = {}
    q8_w: dict[str, tuple] = {}
    q4_2d_bytes = 0
    q8_2d_bytes = 0
    other_bytes = 0

    t0 = time.perf_counter()
    for k, v in weights.items():
        if v.ndim == 2 and v.dtype == mx.bfloat16:
            raw_2d_bytes += v.nbytes
            a, rb, r4b, ok = build_binade_r4_from_bf16(v)
            rice_ok = rice_ok and ok
            rice_2d_bytes += rb
            r4_2d_bytes += r4b
            r4_mods[k] = br4.R4Embedding(a) if k == "model.embed_tokens.weight" else br4.R4Linear(a)
            # Lossy practical comparisons: MLX 4-bit & 8-bit group_size=64
            wq4, s4, b4 = mx.quantize(v, group_size=64, bits=4)
            wq8, s8, b8 = mx.quantize(v, group_size=64, bits=8)
            mx.eval(wq4, s4, b4, wq8, s8, b8)
            q4_w[k] = (wq4, s4, b4)
            q8_w[k] = (wq8, s8, b8)
            q4_2d_bytes += wq4.nbytes + s4.nbytes + b4.nbytes
            q8_2d_bytes += wq8.nbytes + s8.nbytes + b8.nbytes
        else:
            other_bytes += v.nbytes
    mx.synchronize()
    enc_s = time.perf_counter() - t0

    def lin(x: mx.array, k: str, mode: str) -> mx.array:
        if mode == "bf16":
            return mx.matmul(x, weights[k].T)
        if mode == "binade_r4":
            m = r4_mods[k]
            return m.as_linear(x) if hasattr(m, "as_linear") else m(x)
        if mode == "lossy_q4":
            wq, s, b = q4_w[k]
            return mx.quantized_matmul(x, wq, scales=s, biases=b, transpose=True, group_size=64, bits=4)
        if mode == "lossy_q8":
            wq, s, b = q8_w[k]
            return mx.quantized_matmul(x, wq, scales=s, biases=b, transpose=True, group_size=64, bits=8)
        raise ValueError(mode)

    def emb(ids_arr: mx.array, mode: str) -> mx.array:
        k = "model.embed_tokens.weight"
        if mode == "bf16":
            return weights[k][ids_arr]
        if mode == "binade_r4":
            return r4_mods[k](ids_arr)
        if mode == "lossy_q4":
            wq, s, b = q4_w[k]
            return mx.dequantize(wq[ids_arr], scales=s[ids_arr], biases=b[ids_arr], group_size=64, bits=4)
        if mode == "lossy_q8":
            wq, s, b = q8_w[k]
            return mx.dequantize(wq[ids_arr], scales=s[ids_arr], biases=b[ids_arr], group_size=64, bits=8)
        raise ValueError(mode)

    def forward(ids_arr: mx.array, mode: str, kv_cache: list, offset: int = 0):
        B, T = ids_arr.shape
        h = emb(ids_arr, mode)
        for i in range(n_layers):
            p = f"model.layers.{i}"
            xn = rms_norm(h, weights[f"{p}.input_layernorm.weight"], rms_eps)
            q = lin(xn, f"{p}.self_attn.q_proj.weight", mode)
            k = lin(xn, f"{p}.self_attn.k_proj.weight", mode)
            v = lin(xn, f"{p}.self_attn.v_proj.weight", mode)
            if has_qkv_bias:
                q = q + weights[f"{p}.self_attn.q_proj.bias"]
                k = k + weights[f"{p}.self_attn.k_proj.bias"]
                v = v + weights[f"{p}.self_attn.v_proj.bias"]
            q = q.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
            q = rope(q, head_dim, rope_theta, offset)
            k = rope(k, head_dim, rope_theta, offset)
            if kv_cache[i] is None:
                kv_cache[i] = (k, v)
            else:
                k = mx.concatenate([kv_cache[i][0], k], axis=2)
                v = mx.concatenate([kv_cache[i][1], v], axis=2)
                kv_cache[i] = (k, v)
            mask = "causal" if T > 1 else None
            ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5, mask=mask)
            ao = ao.transpose(0, 2, 1, 3).reshape(B, T, n_heads * head_dim)
            ao = lin(ao, f"{p}.self_attn.o_proj.weight", mode)
            h = h + ao
            hn = rms_norm(h, weights[f"{p}.post_attention_layernorm.weight"], rms_eps)
            g = lin(hn, f"{p}.mlp.gate_proj.weight", mode)
            u = lin(hn, f"{p}.mlp.up_proj.weight", mode)
            m = lin(g * mx.sigmoid(g) * u, f"{p}.mlp.down_proj.weight", mode)
            h = h + m
        h = rms_norm(h, weights["model.norm.weight"], rms_eps)
        return lin(h, "model.embed_tokens.weight", mode)

    ids = mx.array([prompt_ids], dtype=mx.int32)
    ref_logits = forward(ids, "bf16", [None] * n_layers, 0)
    mx.eval(ref_logits)
    top1_ref = np.asarray(mx.argmax(ref_logits[0], axis=-1))

    modes_out = {}
    ref_toks = None
    for mode in ("bf16", "binade_r4", "lossy_q8", "lossy_q4"):
        lg = forward(ids, mode, [None] * n_layers, 0)
        mx.eval(lg)
        ds = diff_stats(ref_logits, lg)
        t1 = np.asarray(mx.argmax(lg[0], axis=-1))
        ds["top1_agree"] = f"{int(np.count_nonzero(t1 == top1_ref))}/{t1.size}"

        def run_gen(n_tok: int):
            mx.reset_peak_memory()
            kv = [None] * n_layers
            t0 = time.perf_counter()
            out_l = forward(ids, mode, kv, 0)
            tok = int(mx.argmax(out_l[0, -1]).item())
            mx.synchronize()
            pf_ms = 1e3 * (time.perf_counter() - t0)
            toks = [tok]
            td0 = time.perf_counter()
            for step in range(1, n_tok):
                cur = mx.array([[tok]], dtype=mx.int32)
                out_l = forward(cur, mode, kv, len(prompt_ids) + step - 1)
                tok = int(mx.argmax(out_l[0, -1]).item())
                toks.append(tok)
            mx.synchronize()
            dt = time.perf_counter() - td0
            return toks, pf_ms, (n_tok - 1) / dt, int(mx.get_peak_memory())

        run_gen(4)  # warmup
        toks, pf_ms, tps, peak_mlx = run_gen(gen_tokens)
        if mode == "bf16":
            ref_toks = toks
        modes_out[mode] = {
            "lossy": mode.startswith("lossy_"),
            "prompt_logits_vs_bf16": ds,
            "prefill_ms": round(pf_ms, 2),
            "decode_tps": round(tps, 2),
            "greedy_agree_vs_bf16": f"{sum(a==b for a,b in zip(toks, ref_toks))}/{gen_tokens}",
            "peak_mlx_bytes_confounded": peak_mlx,
            "peak_mlx_note": "raw BF16 + R4 + Q8 + Q4 all resident in process during comparison; compare total_bytes for standalone weight footprint",
        }

    return {
        "model": name,
        "raw_bytes": raw_bytes,
        "raw_2d_bytes": raw_2d_bytes,
        "rice_disk_total_bytes": rice_2d_bytes + other_bytes,
        "rice_disk_bpw_2d": round(8 * rice_2d_bytes / (raw_2d_bytes / 2), 4),
        "rice_disk_saved_pct": round(100 * (1 - (rice_2d_bytes + other_bytes) / raw_bytes), 4),
        "rice_roundtrip_bit_exact": rice_ok,
        "r4_runtime_total_bytes": r4_2d_bytes + other_bytes,
        "r4_runtime_bpw_2d": round(8 * r4_2d_bytes / (raw_2d_bytes / 2), 4),
        "r4_runtime_saved_pct": round(100 * (1 - (r4_2d_bytes + other_bytes) / raw_bytes), 4),
        "lossy_q8_total_bytes": q8_2d_bytes + other_bytes,
        "lossy_q8_bpw_2d": round(8 * q8_2d_bytes / (raw_2d_bytes / 2), 4),
        "lossy_q4_total_bytes": q4_2d_bytes + other_bytes,
        "lossy_q4_bpw_2d": round(8 * q4_2d_bytes / (raw_2d_bytes / 2), 4),
        "encode_s": round(enc_s, 3),
        "modes": modes_out,
    }


def main() -> None:
    load_before = list(os.getloadavg())
    dev = mx.device_info()
    print(f"Binade + mlx-dfloat bench | MLX={mx.__version__} | device={dev['device_name']} ({dev['architecture']}) | loadavg={load_before}")
    print(f"binade._device()={br4._device()} | use_mma(32,896,896)={br4.use_mma(32,896,896)} | use_wide((4,896),896,896)={br4.use_wide((4,896),896,896)} | use_matvec(896,896)={br4.use_matvec(896,896)}")

    results: dict[str, Any] = {
        "env": {
            "python": platform.python_version(),
            "macos": platform.mac_ver()[0],
            "mlx_version": mx.__version__,
            "device": dev,
            "binade_pkg": "0.1.4",
            "binade_device": list(br4._device()),
            "binade_use_mma_M32_g17": br4.use_mma(32, 896, 896),
            "binade_use_wide_M4_g17": br4.use_wide((4, 896), 896, 896),
            "binade_use_matvec_g17": br4.use_matvec(896, 896),
            "mlx_dfloat_pkg": "0.2.2",
            "mlx_dfloat_backends": list(available_backends()),
            "loadavg_before": load_before,
        },
        "mlx_dfloat_canary": {},
        "mlx_dfloat_real_qwen": [],
        "binade_shapes": [],
        "binade_ring_buffer": {},
        "models": [],
    }

    # 1. mlx-dfloat packaged Qwen3-4B canary selftest + timing
    rep = selftest()
    results["mlx_dfloat_canary"]["selftest"] = rep.to_dict()
    print("mlx-dfloat selftest ok:", rep.ok, "seconds:", round(rep.seconds, 4))

    qwen = mx.load(str(QWEN_PATH))
    smollm = mx.load(str(SMOLLM_PATH))
    big_real = make_tiled_real_weight(qwen, 14336, 4096)

    # 2. mlx-dfloat real Qwen2.5-0.5B weights (encode DF11 -> Metal decode_group -> Level-A matmul)
    print("\n=== mlx-dfloat (DF11 Level-A decode-only) on Real Qwen Weights ===")
    for label, w in [
        ("qwen_l0_q_896x896", qwen["model.layers.0.self_attn.q_proj.weight"]),
        ("qwen_l0_gate_4864x896", qwen["model.layers.0.mlp.gate_proj.weight"]),
        ("qwen_l0_down_896x4864", qwen["model.layers.0.mlp.down_proj.weight"]),
        ("qwen_tiled_14336x4096", big_real),
    ]:
        N, K = w.shape
        try:
            mxg, tot_bytes, ok = encode_df11_group(w, max_len=24)
            bpw = 8 * tot_bytes / (N * K)
            x1 = mx.random.normal((1, K), dtype=mx.bfloat16)
            mx.eval(x1)
            # Measure Metal decode only (staged/auto via decode_group)
            us_dec = bench_op(lambda: decode_group(mxg, backend="metal").bits, warmup=3, reps=9, inner=1)
            # Level-A: decode -> reshape -> mx.matmul
            us_la = bench_op(
                lambda: mx.matmul(x1, decode_group(mxg, backend="metal").bits.view(mx.bfloat16).reshape(N, K).T),
                warmup=3, reps=9, inner=1
            )
            us_bf16 = bench_op(lambda: mx.matmul(x1, w.T), warmup=3, reps=9, inner=5)
            eff_gbps = (w.nbytes / 1e9) / (us_dec / 1e6)
            rec = {
                "shape_label": label,
                "N": N,
                "K": K,
                "raw_bytes": w.nbytes,
                "df11_bytes": tot_bytes,
                "bpw": round(bpw, 4),
                "saved_pct": round(100 * (1 - tot_bytes / w.nbytes), 3),
                "roundtrip_bit_exact": ok,
                "metal_decode_us": round(us_dec, 2),
                "metal_decode_out_gbps": round(eff_gbps, 2),
                "level_a_dec_matmul_M1_us": round(us_la, 2),
                "mlx_bf16_M1_us": round(us_bf16, 2),
                "level_a_vs_bf16_x": round(us_bf16 / us_la, 3),
            }
            results["mlx_dfloat_real_qwen"].append(rec)
            print(f"  {label:24s} bpw={bpw:.3f} rt={ok} dec={us_dec:7.1f}us ({eff_gbps:.1f} GB/s out) LevelA={us_la:7.1f}us vs bf16={us_bf16:6.1f}us ({rec['level_a_vs_bf16_x']:.2f}x)")
        except Exception as exc:
            print(f"  {label} FAILED: {exc}")
            results["mlx_dfloat_real_qwen"].append({"shape_label": label, "error": str(exc)})

    # 3. Binade R4 shape benchmark + exactness vs MLX 0.32.2 BF16
    print("\n=== Binade (Rice disk / R4 runtime) on M5 Max ===")
    rng = np.random.default_rng(12345)
    csprng_bf16 = mx.array(rng.integers(0, 65536, size=(4096, 4096), dtype=np.uint16)).view(mx.bfloat16)
    mx.eval(csprng_bf16)

    for label, w in [
        ("qwen_tiled_14336x4096", big_real),
        ("qwen_l0_gate_4864x896", qwen["model.layers.0.mlp.gate_proj.weight"]),
        ("qwen_l0_down_896x4864", qwen["model.layers.0.mlp.down_proj.weight"]),
        ("qwen_l0_q_896x896", qwen["model.layers.0.self_attn.q_proj.weight"]),
        ("qwen_embed_151936x896", qwen["model.embed_tokens.weight"]),
        ("csprng_control_4096x4096", csprng_bf16),
    ]:
        N, K = w.shape
        a, rice_b, r4_b, rice_ok = build_binade_r4_from_bf16(w)
        mod = br4.R4Linear(a)
        dw = mod.dense()
        mx.eval(dw)
        r4_ok = bool(mx.array_equal(w.view(mx.uint16), dw.view(mx.uint16)).item())
        del dw
        rice_bpw = 8 * rice_b / (N * K)
        r4_bpw = 8 * r4_b / (N * K)
        print(f"  [{label}] rice_bpw={rice_bpw:.4f} (rt={rice_ok}) r4_bpw={r4_bpw:.4f} (rt={r4_ok})")
        for M in ([1, 4, 8, 16, 32, 128] if label == "qwen_tiled_14336x4096" else [1, 8, 32]):
            x = mx.random.normal((M, K), dtype=mx.bfloat16)
            mx.eval(x)
            y_ref = mx.matmul(x, w.T)
            y_bin = mod(x)
            mx.eval(y_ref, y_bin)
            ds = diff_stats(y_ref, y_bin)
            inner = 5 if label == "qwen_tiled_14336x4096" else 10
            us_bf16 = bench_op(lambda: mx.matmul(x, w.T), warmup=4, reps=11, inner=inner)
            us_bin = bench_op(lambda: mod(x), warmup=4, reps=11, inner=inner)
            route = "matvec" if (M == 1 and br4.use_matvec(N, K)) else ("wide" if br4.use_wide(x.shape, N, K) else ("r4_gemm" if br4.use_mma(M, N, K) else "rebuild+matmul"))
            rec = {
                "shape_label": label,
                "N": N,
                "K": K,
                "M": M,
                "route": route,
                "rice_bpw": round(rice_bpw, 4),
                "r4_bpw": round(r4_bpw, 4),
                "rice_rt_exact": rice_ok,
                "r4_rt_exact": r4_ok,
                "vs_mlx_bf16": ds,
                "mlx_bf16_us": round(us_bf16, 2),
                "binade_r4_us": round(us_bin, 2),
                "speedup_vs_mlx_bf16": round(us_bf16 / us_bin, 3) if us_bin > 0 else 0.0,
            }
            results["binade_shapes"].append(rec)
            print(
                f"    M={M:3d} route={route:14s} bf16={us_bf16:7.1f}us bin={us_bin:7.1f}us "
                f"({rec['speedup_vs_mlx_bf16']:.2f}x) diffs={ds['bit_diffs']} max_ulp={ds['max_ulp_diff']}"
            )
        del mod, a

    # 4. Ring-buffer across all 48 Qwen [4864, 896] matrices (418 MB >> SLC)
    ring_w, ring_m = [], []
    r4_ring_bytes = 0
    for i in range(24):
        for proj in ("gate_proj", "up_proj"):
            ww = qwen[f"model.layers.{i}.mlp.{proj}.weight"]
            ring_w.append(ww)
            a, _, r4b, _ = build_binade_r4_from_bf16(ww)
            r4_ring_bytes += r4b
            ring_m.append(br4.R4Linear(a))
    total_ring_bytes = sum(ww.nbytes for ww in ring_w)
    x1 = mx.random.normal((1, 896), dtype=mx.bfloat16)
    mx.eval(x1)
    ms_b = bench_op(lambda: [mx.matmul(x1, ww.T) for ww in ring_w], warmup=2, reps=7, inner=1) / 1e3
    ms_r = bench_op(lambda: [mm(x1) for mm in ring_m], warmup=2, reps=7, inner=1) / 1e3
    results["binade_ring_buffer"] = {
        "n_mats": len(ring_w),
        "raw_bytes": total_ring_bytes,
        "r4_bytes": r4_ring_bytes,
        "r4_bpw": round(8 * r4_ring_bytes / (total_ring_bytes / 2), 4),
        "bf16_sweep_ms": round(ms_b, 3),
        "binade_r4_sweep_ms": round(ms_r, 3),
        "speedup": round(ms_b / ms_r, 3),
        "bf16_eff_gbps": round((total_ring_bytes / 1e9) / (ms_b / 1e3), 1),
        "binade_eff_bf16_gbps": round((total_ring_bytes / 1e9) / (ms_r / 1e3), 1),
    }
    print(f"\n[Ring 48x(4864x896) = {total_ring_bytes/1e6:.1f} MB] bf16={ms_b:.3f}ms ({results['binade_ring_buffer']['bf16_eff_gbps']} GB/s) binade={ms_r:.3f}ms ({results['binade_ring_buffer']['speedup']:.2f}x)")
    del ring_w, ring_m

    # 5. Full Models: Qwen2.5-0.5B & SmolLM2-135M (BF16 vs Binade R4 vs Lossy Q8 vs Lossy Q4)
    print("\n=== Full End-to-End Models ===")
    qwen_ids = [151644, 872, 198, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300]
    m1 = run_full_model_suite("Qwen2.5-0.5B", qwen, 24, 14, 2, 64, 1e-6, 1e6, True, qwen_ids, gen_tokens=32)
    results["models"].append(m1)
    print("Qwen2.5-0.5B:", json.dumps(m1, indent=2))

    smol_ids = [1, 2, 3, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130]
    m2 = run_full_model_suite("SmolLM2-135M", smollm, 30, 9, 3, 64, 1e-5, 1e5, False, smol_ids, gen_tokens=32)
    results["models"].append(m2)
    print("SmolLM2-135M:", json.dumps(m2, indent=2))

    # Also measure Granite-Embed-125M BF16 compression sizes (Rice + R4) quickly
    granite = mx.load(str(GRANITE_PATH))
    g_raw2d = g_rice = g_r4 = 0
    g_ok = True
    for k, v in granite.items():
        if v.ndim == 2 and v.dtype == mx.bfloat16:
            g_raw2d += v.nbytes
            _, rb, r4b, ok = build_binade_r4_from_bf16(v)
            g_rice += rb
            g_r4 += r4b
            g_ok = g_ok and ok
    results["granite_embed_125m_binade"] = {
        "raw_2d_bytes": g_raw2d,
        "rice_bytes": g_rice,
        "rice_bpw": round(8 * g_rice / (g_raw2d / 2), 4),
        "r4_bytes": g_r4,
        "r4_bpw": round(8 * g_r4 / (g_raw2d / 2), 4),
        "rice_rt_exact": g_ok,
    }

    results["env"]["loadavg_after"] = list(os.getloadavg())
    results["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out_path = OUT_DIR / "binade_dfloat_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path} (loadavg after={results['env']['loadavg_after']})")


if __name__ == "__main__":
    main()
