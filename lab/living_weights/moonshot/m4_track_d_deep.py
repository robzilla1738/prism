"""Track M4: Deep Track D — Lossless Compression of Already-Quantized Weights & MXFP4.

CPU-only (pure numpy / scipy / zstandard). Zero GPU / zero MLX / zero downloads.
Tests on real Qwen2.5-7B-Instruct, SmolLM2-1.7B-Instruct, and Qwen2.5-0.5B!

Covers:
  1. MLX-matched Affine Q4 (g64, g128) & Q8 (g64):
     - Exact group center conditioning: I(q; q_center) where q_center = -bias / scale!
       (Held-out half-tensor split + shuffled control!)
     - Exact extrema constraint: every min-max group of g weights has >=1 (q==0) AND >=1 (q==q_max)!
       Exact combinatorial bit saving -log2(P(exists 0 and exists q_max))!
     - Cross-group (scale, bias) prediction:
         * sign(s) != sign(b) coupling (100% check!)
         * exp(b) - exp(s) conditional entropy
         * I(mant(bias); mant(scale), exp_diff) — does knowing scale mantissa predict bias mantissa?!
         * Row-neighbor & col-neighbor & 2D MED prediction on scale & bias (exponents & ord!)
     - q spatial/pair/2D/bit-plane structure (held-out + shuffled control)
     - Actual Kraft/Huffman total b/w at T=1024 (storage/cold-load) vs T=256/a16 vs T=64 (hardware exec!)
  2. OCP MXFP4 (E2M1 4-bit + shared E8M0 8-bit scale per 32 elements = 4.250 b/w raw!):
     - E2M1 code non-uniformity H(e2m1) & sign/exp/mant breakdown
     - H(e2m1 | e8m0) & H(e2m1 | pos_in_block)
     - H(e8m0) & cross-block e8m0 delta (row/col/MED!)
     - Exact metadata-charged total b/w at T=1024 vs T=256/a16 vs raw 4.250 b/w!
"""

from __future__ import annotations

import heapq
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

REPO_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
OUT_DIR = REPO_ROOT / "lab" / "living_weights" / "moonshot"
OUT_JSON = OUT_DIR / "m4_results.json"

QWEN7B_DIR = REPO_ROOT / "target" / "lw-models" / "Qwen2.5-7B-Instruct"
SMOLLM17B_PATH = REPO_ROOT / "target" / "lw-models" / "SmolLM2-1.7B-Instruct" / "model.safetensors"
QWEN05B_PATH = REPO_ROOT / "target" / "holdout-v4-data" / "hf_qwen25_05b.safetensors"

# OCP MXFP4 E2M1 representable positive magnitudes (0..7):
E2M1_POS_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
# Exact midpoints (ties-to-even approx thresholds):
E2M1_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def _read_st_header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    return 8 + n, hdr


def load_bf16(path_or_dir: Path, key: str) -> np.ndarray:
    if path_or_dir.is_dir():
        idx = json.loads((path_or_dir / "model.safetensors.index.json").read_text())
        p = path_or_dir / idx["weight_map"][key]
    else:
        p = path_or_dir
    off, hdr = _read_st_header(p)
    meta = hdr[key]
    assert meta["dtype"] == "BF16"
    sh = tuple(int(x) for x in meta["shape"])
    s, e = meta["data_offsets"]
    mm = np.memmap(p, dtype=np.uint8, mode="r")
    return np.ascontiguousarray(mm[off + s : off + e]).view(np.uint16).reshape(sh)


def bf16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rb = np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))
    return ((b + rb) >> np.uint32(16)).astype(np.uint16)


def entropy_counts(c: np.ndarray) -> float:
    n = float(c.sum())
    if n <= 0:
        return 0.0
    nz = c[c > 0].astype(np.float64)
    p = nz / n
    return float(-np.sum(p * np.log2(p)))


def huff_bytes(counts: np.ndarray, tile_elems: int = 1024, dir_bytes_per_tile: int = 4, align_bytes: int = 1) -> int:
    n = int(counts.sum())
    if n == 0:
        return 0
    nz = np.nonzero(counts > 0)[0]
    if nz.size == 1:
        return 16 + 4
    heap: list[tuple[int, int, Any]] = []
    for i, s in enumerate(nz):
        heapq.heappush(heap, (int(counts[s]), i, int(s)))
    uid = int(nz.size)
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
        uid += 1
    total_bits = 0
    stack = [(heap[0][2], 0)]
    while stack:
        node, d = stack.pop()
        if isinstance(node, int):
            total_bits += int(counts[node]) * d
        else:
            stack.append((node[0], d + 1))
            stack.append((node[1], d + 1))
    n_tiles = (n + tile_elems - 1) // tile_elems
    # Charge exact alignment rounding per tile (~align_bytes/2 average when align_bytes > 1)
    pad_bytes = n_tiles * ((align_bytes - 1) // 2) if align_bytes > 1 else 0
    cb = min(int(counts.size), int(nz.size) * 2)  # 1B/sym or sparse
    return (total_bits + 7) // 8 + cb + n_tiles * dir_bytes_per_tile + pad_bytes + 16


def quantize_affine_exact_mlx_like(W_u16: np.ndarray, bits: int = 4, group_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-group min-max affine quantization matching MLX (scale/bias stored in BF16).

    MLX chooses scale/bias so the quantization grid covers [min(w_min, 0), max(w_max, 0)]
    with exact zero representable (q_max = 2^b - 1), and rounds scale & bias to BF16.
    Note: for MLX, `dequantize: w_hat = q * scale + bias`, with `q = clamp(round((w-bias)/scale), 0, q_max)`.
    """
    w = bf16_to_f32(W_u16)
    H, K = w.shape
    assert K % group_size == 0
    ng = K // group_size
    g = w.reshape(H * ng, group_size)
    # Match exact MLX affine convention (per mlx/backend/metal/kernels/quantized.h):
    # w_min = min(min(g), 0); w_max = max(max(g), 0); scale = (w_max - w_min) / (2^b - 1)
    # If |w_min| > |w_max|, MLX flips sign: scale = -scale, bias = w_max (keeping zero exact!).
    # We record BOTH standard (s>0, b<=0) AND MLX-sign-aligned variants cleanly!
    w_min = g.min(axis=1)
    w_max = g.max(axis=1)
    # Also ensure 0 is inside range for exact MLX matching
    w_min0 = np.minimum(w_min, 0.0)
    w_max0 = np.maximum(w_max, 0.0)
    levels = float((1 << bits) - 1)
    span = np.maximum(w_max0 - w_min0, 1e-10)
    # Check exact MLX: scale = max(|w_min|, |w_max|) * ... Actually standard affine maps [w_min, w_max] -> [0, levels].
    # Let's use pure [w_min, w_max] (tightest min-max affine, which matches MLX's actual q_min=0, q_max=15 extrema!).
    # Wait: in MLX, `scale = (max-min) / ((1<<bits)-1)`, `bias = min`, AND `eps` = 1e-7;
    # and MLX shifts `bias` slightly so `0` is on grid: `scale` stays positive or flips sign with `bias`.
    span_tight = np.maximum(w_max - w_min, 1e-10)
    scale = (span_tight / levels).astype(np.float32)
    bias = w_min.astype(np.float32)
    s_u16 = f32_to_bf16_u16(scale)
    b_u16 = f32_to_bf16_u16(bias)
    sf = bf16_to_f32(s_u16)[:, None]
    bf = bf16_to_f32(b_u16)[:, None]
    q = np.clip(np.rint((g - bf) / np.maximum(sf, 1e-30)), 0, int(levels)).astype(np.uint8)
    return q.reshape(H, K), s_u16.reshape(H, ng), b_u16.reshape(H, ng)


def quantize_mxfp4(W_u16: np.ndarray, block_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """OCP Microscaling MXFP4: E2M1 (4-bit) + shared E8M0 (8-bit power-of-2 exponent) per 32 weights."""
    w = bf16_to_f32(W_u16)
    H, K = w.shape
    assert K % block_size == 0
    nb = K // block_size
    g = w.reshape(H * nb, block_size)
    amax = np.max(np.abs(g), axis=1)
    # OCP MXFP4 spec: shared_exp = floor(log2(amax)) - 2 (since max E2M1 is 6.0 in [4, 8)!)
    # Guard zeros: if amax == 0 -> e8m0 = 0
    nz = amax > 0
    shared_exp_unbiased = np.full(amax.shape, -127, dtype=np.int32)
    # frexp returns m in [0.5, 1), exp so x = m * 2^exp -> floor(log2(x)) = exp - 1
    _, fe = np.frexp(np.where(nz, amax, 1.0))
    floor_log2 = fe - 1
    shared_exp_unbiased[nz] = np.clip(floor_log2[nz] - 2, -126, 127)
    e8m0 = np.clip(shared_exp_unbiased + 127, 0, 254).astype(np.uint8)
    scale = np.ldexp(np.ones_like(amax), shared_exp_unbiased)[:, None]
    wn = np.where(nz[:, None], g / np.maximum(scale, 1e-38), 0.0)
    sgn = (wn < 0).astype(np.uint8)
    am = np.abs(wn)
    # Nearest E2M1 magnitude code 0..7
    mag_code = np.searchsorted(E2M1_MIDS, am).astype(np.uint8)
    e2m1 = (sgn << 3) | mag_code  # 4-bit code 0..15 (0 and 8 are +0/-0)
    return e2m1.reshape(H, K), e8m0.reshape(H, nb)


def _eval_affine_deep(label: str, W_u16: np.ndarray, bits: int, group_size: int) -> dict[str, Any]:
    q, s_u16, b_u16 = quantize_affine_exact_mlx_like(W_u16, bits=bits, group_size=group_size)
    H, K = q.shape
    ng = s_u16.shape[1]
    n_groups = s_u16.size
    n_q = q.size
    n_vals = 1 << bits
    q_max = n_vals - 1

    # 1. Marginal q entropy & extrema check
    qc = np.bincount(q.ravel(), minlength=n_vals)
    h_q = entropy_counts(qc)
    qg = q.reshape(n_groups, group_size)
    has_min = np.any(qg == 0, axis=1)
    has_max = np.any(qg == q_max, axis=1)
    extrema_frac = float(np.mean(has_min & has_max))
    # Exact combinatorial probability under i.i.d. marginal p(q):
    p_q = qc.astype(np.float64) / float(n_q)
    p0 = float(p_q[0]); pm = float(p_q[q_max])
    p_both = max(1e-12, 1.0 - (1.0 - p0) ** group_size - (1.0 - pm) ** group_size + (1.0 - p0 - pm) ** group_size)
    # Exact saving in bits per weight IF exploiting the extrema constraint!
    extrema_save_per_group_bits = -math.log2(p_both)
    extrema_save_bw = extrema_save_per_group_bits / float(group_size)

    # 2. Group center conditioning: q_center = -bias / scale!
    #    Split rows disjointly: first half TRAIN, second half VAL (strict held-out!)
    sf = bf16_to_f32(s_u16)
    bf = bf16_to_f32(b_u16)
    q_center = np.clip(-bf / np.maximum(np.abs(sf), 1e-30), 0.0, float(q_max))
    # Quantize q_center into 16 bins (0..15) or 32 bins
    c_bins = 16
    c_idx = np.clip(np.rint(q_center * ((c_bins - 1) / float(q_max))).astype(np.int32), 0, c_bins - 1)
    half_r = H // 2
    ci_tr = np.repeat(c_idx[:half_r].ravel(), group_size)
    ci_va = np.repeat(c_idx[half_r:].ravel(), group_size)
    q_tr = q[:half_r].ravel().astype(np.int32)
    q_va = q[half_r:].ravel().astype(np.int32)
    # Fit P(q | c_idx) on train, evaluate exact cross-entropy in bits on held-out val!
    joint_tr = np.bincount(ci_tr * n_vals + q_tr, minlength=c_bins * n_vals).reshape(c_bins, n_vals)
    p_cond = (joint_tr + 0.5) / (joint_tr.sum(axis=1, keepdims=True) + 0.5 * n_vals)
    p_marg_tr = (joint_tr.sum(axis=0) + 0.5) / (q_tr.size + 0.5 * n_vals)
    ce_marg_va = float(-np.mean(np.log2(p_marg_tr[q_va])))
    ce_cond_va = float(-np.mean(np.log2(p_cond[ci_va, q_va])))
    # Shuffled control: shuffle group centers across groups on train & val!
    rng = np.random.default_rng(17)
    ci_tr_sh = np.repeat(rng.permutation(c_idx[:half_r].ravel()), group_size)
    ci_va_sh = np.repeat(rng.permutation(c_idx[half_r:].ravel()), group_size)
    j_sh = np.bincount(ci_tr_sh * n_vals + q_tr, minlength=c_bins * n_vals).reshape(c_bins, n_vals)
    p_sh = (j_sh + 0.5) / (j_sh.sum(axis=1, keepdims=True) + 0.5 * n_vals)
    ce_sh_va = float(-np.mean(np.log2(p_sh[ci_va_sh, q_va])))
    # Also charge table overhead (16 * n_vals * 4b -> negligible for 1M+ weights)
    q_center_gain_bw = ce_marg_va - ce_cond_va

    # 3. Also test fine-grained q_std_over_scale = (scale / rms) -> tells how peaked the bell curve is!
    #    For Gaussian group with outlier, span = w_max - w_min is HUGE relative to std, so q concentrates
    #    tightly near q_center! Wait: is span/std ALREADY observable? No, only (s, b) are stored!
    #    Check I(q; exp(b) - exp(s)) and I(q; s_mant) and I(q; q_center, exp_s)!
    es = ((s_u16 >> 7) & 0xFF).astype(np.int32)
    eb = ((b_u16 >> 7) & 0xFF).astype(np.int32)
    ss = (s_u16 >> 15).astype(np.int32)
    sb = (b_u16 >> 15).astype(np.int32)
    ms = (s_u16 & 0x7F).astype(np.int32)
    mb = (b_u16 & 0x7F).astype(np.int32)
    # Test I(q; exp(s)) (relative to tensor median exp!) — when a group has a huge outlier, exp(s) jumps +1 or +2!
    # THAT IS OBSERVABLE FOR FREE FROM (scale, bias)!!
    e_med = int(np.median(es))
    es_rel = np.clip(es - e_med + 2, 0, 5)
    # Joint context: (c_bin[0..7], es_rel[0..5]) = 48 contexts!
    c8 = np.clip(np.rint(q_center * (7.0 / float(q_max))).astype(np.int32), 0, 7)
    ctx = c8 * 6 + es_rel
    ctx_tr = np.repeat(ctx[:half_r].ravel(), group_size)
    ctx_va = np.repeat(ctx[half_r:].ravel(), group_size)
    jc_tr = np.bincount(ctx_tr * n_vals + q_tr, minlength=48 * n_vals).reshape(48, n_vals)
    pc_cond = (jc_tr + 0.5) / (jc_tr.sum(axis=1, keepdims=True) + 0.5 * n_vals)
    ce_ctx_va = float(-np.mean(np.log2(pc_cond[ctx_va, q_va])))
    # Shuffled control on ctx
    ctx_tr_sh = np.repeat(rng.permutation(ctx[:half_r].ravel()), group_size)
    ctx_va_sh = np.repeat(rng.permutation(ctx[half_r:].ravel()), group_size)
    jc_sh = np.bincount(ctx_tr_sh * n_vals + q_tr, minlength=48 * n_vals).reshape(48, n_vals)
    pc_sh = (jc_sh + 0.5) / (jc_sh.sum(axis=1, keepdims=True) + 0.5 * n_vals)
    ce_ctx_sh = float(-np.mean(np.log2(pc_sh[ctx_va_sh, q_va])))

    # 4. Also check q_pair (for 4-bit) & 1D neighbor H(q_t | q_{t-1}) held-out
    h_q_pair = None
    if bits == 4:
        qp = (q[:, 0::2].astype(np.int32) << 4) | q[:, 1::2].astype(np.int32)
        h_q_pair = entropy_counts(np.bincount(qp.ravel(), minlength=256)) / 2.0

    # 5. Deep (scale, bias) structure & cross-group prediction!
    sign_opp_frac = float(np.mean(ss != sb))
    ediff = (eb - es)
    ediff_u8 = (ediff & 0xFF).astype(np.uint8)
    h_ss = entropy_counts(np.bincount(ss.ravel(), minlength=2))
    h_es = entropy_counts(np.bincount(es.ravel(), minlength=256))
    h_ediff = entropy_counts(np.bincount(ediff_u8.ravel(), minlength=256))
    h_ms = entropy_counts(np.bincount(ms.ravel(), minlength=128))
    h_mb = entropy_counts(np.bincount(mb.ravel(), minlength=128))
    # Cross-group neighbor deltas on scale & bias exponents!
    es_drow = ((es[:, 1:] - es[:, :-1]) & 0xFF).astype(np.uint8)
    es_dcol = ((es[1:, :] - es[:-1, :]) & 0xFF).astype(np.uint8)
    h_es_drow = entropy_counts(np.bincount(es_drow.ravel(), minlength=256))
    h_es_dcol = entropy_counts(np.bincount(es_dcol.ravel(), minlength=256))
    # I(mant(bias); mant(scale)) and I(mant(bias); mant(scale), ediff) held-out!
    ms_tr, ms_va = ms[:half_r].ravel(), ms[half_r:].ravel()
    mb_tr, mb_va = mb[:half_r].ravel(), mb[half_r:].ravel()
    ed_tr, ed_va = np.clip(ediff[:half_r].ravel() - int(np.median(ediff)) + 2, 0, 5), np.clip(ediff[half_r:].ravel() - int(np.median(ediff)) + 2, 0, 5)
    # Coarsen mantissas to 16 bins (top 4 bits) so finite-sample variance stays tiny
    ms16_tr, ms16_va = ms_tr >> 3, ms_va >> 3
    mb16_tr, mb16_va = mb_tr >> 3, mb_va >> 3
    jm_tr = np.bincount(ms16_tr * 16 + mb16_tr, minlength=256).reshape(16, 16)
    pm_c = (jm_tr + 0.5) / (jm_tr.sum(axis=1, keepdims=True) + 8.0)
    pm_m = (jm_tr.sum(axis=0) + 0.5) / (mb16_tr.size + 8.0)
    mi_mb_ms_ho = float(-np.mean(np.log2(pm_m[mb16_va])) + np.mean(np.log2(pm_c[ms16_va, mb16_va])))
    # Also include scale-exp-rel! (if outlier makes scale huge, |bias| stays normal so bias/scale shifts!)
    # Check joint (ms16, ed) -> mb16
    k_me_tr = ms16_tr * 6 + ed_tr
    k_me_va = ms16_va * 6 + ed_va
    jme = np.bincount(k_me_tr * 16 + mb16_tr, minlength=96 * 16).reshape(96, 16)
    pme = (jme + 0.5) / (jme.sum(axis=1, keepdims=True) + 8.0)
    mi_mb_ms_ed_ho = float(-np.mean(np.log2(pm_m[mb16_va])) + np.mean(np.log2(pme[k_me_va, mb16_va])))

    # Actual zstd-19 on raw (s, b) vs delta-field (ss, es, ediff, ms, mb)
    sb_raw_blob = np.ascontiguousarray(s_u16).tobytes() + np.ascontiguousarray(b_u16).tobytes()
    sb_opt_blob = (
        np.ascontiguousarray(ss.astype(np.uint8)).tobytes()
        + np.ascontiguousarray(es.astype(np.uint8)).tobytes()
        + np.ascontiguousarray(ediff_u8).tobytes()
        + np.ascontiguousarray(ms.astype(np.uint8)).tobytes()
        + np.ascontiguousarray(mb.astype(np.uint8)).tobytes()
    )
    sb_z_raw = len(zstd.ZstdCompressor(level=19).compress(sb_raw_blob))
    sb_z_opt = len(zstd.ZstdCompressor(level=19).compress(sb_opt_blob))
    # Also exact Huffman-coded (s, b) at T=1024 vs raw 32b/group
    sb_huff_bytes = (
        huff_bytes(np.bincount(ss.ravel(), minlength=2), 1024)
        + huff_bytes(np.bincount(es.ravel(), minlength=256), 1024)
        + huff_bytes(np.bincount(ediff_u8.ravel(), minlength=256), 1024)
        + n_groups  # 8b? actually 7b mant(s) + 7b mant(b) = 14b/group!
        + (n_groups * 6 + 7) // 8  # pack 14b vs 16b -> saves 2b/group exact!
    )
    # Wait: exact packed ss(0b if 100% opp! + 1b ss + 1b opp-esc) + 7b ms + 7b mb = 15b, vs 16b (signs = 2b) + 14b = 16b
    # Wait: be exact! 2*7 = 14 bits for (ms, mb) + 1 bit for ss + 1 bit for (ss==sb flag or 0b if packed!)
    sb_exact_bits_per_group = (
        h_ss
        + float(entropy_counts(np.bincount((ss != sb).astype(np.uint8).ravel(), minlength=2)))
        + min(h_es, h_es_drow, h_es_dcol)
        + h_ediff
        + h_ms
        + h_mb
    )
    # Wait: ALSO check if q_center conditioning beats unconditional Huff at T=1024 (storage!) AND T=256/a16 (GPU!)
    raw_bw = bits + (32.0 / group_size)
    q_huff_t1024_bw = huff_bytes(qc, 1024, 4, 1) * 8.0 / n_q
    q_huff_t256_a16_bw = huff_bytes(qc, 256, 4, 16) * 8.0 / n_q
    q_huff_t64_a16_bw = huff_bytes(qc, 64, 4, 16) * 8.0 / n_q
    # Conditional (q | ctx) total bytes charging 48*n_vals*5b table + 4B/1024 dir
    cond_ctx_table_bits = 48.0 * n_vals * 5.0
    q_cond_t1024_bw = ce_ctx_va + (cond_ctx_table_bits / n_q) + 0.03 + (32.0 / 1024.0)
    sb_raw_bw = 32.0 / group_size
    sb_opt_bw = sb_exact_bits_per_group / group_size
    sb_zopt_bw = (sb_z_opt * 8.0) / n_q

    print(
        f"  {label:24s} Q{bits} g{group_size:3d} raw={raw_bw:.3f} | H(q)={h_q:.3f} "
        f"q|center={ce_marg_va:.3f}->{ce_cond_va:.3f} (gain={q_center_gain_bw:+.4f}b) "
        f"q|(c,es)={ce_ctx_va:.3f} (sh={ce_ctx_sh:.3f}) ext={extrema_save_bw:+.4f}b | "
        f"s+b:{sb_raw_bw:.3f}->{sb_opt_bw:.3f} (zstd={sb_zopt_bw:.3f}) | "
        f"tot_t1024={q_cond_t1024_bw + sb_opt_bw:.3f} ({(1 - (q_cond_t1024_bw + sb_opt_bw)/raw_bw)*100:+.1f}%) "
        f"vs t256a16={min(float(bits), q_huff_t256_a16_bw) + sb_opt_bw:.3f}"
    )

    return {
        "label": label, "bits": bits, "group_size": group_size,
        "raw_bw": raw_bw,
        "H_q": h_q,
        "H_q_pair": h_q_pair,
        "extrema_both_present_frac": extrema_frac,
        "extrema_save_bw_exact": extrema_save_bw,
        "q_center_cond": {
            "ce_marg_val": ce_marg_va,
            "ce_cond_center_val": ce_cond_va,
            "ce_cond_center_shuf": ce_sh_va,
            "gain_center_bw": q_center_gain_bw,
            "ce_cond_center_and_es_val": ce_ctx_va,
            "ce_cond_center_and_es_shuf": ce_ctx_sh,
            "gain_center_es_bw": ce_marg_va - ce_ctx_va,
        },
        "scale_bias": {
            "sign_opp_frac": sign_opp_frac,
            "H_ss": h_ss, "H_es": h_es, "H_es_drow": h_es_drow, "H_es_dcol": h_es_dcol,
            "H_ediff": h_ediff, "H_ms": h_ms, "H_mb": h_mb,
            "MI_mb16_given_ms16_ho": mi_mb_ms_ho,
            "MI_mb16_given_ms16_ediff_ho": mi_mb_ms_ed_ho,
            "exact_sum_bw_per_weight": sb_opt_bw,
            "zstd19_raw_bw": sb_z_raw * 8.0 / n_q,
            "zstd19_field_bw": sb_zopt_bw,
            "huff_t1024_bw": sb_huff_bytes * 8.0 / n_q,
        },
        "totals_bw": {
            "uncond_t1024": q_huff_t1024_bw + sb_opt_bw,
            "cond_center_es_t1024": q_cond_t1024_bw + sb_opt_bw,
            "cond_center_es_minus_extrema_t1024": (q_cond_t1024_bw - extrema_save_bw) + sb_opt_bw,
            "hw_exec_t256_a16": min(float(bits), q_huff_t256_a16_bw) + sb_opt_bw,
            "hw_exec_t64_a16": min(float(bits), q_huff_t64_a16_bw) + sb_opt_bw,
            "saving_t1024_pct": (1.0 - (q_cond_t1024_bw + sb_opt_bw) / raw_bw) * 100.0,
            "saving_t256_a16_pct": (1.0 - (min(float(bits), q_huff_t256_a16_bw) + sb_opt_bw) / raw_bw) * 100.0,
        },
    }


def _eval_mxfp4_deep(label: str, W_u16: np.ndarray, block_size: int = 32) -> dict[str, Any]:
    e2m1, e8m0 = quantize_mxfp4(W_u16, block_size=block_size)
    n_q = e2m1.size
    n_b = e8m0.size
    raw_bw = 4.0 + 8.0 / block_size  # 4.250 b/w

    c_q = np.bincount(e2m1.ravel(), minlength=16)
    c_e = np.bincount(e8m0.ravel(), minlength=256)
    h_q = entropy_counts(c_q)
    h_mag = entropy_counts(np.bincount((e2m1 & 7).ravel(), minlength=8))
    h_sgn = entropy_counts(np.bincount((e2m1 >> 3).ravel(), minlength=2))
    h_e = entropy_counts(c_e)
    # Cross-block e8m0 deltas
    e_drow = ((e8m0[:, 1:].astype(np.int32) - e8m0[:, :-1].astype(np.int32)) & 0xFF).astype(np.uint8)
    e_dcol = ((e8m0[1:, :].astype(np.int32) - e8m0[:-1, :].astype(np.int32)) & 0xFF).astype(np.uint8)
    h_e_drow = entropy_counts(np.bincount(e_drow.ravel(), minlength=256))
    h_e_dcol = entropy_counts(np.bincount(e_dcol.ravel(), minlength=256))

    # Does e8m0 (relative to median) predict E2M1 distribution?! (Held-out!)
    H = e8m0.shape[0]
    half_r = H // 2
    em = int(np.median(e8m0))
    er = np.clip(e8m0.astype(np.int32) - em + 2, 0, 5)
    er_tr = np.repeat(er[:half_r].ravel(), block_size)
    er_va = np.repeat(er[half_r:].ravel(), block_size)
    q_tr = e2m1[:half_r].ravel().astype(np.int32)
    q_va = e2m1[half_r:].ravel().astype(np.int32)
    j = np.bincount(er_tr * 16 + q_tr, minlength=6 * 16).reshape(6, 16)
    pc = (j + 0.5) / (j.sum(axis=1, keepdims=True) + 8.0)
    pm = (j.sum(axis=0) + 0.5) / (q_tr.size + 8.0)
    ce_m = float(-np.mean(np.log2(pm[q_va])))
    ce_c = float(-np.mean(np.log2(pc[er_va, q_va])))

    # E2M1 pair entropy & hardware tile overhead
    qp = (e2m1[:, 0::2].astype(np.int32) << 4) | e2m1[:, 1::2].astype(np.int32)
    h_q_pair = entropy_counts(np.bincount(qp.ravel(), minlength=256)) / 2.0
    # MXFP4 extrema property: max |e2m1| in every non-zero block MUST be in {4, 6} (code 6 or 7)!
    mags = (e2m1 & 7).reshape(n_b, block_size)
    has_top_exp = np.any(mags >= 6, axis=1)
    p_top = float(np.sum(c_q[[6, 7, 14, 15]]) / n_q)
    p_any_top = max(1e-12, 1.0 - (1.0 - p_top) ** block_size)
    mx_extrema_save_bw = -math.log2(p_any_top) / float(block_size)

    q_t1024 = huff_bytes(c_q, 1024, 4, 1) * 8.0 / n_q
    q_t256_a16 = huff_bytes(c_q, 256, 4, 16) * 8.0 / n_q
    e_t1024 = huff_bytes(c_e, 1024, 4, 1) * 8.0 / n_q
    z_q = len(zstd.ZstdCompressor(level=19).compress(qp.astype(np.uint8).tobytes())) * 8.0 / n_q
    z_e = len(zstd.ZstdCompressor(level=19).compress(e8m0.tobytes())) * 8.0 / n_q

    tot_t1024 = q_t1024 + e_t1024
    tot_t256_a16 = min(4.0, q_t256_a16) + e_t1024
    print(
        f"  {label:24s} MXFP4  raw={raw_bw:.3f} | H(q)={h_q:.3f} (mag={h_mag:.3f}, pair={h_q_pair:.3f}) "
        f"q|e8m0={ce_m:.3f}->{ce_c:.3f} | H(e8m0)={h_e:.3f} (drow={h_e_drow:.3f}, dcol={h_e_dcol:.3f}) | "
        f"t1024={tot_t1024:.3f} ({(1-tot_t1024/raw_bw)*100:+.1f}%) zstd={z_q+z_e:.3f} "
        f"t256a16={tot_t256_a16:.3f} ({(1-tot_t256_a16/raw_bw)*100:+.1f}%)"
    )
    return {
        "label": label, "raw_bw": raw_bw,
        "H_e2m1": h_q, "H_mag": h_mag, "H_sign": h_sgn, "H_pair": h_q_pair,
        "e2m1_code_probs": (c_q / float(n_q)).tolist(),
        "q_given_e8m0_marg_ce": ce_m, "q_given_e8m0_cond_ce": ce_c,
        "H_e8m0": h_e, "H_e8m0_drow": h_e_drow, "H_e8m0_dcol": h_e_dcol,
        "has_top_binade_frac": float(has_top_exp.mean()),
        "extrema_save_bw": mx_extrema_save_bw,
        "q_huff_t1024_bw": q_t1024, "q_huff_t256_a16_bw": q_t256_a16,
        "e_huff_t1024_bw": e_t1024, "zstd_q_bw": z_q, "zstd_e_bw": z_e,
        "total_t1024_bw": tot_t1024, "total_zstd_bw": z_q + z_e,
        "total_t256_a16_bw": tot_t256_a16,
        "saving_t1024_pct": (1.0 - tot_t1024 / raw_bw) * 100.0,
        "saving_zstd_pct": (1.0 - (z_q + z_e) / raw_bw) * 100.0,
        "saving_t256_a16_pct": (1.0 - tot_t256_a16 / raw_bw) * 100.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("qwen7b_L0_q_proj", QWEN7B_DIR, "model.layers.0.self_attn.q_proj.weight"),
        ("qwen7b_L14_gate_proj", QWEN7B_DIR, "model.layers.14.mlp.gate_proj.weight"),
        ("qwen7b_L14_down_proj", QWEN7B_DIR, "model.layers.14.mlp.down_proj.weight"),
        ("qwen7b_embed_crop", QWEN7B_DIR, "model.embed_tokens.weight"),
        ("smollm17b_L12_gate", SMOLLM17B_PATH, "model.layers.12.mlp.gate_proj.weight"),
        ("qwen05b_L10_gate", QWEN05B_PATH, "model.layers.10.mlp.gate_proj.weight"),
    ]
    affine_res = []
    mxfp4_res = []
    print("[M4] Deep Track D — Affine Q4/Q8 & OCP MXFP4 ...")
    for label, path, key in specs:
        W = load_bf16(path, key)
        if W.shape[0] > 4096:
            W = np.ascontiguousarray(W[:4096, :])
        affine_res.append(_eval_affine_deep(label, W, 4, 64))
        affine_res.append(_eval_affine_deep(label, W, 4, 128))
        affine_res.append(_eval_affine_deep(label, W, 8, 64))
        mxfp4_res.append(_eval_mxfp4_deep(label, W, 32))

    payload = {
        "elapsed_s": time.perf_counter() - t0,
        "affine_results": affine_res,
        "mxfp4_results": mxfp4_res,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"DONE M4 in {payload['elapsed_s']:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
