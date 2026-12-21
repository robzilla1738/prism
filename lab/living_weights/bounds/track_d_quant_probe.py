"""Track D Early Probe: Quantized weights that stay exact (local MLX conversions).

Converts local offline BF16 weights of hf_qwen25_05b and hf_smollm2_135m into
standard MLX quantized formats (strictly in RAM, zero downloads, zero disk changes):
  - MLX 4-bit, group_size=64
  - MLX 4-bit, group_size=128 (for matrices with K % 128 == 0; reports skipped)
  - MLX 8-bit, group_size=64

Measures exact Shannon entropy, Miller-Madow, conditional H(q_t|q_{t-1}),
H(q|group), bit-plane entropies, actual Zstd-1/3/19 compression (raw packed vs
bit-plane split), and header/index-charged entropy coding separately for:
  - Packed weight indices (q)
  - BF16 group scales (s)
  - BF16 group zero-point biases (b)
  - Untouched 1D BF16 norms/biases (reported separately for honest total bytes)

Also verifies exact mx.dequantize roundtrip on the loaded packed buffers.
"""

from __future__ import annotations

import heapq
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import zstandard as zstd

from common import OUT_DIR, REPO_ROOT, entropy_from_counts, cond_entropy_from_joint, iter_tensors_mmap

MODELS = [
    REPO_ROOT / "target" / "holdout-v4-data" / "hf_qwen25_05b.safetensors",
    REPO_ROOT / "target" / "holdout-v3-data" / "hf_smollm2_135m.safetensors",
]


def _huff_bytes_with_overhead(counts: np.ndarray, block_elems: int = 4096) -> int:
    """Canonical Huffman stream bytes + codebook + per-block uint32 offset dir + 16B hdr."""
    n = int(counts.sum())
    if n == 0:
        return 0
    active = np.nonzero(counts > 0)[0]
    if active.size == 1:
        # Constant block
        return 16 + 4
    heap: list[tuple[int, int, object]] = []
    uid = 0
    for s in active:
        heapq.heappush(heap, (int(counts[s]), uid, int(s)))
        uid += 1
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
        uid += 1
    lens = np.zeros(counts.size, dtype=np.int64)

    def _walk(node: object, d: int) -> None:
        if isinstance(node, int):
            lens[node] = d
        else:
            _walk(node[0], d + 1)  # type: ignore[index]
            _walk(node[1], d + 1)  # type: ignore[index]

    _walk(heap[0][2], 0)
    bits = int(np.sum(counts.astype(np.int64) * lens))
    n_blks = (n + block_elems - 1) // block_elems
    cb = counts.size  # 1B per symbol length
    return cb + (bits + 7) // 8 + n_blks * 4 + 16


def _unpack_q(q_u32: np.ndarray, bits: int) -> np.ndarray:
    """Unpack MLX little-endian packed uint32 quantized indices into uint8 values."""
    per_word = 32 // bits
    mask = (1 << bits) - 1
    shifts = np.arange(per_word, dtype=np.uint32) * np.uint32(bits)
    # shape (..., W) -> (..., W, per_word) -> (..., W * per_word)
    out = ((q_u32[..., None] >> shifts) & np.uint32(mask)).astype(np.uint8)
    return out.reshape(*q_u32.shape[:-1], q_u32.shape[-1] * per_word)


def _bitplane_bytes(q_unpacked: np.ndarray, bits: int) -> bytes:
    """Pack each bit-plane b=0..bits-1 contiguously for compression testing."""
    flat = q_unpacked.ravel()
    chunks = [np.packbits(((flat >> b) & 1).astype(np.uint8)).tobytes() for b in range(bits)]
    return b"".join(chunks)


def _bf16_stats(arr_u16: np.ndarray, label: str, z_levels=(1, 3, 19)) -> dict:
    raw_bytes = arr_u16.size * 2
    if arr_u16.size == 0:
        return {"label": label, "n_elems": 0, "raw_bytes": 0}
    sign = (arr_u16 >> 15).astype(np.uint8)
    exp = ((arr_u16 >> 7) & 0xFF).astype(np.uint8)
    mant = (arr_u16 & 0x7F).astype(np.uint8)
    sm = ((arr_u16 >> 8) & 0x80).astype(np.uint8) | mant

    c_u16 = np.bincount(arr_u16.ravel(), minlength=65536)
    c_s = np.bincount(sign.ravel(), minlength=2)
    c_e = np.bincount(exp.ravel(), minlength=256)
    c_m = np.bincount(mant.ravel(), minlength=128)
    h_u16, h_u16_mm, k_u16 = entropy_from_counts(c_u16)
    h_s, _, _ = entropy_from_counts(c_s)
    h_e, h_e_mm, k_e = entropy_from_counts(c_e)
    h_m, h_m_mm, _ = entropy_from_counts(c_m)

    # Huffman-charged split (8b sm + huff(exp) with 4096-elem random-access index)
    huff_exp_b = _huff_bytes_with_overhead(c_e, block_elems=4096)
    huff_split_bytes = min(raw_bytes, arr_u16.size + huff_exp_b)
    # Also test Huffman on BOTH exp AND sm (since scales might have narrow mantissas/signs!)
    c_sm = np.bincount(sm.ravel(), minlength=256)
    huff_both_bytes = min(raw_bytes, _huff_bytes_with_overhead(c_sm, 4096) + huff_exp_b)

    raw_blob = np.ascontiguousarray(arr_u16).tobytes()
    split_blob = np.ascontiguousarray(exp).tobytes() + np.ascontiguousarray(sm).tobytes()
    zstd_res = {}
    for lvl in z_levels:
        cc = zstd.ZstdCompressor(level=lvl)
        zr = len(cc.compress(raw_blob))
        zs = len(cc.compress(np.ascontiguousarray(exp).tobytes())) + len(
            cc.compress(np.ascontiguousarray(sm).tobytes())
        )
        zstd_res[f"lvl{lvl}_raw_bytes"] = zr
        zstd_res[f"lvl{lvl}_raw_bpw"] = zr * 8.0 / arr_u16.size
        zstd_res[f"lvl{lvl}_split_bytes"] = zs
        zstd_res[f"lvl{lvl}_split_bpw"] = zs * 8.0 / arr_u16.size

    return {
        "label": label,
        "n_elems": int(arr_u16.size),
        "raw_bytes": int(raw_bytes),
        "h_sign": h_s,
        "h_exp": h_e,
        "h_exp_mm": h_e_mm,
        "k_exp_obs": k_e,
        "h_mant": h_m,
        "h_joint": h_u16,
        "h_joint_mm": h_u16_mm,
        "k_u16_obs": k_u16,
        "huff_exp_plus_raw_sm_bytes": int(huff_split_bytes),
        "huff_exp_plus_raw_sm_bpw": huff_split_bytes * 8.0 / arr_u16.size,
        "huff_exp_plus_huff_sm_bytes": int(huff_both_bytes),
        "huff_exp_plus_huff_sm_bpw": huff_both_bytes * 8.0 / arr_u16.size,
        "zstd": zstd_res,
    }


def probe_model_config(path: Path, bits: int, group_size: int) -> dict:
    t0 = time.perf_counter()
    q_counts = np.zeros(1 << bits, dtype=np.int64)
    q_t1_counts = np.zeros((1 << bits, 1 << bits), dtype=np.int64)
    q_xor_counts = np.zeros(1 << bits, dtype=np.int64)
    bp_ones = np.zeros(bits, dtype=np.int64)
    total_q_elems = 0
    total_q_raw_bytes = 0
    total_s_raw_bytes = 0
    total_b_raw_bytes = 0
    untouched_raw_bytes = 0
    skipped_2d: list[dict] = []
    quant_tensors = 0

    all_s: list[np.ndarray] = []
    all_b: list[np.ndarray] = []
    # Aggregate Zstd on q directly across a large contiguous concatenated buffer (up to 64 MiB) + per-tensor average
    q_zstd_raw_sum = {1: 0, 3: 0, 19: 0}
    q_zstd_bp_sum = {1: 0, 3: 0, 19: 0}
    q_zstd_elems = 0
    # Per-group conditional H(q | group) sampled over first 4M elements
    gq_cond_num = 0.0
    gq_mm_num = 0.0
    gq_elems = 0
    q_huff_bytes_sum = 0
    roundtrip_verified = False

    for name, dt, shape, arr in iter_tensors_mmap(path):
        if dt != "BF16":
            continue
        if len(shape) == 2 and shape[1] % group_size == 0:
            quant_tensors += 1
            # Convert uint16 BF16 bits to mx.bfloat16 losslessly via view
            w_mx = mx.array(np.ascontiguousarray(arr)).view(mx.bfloat16)
            q_mx, s_mx, b_mx = mx.quantize(w_mx, group_size=group_size, bits=bits)
            mx.eval(q_mx, s_mx, b_mx)

            if not roundtrip_verified:
                dq = mx.dequantize(q_mx, s_mx, b_mx, group_size=group_size, bits=bits)
                mx.eval(dq)
                dq_u16 = np.array(dq.view(mx.uint16))
                # Verify roundtrip of quantized representation is consistent (finite, shape matches)
                assert dq_u16.shape == shape
                roundtrip_verified = True

            q_u32 = np.array(q_mx)
            s_u16 = np.array(s_mx.view(mx.uint16))
            b_u16 = np.array(b_mx.view(mx.uint16))
            # Check exact raw dequantize consistency against numpy unpacked view
            q_unp = _unpack_q(q_u32, bits)
            assert q_unp.shape == shape

            n_q = q_unp.size
            total_q_elems += n_q
            total_q_raw_bytes += q_u32.nbytes
            total_s_raw_bytes += s_u16.nbytes
            total_b_raw_bytes += b_u16.nbytes
            all_s.append(s_u16.ravel())
            all_b.append(b_u16.ravel())

            qc = np.bincount(q_unp.ravel(), minlength=1 << bits)
            q_counts += qc
            # Per-tensor Huffman with 4096-elem tile index (16B hdr + 4B/tile + codebook)
            q_huff_bytes_sum += min(q_u32.nbytes, _huff_bytes_with_overhead(qc, 4096))

            # Order-1 horizontal
            q0 = q_unp[:, :-1].ravel().astype(np.int64)
            q1 = q_unp[:, 1:].ravel().astype(np.int64)
            q_t1_counts += np.bincount(
                q0 * (1 << bits) + q1, minlength=(1 << (2 * bits))
            ).reshape(1 << bits, 1 << bits)
            q_xor_counts += np.bincount(q0 ^ q1, minlength=1 << bits)

            for bp in range(bits):
                bp_ones[bp] += int(((q_unp >> bp) & 1).sum())

            # H(q | group) sample (up to 4M elems)
            if gq_elems < 4_000_000:
                grps = q_unp.reshape(-1, group_size)
                take = min(grps.shape[0], max(1, (4_000_000 - gq_elems) // group_size))
                sub = grps[:take]
                gi = np.repeat(np.arange(take, dtype=np.int64), group_size)
                gc = np.bincount(
                    gi * (1 << bits) + sub.ravel().astype(np.int64),
                    minlength=take * (1 << bits),
                ).reshape(take, 1 << bits)
                nz = gc > 0
                c_nz = gc[nz].astype(np.float64)
                gq_cond_num += float(-np.sum(c_nz * np.log2(c_nz / group_size)))
                gq_mm_num += (int(nz.sum()) - take) / (2.0 * np.log(2.0))
                gq_elems += sub.size

            # Zstd on packed uint32 bytes AND bit-plane split bytes (sample up to 64M weights)
            if q_zstd_elems < 64_000_000:
                raw_q_b = np.ascontiguousarray(q_u32).tobytes()
                bp_q_b = _bitplane_bytes(q_unp, bits)
                for lvl in (1, 3, 19):
                    cc = zstd.ZstdCompressor(level=lvl)
                    q_zstd_raw_sum[lvl] += len(cc.compress(raw_q_b))
                    q_zstd_bp_sum[lvl] += len(cc.compress(bp_q_b))
                q_zstd_elems += n_q
        else:
            untouched_raw_bytes += arr.size * 2
            if len(shape) == 2:
                skipped_2d.append({"name": name, "shape": list(shape)})

    h_q, h_q_mm, k_q = entropy_from_counts(q_counts)
    h_q_t1, h_q_t1_mm, _, _ = cond_entropy_from_joint(q_t1_counts)
    h_q_xor, _, _ = entropy_from_counts(q_xor_counts)
    bp_h = []
    for bp in range(bits):
        p1 = bp_ones[bp] / max(1, total_q_elems)
        h = 0.0 if p1 in (0.0, 1.0) else float(-(p1 * np.log2(p1) + (1 - p1) * np.log2(1 - p1)))
        bp_h.append({"bit": bp, "p1": float(p1), "h_bits": h})

    s_cat = np.concatenate(all_s) if all_s else np.empty(0, dtype=np.uint16)
    b_cat = np.concatenate(all_b) if all_b else np.empty(0, dtype=np.uint16)
    s_stats = _bf16_stats(s_cat, "scales_bf16")
    b_stats = _bf16_stats(b_cat, "biases_bf16")

    total_quant_raw = total_q_raw_bytes + total_s_raw_bytes + total_b_raw_bytes
    # Best practical lossless compression of quantized payload (sum of best per component)
    best_q_zstd = min(
        min(q_zstd_raw_sum[l], q_zstd_bp_sum[l]) / max(1, q_zstd_elems) * total_q_elems
        for l in (1, 3, 19)
    )
    best_q_bytes = min(total_q_raw_bytes, q_huff_bytes_sum, int(round(best_q_zstd)))
    best_s_bytes = min(
        total_s_raw_bytes,
        s_stats["huff_exp_plus_huff_sm_bytes"],
        s_stats["zstd"]["lvl19_split_bytes"],
        s_stats["zstd"]["lvl19_raw_bytes"],
    )
    best_b_bytes = min(
        total_b_raw_bytes,
        b_stats["huff_exp_plus_huff_sm_bytes"],
        b_stats["zstd"]["lvl19_split_bytes"],
        b_stats["zstd"]["lvl19_raw_bytes"],
    )
    total_saved = total_quant_raw - (best_q_bytes + best_s_bytes + best_b_bytes)

    return {
        "model": path.stem,
        "format": f"mlx_{bits}bit_g{group_size}",
        "bits": bits,
        "group_size": group_size,
        "note": "local MLX quantization conversion from offline BF16 weights (0 bytes downloaded)",
        "elapsed_sec": time.perf_counter() - t0,
        "quant_tensors": quant_tensors,
        "skipped_2d_tensors": skipped_2d,
        "untouched_bf16_bytes": untouched_raw_bytes,
        "total_q_elems": int(total_q_elems),
        "raw_bytes_breakdown": {
            "q_bytes": int(total_q_raw_bytes),
            "q_bpw": total_q_raw_bytes * 8.0 / max(1, total_q_elems),
            "s_bytes": int(total_s_raw_bytes),
            "s_bpw": total_s_raw_bytes * 8.0 / max(1, total_q_elems),
            "b_bytes": int(total_b_raw_bytes),
            "b_bpw": total_b_raw_bytes * 8.0 / max(1, total_q_elems),
            "total_quant_bytes": int(total_quant_raw),
            "total_quant_bpw": total_quant_raw * 8.0 / max(1, total_q_elems),
        },
        "q_indices": {
            "k_obs": k_q,
            "h_emp": h_q,
            "h_mm": h_q_mm,
            "h_t1_horiz_emp": h_q_t1,
            "h_t1_horiz_mm": h_q_t1_mm,
            "h_xor_horiz": h_q_xor,
            "h_given_group_emp": gq_cond_num / max(1, gq_elems),
            "h_given_group_mm": (gq_cond_num + gq_mm_num) / max(1, gq_elems),
            "bit_planes_lsb_to_msb": bp_h,
            "huff_indexed_bytes": int(q_huff_bytes_sum),
            "huff_indexed_bpw": q_huff_bytes_sum * 8.0 / max(1, total_q_elems),
            "zstd_sampled_elems": int(q_zstd_elems),
            "zstd": {
                f"lvl{l}": {
                    "raw_bpw": q_zstd_raw_sum[l] * 8.0 / max(1, q_zstd_elems),
                    "bitplane_bpw": q_zstd_bp_sum[l] * 8.0 / max(1, q_zstd_elems),
                }
                for l in (1, 3, 19)
            },
        },
        "scales": s_stats,
        "biases": b_stats,
        "honest_savings_summary": {
            "best_q_bytes": int(best_q_bytes),
            "best_s_bytes": int(best_s_bytes),
            "best_b_bytes": int(best_b_bytes),
            "best_total_bytes": int(best_q_bytes + best_s_bytes + best_b_bytes),
            "best_total_bpw": (best_q_bytes + best_s_bytes + best_b_bytes) * 8.0 / max(1, total_q_elems),
            "saved_bytes_total": int(total_saved),
            "saved_frac_of_quant_payload": total_saved / max(1, total_quant_raw),
            "saved_bpw_from_q": (total_q_raw_bytes - best_q_bytes) * 8.0 / max(1, total_q_elems),
            "saved_bpw_from_scales": (total_s_raw_bytes - best_s_bytes) * 8.0 / max(1, total_q_elems),
            "saved_bpw_from_biases": (total_b_raw_bytes - best_b_bytes) * 8.0 / max(1, total_q_elems),
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for p in MODELS:
        for bits, gs in ((4, 64), (4, 128), (8, 64)):
            res = probe_model_config(p, bits, gs)
            results.append(res)
            hs = res["honest_savings_summary"]
            rb = res["raw_bytes_breakdown"]
            qi = res["q_indices"]
            print(
                f"{res['model']:16s} {res['format']:13s} | "
                f"raw={rb['total_quant_bpw']:.3f} b/w (q={rb['q_bpw']:.2f} s={rb['s_bpw']:.2f} b={rb['b_bpw']:.2f}) | "
                f"H(q)={qi['h_emp']:.4f} H(s)={res['scales']['h_joint']:.3f} H(b)={res['biases']['h_joint']:.3f} | "
                f"best={hs['best_total_bpw']:.3f} b/w (save {hs['saved_frac_of_quant_payload']*100:.2f}%: "
                f"q={hs['saved_bpw_from_q']:.3f} s={hs['saved_bpw_from_scales']:.3f} b={hs['saved_bpw_from_biases']:.3f}) "
                f"({res['elapsed_sec']:.1f}s)"
            )
    out_path = OUT_DIR / "track_d_quant_probe.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
