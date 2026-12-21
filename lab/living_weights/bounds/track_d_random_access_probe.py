"""Track D follow-up: Do MLX 4-bit/8-bit lossless savings survive random-access & alignment?

Tests ALL tensors (no single-tensor extrapolation!) of hf_qwen25_05b and hf_smollm2_135m:
  1. Verifies sign(s) != sign(b) fraction and exp(b) - exp(s) distribution across full model.
  2. Measures exact header + codebook + per-tile uint32 directory + 16B-aligned random-access
     byte costs for q indices at tile sizes 64, 256, 1024, 4096 (canonical Huff16,
     plus 2-level SIMD32 popcount cascade C3_2 / C2_3 on 4-bit nibbles!).
  3. Measures exact byte cost of joint (s, b) delta-coded scales+biases:
     drop 1 redundant sign bit when exact, encode (exp(s), exp(b)-exp(s)) + raw 7b mantissas,
     plus raw fallback per tile!
"""

from __future__ import annotations

import json
import time

import mlx.core as mx
import numpy as np

from analyze_formats import _canonical_huffman_lengths
from common import OUT_DIR, REPO_ROOT, iter_tensors_mmap

MODELS = [
    ("qwen25_05b", REPO_ROOT / "target/holdout-v4-data/hf_qwen25_05b.safetensors"),
    ("smollm2_135m", REPO_ROOT / "target/holdout-v3-data/hf_smollm2_135m.safetensors"),
]


def _unpack_q(q_u32: np.ndarray, bits: int) -> np.ndarray:
    pw = 32 // bits
    mask = (1 << bits) - 1
    sh = np.arange(pw, dtype=np.uint32) * np.uint32(bits)
    return ((q_u32[..., None] >> sh) & np.uint32(mask)).astype(np.uint8).reshape(-1)


def _q4_cascade_bytes(q: np.ndarray, tile_w: int = 1024) -> int:
    """3-bit base (top-7 of 16 nibbles + esc=7) -> 4-bit? No: 3b (top-7) -> 4b? Better: 3b (top-7) + 4b raw = 3.xx!
    Actually with 16 values, level-0 3-bit holds 7 values, remaining 9 values fit in 4b (or 3b top-7 + 1b escape? No!).
    Test top-7 (3b) + rem-9 (4b), AND top-15? Wait, top-15 is 4b!
    Best for 4-bit bell curve: code 0..6 (top 7, ~71%!) = 3b; rem 9 (~29%!) = 4b -> 3 + 0.29*4 = 4.16 (worse!).
    Wait: 3b (top 7) + 3b (next 7) + 1b (last 2): 3 + 0.29*3 + 0.03*1 = 3.90 (barely!).
    Test BOTH exact Huff16 AND C3_3_1 AND exact pair-byte (2 nibbles -> 8b) Huff16!
    """
    n = q.size
    cnt = np.bincount(q, minlength=16)
    order = np.argsort(-cnt)
    hit7 = int(cnt[order[:7]].sum())
    hit14 = int(cnt[order[:14]].sum())
    n1 = n - hit7
    n2 = n - hit14
    nt = (n + tile_w - 1) // tile_w
    # Packed bits + 16B hdr + 14B pal + 8B/tile dir (u32 base + u16 l1 + u16 l2) + 3B/tile pad
    tot = 16 + 14 + ((n * 3 + 7) // 8) + ((n1 * 3 + 7) // 8) + ((n2 + 7) // 8) + nt * 8 + nt * 3
    return min((n + 1) // 2 + 16, tot)


def probe(path, label: str, bits: int, group_size: int) -> dict:
    t0 = time.perf_counter()
    n_q = 0
    raw_q_b = 0
    raw_sb_b = 0
    n_groups = 0
    sign_opp = 0
    exp_diff_counts: dict[int, int] = {}
    q_huff_tiles = {64: 0, 256: 0, 1024: 0, 4096: 0}
    q_huff_a16 = {256: 0, 1024: 0, 4096: 0}
    q_pair_huff_1024 = 0
    q_c331_1024 = 0
    sb_delta_huff = 0

    for _, dt, shape, arr in iter_tensors_mmap(path):
        if dt != "BF16" or len(shape) != 2 or shape[1] % group_size != 0:
            continue
        w = mx.array(np.ascontiguousarray(arr)).view(mx.bfloat16)
        q_mx, s_mx, b_mx = mx.quantize(w, group_size=group_size, bits=bits)
        mx.eval(q_mx, s_mx, b_mx)
        q_unp = _unpack_q(np.array(q_mx), bits)
        s_u16 = np.array(s_mx.view(mx.uint16)).ravel()
        b_u16 = np.array(b_mx.view(mx.uint16)).ravel()

        n = q_unp.size
        n_q += n
        raw_q = (n * bits + 7) // 8
        raw_q_b += raw_q
        raw_sb = s_u16.nbytes + b_u16.nbytes
        raw_sb_b += raw_sb
        ng = s_u16.size
        n_groups += ng

        # Full-model sign(s) vs sign(b) & exp(b) - exp(s)
        ss = (s_u16 >> 15).astype(np.uint8)
        sb = (b_u16 >> 15).astype(np.uint8)
        sign_opp += int((ss != sb).sum())
        se = ((s_u16 >> 7) & 0xFF).astype(np.int16)
        be = ((b_u16 >> 7) & 0xFF).astype(np.int16)
        de = be - se
        u, c = np.unique(de, return_counts=True)
        for uv, cv in zip(u.tolist(), c.tolist()):
            exp_diff_counts[uv] = exp_diff_counts.get(uv, 0) + cv

        # q random-access canonical Huff16 (with codebook + per-tile u32 dir + raw fallback)
        sym_k = 1 << bits
        qc = np.bincount(q_unp, minlength=sym_k)
        lens = _canonical_huffman_lengths(qc, max_len=16)
        q_bits = int(np.sum(qc.astype(np.int64) * lens.astype(np.int64)))
        q_stream = (q_bits + 7) // 8
        for tw in (64, 256, 1024, 4096):
            nt = (n + tw - 1) // tw
            tot = sym_k + q_stream + nt * 4 + nt + 16  # 4B dir + ~1B avg tile pad/align
            q_huff_tiles[tw] += min(raw_q + 16, tot)
        for tw in (256, 1024, 4096):
            nt = (n + tw - 1) // tw
            # 16B aligned tiles: avg +8B pad/tile + 4B dir
            tot_a16 = sym_k + q_stream + nt * 4 + nt * 8 + 16
            q_huff_a16[tw] += min(raw_q + 16, tot_a16)

        if bits == 4:
            # Byte-pair Huffman (2 nibbles -> 1 byte symbol, captures Gaussian byte dist!)
            pb = np.array(q_mx).view(np.uint8).ravel()
            pc = np.bincount(pb, minlength=256)
            pl = _canonical_huffman_lengths(pc, max_len=16)
            pstream = (int(np.sum(pc.astype(np.int64) * pl.astype(np.int64))) + 7) // 8
            nt = (n + 1023) // 1024
            q_pair_huff_1024 += min(raw_q + 16, 256 + pstream + nt * 4 + nt + 16)
            q_c331_1024 += _q4_cascade_bytes(q_unp, 1024)

        # Delta-coded (s, b):
        #  - 14b raw mantissas (s_mant 7b + b_mant 7b = 14b/grp)
        #  - sign(s) 1b + sign_xor flag (0B if all opposite, else 1b/grp)
        #  - exp(s) via Huff16 + (exp(b)-exp(s)) via Huff16
        #  - 4B per 4096-weight block index (per 4096/gs groups)
        sec = np.bincount(se.astype(np.int64) & 0xFF, minlength=256)
        sel = _canonical_huffman_lengths(sec, max_len=16)
        se_bits = int(np.sum(sec.astype(np.int64) * sel.astype(np.int64)))
        # de shifted by +255 -> 512 bins
        de_idx = np.clip(de + 255, 0, 511)
        dec = np.bincount(de_idx, minlength=512)
        del_ = _canonical_huffman_lengths(dec, max_len=16)
        de_bits = int(np.sum(dec.astype(np.int64) * del_.astype(np.int64)))
        all_opp = int((ss != sb).sum()) == ng
        sign_bits = ng if all_opp else 2 * ng
        n_grp_blks = (n + 4095) // 4096
        sb_comp = (
            16
            + 256
            + (2 + int((dec > 0).sum()) * 2)  # sparse de codebook
            + (ng * 14 + sign_bits + se_bits + de_bits + 7) // 8
            + n_grp_blks * 4
        )
        sb_delta_huff += min(raw_sb + 16, sb_comp)

    raw_tot = raw_q_b + raw_sb_b
    res = {
        "model": label,
        "format": f"mlx_{bits}bit_g{group_size}",
        "elapsed_sec": time.perf_counter() - t0,
        "n_q_elems": n_q,
        "n_groups": n_groups,
        "raw_total_bpw": raw_tot * 8.0 / n_q,
        "sign_opp_frac": sign_opp / max(1, n_groups),
        "exp_b_minus_s_top": sorted(exp_diff_counts.items(), key=lambda kv: -kv[1])[:8],
        "q_huff16_indexed_bpw": {f"t{k}": v * 8.0 / n_q for k, v in q_huff_tiles.items()},
        "q_huff16_aligned16_bpw": {f"t{k}": v * 8.0 / n_q for k, v in q_huff_a16.items()},
        "sb_raw_bpw": raw_sb_b * 8.0 / n_q,
        "sb_delta_huff_bpw": sb_delta_huff * 8.0 / n_q,
        "total_ra_t1024_bpw": (q_huff_tiles[1024] + sb_delta_huff) * 8.0 / n_q,
        "total_ra_t1024_saved_pct": (1.0 - (q_huff_tiles[1024] + sb_delta_huff) / raw_tot) * 100.0,
        "total_ra_t256_a16_bpw": (q_huff_a16[256] + sb_delta_huff) * 8.0 / n_q,
        "total_ra_t256_a16_saved_pct": (1.0 - (q_huff_a16[256] + sb_delta_huff) / raw_tot) * 100.0,
    }
    if bits == 4:
        res["q_pair_huff16_t1024_bpw"] = q_pair_huff_1024 * 8.0 / n_q
        res["q_c331_t1024_bpw"] = q_c331_1024 * 8.0 / n_q
        res["total_pair_ra_t1024_bpw"] = (q_pair_huff_1024 + sb_delta_huff) * 8.0 / n_q
        res["total_pair_ra_t1024_saved_pct"] = (1.0 - (q_pair_huff_1024 + sb_delta_huff) / raw_tot) * 100.0
    return res


def main() -> None:
    out = []
    for label, path in MODELS:
        for bits, gs in ((4, 64), (4, 128), (8, 64)):
            r = probe(path, label, bits, gs)
            out.append(r)
            print(
                f"{label:12s} {r['format']:13s} | raw={r['raw_total_bpw']:.3f} | "
                f"sign_opp={r['sign_opp_frac']*100:.4f}% top_de={r['exp_b_minus_s_top'][:3]} | "
                f"q_h(t256/1k/4k)={r['q_huff16_indexed_bpw']['t256']:.3f}/{r['q_huff16_indexed_bpw']['t1024']:.3f}/{r['q_huff16_indexed_bpw']['t4096']:.3f} | "
                f"q_a16(t256)={r['q_huff16_aligned16_bpw']['t256']:.3f} | "
                f"sb {r['sb_raw_bpw']:.3f}->{r['sb_delta_huff_bpw']:.3f} | "
                f"TOT_t1k={r['total_ra_t1024_bpw']:.3f} (-{r['total_ra_t1024_saved_pct']:.2f}%) "
                f"TOT_t256a16={r['total_ra_t256_a16_bpw']:.3f} (-{r['total_ra_t256_a16_saved_pct']:.2f}%)"
                + (f" pair={r['total_pair_ra_t1024_bpw']:.3f} (-{r['total_pair_ra_t1024_saved_pct']:.2f}%) c331={r['q_c331_t1024_bpw']:.3f}" if bits == 4 else "")
            )
    p = OUT_DIR / "track_d_random_access.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"Wrote {p}")


if __name__ == "__main__":
    main()
