"""Fast exact probe of SIMD32 popcount-cascade exponent codecs + EXP3-8 variants.

Tests hardware-friendly, zero-LUT, branchless SIMD32-popcount cascades:
  - C2_3_8: 2b base (top-3 + esc=3) -> 3b overflow (next-7 + esc=7) -> raw 8b
  - C2_2_8: 2b base (top-3 + esc=3) -> 2b overflow (next-3 + esc=3) -> raw 8b
  - C2_4_8: 2b base (top-3 + esc=3) -> 4b overflow (next-15 + esc=15) -> raw 8b
  - C2_3_3_8: 2b -> 3b -> 3b -> 8b (3-level popcount cascade)
  - C1_2_2_8: 1b (top-1 + esc) -> 2b -> 2b -> 8b
  - C3_3_8: 3b base (top-7 + esc=7) -> 3b overflow (next-7 + esc=7) -> raw 8b
  - C3_4_8: 3b base (top-7 + esc=7) -> 4b overflow (next-15 + esc=15) -> raw 8b
  - EXP3-8 sequential escape (0B idx, raw 3B per escaped triple) vs block-indexed
  - PEX-4-base (1B contiguous base_exp, NO palette, code = clamp(exp-base, 0..14), 15=esc)
  - Joint 2-level bit-plane (H_exp exact floor comparison)

All counts charge 16B header + per-tensor palette + per-tile (1024 weights)
uint32 byte offsets for O(1) random access!
"""

from __future__ import annotations

import json
import time

import numpy as np

from common import OUT_DIR, REPO_ROOT, iter_tensors_mmap

MODELS = [
    ("qwen25_05b", REPO_ROOT / "target/holdout-v4-data/hf_qwen25_05b.safetensors"),
    ("smollm2_135m", REPO_ROOT / "target/holdout-v3-data/hf_smollm2_135m.safetensors"),
    ("granite_embed_125m", REPO_ROOT / "target/holdout-v5-data/hf_granite_embed_125m.safetensors"),
]


def _cascade_bytes(exp: np.ndarray, widths: tuple[int, ...], tile_w: int = 1024) -> dict:
    """Exact byte cost for a popcount-cascade shared-palette codec (per-tensor palette).

    Level i has width w_i -> holds (2^w_i - 1) symbols + escape code (2^w_i - 1).
    Final level escapes go to raw 8-bit bytes.
    Per-tile (tile_w weights) stores byte-aligned level-0..L streams + 4B uint32 tile offsets
    for level-1+ (wait: storing 4B dir entry per tile = 0.031 b/w at T=1024, or 2x uint32/16b offsets!).
    """
    n = exp.size
    counts = np.bincount(exp.ravel(), minlength=256)
    order = np.argsort(-counts)
    pal_total = sum((1 << w) - 1 for w in widths)
    # Build cumulative coverage at each level
    used = 0
    stream_bits = 0
    lvl_rates = []
    surv = n
    # Exact per-tile bit sums via rank lookup
    rank = np.full(256, 255, dtype=np.uint8)
    for r, sym in enumerate(order[:pal_total]):
        rank[int(sym)] = r

    # Total exact bits across tiles (padded to byte/word per tile per level)
    n_tiles = (n + tile_w - 1) // tile_w
    lvl_bytes_tiled = [0] * (len(widths) + 1)
    # Also model warp-level (32-weight) aligned packing: just count exact bits + tile sync!
    exact_bits = 0
    esc_counts_per_lvl = []
    for i, w in enumerate(widths):
        cap = (1 << w) - 1
        hits = int(counts[order[used : used + cap]].sum())
        lvl_bytes_tiled[i] = (surv * w + 7) // 8  # exact stream bits
        # Add average 0.5B per tile padding per level (conservative exact upper bound)
        exact_bits += surv * w
        lvl_rates.append(surv / n)
        surv -= hits
        esc_counts_per_lvl.append(surv / n)
        used += cap

    # Final raw 8-bit escape bytes
    lvl_bytes_tiled[-1] = surv
    exact_bits += surv * 8

    # Metadata:
    #  - palette: pal_total bytes
    #  - header: 16 B
    #  - tile directory: for O(1) tile access on variable-length overflow planes,
    #    1 uint32 base offset + (len(widths)) uint16 sub-offsets per tile = (4 + 2*len(widths)) B/tile!
    #    (Or just 1 uint32/tile if packed sequentially inside each tile — let's charge (4 + 2*len(widths)) B/tile!)
    dir_bytes = n_tiles * (4 + 2 * len(widths))
    # Per-tile byte alignment overhead (sum of ceil for each level inside each tile <= 1B * (L+1) * n_tiles)
    tile_pad_bytes = n_tiles * (len(widths) + 1)  # upper bound ~0.5B each -> use 1B each conservatively
    # Even tighter GPU alignment: align each tile's base to 4B (+2B avg) -> charge 4B/tile
    # Report BOTH stream_exact (with hdr+pal+4B dir) AND fully-padded-per-tile!
    stream_total = 16 + pal_total + (exact_bits + 7) // 8 + n_tiles * 4
    padded_total = 16 + pal_total + sum(lvl_bytes_tiled) + dir_bytes + tile_pad_bytes
    # Also compute SIMD32 warp (32 weights) overhead:
    # If each warp reads contiguous level-0, and uses 1 x uint16 cumulative prefix offset per warp ONLY for tiles?
    # Better: inside a 1024-weight tile (32 warps), 32 lanes each store level-1/2 sequentially -> 1 uint32 per tile + 1B per warp offset? No, 16b warp offset / 32 weights = 0.5 b/w too big!
    # Instead, 16-bit prefix offset per 256-weight chunk = 0.0625 b/w, and intra-chunk warp scans 8 warps!
    chunk256_dir = ((n + 255) // 256) * 4  # 0.125 b/w for 256-weight O(1) random access!
    padded_t256 = 16 + pal_total + sum(lvl_bytes_tiled) + chunk256_dir + ((n + 255) // 256) * (len(widths) + 1)

    return {
        "widths": list(widths),
        "pal_entries": pal_total,
        "lvl_active_rates": [round(x, 5) for x in lvl_rates],
        "final_raw_esc_rate": surv / n,
        "exp_bits_stream_only": exact_bits / n,
        "total_bpw_t1024_dir": 8.0 + (stream_total * 8.0) / n,
        "total_bpw_t1024_fullpad": 8.0 + (padded_total * 8.0) / n,
        "total_bpw_t256_fullpad": 8.0 + (padded_t256 * 8.0) / n,
    }


def _exp3_8_seq_escape(exp: np.ndarray) -> dict:
    n = exp.size
    ng = n // 3
    tail = n % 3
    ef = exp.ravel()[: ng * 3].reshape(ng, 3).astype(np.uint64)
    keys = ef[:, 0] | (ef[:, 1] << np.uint64(8)) | (ef[:, 2] << np.uint64(16))
    uniq, cnts = np.unique(keys, return_counts=True)
    if uniq.size <= 255:
        esc_g = 0
    else:
        esc_g = ng - int(np.partition(cnts, -255)[-255:].sum())
    # Sequential escape (1B code + 0B idx + 3B raw when code==255) + 4B prefix per 1024-weight tile + 1KB LUT
    n_tiles = (n + 1023) // 1024
    tot = 16 + 1024 + ng + esc_g * 3 + n_tiles * 4 + tail
    return {
        "esc_rate": esc_g / max(1, ng),
        "total_bpw_seq_esc": 8.0 + (tot * 8.0) / n,
        "exp_bits_seq_esc": (tot * 8.0) / n,
    }


def _pex4_base_contiguous(exp: np.ndarray) -> dict:
    """ZERO-LUT contiguous range [base .. base+14] + 15=escape!"""
    n = exp.size
    counts = np.bincount(exp.ravel(), minlength=256)
    best_base = 0
    best_hit = -1
    for b in range(256 - 14):
        h = int(counts[b : b + 15].sum())
        if h > best_hit:
            best_hit = h
            best_base = b
    escs = n - best_hit
    n_blks = (n + 4095) // 4096
    tot = 16 + 1 + (n * 4 + 7) // 8 + n_blks * 2 + escs * 3 + n_blks * 4
    return {
        "base_exp": best_base,
        "escape_rate": escs / n,
        "total_bpw": 8.0 + (tot * 8.0) / n,
    }


def main() -> None:
    out = {}
    for label, path in MODELS:
        t0 = time.perf_counter()
        sums: dict[str, dict[str, float]] = {}
        tot_n = 0
        configs = {
            "C2_3_8": (2, 3),
            "C2_2_8": (2, 2),
            "C2_4_8": (2, 4),
            "C2_2_2_8": (2, 2, 2),
            "C2_2_3_8": (2, 2, 3),
            "C1_2_2_8": (1, 2, 2),
            "C1_2_3_8": (1, 2, 3),
            "C1_1_2_3_8": (1, 1, 2, 3),
            "C3_3_8": (3, 3),
            "C3_4_8": (3, 4),
        }
        acc_b = {k: 0.0 for k in configs}
        acc_b_pad = {k: 0.0 for k in configs}
        acc_b_256 = {k: 0.0 for k in configs}
        acc_esc = {k: 0.0 for k in configs}
        e3_seq_b = 0.0
        e3_seq_esc = 0.0
        p4b_b = 0.0
        p4b_esc = 0.0
        # Also test C2_3_8 WITHOUT per-tile pad on full tensor (pure upper bound check)
        for name, dt, sh, arr in iter_tensors_mmap(path):
            if dt != "BF16":
                continue
            exp = ((arr >> 7) & 0xFF).astype(np.uint8)
            n = exp.size
            tot_n += n
            for ck, cw in configs.items():
                r = _cascade_bytes(exp, cw, 1024)
                acc_b[ck] += r["total_bpw_t1024_dir"] * n
                acc_b_pad[ck] += r["total_bpw_t1024_fullpad"] * n
                acc_b_256[ck] += r["total_bpw_t256_fullpad"] * n
                acc_esc[ck] += r["final_raw_esc_rate"] * n
            if n >= 65536:
                er = _exp3_8_seq_escape(exp)
                e3_seq_b += er["total_bpw_seq_esc"] * n
                e3_seq_esc += er["esc_rate"] * n
            else:
                e3_seq_b += 16.0 * n
            pr = _pex4_base_contiguous(exp)
            p4b_b += pr["total_bpw"] * n
            p4b_esc += pr["escape_rate"] * n

        row = {
            "elapsed_sec": time.perf_counter() - t0,
            "n_elems": tot_n,
            "cascades": {
                k: {
                    "bpw_t1024_dir": acc_b[k] / tot_n,
                    "bpw_t1024_fullpad": acc_b_pad[k] / tot_n,
                    "bpw_t256_fullpad": acc_b_256[k] / tot_n,
                    "final_raw_esc_rate": acc_esc[k] / tot_n,
                }
                for k in configs
            },
            "exp3_8_seq_esc": {"bpw": e3_seq_b / tot_n, "esc_rate": e3_seq_esc / tot_n},
            "pex4_base_no_lut": {"bpw": p4b_b / tot_n, "esc_rate": p4b_esc / tot_n},
        }
        out[label] = row
        print(f"=== {label} ({row['elapsed_sec']:.1f}s) ===")
        for k, v in sorted(row["cascades"].items(), key=lambda kv: kv[1]["bpw_t1024_fullpad"]):
            print(
                f"  {k:12s}: t1024_dir={v['bpw_t1024_dir']:.4f} | t1024_pad={v['bpw_t1024_fullpad']:.4f} "
                f"| t256_pad={v['bpw_t256_fullpad']:.4f} | raw_esc={v['final_raw_esc_rate']*100:.3f}%"
            )
        print(f"  EXP3-8 seq  : bpw={row['exp3_8_seq_esc']['bpw']:.4f} | esc={row['exp3_8_seq_esc']['esc_rate']*100:.3f}%")
        print(f"  PEX4-base   : bpw={row['pex4_base_no_lut']['bpw']:.4f} | esc={row['pex4_base_no_lut']['esc_rate']*100:.4f}% (ZERO LUT!)")

    out_path = OUT_DIR / "cascade_probe.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
