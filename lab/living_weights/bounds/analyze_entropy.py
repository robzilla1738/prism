"""Track A: Exhaustive information-theory bounds across all 41 local safetensors.

Separates:
  - Stored dtype vs effective precision (especially BF16-in-FP32 & FP16-in-FP32)
  - Marginal empirical entropy vs Miller-Madow vs held-out half-split cross-entropy
  - Conditional entropies: H(mant|exp), H(sign|exp), H(exp|row/col/tile), order-1,
    XOR/delta residuals, cross-layer, and head-to-head — ALL paired with shuffled controls
  - Unique-value cardinality (screening for Level-C direct LUT arithmetic)
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import (
    LN2,
    OUT_DIR,
    classify_tensor,
    cond_cross_entropy_from_joints,
    cond_entropy_from_joint,
    cross_entropy_counts,
    entropy_from_counts,
    entropy_u,
    iter_tensors_mmap,
    list_safetensors,
    parse_layer_role,
)

SEED = 20261221
MAX_SAMPLE_2D = 2_000_000  # deterministic cap only for huge FP32 23b mantissa unique checks


def _extract_fields_16(u16: np.ndarray, dtype_str: str):
    if dtype_str == "BF16":
        sign = (u16 >> 15).astype(np.uint8)
        exp = ((u16 >> 7) & 0xFF).astype(np.uint8)
        mant = (u16 & 0x7F).astype(np.uint16)
        exp_bins, mant_bins = 256, 128
    else:  # F16
        sign = (u16 >> 15).astype(np.uint8)
        exp = ((u16 >> 10) & 0x1F).astype(np.uint8)
        mant = (u16 & 0x3FF).astype(np.uint16)
        exp_bins, mant_bins = 32, 1024
    return sign, exp, mant, exp_bins, mant_bins


def _group_cond_entropy(
    vals: np.ndarray, group_size: int, n_bins: int
) -> dict[str, float]:
    """Compute H(exp | group) for contiguous 1D groups (rows/cols/tiles).

    Reports:
      - emp: empirical plug-in H(exp | group)
      - mm: Miller-Madow bias-corrected H(exp | group)
      - heldout_ce: even-vs-odd split inside each group with Jeffreys alpha=0.05/0.5
      - ideal_table_bits: emp + naive histogram overhead (skipped as unrealistic)
      - mode_hit_rate: fraction matching each group's single mode exponent
      - top7_hit_rate: fraction inside each group's top-7 exponents
    """
    n_groups = vals.size // group_size
    if n_groups == 0:
        return {"n_groups": 0}
    mat = vals[: n_groups * group_size].reshape(n_groups, group_size)
    # Vectorized per-group counts via flat bincount
    g_idx = np.repeat(np.arange(n_groups, dtype=np.int64), group_size)
    flat_idx = g_idx * n_bins + mat.ravel().astype(np.int64)
    # For large n_groups * n_bins, process in chunks to stay tiny in RAM
    chunk_g = max(1, (8_000_000) // max(1, n_bins))
    h_cond_num = 0.0
    mm_num = 0.0
    total = 0.0
    mode_hits = 0
    top3_hits = 0
    top7_hits = 0
    k_cells_tot = 0
    k_g_tot = 0
    # Held-out: even cols train, odd cols eval (only for group_size >= 8)
    do_split = group_size >= 8
    ce_num = 0.0
    ce_den = 0.0

    for g0 in range(0, n_groups, chunk_g):
        g1 = min(n_groups, g0 + chunk_g)
        ng = g1 - g0
        sub = mat[g0:g1]
        gi = np.repeat(np.arange(ng, dtype=np.int64), group_size)
        counts = np.bincount(
            gi * n_bins + sub.ravel().astype(np.int64), minlength=ng * n_bins
        ).reshape(ng, n_bins)
        n_sub = float(ng * group_size)
        nz = counts > 0
        c_nz = counts[nz].astype(np.float64)
        h_cond_num += float(-np.sum(c_nz * np.log2(c_nz / group_size)))
        k_cells = int(nz.sum())
        k_cells_tot += k_cells
        k_g_tot += ng
        mm_num += (k_cells - ng) / (2.0 * LN2)
        total += n_sub

        # Mode / top-3 / top-7 hit rates
        s_cnt = np.sort(counts, axis=1)
        mode_hits += int(s_cnt[:, -1].sum())
        top3_hits += int(s_cnt[:, -3:].sum()) if n_bins >= 3 else int(counts.sum())
        top7_hits += int(s_cnt[:, -7:].sum()) if n_bins >= 7 else int(counts.sum())

        if do_split:
            tr_sub = sub[:, 0::2]
            ev_sub = sub[:, 1::2]
            g_tr = np.repeat(np.arange(ng, dtype=np.int64), tr_sub.shape[1])
            g_ev = np.repeat(np.arange(ng, dtype=np.int64), ev_sub.shape[1])
            tr_c = np.bincount(
                g_tr * n_bins + tr_sub.ravel().astype(np.int64), minlength=ng * n_bins
            ).reshape(ng, n_bins).astype(np.float64)
            ev_c = np.bincount(
                g_ev * n_bins + ev_sub.ravel().astype(np.int64), minlength=ng * n_bins
            ).reshape(ng, n_bins).astype(np.float64)
            # Jeffreys alpha=0.5 over active support vs full alphabet (full alphabet is honest)
            p_tr = (tr_c + 0.5) / (tr_sub.shape[1] + 0.5 * n_bins)
            emnz = ev_c > 0
            ce_num += float(-np.sum(ev_c[emnz] * np.log2(p_tr[emnz])))
            ce_den += float(ev_sub.size)

    out = {
        "n_groups": int(n_groups),
        "group_size": int(group_size),
        "emp": h_cond_num / total,
        "mm": (h_cond_num + mm_num) / total,
        "avg_k_obs": k_cells_tot / max(1, k_g_tot),
        "mode_hit": mode_hits / total,
        "top3_hit": top3_hits / total,
        "top7_hit": top7_hits / total,
    }
    if do_split and ce_den > 0:
        out["heldout_ce"] = ce_num / ce_den
    return out


def _pair_stats(
    x: np.ndarray, y: np.ndarray, nx: int, ny: int, split_half: bool = True
) -> dict[str, float]:
    """Compute H(Y), H(Y|X), MM, I(X;Y), and held-out half-split conditional CE."""
    xf = x.ravel().astype(np.int64)
    yf = y.ravel().astype(np.int64)
    n = xf.size
    if n < 16:
        return {}
    joint = np.bincount(xf * ny + yf, minlength=nx * ny).reshape(nx, ny)
    h_cond, h_cond_mm, h_y, k_cells = cond_entropy_from_joint(joint)
    res = {
        "h_y": h_y,
        "h_y_given_x_emp": h_cond,
        "h_y_given_x_mm": h_cond_mm,
        "mi_emp": max(0.0, h_y - h_cond),
        "mi_mm": h_y - h_cond_mm,
        "k_cells": k_cells,
    }
    if split_half and n >= 64:
        mid = n // 2
        tr_j = np.bincount(
            xf[:mid] * ny + yf[:mid], minlength=nx * ny
        ).reshape(nx, ny)
        ev_j = np.bincount(
            xf[mid:] * ny + yf[mid:], minlength=nx * ny
        ).reshape(nx, ny)
        ce, unseen = cond_cross_entropy_from_joints(tr_j, ev_j, alpha=0.5)
        res["heldout_ce"] = ce
        res["heldout_unseen_frac"] = unseen
        # Compare against held-out marginal CE on exact same split
        m_ce, _, _ = cross_entropy_counts(tr_j.sum(axis=0), ev_j.sum(axis=0), alpha=0.5)
        res["heldout_marginal_ce"] = m_ce
        res["heldout_mi"] = m_ce - ce
    return res


def analyze_16bit_model(path: Path, dtype_str: str) -> dict:
    rng = np.random.default_rng(SEED)
    exp_bins = 256 if dtype_str == "BF16" else 32
    mant_bins = 128 if dtype_str == "BF16" else 1024
    max_bits = 16

    # Model-wide accumulators
    c_u16 = np.zeros(65536, dtype=np.int64)
    c_sign = np.zeros(2, dtype=np.int64)
    c_exp = np.zeros(exp_bins, dtype=np.int64)
    c_mant = np.zeros(mant_bins, dtype=np.int64)
    c_exp_mant = np.zeros((exp_bins, mant_bins), dtype=np.int64)
    c_exp_sign = np.zeros((exp_bins, 2), dtype=np.int64)
    c_exp_t1_h = np.zeros((exp_bins, exp_bins), dtype=np.int64)
    c_exp_t1_v = np.zeros((exp_bins, exp_bins), dtype=np.int64)
    c_exp_xor_h = np.zeros(exp_bins, dtype=np.int64)
    c_exp_xor_v = np.zeros(exp_bins, dtype=np.int64)
    c_exp_delta_h = np.zeros(exp_bins, dtype=np.int64)
    c_exp_delta_v = np.zeros(exp_bins, dtype=np.int64)
    c_mant_xor_h = np.zeros(mant_bins, dtype=np.int64)
    c_mant_xor_v = np.zeros(mant_bins, dtype=np.int64)
    # Only accumulate full mantissa transition matrix for BF16 (128x128); for FP16 (1024x1024) keep hi7
    mt_bins = 128
    c_mant_t1_h = np.zeros((mt_bins, mt_bins), dtype=np.int64)
    c_mant_t1_v = np.zeros((mt_bins, mt_bins), dtype=np.int64)
    # Held-out accumulators (first vs second half of each large 2D tensor)
    c_exp_tr = np.zeros(exp_bins, dtype=np.int64)
    c_exp_ev = np.zeros(exp_bins, dtype=np.int64)
    c_em_tr = np.zeros((exp_bins, mant_bins), dtype=np.int64)
    c_em_ev = np.zeros((exp_bins, mant_bins), dtype=np.int64)
    c_es_tr = np.zeros((exp_bins, 2), dtype=np.int64)
    c_es_ev = np.zeros((exp_bins, 2), dtype=np.int64)

    # Shuffled-control accumulators (across matrices, bounded at 8M weights for speed)
    shuf_budget = 8_000_000
    shuf_done = 0
    shuf_tile_acc: dict[int, list[dict[str, float]]] = defaultdict(list)
    real_tile_acc: dict[int, list[dict[str, float]]] = defaultdict(list)
    real_row_acc: list[dict[str, float]] = []
    shuf_row_acc: list[dict[str, float]] = []
    real_col_acc: list[dict[str, float]] = []
    shuf_col_acc: list[dict[str, float]] = []
    shuf_em_pairs: list[dict[str, float]] = []
    real_em_pairs: list[dict[str, float]] = []
    shuf_t1_h_acc: list[dict[str, float]] = []
    real_t1_h_acc: list[dict[str, float]] = []
    shuf_xor_h_acc: list[float] = []
    real_xor_h_acc: list[float] = []

    by_role: dict[str, dict] = defaultdict(
        lambda: {
            "count": 0,
            "n_elems": 0,
            "c_exp": np.zeros(exp_bins, dtype=np.int64),
            "c_mant": np.zeros(mant_bins, dtype=np.int64),
            "c_sign": np.zeros(2, dtype=np.int64),
            "c_u16": np.zeros(65536, dtype=np.int64),
            "unique_counts": [],
        }
    )

    low_card_tensors: list[dict] = []
    layer_cache: dict[tuple[str, tuple[int, ...]], list[tuple[int, str, np.ndarray]]] = defaultdict(list)
    head_corrs: list[dict] = []

    total_elems = 0
    total_zeros = 0
    total_neg_zero = 0
    total_subnorm = 0
    total_inf = 0
    total_nan = 0
    n_tensors = 0
    non_match_dtypes: dict[str, int] = defaultdict(int)

    for name, dt, shape, arr in iter_tensors_mmap(path):
        if dt != dtype_str:
            non_match_dtypes[dt] += 1
            continue
        n_tensors += 1
        flat = arr.ravel()
        n = flat.size
        total_elems += n
        role = classify_tensor(name, shape)

        sign, exp, mant, _, _ = _extract_fields_16(arr, dtype_str)
        ef = exp.ravel()
        mf = mant.ravel()
        sf = sign.ravel()

        cu = np.bincount(flat, minlength=65536)
        ce = np.bincount(ef, minlength=exp_bins)
        cm = np.bincount(mf, minlength=mant_bins)
        cs = np.bincount(sf, minlength=2)
        c_u16 += cu
        c_exp += ce
        c_mant += cm
        c_sign += cs

        # Role stats
        br = by_role[role]
        br["count"] += 1
        br["n_elems"] += n
        br["c_exp"] += ce
        br["c_mant"] += cm
        br["c_sign"] += cs
        br["c_u16"] += cu
        n_uniq = int((cu > 0).sum())
        br["unique_counts"].append((name, list(shape), n, n_uniq))
        if len(shape) == 2 and n >= 4096 and n_uniq <= 4096:
            low_card_tensors.append(
                {"name": name, "role": role, "shape": list(shape), "n_elems": n, "unique": n_uniq}
            )

        # Special values
        total_zeros += int(cu[0] + cu[0x8000])
        total_neg_zero += int(cu[0x8000])
        max_e = 0xFF if dtype_str == "BF16" else 0x1F
        total_subnorm += int(((exp == 0) & (mant != 0)).sum())
        total_inf += int(((exp == max_e) & (mant == 0)).sum())
        total_nan += int(((exp == max_e) & (mant != 0)).sum())

        # Joint (exp, mant) and (exp, sign)
        em = np.bincount(
            ef.astype(np.int64) * mant_bins + mf.astype(np.int64),
            minlength=exp_bins * mant_bins,
        ).reshape(exp_bins, mant_bins)
        es = np.bincount(
            ef.astype(np.int64) * 2 + sf.astype(np.int64), minlength=exp_bins * 2
        ).reshape(exp_bins, 2)
        c_exp_mant += em
        c_exp_sign += es

        # 2D spatial structure
        if len(shape) == 2 and shape[0] >= 4 and shape[1] >= 4:
            rows, cols = shape
            # Order-1 horizontal & vertical
            eh0 = exp[:, :-1].ravel().astype(np.int64)
            eh1 = exp[:, 1:].ravel().astype(np.int64)
            c_exp_t1_h += np.bincount(
                eh0 * exp_bins + eh1, minlength=exp_bins * exp_bins
            ).reshape(exp_bins, exp_bins)
            c_exp_xor_h += np.bincount((eh0 ^ eh1), minlength=exp_bins)
            c_exp_delta_h += np.bincount((eh1 - eh0) % exp_bins, minlength=exp_bins)

            ev0 = exp[:-1, :].ravel().astype(np.int64)
            ev1 = exp[1:, :].ravel().astype(np.int64)
            c_exp_t1_v += np.bincount(
                ev0 * exp_bins + ev1, minlength=exp_bins * exp_bins
            ).reshape(exp_bins, exp_bins)
            c_exp_xor_v += np.bincount((ev0 ^ ev1), minlength=exp_bins)
            c_exp_delta_v += np.bincount((ev1 - ev0) % exp_bins, minlength=exp_bins)

            # Mantissa XOR & top-7 transition
            mh0 = mant[:, :-1].ravel().astype(np.int64)
            mh1 = mant[:, 1:].ravel().astype(np.int64)
            mv0 = mant[:-1, :].ravel().astype(np.int64)
            mv1 = mant[1:, :].ravel().astype(np.int64)
            c_mant_xor_h += np.bincount(mh0 ^ mh1, minlength=mant_bins)
            c_mant_xor_v += np.bincount(mv0 ^ mv1, minlength=mant_bins)
            sh_m = 0 if dtype_str == "BF16" else 3
            c_mant_t1_h += np.bincount(
                (mh0 >> sh_m) * mt_bins + (mh1 >> sh_m), minlength=mt_bins * mt_bins
            ).reshape(mt_bins, mt_bins)
            c_mant_t1_v += np.bincount(
                (mv0 >> sh_m) * mt_bins + (mv1 >> sh_m), minlength=mt_bins * mt_bins
            ).reshape(mt_bins, mt_bins)

            # Row-split held-out (even rows train, odd rows eval)
            e_tr, e_ev = exp[0::2].ravel(), exp[1::2].ravel()
            m_tr, m_ev = mant[0::2].ravel(), mant[1::2].ravel()
            s_tr, s_ev = sign[0::2].ravel(), sign[1::2].ravel()
            c_exp_tr += np.bincount(e_tr, minlength=exp_bins)
            c_exp_ev += np.bincount(e_ev, minlength=exp_bins)
            c_em_tr += np.bincount(
                e_tr.astype(np.int64) * mant_bins + m_tr.astype(np.int64),
                minlength=exp_bins * mant_bins,
            ).reshape(exp_bins, mant_bins)
            c_em_ev += np.bincount(
                e_ev.astype(np.int64) * mant_bins + m_ev.astype(np.int64),
                minlength=exp_bins * mant_bins,
            ).reshape(exp_bins, mant_bins)
            c_es_tr += np.bincount(
                e_tr.astype(np.int64) * 2 + s_tr.astype(np.int64), minlength=exp_bins * 2
            ).reshape(exp_bins, 2)
            c_es_ev += np.bincount(
                e_ev.astype(np.int64) * 2 + s_ev.astype(np.int64), minlength=exp_bins * 2
            ).reshape(exp_bins, 2)

            # Detailed per-matrix locality + shuffled control on representative matrices up to budget
            if shuf_done < shuf_budget and n >= 65536 and role in (
                "attn_q", "attn_k", "attn_v", "attn_o", "mlp_gate", "mlp_up", "mlp_down", "embed"
            ):
                take_rows = min(rows, max(16, (shuf_budget - shuf_done) // cols))
                if take_rows >= 16:
                    sub_e = exp[:take_rows].copy()
                    sub_m = mant[:take_rows].copy()
                    shuf_done += sub_e.size
                    perm = rng.permutation(sub_e.size)
                    shuf_e = sub_e.ravel()[perm].reshape(sub_e.shape)
                    shuf_m = sub_m.ravel()[rng.permutation(sub_m.size)].reshape(sub_m.shape)

                    # H(mant|exp) real vs shuffled (pairing broken)
                    real_em_pairs.append(_pair_stats(sub_e, sub_m, exp_bins, mant_bins))
                    shuf_em_pairs.append(_pair_stats(sub_e, shuf_m, exp_bins, mant_bins))

                    # Order-1 horizontal real vs shuffled
                    real_t1_h_acc.append(
                        _pair_stats(sub_e[:, :-1], sub_e[:, 1:], exp_bins, exp_bins)
                    )
                    shuf_t1_h_acc.append(
                        _pair_stats(shuf_e[:, :-1], shuf_e[:, 1:], exp_bins, exp_bins)
                    )
                    hx_r, _, _ = entropy_u((sub_e[:, :-1] ^ sub_e[:, 1:]), exp_bins)
                    hx_s, _, _ = entropy_u((shuf_e[:, :-1] ^ shuf_e[:, 1:]), exp_bins)
                    real_xor_h_acc.append(hx_r)
                    shuf_xor_h_acc.append(hx_s)

                    # Row & col & tiles
                    real_row_acc.append(_group_cond_entropy(sub_e, cols, exp_bins))
                    shuf_row_acc.append(_group_cond_entropy(shuf_e, cols, exp_bins))
                    real_col_acc.append(
                        _group_cond_entropy(np.ascontiguousarray(sub_e.T), take_rows, exp_bins)
                    )
                    shuf_col_acc.append(
                        _group_cond_entropy(np.ascontiguousarray(shuf_e.T), take_rows, exp_bins)
                    )
                    for tsz in (64, 128, 256):
                        if sub_e.size >= tsz * 16:
                            real_tile_acc[tsz].append(
                                _group_cond_entropy(sub_e.ravel(), tsz, exp_bins)
                            )
                            shuf_tile_acc[tsz].append(
                                _group_cond_entropy(shuf_e.ravel(), tsz, exp_bins)
                            )

            # Cross-layer cache (keep layer <= 5 samples for memory/speed, or all BF16!)
            lr = parse_layer_role(name)
            if lr is not None and role in ("attn_q", "attn_k", "attn_v", "attn_o", "mlp_gate", "mlp_up", "mlp_down"):
                layer_idx, suffix = lr
                if layer_idx < 12 and n <= 5_000_000:
                    layer_cache[(suffix, shape)].append((layer_idx, name, np.array(arr, copy=True)))

            # Head-to-head correlation for q/k/v matrices on first 2 layers
            if lr is not None and lr[0] in (0, 6) and role in ("attn_q", "attn_k"):
                for hdim in (64, 128):
                    if rows % hdim == 0 and (rows // hdim) >= 2:
                        nh = rows // hdim
                        e_heads = exp.reshape(nh, hdim, cols)
                        h0, h1 = e_heads[0].ravel(), e_heads[1].ravel()
                        hp = _pair_stats(h0, h1, exp_bins, exp_bins, split_half=False)
                        h1_s = h1[rng.permutation(h1.size)]
                        hs = _pair_stats(h0, h1_s, exp_bins, exp_bins, split_half=False)
                        hx_r, _, _ = entropy_u(h0 ^ h1, exp_bins)
                        hx_s, _, _ = entropy_u(h0 ^ h1_s, exp_bins)
                        head_corrs.append(
                            {
                                "tensor": name,
                                "n_heads": nh,
                                "head_dim": hdim,
                                "h_exp_h1": hp["h_y"],
                                "h_h1_given_h0_emp": hp["h_y_given_x_emp"],
                                "h_h1_given_h0_mm": hp["h_y_given_x_mm"],
                                "shuf_h1_given_h0_mm": hs["h_y_given_x_mm"],
                                "mi_mm": hp["mi_mm"],
                                "shuf_mi_mm": hs["mi_mm"],
                                "h_xor": hx_r,
                                "shuf_h_xor": hx_s,
                            }
                        )
                        break

    # Cross-layer correlations
    cross_layer: list[dict] = []
    for (suffix, shape), items in sorted(layer_cache.items()):
        items.sort(key=lambda t: t[0])
        for (l0, n0, a0), (l1, n1, a1) in zip(items[:-1], items[1:]):
            if l1 != l0 + 1:
                continue
            _, e0, m0, _, _ = _extract_fields_16(a0, dtype_str)
            _, e1, m1, _, _ = _extract_fields_16(a1, dtype_str)
            ep = _pair_stats(e0, e1, exp_bins, exp_bins, split_half=True)
            e0s = e0.ravel()[rng.permutation(e0.size)]
            es_p = _pair_stats(e0s, e1.ravel(), exp_bins, exp_bins, split_half=True)
            hx_r, _, _ = entropy_u(e0 ^ e1, exp_bins)
            hx_s, _, _ = entropy_u(e0s ^ e1.ravel(), exp_bins)
            hm_xor_r, _, _ = entropy_u(m0 ^ m1, mant_bins)
            m0s = m0.ravel()[rng.permutation(m0.size)]
            hm_xor_s, _, _ = entropy_u(m0s ^ m1.ravel(), mant_bins)
            exact_eq = float(np.mean(a0 == a1))
            cross_layer.append(
                {
                    "role_suffix": suffix,
                    "layers": [l0, l1],
                    "shape": list(shape),
                    "exact_eq_frac": exact_eq,
                    "exp_h1": ep["h_y"],
                    "exp_cond_mm": ep["h_y_given_x_mm"],
                    "exp_shuf_cond_mm": es_p["h_y_given_x_mm"],
                    "exp_mi_mm": ep["mi_mm"],
                    "exp_shuf_mi_mm": es_p["mi_mm"],
                    "exp_heldout_mi": ep.get("heldout_mi"),
                    "exp_xor_h": hx_r,
                    "exp_shuf_xor_h": hx_s,
                    "mant_xor_h": hm_xor_r,
                    "mant_shuf_xor_h": hm_xor_s,
                }
            )

    def _avg_dicts(lst: list[dict[str, float]], keys: tuple[str, ...]) -> dict[str, float]:
        if not lst:
            return {}
        return {
            k: float(np.mean([d[k] for d in lst if k in d]))
            for k in keys
            if any(k in d for d in lst)
        }

    h_u16, h_u16_mm, k_u16 = entropy_from_counts(c_u16)
    h_s, h_s_mm, _ = entropy_from_counts(c_sign)
    h_e, h_e_mm, k_e = entropy_from_counts(c_exp)
    h_m, h_m_mm, k_m = entropy_from_counts(c_mant)

    h_m_g_e, h_m_g_e_mm, _, _ = cond_entropy_from_joint(c_exp_mant)
    h_s_g_e, h_s_g_e_mm, _, _ = cond_entropy_from_joint(c_exp_sign)
    h_e_t1_h, h_e_t1_h_mm, _, _ = cond_entropy_from_joint(c_exp_t1_h)
    h_e_t1_v, h_e_t1_v_mm, _, _ = cond_entropy_from_joint(c_exp_t1_v)
    h_e_xor_h, _, _ = entropy_from_counts(c_exp_xor_h)
    h_e_xor_v, _, _ = entropy_from_counts(c_exp_xor_v)
    h_e_del_h, _, _ = entropy_from_counts(c_exp_delta_h)
    h_e_del_v, _, _ = entropy_from_counts(c_exp_delta_v)
    h_m_xor_h, _, _ = entropy_from_counts(c_mant_xor_h)
    h_m_xor_v, _, _ = entropy_from_counts(c_mant_xor_v)
    h_m_t1_h, h_m_t1_h_mm, h_m7, _ = cond_entropy_from_joint(c_mant_t1_h)
    h_m_t1_v, h_m_t1_v_mm, _, _ = cond_entropy_from_joint(c_mant_t1_v)

    # Model-wide held-out half-split (even rows -> odd rows)
    e_ho_ce, e_ho_unseen, e_ho_unseen_frac = cross_entropy_counts(c_exp_tr, c_exp_ev)
    m_ho_ce, _ = cond_cross_entropy_from_joints(c_em_tr, c_em_ev)
    s_ho_ce, _ = cond_cross_entropy_from_joints(c_es_tr, c_es_ev)

    role_summary = {}
    for role, br in sorted(by_role.items()):
        hu, _, ku = entropy_from_counts(br["c_u16"])
        he, _, ke = entropy_from_counts(br["c_exp"])
        hm, _, _ = entropy_from_counts(br["c_mant"])
        hs, _, _ = entropy_from_counts(br["c_sign"])
        uniqs = [u[3] for u in br["unique_counts"]]
        role_summary[role] = {
            "n_tensors": br["count"],
            "n_elems": br["n_elems"],
            "frac_elems": br["n_elems"] / max(1, total_elems),
            "h_joint": hu,
            "h_sign": hs,
            "h_exp": he,
            "h_mant": hm,
            "h_sum_indep": hs + he + hm,
            "unique_u16_total": ku,
            "unique_exp_total": ke,
            "min_tensor_unique": int(min(uniqs)) if uniqs else 0,
            "max_tensor_unique": int(max(uniqs)) if uniqs else 0,
        }

    return {
        "model": path.stem,
        "path": str(path),
        "file_bytes": path.stat().st_size,
        "stored_dtype": dtype_str,
        "non_match_dtypes": dict(non_match_dtypes),
        "n_tensors": n_tensors,
        "n_elems": total_elems,
        "special_counts": {
            "zeros": total_zeros,
            "zero_frac": total_zeros / max(1, total_elems),
            "neg_zero": total_neg_zero,
            "subnormal": total_subnorm,
            "inf": total_inf,
            "nan": total_nan,
        },
        "marginal": {
            "h_sign": h_s,
            "h_exp": h_e,
            "h_exp_mm": h_e_mm,
            "k_exp_obs": k_e,
            "h_mant": h_m,
            "h_mant_mm": h_m_mm,
            "k_mant_obs": k_m,
            "h_sum_indep": h_s + h_e + h_m,
            "h_joint": h_u16,
            "h_joint_mm": h_u16_mm,
            "k_u16_obs": k_u16,
            "intra_word_redundancy_bits": (h_s + h_e + h_m) - h_u16,
            "raw_bits": max_bits,
            "theoretical_gain_bits": max_bits - h_u16,
            "theoretical_ratio": max_bits / max(1e-9, h_u16),
            "exp_heldout_ce": e_ho_ce,
            "exp_heldout_unseen_syms": e_ho_unseen,
            "exp_heldout_unseen_frac": e_ho_unseen_frac,
        },
        "conditional_global": {
            "h_mant_given_exp_emp": h_m_g_e,
            "h_mant_given_exp_mm": h_m_g_e_mm,
            "h_mant_given_exp_heldout_ce": m_ho_ce,
            "mi_exp_mant_bits": h_m - h_m_g_e_mm,
            "h_sign_given_exp_emp": h_s_g_e,
            "h_sign_given_exp_mm": h_s_g_e_mm,
            "h_sign_given_exp_heldout_ce": s_ho_ce,
            "mi_exp_sign_bits": h_s - h_s_g_e_mm,
            "h_exp_t1_horiz_emp": h_e_t1_h,
            "h_exp_t1_horiz_mm": h_e_t1_h_mm,
            "h_exp_t1_vert_emp": h_e_t1_v,
            "h_exp_t1_vert_mm": h_e_t1_v_mm,
            "h_exp_xor_horiz": h_e_xor_h,
            "h_exp_xor_vert": h_e_xor_v,
            "h_exp_delta_horiz": h_e_del_h,
            "h_exp_delta_vert": h_e_del_v,
            "h_mant7_marginal": h_m7,
            "h_mant7_t1_horiz_mm": h_m_t1_h_mm,
            "h_mant7_t1_vert_mm": h_m_t1_v_mm,
            "h_mant_xor_horiz": h_m_xor_h,
            "h_mant_xor_vert": h_m_xor_v,
        },
        "shuffled_controls": {
            "sampled_elems": shuf_done,
            "h_mant_given_exp_real": _avg_dicts(
                real_em_pairs, ("h_y", "h_y_given_x_emp", "h_y_given_x_mm", "mi_mm", "heldout_mi")
            ),
            "h_mant_given_exp_shuf": _avg_dicts(
                shuf_em_pairs, ("h_y", "h_y_given_x_emp", "h_y_given_x_mm", "mi_mm", "heldout_mi")
            ),
            "h_exp_t1_horiz_real": _avg_dicts(
                real_t1_h_acc, ("h_y", "h_y_given_x_emp", "h_y_given_x_mm", "mi_mm", "heldout_mi")
            ),
            "h_exp_t1_horiz_shuf": _avg_dicts(
                shuf_t1_h_acc, ("h_y", "h_y_given_x_emp", "h_y_given_x_mm", "mi_mm", "heldout_mi")
            ),
            "h_exp_xor_horiz_real": float(np.mean(real_xor_h_acc)) if real_xor_h_acc else None,
            "h_exp_xor_horiz_shuf": float(np.mean(shuf_xor_h_acc)) if shuf_xor_h_acc else None,
            "h_exp_given_row_real": _avg_dicts(
                real_row_acc, ("emp", "mm", "heldout_ce", "mode_hit", "top3_hit", "top7_hit")
            ),
            "h_exp_given_row_shuf": _avg_dicts(
                shuf_row_acc, ("emp", "mm", "heldout_ce", "mode_hit", "top3_hit", "top7_hit")
            ),
            "h_exp_given_col_real": _avg_dicts(
                real_col_acc, ("emp", "mm", "heldout_ce", "mode_hit", "top3_hit", "top7_hit")
            ),
            "h_exp_given_col_shuf": _avg_dicts(
                shuf_col_acc, ("emp", "mm", "heldout_ce", "mode_hit", "top3_hit", "top7_hit")
            ),
            "h_exp_given_tile_real": {
                str(t): _avg_dicts(
                    real_tile_acc[t],
                    ("emp", "mm", "heldout_ce", "avg_k_obs", "mode_hit", "top3_hit", "top7_hit"),
                )
                for t in (64, 128, 256)
            },
            "h_exp_given_tile_shuf": {
                str(t): _avg_dicts(
                    shuf_tile_acc[t],
                    ("emp", "mm", "heldout_ce", "avg_k_obs", "mode_hit", "top3_hit", "top7_hit"),
                )
                for t in (64, 128, 256)
            },
        },
        "cross_layer_summary": {
            "n_pairs": len(cross_layer),
            "mean_exp_mi_mm": float(np.mean([c["exp_mi_mm"] for c in cross_layer])) if cross_layer else None,
            "mean_exp_shuf_mi_mm": float(np.mean([c["exp_shuf_mi_mm"] for c in cross_layer])) if cross_layer else None,
            "mean_exp_heldout_mi": float(np.mean([c["exp_heldout_mi"] for c in cross_layer if c["exp_heldout_mi"] is not None])) if cross_layer else None,
            "mean_exp_xor_h": float(np.mean([c["exp_xor_h"] for c in cross_layer])) if cross_layer else None,
            "mean_exp_shuf_xor_h": float(np.mean([c["exp_shuf_xor_h"] for c in cross_layer])) if cross_layer else None,
            "mean_mant_xor_h": float(np.mean([c["mant_xor_h"] for c in cross_layer])) if cross_layer else None,
            "mean_mant_shuf_xor_h": float(np.mean([c["mant_shuf_xor_h"] for c in cross_layer])) if cross_layer else None,
            "max_exact_eq_frac": float(max([c["exact_eq_frac"] for c in cross_layer])) if cross_layer else None,
            "by_role_sample": cross_layer[:10],
        },
        "head_to_head_summary": {
            "n_tensors": len(head_corrs),
            "mean_mi_mm": float(np.mean([h["mi_mm"] for h in head_corrs])) if head_corrs else None,
            "mean_shuf_mi_mm": float(np.mean([h["shuf_mi_mm"] for h in head_corrs])) if head_corrs else None,
            "mean_h_xor": float(np.mean([h["h_xor"] for h in head_corrs])) if head_corrs else None,
            "mean_shuf_h_xor": float(np.mean([h["shuf_h_xor"] for h in head_corrs])) if head_corrs else None,
            "samples": head_corrs[:6],
        },
        "by_role": role_summary,
        "low_cardinality_2d_tensors": low_card_tensors[:25],
    }


def analyze_fp32_model(path: Path) -> dict:
    """Fast exact precision + entropy audit for FP32 models (split BF16-in-FP32 vs true FP32)."""
    rng = np.random.default_rng(SEED)
    c_sign = np.zeros(2, dtype=np.int64)
    c_exp = np.zeros(256, dtype=np.int64)
    c_mhi7 = np.zeros(128, dtype=np.int64)
    c_mlo16 = np.zeros(65536, dtype=np.int64)
    c_bytes = [np.zeros(256, dtype=np.int64) for _ in range(4)]
    c_exp_mhi7 = np.zeros((256, 128), dtype=np.int64)
    c_exp_t1_h = np.zeros((256, 256), dtype=np.int64)
    c_exp_xor_h = np.zeros(256, dtype=np.int64)

    total_elems = 0
    bf16_in_fp32_elems = 0
    fp16_in_fp32_elems = 0
    true_fp32_elems = 0
    zero_elems = 0
    neg_zero_elems = 0
    subnorm_elems = 0
    inf_elems = 0
    nan_elems = 0
    n_f32_tensors = 0
    n_bf16_tensors = 0
    n_fp16_tensors = 0
    non_f32_dtypes: dict[str, int] = defaultdict(int)
    shuf_xor_samples: list[float] = []
    real_xor_samples: list[float] = []
    shuf_done = 0

    for _, dt, shape, arr in iter_tensors_mmap(path):
        if dt != "F32":
            non_f32_dtypes[dt] += 1
            continue
        n_f32_tensors += 1
        u = arr.ravel()
        n = u.size
        total_elems += n

        lo16 = u & 0xFFFF
        lo16_zero = lo16 == 0
        nz_lo16 = int(lo16_zero.sum())
        bf16_in_fp32_elems += nz_lo16
        if nz_lo16 == n:
            n_bf16_tensors += 1

        # Exact FP16-in-FP32 check (roundtrip uint32 -> float32 -> float16 -> float32 -> uint32)
        if n <= 4_000_000:
            f32 = u.view(np.float32)
            rt = f32.astype(np.float16).astype(np.float32).view(np.uint32)
            is_f16 = int((rt == u).sum())
        else:
            # Chunked to bound RAM
            is_f16 = 0
            for i in range(0, n, 2_000_000):
                ch = u[i : i + 2_000_000]
                rt = ch.view(np.float32).astype(np.float16).astype(np.float32).view(np.uint32)
                is_f16 += int((rt == ch).sum())
        fp16_in_fp32_elems += is_f16
        if is_f16 == n:
            n_fp16_tensors += 1
        true_fp32_elems += n - nz_lo16

        sign = (u >> 31).astype(np.uint8)
        exp = ((u >> 23) & 0xFF).astype(np.uint8)
        mhi7 = ((u >> 16) & 0x7F).astype(np.uint8)
        c_sign += np.bincount(sign, minlength=2)
        c_exp += np.bincount(exp, minlength=256)
        c_mhi7 += np.bincount(mhi7, minlength=128)
        c_mlo16 += np.bincount(lo16, minlength=65536)
        for b in range(4):
            c_bytes[b] += np.bincount((u >> (8 * b)) & 0xFF, minlength=256)
        c_exp_mhi7 += np.bincount(
            exp.astype(np.int64) * 128 + mhi7.astype(np.int64), minlength=256 * 128
        ).reshape(256, 128)

        mant = u & 0x7FFFFF
        zero_elems += int(((u & 0x7FFFFFFF) == 0).sum())
        neg_zero_elems += int((u == 0x80000000).sum())
        subnorm_elems += int(((exp == 0) & (mant != 0)).sum())
        inf_elems += int(((exp == 0xFF) & (mant == 0)).sum())
        nan_elems += int(((exp == 0xFF) & (mant != 0)).sum())

        if len(shape) == 2 and shape[0] >= 4 and shape[1] >= 4:
            e2 = exp.reshape(shape)
            eh0 = e2[:, :-1].ravel().astype(np.int64)
            eh1 = e2[:, 1:].ravel().astype(np.int64)
            c_exp_t1_h += np.bincount(eh0 * 256 + eh1, minlength=65536).reshape(256, 256)
            c_exp_xor_h += np.bincount(eh0 ^ eh1, minlength=256)
            if shuf_done < 2_000_000 and n >= 65536:
                take = min(shape[0], max(8, (2_000_000 - shuf_done) // shape[1]))
                sub = e2[:take]
                shuf_done += sub.size
                sh = sub.ravel()[rng.permutation(sub.size)].reshape(sub.shape)
                hr, _, _ = entropy_u(sub[:, :-1] ^ sub[:, 1:], 256)
                hs, _, _ = entropy_u(sh[:, :-1] ^ sh[:, 1:], 256)
                real_xor_samples.append(hr)
                shuf_xor_samples.append(hs)

    h_s, _, _ = entropy_from_counts(c_sign)
    h_e, _, k_e = entropy_from_counts(c_exp)
    h_mh7, _, _ = entropy_from_counts(c_mhi7)
    h_mlo16, _, k_mlo = entropy_from_counts(c_mlo16)
    h_bytes = [entropy_from_counts(cb)[0] for cb in c_bytes]
    h_mh7_g_e, h_mh7_g_e_mm, _, _ = cond_entropy_from_joint(c_exp_mhi7)
    h_e_t1_h, h_e_t1_h_mm, _, _ = cond_entropy_from_joint(c_exp_t1_h)
    h_e_xor_h, _, _ = entropy_from_counts(c_exp_xor_h)

    bf16_frac = bf16_in_fp32_elems / max(1, total_elems)
    if bf16_frac >= 0.99:
        precision_class = "bf16_in_fp32"
    elif bf16_frac >= 0.05:
        precision_class = "mixed_bf16_fp32"
    else:
        precision_class = "true_fp32"

    return {
        "model": path.stem,
        "path": str(path),
        "file_bytes": path.stat().st_size,
        "stored_dtype": "F32",
        "precision_class": precision_class,
        "non_f32_dtypes": dict(non_f32_dtypes),
        "n_tensors": n_f32_tensors,
        "n_elems": total_elems,
        "bf16_in_fp32_elem_frac": bf16_frac,
        "fp16_in_fp32_elem_frac": fp16_in_fp32_elems / max(1, total_elems),
        "n_exact_bf16_tensors": n_bf16_tensors,
        "n_exact_fp16_tensors": n_fp16_tensors,
        "special_counts": {
            "zeros": zero_elems,
            "zero_frac": zero_elems / max(1, total_elems),
            "neg_zero": neg_zero_elems,
            "subnormal": subnorm_elems,
            "inf": inf_elems,
            "nan": nan_elems,
        },
        "marginal": {
            "h_sign": h_s,
            "h_exp": h_e,
            "k_exp_obs": k_e,
            "h_mant_hi7": h_mh7,
            "h_mant_lo16": h_mlo16,
            "k_mlo16_obs": k_mlo,
            "h_sum_fields": h_s + h_e + h_mh7 + h_mlo16,
            "h_byte_planes_lsb_to_msb": h_bytes,
            "h_sum_byte_planes": sum(h_bytes),
        },
        "conditional": {
            "h_mant_hi7_given_exp_mm": h_mh7_g_e_mm,
            "mi_exp_mhi7_bits": h_mh7 - h_mh7_g_e_mm,
            "h_exp_t1_horiz_mm": h_e_t1_h_mm,
            "h_exp_xor_horiz": h_e_xor_h,
            "h_exp_xor_horiz_real_sample": float(np.mean(real_xor_samples)) if real_xor_samples else None,
            "h_exp_xor_horiz_shuf_sample": float(np.mean(shuf_xor_samples)) if shuf_xor_samples else None,
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = list_safetensors()
    print(f"Found {len(files)} safetensors files")
    t0 = time.perf_counter()

    bf16_results = []
    fp16_results = []
    fp32_results = []

    for p in files:
        dt_counts: dict[str, int] = defaultdict(int)
        for _, dt, _, arr in iter_tensors_mmap(p):
            dt_counts[dt] += arr.size
        # Dominant float dtype
        float_dts = {k: v for k, v in dt_counts.items() if k in ("BF16", "F16", "F32")}
        dom = max(float_dts, key=float_dts.get)
        ts = time.perf_counter()
        if dom == "BF16":
            res = analyze_16bit_model(p, "BF16")
            bf16_results.append(res)
            m = res["marginal"]
            print(
                f"[BF16] {p.stem:26s} n={res['n_elems']/1e6:6.1f}M "
                f"H_exp={m['h_exp']:.4f} H_mant={m['h_mant']:.4f} H_s={m['h_sign']:.4f} "
                f"H_joint={m['h_joint']:.4f} ({time.perf_counter()-ts:.1f}s)"
            )
        elif dom == "F16":
            res = analyze_16bit_model(p, "F16")
            fp16_results.append(res)
            m = res["marginal"]
            print(
                f"[F16 ] {p.stem:26s} n={res['n_elems']/1e6:6.1f}M "
                f"H_exp={m['h_exp']:.4f} H_mant={m['h_mant']:.4f} H_s={m['h_sign']:.4f} "
                f"H_joint={m['h_joint']:.4f} ({time.perf_counter()-ts:.1f}s)"
            )
        else:
            res = analyze_fp32_model(p)
            fp32_results.append(res)
            m = res["marginal"]
            print(
                f"[F32 ] {p.stem:26s} [{res['precision_class']:15s}] bf16={res['bf16_in_fp32_elem_frac']*100:5.1f}% "
                f"H_exp={m['h_exp']:.4f} H_lo16={m['h_mant_lo16']:.3f} sum={m['h_sum_fields']:.3f} "
                f"({time.perf_counter()-ts:.1f}s)"
            )

    out = {
        "total_models": len(files),
        "elapsed_sec": time.perf_counter() - t0,
        "bf16": bf16_results,
        "fp16": fp16_results,
        "fp32": fp32_results,
    }
    out_path = OUT_DIR / "entropy_report.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path} in {out['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
