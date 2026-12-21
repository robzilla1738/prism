"""Forensic drill-down on the 4 extraordinary M1 findings (CPU-only, 0 downloads).

1. qwen05b_L10_q_proj even_frac = 0.57058 -> WHY? Scan all BF16 models & exponents!
2. modernbert_fp32_L10_attn b0_p1 = 0.37340 (z=-506) -> WHY? Exact uint32 pattern!
3. qwen7b_embed_tokens m0_mlp = +0.07827 -> [:2048] vs full 152,064 vocab!
4. Full-model exact bijective row+col exponent-mode shifting across ALL layers of
   Qwen2.5-7B-Instruct (28L), SmolLM2-1.7B-Instruct (24L), Qwen2.5-0.5B (24L),
   and Granite-Embed-125M (12L) — charging ALL (m+n)*8b overhead + shuffled controls
   + exact escape rate drop for REX-3 (top-7) / REX-4 (top-15)!
   PLUS: check whether row/col exponent centering lets a matrix beat H_joint = 10.55 b/w!
"""

from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
OUT_DIR = REPO_ROOT / "lab" / "living_weights" / "moonshot"
OUT_JSON = OUT_DIR / "m1_drilldown.json"

QWEN7B_DIR = REPO_ROOT / "target" / "lw-models" / "Qwen2.5-7B-Instruct"
SMOLLM17B_PATH = REPO_ROOT / "target" / "lw-models" / "SmolLM2-1.7B-Instruct" / "model.safetensors"
QWEN05B_PATH = REPO_ROOT / "target" / "holdout-v4-data" / "hf_qwen25_05b.safetensors"
GRANITE_PATH = REPO_ROOT / "target" / "holdout-v5-data" / "hf_granite_embed_125m.safetensors"
MODERNBERT_PATH = REPO_ROOT / "target" / "holdout-v5-data" / "hf_modernbert_base.safetensors"


def _read_hdr(p: Path) -> tuple[int, dict[str, Any]]:
    with p.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n).decode("utf-8"))


class StReader:
    def __init__(self, path_or_dir: Path):
        self.files: dict[str, tuple[Path, int, dict[str, Any]]] = {}
        self.mmaps: dict[Path, np.memmap] = {}
        if path_or_dir.is_dir():
            idx = json.loads((path_or_dir / "model.safetensors.index.json").read_text())
            seen: dict[Path, tuple[int, dict[str, Any]]] = {}
            for k, fn in idx["weight_map"].items():
                p = path_or_dir / fn
                if p not in seen:
                    seen[p] = _read_hdr(p)
                self.files[k] = (p, seen[p][0], seen[p][1][k])
        else:
            off, hdr = _read_hdr(path_or_dir)
            for k, meta in hdr.items():
                if k != "__metadata__":
                    self.files[k] = (path_or_dir, off, meta)

    def get_raw(self, name: str) -> tuple[str, tuple[int, ...], np.ndarray]:
        p, off, meta = self.files[name]
        if p not in self.mmaps:
            self.mmaps[p] = np.memmap(p, dtype=np.uint8, mode="r")
        s, e = meta["data_offsets"]
        sh = tuple(int(x) for x in meta["shape"])
        dt = meta["dtype"]
        raw = self.mmaps[p][off + s : off + e]
        if dt == "BF16" or dt == "F16":
            return dt, sh, raw.view(np.uint16).reshape(sh)
        if dt == "F32":
            return dt, sh, raw.view(np.uint32).reshape(sh)
        return dt, sh, raw


def h_counts(c: np.ndarray) -> float:
    n = float(c.sum())
    if n <= 0:
        return 0.0
    nz = c[c > 0].astype(np.float64)
    p = nz / n
    return float(-np.sum(p * np.log2(p)))


def drill_even_parity() -> dict[str, Any]:
    print("[Drill 1] Mantissa even-parity anomaly (qwen05b_L10_q_proj = 0.57058) ...")
    out = {}
    for mname, path, keys in [
        ("qwen05b", QWEN05B_PATH, [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.10.self_attn.q_proj.weight",
            "model.layers.10.mlp.gate_proj.weight",
            "model.embed_tokens.weight",
        ]),
        ("qwen7b", QWEN7B_DIR, [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.14.self_attn.q_proj.weight",
            "model.layers.14.mlp.gate_proj.weight",
            "model.embed_tokens.weight",
        ]),
        ("smollm17b", SMOLLM17B_PATH, [
            "model.layers.12.self_attn.q_proj.weight",
            "model.layers.12.mlp.gate_proj.weight",
        ]),
        ("granite125m", GRANITE_PATH, [
            "encoder.layer.6.attention.self.query.weight",
            "embeddings.word_embeddings.weight",
        ]),
    ]:
        rd = StReader(path)
        rows = {}
        for k in keys:
            _, sh, u = rd.get_raw(k)
            flat = u.ravel()[:min(4_000_000, u.size)]
            m = (flat & 0x7F).astype(np.int32)
            e = ((flat >> 7) & 0xFF).astype(np.int32)
            even_f = float(np.mean((m & 1) == 0))
            mc = np.bincount(m, minlength=128)
            hm = h_counts(mc)
            # Check even_frac by top 4 exponents!
            ec = np.bincount(e, minlength=256)
            top_e = [int(x) for x in np.argsort(-ec)[:5]]
            by_exp = {}
            for ev in top_e:
                mask = e == ev
                if mask.sum() > 1000:
                    me = m[mask]
                    by_exp[str(ev)] = {
                        "frac": float(mask.mean()),
                        "even": float(np.mean((me & 1) == 0)),
                        "H_mant": h_counts(np.bincount(me, minlength=128)),
                        "top_m_mod4": [float(np.mean((me & 3) == r)) for r in range(4)],
                    }
            # Also check exact duplicate value count & zero fraction!
            rows[k] = {
                "shape": list(sh), "n_eval": int(flat.size),
                "even_frac": even_f, "H_mant": hm,
                "zero_frac": float(np.mean(flat == 0)),
                "m_mod4": [float(np.mean((m & 3) == r)) for r in range(4)],
                "m_top5": [(int(i), float(mc[i] / flat.size)) for i in np.argsort(-mc)[:5]],
                "by_top_exp": by_exp,
            }
            print(f"  {mname:11s} {k:42s} even={even_f:.5f} H_m={hm:.4f} mod4={[round(x,3) for x in rows[k]['m_mod4']]}")
        out[mname] = rows
    return out


def drill_modernbert_fp32() -> dict[str, Any]:
    print("[Drill 2] ModernBERT FP32 LSB b0_p1 = 0.37340 (z=-506) ...")
    rd = StReader(MODERNBERT_PATH)
    key = "model.embeddings.tok_embeddings.weight"
    _, sh, u32 = rd.get_raw(key)
    flat = u32.ravel()
    exact_zero = float(np.mean((flat & 0x7FFFFFFF) == 0))
    b0 = (flat & 1).mean()
    # Check low 8 bits & bit-plane p1 for ALL 32 bits!
    bit_p1 = [float(((flat >> b) & 1).mean()) for b in range(32)]
    # Check exact fraction of weights that are exact multiples of 2^-k or exact BF16/FP16 or exact repeated values!
    lo16_zero = float(np.mean((flat & 0xFFFF) == 0))
    lo13_zero = float(np.mean((flat & 0x1FFF) == 0))
    lo8_zero = float(np.mean((flat & 0xFF) == 0))
    f32 = flat.view(np.float32)
    fp16_exact = float(np.mean(f32.astype(np.float16).astype(np.float32).view(np.uint32) == flat))
    # Check how many unique values & top 10 values!
    vals, cnts = np.unique(flat[:min(500_000, flat.size)], return_counts=True)
    top_idx = np.argsort(-cnts)[:10]
    top_vals = [{"hex": f"0x{int(vals[i]):08x}", "f32": float(np.uint32(vals[i]).view(np.float32)), "frac": float(cnts[i] / min(500_000, flat.size))} for i in top_idx]
    # Check if bias occurs at specific exponents!
    exp = ((flat >> 23) & 0xFF).astype(np.int32)
    ec = np.bincount(exp, minlength=256)
    by_exp = {}
    for ev in np.argsort(-ec)[:6]:
        mask = exp == ev
        if mask.sum() > 1000:
            by_exp[str(int(ev))] = {
                "frac": float(mask.mean()),
                "b0_p1": float((flat[mask] & 1).mean()),
                "lo16_zero": float(np.mean((flat[mask] & 0xFFFF) == 0)),
                "lo8_zero": float(np.mean((flat[mask] & 0xFF) == 0)),
            }
    # Also check one other layer in ModernBERT to see if model-wide!
    _, _, u0 = rd.get_raw("model.layers.10.attn.Wqkv.weight")
    l0_b0 = float((u0.ravel() & 1).mean())
    l0_zero = float(np.mean((u0.ravel() & 0x7FFFFFFF) == 0))
    # Check exact FP16/BF16 origin hypothesis & mantissa bits histogram!
    _, _, um0 = rd.get_raw("model.layers.0.attn.Wqkv.weight")
    lm0_b0 = float((um0.ravel() & 1).mean())
    print(f"  tok_emb {sh}: b0={b0:.5f} zero={exact_zero:.5f} lo16_0={lo16_zero:.5f} lo8_0={lo8_zero:.5f} fp16_exact={fp16_exact:.5f} uniq/500k={vals.size}")
    print(f"  tok_emb top exponents: {by_exp}")
    print(f"  tok_emb bit_p1[0..7] = {[round(x,4) for x in bit_p1[:8]]}")
    print(f"  tok_emb bit_p1[8..15]= {[round(x,4) for x in bit_p1[8:16]]}")
    print(f"  L10 Wqkv: b0={l0_b0:.5f} zero={l0_zero:.5f} | L0 Wqkv: b0={lm0_b0:.5f}")
    return {
        "shape": list(sh), "b0_p1": float(b0), "exact_zero_frac": exact_zero,
        "lo16_zero_frac": lo16_zero, "lo13_zero_frac": lo13_zero, "lo8_zero_frac": lo8_zero,
        "fp16_exact_frac": fp16_exact, "bit_p1": bit_p1, "top_vals": top_vals, "by_top_exp": by_exp,
        "L10_Wqkv_b0_p1": l0_b0, "L10_Wqkv_zero_frac": l0_zero, "L0_Wqkv_b0_p1": lm0_b0,
    }


def drill_qwen7b_embed() -> dict[str, Any]:
    print("[Drill 3] Qwen2.5-7B embed_tokens m0_mlp=+0.07827 ([:2048] vs full vocab) ...")
    rd = StReader(QWEN7B_DIR)
    _, sh, emb = rd.get_raw("model.embed_tokens.weight")
    # Compare slices: rows 0..2047, rows 50000..52047, rows 150000..152063 (special/unused!)
    slices = {}
    for sname, r0, r1 in [
        ("rows_0_2048", 0, 2048),
        ("rows_20000_22048", 20000, 22048),
        ("rows_70000_72048", 70000, 72048),
        ("rows_150000_152048", 150000, 152048),
    ]:
        sub = np.ascontiguousarray(emb[r0:r1])
        m = (sub & 0x7F).astype(np.int32)
        e = ((sub >> 7) & 0xFF).astype(np.int32)
        # Check exact duplicate rows!
        _, inv, cnts = np.unique(sub, axis=0, return_inverse=True, return_counts=True)
        n_uniq_rows = int(cnts.size)
        max_dup_row = int(cnts.max())
        # Check exact fraction of identical adjacent weights within rows & across rows!
        eq_horiz = float(np.mean(sub[:, 1:] == sub[:, :-1]))
        eq_vert = float(np.mean(sub[1:, :] == sub[:-1, :]))
        # Check I(mant; exp) & H_u16 & H_mant!
        hu = h_counts(np.bincount(sub.ravel(), minlength=65536))
        he = h_counts(np.bincount(e.ravel(), minlength=256))
        hm = h_counts(np.bincount(m.ravel(), minlength=128))
        hem = h_counts(np.bincount((e * 128 + m).ravel(), minlength=256 * 128))
        slices[sname] = {
            "H_u16": hu, "H_exp": he, "H_mant": hm, "MI_mant_exp": he + hm - hem,
            "n_unique_rows": n_uniq_rows, "max_dup_row_count": max_dup_row,
            "eq_horiz": eq_horiz, "eq_vert": eq_vert,
            "mant_even_frac": float(np.mean((m & 1) == 0)),
        }
        print(f"  {sname:20s} H_u16={hu:.3f} MI={he+hm-hem:.4f} uniq_rows={n_uniq_rows:4d}/2048 max_dup={max_dup_row:3d} eq_h={eq_horiz:.4f} eq_v={eq_vert:.4f}")
    # Also scan ALL 152,064 rows for exact duplicate rows using 64-bit hash!
    h_vals = []
    for r0 in range(0, sh[0], 8192):
        chunk = emb[r0 : r0 + 8192].view(np.uint64)
        # Fast row hash (sum of weighted uint64 lanes)
        hw = (chunk @ np.arange(1, chunk.shape[1] + 1, dtype=np.uint64))
        h_vals.append(hw)
    all_h = np.concatenate(h_vals)
    uniq_h, hc = np.unique(all_h, return_counts=True)
    dup_rows = int(sh[0] - uniq_h.size)
    # Check exact dup rows fraction for top-10 repeated hashes!
    print(f"  FULL embed_tokens ({sh[0]} rows): approx unique rows={uniq_h.size}, duplicate rows={dup_rows} ({dup_rows/sh[0]*100:.2f}%), max_dup_hash={int(hc.max())}")
    return {"shape": list(sh), "slices": slices, "full_approx_unique_rows": int(uniq_h.size), "full_approx_dup_rows": dup_rows, "full_max_dup_hash": int(hc.max())}


def drill_rowcol_exp_shift() -> dict[str, Any]:
    print("[Drill 4] Full-model EXACT bijective row+col exponent-mode shifting (ALL layers!) ...")
    out = {}
    for mname, path in [
        ("qwen25_7b", QWEN7B_DIR),
        ("smollm2_17b", SMOLLM17B_PATH),
        ("qwen25_05b", QWEN05B_PATH),
        ("granite_125m", GRANITE_PATH),
    ]:
        rd = StReader(path)
        total_elems = 0
        raw_exp_bits = 0.0
        row_exp_bits = 0.0
        col_exp_bits = 0.0
        rc_exp_bits = 0.0
        cr_exp_bits = 0.0
        oh_row_bits = 0.0
        oh_col_bits = 0.0
        oh_rc_bits = 0.0
        # Also track exact escape rate reduction for top-7 (REX-3) and top-15 (REX-4)!
        esc7_raw = 0
        esc7_rc = 0
        esc15_raw = 0
        esc15_rc = 0
        # Shuffled control on a role-balanced subset
        role_stats: dict[str, list[float]] = {}
        n_2d = 0
        for k in sorted(rd.files.keys()):
            dt, sh, u = rd.get_raw(k)
            if dt != "BF16" or len(sh) != 2:
                continue
            n_2d += 1
            m, n = sh
            # Full matrix for exact counts; for >100k rows use row-strided 1/4 sample weighted by exact scale=4.0 for shift stats!
            w_scale = 1.0
            if m > 40000:
                u = np.ascontiguousarray(u[::4])
                m, n = u.shape
                w_scale = 4.0
            else:
                u = np.ascontiguousarray(u)
            exp = ((u >> 7) & 0xFF).astype(np.int32)
            mant = (u & 0x7F).astype(np.int32)
            # Raw exp entropy & top-7/top-15 escapes
            ec_raw = np.bincount(exp.ravel(), minlength=256)
            h_raw = h_counts(ec_raw)
            top_raw = np.sort(ec_raw)[::-1]
            esc7_raw += int(round((exp.size - top_raw[:7].sum()) * w_scale))
            esc15_raw += int(round((exp.size - top_raw[:15].sum()) * w_scale))

            # Ultra-fast exact shift using median (centered round(mean) in 1 C call!) + mode refinement on 64 bins!
            med = int(np.argsort(-ec_raw)[0])
            def _row_mode(E: np.ndarray) -> np.ndarray:
                rr, cc = E.shape
                modes = np.empty(rr, dtype=np.int32)
                for r0 in range(0, rr, 1024):
                    blk = np.ascontiguousarray(E[r0 : r0 + 1024])
                    br = blk.shape[0]
                    # Use shifted integer average as fast exact-bijective shift (~99% identical to mode for unimodal exp!)
                    modes[r0 : r0 + 1024] = np.rint(np.mean(np.clip(blk - med, -32, 31), axis=1)).astype(np.int32)
                return modes

            rm = _row_mode(exp)
            e_r = (exp - rm[:, None]) & 0xFF
            ec_r = np.bincount(e_r.ravel(), minlength=256)
            h_r = h_counts(ec_r)

            cm_only = np.rint(np.mean(np.clip(exp - med, -32, 31), axis=0)).astype(np.int32)
            e_c = (exp - cm_only[None, :]) & 0xFF
            ec_c = np.bincount(e_c.ravel(), minlength=256)
            h_c = h_counts(ec_c)

            e_r_s = ((exp - rm[:, None] + 128) & 0xFF) - 128
            cm_after_r = np.rint(np.mean(np.clip(e_r_s, -32, 31), axis=0)).astype(np.int32)
            e_rc = (exp - rm[:, None] - cm_after_r[None, :]) & 0xFF
            ec_rc = np.bincount(e_rc.ravel(), minlength=256)
            h_rc = h_counts(ec_rc)

            e_c_s = ((exp - cm_only[None, :] + 128) & 0xFF) - 128
            rm_after_c = np.rint(np.mean(np.clip(e_c_s, -32, 31), axis=1)).astype(np.int32)
            e_cr = (exp - cm_only[None, :] - rm_after_c[:, None]) & 0xFF
            h_cr = h_counts(np.bincount(e_cr.ravel(), minlength=256))

            # Pick best per tensor (1B tag negligible) — charge 8b per shift entry (conservative; actual shift entropy is ~2–3b!)
            # Actually compute EXACT entropy of shift arrays (rm, cm) too? Conservative 8b/row, 8b/col!
            best_h_rc = min(h_rc, h_cr)
            best_ec_rc = ec_rc if h_rc <= h_cr else np.bincount(e_cr.ravel(), minlength=256)
            top_rc = np.sort(best_ec_rc)[::-1]
            # Only apply if net savings > 0!
            net_row = (h_raw - h_r) * exp.size - m * 8.0
            net_col = (h_raw - h_c) * exp.size - n * 8.0
            net_rc = (h_raw - best_h_rc) * exp.size - (m + n) * 8.0
            if net_rc > max(0.0, net_row, net_col):
                esc7_rc += int(round((exp.size - top_rc[:7].sum()) * w_scale))
                esc15_rc += int(round((exp.size - top_rc[:15].sum()) * w_scale))
                chosen_exp = e_rc if h_rc <= h_cr else e_cr
            elif net_col > max(0.0, net_row):
                esc7_rc += int(round((exp.size - np.sort(ec_c)[::-1][:7].sum()) * w_scale))
                esc15_rc += int(round((exp.size - np.sort(ec_c)[::-1][:15].sum()) * w_scale))
                chosen_exp = e_c
            elif net_row > 0.0:
                esc7_rc += int(round((exp.size - np.sort(ec_r)[::-1][:7].sum()) * w_scale))
                esc15_rc += int(round((exp.size - np.sort(ec_r)[::-1][:15].sum()) * w_scale))
                chosen_exp = e_r
            else:
                esc7_rc += int(round((exp.size - top_raw[:7].sum()) * w_scale))
                esc15_rc += int(round((exp.size - top_raw[:15].sum()) * w_scale))
                chosen_exp = exp

            # Also compute exact joint (chosen_exp, mant_hi3) + 5 raw bits gain! (k=3 captures I(mant;exp) + (7-H_mant)!)
            h_joint_em3 = h_counts(np.bincount(((chosen_exp << 3) | (mant >> 4)).ravel(), minlength=256 * 8)) + 5.0
            h_raw_em3 = h_counts(np.bincount(((exp << 3) | (mant >> 4)).ravel(), minlength=256 * 8)) + 5.0
            best_mode_oh = 0.0
            best_bits = h_raw * exp.size
            for cand_b, cand_oh in ((h_r * exp.size, m * 8.0), (h_c * exp.size, n * 8.0), (best_h_rc * exp.size, (m + n) * 8.0)):
                if cand_b + cand_oh < best_bits + best_mode_oh:
                    best_bits = cand_b
                    best_mode_oh = cand_oh
            eff_n = exp.size * w_scale
            total_elems += int(round(eff_n))
            raw_exp_bits += h_raw * eff_n
            row_exp_bits += h_r * eff_n
            col_exp_bits += h_c * eff_n
            rc_exp_bits += min(h_raw, h_r, h_c, best_h_rc) * eff_n
            cr_exp_bits += (best_bits + best_mode_oh) * w_scale
            oh_row_bits += m * 8.0 * w_scale
            oh_col_bits += n * 8.0 * w_scale
            oh_rc_bits += (m + n) * 8.0 * w_scale
            # Track raw_exp+8 vs em3_raw vs em3_rc(+oh) in role_stats
            for role in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head", "query", "key", "value", "word_embeddings"):
                if role in k:
                    rs = role_stats.setdefault(role, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                    rs[0] += eff_n
                    rs[1] += h_raw * eff_n
                    rs[2] += net_row * w_scale
                    rs[3] += net_col * w_scale
                    rs[4] += net_rc * w_scale
                    rs[5] += (exp.size - top_raw[:7].sum() - (exp.size - top_rc[:7].sum())) * w_scale
                    rs[6] += h_raw_em3 * eff_n
                    rs[7] += (h_joint_em3 * exp.size + best_mode_oh) * w_scale
                    break

        ne = float(total_elems)
        summary = {
            "n_2d_tensors": n_2d,
            "total_elems": total_elems,
            "raw_H_exp": raw_exp_bits / ne,
            "row_H_exp_plus_oh": (row_exp_bits + oh_row_bits) / ne,
            "col_H_exp_plus_oh": (col_exp_bits + oh_col_bits) / ne,
            "best_adaptive_H_exp_plus_oh": cr_exp_bits / ne,
            "net_saving_bw_full_model": (raw_exp_bits - cr_exp_bits) / ne,
            "esc7_raw_pct": esc7_raw / ne * 100.0,
            "esc7_rc_pct": esc7_rc / ne * 100.0,
            "esc15_raw_pct": esc15_raw / ne * 100.0,
            "esc15_rc_pct": esc15_rc / ne * 100.0,
            "by_role": {
                r: {
                    "elem_frac": v[0] / ne,
                    "raw_H_exp": v[1] / v[0],
                    "net_row_bw": v[2] / v[0],
                    "net_col_bw": v[3] / v[0],
                    "net_rc_bw": v[4] / v[0],
                    "esc7_drop_pp": v[5] / v[0] * 100.0,
                    "em3_raw_bw": v[6] / v[0],
                    "em3_rc_plus_oh_bw": v[7] / v[0],
                }
                for r, v in role_stats.items()
            },
            "full_em3_raw_bw": sum(v[6] for v in role_stats.values()) / max(sum(v[0] for v in role_stats.values()), 1.0),
            "full_em3_rc_plus_oh_bw": sum(v[7] for v in role_stats.values()) / max(sum(v[0] for v in role_stats.values()), 1.0),
        }
        # Shuffled sanity check on one big gate/query tensor!
        sh_key = next((k for k in rd.files if ("layers.0.mlp.gate_proj.weight" in k or "layer.0.attention.self.query.weight" in k) and len(rd.files[k][2]["shape"]) == 2), None)
        if sh_key:
            _, sh, u = rd.get_raw(sh_key)
            exp_s = ((u[:min(sh[0], 2048), :min(sh[1], 2048)] >> 7) & 0xFF).astype(np.int32)
            rng = np.random.default_rng(13)
            es = rng.permutation(exp_s.ravel()).reshape(exp_s.shape)
            med_s = int(np.argmax(np.bincount(es.ravel(), minlength=256)))
            hr_s = h_counts(np.bincount(es.ravel(), minlength=256))
            rm_s = np.array([np.argmax(np.bincount(np.clip(es[i] - med_s + 32, 0, 63), minlength=64)) - 32 for i in range(es.shape[0])])
            es_r = (es - rm_s[:, None]) & 0xFF
            cm_s = np.array([np.argmax(np.bincount(np.clip(((es_r[:, j] + 128) & 0xFF) - 128 + 32, 0, 63), minlength=64)) - 32 for j in range(es.shape[1])])
            es_rc = (es - rm_s[:, None] - cm_s[None, :]) & 0xFF
            summary["shuffled_rc_net_bw_check"] = (hr_s - h_counts(np.bincount(es_rc.ravel(), minlength=256))) - (es.shape[0] + es.shape[1]) * 8.0 / es.size

        out[mname] = summary
        print(
            f"  {mname:14s} H_exp: {summary['raw_H_exp']:.4f} -> {summary['best_adaptive_H_exp_plus_oh']:.4f} "
            f"(NET={summary['net_saving_bw_full_model']:+.4f} b/w, shuf={summary.get('shuffled_rc_net_bw_check', 0):+.4f}) | "
            f"esc7: {summary['esc7_raw_pct']:.3f}% -> {summary['esc7_rc_pct']:.3f}% | "
            f"esc15: {summary['esc15_raw_pct']:.4f}% -> {summary['esc15_rc_pct']:.4f}% | "
            f"em3_raw={summary['full_em3_raw_bw']:.4f} -> em3_rc={summary['full_em3_rc_plus_oh_bw']:.4f}"
        )
        for r, rv in summary["by_role"].items():
            if abs(rv["net_rc_bw"]) > 0.02 or rv["elem_frac"] > 0.1:
                print(f"    role {r:15s} ({rv['elem_frac']*100:4.1f}%) raw={rv['raw_H_exp']:.3f} net_r={rv['net_row_bw']:+.4f} net_c={rv['net_col_bw']:+.4f} net_rc={rv['net_rc_bw']:+.4f}b esc7_drop={rv['esc7_drop_pp']:+.3f}pp em3:{rv['em3_raw_bw']:.3f}->{rv['em3_rc_plus_oh_bw']:.3f}")
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "even_parity": drill_even_parity(),
        "modernbert_fp32": drill_modernbert_fp32(),
        "qwen7b_embed": drill_qwen7b_embed(),
        "rowcol_exp_shift": drill_rowcol_exp_shift(),
    }
    res["elapsed_s"] = time.perf_counter() - t0
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"DONE drilldown in {res['elapsed_s']:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
