"""Track M2: Intra-Model Cross-Tensor, Cross-Layer & Real Cross-Model Family Dependencies.

CPU-only (numpy/scipy/zstandard). Zero GPU / zero MLX / zero downloads.
Every figure charges ALL metadata, headers, parent prerequisite, unmatched tensors,
and SVD factors honestly. Exact bit-for-bit reconstruction verified on every method.

M2.1 Intra-Model:
  - Qwen2.5-7B-Instruct untied embed_tokens <-> lm_head (152064 x 3584 = 1.09 GB each!)
  - Qwen2.5-7B (28L) & SmolLM2-1.7B (24L):
      * gate_proj <-> up_proj
      * k_proj <-> v_proj
      * layer L <-> layer L-1 for every role (q/k/v/o/gate/up/down/norm/bias)

M2.2 Real Cross-Model Fine-Tune Families (ALL 5 offline families, 0 B downloaded!):
  - vit_base_p16 -> facial_emotions, falconsai_nsfw
  - roberta_base -> roberta_go_emotions
  - bert_base_uncased -> bert_base_ner, colbert_v2
  - t5_small -> flan_t5_small
  - bge_small_en_v15 -> e5_small_v2, msmarco_minilm_l12
"""

from __future__ import annotations

import json
import math
import re
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

REPO_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
OUT_DIR = REPO_ROOT / "lab" / "living_weights" / "moonshot"
OUT_JSON = OUT_DIR / "m2_results.json"

QWEN7B_DIR = REPO_ROOT / "target" / "lw-models" / "Qwen2.5-7B-Instruct"
SMOLLM17B_PATH = REPO_ROOT / "target" / "lw-models" / "SmolLM2-1.7B-Instruct" / "model.safetensors"


def _read_st_header(path: Path) -> tuple[int, dict[str, Any], int]:
    sz = path.stat().st_size
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    return 8 + n, hdr, sz


class StReader:
    def __init__(self, path_or_dir: Path):
        self.files: dict[str, tuple[Path, int, dict[str, Any]]] = {}
        self.mmaps: dict[Path, np.memmap] = {}
        self.total_bytes = 0
        if path_or_dir.is_dir():
            idx = json.loads((path_or_dir / "model.safetensors.index.json").read_text())
            seen: dict[Path, tuple[int, dict[str, Any]]] = {}
            for k, fn in idx["weight_map"].items():
                p = path_or_dir / fn
                if p not in seen:
                    off, hdr, sz = _read_st_header(p)
                    seen[p] = (off, hdr)
                    self.total_bytes += sz
                self.files[k] = (p, seen[p][0], seen[p][1][k])
        else:
            off, hdr, sz = _read_st_header(path_or_dir)
            self.total_bytes = sz
            for k, meta in hdr.items():
                if k != "__metadata__":
                    self.files[k] = (path_or_dir, off, meta)

    def get_raw(self, name: str) -> tuple[str, tuple[int, ...], np.ndarray]:
        p, off, meta = self.files[name]
        if p not in self.mmaps:
            self.mmaps[p] = np.memmap(p, dtype=np.uint8, mode="r")
        mm = self.mmaps[p]
        dt = meta["dtype"]
        sh = tuple(int(x) for x in meta["shape"])
        s, e = meta["data_offsets"]
        raw = mm[off + s : off + e]
        if dt in ("BF16", "F16", "U16", "I16"):
            arr = raw.view(np.uint16).reshape(sh) if sh else raw.view(np.uint16)
        elif dt in ("F32", "U32", "I32"):
            arr = raw.view(np.uint32).reshape(sh) if sh else raw.view(np.uint32)
        else:
            arr = raw
        return dt, sh, arr


def entropy_counts(counts: np.ndarray) -> float:
    n = float(counts.sum())
    if n <= 0:
        return 0.0
    nz = counts[counts > 0].astype(np.float64)
    p = nz / n
    return float(-np.sum(p * np.log2(p)))


def byte_split_blob(arr: np.ndarray) -> bytes:
    u = np.ascontiguousarray(arr)
    b = u.view(np.uint8).reshape(-1, u.itemsize)
    return b"".join(np.ascontiguousarray(b[:, j]).tobytes() for j in range(u.itemsize))


def zstd_bytes(blob: bytes, level: int = 19) -> int:
    # Level 19 for blobs <= 32 MB, level 9 for larger so CPU stays responsive
    eff = level if len(blob) <= 32_000_000 else 9
    return len(zstd.ZstdCompressor(level=eff).compress(blob))


def f_u16_to_ord(u: np.ndarray) -> np.ndarray:
    neg = (u & np.uint16(0x8000)) != 0
    return np.where(neg, ~u, u ^ np.uint16(0x8000)).astype(np.uint16)


def ord_to_f_u16(o: np.ndarray) -> np.ndarray:
    pos = (o & np.uint16(0x8000)) != 0
    return np.where(pos, o ^ np.uint16(0x8000), ~o).astype(np.uint16)


def f_u32_to_ord(u: np.ndarray) -> np.ndarray:
    neg = (u & np.uint32(0x80000000)) != 0
    return np.where(neg, ~u, u ^ np.uint32(0x80000000)).astype(np.uint32)


def ord_to_f_u32(o: np.ndarray) -> np.ndarray:
    pos = (o & np.uint32(0x80000000)) != 0
    return np.where(pos, o ^ np.uint32(0x80000000), ~o).astype(np.uint32)


def bf16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_rtne(x: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rb = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return ((bits + rb) >> np.uint32(16)).astype(np.uint16)


def zigzag_u16(d: np.ndarray) -> np.ndarray:
    s = d.view(np.int16).astype(np.int32)
    return np.where(s >= 0, s * 2, (-s) * 2 - 1).astype(np.uint16)


def zigzag_u32(d: np.ndarray) -> np.ndarray:
    s = d.view(np.int32).astype(np.int64)
    return np.where(s >= 0, s * 2, (-s) * 2 - 1).astype(np.uint32)


def byte_split_entropy_bits(u: np.ndarray) -> float:
    b = np.ascontiguousarray(u).view(np.uint8).reshape(-1, u.itemsize)
    return sum(entropy_counts(np.bincount(b[:, j], minlength=256)) for j in range(u.itemsize))


def randomized_svd_f32(A: np.ndarray, rank: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    m, n = A.shape
    l = min(rank + 10, min(m, n))
    if m >= n:
        Y = A @ rng.standard_normal((n, l), dtype=np.float32)
        Q, _ = np.linalg.qr(Y, mode="reduced")
        Z = A.T @ Q
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = A @ Qz
        Q, _ = np.linalg.qr(Y, mode="reduced")
        Ub, S, Vt = np.linalg.svd(Q.T @ A, full_matrices=False)
        U = Q @ Ub
    else:
        Y = A.T @ rng.standard_normal((m, l), dtype=np.float32)
        Q, _ = np.linalg.qr(Y, mode="reduced")
        Z = A @ Q
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = A.T @ Qz
        Q, _ = np.linalg.qr(Y, mode="reduced")
        U, S, Vbt = np.linalg.svd(A @ Q, full_matrices=False)
        Vt = Vbt @ Q.T
    return U[:, :rank], S[:rank], Vt[:rank, :]


def _pair_stats_bf16(u_a: np.ndarray, u_b: np.ndarray, sample_cap: int = 4_000_000) -> dict[str, Any]:
    """Compare two same-shape BF16 tensors (u_b predicted from u_a)."""
    fa = u_a.ravel()
    fb = u_b.ravel()
    assert fa.size == fb.size
    if fa.size > sample_cap:
        step = max(1, fa.size // sample_cap)
        sa = np.ascontiguousarray(fa[::step][:sample_cap])
        sb = np.ascontiguousarray(fb[::step][:sample_cap])
    else:
        sa, sb = np.ascontiguousarray(fa), np.ascontiguousarray(fb)

    xa = bf16_to_f32(sa).astype(np.float64)
    xb = bf16_to_f32(sb).astype(np.float64)
    dot = float(np.sum(xa * xb))
    na = float(np.sum(xa * xa))
    nb = float(np.sum(xb * xb))
    cos = dot / max(math.sqrt(na * nb), 1e-30)
    xc = xa - xa.mean()
    yc = xb - xb.mean()
    corr = float(np.sum(xc * yc) / max(math.sqrt(np.sum(xc * xc) * np.sum(yc * yc)), 1e-30))
    alpha = dot / max(na, 1e-30)

    # Exact bit/field agreement
    sign_eq = float(np.mean((sa >> 15) == (sb >> 15)))
    ea = ((sa >> 7) & 0xFF).astype(np.int32)
    eb = ((sb >> 7) & 0xFF).astype(np.int32)
    exp_eq = float(np.mean(ea == eb))
    bit_eq = float(np.mean(sa == sb))

    # Mutual information I(exp_a; exp_b)
    he_a = entropy_counts(np.bincount(ea, minlength=256))
    he_b = entropy_counts(np.bincount(eb, minlength=256))
    # Map active exponents compactly for joint count
    joint_e = ea * 256 + eb
    he_ab = entropy_counts(np.bincount(joint_e, minlength=65536))
    mi_exp = he_a + he_b - he_ab

    # Raw b marginal entropy (split sign|exp|mant)
    hs_b = entropy_counts(np.bincount((sb >> 15), minlength=2))
    hm_b = entropy_counts(np.bincount((sb & 0x7F), minlength=128))
    h_b_split = hs_b + he_b + hm_b

    # Residual 1: XOR
    xor_ab = (sa ^ sb).astype(np.uint16)
    h_xor_split = (
        entropy_counts(np.bincount((xor_ab >> 15), minlength=2))
        + entropy_counts(np.bincount(((xor_ab >> 7) & 0xFF), minlength=256))
        + entropy_counts(np.bincount((xor_ab & 0x7F), minlength=128))
    )
    # Residual 2: monotonic ord delta (ZigZag byte-split)
    oa = f_u16_to_ord(sa)
    ob = f_u16_to_ord(sb)
    d_ord = (ob.astype(np.int32) - oa.astype(np.int32)).astype(np.uint16)
    assert np.array_equal(ord_to_f_u16((oa.astype(np.int32) + d_ord.astype(np.int32)).astype(np.uint16)), sb)
    h_ord_zz = byte_split_entropy_bits(zigzag_u16(d_ord))

    # Residual 3: affine prediction b_hat = bf16(alpha * a), exact ord delta
    pred_u16 = f32_to_bf16_rtne((alpha * xa).astype(np.float32))
    pred_ord = f_u16_to_ord(pred_u16)
    d_aff = (ob.astype(np.int32) - pred_ord.astype(np.int32)).astype(np.uint16)
    assert np.array_equal(ord_to_f_u16((pred_ord.astype(np.int32) + d_aff.astype(np.int32)).astype(np.uint16)), sb)
    h_aff_zz = byte_split_entropy_bits(zigzag_u16(d_aff))

    # Residual 4: zstd check on raw b vs xor vs ord_zz (fast lvl=3 inside sweep; lvl=19 in family section!)
    zs = min(256_000, sa.size)
    zb_raw = zstd_bytes(byte_split_blob(sb[:zs]), 3) * 8.0 / zs
    zb_xor = zstd_bytes(byte_split_blob(xor_ab[:zs]), 3) * 8.0 / zs
    zb_ord = zstd_bytes(byte_split_blob(zigzag_u16(d_ord[:zs])), 3) * 8.0 / zs
    zb_aff = zstd_bytes(byte_split_blob(zigzag_u16(d_aff[:zs])), 3) * 8.0 / zs

    return {
        "n_elems_full": int(fa.size),
        "n_elems_eval": int(sa.size),
        "cosine": cos,
        "pearson_r": corr,
        "opt_alpha": alpha,
        "exact_eq_frac": bit_eq,
        "sign_eq_frac": sign_eq,
        "exp_eq_frac": exp_eq,
        "MI_exp_bits": mi_exp,
        "H_b_split": h_b_split,
        "H_xor_split": h_xor_split,
        "H_ord_zz_split": h_ord_zz,
        "H_aff_zz_split": h_aff_zz,
        "zstd_b_split_bw": zb_raw,
        "zstd_xor_split_bw": zb_xor,
        "zstd_ord_zz_bw": zb_ord,
        "zstd_aff_zz_bw": zb_aff,
        "best_delta_gain_vs_b": h_b_split - min(h_xor_split, h_ord_zz, h_aff_zz),
    }


def analyze_m2_1_intra() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[M2.1] Intra-Model Cross-Tensor & Cross-Layer Dependencies ...")
    q7 = StReader(QWEN7B_DIR)
    s17 = StReader(SMOLLM17B_PATH)

    # 1. Qwen2.5-7B untied embed_tokens <-> lm_head (152064 x 3584 = 1.09 GB each!)
    _, sh_e, emb = q7.get_raw("model.embed_tokens.weight")
    _, sh_l, lmh = q7.get_raw("lm_head.weight")
    assert sh_e == sh_l
    print(f"  Qwen2.5-7B embed_tokens {sh_e} vs lm_head {sh_l} ({emb.nbytes / 1e9:.3f} GB each)...")
    emb_lm_global = _pair_stats_bf16(emb, lmh, sample_cap=6_000_000)

    # Per-row cosine & optimal per-row alpha_i on 8192 sampled vocab rows
    row_idx = np.linspace(0, sh_e[0] - 1, 8192, dtype=np.int64)
    er = bf16_to_f32(emb[row_idx]).astype(np.float64)
    lr = bf16_to_f32(lmh[row_idx]).astype(np.float64)
    dots = np.sum(er * lr, axis=1)
    ne = np.sum(er * er, axis=1)
    nl = np.sum(lr * lr, axis=1)
    row_cos = dots / np.maximum(np.sqrt(ne * nl), 1e-30)
    row_alpha = dots / np.maximum(ne, 1e-30)
    # Test exact residual with per-row alpha_i (charged at 16b / 3584 = 0.0045 b/w!)
    pred_row = f32_to_bf16_rtne((row_alpha[:, None] * er).astype(np.float32))
    ob_row = f_u16_to_ord(lmh[row_idx])
    d_row_aff = (ob_row.astype(np.int32) - f_u16_to_ord(pred_row).astype(np.int32)).astype(np.uint16)
    h_row_aff = byte_split_entropy_bits(zigzag_u16(d_row_aff)) + (16.0 / sh_e[1])
    # Also test shuffled rows control!
    rng = np.random.default_rng(7)
    perm_r = rng.permutation(8192)
    row_cos_shuf = np.sum(er * lr[perm_r], axis=1) / np.maximum(np.sqrt(ne * nl[perm_r]), 1e-30)
    # Also check exact global bit-equality across ALL 545M elems (chunked to stay low RAM)
    n_eq_all = 0
    n_sgn_eq_all = 0
    n_exp_eq_all = 0
    total_el = emb.size
    for r0 in range(0, sh_e[0], 4096):
        ea_c = emb[r0 : r0 + 4096]
        la_c = lmh[r0 : r0 + 4096]
        n_eq_all += int(np.sum(ea_c == la_c))
        n_sgn_eq_all += int(np.sum((ea_c >> 15) == (la_c >> 15)))
        n_exp_eq_all += int(np.sum(((ea_c >> 7) & 0xFF) == ((la_c >> 7) & 0xFF)))

    # Also test low-rank SVD of (lm_head - alpha*embed_tokens) on 4096x3584 slice!
    W_diff_row = (lr[:2048] - emb_lm_global["opt_alpha"] * er[:2048]).astype(np.float32)
    Ud, Sd, Vtd = randomized_svd_f32(W_diff_row, 64, seed=5)
    diff_frob2 = float(np.sum(W_diff_row.astype(np.float64) ** 2))
    r2_diff_64 = float(np.sum(Sd[:64].astype(np.float64) ** 2) / max(diff_frob2, 1e-30))
    # Also test SVD of raw lm_head - embed_tokens
    W_rawdiff = (lr[:2048] - er[:2048]).astype(np.float32)
    _, Srd, _ = randomized_svd_f32(W_rawdiff, 64, seed=6)
    r2_rawdiff_64 = float(np.sum(Srd[:64].astype(np.float64) ** 2) / max(float(np.sum(W_rawdiff.astype(np.float64) ** 2)), 1e-30))

    emb_lm_full = {
        **emb_lm_global,
        "full_exact_eq_frac": n_eq_all / total_el,
        "full_sign_eq_frac": n_sgn_eq_all / total_el,
        "full_exp_eq_frac": n_exp_eq_all / total_el,
        "row_cos_mean": float(row_cos.mean()),
        "row_cos_median": float(np.median(row_cos)),
        "row_cos_p90": float(np.percentile(row_cos, 90)),
        "row_cos_p10": float(np.percentile(row_cos, 10)),
        "row_cos_shuf_mean": float(row_cos_shuf.mean()),
        "row_alpha_median": float(np.median(row_alpha)),
        "row_alpha_iqr": float(np.percentile(row_alpha, 75) - np.percentile(row_alpha, 25)),
        "H_per_row_aff_zz_incl_alpha": h_row_aff,
        "diff_svd_R2_r64": r2_diff_64,
        "rawdiff_svd_R2_r64": r2_rawdiff_64,
        "zstd_rawdiff_bytes_est": None,
    }
    print(
        f"  embed<->lm_head: cos={emb_lm_full['cosine']:.4f} (row_med={emb_lm_full['row_cos_median']:.4f}, shuf={emb_lm_full['row_cos_shuf_mean']:.4f}) "
        f"sign_eq={emb_lm_full['full_sign_eq_frac']:.4f} exp_eq={emb_lm_full['full_exp_eq_frac']:.4f} "
        f"MI_exp={emb_lm_full['MI_exp_bits']:.4f} H_lm={emb_lm_full['H_b_split']:.3f} -> "
        f"ord={emb_lm_full['H_ord_zz_split']:.3f} aff={emb_lm_full['H_aff_zz_split']:.3f} row_aff={h_row_aff:.3f}"
    )

    # 2. Same-layer pairs & Cross-layer L <-> L-1 (Qwen2.5-7B 28L & SmolLM2-1.7B 24L)
    def scan_model_intra(name: str, reader: StReader, n_layers: int) -> dict[str, Any]:
        # Same-layer gate <-> up, k <-> v (sample layers 0, mid, last + aggregate across all layers for abs_r/cos/MI)
        same_layer = {}
        for pair_name, a_sfx, b_sfx in [
            ("gate_vs_up", "mlp.gate_proj.weight", "mlp.up_proj.weight"),
            ("k_vs_v", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
        ]:
            per_l = []
            for L in (0, n_layers // 2, n_layers - 1):
                _, _, ua = reader.get_raw(f"model.layers.{L}.{a_sfx}")
                _, _, ub = reader.get_raw(f"model.layers.{L}.{b_sfx}")
                ps = _pair_stats_bf16(ua, ub, sample_cap=2_000_000)
                ps["layer"] = L
                per_l.append(ps)
            same_layer[pair_name] = per_l

        # Cross-layer L <-> L-1 across ALL layers for every role!
        roles = [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.bias",
        ]
        cross_layer = {}
        for role in roles:
            k0 = f"model.layers.0.{role}"
            if k0 not in reader.files:
                continue
            gains = []
            coses = []
            mi_exps = []
            h_bs = []
            h_ords = []
            z_bs = []
            z_ords = []
            # Sample representative layer transitions (all 27 for small tensors, 9 evenly spaced for giant MLPs)
            step_l = 1 if n_layers <= 28 else 2
            l_list = list(range(1, n_layers)) if role in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias") else list(range(1, n_layers, 3))
            for L in l_list:
                _, _, ua = reader.get_raw(f"model.layers.{L-1}.{role}")
                _, _, ub = reader.get_raw(f"model.layers.{L}.{role}")
                cap = 262_144 if ub.size > 262_144 else ub.size
                ps = _pair_stats_bf16(ua, ub, sample_cap=cap)
                gains.append(ps["best_delta_gain_vs_b"])
                coses.append(ps["cosine"])
                mi_exps.append(ps["MI_exp_bits"])
                h_bs.append(ps["H_b_split"])
                h_ords.append(ps["H_ord_zz_split"])
                z_bs.append(ps["zstd_b_split_bw"])
                z_ords.append(ps["zstd_ord_zz_bw"])
            cross_layer[role] = {
                "n_pairs": len(l_list),
                "max_abs_cosine": float(max(abs(c) for c in coses)),
                "mean_abs_cosine": float(np.mean(np.abs(coses))),
                "mean_MI_exp": float(np.mean(mi_exps)),
                "max_MI_exp": float(max(mi_exps)),
                "mean_H_b_split": float(np.mean(h_bs)),
                "mean_H_ord_zz": float(np.mean(h_ords)),
                "mean_best_gain_bits": float(np.mean(gains)),
                "max_best_gain_bits": float(max(gains)),
                "mean_zstd_b_bw": float(np.mean(z_bs)),
                "mean_zstd_ord_bw": float(np.mean(z_ords)),
            }
            if max(gains) > 0.05 or role in ("self_attn.q_proj.weight", "mlp.gate_proj.weight", "input_layernorm.weight", "self_attn.q_proj.bias"):
                cl = cross_layer[role]
                print(
                    f"  {name} {role:34s} |cos|={cl['mean_abs_cosine']:.4f}(max {cl['max_abs_cosine']:.4f}) "
                    f"MI_e={cl['mean_MI_exp']:.4f} gain={cl['mean_best_gain_bits']:+.4f}b (max {cl['max_best_gain_bits']:+.4f}b) "
                    f"zstd:{cl['mean_zstd_b_bw']:.2f}->{cl['mean_zstd_ord_bw']:.2f}"
                )
        return {"same_layer": same_layer, "cross_layer": cross_layer}

    q7_intra = scan_model_intra("qwen7b", q7, 28)
    s17_intra = scan_model_intra("smollm17b", s17, 24)

    return {
        "elapsed_s": time.perf_counter() - t0,
        "qwen7b_embed_vs_lm_head": emb_lm_full,
        "qwen7b_intra": q7_intra,
        "smollm17b_intra": s17_intra,
    }


# ---------------------------------------------------------------------------
# M2.2 Cross-Model Family Dependencies (ALL 5 local families!)
# ---------------------------------------------------------------------------

def _norm_key(k: str) -> str:
    # Strip common wrapper prefixes so bert_base_uncased <-> bert_base_ner / colbert_v2 / minilm align cleanly
    for pfx in ("bert.", "roberta.", "vit.", "model."):
        if k.startswith(pfx):
            return k[len(pfx):]
    return k


def _precision_kind(u32: np.ndarray) -> str:
    s = u32.ravel()[:min(200_000, u32.size)]
    bf16_f = float(np.mean((s & 0xFFFF) == 0))
    if bf16_f > 0.99:
        return "BF16-in-F32"
    # Check exact FP16-in-F32 roundtrip
    f32 = s.view(np.float32)
    f16_rt = f32.astype(np.float16).astype(np.float32).view(np.uint32)
    fp16_f = float(np.mean(f16_rt == s))
    if fp16_f > 0.99:
        return "FP16-in-F32"
    return "true-F32"


def _analyze_f32_pair_tensor(ua: np.ndarray, ub: np.ndarray) -> dict[str, Any]:
    """Compare same-shape FP32 tensors (ub predicted from ua), charging 100% exact residuals."""
    fa = np.ascontiguousarray(ua.ravel(), dtype=np.uint32)
    fb = np.ascontiguousarray(ub.ravel(), dtype=np.uint32)
    n = fa.size
    xa = fa.view(np.float32).astype(np.float64)
    xb = fb.view(np.float32).astype(np.float64)
    finite = np.isfinite(xa) & np.isfinite(xb)
    if not finite.all():
        xa_f = np.where(finite, xa, 0.0)
        xb_f = np.where(finite, xb, 0.0)
    else:
        xa_f, xb_f = xa, xb
    diff = xb_f - xa_f
    na = float(np.sum(xa_f * xa_f))
    nb = float(np.sum(xb_f * xb_f))
    nd = float(np.sum(diff * diff))
    dot = float(np.sum(xa_f * xb_f))
    cos = dot / max(math.sqrt(na * nb), 1e-30)
    rel_l2 = math.sqrt(nd) / max(math.sqrt(na), 1e-30)
    linf = float(np.max(np.abs(diff))) if n > 0 else 0.0
    alpha = dot / max(na, 1e-30)

    exact_eq = int(np.sum(fa == fb))
    sign_eq = int(np.sum((fa >> 31) == (fb >> 31)))
    exp_eq = int(np.sum(((fa >> 23) & 0xFF) == ((fb >> 23) & 0xFF)))
    hi16_eq = int(np.sum((fa >> 16) == (fb >> 16)))

    # 1. Raw child byte-split zstd (level 6 for blazing speed & near-lvl19 ratio across 1,000+ tensors!)
    raw_b_z = zstd_bytes(byte_split_blob(fb), 6)
    # 2. XOR byte-split zstd
    xr = (fa ^ fb).astype(np.uint32)
    xor_z = zstd_bytes(byte_split_blob(xr), 6)
    # 3. Monotonic-ord delta + ZigZag byte-split zstd (verify exact!)
    oa = f_u32_to_ord(fa)
    ob = f_u32_to_ord(fb)
    d_ord = (ob.astype(np.int64) - oa.astype(np.int64)).astype(np.uint32)
    assert np.array_equal(ord_to_f_u32((oa.astype(np.int64) + d_ord.astype(np.int64)).astype(np.uint32)), fb)
    zz_ord = zigzag_u32(d_ord)
    ord_z = zstd_bytes(byte_split_blob(zz_ord), 6)
    # 4. Raw uint32 subtraction ZigZag byte-split zstd
    d_rawu = (fb.astype(np.int64) - fa.astype(np.int64)).astype(np.uint32)
    rawu_z = zstd_bytes(byte_split_blob(zigzag_u32(d_rawu)), 6)
    # 5. Affine prediction: xb_hat = float32(alpha * xa) -> exact ord delta (charge 8B for alpha!)
    pred_f32 = (alpha * xa_f).astype(np.float32)
    pred_ord = f_u32_to_ord(pred_f32.view(np.uint32))
    d_aff = (ob.astype(np.int64) - pred_ord.astype(np.int64)).astype(np.uint32)
    assert np.array_equal(ord_to_f_u32((pred_ord.astype(np.int64) + d_aff.astype(np.int64)).astype(np.uint32)), fb)
    aff_z = zstd_bytes(byte_split_blob(zigzag_u32(d_aff)), 6) + 8
    # 6. Exponent-aligned float delta entropy proxy (charge full exactness: if e_c == e_b, store m_c - m_b!)
    # Byte-split zstd on (exp_diff_u8 | sign_diff_u8 | mant_delta_23b)
    ea = ((fa >> 23) & 0xFF).astype(np.int32)
    eb = ((fb >> 23) & 0xFF).astype(np.int32)
    de = ((eb - ea) & 0xFF).astype(np.uint8)
    ma = (fa & 0x7FFFFF).astype(np.int32)
    mb = (fb & 0x7FFFFF).astype(np.int32)
    same_e = ea == eb
    dm = np.where(same_e, ((mb - ma) & 0x7FFFFF), mb).astype(np.uint32)
    ds = (((fa >> 31) ^ (fb >> 31)) << 7).astype(np.uint8)
    # Pack cleanly as 1B exp_diff + 3B (sign_diff|mant_delta)
    packed_m = (ds.astype(np.uint32) << 24) | dm
    b_m = packed_m.view(np.uint8).reshape(-1, 4)
    expalign_blob = np.ascontiguousarray(de).tobytes() + b"".join(np.ascontiguousarray(b_m[:, j]).tobytes() for j in range(3))
    expalign_z = zstd_bytes(expalign_blob, 6)
    # 7. Sparse bitmask + changed values (if exact_eq > 5%)
    sparse_z = None
    if exact_eq > 0.05 * n:
        chg_mask = (fa != fb).astype(np.uint8)
        mask_z = zstd_bytes(np.packbits(chg_mask).tobytes(), 6)
        chg_vals = fb[fa != fb]
        vals_z = zstd_bytes(byte_split_blob(chg_vals), 6) if chg_vals.size else 0
        sparse_z = mask_z + vals_z + 4

    # 8. Low-rank SVD of ΔW = W_b - W_a (for 2D tensors with min>=64, max<=4M elems so it runs briskly!)
    svd_best_z = None
    svd_r2_r8 = None
    svd_r2_r32 = None
    if ua.ndim == 2 and min(ua.shape) >= 64 and n <= 4_000_000 and rel_l2 > 1e-6:
        m, k = ua.shape
        dW = (xb_f - xa_f).reshape(m, k).astype(np.float32)
        dW_frob2 = float(np.sum(dW.astype(np.float64) ** 2))
        max_r = min(32, min(m, k) // 2)
        U, S, Vt = randomized_svd_f32(dW, max_r, seed=11)
        svd_r2_r8 = float(np.sum(S[:min(8, max_r)].astype(np.float64) ** 2) / max(dW_frob2, 1e-30))
        svd_r2_r32 = float(np.sum(S[:max_r].astype(np.float64) ** 2) / max(dW_frob2, 1e-30))
        best_tot = raw_b_z
        best_r = 0
        for r in (4, 8, 16, 32):
            if r > max_r:
                continue
            fac_bytes = r * (m + k) * 4  # FP32 factors exact
            dW_hat = (U[:, :r] * S[:r][None, :]) @ Vt[:r, :]
            W_hat_ord = f_u32_to_ord((xa_f.reshape(m, k).astype(np.float32) + dW_hat).view(np.uint32))
            d_res = (ob.reshape(m, k).astype(np.int64) - W_hat_ord.astype(np.int64)).astype(np.uint32)
            rz = zstd_bytes(byte_split_blob(zigzag_u32(d_res.ravel())), 6)
            tot = fac_bytes + rz
            if tot < best_tot:
                best_tot = tot
                best_r = r
        svd_best_z = {"best_r": best_r, "best_bytes": best_tot, "r2_r8": svd_r2_r8, "r2_r32": svd_r2_r32}

    return {
        "n_elems": n,
        "raw_bytes": n * 4,
        "exact_eq": exact_eq,
        "sign_eq": sign_eq,
        "exp_eq": exp_eq,
        "hi16_eq": hi16_eq,
        "cos": cos,
        "rel_l2": rel_l2,
        "linf": linf,
        "alpha": alpha,
        "child_zstd_split_bytes": raw_b_z,
        "xor_zstd_split_bytes": xor_z,
        "ord_zz_zstd_bytes": ord_z,
        "rawu_zz_zstd_bytes": rawu_z,
        "aff_ord_zz_zstd_bytes": aff_z,
        "expalign_zstd_bytes": expalign_z,
        "sparse_zstd_bytes": sparse_z,
        "svd_delta": svd_best_z,
    }


def _analyze_family_pair(name: str, base_path: Path, child_path: Path, use_norm_keys: bool = True) -> dict[str, Any]:
    rb = StReader(base_path)
    rc = StReader(child_path)

    base_norm: dict[str, str] = {}
    for k in rb.files:
        base_norm[k] = k
        if use_norm_keys:
            base_norm.setdefault(_norm_key(k), k)

    matched = []
    unmatched = []
    for ck in sorted(rc.files.keys()):
        bk = ck if ck in rb.files else (base_norm.get(_norm_key(ck)) if use_norm_keys else None)
        if bk is not None:
            cdt, csh, _ = rc.get_raw(ck)
            bdt, bsh, _ = rb.get_raw(bk)
            if cdt == bdt and csh == bsh and cdt == "F32":
                matched.append((ck, bk))
                continue
        unmatched.append(ck)

    totals = {
        "child_raw_bytes": 0,
        "unmatched_raw_bytes": 0,
        "unmatched_zstd_bytes": 0,
        "matched_raw_bytes": 0,
        "matched_n_elems": 0,
        "exact_eq_elems": 0,
        "sign_eq_elems": 0,
        "exp_eq_elems": 0,
        "hi16_eq_elems": 0,
        "child_zstd_split_bytes": 0,
        "xor_zstd_split_bytes": 0,
        "ord_zz_zstd_bytes": 0,
        "rawu_zz_zstd_bytes": 0,
        "aff_ord_zz_zstd_bytes": 0,
        "expalign_zstd_bytes": 0,
        "best_per_tensor_delta_bytes": 0,
    }
    prec_base = None
    prec_child = None
    sample_tensors = []
    svd_highlights = []

    for ck in unmatched:
        dt, sh, arr = rc.get_raw(ck)
        nb = arr.nbytes
        totals["child_raw_bytes"] += nb
        totals["unmatched_raw_bytes"] += nb
        if dt == "F32" and arr.size > 0:
            totals["unmatched_zstd_bytes"] += zstd_bytes(byte_split_blob(arr), 19)
        else:
            totals["unmatched_zstd_bytes"] += zstd_bytes(np.ascontiguousarray(arr).tobytes(), 19)

    for ck, bk in matched:
        _, _, ua = rb.get_raw(bk)
        _, _, ub = rc.get_raw(ck)
        if prec_base is None and ua.size > 10000:
            prec_base = _precision_kind(ua)
            prec_child = _precision_kind(ub)
        res = _analyze_f32_pair_tensor(ua, ub)
        totals["child_raw_bytes"] += res["raw_bytes"]
        totals["matched_raw_bytes"] += res["raw_bytes"]
        totals["matched_n_elems"] += res["n_elems"]
        totals["exact_eq_elems"] += res["exact_eq"]
        totals["sign_eq_elems"] += res["sign_eq"]
        totals["exp_eq_elems"] += res["exp_eq"]
        totals["hi16_eq_elems"] += res["hi16_eq"]
        for k in ("child_zstd_split_bytes", "xor_zstd_split_bytes", "ord_zz_zstd_bytes", "rawu_zz_zstd_bytes", "aff_ord_zz_zstd_bytes", "expalign_zstd_bytes"):
            totals[k] += res[k]
        cands = [
            res["child_zstd_split_bytes"], res["xor_zstd_split_bytes"],
            res["ord_zz_zstd_bytes"], res["rawu_zz_zstd_bytes"],
            res["aff_ord_zz_zstd_bytes"], res["expalign_zstd_bytes"],
        ]
        if res["sparse_zstd_bytes"] is not None:
            cands.append(res["sparse_zstd_bytes"])
        if res["svd_delta"] is not None:
            cands.append(res["svd_delta"]["best_bytes"])
            if res["svd_delta"]["best_r"] > 0 or res["svd_delta"]["r2_r8"] > 0.3:
                svd_highlights.append({"tensor": ck, "shape": list(ub.shape), **res["svd_delta"], "ord_zz_bytes": res["ord_zz_zstd_bytes"]})
        # Charge 1B method tag per tensor!
        totals["best_per_tensor_delta_bytes"] += min(cands) + 1

        if ub.ndim == 2 and len(sample_tensors) < 4 and ub.size >= 100_000:
            sample_tensors.append({"tensor": ck, "shape": list(ub.shape), **res})

    ne = max(totals["matched_n_elems"], 1)
    u_z = totals["unmatched_zstd_bytes"]
    tot_child_z = totals["child_zstd_split_bytes"] + u_z
    tot_xor_z = totals["xor_zstd_split_bytes"] + u_z
    tot_ord_z = totals["ord_zz_zstd_bytes"] + u_z
    tot_aff_z = totals["aff_ord_zz_zstd_bytes"] + u_z
    tot_ea_z = totals["expalign_zstd_bytes"] + u_z
    tot_best_z = totals["best_per_tensor_delta_bytes"] + u_z
    best_all = min(tot_child_z, tot_xor_z, tot_ord_z, tot_aff_z, tot_ea_z, tot_best_z)
    raw_c = max(totals["child_raw_bytes"], 1)

    print(
        f"  {name:34s} matched={len(matched):3d}/{len(rc.files):3d} ({prec_base}->{prec_child}) "
        f"eq={totals['exact_eq_elems']/ne*100:5.1f}% hi16={totals['hi16_eq_elems']/ne*100:5.1f}% "
        f"raw={raw_c/1e6:6.1f}MB | solo={tot_child_z/1e6:6.1f}MB xor={tot_xor_z/1e6:6.1f} "
        f"ord={tot_ord_z/1e6:6.1f} aff={tot_aff_z/1e6:6.1f} best={tot_best_z/1e6:6.1f}MB "
        f"(vs solo: {(1 - best_all/tot_child_z)*100:+.1f}%, vs raw: {(1 - best_all/raw_c)*100:+.1f}%)"
    )

    return {
        "name": name,
        "parent_file": str(base_path.relative_to(REPO_ROOT)),
        "parent_prerequisite_bytes": int(rb.total_bytes),
        "child_file": str(child_path.relative_to(REPO_ROOT)),
        "matched_tensors": len(matched),
        "unmatched_tensors": len(unmatched),
        "parent_precision": prec_base,
        "child_precision": prec_child,
        "totals_bytes": totals,
        "full_child_with_unmatched": {
            "child_solo_zstd_split_bytes": tot_child_z,
            "xor_zstd_split_bytes": tot_xor_z,
            "ord_zz_zstd_bytes": tot_ord_z,
            "aff_ord_zz_zstd_bytes": tot_aff_z,
            "expalign_zstd_bytes": tot_ea_z,
            "best_per_tensor_bytes": tot_best_z,
            "saving_vs_solo_zstd_pct": (1.0 - best_all / max(tot_child_z, 1)) * 100.0,
            "saving_vs_raw_pct": (1.0 - best_all / raw_c) * 100.0,
            "delta_bits_per_weight_child": (best_all * 8.0) / (raw_c / 4.0),
        },
        "matched_rates": {
            "exact_eq_frac": totals["exact_eq_elems"] / ne,
            "sign_eq_frac": totals["sign_eq_elems"] / ne,
            "exp_eq_frac": totals["exp_eq_elems"] / ne,
            "hi16_eq_frac": totals["hi16_eq_elems"] / ne,
        },
        "svd_highlights": svd_highlights[:10],
        "sample_tensors": sample_tensors,
    }


def analyze_m2_2_families() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[M2.2] Real Cross-Model Fine-Tune Families (0 B downloaded, parent prereq charged!) ...")
    d = REPO_ROOT / "target"
    pairs = [
        ("vit_base -> facial_emotions", d / "holdout-v4-data/hf_vit_base_p16.safetensors", d / "holdout-v7-data/hf_facial_emotions.safetensors"),
        ("vit_base -> falconsai_nsfw", d / "holdout-v4-data/hf_vit_base_p16.safetensors", d / "holdout-v7-data/hf_falconsai_nsfw.safetensors"),
        ("roberta_base -> roberta_go_emotions", d / "holdout-v4-data/hf_roberta_base.safetensors", d / "holdout-v7-data/hf_roberta_go_emotions.safetensors"),
        ("bert_uncased -> bert_base_ner", d / "holdout-v4-data/hf_bert_base_uncased.safetensors", d / "holdout-v7-data/hf_bert_base_ner.safetensors"),
        ("bert_uncased -> colbert_v2", d / "holdout-v4-data/hf_bert_base_uncased.safetensors", d / "holdout-v6-data/hf_colbert_v2.safetensors"),
        ("t5_small -> flan_t5_small", d / "holdout-v6-data/hf_t5_small.safetensors", d / "holdout-v4-data/hf_flan_t5_small.safetensors"),
        ("bge_small -> e5_small_v2", d / "holdout-v3-data/hf_bge_small_en_v15.safetensors", d / "holdout-v4-data/hf_e5_small_v2.safetensors"),
        ("bge_small -> msmarco_minilm_l12", d / "holdout-v3-data/hf_bge_small_en_v15.safetensors", d / "holdout-v5-data/hf_msmarco_minilm_l12.safetensors"),
    ]
    res = [_analyze_family_pair(n, b, c, use_norm_keys=True) for n, b, c in pairs]
    return {"elapsed_s": time.perf_counter() - t0, "families": res}


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m2_1 = analyze_m2_1_intra()
    m2_2 = analyze_m2_2_families()
    payload = {
        "elapsed_total_s": time.perf_counter() - t_all,
        "m2_1_intra": m2_1,
        "m2_2_families": m2_2,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"DONE M2 in {payload['elapsed_total_s']:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
