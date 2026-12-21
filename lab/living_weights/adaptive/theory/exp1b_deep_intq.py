"""Experiment 1b: Push Contract A INTq frontier (INT4/INT5/INT6 + exact storage entropy)
AND measure real N=3 multi-version delta storage bounds on local offline fine-tunes.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

THEORY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THEORY_DIR))

from exp1_adaptive_read import (  # noqa: E402
    PROMPTS_JSON,
    capture_hidden_states,
    compute_interval_bounds,
    f32_to_bf16_u16_rne,
    prune_contract_a,
    run_exact_l32_u16,
    u16_is_finite,
    u16_to_f32,
    upward_norm2,
)

METAL_DIR = Path(__file__).resolve().parents[2] / "metal"
sys.path.insert(0, str(METAL_DIR))
from living_llm import MODEL_SPECS, load_model_mlx  # noqa: E402
from qwen_block import load_safetensors_raw  # noqa: E402

OUT_JSON = THEORY_DIR / "exp1b_results.json"


def encode_int_sym(w_f64: np.ndarray, bits: int, group: int, scale_fmt: str = "bf16") -> tuple[np.ndarray, np.ndarray, float]:
    n, k = w_f64.shape
    assert k % group == 0
    qmax = (1 << (bits - 1)) - 1
    g = w_f64.reshape(n, k // group, group)
    amax = np.max(np.abs(g), axis=2, keepdims=True)
    if scale_fmt == "bf16":
        scale_raw = np.where(amax > 0.0, amax / float(qmax), 0.0)
        scale = u16_to_f32(f32_to_bf16_u16_rne(scale_raw.astype(np.float32))).astype(np.float64)
        scale_bpw = 16.0 / group
    else:  # e8m0 pow2 scale matching ceil(amax / qmax)
        need = np.where(amax > 0.0, amax / float(qmax), 1.0)
        exp = np.clip(np.ceil(np.log2(need)).astype(np.int32), -127, 127)
        scale = np.where(amax > 0.0, np.ldexp(1.0, exp), 0.0)
        scale_bpw = 8.0 / group
    inv = np.zeros_like(scale)
    np.divide(1.0, scale, out=inv, where=scale > 0.0)
    q = np.clip(np.rint(g * inv), -qmax, qmax).astype(np.int16)
    wh = (q.astype(np.float64) * scale).reshape(n, k)
    return wh, q.reshape(n, k), float(bits) + scale_bpw


def cond_entropy_bits(w_u16: np.ndarray, q_int: np.ndarray, bits: int, max_rows: int = 8192) -> float:
    """Empirical conditional entropy H(w_u16 | q_int) + H(q_int) check on a row slice (in b/w)."""
    step = max(1, w_u16.shape[0] // max_rows)
    ws = w_u16[::step].reshape(-1)
    qs = (q_int[::step].reshape(-1).astype(np.int32) + (1 << (bits - 1)))
    # Fast exact computation of H(w | q) via unique (q, w) counts!
    key = (qs.astype(np.uint32) << 16) | ws.astype(np.uint32)
    _, counts_qw = np.unique(key, return_counts=True)
    _, counts_q = np.unique(qs, return_counts=True)
    n = float(ws.size)
    pqw = counts_qw / n
    pq = counts_q / n
    h_qw = -float(np.sum(pqw * np.log2(pqw)))
    h_q = -float(np.sum(pq * np.log2(pq)))
    return h_qw - h_q  # exact H(W | Q)


def eval_int_frontier(model_key: str) -> dict:
    path, cfg = MODEL_SPECS[model_key]
    print(f"[exp1b] {model_key}: loading...", flush=True)
    model, orig_bytes = load_model_mlx(path, cfg)
    cap = capture_hidden_states(model_key, cfg, model)
    states = cap["states"]
    lm_w_mx = model.get("lm_head", model["embed"])
    mx.eval(lm_w_mx)
    w_u16 = np.array(lm_w_mx.view(mx.uint16), dtype=np.uint16)
    lm_u16_mx = mx.array(w_u16)
    mx.eval(lm_u16_mx)
    del model, lm_w_mx
    gc.collect()
    mx.clear_cache()

    V, K = w_u16.shape
    full_bytes = V * K * 2
    w64 = u16_to_f32(w_u16).astype(np.float64)
    w_n2 = upward_norm2(w64)

    # Exact L32 refs with FTZ-safe check
    refs = []
    X_all = np.stack([u16_to_f32(s["h_u16"]).astype(np.float64) for s in states], axis=1)
    X_n2 = upward_norm2(X_all, axis=0)
    for s in states:
        ru16 = run_exact_l32_u16(lm_u16_mx, mx.array(s["h_u16"]))
        rf = u16_to_f32(ru16)
        # Apply FTZ matching MLX GPU argmax
        rf_ftz = np.where(np.abs(rf) < 2.0**-126, 0.0, rf)
        refs.append({"label": s["label"], "category": s["category"], "top1": int(np.argmax(rf_ftz)), "ref_f32": rf_ftz})

    # Include INT4/INT5/INT6 across g32/g64 and bf16/e8m0 scales
    configs = [
        (4, 32, "e8m0"),
        (4, 32, "bf16"),
        (5, 32, "e8m0"),
        (5, 32, "bf16"),
        (5, 64, "bf16"),
        (6, 32, "e8m0"),
        (6, 64, "bf16"),
        (6, 32, "bf16"),
        (3, 32, "bf16"),
    ]
    out = {}
    for bits, grp, sfmt in configs:
        if K % grp != 0:
            continue
        name = f"INT{bits}_g{grp}_{sfmt}"
        print(f"  -> {model_key} / {name}", flush=True)
        wh, q_int, bpw = encode_int_sym(w64, bits, grp, sfmt)
        # Conditional entropy H(W | Q) for storage bound (total disk = bpw + H(W|Q))
        h_w_given_q = cond_entropy_bits(w_u16, q_int, bits)
        # Also marginal entropy H(Q)
        qs_sub = q_int[:: max(1, V // 8192)].reshape(-1)
        _, cq = np.unique(qs_sub, return_counts=True)
        pq = cq / float(qs_sub.size)
        h_q = -float(np.sum(pq * np.log2(pq)))

        r = w64 - wh
        rn2 = upward_norm2(r)
        Yhat = wh @ X_all
        # Compute naive exact REX-4 (~11.5 b/w) AND naive BF16 (16 b/w) AND disjoint conditional residual (h_w_given_q)
        easy_surv, hard_surv = [], []
        easy_naive16, hard_naive16 = [], []
        easy_disj, hard_disj = [], []
        easy_zero_ref = 0
        easy_tot = 0
        for si, st in enumerate(refs):
            l32, u32, lbu, ubu = compute_interval_bounds(Yhat[:, si], rn2 * X_n2[si], w_n2 * X_n2[si], K)
            # FTZ safety on BF16 bounds (matches MLX GPU argmax!)
            lf = np.where(np.abs(u16_to_f32(lbu)) < 2.0**-126, 0.0, u16_to_f32(lbu))
            uf = np.where(np.abs(u16_to_f32(ubu)) < 2.0**-126, 0.0, u16_to_f32(ubu))
            best_idx = int(np.argmax(lf))
            l_best = lf[best_idx]
            idx = np.arange(V)
            surv = (uf > l_best) | ((uf == l_best) & (idx <= best_idx))
            assert surv[st["top1"]], f"UNSOUND {name} {st['label']}"
            n_s = int(surv.sum())
            # If |S| == 1, 0 exact rows read!
            n_ref_rows = 0 if n_s == 1 else n_s
            coarse_b = V * K * bpw / 8.0
            meta_b = V * 4.0  # FP32 norm
            idx_b = n_ref_rows * 4.0
            r_naive16 = (coarse_b + meta_b + idx_b + n_ref_rows * K * 2.0) / full_bytes
            r_disj = (coarse_b + meta_b + idx_b + n_ref_rows * K * h_w_given_q / 8.0) / full_bytes
            if st["category"] == "easy":
                easy_surv.append(n_s / V)
                easy_naive16.append(r_naive16)
                easy_disj.append(r_disj)
                easy_tot += 1
                if n_s == 1:
                    easy_zero_ref += 1
            else:
                hard_surv.append(n_s / V)
                hard_naive16.append(r_naive16)
                hard_disj.append(r_disj)

        out[name] = {
            "coarse_bpw": bpw,
            "H_q": h_q,
            "H_W_given_Q": h_w_given_q,
            "est_joint_storage_bpw": bpw + h_w_given_q,
            "est_entropy_storage_bpw": h_q + (bpw - bits) + h_w_given_q,
            "easy_mean_surv_pct": float(np.mean(easy_surv) * 100.0),
            "easy_max_surv_pct": float(np.max(easy_surv) * 100.0),
            "easy_zero_ref_cases": f"{easy_zero_ref}/{easy_tot}",
            "hard_mean_surv_pct": float(np.mean(hard_surv) * 100.0),
            "hard_max_surv_pct": float(np.max(hard_surv) * 100.0),
            "easy_mean_naive16_ratio": float(np.mean(easy_naive16)),
            "hard_mean_naive16_ratio": float(np.mean(hard_naive16)),
            "easy_mean_disjoint_ratio": float(np.mean(easy_disj)),
            "hard_mean_disjoint_ratio": float(np.mean(hard_disj)),
            "easy_mean_eff_bpw_naive16": float(np.mean(easy_naive16) * 16.0),
            "hard_mean_eff_bpw_naive16": float(np.mean(hard_naive16) * 16.0),
        }
        del wh, q_int, r, Yhat
        gc.collect()
    del w64, w_u16, lm_u16_mx
    gc.collect()
    mx.clear_cache()
    return {"shape": [V, K], "lm_head_bytes": full_bytes, "configs": out}


def eval_multiversion_families() -> dict:
    """Quick exact sparsity / entropy check on REAL N=3 local fine-tune families (0 B downloaded!)."""
    repo = Path(__file__).resolve().parents[4]
    fams = {
        "vit_base_3ver": (
            repo / "target/holdout-v4-data/hf_vit_base_p16.safetensors",
            [
                ("facial_emotions", repo / "target/holdout-v7-data/hf_facial_emotions.safetensors"),
                ("falconsai_nsfw", repo / "target/holdout-v7-data/hf_falconsai_nsfw.safetensors"),
            ],
        ),
        "bert_base_3ver": (
            repo / "target/holdout-v4-data/hf_bert_base_uncased.safetensors",
            [
                ("colbert_v2", repo / "target/holdout-v6-data/hf_colbert_v2.safetensors"),
                ("bert_base_ner", repo / "target/holdout-v7-data/hf_bert_base_ner.safetensors"),
            ],
        ),
    }
    res = {}
    for fname, (base_p, children) in fams.items():
        import struct
        with base_p.open("rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hd = json.loads(f.read(hl))
            off = 8 + hl
            cand_keys = [k for k in hd if k != "__metadata__" and "layer.0." in k and "query.weight" in k and len(hd[k]["shape"]) == 2]
            k = cand_keys[0]
            info = hd[k]
            f.seek(off + info["data_offsets"][0])
            dt = np.float32 if info["dtype"] == "F32" else np.uint16
            base_arr = np.frombuffer(f.read(info["data_offsets"][1] - info["data_offsets"][0]), dtype=dt).copy()
        entry = {"tensor": k, "dtype": info["dtype"], "bytes_per_model": int(base_arr.nbytes), "children": {}}
        for cname, cp in children:
            with cp.open("rb") as f:
                hl2 = struct.unpack("<Q", f.read(8))[0]
                hd2 = json.loads(f.read(hl2))
                if k not in hd2 or hd2[k]["shape"] != info["shape"]:
                    entry["children"][cname] = {"matched": False}
                    continue
                off2 = 8 + hl2
                f.seek(off2 + hd2[k]["data_offsets"][0])
                dt2 = np.float32 if hd2[k]["dtype"] == "F32" else np.uint16
                c_arr = np.frombuffer(f.read(hd2[k]["data_offsets"][1] - hd2[k]["data_offsets"][0]), dtype=dt2).copy()
            exact_eq = float(np.mean(base_arr.view(np.uint32) == c_arr.view(np.uint32))) if dt == np.float32 else float(np.mean(base_arr == c_arr))
            diff = (c_arr.astype(np.float64) - base_arr.astype(np.float64))
            rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(base_arr.astype(np.float64)), 1e-12))
            entry["children"][cname] = {
                "matched": True,
                "exact_element_eq_frac": exact_eq,
                "delta_rel_l2": rel_l2,
                "abs_delta_median": float(np.median(np.abs(diff))),
            }
        res[fname] = entry
    return res


def main() -> None:
    t0 = time.perf_counter()
    res = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": {},
    }
    for mk in ("qwen", "smollm17b", "qwen7b"):
        res["models"][mk] = eval_int_frontier(mk)
    res["multiversion_families"] = eval_multiversion_families()
    res["runtime_seconds"] = time.perf_counter() - t0
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"[exp1b] Done in {res['runtime_seconds']:.1f}s -> {OUT_JSON}")
    for mk, md in res["models"].items():
        print(f"\n=== {mk} {md['shape']} ===")
        print(f"{'Format':20s} {'c_bpw':>6s} {'H(W|Q)':>7s} {'Disk':>6s} {'E_surv%':>8s} {'H_surv%':>8s} {'E_b/w16':>8s} {'H_b/w16':>8s} {'0ref':>5s}")
        for fn, fd in sorted(md["configs"].items(), key=lambda kv: kv[1]["hard_mean_naive16_ratio"]):
            print(
                f"{fn:20s} {fd['coarse_bpw']:6.2f} {fd['H_W_given_Q']:7.3f} {fd['est_joint_storage_bpw']:6.2f} "
                f"{fd['easy_mean_surv_pct']:7.3f}% {fd['hard_mean_surv_pct']:7.3f}% "
                f"{fd['easy_mean_eff_bpw_naive16']:8.2f} {fd['hard_mean_eff_bpw_naive16']:8.2f} {fd['easy_zero_ref_cases']:>5s}"
            )
    print("\n=== Real N=3 Fine-Tune Families ===")
    print(json.dumps(res["multiversion_families"], indent=2))


if __name__ == "__main__":
    main()
