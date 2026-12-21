#!/usr/bin/env python3
"""Track E: Real BF16 fine-tuning checkpoint sequence + exact tensor-aware delta compression.

Uses a REAL 6-layer BF16 subset of local Qwen2.5-0.5B (`layers 0..6` + `model.norm.weight`,
89.47M trainable params = 178.95 MB BF16 weights + 715.80 MB FP32 AdamW m/v = 894.75 MB/ckpt)
with frozen slices of real `model.embed_tokens.weight`. ZERO downloads (`HF_HUB_OFFLINE=1`).
Saves complete resumable state (BF16 weights + FP32 AdamW m + FP32 AdamW v + I64 step + U8 RNG).
Tests:
  - Raw / PLW Dense / Zstd-3 snapshots
  - PLW Delta (auto, xor, int, lane) across consecutive optimizer steps
  - Mid-write crash truncation -> atomic recovery to last durable checkpoint
  - Verified bit-identical resume (weights, m, v, step, RNG, loss trajectory) vs uninterrupted run
"""
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import mlx.core as mx
import mlx.nn as nn
import numpy as np

REPO = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
QWEN_PATH = REPO / "target/holdout-v4-data/hf_qwen25_05b.safetensors"
PLW_CLI = REPO / "target/lw-rust/release/plw-cli"
OUT_JSON = REPO / "lab/living_weights/rust_stream/track_e_results.json"

N_LAYERS = 6
D_MODEL = 896
N_HEADS = 14
N_KV_HEADS = 2
HEAD_DIM = 64
RMS_EPS = 1e-6
ROPE_BASE = 1_000_000.0
SEQ_LEN = 32
BATCH = 2
LR = 1e-4
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
WEIGHT_DECAY = 0.01
TOTAL_STEPS = 6
CRASH_AFTER_STEP = 3  # 0..3 durable, simulate crash while writing step 4, recover to 3, resume 4..6


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_json(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"cmd failed ({p.returncode}): {cmd}\nstderr: {p.stderr}\nstdout: {p.stdout}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def rms_norm(x, w):
    return mx.fast.rms_norm(x, w, RMS_EPS)


def qwen6_forward(params, x_in):
    h = x_in
    b, t, _ = h.shape
    mask = nn.MultiHeadAttention.create_additive_causal_mask(t).astype(h.dtype)
    for i in range(N_LAYERS):
        p = f"model.layers.{i}"
        xn = rms_norm(h, params[f"{p}.input_layernorm.weight"])
        q = xn @ params[f"{p}.self_attn.q_proj.weight"].T + params[f"{p}.self_attn.q_proj.bias"]
        k = xn @ params[f"{p}.self_attn.k_proj.weight"].T + params[f"{p}.self_attn.k_proj.bias"]
        v = xn @ params[f"{p}.self_attn.v_proj.weight"].T + params[f"{p}.self_attn.v_proj.bias"]
        q = q.reshape(b, t, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, HEAD_DIM, traditional=False, base=ROPE_BASE, scale=1.0, offset=0)
        k = mx.fast.rope(k, HEAD_DIM, traditional=False, base=ROPE_BASE, scale=1.0, offset=0)
        scale = HEAD_DIM ** -0.5
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, t, D_MODEL)
        h = h + (out @ params[f"{p}.self_attn.o_proj.weight"].T)

        hn = rms_norm(h, params[f"{p}.post_attention_layernorm.weight"])
        gate = hn @ params[f"{p}.mlp.gate_proj.weight"].T
        up = hn @ params[f"{p}.mlp.up_proj.weight"].T
        mlp = (nn.silu(gate) * up) @ params[f"{p}.mlp.down_proj.weight"].T
        h = h + mlp
    return rms_norm(h, params["model.norm.weight"])


def load_initial_subset():
    all_w = mx.load(str(QWEN_PATH))
    params = {}
    for k in sorted(all_w.keys()):
        if k == "model.norm.weight" or any(k.startswith(f"model.layers.{i}.") for i in range(N_LAYERS)):
            params[k] = all_w[k]
    embed_slice = all_w["model.embed_tokens.weight"][:2048]
    mx.eval(params, embed_slice)
    return params, embed_slice


def pack_checkpoint_safetensors(path: Path, params, m_opt, v_opt, step: int, rng_state: np.ndarray):
    # Preserve exact BF16 bits via uint16? safetensors MLX supports bfloat16 natively!
    tensors = {}
    for k in sorted(params.keys()):
        tensors[k] = params[k]
    for k in sorted(m_opt.keys()):
        tensors[f"opt.m.{k}"] = m_opt[k]
    for k in sorted(v_opt.keys()):
        tensors[f"opt.v.{k}"] = v_opt[k]
    tensors["opt.step"] = mx.array([step], dtype=mx.int64)
    tensors["opt.rng_state"] = mx.array(rng_state, dtype=mx.uint8)
    mx.eval(tensors)
    tmp = path.parent / f".{path.stem}.tmp.safetensors"
    mx.save_safetensors(str(tmp), tensors, metadata={"format": "qwen25_6layer_bf16_adamw", "step": str(step)})
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def unpack_checkpoint_safetensors(path: Path):
    raw = mx.load(str(path))
    params, m_opt, v_opt = {}, {}, {}
    for k, arr in raw.items():
        if k.startswith("opt.m."):
            m_opt[k[6:]] = arr
        elif k.startswith("opt.v."):
            v_opt[k[6:]] = arr
        elif k in ("opt.step", "opt.rng_state"):
            continue
        else:
            params[k] = arr
    step = int(raw["opt.step"].item())
    rng_state = np.array(raw["opt.rng_state"], dtype=np.uint8)
    mx.eval(params, m_opt, v_opt)
    return params, m_opt, v_opt, step, rng_state


def adamw_step(params, grads, m_opt, v_opt, step: int):
    bc1 = 1.0 - (BETA1 ** step)
    bc2 = 1.0 - (BETA2 ** step)
    new_p, new_m, new_v = {}, {}, {}
    for k in params.keys():
        g = grads[k].astype(mx.float32)
        w = params[k].astype(mx.float32)
        m = BETA1 * m_opt[k] + (1.0 - BETA1) * g
        v = BETA2 * v_opt[k] + (1.0 - BETA2) * (g * g)
        m_hat = m / bc1
        v_hat = v / bc2
        w_upd = w * (1.0 - LR * WEIGHT_DECAY) - LR * m_hat / (mx.sqrt(v_hat) + EPS)
        new_p[k] = w_upd.astype(mx.bfloat16)
        new_m[k] = m
        new_v[k] = v
    mx.eval(new_p, new_m, new_v)
    return new_p, new_m, new_v


def make_batch(rng: np.random.Generator, embed_slice):
    toks = rng.integers(0, 2048, size=(BATCH, SEQ_LEN + 1), dtype=np.int32)
    x_ids = mx.array(toks[:, :-1])
    y_ids = mx.array(toks[:, 1:])
    x_emb = embed_slice[x_ids]
    y_emb = embed_slice[y_ids]
    mx.eval(x_emb, y_emb)
    return x_emb, y_emb


def rng_bytes(rng: np.random.Generator) -> np.ndarray:
    st = rng.bit_generator.state
    raw = int(st["state"]["state"]).to_bytes(16, "little") + int(st["state"]["inc"]).to_bytes(16, "little")
    return np.frombuffer(raw, dtype=np.uint8).copy()


def rng_from_bytes(b: np.ndarray) -> np.random.Generator:
    raw = bytes(b.tolist())
    assert len(raw) == 32
    rng = np.random.default_rng(0)
    st = rng.bit_generator.state
    st["state"]["state"] = int.from_bytes(raw[:16], "little")
    st["state"]["inc"] = int.from_bytes(raw[16:32], "little")
    rng.bit_generator.state = st
    return rng


def main():
    assert PLW_CLI.exists()
    params0, embed_slice = load_initial_subset()
    m0 = {k: mx.zeros(v.shape, dtype=mx.float32) for k, v in params0.items()}
    v0 = {k: mx.zeros(v.shape, dtype=mx.float32) for k, v in params0.items()}
    mx.eval(m0, v0)

    def loss_fn(p, x_emb, y_emb):
        out = qwen6_forward(p, x_emb)
        diff = out.astype(mx.float32) - y_emb.astype(mx.float32)
        return mx.mean(diff * diff)

    vg = mx.value_and_grad(loss_fn)

    report = {
        "model_desc": "Real 6-layer BF16 subset of Qwen2.5-0.5B (layers 0..5 + model.norm.weight, 89.47M trainable params; frozen embed slice [2048,896])",
        "optimizer": "Explicit FP32 AdamW (m, v stored in exact F32; weights stored in exact BF16; I64 step + U8 RNG state)",
        "steps": TOTAL_STEPS,
        "loadavg_before": list(os.getloadavg()),
        "raw_losses": [],
        "resumed_losses": [],
        "per_step": [],
        "delta_modes_step2_vs_step1": {},
        "crash_recovery": {},
        "chain_accounting": {},
    }

    with tempfile.TemporaryDirectory(prefix="plw_track_e_") as td:
        d = Path(td)
        ckpt_paths = []
        raw_shas = []

        # 1. Uninterrupted reference run (saving complete raw checkpoint at steps 0..6).
        rng = np.random.default_rng(20261221)
        p, m, v = params0, m0, v0
        ckpt0 = d / "ckpt_0.safetensors"
        t0 = time.perf_counter()
        pack_checkpoint_safetensors(ckpt0, p, m, v, 0, rng_bytes(rng))
        save0_s = time.perf_counter() - t0
        ckpt_paths.append(ckpt0)
        raw_shas.append(sha256_file(ckpt0))
        ckpt_bytes = ckpt0.stat().st_size
        print(f"step 0 saved: {ckpt_bytes/1e6:.2f} MB in {save0_s:.3f}s")

        # Separate byte breakdown (weights vs m vs v).
        w_bytes = sum(arr.nbytes for arr in p.values())
        m_bytes = sum(arr.nbytes for arr in m.values())
        v_bytes = sum(arr.nbytes for arr in v.values())
        report["component_bytes"] = {
            "weights_bf16_bytes": w_bytes,
            "adamw_m_f32_bytes": m_bytes,
            "adamw_v_f32_bytes": v_bytes,
            "total_safetensors_bytes": ckpt_bytes,
        }

        for step in range(1, TOTAL_STEPS + 1):
            x_emb, y_emb = make_batch(rng, embed_slice)
            loss, grads = vg(p, x_emb, y_emb)
            mx.eval(loss, grads)
            loss_val = float(loss.item())
            p, m, v = adamw_step(p, grads, m, v, step)
            report["raw_losses"].append(loss_val)

            cp = d / f"ckpt_{step}.safetensors"
            ts = time.perf_counter()
            pack_checkpoint_safetensors(cp, p, m, v, step, rng_bytes(rng))
            save_s = time.perf_counter() - ts
            ckpt_paths.append(cp)
            raw_shas.append(sha256_file(cp))
            print(f"step {step}: loss={loss_val:.6f}  raw_save={save_s:.3f}s")

        # 2. Compress step 0 independently (PLW Dense + Zstd-3).
        base_plw = d / "ckpt_0.dense.plw"
        base_enc = run_json([str(PLW_CLI), "encode", str(ckpt_paths[0]), str(base_plw), "dense"])
        base_zst = d / "ckpt_0.zst3"
        tz = time.perf_counter()
        subprocess.run(["zstd", "-3", "-T1", "-q", "-f", str(ckpt_paths[0]), "-o", str(base_zst)], check=True)
        base_zst_s = time.perf_counter() - tz
        base_zst_bytes = base_zst.stat().st_size

        # 3. Compare delta modes on step 2 vs step 1 (real non-zero m & v -> non-zero m & v!).
        for mode in ("auto", "xor", "int", "lane"):
            dp = d / f"d12_{mode}.plw"
            dres = run_json([str(PLW_CLI), "delta", str(ckpt_paths[2]), str(ckpt_paths[1]), str(dp), mode, f"step=2,parent=1"])
            # Verify exact restore.
            out_st = d / f"r12_{mode}.safetensors"
            dr = run_json([str(PLW_CLI), "delta-restore", str(dp), str(ckpt_paths[1]), str(out_st)])
            assert sha256_file(out_st) == raw_shas[2], f"delta {mode} restore SHA-256 mismatch!"
            out_st.unlink()
            dp.unlink()
            dres["restore"] = dr
            dres["sha256_exact"] = True
            report["delta_modes_step2_vs_step1"][mode] = dres
            print(f"  delta(2|1) {mode:4s}: {dres['archive_bytes']/1e6:7.2f} MB ({dres['ratio']:.4f})  enc={dres['mb_s']:.1f} MB/s  rss={dres['peak_rss_mib']:.2f} MiB")

        # 4. Full chain step 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 (PLW Auto Delta vs independent Dense & Zstd-3!).
        delta_chain_files = []
        total_delta_bytes = 0
        total_dense_bytes = base_enc["archive_bytes"]
        total_zst_bytes = base_zst_bytes
        for step in range(1, TOTAL_STEPS + 1):
            dp = d / f"delta_{step-1}_to_{step}.plw"
            dres = run_json([str(PLW_CLI), "delta", str(ckpt_paths[step]), str(ckpt_paths[step - 1]), str(dp), "auto", f"step={step}"])
            delta_chain_files.append(dp)
            total_delta_bytes += dres["archive_bytes"]

            sp = d / f"ckpt_{step}.dense.plw"
            senc = run_json([str(PLW_CLI), "encode", str(ckpt_paths[step]), str(sp), "dense"])
            total_dense_bytes += senc["archive_bytes"]
            sp.unlink()

            zp = d / f"ckpt_{step}.zst3"
            tz = time.perf_counter()
            subprocess.run(["zstd", "-3", "-T1", "-q", "-f", str(ckpt_paths[step]), "-o", str(zp)], check=True)
            zs = time.perf_counter() - tz
            zbytes = zp.stat().st_size
            total_zst_bytes += zbytes
            zp.unlink()

            # Compute breakdown of BF16 weights vs FP32 m/v entropy on step 2 (optional per-step summary).
            step_entry = {
                "step": step,
                "loss": report["raw_losses"][step - 1],
                "raw_bytes": ckpt_bytes,
                "independent_plw_dense_bytes": senc["archive_bytes"],
                "independent_zstd3_bytes": zbytes,
                "zstd3_enc_secs": round(zs, 4),
                "delta_auto_bytes": dres["archive_bytes"],
                "delta_auto_ratio_vs_raw": round(dres["archive_bytes"] / ckpt_bytes, 6),
                "delta_auto_enc_secs": dres["secs"],
                "delta_auto_rss_mib": dres["peak_rss_mib"],
                "delta_codec_counts": dres["codec_counts"],
                "delta_codec_stored": dres["codec_stored"],
            }
            # Also report cold full transfer cost to step k (always charging required parent step 0 + chain 1..k!).
            step_entry["cold_bytes_if_delta_from_step0"] = base_enc["archive_bytes"] + total_delta_bytes
            step_entry["cold_bytes_if_independent_dense"] = senc["archive_bytes"]
            report["per_step"].append(step_entry)
            print(
                f"  chain step {step}: delta={dres['archive_bytes']/1e6:6.2f} MB ({dres['ratio']:.4f})  "
                f"ind_dense={senc['archive_bytes']/1e6:6.2f} MB  zstd3={zbytes/1e6:6.2f} MB"
            )

        # 5. Crash-interrupted save simulation on step 4 (writing delta_3_to_4.plw.tmp), atomic recovery to step 3!
        good_d4 = delta_chain_files[CRASH_AFTER_STEP]
        good_d4_bytes = good_d4.read_bytes()
        trunc_results = []
        for frac_label, cut in [("35pct", int(len(good_d4_bytes) * 0.35)),
                                ("70pct", int(len(good_d4_bytes) * 0.70)),
                                ("minus_16B", len(good_d4_bytes) - 16)]:
            bad_tmp = d / f"crash_{frac_label}.plw.tmp"
            bad_tmp.write_bytes(good_d4_bytes[:cut])
            proc = subprocess.run([str(PLW_CLI), "delta-restore", str(bad_tmp), str(ckpt_paths[CRASH_AFTER_STEP]),
                                   str(d / "should_not_exist.safetensors")], capture_output=True, text=True)
            assert proc.returncode != 0, f"truncated delta {frac_label} unexpectedly succeeded!"
            trunc_results.append({"cut_label": frac_label, "cut_bytes": cut, "rejected": True, "stderr": proc.stderr.strip()})
            bad_tmp.unlink()

        # Reconstruct step 3 from base_plw + delta chain (0 -> 1 -> 2 -> 3) in bounded RAM!
        tr0 = time.perf_counter()
        cur_rec = d / "rec_0.safetensors"
        run_json([str(PLW_CLI), "restore", str(base_plw), str(cur_rec)])
        assert sha256_file(cur_rec) == raw_shas[0]
        for s in range(1, CRASH_AFTER_STEP + 1):
            nxt = d / f"rec_{s}.safetensors"
            run_json([str(PLW_CLI), "delta-restore", str(delta_chain_files[s - 1]), str(cur_rec), str(nxt)])
            assert sha256_file(nxt) == raw_shas[s], f"chain replay SHA-256 mismatch at step {s}!"
            cur_rec.unlink()
            cur_rec = nxt
        replay_s = time.perf_counter() - tr0

        # Resume training from reconstructed step 3 for steps 4..6!
        rp, rm, rv, rstep, rrng_b = unpack_checkpoint_safetensors(cur_rec)
        assert rstep == CRASH_AFTER_STEP
        rrng = rng_from_bytes(rrng_b)
        for step in range(CRASH_AFTER_STEP + 1, TOTAL_STEPS + 1):
            x_emb, y_emb = make_batch(rrng, embed_slice)
            loss, grads = vg(rp, x_emb, y_emb)
            mx.eval(loss, grads)
            report["resumed_losses"].append(float(loss.item()))
            rp, rm, rv = adamw_step(rp, grads, rm, rv, step)

        resumed_cp = d / "resumed_6.safetensors"
        pack_checkpoint_safetensors(resumed_cp, rp, rm, rv, TOTAL_STEPS, rng_bytes(rrng))
        resumed_sha = sha256_file(resumed_cp)
        ref_sha = raw_shas[TOTAL_STEPS]
        bit_exact_resume = (resumed_sha == ref_sha) and (report["resumed_losses"] == report["raw_losses"][CRASH_AFTER_STEP:])
        assert bit_exact_resume, f"resume mismatch! {resumed_sha} vs {ref_sha}, losses {report['resumed_losses']} vs {report['raw_losses'][CRASH_AFTER_STEP:]}"

        report["crash_recovery"] = {
            "crash_during_step": CRASH_AFTER_STEP + 1,
            "recovered_to_step": CRASH_AFTER_STEP,
            "truncations_rejected": trunc_results,
            "chain_replay_0_to_3_secs": round(replay_s, 4),
            "resumed_steps": list(range(CRASH_AFTER_STEP + 1, TOTAL_STEPS + 1)),
            "ref_step6_sha256": ref_sha,
            "resumed_step6_sha256": resumed_sha,
            "bit_identical_weights_m_v_rng_losses": bit_exact_resume,
        }
        report["chain_accounting"] = {
            "num_checkpoints_0_to_6": TOTAL_STEPS + 1,
            "total_raw_bytes": ckpt_bytes * (TOTAL_STEPS + 1),
            "total_independent_plw_dense_bytes": total_dense_bytes,
            "total_independent_zstd3_bytes": total_zst_bytes,
            "total_delta_chain_bytes_incl_base0": base_enc["archive_bytes"] + total_delta_bytes,
            "base0_plw_dense_bytes": base_enc["archive_bytes"],
            "base0_zstd3_bytes": base_zst_bytes,
            "base0_zstd3_enc_secs": round(base_zst_s, 4),
            "delta_chain_only_bytes": total_delta_bytes,
            "chain_ratio_vs_raw": round((base_enc["archive_bytes"] + total_delta_bytes) / (ckpt_bytes * (TOTAL_STEPS + 1)), 6),
            "chain_ratio_vs_ind_dense": round((base_enc["archive_bytes"] + total_delta_bytes) / total_dense_bytes, 6),
            "chain_ratio_vs_ind_zstd3": round((base_enc["archive_bytes"] + total_delta_bytes) / total_zst_bytes, 6),
        }

    report["loadavg_after"] = list(os.getloadavg())
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Track E COMPLETE! Bit-identical crash recovery & resume verified. Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
