"""Offline per-shard streaming packer for PRISM-SPEC (`mxfp4-e1m7` and `bs8`).

Saves pre-encoded packed arrays into standard `.safetensors` shards so fresh-process
inference loads straight into Metal unified memory via `mx.load()` with ZERO NumPy
encode buffers and ZERO Malloc retention.

Usage:
  HF_HUB_OFFLINE=1 .venv-lw/bin/python lab/living_weights/prism_spec/pack_spec_cache.py
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

THIS_DIR = Path(__file__).resolve().parent
METAL_DIR = THIS_DIR.parents[0] / "metal"
for p in (str(THIS_DIR), str(METAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bs_metal import MODE_BS8, MODE_RAW as BS_RAW, encode_bs_mlx
from living_llm import MODEL_SPECS
from mxfp4_e1m7 import MODE_RAW as E1_RAW, encode_mxfp4_e1m7

REPO_ROOT = THIS_DIR.parents[2]
CACHE_TARGETS = {
    ("smollm17b", "mxfp4-e1m7"): REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-spec-e1m7",
    ("smollm17b", "bs8"): REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-spec-bs8",
    ("qwen7b", "mxfp4-e1m7"): REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-spec-e1m7",
    ("qwen7b", "bs8"): REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-spec-bs8",
}


def pack_one(model_key: str, arm: str, out_dir: Path) -> dict:
    src_path, _ = MODEL_SPECS[model_key]
    src_files = sorted(src_path.glob("*.safetensors")) if src_path.is_dir() else [src_path]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    orig_total = 0
    res_total = 0
    shard_names = []

    for si, fp in enumerate(src_files):
        raw = mx.load(str(fp))
        arrays: dict[str, mx.array] = {}
        manifest: dict[str, dict] = {}
        s_orig = 0
        s_res = 0
        for name, arr in raw.items():
            s_orig += arr.nbytes
            if arr.ndim == 2:
                if arm == "mxfp4-e1m7":
                    mat = encode_mxfp4_e1m7(arr)
                    if mat.mode == E1_RAW:
                        arrays[name] = mat.arrays["raw"]
                        manifest[name] = {"kind": "raw", "mode": E1_RAW, "n": mat.n, "k": mat.k, "orig_bytes": mat.orig_bytes, "resident_bytes": mat.resident_bytes}
                    else:
                        keys = list(mat.arrays.keys())
                        for ak, av in mat.arrays.items():
                            # safetensors supports uint8/uint16/uint32 cleanly; view float8/uint8 explicitly.
                            arrays[f"{name}__{ak}"] = av.view(mx.uint8) if ak == "s1_s" else av
                        manifest[name] = {"kind": "e1m7", "mode": mat.mode, "n": mat.n, "k": mat.k, "keys": keys, "orig_bytes": mat.orig_bytes, "resident_bytes": mat.resident_bytes}
                    s_res += mat.resident_bytes
                else:
                    mat = encode_bs_mlx(arr, MODE_BS8)
                    if mat.mode == BS_RAW:
                        arrays[name] = mat.raw_bf16
                        manifest[name] = {"kind": "raw", "mode": BS_RAW, "n": mat.n, "k": mat.k, "orig_bytes": mat.orig_bytes, "resident_bytes": mat.resident_bytes}
                    else:
                        arrays[f"{name}__s1"] = mat.s1
                        arrays[f"{name}__s2"] = mat.s2
                        arrays[f"{name}__esc_off"] = mat.esc_off
                        arrays[f"{name}__esc_items"] = mat.esc_items
                        manifest[name] = {"kind": "bs8", "mode": mat.mode, "n": mat.n, "k": mat.k, "base_exp": mat.base_exp, "orig_bytes": mat.orig_bytes, "resident_bytes": mat.resident_bytes}
                    s_res += mat.resident_bytes
            else:
                mx.eval(arr)
                arrays[name] = arr
                manifest[name] = {"kind": "tensor", "orig_bytes": arr.nbytes, "resident_bytes": arr.nbytes}
                s_res += arr.nbytes
            del arr

        sname = fp.name if src_path.is_dir() else "model.safetensors"
        out_fp = out_dir / sname
        meta = {
            "arm": arm,
            "model": model_key,
            "orig_bytes": str(s_orig),
            "resident_bytes": str(s_res),
            "manifest": json.dumps(manifest),
        }
        mx.save_safetensors(str(out_fp), arrays, metadata=meta)
        shard_names.append(sname)
        orig_total += s_orig
        res_total += s_res
        del raw, arrays
        gc.collect()
        mx.clear_cache()

    elapsed = time.perf_counter() - t0
    bpw = (res_total * 8.0) / (orig_total / 2.0)
    disk_bytes = sum((out_dir / sn).stat().st_size for sn in shard_names)
    summary = {
        "model": model_key,
        "arm": arm,
        "out_dir": str(out_dir),
        "shards": shard_names,
        "orig_bytes": orig_total,
        "resident_bytes": res_total,
        "disk_bytes": disk_bytes,
        "bpw": round(bpw, 4),
        "saved_pct": round(100.0 * (1.0 - res_total / orig_total), 3),
        "elapsed_s": round(elapsed, 2),
    }
    (out_dir / "spec_manifest.json").write_text(json.dumps(summary, indent=2))
    print(f"[PACK] {model_key:10s} {arm:10s}: {disk_bytes/1e9:.3f} GB disk | {res_total/1e9:.3f}/{orig_total/1e9:.3f} GB ({bpw:.3f} b/w, {-summary['saved_pct']:+.2f}%) in {elapsed:.1f}s")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="smollm17b,qwen7b")
    ap.add_argument("--arms", default="mxfp4-e1m7,bs8")
    args = ap.parse_args()
    out = []
    for mk in args.models.split(","):
        for arm in args.arms.split(","):
            out.append(pack_one(mk, arm, CACHE_TARGETS[(mk, arm)]))
    print(f"Packed {len(out)} cache dirs.")


if __name__ == "__main__":
    main()
