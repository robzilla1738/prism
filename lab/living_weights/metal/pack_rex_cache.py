"""One-time offline packer: raw BF16 .safetensors -> pre-encoded REX-4 / REX-3 exec-tile .safetensors.

Separates offline encoding from inference loading so the inference process calls `mx.load()` directly
with ZERO NumPy intermediates (eliminates the 3.61 GB Malloc Large host retention caught by @verifier #26).
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np

from rex_core import encode_rex3, encode_rex4

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = Path(__file__).resolve().parent / "cache"
MODELS = {
    "qwen": REPO_ROOT / "target/holdout-v4-data/hf_qwen25_05b.safetensors",
    "smollm": REPO_ROOT / "target/holdout-v3-data/hf_smollm2_135m.safetensors",
}


def pack_model(model_key: str, codec: str) -> Path:
    src = MODELS[model_key]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = CACHE_DIR / f"{model_key}_{codec}.safetensors"
    encoder = (lambda a: encode_rex4(a, prefer_512=False)) if codec == "rex4" else encode_rex3

    tensors: dict[str, mx.array] = {}
    meta: dict[str, dict] = {}
    orig_total = 0
    res_total = 0
    with src.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_offset = 8 + header_len
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            f.seek(data_offset + start)
            arr_np = np.frombuffer(f.read(end - start), dtype=np.uint16).reshape(info["shape"]).copy()
            orig_total += arr_np.nbytes
            if arr_np.ndim == 2:
                # Keep embed_tokens as REX-4 so zero-copy rex4_embed works in rex3 mode too
                if codec == "rex3" and name == "model.embed_tokens.weight":
                    mat = encode_rex4(arr_np, prefer_512=False)
                else:
                    mat = encoder(arr_np)
                mx.eval(*mat.arrays.values())
                res_total += mat.resident_bytes
                for ak, av in mat.arrays.items():
                    tensors[f"{name}__{ak}"] = av
                meta[name] = {
                    "kind": "rex",
                    "mode": mat.mode,
                    "n": mat.n,
                    "k": mat.k,
                    "base_exp": mat.base_exp,
                    "resident_bytes": mat.resident_bytes,
                    "orig_bytes": mat.orig_bytes,
                    "esc_count": mat.esc_count,
                    "keys": list(mat.arrays.keys()),
                }
            else:
                arr = mx.array(arr_np).view(mx.bfloat16)
                mx.eval(arr)
                res_total += arr_np.nbytes
                tensors[name] = arr
                meta[name] = {"kind": "raw_1d", "bytes": arr_np.nbytes}

    mx.save_safetensors(
        str(dst),
        tensors,
        metadata={
            "prism_exec_format": "rex_ilv_v1",
            "model": model_key,
            "codec": codec,
            "orig_bytes": str(orig_total),
            "resident_bytes": str(res_total),
            "manifest": json.dumps(meta),
        },
    )
    file_size = dst.stat().st_size
    print(
        f"Packed {model_key}/{codec} -> {dst.name}: "
        f"orig={orig_total/1e6:.2f} MB  resident={res_total/1e6:.2f} MB  file={file_size/1e6:.2f} MB "
        f"({res_total*16/orig_total:.2f} b/w, -{(1-res_total/orig_total)*100:.2f}%)"
    )
    return dst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen", "smollm", "all"], default="all")
    parser.add_argument("--codec", choices=["rex4", "rex3", "all"], default="all")
    args = parser.parse_args()
    models = ["qwen", "smollm"] if args.model == "all" else [args.model]
    codecs = ["rex4", "rex3"] if args.codec == "all" else [args.codec]
    for m in models:
        for c in codecs:
            if m == "smollm" and c == "rex3":
                continue  # SmolLM2 K=576 % 128 != 0
            pack_model(m, c)


if __name__ == "__main__":
    main()
