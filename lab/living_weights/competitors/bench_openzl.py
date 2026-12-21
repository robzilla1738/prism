#!/usr/bin/env python3
"""Standalone OpenZL 0.3.0 official float-deconstruct benchmark (8 MiB frames, fresh CCtx per frame)."""
from __future__ import annotations

import json
import os
import struct
import time
from pathlib import Path
from statistics import median
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import openzl.ext as oze
import zstandard as zstd

TARGET = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target")
OUT_DIR = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/competitors")
DTYPE_BYTES = {"F32": 4, "BF16": 2, "F16": 2, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "U8": 1, "BOOL": 1}
NP_DT = {"BF16": np.uint16, "F16": np.uint16, "F32": np.uint32}
MAX_OZ_BYTES = 8 * 1024 * 1024

FILES = [
    ("holdout-v4-data", "hf_qwen25_05b.safetensors", "BF16", ["exp_fse_raw_sign", "fse", "huff", "zstd"]),
    ("holdout-v3-data", "hf_smollm2_135m.safetensors", "BF16", ["exp_fse_raw_sign", "fse", "huff", "zstd"]),
    ("holdout-v5-data", "hf_granite_embed_125m.safetensors", "BF16", ["exp_fse_raw_sign", "fse", "huff"]),
    ("holdout-v5-data", "hf_mxbai_embed_large.safetensors", "F16", ["huff_both", "fse_both", "compress"]),
    ("holdout-v4-data", "hf_gte_small.safetensors", "F16", ["huff_both", "fse_both", "compress"]),
    ("holdout-v3-data", "hf_pythia_70m.safetensors", "F16", ["huff_both", "fse_both", "compress"]),
    ("holdout-v6-data", "hf_t5_base.safetensors", "F32", ["fse", "zstd", "compress"]),
    ("holdout-v6-data", "hf_bart_base.safetensors", "F32", ["fse", "zstd", "compress"]),
    ("holdout-v5-data", "hf_gpt2.safetensors", "F32", ["fse", "zstd", "compress"]),
]


def build_spans(raw: bytes, dtype_key: str) -> list[tuple[int, int, str]]:
    hlen = struct.unpack_from("<Q", raw, 0)[0]
    hdr = json.loads(raw[8 : 8 + hlen])
    data_off = 8 + hlen
    spans = []
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        spans.append((data_off + s, data_off + e, v["dtype"]))
    spans.sort()
    merged: list[tuple[int, int, str]] = []
    pos = 0
    for s, e, dt in spans:
        if s > pos:
            merged.append((pos, s, "RAW"))
        if e <= pos:
            continue
        s_eff = max(s, pos)
        if dt == dtype_key:
            elem = DTYPE_BYTES[dt]
            rem = (e - s_eff) % elem
            e_al = e - rem
            if e_al > s_eff:
                if merged and merged[-1][2] == dtype_key and merged[-1][1] == s_eff:
                    merged[-1] = (merged[-1][0], e_al, dtype_key)
                else:
                    merged.append((s_eff, e_al, dtype_key))
            if rem:
                merged.append((e_al, e, "RAW"))
        else:
            if merged and merged[-1][2] == "RAW" and merged[-1][1] == s_eff:
                merged[-1] = (merged[-1][0], e, "RAW")
            else:
                merged.append((s_eff, e, "RAW"))
        pos = e
    if pos < len(raw):
        merged.append((pos, len(raw), "RAW"))
    chunked: list[tuple[int, int, str]] = []
    step = (MAX_OZ_BYTES // DTYPE_BYTES[dtype_key]) * DTYPE_BYTES[dtype_key]
    for s, e, kind in merged:
        if kind == dtype_key and (e - s) > step:
            p = s
            while p < e:
                nxt = min(e, p + step)
                chunked.append((p, nxt, kind))
                p = nxt
        else:
            chunked.append((s, e, kind))
    return chunked


def make_comp(dtype_key: str, bk: str) -> oze.Compressor:
    c = oze.Compressor()
    if bk == "zstd":
        gs, ge = oze.graphs.Zstd()(c), oze.graphs.Zstd()(c)
    elif bk == "fse":
        gs, ge = oze.graphs.Zstd()(c), oze.graphs.Fse()(c)
    elif bk == "huff":
        gs, ge = oze.graphs.Store()(c), oze.graphs.Huffman()(c)
    elif bk == "huff_both":
        gs, ge = oze.graphs.Huffman()(c), oze.graphs.Huffman()(c)
    elif bk == "fse_both":
        gs, ge = oze.graphs.Fse()(c), oze.graphs.Fse()(c)
    elif bk == "compress":
        gs, ge = oze.graphs.Compress()(c), oze.graphs.Compress()(c)
    elif bk == "exp_fse_raw_sign":
        gs, ge = oze.graphs.Store()(c), oze.graphs.Fse()(c)
    else:
        raise ValueError(bk)
    node_cls = {"BF16": oze.nodes.BFloat16Deconstruct, "F16": oze.nodes.Float16Deconstruct, "F32": oze.nodes.Float32Deconstruct}[dtype_key]
    g = node_cls()(c, sign_frac=gs, exponent=ge)
    c.select_starting_graph(g)
    c.set_parameter(oze.CParam.FormatVersion, oze.MAX_FORMAT_VERSION)
    return c


def run_one(raw: bytes, chunked: list[tuple[int, int, str]], fname: str, dtype_key: str, bk: str, repeats: int = 2) -> dict[str, Any]:
    comp = make_comp(dtype_key, bk)
    z_c = zstd.ZstdCompressor(level=3)
    z_d = zstd.ZstdDecompressor()
    dctx = oze.DCtx()
    np_dt = NP_DT[dtype_key]
    elem = DTYPE_BYTES[dtype_key]
    enc_ms, dec_ms = [], []
    total_out = 0
    for r in range(repeats + 1):
        blobs = []
        t0 = time.perf_counter()
        for s, e, kind in chunked:
            if kind == dtype_key:
                # Safetensors JSON headers are NOT guaranteed 4-byte aligned (e.g. t5_base data_off=30646, bart_base=28251, gpt2=14291);
                # slice into aligned buffer when s % elem != 0 so OpenZL Numeric input receives an aligned pointer (cost INCLUDED in timer!).
                if s % elem == 0:
                    arr = np.frombuffer(raw, dtype=np_dt, count=(e - s) // elem, offset=s)
                else:
                    arr = np.frombuffer(raw[s:e], dtype=np_dt)
                cctx = oze.CCtx()
                cctx.ref_compressor(comp)
                blobs.append((kind, e - s, cctx.compress([oze.Input(oze.Type.Numeric, arr)])))
            else:
                blobs.append((kind, e - s, z_c.compress(raw[s:e])))
        t1 = time.perf_counter()
        parts = []
        for kind, orig_len, blob in blobs:
            if kind == dtype_key:
                parts.append(dctx.decompress(blob)[0].content.as_nparray().tobytes())
            else:
                parts.append(z_d.decompress(blob, max_output_size=orig_len))
        t2 = time.perf_counter()
        if b"".join(parts) != raw:
            raise AssertionError(f"OpenZL roundtrip mismatch: {fname} {bk}")
        total_out = sum(len(b) for _, _, b in blobs) + 8 * len(blobs)
        if r > 0:
            enc_ms.append(1000 * (t1 - t0))
            dec_ms.append(1000 * (t2 - t1))
    em, dm = median(enc_ms), median(dec_ms)
    return {
        "file": fname,
        "codec": f"openzl:{dtype_key}_{bk}",
        "raw_bytes": len(raw),
        "n_spans": len(chunked),
        "chunk_max_bytes": MAX_OZ_BYTES,
        "out_bytes": total_out,
        "saved_pct": round(100 * (1 - total_out / len(raw)), 4),
        "enc_ms": round(em, 3),
        "dec_ms": round(dm, 3),
        "enc_mbs": round((len(raw) / 1e6) / (em / 1e3), 2),
        "dec_mbs": round((len(raw) / 1e6) / (dm / 1e3), 2),
        "roundtrip_ok": True,
    }


def main() -> None:
    rows = []
    for folder, fname, dt, bks in FILES:
        raw = (TARGET / folder / fname).read_bytes()
        spans = build_spans(raw, dt)
        print(f"--- {fname} ({dt}, {len(raw)/1e6:.1f} MB, {len(spans)} spans) ---")
        for bk in bks:
            r = run_one(raw, spans, fname, dt, bk, repeats=1)
            rows.append(r)
            print(f"  {r['codec']:30s} saved={r['saved_pct']:6.3f}% enc={r['enc_mbs']:7.1f} dec={r['dec_mbs']:7.1f} MB/s")
    out = OUT_DIR / "openzl_results.json"
    out.write_text(json.dumps({"openzl_version": f"{oze.LIBRARY_VERSION_MAJOR}.{oze.LIBRARY_VERSION_MINOR}.{oze.LIBRARY_VERSION_PATCH}", "chunk_max_bytes": MAX_OZ_BYTES, "note": "Single frames >8 MiB trigger OpenZL 0.3.0 RTGM_createNode err 81; reusing CCtx after ref_compressor fails CCTX_isGraphSet; fresh CCtx per 8 MiB chunk fixes both cleanly.", "rows": rows}, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
