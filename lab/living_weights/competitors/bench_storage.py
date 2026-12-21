#!/usr/bin/env python3
"""Track 1: Storage & CPU Loading Competitors benchmark on Apple M5 Max.

Benchmarks ONLY offline local safetensors files (ZERO model downloads):
  1. Raw Safetensors (mmap warm/cold read & per-tensor slice latency)
  2. Zstandard 1.6.0 (ST & MT: threads=1,8,16; levels 1,3,19)
  3. ZipNN 0.5.4 (audit/reproduce Phase 9 holdout-v4 + all 4 paths):
       (a) in-place mutating call (with mutation hazard explicitly measured)
       (b) fair non-mutating user-facing path (input copy INCLUDED in timer)
       (c) fair integrity-matched path (+ zlib.crc32 & blake2b overhead disclosed)
       (d) ST & MT (threads=1,8,16) across BF16, FP16, FP32
  4. OpenZL 0.3.0 (official float deconstruct nodes: BF16/FP16/FP32 -> Zstd/Fse/Huffman)
  5. Prior Prism PTN\\x01 (from Phase 9 audit CSV for holdout-v4; verified offline)

Run with:
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /Users/rcourson/Documents/Vibe/Prism/.venv-comp/bin/python bench_storage.py
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import platform
import resource
import struct
import sys
import time
import zlib
from pathlib import Path
from statistics import median
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import openzl.ext as oze
import torch
import zstandard as zstd
from safetensors import safe_open
from zipnn import ZipNN

REPO = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
TARGET = REPO / "target"
OUT_DIR = REPO / "lab/living_weights/competitors"
PHASE9_DIR = OUT_DIR / "phase9_zipnn_audit"

DTYPE_MAP = {"F32": "float32", "BF16": "bfloat16", "F16": "float16"}
DTYPE_BYTES = {"F32": 4, "BF16": 2, "F16": 2, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "U8": 1, "BOOL": 1}

BF16_FILES = [
    ("holdout-v4-data", "hf_qwen25_05b.safetensors"),
    ("holdout-v3-data", "hf_smollm2_135m.safetensors"),
    ("holdout-v5-data", "hf_granite_embed_125m.safetensors"),
]
FP16_FILES = [
    ("holdout-v5-data", "hf_mxbai_embed_large.safetensors"),
    ("holdout-v7-data", "hf_deberta_v3_mnli.safetensors"),
    ("holdout-v5-data", "hf_jina_embed_v2_base.safetensors"),
    ("holdout-v3-data", "hf_pythia_70m.safetensors"),
    ("holdout-v4-data", "hf_gte_small.safetensors"),
]
FP32_EXTRA = [
    ("holdout-v6-data", "hf_t5_base.safetensors"),
    ("holdout-v6-data", "hf_bart_base.safetensors"),
    ("holdout-v5-data", "hf_gpt2.safetensors"),
]


def parse_safetensors_header(raw: bytes) -> tuple[int, dict[str, Any]]:
    hlen = struct.unpack_from("<Q", raw, 0)[0]
    hdr = json.loads(raw[8 : 8 + hlen])
    return 8 + hlen, hdr


def dominant_float_dtype(hdr: dict[str, Any]) -> str:
    sizes: collections.Counter[str] = collections.Counter()
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        start, stop = info["data_offsets"]
        dt = info["dtype"]
        if dt in DTYPE_MAP:
            sizes[dt] += stop - start
    return sizes.most_common(1)[0][0]


def mbps(nbytes: int, ms: float) -> float:
    return (nbytes / 1e6) / (ms / 1e3) if ms > 0 else 0.0


def load_phase9_manifest() -> list[dict[str, str]]:
    with (PHASE9_DIR / "tensors.tsv").open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_phase9_prism_and_zipnn() -> dict[str, Any]:
    prism_rows: dict[str, dict[str, Any]] = {}
    zstd3_rows: dict[str, dict[str, Any]] = {}
    with (PHASE9_DIR / "prism.csv").open() as f:
        for r in csv.DictReader(f):
            assert r["roundtrip_ok"] == "true"
            entry = {
                "raw_bytes": int(r["raw_bytes"]),
                "out_bytes": int(r["out_bytes"]),
                "enc_ms": float(r["enc_med_ms"]),
                "dec_ms": float(r["dec_med_ms"]),
                "peak_rss_bytes": int(r["proc_peak_rss_bytes"]),
            }
            if r["codec"] == "v7:auto":
                prism_rows[r["file"]] = entry
            elif r["codec"] == "zstd:3":
                zstd3_rows[r["file"]] = entry

    zsamples: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    with (PHASE9_DIR / "zipnn.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["round"]) > 0:
                zsamples[r["file"]].append(r)
    zipnn_rows = {}
    for fname, rows in zsamples.items():
        zipnn_rows[fname] = {
            "raw_bytes": int(rows[0]["raw_bytes"]),
            "out_bytes": int(rows[0]["out_bytes"]),
            "enc_ms": median(float(r["enc_ms"]) for r in rows),
            "dec_ms": median(float(r["dec_ms"]) for r in rows),
        }
    return {"prism_v7_auto": prism_rows, "rust_zstd3": zstd3_rows, "phase9_zipnn": zipnn_rows}


def bench_raw_safetensors(path: Path, hdr: dict[str, Any], data_off: int) -> dict[str, Any]:
    size = path.stat().st_size
    # Warm mmap read + slice latency for first/largest/last tensor
    tensors = [(k, v) for k, v in hdr.items() if k != "__metadata__"]
    largest_name, largest_info = max(tensors, key=lambda kv: kv[1]["data_offsets"][1] - kv[1]["data_offsets"][0])
    small_name, small_info = min(tensors, key=lambda kv: kv[1]["data_offsets"][1] - kv[1]["data_offsets"][0])

    # Sequential warm read through mmap (touch first & last byte)
    mm_open_ms = []
    mm_seq_ms = []
    for r in range(3):
        t0 = time.perf_counter()
        with safe_open(str(path), framework="pt", device="cpu") as f:
            t1 = time.perf_counter()
            arr = f.get_tensor(largest_name)
            bview = arr.view(torch.uint8).reshape(-1)
            _ = int(bview[0].item()) ^ int(bview[-1].item())
        t2 = time.perf_counter()
        if r > 0:
            mm_open_ms.append(1000 * (t1 - t0))
            mm_seq_ms.append(1000 * (t2 - t0))

    # Full file warm read (in-memory read_bytes)
    read_ms = []
    for r in range(3):
        t0 = time.perf_counter()
        buf = path.read_bytes()
        t1 = time.perf_counter()
        if r > 0:
            read_ms.append(1000 * (t1 - t0))
        del buf

    # Single small/large tensor slice via safe_open (warm)
    def slice_ms(tname: str) -> float:
        vals = []
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for r in range(7):
                t0 = time.perf_counter()
                sl = f.get_slice(tname)
                arr = f.get_tensor(tname) if len(sl.get_shape()) == 0 else sl[:]
                _ = arr.numel() * arr.element_size()
                t1 = time.perf_counter()
                if r >= 2:
                    vals.append(1000 * (t1 - t0))
        return median(vals)

    # Raw byte-range read of largest tensor via os.pread (warm)
    s, e = largest_info["data_offsets"]
    t_len = e - s
    fd = os.open(str(path), os.O_RDONLY)
    try:
        pread_vals = []
        for r in range(5):
            t0 = time.perf_counter()
            b = os.pread(fd, t_len, data_off + s)
            t1 = time.perf_counter()
            assert len(b) == t_len
            if r >= 1:
                pread_vals.append(1000 * (t1 - t0))
    finally:
        os.close(fd)

    return {
        "file": path.name,
        "raw_bytes": size,
        "safe_open_ms": median(mm_open_ms),
        "safe_open_largest_ms": median(mm_seq_ms),
        "largest_tensor": largest_name,
        "largest_bytes": t_len,
        "largest_slice_ms": slice_ms(largest_name),
        "largest_pread_ms": median(pread_vals),
        "largest_pread_mbs": mbps(t_len, median(pread_vals)),
        "small_tensor": small_name,
        "small_bytes": small_info["data_offsets"][1] - small_info["data_offsets"][0],
        "small_slice_ms": slice_ms(small_name),
        "warm_read_bytes_ms": median(read_ms),
        "warm_read_bytes_mbs": mbps(size, median(read_ms)),
    }


def bench_zstd(raw: bytes, fname: str, level: int, threads: int, repeats: int = 3) -> dict[str, Any]:
    cctx = zstd.ZstdCompressor(level=level, threads=threads if threads > 1 else 0)
    dctx = zstd.ZstdDecompressor()
    enc_ms, dec_ms = [], []
    out_bytes = 0
    for r in range(repeats + 1):
        t0 = time.perf_counter()
        packed = cctx.compress(raw)
        t1 = time.perf_counter()
        restored = dctx.decompress(packed, max_output_size=len(raw))
        t2 = time.perf_counter()
        if restored != raw:
            raise AssertionError(f"zstd roundtrip mismatch on {fname} L{level} T{threads}")
        out_bytes = len(packed)
        if r > 0:
            enc_ms.append(1000 * (t1 - t0))
            dec_ms.append(1000 * (t2 - t1))
    e_med, d_med = median(enc_ms), median(dec_ms)
    return {
        "file": fname,
        "codec": f"zstd:L{level}:T{threads}",
        "raw_bytes": len(raw),
        "out_bytes": out_bytes,
        "saved_pct": round(100 * (1 - out_bytes / len(raw)), 4),
        "bpw_equiv": None,
        "enc_ms": round(e_med, 3),
        "dec_ms": round(d_med, 3),
        "enc_mbs": round(mbps(len(raw), e_med), 2),
        "dec_mbs": round(mbps(len(raw), d_med), 2),
        "roundtrip_ok": True,
    }


def bench_checksum_overhead(raw: bytes, packed: bytes) -> dict[str, float]:
    # Measure crc32 (zlib HW-accelerated on arm64? still disclose crc32 vs crc32c!) and blake2b-64
    c_raw_ms, c_pk_ms, b_raw_ms = [], [], []
    for r in range(3):
        t0 = time.perf_counter()
        _ = zlib.crc32(raw)
        t1 = time.perf_counter()
        _ = zlib.crc32(packed)
        t2 = time.perf_counter()
        _ = hashlib.blake2b(raw, digest_size=8).digest()
        t3 = time.perf_counter()
        if r > 0:
            c_raw_ms.append(1000 * (t1 - t0))
            c_pk_ms.append(1000 * (t2 - t1))
            b_raw_ms.append(1000 * (t3 - t2))
    return {
        "crc32_raw_ms": median(c_raw_ms),
        "crc32_packed_ms": median(c_pk_ms),
        "blake2b64_raw_ms": median(b_raw_ms),
    }


def bench_zipnn(raw: bytes, fname: str, dtype_str: str, threads: int, mode: str, repeats: int = 3) -> dict[str, Any]:
    """mode in {'inplace_mutating', 'copy_nonmutating', 'copy_plus_crc32'}."""
    encoder = ZipNN(input_format="byte", bytearray_dtype=dtype_str, threads=threads)
    decoder = ZipNN(threads=threads)
    enc_ms, dec_ms, copy_ms_list, cksum_enc_ms, cksum_dec_ms = [], [], [], [], []
    out_bytes = 0
    mutated_bytes_sample = 0

    for r in range(repeats + 1):
        if mode == "inplace_mutating":
            # Fresh disposable buffer made OUTSIDE timer so we measure ZipNN's raw mutating call
            src = memoryview(raw).tobytes()
            t0 = time.perf_counter()
            packed = encoder.compress(src)
            t1 = time.perf_counter()
            restored = decoder.decompress(packed)
            t2 = time.perf_counter()
            if r == 0:
                a = np.frombuffer(src, dtype=np.uint8)
                b = np.frombuffer(raw, dtype=np.uint8)
                mutated_bytes_sample = int(np.count_nonzero(a != b))
            c_ms = 0.0
            ke_ms = 0.0
            kd_ms = 0.0
        elif mode == "copy_nonmutating":
            # Protective copy INCLUDED in encode timer!
            t0 = time.perf_counter()
            src = memoryview(raw).tobytes()
            t_cp = time.perf_counter()
            packed = encoder.compress(src)
            t1 = time.perf_counter()
            restored = decoder.decompress(packed)
            t2 = time.perf_counter()
            c_ms = 1000 * (t_cp - t0)
            ke_ms = 0.0
            kd_ms = 0.0
        elif mode == "copy_plus_crc32":
            # Protective copy + integrity checksum (zlib.crc32 on raw at encode & restored at decode)
            t0 = time.perf_counter()
            src = memoryview(raw).tobytes()
            t_cp = time.perf_counter()
            crc_enc = zlib.crc32(src)
            t_ke = time.perf_counter()
            packed = encoder.compress(src)
            t1 = time.perf_counter()
            restored = decoder.decompress(packed)
            t_kd0 = time.perf_counter()
            crc_dec = zlib.crc32(restored)
            t2 = time.perf_counter()
            assert crc_enc == crc_dec
            c_ms = 1000 * (t_cp - t0)
            ke_ms = 1000 * (t_ke - t_cp)
            kd_ms = 1000 * (t2 - t_kd0)
        else:
            raise ValueError(mode)

        if restored != raw:
            raise AssertionError(f"ZipNN roundtrip mismatch on {fname} mode={mode} T{threads}")
        out_bytes = len(packed)
        if r > 0:
            enc_ms.append(1000 * (t1 - t0))
            dec_ms.append(1000 * (t2 - t1))
            copy_ms_list.append(c_ms)
            cksum_enc_ms.append(ke_ms)
            cksum_dec_ms.append(kd_ms)

    e_med, d_med = median(enc_ms), median(dec_ms)
    res: dict[str, Any] = {
        "file": fname,
        "codec": f"zipnn:{mode}:T{threads}",
        "dtype": dtype_str,
        "raw_bytes": len(raw),
        "out_bytes": out_bytes,
        "saved_pct": round(100 * (1 - out_bytes / len(raw)), 4),
        "enc_ms": round(e_med, 3),
        "dec_ms": round(d_med, 3),
        "enc_mbs": round(mbps(len(raw), e_med), 2),
        "dec_mbs": round(mbps(len(raw), d_med), 2),
        "copy_ms": round(median(copy_ms_list), 3),
        "cksum_enc_ms": round(median(cksum_enc_ms), 3),
        "cksum_dec_ms": round(median(cksum_dec_ms), 3),
        "roundtrip_ok": True,
    }
    if mode == "inplace_mutating":
        res["mutated_input_bytes"] = mutated_bytes_sample
        res["mutated_input_pct"] = round(100 * mutated_bytes_sample / len(raw), 3)
    return res


def make_openzl_compressor(dtype_key: str, backend: str) -> oze.Compressor:
    c = oze.Compressor()
    if backend == "zstd":
        g_sign = oze.graphs.Zstd()(c)
        g_exp = oze.graphs.Zstd()(c)
    elif backend == "fse":
        g_sign = oze.graphs.Zstd()(c)
        g_exp = oze.graphs.Fse()(c)
    elif backend == "huff":
        g_sign = oze.graphs.Store()(c)
        g_exp = oze.graphs.Huffman()(c)
    elif backend == "compress":
        g_sign = oze.graphs.Compress()(c)
        g_exp = oze.graphs.Compress()(c)
    elif backend == "exp_fse_raw_sign":
        g_sign = oze.graphs.Store()(c)
        g_exp = oze.graphs.Fse()(c)
    else:
        raise ValueError(backend)

    if dtype_key == "BF16":
        g = oze.nodes.BFloat16Deconstruct()(c, sign_frac=g_sign, exponent=g_exp)
    elif dtype_key == "F16":
        g = oze.nodes.Float16Deconstruct()(c, sign_frac=g_sign, exponent=g_exp)
    elif dtype_key == "F32":
        g = oze.nodes.Float32Deconstruct()(c, sign_frac=g_sign, exponent=g_exp)
    else:
        raise ValueError(dtype_key)
    c.select_starting_graph(g)
    c.set_parameter(oze.CParam.FormatVersion, oze.MAX_FORMAT_VERSION)
    return c


def bench_openzl_tensors(raw: bytes, hdr: dict[str, Any], data_off: int, fname: str, dtype_key: str, backend: str, repeats: int = 2) -> dict[str, Any]:
    """Compress the safetensors float payload per tensor (exact OpenZL Numeric input) + Zstd header/non-float."""
    np_dt = {"BF16": np.uint16, "F16": np.uint16, "F32": np.uint32}[dtype_key]
    comp = make_openzl_compressor(dtype_key, backend)
    cctx = oze.CCtx()
    cctx.ref_compressor(comp)
    dctx = oze.DCtx()

    # Slice into exact tensor arrays matching target dtype; non-matching tensors & header go to zstd L3
    # NOTE: handle duplicate/aliased spans carefully — slice raw contiguous float bytes instead so byte-for-byte
    # restoration of the exact file works cleanly without double counting!
    spans = []
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        spans.append((data_off + s, data_off + e, v["dtype"]))
    spans.sort()

    # Merge contiguous same-dtype spans to maximize OpenZL frame size and reduce framing overhead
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
            n_rem = (e - s_eff) % elem
            e_aligned = e - n_rem
            if e_aligned > s_eff:
                if merged and merged[-1][2] == dtype_key and merged[-1][1] == s_eff:
                    merged[-1] = (merged[-1][0], e_aligned, dtype_key)
                else:
                    merged.append((s_eff, e_aligned, dtype_key))
            if n_rem:
                merged.append((e_aligned, e, "RAW"))
        else:
            if merged and merged[-1][2] == "RAW" and merged[-1][1] == s_eff:
                merged[-1] = (merged[-1][0], e, "RAW")
            else:
                merged.append((s_eff, e, "RAW"))
        pos = e
    if pos < len(raw):
        merged.append((pos, len(raw), "RAW"))

    # Chunk large contiguous spans to <= 8 MiB per OpenZL frame so rtgraph->nodes doesn't overflow (OpenZL 0.3.0 err 81!)
    MAX_OZ_BYTES = 8 * 1024 * 1024
    chunked: list[tuple[int, int, str]] = []
    for s, e, kind in merged:
        if kind == dtype_key and (e - s) > MAX_OZ_BYTES:
            step = (MAX_OZ_BYTES // DTYPE_BYTES[dtype_key]) * DTYPE_BYTES[dtype_key]
            pos2 = s
            while pos2 < e:
                nxt = min(e, pos2 + step)
                chunked.append((pos2, nxt, kind))
                pos2 = nxt
        else:
            chunked.append((s, e, kind))

    z_c = zstd.ZstdCompressor(level=3)
    z_d = zstd.ZstdDecompressor()

    enc_ms, dec_ms = [], []
    total_out = 0
    raw_float_bytes = sum(e - s for s, e, dt in chunked if dt == dtype_key)
    for r in range(repeats + 1):
        chunks = []
        t0 = time.perf_counter()
        for s, e, kind in chunked:
            if kind == dtype_key:
                arr = np.frombuffer(raw, dtype=np_dt, count=(e - s) // DTYPE_BYTES[dtype_key], offset=s)
                blob = cctx.compress([oze.Input(oze.Type.Numeric, arr)])
                chunks.append((kind, e - s, blob))
            else:
                blob = z_c.compress(raw[s:e])
                chunks.append((kind, e - s, blob))
        t1 = time.perf_counter()
        # Decompress & verify byte-for-byte
        out_parts = []
        for kind, orig_len, blob in chunks:
            if kind == dtype_key:
                outs = dctx.decompress(blob)
                out_parts.append(outs[0].content.as_nparray().tobytes())
            else:
                out_parts.append(z_d.decompress(blob, max_output_size=orig_len))
        t2 = time.perf_counter()
        if b"".join(out_parts) != raw:
            raise AssertionError(f"OpenZL roundtrip mismatch {fname} {backend}")
        # Add 8-byte span descriptor overhead per chunk
        total_out = sum(len(b) for _, _, b in chunks) + 8 * len(chunks)
        if r > 0:
            enc_ms.append(1000 * (t1 - t0))
            dec_ms.append(1000 * (t2 - t1))

    e_med, d_med = median(enc_ms), median(dec_ms)
    return {
        "file": fname,
        "codec": f"openzl:{dtype_key}_{backend}",
        "raw_bytes": len(raw),
        "float_bytes": raw_float_bytes,
        "n_spans": len(chunked),
        "chunk_max_bytes": MAX_OZ_BYTES,
        "out_bytes": total_out,
        "saved_pct": round(100 * (1 - total_out / len(raw)), 4),
        "enc_ms": round(e_med, 3),
        "dec_ms": round(d_med, 3),
        "enc_mbs": round(mbps(len(raw), e_med), 2),
        "dec_mbs": round(mbps(len(raw), d_med), 2),
        "roundtrip_ok": True,
    }


def main() -> None:
    print(f"Python {sys.version.split()[0]}, macOS {platform.mac_ver()[0]}, machine {platform.machine()}")
    print(f"libzstd={zstd.ZSTD_VERSION}, zstandard={zstd.__version__}, openzl={oze.LIBRARY_VERSION_MAJOR}.{oze.LIBRARY_VERSION_MINOR}.{oze.LIBRARY_VERSION_PATCH}")

    results: dict[str, Any] = {
        "env": {
            "python": sys.version.split()[0],
            "macos": platform.mac_ver()[0],
            "machine": platform.machine(),
            "libzstd": list(zstd.ZSTD_VERSION),
            "zstandard_pkg": zstd.__version__,
            "openzl_version": f"{oze.LIBRARY_VERSION_MAJOR}.{oze.LIBRARY_VERSION_MINOR}.{oze.LIBRARY_VERSION_PATCH}",
            "zipnn_pkg": "0.5.4",
            "note_zipnn_torch": "torch==2.10.0 required; torch==2.16.0 removed torch.jit.script and breaks zipnn==0.5.4 import",
        },
        "phase9_repro": {},
        "raw_safetensors": [],
        "zstd": [],
        "zipnn_matrix": [],
        "openzl_matrix": [],
        "checksum_overhead": [],
    }

    p9_manifest = load_phase9_manifest()
    p9_ref = load_phase9_prism_and_zipnn()
    results["phase9_reference_csv"] = p9_ref

    # ---- Part A: Audit & Reproduce Phase 9 ZipNN on all 10 holdout-v4 files ----
    print("\n=== PART A: Holdout-v4 Phase 9 ZipNN Audit & Repro (10 files) ===")
    v4_dir = TARGET / "holdout-v4-data"
    v4_repro_rows = []
    for row in p9_manifest:
        fname = row["file"]
        p = v4_dir / fname
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        assert sha == row["sha256"], f"SHA mismatch {fname}"
        data_off, hdr = parse_safetensors_header(raw)
        dom = dominant_float_dtype(hdr)
        dt_str = DTYPE_MAP[dom]

        # Raw safetensors baseline
        raw_res = bench_raw_safetensors(p, hdr, data_off)
        results["raw_safetensors"].append(raw_res)

        # ZipNN T=1 inplace, copy_nonmutating, copy_plus_crc32
        z_in = bench_zipnn(raw, fname, dt_str, threads=1, mode="inplace_mutating", repeats=3)
        z_cp = bench_zipnn(raw, fname, dt_str, threads=1, mode="copy_nonmutating", repeats=3)
        z_ck = bench_zipnn(raw, fname, dt_str, threads=1, mode="copy_plus_crc32", repeats=3)
        results["zipnn_matrix"].extend([z_in, z_cp, z_ck])
        v4_repro_rows.append(z_in)

        # Checksum standalone overhead
        ck = bench_checksum_overhead(raw, b"")
        results["checksum_overhead"].append({"file": fname, "raw_bytes": len(raw), **ck})

        # Zstd L1/L3 T=1 on all v4 files; L19 & MT on key subset below
        results["zstd"].append(bench_zstd(raw, fname, level=3, threads=1, repeats=2))

        p9_z = p9_ref["phase9_zipnn"][fname]
        assert z_in["out_bytes"] == p9_z["out_bytes"], (
            f"ZipNN size mismatch vs Phase9 on {fname}: {z_in['out_bytes']} vs {p9_z['out_bytes']}"
        )
        print(
            f"  {fname:36s} {dt_str:8s} saved={z_in['saved_pct']:6.3f}% "
            f"in={z_in['enc_mbs']:7.1f}/{z_in['dec_mbs']:7.1f} "
            f"cp={z_cp['enc_mbs']:7.1f} ck={z_ck['enc_mbs']:7.1f}/{z_ck['dec_mbs']:7.1f} MB/s "
            f"mut={z_in['mutated_input_pct']:.2f}%"
        )

    # Aggregate holdout-v4
    tot_raw = sum(r["raw_bytes"] for r in v4_repro_rows)
    for label, key_fn in [
        ("zipnn_repro_inplace_T1", lambda r: r["codec"] == "zipnn:inplace_mutating:T1"),
        ("zipnn_repro_copy_T1", lambda r: r["codec"] == "zipnn:copy_nonmutating:T1"),
        ("zipnn_repro_copy_crc32_T1", lambda r: r["codec"] == "zipnn:copy_plus_crc32:T1"),
    ]:
        sub = [r for r in results["zipnn_matrix"] if key_fn(r)]
        tot_out = sum(r["out_bytes"] for r in sub)
        tot_enc = sum(r["enc_ms"] for r in sub)
        tot_dec = sum(r["dec_ms"] for r in sub)
        results["phase9_repro"][label] = {
            "raw_bytes": tot_raw,
            "out_bytes": tot_out,
            "saved_pct": round(100 * (1 - tot_out / tot_raw), 4),
            "enc_mbs": round(mbps(tot_raw, tot_enc), 2),
            "dec_mbs": round(mbps(tot_raw, tot_dec), 2),
        }
        print(f"  AGG {label}: {tot_out} B ({100*(1-tot_out/tot_raw):.3f}% saved), enc={mbps(tot_raw, tot_enc):.1f}, dec={mbps(tot_raw, tot_dec):.1f} MB/s")

    # Phase 9 reference CSV aggregates
    for k in ("prism_v7_auto", "rust_zstd3", "phase9_zipnn"):
        d = p9_ref[k]
        o = sum(v["out_bytes"] for v in d.values())
        em = sum(v["enc_ms"] for v in d.values())
        dm = sum(v["dec_ms"] for v in d.values())
        peak = max((v.get("peak_rss_bytes", 0) for v in d.values()), default=0)
        results["phase9_repro"][f"ref_{k}"] = {
            "raw_bytes": tot_raw,
            "out_bytes": o,
            "saved_pct": round(100 * (1 - o / tot_raw), 4),
            "enc_mbs": round(mbps(tot_raw, em), 2),
            "dec_mbs": round(mbps(tot_raw, dm), 2),
            "max_peak_rss_bytes": peak,
        }
        print(f"  REF {k}: {o} B ({100*(1-o/tot_raw):.3f}% saved), enc={mbps(tot_raw, em):.1f}, dec={mbps(tot_raw, dm):.1f} MB/s, max_rss={peak/1e9:.2f}GB")

    # ---- Part B: Deep Matrix on BF16 (3), FP16 (5), FP32 (3 extra) ----
    print("\n=== PART B: Deep ST/MT Matrix (ZipNN, Zstd 1/3/19, OpenZL) ===")
    deep_files = BF16_FILES + FP16_FILES + FP32_EXTRA
    for folder, fname in deep_files:
        p = TARGET / folder / fname
        raw = p.read_bytes()
        data_off, hdr = parse_safetensors_header(raw)
        dom = dominant_float_dtype(hdr)
        dt_str = DTYPE_MAP[dom]
        print(f"\n--- {fname} ({dom}, {len(raw)/1e6:.1f} MB) ---")

        # Zstd: L1 (T1, T8, T16), L3 (T1, T8, T16), L19 (T1, T16 on <= 300MB or Qwen)
        for lvl, ths in [(1, [1, 8, 16]), (3, [1, 8, 16])]:
            for th in ths:
                if fname == "hf_qwen25_05b.safetensors" and lvl == 3 and th == 1:
                    continue  # already ran in Part A
                r = bench_zstd(raw, fname, lvl, th, repeats=2)
                results["zstd"].append(r)
                print(f"  {r['codec']:24s} saved={r['saved_pct']:6.3f}% enc={r['enc_mbs']:7.1f} dec={r['dec_mbs']:7.1f}")
        if fname in ("hf_qwen25_05b.safetensors", "hf_smollm2_135m.safetensors", "hf_granite_embed_125m.safetensors", "hf_gte_small.safetensors"):
            for th in ([1, 16] if fname == "hf_gte_small.safetensors" else [16]):
                r = bench_zstd(raw, fname, 19, th, repeats=1)
                results["zstd"].append(r)
                print(f"  {r['codec']:24s} saved={r['saved_pct']:6.3f}% enc={r['enc_mbs']:7.1f} dec={r['dec_mbs']:7.1f}")

        # ZipNN: threads=1, 8, 16 (avoid duplicating Part A T=1 on qwen/gte)
        for th in [1, 8, 16]:
            for mode in ["inplace_mutating", "copy_nonmutating"]:
                if folder == "holdout-v4-data" and th == 1:
                    continue
                r = bench_zipnn(raw, fname, dt_str, threads=th, mode=mode, repeats=2)
                results["zipnn_matrix"].append(r)
                print(f"  {r['codec']:32s} saved={r['saved_pct']:6.3f}% enc={r['enc_mbs']:7.1f} dec={r['dec_mbs']:7.1f}")
        # Checksum-matched MT=16 for BF16 headline models
        if dom == "BF16":
            r = bench_zipnn(raw, fname, dt_str, threads=16, mode="copy_plus_crc32", repeats=2)
            results["zipnn_matrix"].append(r)
            print(f"  {r['codec']:32s} saved={r['saved_pct']:6.3f}% enc={r['enc_mbs']:7.1f} dec={r['dec_mbs']:7.1f}")

        # Also test ZipNN on one file with mismatched bytes length? No, just record loadavg in results.
        results["env"]["loadavg_after"] = list(os.getloadavg())

        # OpenZL: test official float deconstruct profiles on BF16 (all 3), FP16 (gte, pythia, mxbai), FP32 (t5_base, bart_base, gpt2)
        if dom == "BF16" or fname in ("hf_gte_small.safetensors", "hf_pythia_70m.safetensors", "hf_mxbai_embed_large.safetensors", "hf_t5_base.safetensors", "hf_bart_base.safetensors", "hf_gpt2.safetensors"):
            backends = ["exp_fse_raw_sign", "fse", "zstd"]
            if fname in ("hf_qwen25_05b.safetensors", "hf_smollm2_135m.safetensors", "hf_t5_base.safetensors"):
                backends.extend(["huff", "compress"])
            for bk in backends:
                try:
                    r = bench_openzl_tensors(raw, hdr, data_off, fname, dom, bk, repeats=1)
                    results["openzl_matrix"].append(r)
                    print(f"  {r['codec']:32s} saved={r['saved_pct']:6.3f}% enc={r['enc_mbs']:7.1f} dec={r['dec_mbs']:7.1f}")
                except Exception as exc:
                    print(f"  openzl:{dom}_{bk} FAILED: {exc}")
                    results["openzl_matrix"].append({"file": fname, "codec": f"openzl:{dom}_{bk}", "error": str(exc)})

    results["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out_path = OUT_DIR / "storage_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path} (process peak RSS = {results['peak_rss_bytes']/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
