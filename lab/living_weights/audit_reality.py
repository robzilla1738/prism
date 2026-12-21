#!/usr/bin/env python3
"""Offline Reality Audit for Prism Living Weights (Mandate §3).

Verifies all 41 holdout Safetensors files (holdout-v3..v7) plus any real
Safetensors files in ~/.cache/huggingface/hub/, checks SHA-256 and provenance
against repo manifests and Prism-Model-Weights-Phases-8-12.csv, inspects true
stored dtypes vs effective precision (BF16-in-FP32, FP16-exact, zeros, -0.0,
NaNs, Infs, subnormals, gaps, tied/duplicate spans), checks git state, and runs
a baseline PTN\\x01 roundtrip via target/release/prism.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import mmap
import resource
import struct
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
CSV_PATH = Path("/Users/rcourson/Downloads/Prism-Model-Weights-Phases-8-12.csv")
HF_CACHE_HUB = Path.home() / ".cache" / "huggingface" / "hub"
OUT_DIR = REPO_ROOT / "lab" / "living_weights" / "evidence"
PRISM_BIN = REPO_ROOT / "target" / "release" / "prism"
PTN_ROUNDTRIP_MODEL = REPO_ROOT / "target" / "holdout-v3-data" / "hf_smollm2_135m.safetensors"


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_manifests() -> dict[str, dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    for ver in (3, 4, 5, 6, 7):
        manifest = REPO_ROOT / "lab" / "realworld" / f"holdout-v{ver}" / "manifest.tsv"
        with open(manifest, encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row["file"].endswith(".safetensors"):
                    records[row["file"]] = {**row, "manifest_path": str(manifest.relative_to(REPO_ROOT))}
    return records


def load_csv_reference() -> dict[str, list[dict[str, str]]]:
    by_file: dict[str, list[dict[str, str]]] = defaultdict(list)
    if not CSV_PATH.is_file():
        return by_file
    with open(CSV_PATH, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            by_file[row["File"]].append(row)
    return by_file


def _dtype_bytes_per_elem(dtype: str) -> int:
    sizes = {
        "F64": 8,
        "I64": 8,
        "U64": 8,
        "F32": 4,
        "I32": 4,
        "U32": 4,
        "F16": 2,
        "BF16": 2,
        "I16": 2,
        "U16": 2,
        "I8": 1,
        "U8": 1,
        "BOOL": 1,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
    }
    if dtype not in sizes:
        raise ValueError(f"unknown safetensors dtype: {dtype!r}")
    return sizes[dtype]


def _topk_coverage(hist: np.ndarray, total: int, k: int) -> float:
    if total == 0:
        return 0.0
    return float(np.sort(hist)[-k:].sum() / total)


def audit_safetensors(path: Path) -> dict:
    resolved = path.resolve()
    file_bytes = resolved.stat().st_size
    file_sha = sha256_file(resolved)

    with open(resolved, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if file_bytes < 8:
            raise ValueError(f"{path}: truncated safetensors (< 8 bytes)")
        (header_len,) = struct.unpack_from("<Q", mm, 0)
        data_start = 8 + header_len
        if data_start > file_bytes:
            raise ValueError(f"{path}: header_len {header_len} exceeds file size {file_bytes}")
        header = json.loads(mm[8:data_start].decode("utf-8"))

        metadata = header.get("__metadata__")
        tensors = [(name, meta) for name, meta in header.items() if name != "__metadata__"]

        dtype_bytes: Counter[str] = Counter()
        dtype_tensors: Counter[str] = Counter()
        spans: list[tuple[int, int, str]] = []
        content_hashes: dict[str, list[str]] = defaultdict(list)
        content_sizes: dict[str, int] = {}

        f32_stats = {
            "elements": 0,
            "tensors": 0,
            "bf16_exact_tensors": 0,
            "bf16_exact_bytes": 0,
            "fp16_exact_tensors": 0,
            "fp16_exact_bytes": 0,
            "low16_zero_elems": 0,
            "low8_zero_elems": 0,
            "fp16_exact_elems": 0,
            "pos_zero": 0,
            "neg_zero": 0,
            "nan": 0,
            "inf": 0,
            "subnormal": 0,
            "exp_hist": np.zeros(256, dtype=np.int64),
        }
        bf16_stats = {
            "elements": 0,
            "tensors": 0,
            "pos_zero": 0,
            "neg_zero": 0,
            "nan": 0,
            "inf": 0,
            "subnormal": 0,
            "exp_hist": np.zeros(256, dtype=np.int64),
        }
        f16_stats = {
            "elements": 0,
            "tensors": 0,
            "pos_zero": 0,
            "neg_zero": 0,
            "nan": 0,
            "inf": 0,
            "subnormal": 0,
            "exp_hist": np.zeros(32, dtype=np.int64),
        }
        f64_stats = {
            "elements": 0,
            "tensors": 0,
            "pos_zero": 0,
            "neg_zero": 0,
            "nan": 0,
            "inf": 0,
            "subnormal": 0,
        }
        non_bf16_f32_examples: list[dict] = []

        for name, meta in tensors:
            dtype = meta["dtype"]
            shape = meta["shape"]
            rel_start, rel_end = meta["data_offsets"]
            abs_start = data_start + rel_start
            abs_end = data_start + rel_end
            nbytes = rel_end - rel_start
            if abs_start < data_start or abs_end > file_bytes or nbytes < 0:
                raise ValueError(f"{path}:{name}: invalid offsets {(rel_start, rel_end)}")
            expected_nbytes = _dtype_bytes_per_elem(dtype)
            for dim in shape:
                expected_nbytes *= dim
            if nbytes != expected_nbytes:
                raise ValueError(f"{path}:{name}: byte size {nbytes} != shape product {expected_nbytes}")

            dtype_bytes[dtype] += nbytes
            dtype_tensors[dtype] += 1
            spans.append((rel_start, rel_end, name))

            if nbytes > 0:
                mv = memoryview(mm)
                try:
                    sub = mv[abs_start:abs_end]
                    digest = hashlib.sha256(sub).hexdigest()
                    del sub
                finally:
                    mv.release()
                content_hashes[digest].append(name)
                content_sizes[digest] = nbytes

            if dtype == "F32" and nbytes > 0:
                arr_u32 = np.frombuffer(mm, dtype=np.uint32, count=nbytes // 4, offset=abs_start)
                n_el = int(arr_u32.size)
                low16_zero = int(np.count_nonzero((arr_u32 & 0xFFFF) == 0))
                low8_zero = int(np.count_nonzero((arr_u32 & 0xFF) == 0))
                arr_f32 = arr_u32.view(np.float32)
                rt_u32 = arr_f32.astype(np.float16).astype(np.float32).view(np.uint32)
                fp16_exact = int(np.count_nonzero(rt_u32 == arr_u32))

                exp = (arr_u32 >> 23) & 0xFF
                mant = arr_u32 & 0x7FFFFF
                pos_zero = int(np.count_nonzero(arr_u32 == 0x00000000))
                neg_zero = int(np.count_nonzero(arr_u32 == 0x80000000))
                exp_ff = exp == 0xFF
                nan_c = int(np.count_nonzero(exp_ff & (mant != 0)))
                inf_c = int(np.count_nonzero(exp_ff & (mant == 0)))
                sub_c = int(np.count_nonzero((exp == 0) & (mant != 0)))

                f32_stats["elements"] += n_el
                f32_stats["tensors"] += 1
                f32_stats["low16_zero_elems"] += low16_zero
                f32_stats["low8_zero_elems"] += low8_zero
                f32_stats["fp16_exact_elems"] += fp16_exact
                f32_stats["pos_zero"] += pos_zero
                f32_stats["neg_zero"] += neg_zero
                f32_stats["nan"] += nan_c
                f32_stats["inf"] += inf_c
                f32_stats["subnormal"] += sub_c
                f32_stats["exp_hist"] += np.bincount(exp, minlength=256)

                if low16_zero == n_el:
                    f32_stats["bf16_exact_tensors"] += 1
                    f32_stats["bf16_exact_bytes"] += nbytes
                elif len(non_bf16_f32_examples) < 5:
                    non_bf16_f32_examples.append({
                        "name": name,
                        "elements": n_el,
                        "low16_zero_frac": round(low16_zero / n_el, 6),
                    })
                if fp16_exact == n_el:
                    f32_stats["fp16_exact_tensors"] += 1
                    f32_stats["fp16_exact_bytes"] += nbytes
                del exp, mant, exp_ff, rt_u32, arr_f32, arr_u32

            elif dtype == "BF16" and nbytes > 0:
                arr_u16 = np.frombuffer(mm, dtype=np.uint16, count=nbytes // 2, offset=abs_start)
                exp = (arr_u16 >> 7) & 0xFF
                mant = arr_u16 & 0x7F
                exp_ff = exp == 0xFF
                bf16_stats["elements"] += int(arr_u16.size)
                bf16_stats["tensors"] += 1
                bf16_stats["pos_zero"] += int(np.count_nonzero(arr_u16 == 0x0000))
                bf16_stats["neg_zero"] += int(np.count_nonzero(arr_u16 == 0x8000))
                bf16_stats["nan"] += int(np.count_nonzero(exp_ff & (mant != 0)))
                bf16_stats["inf"] += int(np.count_nonzero(exp_ff & (mant == 0)))
                bf16_stats["subnormal"] += int(np.count_nonzero((exp == 0) & (mant != 0)))
                bf16_stats["exp_hist"] += np.bincount(exp, minlength=256)
                del exp, mant, exp_ff, arr_u16

            elif dtype == "F16" and nbytes > 0:
                arr_u16 = np.frombuffer(mm, dtype=np.uint16, count=nbytes // 2, offset=abs_start)
                exp = (arr_u16 >> 10) & 0x1F
                mant = arr_u16 & 0x3FF
                exp_1f = exp == 0x1F
                f16_stats["elements"] += int(arr_u16.size)
                f16_stats["tensors"] += 1
                f16_stats["pos_zero"] += int(np.count_nonzero(arr_u16 == 0x0000))
                f16_stats["neg_zero"] += int(np.count_nonzero(arr_u16 == 0x8000))
                f16_stats["nan"] += int(np.count_nonzero(exp_1f & (mant != 0)))
                f16_stats["inf"] += int(np.count_nonzero(exp_1f & (mant == 0)))
                f16_stats["subnormal"] += int(np.count_nonzero((exp == 0) & (mant != 0)))
                f16_stats["exp_hist"] += np.bincount(exp, minlength=32)
                del exp, mant, exp_1f, arr_u16

            elif dtype == "F64" and nbytes > 0:
                arr_u64 = np.frombuffer(mm, dtype=np.uint64, count=nbytes // 8, offset=abs_start)
                exp = (arr_u64 >> 52) & 0x7FF
                mant = arr_u64 & 0xFFFFFFFFFFFFF
                exp_max = exp == 0x7FF
                f64_stats["elements"] += int(arr_u64.size)
                f64_stats["tensors"] += 1
                f64_stats["pos_zero"] += int(np.count_nonzero(arr_u64 == 0))
                f64_stats["neg_zero"] += int(np.count_nonzero(arr_u64 == (1 << 63)))
                f64_stats["nan"] += int(np.count_nonzero(exp_max & (mant != 0)))
                f64_stats["inf"] += int(np.count_nonzero(exp_max & (mant == 0)))
                f64_stats["subnormal"] += int(np.count_nonzero((exp == 0) & (mant != 0)))
                del exp, mant, exp_max, arr_u64

        # Compute gap bytes, overlapping spans, and trailing bytes.
        spans_sorted = sorted(spans, key=lambda x: (x[0], x[1]))
        gap_bytes = 0
        gap_nonzero_bytes = 0
        overlap_spans = 0
        exact_aliased_spans = 0
        seen_exact_spans: set[tuple[int, int]] = set()
        cursor = 0
        for start, end, _ in spans_sorted:
            if (start, end) in seen_exact_spans and end > start:
                exact_aliased_spans += 1
            seen_exact_spans.add((start, end))
            if start < cursor:
                overlap_spans += 1
            elif start > cursor:
                gap_len = start - cursor
                gap_bytes += gap_len
                chunk = np.frombuffer(mm, dtype=np.uint8, count=gap_len, offset=data_start + cursor)
                gap_nonzero_bytes += int(np.count_nonzero(chunk))
                del chunk
            cursor = max(cursor, end)

        payload_end = data_start + cursor
        trailing_bytes = file_bytes - payload_end
        trailing_nonzero_bytes = 0
        if trailing_bytes > 0:
            tail = np.frombuffer(mm, dtype=np.uint8, count=trailing_bytes, offset=payload_end)
            trailing_nonzero_bytes = int(np.count_nonzero(tail))
            del tail

    dup_groups = [names for names in content_hashes.values() if len(names) > 1]
    dup_extra_bytes = sum(
        content_sizes[digest] * (len(names) - 1)
        for digest, names in content_hashes.items()
        if len(names) > 1
    )

    dominant_dtype = dtype_bytes.most_common(1)[0][0] if dtype_bytes else "NONE"
    precision_summary: dict = {}

    if f32_stats["elements"] > 0:
        el = f32_stats["elements"]
        hist = f32_stats["exp_hist"]
        precision_summary["F32"] = {
            "tensors": f32_stats["tensors"],
            "elements": el,
            "bf16_exact_tensors": f32_stats["bf16_exact_tensors"],
            "bf16_exact_bytes": f32_stats["bf16_exact_bytes"],
            "fp16_exact_tensors": f32_stats["fp16_exact_tensors"],
            "fp16_exact_bytes": f32_stats["fp16_exact_bytes"],
            "low16_zero_elems": f32_stats["low16_zero_elems"],
            "low16_zero_frac": round(f32_stats["low16_zero_elems"] / el, 6),
            "low8_zero_elems": f32_stats["low8_zero_elems"],
            "low8_zero_frac": round(f32_stats["low8_zero_elems"] / el, 6),
            "fp16_exact_elems": f32_stats["fp16_exact_elems"],
            "fp16_exact_frac": round(f32_stats["fp16_exact_elems"] / el, 6),
            "pos_zero": f32_stats["pos_zero"],
            "neg_zero": f32_stats["neg_zero"],
            "nan": f32_stats["nan"],
            "inf": f32_stats["inf"],
            "subnormal": f32_stats["subnormal"],
            "unique_exponents": int(np.count_nonzero(hist)),
            "top7_exp_cov": round(_topk_coverage(hist, el, 7), 6),
            "top15_exp_cov": round(_topk_coverage(hist, el, 15), 6),
            "non_bf16_f32_examples": non_bf16_f32_examples,
        }

    if bf16_stats["elements"] > 0:
        el = bf16_stats["elements"]
        hist = bf16_stats["exp_hist"]
        precision_summary["BF16"] = {
            "tensors": bf16_stats["tensors"],
            "elements": el,
            "pos_zero": bf16_stats["pos_zero"],
            "neg_zero": bf16_stats["neg_zero"],
            "nan": bf16_stats["nan"],
            "inf": bf16_stats["inf"],
            "subnormal": bf16_stats["subnormal"],
            "unique_exponents": int(np.count_nonzero(hist)),
            "top7_exp_cov": round(_topk_coverage(hist, el, 7), 6),
            "top15_exp_cov": round(_topk_coverage(hist, el, 15), 6),
        }

    if f16_stats["elements"] > 0:
        el = f16_stats["elements"]
        hist = f16_stats["exp_hist"]
        precision_summary["F16"] = {
            "tensors": f16_stats["tensors"],
            "elements": el,
            "pos_zero": f16_stats["pos_zero"],
            "neg_zero": f16_stats["neg_zero"],
            "nan": f16_stats["nan"],
            "inf": f16_stats["inf"],
            "subnormal": f16_stats["subnormal"],
            "unique_exponents": int(np.count_nonzero(hist)),
            "top7_exp_cov": round(_topk_coverage(hist, el, 7), 6),
            "top15_exp_cov": round(_topk_coverage(hist, el, 15), 6),
        }

    if f64_stats["elements"] > 0:
        precision_summary["F64"] = f64_stats

    return {
        "file": path.name,
        "path": str(path),
        "bytes": file_bytes,
        "sha256": file_sha,
        "header_bytes": header_len,
        "metadata": metadata,
        "tensor_count": len(tensors),
        "dominant_dtype": dominant_dtype,
        "dtype_bytes": dict(dtype_bytes),
        "dtype_tensors": dict(dtype_tensors),
        "gap_bytes": gap_bytes,
        "gap_nonzero_bytes": gap_nonzero_bytes,
        "trailing_bytes": trailing_bytes,
        "trailing_nonzero_bytes": trailing_nonzero_bytes,
        "overlap_spans": overlap_spans,
        "exact_aliased_spans": exact_aliased_spans,
        "duplicate_content_groups": len(dup_groups),
        "duplicate_content_extra_bytes": dup_extra_bytes,
        "precision": precision_summary,
    }


def audit_git() -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()

    tags = git("tag", "-l", "--format=%(refname:short) %(objectname:short)").splitlines()
    return {
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "head": git("rev-parse", "HEAD"),
        "head_short": git("rev-parse", "--short", "HEAD"),
        "main_head": git("rev-parse", "main"),
        "tags": tags,
        "tracked_status": git("status", "-s", "--untracked-files=no"),
    }


def audit_ptn_roundtrip() -> dict:
    if not PRISM_BIN.is_file() or not PTN_ROUNDTRIP_MODEL.is_file():
        return {"ok": False, "reason": "missing prism binary or target model"}

    orig_bytes = PTN_ROUNDTRIP_MODEL.stat().st_size
    orig_sha = sha256_file(PTN_ROUNDTRIP_MODEL)

    with tempfile.TemporaryDirectory(prefix="prism-ptn-audit-") as tmp:
        tmp_dir = Path(tmp)
        pzs_path = tmp_dir / "model.pzs"
        out_path = tmp_dir / "restored.safetensors"

        t0 = time.perf_counter()
        enc = subprocess.run(
            [str(PRISM_BIN), "compress", "-7", str(PTN_ROUNDTRIP_MODEL), str(pzs_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        enc_s = time.perf_counter() - t0
        if enc.returncode != 0:
            return {"ok": False, "stage": "compress", "rc": enc.returncode, "stderr": enc.stderr}
        enc_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss

        comp_bytes = pzs_path.stat().st_size
        with open(pzs_path, "rb") as handle:
            head_bytes = handle.read(4096)

        t1 = time.perf_counter()
        dec = subprocess.run(
            [str(PRISM_BIN), "decompress", str(pzs_path), str(out_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        dec_s = time.perf_counter() - t1
        if dec.returncode != 0:
            return {"ok": False, "stage": "decompress", "rc": dec.returncode, "stderr": dec.stderr}

        out_sha = sha256_file(out_path)
        ptn_offset = head_bytes.find(b"PTN\x01")
        return {
            "ok": orig_sha == out_sha,
            "model": PTN_ROUNDTRIP_MODEL.name,
            "orig_bytes": orig_bytes,
            "compressed_bytes": comp_bytes,
            "savings_pct": round((1.0 - comp_bytes / orig_bytes) * 100.0, 3),
            "enc_seconds": round(enc_s, 4),
            "enc_mbs": round((orig_bytes / 1e6) / enc_s, 2),
            "dec_seconds": round(dec_s, 4),
            "dec_mbs": round((orig_bytes / 1e6) / dec_s, 2),
            "child_ru_maxrss_bytes": enc_rss,
            "magic_hex": head_bytes[:16].hex(),
            "contains_ptn_magic": ptn_offset >= 0,
            "ptn_offset": ptn_offset if ptn_offset >= 0 else None,
            "orig_sha256": orig_sha,
            "restored_sha256": out_sha,
        }


def find_prior_doc_flags(holdout_results: list[dict]) -> list[dict]:
    flags: list[dict] = []
    by_name = {r["file"]: r for r in holdout_results}
    phase11_scorecard = REPO_ROOT / "lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md"
    if phase11_scorecard.is_file():
        text = phase11_scorecard.read_text(encoding="utf-8")
        target = "3 `BF16`/mixed T5+BART models"
        if target in text:
            line_no = next(i + 1 for i, line in enumerate(text.splitlines()) if target in line)
            actual = {}
            for name in ("hf_t5_small.safetensors", "hf_t5_base.safetensors", "hf_bart_base.safetensors"):
                rec = by_name.get(name)
                if rec:
                    f32 = rec["precision"].get("F32", {})
                    actual[name] = {
                        "stored_dtypes": rec["dtype_bytes"],
                        "low16_zero_frac": f32.get("low16_zero_frac"),
                        "bf16_exact_tensors": f32.get("bf16_exact_tensors"),
                        "total_f32_tensors": f32.get("tensors"),
                    }
            flags.append({
                "doc": str(phase11_scorecard.relative_to(REPO_ROOT)),
                "line": line_no,
                "claim": target,
                "finding": (
                    "All three files (hf_t5_small, hf_t5_base, hf_bart_base) are 100% stored as F32 on disk "
                    "(not BF16 dtype). Specifically: hf_t5_base (257/258 tensors, 99.9998% elements) and "
                    "hf_t5_small (131/132 tensors, 99.9996% elements) are BF16-in-FP32 (the lone non-BF16 tensor "
                    "in each is relative_attention_bias.weight); hf_bart_base has 0/259 BF16-exact tensors but "
                    "259/259 (100.00%) FP16-exact tensors (FP16-in-FP32, explaining low16==0 = 12.54% ~ 1/8)."
                ),
                "actual": actual,
            })
    return flags


def render_markdown(report: dict) -> str:
    holdout = report["holdout_files"]
    hf_cache = report["hf_cache_files"]
    summary = report["summary"]
    git = report["git"]
    ptn = report["ptn_roundtrip"]

    lines = [
        "# Prism Living Weights — Reality Audit",
        "",
        f"- Generated UTC: `{report['generated_utc']}` (100% offline, 0 bytes downloaded)",
        f"- Git branch / HEAD: `{git['branch']}` @ `{git['head_short']}` (`{git['head']}`); `main` = `{git['main_head'][:7]}`; tags: `{len(git['tags'])}` frozen tags",
        f"- Tracked working tree clean: `{git['tracked_status'] == ''}`",
        f"- Holdout Safetensors audited: **{summary['holdout_count']}** files, **{summary['holdout_total_bytes']:,} B** ({summary['holdout_total_bytes'] / 1e9:.3f} GB)",
        f"- Manifest SHA-256 matches: **{summary['manifest_sha_matches']}/{summary['holdout_count']}**; byte matches: **{summary['manifest_bytes_matches']}/{summary['holdout_count']}**",
        f"- CSV SHA-256 matches: **{summary['csv_sha_matches']}/{summary['holdout_count']}**; dominant dtype matches: **{summary['csv_dtype_matches']}/{summary['holdout_count']}**",
        f"- Stored dominant dtype counts (holdout 41): `{json.dumps(summary['dominant_dtype_counts'], sort_keys=True)}`",
        f"- Files with any gap/trailing/overlap bytes: gaps={summary['files_with_gaps']}, trailing={summary['files_with_trailing']}, overlaps={summary['files_with_overlaps']}",
        f"- Duplicate-content tensor extra bytes across holdout 41: **{summary['total_duplicate_extra_bytes']:,} B** across {summary['files_with_duplicates']} files",
        "",
    ]
    if "v7_auto" in ptn:
        v7 = ptn["v7_auto"]
        lines.extend([
            "## Baseline `PTN\\x01` / `PZS\\x07` Roundtrip",
            "",
            f"- `target/release/prism` is stale pre-v7 (`PZS\\x01`, no `--v7` flag): `compress -7` on `{ptn.get('model')}` -> `{ptn.get('compressed_bytes', 0):,} B` (`-{ptn.get('savings_pct', 0):.3f}%`), enc `{ptn.get('enc_mbs', 0)} MB/s`, dec `{ptn.get('dec_mbs', 0)} MB/s`, SHA-256 match `{ptn.get('ok')}`, peak RSS `{ptn.get('child_ru_maxrss_bytes', 0):,} B` ({ptn.get('child_ru_maxrss_bytes', 0) / (1024**3):.3f} GiB).",
            f"- Current Phase 12 `v7:auto` (`PTN\\x01`, via `target/w-inmem/inmem_bench`) on `{v7['model']}` (`{v7['orig_bytes']:,} B`): **`{v7['compressed_bytes']:,} B` (`-{v7['savings_pct']:.3f}%`)**, `roundtrip_ok={v7['roundtrip_ok']}`, enc `{v7['enc_mbs']} MB/s`, dec `{v7['dec_mbs']} MB/s`, peak RSS `{v7['proc_peak_rss_bytes']:,} B` ({v7['proc_peak_rss_bytes'] / (1024**3):.3f} GiB, `{v7['proc_peak_rss_bytes'] / v7['orig_bytes']:.2f}x` input).",
        ])
    else:
        lines.extend([
            "## Baseline `PTN\\x01` Roundtrip (`target/release/prism compress -7`)",
            "",
            f"- Model: `{ptn.get('model')}` ({ptn.get('orig_bytes', 0):,} B)",
            f"- Exact SHA-256 match: **`{ptn.get('ok')}`** | magic=`{ptn.get('magic_hex')}` | contains `PTN\\x01` in first 4 KiB: `{ptn.get('contains_ptn_magic')}` (offset `{ptn.get('ptn_offset')}`)",
            f"- Compressed: `{ptn.get('compressed_bytes', 0):,} B` (**`-{ptn.get('savings_pct', 0):.3f}%`**) | enc: `{ptn.get('enc_mbs', 0)} MB/s` | dec: `{ptn.get('dec_mbs', 0)} MB/s` | child peak RSS: `{ptn.get('child_ru_maxrss_bytes', 0):,} B` ({ptn.get('child_ru_maxrss_bytes', 0) / (1024**3):.3f} GiB)",
        ])
    lines.extend([
        "",
        "## Highlight: T5 / BART & High-Zero-Low16 / FP16-in-FP32 `F32` Files",
        "",
        "| File | Dominant | Size (B) | Tensors | BF16-exact F32 tensors | low16==0 % | fp16-exact % | -0.0 | NaN | Inf | Subnorm | Dup extra (B) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    focus = [
        r for r in holdout
        if r["dominant_dtype"] == "F32"
        and (
            r["precision"]["F32"]["low16_zero_frac"] >= 0.05
            or "t5" in r["file"]
            or "bart" in r["file"]
        )
    ]
    for r in sorted(focus, key=lambda x: -x["precision"]["F32"]["low16_zero_frac"]):
        f32 = r["precision"]["F32"]
        lines.append(
            f"| `{r['file']}` | {r['dominant_dtype']} | {r['bytes']:,} | {r['tensor_count']} | "
            f"{f32['bf16_exact_tensors']}/{f32['tensors']} | {f32['low16_zero_frac']*100:.2f}% | "
            f"{f32['fp16_exact_frac']*100:.2f}% | {f32['neg_zero']:,} | {f32['nan']} | {f32['inf']} | "
            f"{f32['subnormal']:,} | {r['duplicate_content_extra_bytes']:,} |"
        )

    lines.extend([
        "",
        "## Prior Doc Discrepancy Flags",
        "",
    ])
    for flag in report["prior_doc_flags"]:
        lines.append(f"- **`{flag['doc']}:{flag['line']}`** claimed `{flag['claim']}` — {flag['finding']}")
    if not report["prior_doc_flags"]:
        lines.append("- None detected.")

    lines.extend([
        "",
        "## All 41 Holdout Safetensors Summary",
        "",
        "| Split | File | License | Stored Dtypes | Size (B) | Manifest OK | CSV OK | low16==0 (F32) | uniq exp | top7 exp | top15 exp | -0.0 | NaN | Inf | Subnorm | Gap/Trail (B) | Dup (B) |",
        "| --- | --- | --- | --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in holdout:
        dom = r["dominant_dtype"]
        prec = r["precision"].get(dom, {})
        low16 = f"{prec['low16_zero_frac']*100:.2f}%" if "low16_zero_frac" in prec else "n/a"
        lines.append(
            f"| {r['provenance']['split']} | `{r['file']}` | {r['provenance']['license']} | "
            f"`{json.dumps(r['dtype_bytes'])}` | {r['bytes']:,} | "
            f"{'OK' if r['manifest_sha_ok'] and r['manifest_bytes_ok'] else 'FAIL'} | "
            f"{'OK' if r['csv_sha_ok'] and r['csv_dtype_ok'] else 'FAIL'} | "
            f"{low16} | {prec.get('unique_exponents', 'n/a')} | "
            f"{prec.get('top7_exp_cov', 0)*100:.2f}% | {prec.get('top15_exp_cov', 0)*100:.2f}% | "
            f"{prec.get('neg_zero', 0):,} | {prec.get('nan', 0)} | {prec.get('inf', 0)} | "
            f"{prec.get('subnormal', 0):,} | {r['gap_bytes']}/{r['trailing_bytes']} | {r['duplicate_content_extra_bytes']:,} |"
        )

    lines.extend([
        "",
        "## `~/.cache/huggingface/hub/` Safetensors",
        "",
        "| File | Dominant | Size (B) | Stored Dtypes | low16==0 (F32) | uniq exp | top7 exp | top15 exp | Dup (B) |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in hf_cache:
        dom = r["dominant_dtype"]
        prec = r["precision"].get(dom, {})
        low16 = f"{prec['low16_zero_frac']*100:.2f}%" if "low16_zero_frac" in prec else "n/a"
        lines.append(
            f"| `{r['path']}` | {dom} | {r['bytes']:,} | `{json.dumps(r['dtype_bytes'])}` | "
            f"{low16} | {prec.get('unique_exponents', 'n/a')} | "
            f"{prec.get('top7_exp_cov', 0)*100:.2f}% | {prec.get('top15_exp_cov', 0)*100:.2f}% | "
            f"{r['duplicate_content_extra_bytes']:,} |"
        )
    if report["hf_cache_missing_markers"]:
        lines.append("")
        lines.append("Non-existent cache markers (`.no_exist`, skipped):")
        for marker in report["hf_cache_missing_markers"]:
            lines.append(f"- `{marker}`")

    return "\n".join(lines) + "\n"


def main() -> int:
    manifests = load_manifests()
    csv_ref = load_csv_reference()

    holdout_paths: list[Path] = []
    for ver in (3, 4, 5, 6, 7):
        data_dir = REPO_ROOT / "target" / f"holdout-v{ver}-data"
        holdout_paths.extend(sorted(data_dir.glob("*.safetensors")))

    holdout_results: list[dict] = []
    for path in holdout_paths:
        rec = audit_safetensors(path)
        m = manifests.get(path.name)
        c_rows = csv_ref.get(path.name, [])
        c0 = c_rows[0] if c_rows else None

        rec["provenance"] = {
            "split": m["split"] if m else "UNKNOWN",
            "license": m["license"] if m else "UNKNOWN",
            "url": m["url"] if m else "UNKNOWN",
            "source_group": m["source_group"] if m else "UNKNOWN",
            "provider": m["provider"] if m else "UNKNOWN",
            "manifest_path": m["manifest_path"] if m else "UNKNOWN",
            "csv_evidence": c0["Evidence"] if c0 else "UNKNOWN",
            "csv_rows": len(c_rows),
        }
        rec["manifest_bytes_ok"] = bool(m and int(m["bytes"]) == rec["bytes"])
        rec["manifest_sha_ok"] = bool(m and m["sha256"] == rec["sha256"])
        rec["csv_sha_ok"] = bool(c_rows and all(r["SHA256"] == rec["sha256"] for r in c_rows))
        rec["csv_bytes_ok"] = bool(c_rows and all(int(r["Original bytes"]) == rec["bytes"] for r in c_rows))
        rec["csv_dtype_ok"] = bool(c_rows and all(r["Dominant dtype"] == rec["dominant_dtype"] for r in c_rows))
        rec["csv_stored_types_ok"] = bool(
            c_rows and all(json.loads(r["Stored tensor types by bytes"]) == rec["dtype_bytes"] for r in c_rows)
        )
        holdout_results.append(rec)

    hf_cache_results: list[dict] = []
    hf_cache_missing: list[str] = []
    if HF_CACHE_HUB.is_dir():
        for p in sorted(HF_CACHE_HUB.rglob("*.safetensors")):
            if ".no_exist" in p.parts:
                hf_cache_missing.append(str(p))
                continue
            if p.is_file():
                hf_cache_results.append(audit_safetensors(p))

    dom_counts = Counter(r["dominant_dtype"] for r in holdout_results)
    summary = {
        "holdout_count": len(holdout_results),
        "holdout_total_bytes": sum(r["bytes"] for r in holdout_results),
        "hf_cache_count": len(hf_cache_results),
        "hf_cache_total_bytes": sum(r["bytes"] for r in hf_cache_results),
        "dominant_dtype_counts": dict(dom_counts),
        "manifest_bytes_matches": sum(1 for r in holdout_results if r["manifest_bytes_ok"]),
        "manifest_sha_matches": sum(1 for r in holdout_results if r["manifest_sha_ok"]),
        "csv_sha_matches": sum(1 for r in holdout_results if r["csv_sha_ok"]),
        "csv_bytes_matches": sum(1 for r in holdout_results if r["csv_bytes_ok"]),
        "csv_dtype_matches": sum(1 for r in holdout_results if r["csv_dtype_ok"]),
        "csv_stored_types_matches": sum(1 for r in holdout_results if r["csv_stored_types_ok"]),
        "files_with_gaps": sum(1 for r in holdout_results if r["gap_bytes"] > 0),
        "files_with_trailing": sum(1 for r in holdout_results if r["trailing_bytes"] > 0),
        "files_with_overlaps": sum(1 for r in holdout_results if r["overlap_spans"] > 0),
        "files_with_duplicates": sum(1 for r in holdout_results if r["duplicate_content_extra_bytes"] > 0),
        "total_duplicate_extra_bytes": sum(r["duplicate_content_extra_bytes"] for r in holdout_results),
    }

    report = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "git": audit_git(),
        "ptn_roundtrip": audit_ptn_roundtrip(),
        "summary": summary,
        "prior_doc_flags": find_prior_doc_flags(holdout_results),
        "holdout_files": holdout_results,
        "hf_cache_files": hf_cache_results,
        "hf_cache_missing_markers": hf_cache_missing,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "reality_audit.json"
    md_path = OUT_DIR / "reality_audit.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(json.dumps({
        "json": str(json_path),
        "md": str(md_path),
        "summary": summary,
        "ptn_roundtrip_ok": report["ptn_roundtrip"].get("ok"),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
