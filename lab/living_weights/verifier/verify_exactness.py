"""Independent exactness verifier, corruption-resistance gate, and MLX baseline audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
QWEN_PATH = REPO_ROOT / "target/holdout-v4-data/hf_qwen25_05b.safetensors"
SMOLLM_PATH = REPO_ROOT / "target/holdout-v3-data/hf_smollm2_135m.safetensors"
OUT_DIR = Path(__file__).resolve().parent

DTYPE_INFO: dict[str, tuple[np.dtype, int]] = {
    "BOOL": (np.dtype("uint8"), 1),
    "U8": (np.dtype("uint8"), 1),
    "I8": (np.dtype("uint8"), 1),
    "I16": (np.dtype("uint16"), 2),
    "U16": (np.dtype("uint16"), 2),
    "F16": (np.dtype("uint16"), 2),
    "BF16": (np.dtype("uint16"), 2),
    "I32": (np.dtype("uint32"), 4),
    "U32": (np.dtype("uint32"), 4),
    "F32": (np.dtype("uint32"), 4),
    "I64": (np.dtype("uint64"), 8),
    "U64": (np.dtype("uint64"), 8),
    "F64": (np.dtype("uint64"), 8),
}

FLOAT_SPECS: dict[str, tuple[np.dtype, int, int, int]] = {
    "BF16": (np.dtype("uint16"), 0x7F80, 0x007F, 0x8000),
    "F16": (np.dtype("uint16"), 0x7C00, 0x03FF, 0x8000),
    "F32": (np.dtype("uint32"), 0x7F800000, 0x007FFFFF, 0x80000000),
}


@dataclass(frozen=True)
class ModelConfig:
    name: str
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    has_qkv_bias: bool


# Canonical architecture hyperparameters; only .safetensors weights exist offline.
QWEN25_05B_CFG = ModelConfig(
    name="qwen2.5-0.5b",
    hidden_size=896,
    num_layers=24,
    num_heads=14,
    num_kv_heads=2,
    head_dim=64,
    intermediate_size=4864,
    vocab_size=151936,
    rms_norm_eps=1e-6,
    rope_theta=1_000_000.0,
    has_qkv_bias=True,
)

SMOLLM2_135M_CFG = ModelConfig(
    name="smollm2-135m",
    hidden_size=576,
    num_layers=30,
    num_heads=9,
    num_kv_heads=3,
    head_dim=64,
    intermediate_size=1536,
    vocab_size=49152,
    rms_norm_eps=1e-5,
    rope_theta=100_000.0,
    has_qkv_bias=False,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_safetensors_header(path: Path) -> tuple[bytes, dict, int]:
    """Return raw JSON header bytes, parsed dict, and payload start byte offset."""
    file_size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated header length")
        header_len = int.from_bytes(prefix, "little")
        if 8 + header_len > file_size:
            raise ValueError(f"{path}: header length {header_len} exceeds file size {file_size}")
        raw_header = f.read(header_len)
    return raw_header, json.loads(raw_header), 8 + header_len


def _header_gaps_and_aliases(header: dict, payload_len: int) -> tuple[list[tuple[int, int]], list[tuple[str, str]]]:
    spans = sorted(
        (int(info["data_offsets"][0]), int(info["data_offsets"][1]), name)
        for name, info in header.items()
        if name != "__metadata__"
    )
    gaps: list[tuple[int, int]] = []
    aliases: list[tuple[str, str]] = []
    cursor = 0
    prev_span: tuple[int, int, str] | None = None
    for start, end, name in spans:
        if start > cursor:
            gaps.append((cursor, start))
        if prev_span is not None and start < prev_span[1]:
            aliases.append((prev_span[2], name))
        cursor = max(cursor, end)
        prev_span = (start, end, name)
    if cursor < payload_len:
        gaps.append((cursor, payload_len))
    return gaps, aliases


def verify_safetensors_files(ref_path: Path, cand_path: Path) -> dict:
    """Verify byte-for-byte archive equivalence including JSON header, ordering, metadata, and gaps."""
    ref_size = ref_path.stat().st_size
    cand_size = cand_path.stat().st_size
    ref_sha = sha256_file(ref_path)
    cand_sha = sha256_file(cand_path)
    exact_file = ref_size == cand_size and ref_sha == cand_sha

    ref_raw_hdr, ref_hdr, ref_off = parse_safetensors_header(ref_path)
    ref_gaps, ref_aliases = _header_gaps_and_aliases(ref_hdr, ref_size - ref_off)
    header_parse_error: str | None = None
    try:
        cand_raw_hdr, cand_hdr, cand_off = parse_safetensors_header(cand_path)
        cand_gaps, cand_aliases = _header_gaps_and_aliases(cand_hdr, cand_size - cand_off)
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
        cand_raw_hdr, cand_hdr, cand_gaps, cand_aliases = b"", {}, [], []
        header_parse_error = f"{type(exc).__name__}: {exc}"

    first_diff_offset: int | None = None
    if not exact_file:
        with ref_path.open("rb") as fr, cand_path.open("rb") as fc:
            pos = 0
            while True:
                a = fr.read(4 * 1024 * 1024)
                b = fc.read(4 * 1024 * 1024)
                if a != b:
                    min_len = min(len(a), len(b))
                    diff_idx = next((i for i in range(min_len) if a[i] != b[i]), min_len)
                    first_diff_offset = pos + diff_idx
                    break
                if not a:
                    break
                pos += len(a)

    return {
        "passed": exact_file,
        "verdict": "BIT_IDENTICAL" if exact_file else "MISMATCH",
        "ref_bytes": ref_size,
        "cand_bytes": cand_size,
        "ref_sha256": ref_sha,
        "cand_sha256": cand_sha,
        "header_parse_error": header_parse_error,
        "header_bytes_identical": ref_raw_hdr == cand_raw_hdr,
        "key_order_identical": list(ref_hdr.keys()) == list(cand_hdr.keys()),
        "metadata_identical": ref_hdr.get("__metadata__") == cand_hdr.get("__metadata__"),
        "ref_gaps": ref_gaps,
        "cand_gaps": cand_gaps,
        "ref_aliases": ref_aliases,
        "cand_aliases": cand_aliases,
        "first_diff_offset": first_diff_offset,
    }


def _mx_to_raw_bits(arr: mx.array) -> tuple[np.ndarray, str]:
    dtype_map = {
        mx.bfloat16: (mx.uint16, "BF16"),
        mx.float16: (mx.uint16, "F16"),
        mx.float32: (mx.uint32, "F32"),
        mx.uint8: (mx.uint8, "U8"),
        mx.int8: (mx.uint8, "I8"),
        mx.uint16: (mx.uint16, "U16"),
        mx.int16: (mx.uint16, "I16"),
        mx.uint32: (mx.uint32, "U32"),
        mx.int32: (mx.uint32, "I32"),
        mx.uint64: (mx.uint64, "U64"),
        mx.int64: (mx.uint64, "I64"),
    }
    if arr.dtype not in dtype_map:
        raise ValueError(f"Unsupported mx dtype for raw-bit comparison: {arr.dtype}")
    view_dtype, label = dtype_map[arr.dtype]
    return np.array(arr.view(view_dtype), copy=False), label


def _bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _bits_to_float64(bits: np.ndarray, dtype_label: str) -> np.ndarray:
    if dtype_label == "BF16":
        return _bf16_bits_to_f32(bits).astype(np.float64)
    if dtype_label == "F16":
        return bits.view(np.float16).astype(np.float64)
    if dtype_label == "F32":
        return bits.view(np.float32).astype(np.float64)
    raise ValueError(f"Not a supported float dtype: {dtype_label}")


def _monotonic_int_for_ulp(bits: np.ndarray, dtype_label: str) -> np.ndarray:
    """Map finite float bits to value-ordered signed ints; -0.0 and +0.0 both map to 0."""
    _, _, _, sign_mask = FLOAT_SPECS[dtype_label]
    if dtype_label == "F32":
        signed = bits.astype(np.int64)
        mask = np.uint32(0x7FFFFFFF)
    else:
        signed = bits.astype(np.int32)
        mask = np.uint16(0x7FFF)
    mag = (bits & mask).astype(signed.dtype)
    is_neg = (bits & sign_mask) != 0
    return np.where(is_neg, -mag, mag)


def _count_float_classes(bits: np.ndarray, dtype_label: str) -> dict[str, int]:
    _, exp_mask, mant_mask, sign_mask = FLOAT_SPECS[dtype_label]
    exp = bits & exp_mask
    mant = bits & mant_mask
    is_neg = (bits & sign_mask) != 0
    return {
        "neg_zero": int(np.count_nonzero(is_neg & (exp == 0) & (mant == 0))),
        "nan": int(np.count_nonzero((exp == exp_mask) & (mant != 0))),
        "pos_inf": int(np.count_nonzero(~is_neg & (exp == exp_mask) & (mant == 0))),
        "neg_inf": int(np.count_nonzero(is_neg & (exp == exp_mask) & (mant == 0))),
        "subnormal": int(np.count_nonzero((exp == 0) & (mant != 0))),
    }


def compare_tensor_bits(ref_bits: np.ndarray, cand_bits: np.ndarray, dtype_label: str) -> dict:
    """Strict raw-bit comparison distinguishing -0.0, NaN payloads, Infs, and subnormals."""
    if ref_bits.shape != cand_bits.shape or ref_bits.dtype != cand_bits.dtype:
        return {
            "passed": False,
            "verdict": "MISMATCH",
            "reason": f"shape/dtype mismatch: {ref_bits.shape}/{ref_bits.dtype} vs {cand_bits.shape}/{cand_bits.dtype}",
        }
    diff_mask = ref_bits != cand_bits
    n_bit_diffs = int(np.count_nonzero(diff_mask))
    result: dict = {
        "passed": n_bit_diffs == 0,
        "verdict": "BIT_IDENTICAL" if n_bit_diffs == 0 else "MISMATCH",
        "dtype": dtype_label,
        "shape": list(ref_bits.shape),
        "n_elements": int(ref_bits.size),
        "n_bit_diffs": n_bit_diffs,
    }
    if dtype_label in FLOAT_SPECS:
        result["ref_specials"] = _count_float_classes(ref_bits, dtype_label)
    if n_bit_diffs == 0:
        return result

    a = ref_bits[diff_mask]
    b = cand_bits[diff_mask]
    flat_idx = int(np.flatnonzero(diff_mask)[0])
    result["first_diff"] = {
        "flat_index": flat_idx,
        "ref_hex": hex(int(ref_bits.flat[flat_idx])),
        "cand_hex": hex(int(cand_bits.flat[flat_idx])),
    }
    if dtype_label in FLOAT_SPECS:
        _, exp_mask, mant_mask, sign_mask = FLOAT_SPECS[dtype_label]
        mag_mask = exp_mask | mant_mask
        a_nan = ((a & exp_mask) == exp_mask) & ((a & mant_mask) != 0)
        b_nan = ((b & exp_mask) == exp_mask) & ((b & mant_mask) != 0)
        signed_zero = ((a & mag_mask) == 0) & ((b & mag_mask) == 0) & (a != b)
        result["n_signed_zero_flips"] = int(np.count_nonzero(signed_zero))
        result["n_nan_payload_diffs"] = int(np.count_nonzero(a_nan & b_nan))
        result["n_nan_vs_non_nan"] = int(np.count_nonzero(a_nan ^ b_nan))
        both_finite = (((a & exp_mask) != exp_mask) & ((b & exp_mask) != exp_mask))
        if np.any(both_finite):
            fa = _bits_to_float64(a[both_finite], dtype_label)
            fb = _bits_to_float64(b[both_finite], dtype_label)
            ulp = np.abs(
                _monotonic_int_for_ulp(a[both_finite], dtype_label)
                - _monotonic_int_for_ulp(b[both_finite], dtype_label)
            )
            result["max_abs_diff"] = float(np.max(np.abs(fa - fb)))
            result["max_ulp_diff"] = int(np.max(ulp))
        else:
            result["max_abs_diff"] = None
            result["max_ulp_diff"] = None
        result["n_inf_mismatches"] = int(
            np.count_nonzero(
                (((a & exp_mask) == exp_mask) & ~a_nan) | (((b & exp_mask) == exp_mask) & ~b_nan)
            )
        )
    return result


def verify_safetensors_weights(ref_path: Path, cand_path: Path) -> dict:
    """Compare every tensor's raw bits, dtype, shape, ordering, and offset aliasing."""
    _, ref_hdr, ref_off = parse_safetensors_header(ref_path)
    try:
        _, cand_hdr, cand_off = parse_safetensors_header(cand_path)
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
        return {"passed": False, "verdict": "MISMATCH", "header_parse_error": f"{type(exc).__name__}: {exc}"}
    ref_names = [k for k in ref_hdr if k != "__metadata__"]
    cand_names = [k for k in cand_hdr if k != "__metadata__"]

    mismatches: dict[str, dict] = {}
    if set(ref_names) != set(cand_names):
        return {
            "passed": False,
            "verdict": "MISMATCH",
            "missing_in_cand": sorted(set(ref_names) - set(cand_names)),
            "extra_in_cand": sorted(set(cand_names) - set(ref_names)),
        }

    total_elements = 0
    total_bit_diffs = 0
    with ref_path.open("rb") as fr, cand_path.open("rb") as fc:
        for name in ref_names:
            ri, ci = ref_hdr[name], cand_hdr[name]
            if ri["dtype"] != ci["dtype"] or ri["shape"] != ci["shape"]:
                mismatches[name] = {"reason": "header mismatch", "ref": ri, "cand": ci}
                continue
            np_dtype, elem_size = DTYPE_INFO[ri["dtype"]]
            rs, re = ri["data_offsets"]
            cs, ce = ci["data_offsets"]
            fr.seek(ref_off + rs)
            fc.seek(cand_off + cs)
            ref_raw = fr.read(re - rs)
            cand_raw = fc.read(ce - cs)
            if len(ref_raw) != len(cand_raw) or len(ref_raw) % elem_size != 0:
                mismatches[name] = {"reason": "byte length mismatch", "ref": len(ref_raw), "cand": len(cand_raw)}
                continue
            ref_arr = np.frombuffer(ref_raw, dtype=np_dtype)
            cand_arr = np.frombuffer(cand_raw, dtype=np_dtype)
            total_elements += int(ref_arr.size)
            cmp = compare_tensor_bits(ref_arr, cand_arr, ri["dtype"])
            if not cmp["passed"]:
                mismatches[name] = cmp
                total_bit_diffs += cmp["n_bit_diffs"]

    _, ref_aliases = _header_gaps_and_aliases(ref_hdr, ref_path.stat().st_size - ref_off)
    _, cand_aliases = _header_gaps_and_aliases(cand_hdr, cand_path.stat().st_size - cand_off)
    passed = not mismatches and ref_aliases == cand_aliases
    return {
        "passed": passed,
        "verdict": "BIT_IDENTICAL" if passed else "MISMATCH",
        "n_tensors": len(ref_names),
        "total_elements": total_elements,
        "total_bit_diffs": total_bit_diffs,
        "aliases_match": ref_aliases == cand_aliases,
        "key_order_match": ref_names == cand_names,
        "mismatches": mismatches,
    }


def _sampled_token_from_logits(logits_1d_f64: np.ndarray, seed: int, temperature: float = 0.8) -> int:
    scaled = logits_1d_f64 / temperature
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    rng = np.random.default_rng(seed)
    return int(rng.choice(probs.shape[0], p=probs))


def compare_logits(
    ref_logits: mx.array | np.ndarray,
    cand_logits: mx.array | np.ndarray,
    *,
    dtype_label: str | None = None,
    weights_bit_exact: bool = False,
    sample_seed: int = 20261221,
) -> dict:
    """Compare FULL next-token logit vectors at every [batch, seq, vocab] position."""
    if isinstance(ref_logits, mx.array):
        ref_bits, ref_lbl = _mx_to_raw_bits(ref_logits)
    else:
        if dtype_label is None:
            raise ValueError("dtype_label is required for numpy logit inputs")
        ref_bits, ref_lbl = ref_logits, dtype_label

    if isinstance(cand_logits, mx.array):
        cand_bits, cand_lbl = _mx_to_raw_bits(cand_logits)
    else:
        if dtype_label is None:
            raise ValueError("dtype_label is required for numpy logit inputs")
        cand_bits, cand_lbl = cand_logits, dtype_label

    if ref_lbl != cand_lbl or ref_bits.shape != cand_bits.shape:
        return {
            "passed_bit_identical": False,
            "verdict": "MISMATCH",
            "reason": f"shape/dtype mismatch: {ref_bits.shape}/{ref_lbl} vs {cand_bits.shape}/{cand_lbl}",
        }

    bit_cmp = compare_tensor_bits(ref_bits, cand_bits, ref_lbl)
    ref_2d = _bits_to_float64(ref_bits, ref_lbl).reshape(-1, ref_bits.shape[-1])
    cand_2d = _bits_to_float64(cand_bits, cand_lbl).reshape(-1, cand_bits.shape[-1])
    n_positions = ref_2d.shape[0]

    if bit_cmp["passed"]:
        return {
            "passed_bit_identical": True,
            "verdict": "BIT_IDENTICAL",
            "dtype": ref_lbl,
            "shape": list(ref_bits.shape),
            "n_positions": n_positions,
            "vocab_size": int(ref_bits.shape[-1]),
            "n_bit_diffs": 0,
            "max_abs_diff": 0.0,
            "max_rel_diff": 0.0,
            "max_ulp_diff": 0,
            "min_cosine_sim": 1.0,
            "top1_agree_rate": 1.0,
            "top5_agree_rate": 1.0,
            "greedy_all_match": True,
            "sampled_all_match": True,
        }

    finite_mask = np.isfinite(ref_2d) & np.isfinite(cand_2d)
    if np.any(finite_mask):
        abs_diff = np.abs(ref_2d[finite_mask] - cand_2d[finite_mask])
        denom = np.maximum(np.abs(ref_2d[finite_mask]), 1e-30)
        max_abs = float(np.max(abs_diff))
        max_rel = float(np.max(abs_diff / denom))
    else:
        max_abs = float("nan")
        max_rel = float("nan")

    cos_sims: list[float] = []
    top1_hits = 0
    top5_hits = 0
    sample_hits = 0
    for pos in range(n_positions):
        rv, cv = ref_2d[pos], cand_2d[pos]
        if np.all(np.isfinite(rv)) and np.all(np.isfinite(cv)):
            rn = float(np.linalg.norm(rv))
            cn = float(np.linalg.norm(cv))
            cos_sims.append(float(np.dot(rv, cv) / (rn * cn)) if rn > 0 and cn > 0 else float(rn == cn))
            top1_hits += int(np.argmax(rv) == np.argmax(cv))
            r5 = set(np.argpartition(rv, -5)[-5:].tolist())
            c5 = set(np.argpartition(cv, -5)[-5:].tolist())
            top5_hits += int(r5 == c5)
            sample_hits += int(
                _sampled_token_from_logits(rv, sample_seed + pos)
                == _sampled_token_from_logits(cv, sample_seed + pos)
            )
        else:
            cos_sims.append(float("nan"))

    verdict = "LOSSLESS_STORAGE_NON_IDENTICAL_EXECUTION" if weights_bit_exact else "MISMATCH"
    return {
        "passed_bit_identical": False,
        "verdict": verdict,
        "dtype": ref_lbl,
        "shape": list(ref_bits.shape),
        "n_positions": n_positions,
        "vocab_size": int(ref_bits.shape[-1]),
        "n_bit_diffs": bit_cmp["n_bit_diffs"],
        "n_signed_zero_flips": bit_cmp.get("n_signed_zero_flips", 0),
        "n_nan_payload_diffs": bit_cmp.get("n_nan_payload_diffs", 0),
        "n_nan_vs_non_nan": bit_cmp.get("n_nan_vs_non_nan", 0),
        "n_inf_mismatches": bit_cmp.get("n_inf_mismatches", 0),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "max_ulp_diff": bit_cmp.get("max_ulp_diff"),
        "min_cosine_sim": float(np.min(cos_sims)) if cos_sims else float("nan"),
        "top1_agree_rate": top1_hits / n_positions,
        "top5_agree_rate": top5_hits / n_positions,
        "greedy_all_match": top1_hits == n_positions,
        "sampled_all_match": sample_hits == n_positions,
        "first_diff": bit_cmp.get("first_diff"),
    }


def verify_corruption_resistance(
    encoded: bytes,
    decode_fn: Callable[[bytes], bytes],
    expected_plain: bytes,
    field_offsets: dict[str, int],
) -> dict:
    """Flip 1 bit in each named section, truncate, and append garbage; every mutant must be rejected."""
    results: dict[str, dict] = {}
    all_rejected = True

    def check_case(label: str, mutated: bytes) -> None:
        nonlocal all_rejected
        try:
            out = decode_fn(mutated)
        except Exception as exc:
            results[label] = {"rejected": True, "error": f"{type(exc).__name__}: {exc}"}
            return
        all_rejected = False
        results[label] = {
            "rejected": False,
            "returned_expected": out == expected_plain,
            "returned_len": len(out),
        }

    for field, offset in field_offsets.items():
        if not (0 <= offset < len(encoded)):
            raise ValueError(f"field offset {field}={offset} out of range for len={len(encoded)}")
        buf = bytearray(encoded)
        buf[offset] ^= 0x01
        check_case(f"bitflip_{field}", bytes(buf))

    for frac_name, cut in [
        ("trunc_0", 0),
        ("trunc_4", min(4, len(encoded) - 1)),
        ("trunc_half", len(encoded) // 2),
        ("trunc_minus_1", len(encoded) - 1),
    ]:
        check_case(frac_name, encoded[:cut])

    check_case("trailing_byte", encoded + b"\x00")
    return {"passed": all_rejected, "n_cases": len(results), "cases": results}


def _reference_toy_encode(raw: bytes) -> tuple[bytes, dict[str, int]]:
    """Minimal framed payload with CRC32 solely to self-test verify_corruption_resistance."""
    import zlib

    magic = b"VF1\x00"
    index = len(raw).to_bytes(4, "little")
    # Placeholder sections mirroring header/index/palette/exp/mant/escape/checksum layout.
    sections = b"\x01\x02\x03\x04" + raw
    body = magic + index + sections
    crc = zlib.crc32(body).to_bytes(4, "little")
    offsets = {
        "header": 0,
        "index": 4,
        "palette": 8,
        "exponent_stream": 9,
        "mantissa_stream": 10,
        "escape_stream": 11,
        "checksum": len(body),
    }
    return body + crc, offsets


def _reference_toy_decode(blob: bytes, *, enforce_checksum: bool = True) -> bytes:
    import zlib

    if len(blob) < 16 or blob[:4] != b"VF1\x00":
        raise ValueError("bad magic or truncated")
    body, stored_crc = blob[:-4], int.from_bytes(blob[-4:], "little")
    if enforce_checksum and (zlib.crc32(body) & 0xFFFFFFFF) != stored_crc:
        raise ValueError("checksum mismatch")
    length = int.from_bytes(body[4:8], "little")
    if body[8:12] != b"\x01\x02\x03\x04":
        raise ValueError("section tag mismatch")
    payload = body[12:]
    if len(payload) != length:
        raise ValueError("length mismatch")
    return payload


def _forward_block(
    x: mx.array,
    weights: dict[str, mx.array],
    prefix: str,
    cfg: ModelConfig,
    offset: int = 0,
) -> mx.array:
    h = mx.fast.rms_norm(x, weights[f"{prefix}input_layernorm.weight"], cfg.rms_norm_eps)
    bsz, seq_len, _ = h.shape
    q = mx.matmul(h, weights[f"{prefix}self_attn.q_proj.weight"].T)
    k = mx.matmul(h, weights[f"{prefix}self_attn.k_proj.weight"].T)
    v = mx.matmul(h, weights[f"{prefix}self_attn.v_proj.weight"].T)
    if cfg.has_qkv_bias:
        q = q + weights[f"{prefix}self_attn.q_proj.bias"]
        k = k + weights[f"{prefix}self_attn.k_proj.bias"]
        v = v + weights[f"{prefix}self_attn.v_proj.bias"]

    q = q.reshape(bsz, seq_len, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
    k = k.reshape(bsz, seq_len, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
    v = v.reshape(bsz, seq_len, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
    q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
    k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
    mask = "causal" if seq_len > 1 else None
    attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim**-0.5, mask=mask)
    attn = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, cfg.hidden_size)
    x = x + mx.matmul(attn, weights[f"{prefix}self_attn.o_proj.weight"].T)

    m = mx.fast.rms_norm(x, weights[f"{prefix}post_attention_layernorm.weight"], cfg.rms_norm_eps)
    gate = mx.matmul(m, weights[f"{prefix}mlp.gate_proj.weight"].T)
    up = mx.matmul(m, weights[f"{prefix}mlp.up_proj.weight"].T)
    silu_gate = gate * mx.sigmoid(gate)
    down = mx.matmul(silu_gate * up, weights[f"{prefix}mlp.down_proj.weight"].T)
    return x + down


def forward_model_logits(tokens: mx.array, weights: dict[str, mx.array], cfg: ModelConfig) -> mx.array:
    embed = weights["model.embed_tokens.weight"]
    x = embed[tokens]
    for idx in range(cfg.num_layers):
        x = _forward_block(x, weights, f"model.layers.{idx}.", cfg)
    x = mx.fast.rms_norm(x, weights["model.norm.weight"], cfg.rms_norm_eps)
    return mx.matmul(x, embed.T)


def run_self_test() -> dict:
    """Prove the verifier fails loudly on 1-bit weight, logit, file, and compressed-stream corruptions."""
    checks: dict[str, dict] = {}

    # 1. Single bit / 1-ULP flip in a single weight tensor.
    w_ref = np.array([0x3F80, 0x0000, 0x7FC0, 0x0001], dtype=np.uint16)
    w_ulp = w_ref.copy()
    w_ulp[0] ^= 0x0001
    c_ulp = compare_tensor_bits(w_ref, w_ulp, "BF16")
    checks["weight_1ulp_detected"] = {"passed": not c_ulp["passed"] and c_ulp["max_ulp_diff"] == 1, "detail": c_ulp}

    w_nzero = w_ref.copy()
    w_nzero[1] = 0x8000
    c_nzero = compare_tensor_bits(w_ref, w_nzero, "BF16")
    checks["weight_neg_zero_detected"] = {
        "passed": not c_nzero["passed"] and c_nzero["n_signed_zero_flips"] == 1,
        "detail": c_nzero,
    }

    w_nan = w_ref.copy()
    w_nan[2] = 0x7FC1
    c_nan = compare_tensor_bits(w_ref, w_nan, "BF16")
    checks["weight_nan_payload_detected"] = {
        "passed": not c_nan["passed"] and c_nan["n_nan_payload_diffs"] == 1,
        "detail": c_nan,
    }

    # 2. Single 1-ULP / 1-bit perturbation in ONE logit entry out of 151,936.
    rng = np.random.default_rng(7)
    logits_f32 = rng.standard_normal((1, 1, 151936), dtype=np.float32)
    logits_bf16 = (logits_f32.view(np.uint32) >> 16).astype(np.uint16)
    logits_pert = logits_bf16.copy()
    logits_pert[0, 0, 123456] ^= 0x0001
    lc_bf16 = compare_logits(logits_bf16, logits_pert, dtype_label="BF16", weights_bit_exact=True)
    checks["logit_1bit_in_151936_bf16_caught"] = {
        "passed": (
            not lc_bf16["passed_bit_identical"]
            and lc_bf16["n_bit_diffs"] == 1
            and lc_bf16["verdict"] == "LOSSLESS_STORAGE_NON_IDENTICAL_EXECUTION"
        ),
        "detail": lc_bf16,
    }

    logits_f32_pert = logits_f32.view(np.uint32).copy()
    logits_f32_pert[0, 0, 99999] ^= 0x0001
    lc_f32 = compare_logits(logits_f32.view(np.uint32), logits_f32_pert, dtype_label="F32", weights_bit_exact=False)
    checks["logit_1ulp_in_151936_f32_caught"] = {
        "passed": not lc_f32["passed_bit_identical"] and lc_f32["n_bit_diffs"] == 1 and lc_f32["verdict"] == "MISMATCH",
        "detail": lc_f32,
    }

    # 3. Single-byte corruption in a real safetensors clone (header and payload).
    with tempfile.TemporaryDirectory() as tmp:
        src = SMOLLM_PATH
        hdr_mut = Path(tmp) / "hdr_mut.safetensors"
        pay_mut = Path(tmp) / "pay_mut.safetensors"
        data = bytearray(src.read_bytes())
        data_hdr = bytearray(data)
        data_hdr[16] ^= 0x01
        hdr_mut.write_bytes(data_hdr)
        data_pay = bytearray(data)
        data_pay[-1] ^= 0x01
        pay_mut.write_bytes(data_pay)
        f_ok = verify_safetensors_files(src, src)
        f_hdr = verify_safetensors_files(src, hdr_mut)
        f_pay = verify_safetensors_files(src, pay_mut)
        w_pay = verify_safetensors_weights(src, pay_mut)
        checks["safetensors_exact_self_pass"] = {"passed": f_ok["passed"], "detail": {"sha": f_ok["ref_sha256"]}}
        checks["safetensors_header_flip_caught"] = {"passed": not f_hdr["passed"], "detail": f_hdr["first_diff_offset"]}
        checks["safetensors_payload_flip_caught"] = {
            "passed": not f_pay["passed"] and not w_pay["passed"],
            "detail": {"file_diff": f_pay["first_diff_offset"], "weight_diffs": w_pay["total_bit_diffs"]},
        }

    # 4. Corruption-resistance harness itself: passes strict decoder, catches lax decoder.
    sample = bytes(range(256))
    enc, offsets = _reference_toy_encode(sample)
    strict_res = verify_corruption_resistance(enc, _reference_toy_decode, sample, offsets)
    lax_res = verify_corruption_resistance(
        enc, lambda b: _reference_toy_decode(b, enforce_checksum=False), sample, offsets
    )
    checks["corruption_gate_accepts_strict"] = {"passed": strict_res["passed"], "n_cases": strict_res["n_cases"]}
    checks["corruption_gate_catches_lax_checksum"] = {
        "passed": (not lax_res["passed"]) and (not lax_res["cases"]["bitflip_checksum"]["rejected"]),
        "detail": lax_res["cases"]["bitflip_checksum"],
    }

    # 5. Live 1-ULP weight flips inside a real Qwen2.5-0.5B block:
    # (a) 1-ULP flip in input_layernorm propagates loudly through block output;
    # (b) 1-ULP flip in q_proj[0,0] may be absorbed by BF16 block rounding, proving why
    #     weight-level raw-bit checks AND logit checks are both mandatory.
    qwen_w = mx.load(str(QWEN_PATH))
    x = mx.random.normal((1, 4, QWEN25_05B_CFG.hidden_size), key=mx.random.key(0)).astype(mx.bfloat16)
    out_ref = _forward_block(x, qwen_w, "model.layers.0.", QWEN25_05B_CFG)
    mx.eval(out_ref)

    ln_key = "model.layers.0.input_layernorm.weight"
    ln_np = np.array(qwen_w[ln_key].view(mx.uint16), copy=True)
    ln_np[56] ^= 0x0001
    qwen_ln_mut = dict(qwen_w)
    qwen_ln_mut[ln_key] = mx.array(ln_np).view(mx.bfloat16)
    out_ln_mut = _forward_block(x, qwen_ln_mut, "model.layers.0.", QWEN25_05B_CFG)
    mx.eval(out_ln_mut)
    ln_blk_cmp = compare_logits(out_ref, out_ln_mut)
    checks["qwen_block_1ulp_layernorm_flip_caught"] = {
        "passed": not ln_blk_cmp["passed_bit_identical"],
        "detail": ln_blk_cmp,
    }

    qp_key = "model.layers.0.self_attn.q_proj.weight"
    qp_ref_np = np.array(qwen_w[qp_key].view(mx.uint16), copy=False)
    qp_mut_np = qp_ref_np.copy()
    qp_mut_np[0, 0] ^= 0x0001
    qp_bit_cmp = compare_tensor_bits(qp_ref_np, qp_mut_np, "BF16")
    checks["qwen_qproj_1bit_weight_audit_caught"] = {
        "passed": not qp_bit_cmp["passed"] and qp_bit_cmp["n_bit_diffs"] == 1,
        "detail": qp_bit_cmp,
    }

    all_passed = all(item["passed"] for item in checks.values())
    return {"passed": all_passed, "checks": checks}


def _run_worker_to_file(mode: str, shape_spec: str, out_npy: Path) -> str:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    proc = subprocess.run(
        [sys.executable, __file__, "--dump-baseline", mode, shape_spec, str(out_npy)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def dump_baseline_tensor(mode: str, shape_spec: str, out_npy: Path) -> None:
    if mode == "matmul":
        b, k, n = (int(v) for v in shape_spec.split("x"))
        x = mx.random.normal((b, k), key=mx.random.key(11)).astype(mx.bfloat16)
        w = mx.random.normal((n, k), key=mx.random.key(22)).astype(mx.bfloat16)
        y = mx.matmul(x, w.T)
    elif mode == "qwen_block":
        b, s = (int(v) for v in shape_spec.split("x"))
        w = mx.load(str(QWEN_PATH))
        x = mx.random.normal((b, s, QWEN25_05B_CFG.hidden_size), key=mx.random.key(33)).astype(mx.bfloat16)
        y = _forward_block(x, w, "model.layers.0.", QWEN25_05B_CFG)
    elif mode in ("qwen_model", "smollm_model"):
        b, s = (int(v) for v in shape_spec.split("x"))
        path, cfg = (QWEN_PATH, QWEN25_05B_CFG) if mode == "qwen_model" else (SMOLLM_PATH, SMOLLM2_135M_CFG)
        w = mx.load(str(path))
        toks = mx.random.randint(0, cfg.vocab_size, (b, s), key=mx.random.key(44))
        y = forward_model_logits(toks, w, cfg)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    mx.eval(y)
    mx.synchronize()
    bits, lbl = _mx_to_raw_bits(y)
    np.save(out_npy, bits)
    print(json.dumps({"dtype": lbl, "sha256": hashlib.sha256(bits.tobytes()).hexdigest(), "shape": list(bits.shape)}))


def run_baseline_audit(n_repeats: int = 3, n_processes: int = 3) -> dict:
    """Measure stock MLX BF16 self-reproducibility across repeated calls and fresh processes."""
    cases = [
        ("matmul", "1x896x896"),
        ("matmul", "1x896x4864"),
        ("matmul", "1x4864x896"),
        ("matmul", "1x896x151936"),
        ("matmul", "4x896x4864"),
        ("matmul", "32x896x4864"),
        ("qwen_block", "1x1"),
        ("qwen_block", "1x128"),
        ("qwen_block", "4x32"),
        ("qwen_model", "1x1"),
        ("qwen_model", "1x16"),
        ("qwen_model", "1x128"),
        ("qwen_model", "2x16"),
        ("smollm_model", "1x16"),
        ("smollm_model", "2x16"),
    ]
    report: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_info": mx.device_info(),
        "is_nax_available": bool(mx.metal.is_nax_available()),
        "mlx_version": mx.__version__,
        "python_version": platform.python_version(),
        "macos_version": platform.mac_ver()[0],
        "n_in_process_repeats": n_repeats,
        "n_fresh_processes": n_processes,
        "cases": [],
    }

    qwen_w = mx.load(str(QWEN_PATH))
    smollm_w = mx.load(str(SMOLLM_PATH))

    with tempfile.TemporaryDirectory() as tmp:
        for mode, spec in cases:
            in_proc_arrays: list[tuple[np.ndarray, str]] = []
            for _ in range(n_repeats):
                if mode == "matmul":
                    b, k, n = (int(v) for v in spec.split("x"))
                    x = mx.random.normal((b, k), key=mx.random.key(11)).astype(mx.bfloat16)
                    w = mx.random.normal((n, k), key=mx.random.key(22)).astype(mx.bfloat16)
                    y = mx.matmul(x, w.T)
                elif mode == "qwen_block":
                    b, s = (int(v) for v in spec.split("x"))
                    x = mx.random.normal((b, s, QWEN25_05B_CFG.hidden_size), key=mx.random.key(33)).astype(mx.bfloat16)
                    y = _forward_block(x, qwen_w, "model.layers.0.", QWEN25_05B_CFG)
                else:
                    b, s = (int(v) for v in spec.split("x"))
                    w_map, cfg = (qwen_w, QWEN25_05B_CFG) if mode == "qwen_model" else (smollm_w, SMOLLM2_135M_CFG)
                    toks = mx.random.randint(0, cfg.vocab_size, (b, s), key=mx.random.key(44))
                    y = forward_model_logits(toks, w_map, cfg)
                mx.eval(y)
                mx.synchronize()
                in_proc_arrays.append(_mx_to_raw_bits(y))

            ref_bits, lbl = in_proc_arrays[0]
            in_proc_diffs = [
                compare_logits(ref_bits, arr, dtype_label=lbl) if mode != "matmul" else compare_tensor_bits(ref_bits, arr, lbl)
                for arr, _ in in_proc_arrays[1:]
            ]
            in_proc_exact = all(
                d.get("passed_bit_identical", d.get("passed", False)) for d in in_proc_diffs
            )

            proc_hashes: list[str] = []
            proc_diffs: list[dict] = []
            for pidx in range(n_processes):
                npy_path = Path(tmp) / f"{mode}_{spec}_{pidx}.npy"
                meta = json.loads(_run_worker_to_file(mode, spec, npy_path))
                proc_hashes.append(meta["sha256"])
                cand_bits = np.load(npy_path)
                diff = compare_logits(ref_bits, cand_bits, dtype_label=lbl) if mode != "matmul" else compare_tensor_bits(ref_bits, cand_bits, lbl)
                if not diff.get("passed_bit_identical", diff.get("passed", False)):
                    proc_diffs.append({"proc_idx": pidx, "diff": diff})

            # Also check greedy vs fresh process consistency on 2D+ logits.
            cross_proc_exact = len(proc_diffs) == 0
            entry = {
                "mode": mode,
                "shape": spec,
                "dtype": lbl,
                "output_shape": list(ref_bits.shape),
                "in_process_bit_identical": in_proc_exact,
                "cross_process_bit_identical": cross_proc_exact,
                "unique_hashes": sorted(set(proc_hashes)),
                "in_process_diffs": [d for d in in_proc_diffs if not d.get("passed_bit_identical", d.get("passed", False))],
                "cross_process_diffs": proc_diffs,
            }
            report["cases"].append(entry)

    # Also test matmul batch-invariance (batch=1 row vs same row inside batch=32) for diagnostic insight.
    x32 = mx.random.normal((32, 896), key=mx.random.key(99)).astype(mx.bfloat16)
    w = mx.random.normal((4864, 896), key=mx.random.key(100)).astype(mx.bfloat16)
    y_b1 = mx.matmul(x32[:1], w.T)
    y_b32 = mx.matmul(x32, w.T)[:1]
    mx.eval(y_b1, y_b32)
    b1_bits, b1_lbl = _mx_to_raw_bits(y_b1)
    b32_bits, _ = _mx_to_raw_bits(y_b32)
    report["batch1_vs_batch32_row0"] = compare_tensor_bits(b1_bits, b32_bits, b1_lbl)

    report["all_in_process_bit_identical"] = all(c["in_process_bit_identical"] for c in report["cases"])
    report["all_cross_process_bit_identical"] = all(c["cross_process_bit_identical"] for c in report["cases"])
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Prism Living Weights independent exactness verifier")
    parser.add_argument("--self-test", action="store_true", help="Run mandatory fangs self-test")
    parser.add_argument("--baseline-audit", action="store_true", help="Audit stock MLX self-reproducibility")
    parser.add_argument("--verify-files", nargs=2, metavar=("REF", "CAND"), help="Compare two .safetensors files byte-for-byte and tensor-by-tensor")
    parser.add_argument("--dump-baseline", nargs=3, metavar=("MODE", "SPEC", "OUT_NPY"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.dump_baseline:
        mode, spec, out_npy = args.dump_baseline
        dump_baseline_tensor(mode, spec, Path(out_npy))
        return 0

    if args.verify_files:
        ref, cand = Path(args.verify_files[0]), Path(args.verify_files[1])
        res = {
            "archive": verify_safetensors_files(ref, cand),
            "weights": verify_safetensors_weights(ref, cand),
        }
        print(json.dumps(res, indent=2))
        return 0 if res["archive"]["passed"] and res["weights"]["passed"] else 1

    exit_code = 0
    if args.self_test:
        res = run_self_test()
        out_path = OUT_DIR / "self_test_report.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(f"self-test passed={res['passed']} -> {out_path}")
        for name, item in res["checks"].items():
            print(f"  [{'PASS' if item['passed'] else 'FAIL'}] {name}")
        if not res["passed"]:
            exit_code = 1

    if args.baseline_audit:
        res = run_baseline_audit()
        out_path = OUT_DIR / "baseline_repro.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(
            f"baseline-audit in_proc={res['all_in_process_bit_identical']} "
            f"cross_proc={res['all_cross_process_bit_identical']} "
            f"nax={res['is_nax_available']} -> {out_path}"
        )
        for case in res["cases"]:
            print(
                f"  {case['mode']:12s} {case['shape']:12s} "
                f"in={case['in_process_bit_identical']} cross={case['cross_process_bit_identical']}"
            )
        bdiff = res["batch1_vs_batch32_row0"]
        print(f"  batch1_vs_batch32_row0: verdict={bdiff['verdict']} bit_diffs={bdiff['n_bit_diffs']} max_ulp={bdiff.get('max_ulp_diff', 0)} max_abs={bdiff.get('max_abs_diff', 0.0)}")

    if not (args.self_test or args.baseline_audit or args.verify_files):
        parser.print_help()
        return 2
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
