"""Shared offline safetensors reader and entropy utilities for Track A/D."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Iterator

import numpy as np

REPO_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
DATA_DIRS = [
    REPO_ROOT / "target" / f"holdout-v{v}-data" for v in (3, 4, 5, 6, 7)
]
OUT_DIR = REPO_ROOT / "lab" / "living_weights" / "bounds"

DTYPE_ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

LN2 = float(np.log(2.0))


def list_safetensors() -> list[Path]:
    files: list[Path] = []
    for d in DATA_DIRS:
        if d.exists():
            files.extend(sorted(d.glob("*.safetensors")))
    return files


def read_safetensors_header(path: Path) -> tuple[int, dict, int]:
    """Return (data_start_offset, header_dict, file_size)."""
    size = path.stat().st_size
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr, size


def iter_tensors_mmap(
    path: Path,
) -> Iterator[tuple[str, str, tuple[int, ...], np.ndarray]]:
    """Zero-copy raw byte/word views over tensors in a safetensors file.

    Yields (name, dtype_str, shape, arr) where:
      - BF16/F16/U16/I16 -> uint16 ndarray of given shape
      - F32/U32/I32      -> uint32 ndarray of given shape
      - others           -> uint8 ndarray of raw bytes
    """
    data_start, hdr, _ = read_safetensors_header(path)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        dtype_str = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        start, end = meta["data_offsets"]
        raw = mm[data_start + start : data_start + end]
        if dtype_str in ("BF16", "F16", "U16", "I16"):
            arr = raw.view(np.uint16).reshape(shape) if shape else raw.view(np.uint16)
        elif dtype_str in ("F32", "U32", "I32"):
            arr = raw.view(np.uint32).reshape(shape) if shape else raw.view(np.uint32)
        else:
            arr = raw
        yield name, dtype_str, shape, arr


def load_tensor_dict_raw(path: Path) -> dict[str, tuple[str, tuple[int, ...], np.ndarray]]:
    """Return dict mapping name -> (dtype_str, shape, mmap view)."""
    return {name: (dt, sh, arr) for name, dt, sh, arr in iter_tensors_mmap(path)}


def classify_tensor(name: str, shape: tuple[int, ...]) -> str:
    low = name.lower()
    if len(shape) <= 1 and ("norm" in low or "ln_" in low or "layernorm" in low):
        return "norm"
    if low.endswith(".bias") and len(shape) == 1:
        return "bias"
    if "embed" in low or "lm_head" in low or "wte" in low or "wpe" in low:
        return "embed"
    if "norm" in low or "layernorm" in low:
        return "norm"
    if "q_proj" in low or ".query." in low or "attn.q." in low:
        return "attn_q"
    if "k_proj" in low or ".key." in low or "attn.k." in low:
        return "attn_k"
    if "v_proj" in low or ".value." in low or "attn.v." in low:
        return "attn_v"
    if "o_proj" in low or "out_proj" in low or "attention.output.dense" in low or "c_proj" in low:
        return "attn_o"
    if "gate_proj" in low or "w1." in low:
        return "mlp_gate"
    if "up_proj" in low or "intermediate.dense" in low or "c_fc" in low:
        return "mlp_up"
    if "down_proj" in low or "output.dense" in low or "w2." in low:
        return "mlp_down"
    return "other"


_LAYER_RE = re.compile(r"(?:layers?|h|blocks?)\.(\d+)\.(.+)")


def parse_layer_role(name: str) -> tuple[int, str] | None:
    m = _LAYER_RE.search(name)
    if not m:
        return None
    return int(m.group(1)), m.group(2)


def entropy_from_counts(counts: np.ndarray) -> tuple[float, float, int]:
    """Return (H_emp_bits, H_miller_madow_bits, k_obs)."""
    nz = counts[counts > 0].astype(np.float64)
    n = float(nz.sum())
    if n <= 0.0:
        return 0.0, 0.0, 0
    p = nz / n
    h = float(-np.sum(p * np.log2(p)))
    k_obs = int(nz.size)
    h_mm = h + (k_obs - 1) / (2.0 * n * LN2)
    return h, h_mm, k_obs


def entropy_u(arr: np.ndarray, minlength: int) -> tuple[float, float, int]:
    counts = np.bincount(arr.ravel(), minlength=minlength)
    return entropy_from_counts(counts)


def cross_entropy_counts(
    train_counts: np.ndarray, eval_counts: np.ndarray, alpha: float = 0.5
) -> tuple[float, int, float]:
    """Held-out cross-entropy in bits using Jeffreys add-alpha smoothing.

    Returns (ce_bits, unseen_eval_symbols, unseen_eval_frac).
    """
    train_f = train_counts.astype(np.float64)
    eval_f = eval_counts.astype(np.float64)
    n_eval = float(eval_f.sum())
    if n_eval <= 0.0:
        return 0.0, 0, 0.0
    k = float(train_f.size)
    n_train = float(train_f.sum())
    p = (train_f + alpha) / (n_train + alpha * k)
    mask = eval_f > 0
    ce = float(-np.sum(eval_f[mask] * np.log2(p[mask])) / n_eval)
    unseen_mask = mask & (train_f == 0)
    unseen_syms = int(unseen_mask.sum())
    unseen_frac = float(eval_f[unseen_mask].sum() / n_eval)
    return ce, unseen_syms, unseen_frac


def cond_entropy_from_joint(
    joint: np.ndarray,
) -> tuple[float, float, float, int]:
    """Compute H(Y|X) from count matrix joint[x, y].

    Returns (H_cond_emp, H_cond_mm, H_Y_emp, total_nonzero_cells).
    """
    jf = joint.astype(np.float64)
    n = float(jf.sum())
    if n <= 0.0:
        return 0.0, 0.0, 0.0, 0
    row_sums = jf.sum(axis=1)
    col_sums = jf.sum(axis=0)
    h_y, _, _ = entropy_from_counts(col_sums)

    nz = jf > 0
    k_cells = int(nz.sum())
    k_x = int((row_sums > 0).sum())
    # H(Y|X) = H(X,Y) - H(X)
    h_xy = float(-np.sum((jf[nz] / n) * np.log2(jf[nz] / n)))
    rnz = row_sums[row_sums > 0] / n
    h_x = float(-np.sum(rnz * np.log2(rnz)))
    h_cond = max(0.0, h_xy - h_x)
    # Exact Miller-Madow bias correction for H(Y|X): sum_x (K(Y|x) - 1) / (2 N ln 2)
    h_cond_mm = h_cond + (k_cells - k_x) / (2.0 * n * LN2)
    return h_cond, h_cond_mm, h_y, k_cells


def cond_cross_entropy_from_joints(
    train_joint: np.ndarray, eval_joint: np.ndarray, alpha: float = 0.5
) -> tuple[float, float]:
    """Held-out conditional cross-entropy E[-log2 P_train(Y|X)] on eval_joint[x, y].

    Uses Jeffreys smoothing over Y for each X (reduces to uniform 1/|Y| for unseen X).
    Returns (ce_bits, unseen_pair_frac).
    """
    tr = train_joint.astype(np.float64)
    ev = eval_joint.astype(np.float64)
    n_eval = float(ev.sum())
    if n_eval <= 0.0:
        return 0.0, 0.0
    k_y = float(tr.shape[1])
    row_sums = tr.sum(axis=1, keepdims=True)
    p = (tr + alpha) / (row_sums + alpha * k_y)
    mask = ev > 0
    ce = float(-np.sum(ev[mask] * np.log2(p[mask])) / n_eval)
    unseen_frac = float(ev[mask & (tr == 0)].sum() / n_eval)
    return ce, unseen_frac
