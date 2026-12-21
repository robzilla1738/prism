"""Track A Part 2: Exact metadata-charged bits/weight for execution-first formats.

Evaluates FOUR materially different hardware-friendly exact representations
on BF16 (Qwen2.5-0.5B, SmolLM2-135M, Granite-Embed-125M) and FP16 sample models
(mxbai-embed-large, pythia-70m, gte-small), PLUS a synthetic CSPRNG BF16 control:

  R1: Fixed-width tile-adaptive exponent palette + sparse escape (PEX-2/3/4)
      - tile sizes 64, 128, 256, 512
      - per-tile palette AND shared per-tensor / per-row palette variants
      - hybrid per-tile selection {PEX-2, PEX-3, PEX-4, RAW} + 2-bit mode
  R2: Byte-aligned multi-weight super-symbol exponent palette
      - EXP3-8 (1 byte / 3 weights, top-255 triples + esc 0xFF)
      - EXP2-6 (6 bits / 2 weights, top-63 pairs + esc 63)
      - EXP2-8 (1 byte / 2 weights, top-255 pairs + esc 0xFF)
      - EXP3-10 (10 bits / 3 weights, top-1023 triples + esc 1023)
      - EXP4-12 (12 bits / 4 weights, top-4095 quads + esc 4095)
      - per-tensor LUT (charged!) AND GPU-aligned escape formats
  R3: 32-lane SIMD-interleaved canonical Huffman / DFloat11-style LUT+Gap / 4-way tANS
      - exact canonical Huffman (max len 16 for single-LUT GPU decode & uncapped bound)
      - exact 32-lane interleaved tile sizes 256, 512, 1024, 4096 (word-padded sync)
      - exact DF11-style chunk bit-offset / gap framing
      - exact table-quantized 4-way tANS (L=1024, 2048, 4096)
  R4: Bit-plane / XOR-residual / row-bias / adaptive-mode hybrid
      - R4a: 2-bit common + 1-bit overflow plane (top-4 + next-4 / raw escape)
      - R4b: Row-mode exponent bias + ZigZag residual -> fixed k=3 / k=4 + escape
      - R4c: Order-1 row XOR residual (exp_t ^ exp_{t-1}) -> sparse/Huffman/PEX
      - R4d: Dominant-1 exponent + 1-bit mask + raw escapes (sparse outlier mode)
      - R4e: Combined sign+exp (9b) Huffman vs separated (1b sign + exp)
      - Zstd-1/3/19 storage-only reference (raw vs split planes)

Every single number charges ALL headers, LUTs, palettes, escape lists, tile
directories, and padding/alignment bytes. Zero handwaving!
"""

from __future__ import annotations

import heapq
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import zstandard as zstd

from common import OUT_DIR, REPO_ROOT, classify_tensor, iter_tensors_mmap

BF16_MODELS = [
    REPO_ROOT / "target" / "holdout-v4-data" / "hf_qwen25_05b.safetensors",
    REPO_ROOT / "target" / "holdout-v3-data" / "hf_smollm2_135m.safetensors",
    REPO_ROOT / "target" / "holdout-v5-data" / "hf_granite_embed_125m.safetensors",
]

FP16_MODELS = [
    REPO_ROOT / "target" / "holdout-v5-data" / "hf_mxbai_embed_large.safetensors",
    REPO_ROOT / "target" / "holdout-v3-data" / "hf_pythia_70m.safetensors",
    REPO_ROOT / "target" / "holdout-v4-data" / "hf_gte_small.safetensors",
]


def _extract_fields(u16: np.ndarray, dtype_str: str) -> tuple[np.ndarray, int, int]:
    """Return (exp uint8, exp_bins, sm_bits) where sm_bits = sign + mantissa width."""
    if dtype_str == "BF16":
        return ((u16 >> 7) & 0xFF).astype(np.uint8), 256, 8
    return ((u16 >> 10) & 0x1F).astype(np.uint8), 32, 11


def _canonical_huffman_lengths(freqs: np.ndarray, max_len: int | None = 16) -> np.ndarray:
    """Return exact canonical Huffman code lengths for each symbol (0 = unused)."""
    lengths = np.zeros(freqs.size, dtype=np.int32)
    active = np.nonzero(freqs > 0)[0]
    if active.size == 0:
        return lengths
    if active.size == 1:
        lengths[active[0]] = 1
        return lengths

    # Build Huffman tree with deterministic tie-breaking
    heap: list[tuple[int, int, object]] = []
    uid = 0
    for s in active:
        heapq.heappush(heap, (int(freqs[s]), uid, int(s)))
        uid += 1
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
        uid += 1

    def _walk(node: object, depth: int) -> None:
        if isinstance(node, int):
            lengths[node] = depth
        else:
            l, r = node  # type: ignore[misc]
            _walk(l, depth + 1)
            _walk(r, depth + 1)

    _walk(heap[0][2], 0)

    if max_len is not None and int(lengths.max()) > max_len:
        # Length-limited adjustment: clamp & redistribute Kraft debt (exact, lossless)
        lengths[active] = np.minimum(lengths[active], max_len)
        kraft_max = 1 << max_len
        while True:
            used = int(sum(1 << (max_len - int(lengths[s])) for s in active))
            if used <= kraft_max:
                break
            # Lengthen the lowest-frequency active symbol strictly below max_len
            cand = [int(s) for s in active if lengths[s] < max_len]
            cand.sort(key=lambda s: (int(freqs[s]), -int(lengths[s])))
            lengths[cand[0]] += 1
        # Tighten if Slack exists (greedy shortest valid upgrade for highest-freq symbols)
        used = int(sum(1 << (max_len - int(lengths[s])) for s in active))
        if used < kraft_max:
            cand_hi = sorted((int(s) for s in active), key=lambda s: (-int(freqs[s]), int(lengths[s])))
            for s in cand_hi:
                while lengths[s] > 1:
                    delta = (1 << (max_len - (int(lengths[s]) - 1))) - (1 << (max_len - int(lengths[s])))
                    if used + delta <= kraft_max:
                        lengths[s] -= 1
                        used += delta
                    else:
                        break
    return lengths


def _verify_kraft(lengths: np.ndarray) -> bool:
    nz = lengths[lengths > 0]
    if nz.size == 0:
        return True
    ml = int(nz.max())
    return int(np.sum(1 << (ml - nz.astype(np.int64)))) <= (1 << ml)


def _normalize_tans_freqs(freqs: np.ndarray, table_size: int) -> np.ndarray:
    """Exact integer frequency normalization summing to table_size (every active sym >= 1)."""
    active = np.nonzero(freqs > 0)[0]
    norm = np.zeros(freqs.size, dtype=np.int64)
    if active.size == 0:
        return norm
    if active.size > table_size:
        raise ValueError(f"active {active.size} > table_size {table_size}")
    f = freqs[active].astype(np.float64)
    scaled = np.maximum(1, np.rint(f * (table_size / f.sum())).astype(np.int64))
    diff = int(table_size - scaled.sum())
    if diff != 0:
        # Adjust symbols with largest frequency first (keeping all >= 1)
        order = np.argsort(-f)
        idx = 0
        while diff != 0:
            s_i = order[idx % order.size]
            if diff > 0:
                scaled[s_i] += 1
                diff -= 1
            elif scaled[s_i] > 1:
                scaled[s_i] -= 1
                diff += 1
            idx += 1
    norm[active] = scaled
    assert int(norm.sum()) == table_size
    return norm


def _r1_pex_bytes(
    exp: np.ndarray,
    exp_bins: int,
    tile_size: int,
    k: int,
    sm_bits: int,
    gpu_align: bool = False,
) -> dict[str, int]:
    """Exact byte cost for R1 PEX-k (top-(2^k-1) exponents + escape code 2^k-1) per tile.

    Charges:
      - sign+mantissa plane: ceil(N * sm_bits / 8)
      - palette: (2^k - 1) bytes per tile
      - code plane: ceil(tile_len * k / 8) per tile
      - escapes: count_bytes (1B if T<=256 else 2B) + esc * (idx_bytes + 1B exp)
      - tile index dir: 4B per tile (uint32 offset)
      - optional gpu_align=True: pad each tile's code+pal+esc to 16B boundary
    """
    exp = exp.ravel()
    n = exp.size
    pal_cap = (1 << k) - 1
    sm_bytes = (n * sm_bits + 7) // 8
    n_full = n // tile_size
    rem = n % tile_size
    idx_bytes = 1 if tile_size <= 256 else 2
    cnt_bytes = 1 if tile_size <= 256 else 2
    # Wait: if T == 256 and ALL 256 escape, esc_cnt=256 doesn't fit in uint8!
    # So use 2B count whenever tile_size >= 256 (or cap with raw fallback!).
    # Raw fallback eliminates all-escape tiles, so uint8 count [0..255] works for T<=256
    # only if raw fallback handles esc==256. Charge raw fallback cleanly!
    total_pal = 0
    total_code = 0
    total_esc_hdr = 0
    total_esc_data = 0
    total_pad = 0
    total_escapes = 0
    max_esc_tile = 0
    n_tiles = n_full + (1 if rem else 0)
    raw_fallback_tiles = 0
    esc_per_tile_p99_samples: list[int] = []

    def _process_batch(mat: np.ndarray, tlen: int) -> None:
        nonlocal total_pal, total_code, total_esc_hdr, total_esc_data
        nonlocal total_pad, total_escapes, max_esc_tile, raw_fallback_tiles
        nt = mat.shape[0]
        raw_exp_tile = tlen  # 1B per weight if tile stored raw
        code_tile = (tlen * k + 7) // 8
        pal_tile = pal_cap
        chunk = max(1, 4_000_000 // exp_bins)
        for g0 in range(0, nt, chunk):
            g1 = min(nt, g0 + chunk)
            sub = mat[g0:g1]
            ng = g1 - g0
            gi = np.repeat(np.arange(ng, dtype=np.int64), tlen)
            counts = np.bincount(
                gi * exp_bins + sub.ravel().astype(np.int64),
                minlength=ng * exp_bins,
            ).reshape(ng, exp_bins)
            # Sort descending counts to get top pal_cap hits
            s_cnt = np.sort(counts, axis=1)
            hits = s_cnt[:, -pal_cap:].sum(axis=1)
            escs = tlen - hits
            if len(esc_per_tile_p99_samples) < 200_000:
                esc_per_tile_p99_samples.extend(escs[: min(ng, 5000)].tolist())
            max_esc_tile = max(max_esc_tile, int(escs.max()))

            comp_cost = pal_tile + code_tile + cnt_bytes + escs * (idx_bytes + 1)
            if gpu_align:
                comp_cost_aligned = ((comp_cost + 15) // 16) * 16
                raw_aligned = ((raw_exp_tile + 15) // 16) * 16
                use_raw = raw_aligned <= comp_cost_aligned
                pad_vec = np.where(
                    use_raw, raw_aligned - raw_exp_tile, comp_cost_aligned - comp_cost
                )
            else:
                use_raw = raw_exp_tile <= comp_cost
                pad_vec = np.zeros(ng, dtype=np.int64)

            n_raw = int(use_raw.sum())
            n_cmp = ng - n_raw
            raw_fallback_tiles += n_raw
            total_pal += n_cmp * pal_tile
            total_code += n_cmp * code_tile + n_raw * raw_exp_tile
            total_esc_hdr += n_cmp * cnt_bytes
            total_esc_data += int(escs[~use_raw].sum()) * (idx_bytes + 1)
            total_escapes += int(escs[~use_raw].sum())
            total_pad += int(pad_vec.sum())

    if n_full > 0:
        _process_batch(exp[: n_full * tile_size].reshape(n_full, tile_size), tile_size)
    if rem > 0:
        _process_batch(exp[n_full * tile_size :].reshape(1, rem), rem)

    # 1-bit raw flag per tile + 4B uint32 tile offset directory + 16B header
    flag_bytes = (n_tiles + 7) // 8
    dir_bytes = n_tiles * 4
    hdr_bytes = 16
    compact_bytes = sm_bytes + total_pal + total_code + total_esc_hdr + total_esc_data + flag_bytes + hdr_bytes
    indexed_bytes = compact_bytes + dir_bytes + total_pad
    p99 = int(np.percentile(esc_per_tile_p99_samples, 99)) if esc_per_tile_p99_samples else 0
    return {
        "n_tiles": n_tiles,
        "raw_fallback_tiles": raw_fallback_tiles,
        "escapes": total_escapes,
        "escape_rate": total_escapes / max(1, n),
        "mean_esc_per_tile": total_escapes / max(1, n_tiles - raw_fallback_tiles),
        "p99_esc_per_tile": p99,
        "max_esc_tile": max_esc_tile,
        "sm_bytes": sm_bytes,
        "pal_bytes": total_pal,
        "code_bytes": total_code,
        "esc_bytes": total_esc_hdr + total_esc_data,
        "dir_bytes": dir_bytes,
        "flag_bytes": flag_bytes,
        "pad_bytes": total_pad,
        "total_bytes_no_dir": compact_bytes,
        "total_bytes": indexed_bytes,
    }


def _r1_hybrid_bytes(
    exp: np.ndarray, exp_bins: int, tile_size: int, sm_bits: int, gpu_align: bool = True
) -> dict:
    """Per-tile best of {PEX-2, PEX-3, PEX-4, RAW} charging 2-bit mode + 4B tile offset."""
    exp = exp.ravel()
    n = exp.size
    sm_bytes = (n * sm_bits + 7) // 8
    n_full = n // tile_size
    rem = n % tile_size
    n_tiles = n_full + (1 if rem else 0)
    idx_bytes = 1 if tile_size <= 256 else 2
    cnt_bytes = 1 if tile_size <= 256 else 2
    mode_counts = [0, 0, 0, 0]  # 0=raw, 1=k2, 2=k3, 3=k4
    total_exp_bytes = 0
    total_escapes = 0

    def _batch(mat: np.ndarray, tlen: int) -> None:
        nonlocal total_exp_bytes, total_escapes
        nt = mat.shape[0]
        raw_cost = tlen
        if gpu_align:
            raw_cost = ((raw_cost + 15) // 16) * 16
        chunk = max(1, 4_000_000 // exp_bins)
        for g0 in range(0, nt, chunk):
            g1 = min(nt, g0 + chunk)
            sub = mat[g0:g1]
            ng = g1 - g0
            gi = np.repeat(np.arange(ng, dtype=np.int64), tlen)
            counts = np.bincount(
                gi * exp_bins + sub.ravel().astype(np.int64), minlength=ng * exp_bins
            ).reshape(ng, exp_bins)
            s_cnt = np.sort(counts, axis=1)
            costs = [np.full(ng, raw_cost, dtype=np.int64)]
            escs_list = [np.zeros(ng, dtype=np.int64)]
            for k in (2, 3, 4):
                pal_cap = (1 << k) - 1
                escs = tlen - s_cnt[:, -pal_cap:].sum(axis=1)
                c = pal_cap + (tlen * k + 7) // 8 + cnt_bytes + escs * (idx_bytes + 1)
                if gpu_align:
                    c = ((c + 15) // 16) * 16
                costs.append(c)
                escs_list.append(escs)
            stack = np.stack(costs, axis=0)
            best_m = np.argmin(stack, axis=0)
            best_c = stack[best_m, np.arange(ng)]
            esc_stack = np.stack(escs_list, axis=0)
            total_exp_bytes += int(best_c.sum())
            total_escapes += int(esc_stack[best_m, np.arange(ng)].sum())
            for m in range(4):
                mode_counts[m] += int((best_m == m).sum())

    if n_full > 0:
        _batch(exp[: n_full * tile_size].reshape(n_full, tile_size), tile_size)
    if rem > 0:
        _batch(exp[n_full * tile_size :].reshape(1, rem), rem)

    mode_bytes = (n_tiles * 2 + 7) // 8
    dir_bytes = n_tiles * 4
    total_bytes = sm_bytes + total_exp_bytes + mode_bytes + dir_bytes + 16
    return {
        "n_tiles": n_tiles,
        "mode_fracs": {
            "raw": mode_counts[0] / max(1, n_tiles),
            "pex2": mode_counts[1] / max(1, n_tiles),
            "pex3": mode_counts[2] / max(1, n_tiles),
            "pex4": mode_counts[3] / max(1, n_tiles),
        },
        "escape_rate": total_escapes / max(1, n),
        "total_bytes": total_bytes,
    }


def _r1_shared_palette_bytes(
    exp: np.ndarray, exp_bins: int, k: int, sm_bits: int, per_row: bool, cols: int
) -> dict:
    """Shared per-tensor or per-row palette PEX-k + sparse escape (zero per-tile palette!)."""
    exp = exp.ravel()
    n = exp.size
    sm_bytes = (n * sm_bits + 7) // 8
    pal_cap = (1 << k) - 1
    if not per_row or cols <= 0:
        counts = np.bincount(exp.ravel(), minlength=exp_bins)
        top_e = np.argsort(-counts)[:pal_cap]
        in_pal = np.zeros(exp_bins, dtype=bool)
        in_pal[top_e] = True
        escs = int((~in_pal[exp.ravel()]).sum())
        # Chunked per 4096 weights for O(1) GPU row/block escape patching (uint16 idx + uint8 exp = 3B, uint16 count = 2B)
        blk = 4096
        n_blks = (n + blk - 1) // blk
        code_bytes = (n * k + 7) // 8
        pal_bytes = 256  # uint8[256] reverse LUT for branchless? or pal_cap bytes! Charge pal_cap + 16B hdr
        esc_bytes = n_blks * 2 + escs * 3
        dir_bytes = n_blks * 4
        raw_cost = n + 16
        comp_cost = code_bytes + pal_cap + esc_bytes + dir_bytes + 16
        use_raw = raw_cost < comp_cost
        return {
            "escape_rate": 0.0 if use_raw else escs / max(1, n),
            "total_bytes": sm_bytes + (raw_cost if use_raw else comp_cost),
            "raw_fallback": use_raw,
            "pal_bytes": 0 if use_raw else pal_cap,
            "code_bytes": n if use_raw else code_bytes,
            "esc_bytes": 0 if use_raw else esc_bytes,
            "dir_bytes": 0 if use_raw else dir_bytes,
        }
    # Per-row shared palette (each row is one tile, idx fits in uint16)
    rows = n // cols
    if rows == 0:
        return {"escape_rate": 0.0, "total_bytes": sm_bytes + n + 16, "raw_fallback": True}
    mat = exp[: rows * cols].reshape(rows, cols)
    rem = n - rows * cols
    res = _r1_pex_bytes(mat.ravel(), exp_bins, cols, k, sm_bits, gpu_align=False)
    res["total_bytes"] += rem
    return res


def _r2_supersymbol_bytes(
    exp: np.ndarray,
    exp_bins: int,
    g: int,
    code_bits: int,
    sm_bits: int,
    blk_weights: int = 65536,
    lut_entry_bytes: int = 4,
    gpu_escape: bool = False,
) -> dict:
    """Exact byte cost for R2 multi-weight super-symbol palette (EXP3-8, EXP2-6, EXP2-8, EXP3-10, EXP4-12).

    Charges:
      - sign+mantissa plane
      - code stream: ceil(n_groups * code_bits / 8)
      - per-tensor LUT: (2^code_bits) * lut_entry_bytes (e.g. 256*4 = 1 KiB for EXP3-8!)
      - escape entries:
          compact: 2B block count + (2B local_group_idx + g B raw exponents) per escaped group
          gpu_escape: 4B block count + (4B global_or_local_idx + g B padded to 4B = 8B) per escaped group
      - block offset directory: 4B per block (for O(1) random access!)
      - tail bytes when N % g != 0 (stored raw)
      - automatic raw fallback if compressed >= raw
    """
    exp = exp.ravel()
    n = exp.size
    sm_bytes = (n * sm_bits + 7) // 8
    n_groups = n // g
    tail = n % g
    raw_exp_bytes = n + 16
    if n_groups == 0:
        return {
            "total_bytes": sm_bytes + raw_exp_bytes,
            "escape_rate": 0.0,
            "raw_fallback": True,
            "lut_bytes": 0,
            "esc_bytes": 0,
            "code_bytes": n,
        }
    pal_cap = (1 << code_bits) - 1
    ef = exp.ravel()[: n_groups * g].reshape(n_groups, g).astype(np.uint64)
    # Encode tuple of g exponents as a single integer key
    key = np.zeros(n_groups, dtype=np.uint64)
    for j in range(g):
        key |= ef[:, j] << np.uint64(8 * j)
    # Fast counting: if exp_bins**g <= 2^24 use bincount, else np.unique
    max_space = 1 << (8 * g) if exp_bins == 256 else (exp_bins ** g)
    if exp_bins == 256 and g == 2:
        counts = np.bincount(key, minlength=65536)
        total_hit = int(np.sort(counts)[-pal_cap:].sum())
        n_uniq = int((counts > 0).sum())
    elif exp_bins == 32 and g <= 4:
        key32 = np.zeros(n_groups, dtype=np.int64)
        for j in range(g):
            key32 |= ef[:, j].astype(np.int64) << (5 * j)
        counts = np.bincount(key32, minlength=1 << (5 * g))
        total_hit = int(np.sort(counts)[-pal_cap:].sum())
        n_uniq = int((counts > 0).sum())
    else:
        uniq, cnts = np.unique(key, return_counts=True)
        n_uniq = int(uniq.size)
        if n_uniq <= pal_cap:
            total_hit = n_groups
        else:
            # Partial sort is faster than full sort
            top_cnts = np.partition(cnts, -pal_cap)[-pal_cap:]
            total_hit = int(top_cnts.sum())

    esc_groups = n_groups - total_hit
    esc_rate = esc_groups / n_groups
    code_bytes = (n_groups * code_bits + 7) // 8
    # Actual table only needs min(pal_cap, n_uniq) entries, padded to 2^code_bits * lut_entry_bytes for branchless LUT
    lut_bytes = (1 << code_bits) * lut_entry_bytes
    # Block framing for random access (in units of groups)
    grp_per_blk = max(1, blk_weights // g)
    n_blks = (n_groups + grp_per_blk - 1) // grp_per_blk
    if gpu_escape:
        esc_bytes = n_blks * 4 + esc_groups * 8  # (uint32 local_idx, packed 4B exps)
    else:
        esc_bytes = n_blks * 2 + esc_groups * (2 + g)
    dir_bytes = n_blks * 4
    comp_bytes = code_bytes + lut_bytes + esc_bytes + dir_bytes + tail + 16
    use_raw = raw_exp_bytes <= comp_bytes
    return {
        "total_bytes": sm_bytes + (raw_exp_bytes if use_raw else comp_bytes),
        "raw_fallback": use_raw,
        "escape_rate": 0.0 if use_raw else esc_rate,
        "n_groups": n_groups,
        "n_unique_tuples": n_uniq,
        "lut_bytes": 0 if use_raw else lut_bytes,
        "code_bytes": n if use_raw else code_bytes,
        "esc_bytes": 0 if use_raw else esc_bytes,
        "dir_bytes": 0 if use_raw else dir_bytes,
    }


def _r3_entropy_bytes(
    exp: np.ndarray, exp_bins: int, sm_bits: int
) -> dict[str, dict]:
    """Exact canonical Huffman (max_len 16 & uncapped), 32-lane interleaved, DF11-style Gap, and 4-way tANS."""
    exp = exp.ravel()
    n = exp.size
    sm_bytes = (n * sm_bits + 7) // 8
    freqs = np.bincount(exp.ravel(), minlength=exp_bins)
    raw_exp_bytes = n + 16

    # Canonical Huffman max_len=16 (GPU single-LUT feasible) & uncapped
    lens16 = _canonical_huffman_lengths(freqs, max_len=16)
    assert _verify_kraft(lens16)
    lens_unc = _canonical_huffman_lengths(freqs, max_len=None)
    assert _verify_kraft(lens_unc)
    # Codebook header: 1 byte per symbol (exp_bins B) — runtime builds LUT in L1/constant mem
    cb_bytes = exp_bins

    bits16_total = int(np.sum(freqs.astype(np.int64) * lens16.astype(np.int64)))
    bits_unc_total = int(np.sum(freqs.astype(np.int64) * lens_unc.astype(np.int64)))
    max_len_unc = int(lens_unc.max())

    # Exact 32-lane SIMD-interleaved simulation across tile sizes!
    # In each tile of T weights, lane r gets weights r, r+32, r+64, ...
    # Each lane's bitstream is padded to 32-bit word boundary (4B) OR 16-bit (2B) OR byte boundary for clean SIMD sync.
    phuff32: dict[str, dict] = {}
    ef = exp.ravel()
    sym_len = lens16[ef]  # int32 bit length of every weight
    for tile_w in (256, 512, 1024, 4096):
        n_tiles = (n + tile_w - 1) // tile_w
        # Fast vectorized lane bit sums for full tiles
        n_full = n // tile_w
        pad_bytes_32 = 0
        pad_bytes_8 = 0
        payload_bytes_32 = 0
        payload_bytes_8 = 0
        if n_full > 0:
            # shape: (n_full, tile_w // 32, 32)
            l_bits = sym_len[: n_full * tile_w].reshape(n_full, tile_w // 32, 32).sum(axis=1)
            b32 = ((l_bits + 31) // 32) * 4
            b8 = (l_bits + 7) // 8
            payload_bytes_32 += int(b32.sum())
            payload_bytes_8 += int(b8.sum())
            pad_bytes_32 += int(b32.sum()) - int((l_bits.sum() + 7) // 8)
            pad_bytes_8 += int(b8.sum()) - int((l_bits.sum() + 7) // 8)
        rem = n - n_full * tile_w
        if rem > 0:
            tail = sym_len[n_full * tile_w :]
            # distribute mod 32
            lane_bits = np.bincount(np.arange(rem) & 31, weights=tail, minlength=32).astype(np.int64)
            payload_bytes_32 += int((((lane_bits + 31) // 32) * 4).sum())
            payload_bytes_8 += int(((lane_bits + 7) // 8).sum())

        dir_bytes = n_tiles * 4  # uint32 byte offset per tile
        tot_32 = cb_bytes + dir_bytes + payload_bytes_32 + 16
        tot_8 = cb_bytes + dir_bytes + payload_bytes_8 + 16
        use_raw_32 = raw_exp_bytes <= tot_32
        use_raw_8 = raw_exp_bytes <= tot_8
        phuff32[f"t{tile_w}_u32sync"] = {
            "total_bytes": sm_bytes + (raw_exp_bytes if use_raw_32 else tot_32),
            "raw_fallback": use_raw_32,
            "sync_pad_bytes": 0 if use_raw_32 else pad_bytes_32,
            "dir_bytes": 0 if use_raw_32 else dir_bytes,
            "cb_bytes": 0 if use_raw_32 else cb_bytes,
        }
        phuff32[f"t{tile_w}_u8sync"] = {
            "total_bytes": sm_bytes + (raw_exp_bytes if use_raw_8 else tot_8),
            "raw_fallback": use_raw_8,
            "sync_pad_bytes": 0 if use_raw_8 else pad_bytes_8,
            "dir_bytes": 0 if use_raw_8 else dir_bytes,
            "cb_bytes": 0 if use_raw_8 else cb_bytes,
        }

    # DFloat11-style contiguous bitstream + LUT + Gap metadata:
    # Paper (arXiv:2504.11651): single packed Huffman bitstream, per-thread-block (256-512 elems)
    # stores: start byte offset (4B per block) + per-thread gap offset (5-bit/8-bit gap inside 8B/word).
    # Model DF11 exact: 1 byte (or 5b) gap per thread (=1B per 8 elems for 8 elem/thread, or per 16/32 elems)
    # plus 4B block offset per 512 elems, plus 256B canonical length header!
    df11: dict[str, dict] = {}
    stream_bytes16 = (bits16_total + 7) // 8
    for elems_per_thr, blk_elems in ((8, 512), (16, 1024), (32, 1024)):
        n_thr = (n + elems_per_thr - 1) // elems_per_thr
        n_blk = (n + blk_elems - 1) // blk_elems
        # DF11 stores 5-bit gap (0..31 bits) per thread + 32-bit block starting byte position (plus 16b thread output start if variable — DF11 uses fixed elems_per_thr -> 5b gap!)
        gap_bytes = (n_thr * 5 + 7) // 8
        blk_bytes = n_blk * 4
        # DF11 also stores a small starting-bitpos byte or wraps gap in 8b (0..31 -> 1B) — test 5b exact!
        tot = cb_bytes + stream_bytes16 + gap_bytes + blk_bytes + 16
        use_raw = raw_exp_bytes <= tot
        df11[f"e{elems_per_thr}_b{blk_elems}"] = {
            "total_bytes": sm_bytes + (raw_exp_bytes if use_raw else tot),
            "raw_fallback": use_raw,
            "gap_bytes": 0 if use_raw else gap_bytes,
            "blk_bytes": 0 if use_raw else blk_bytes,
            "cb_bytes": 0 if use_raw else cb_bytes,
        }

    # Exact table-quantized 4-way tANS (state table size L = 1024, 2048, 4096)
    # Exact Shannon cost of normalized integer distribution + 4 state flush words per tile (1024 elems) + dir!
    # In tANS, average code length matches cross-entropy -sum(p * log2(norm/L)) within ~0.002-0.01 b/sym!
    tans: dict[str, dict] = {}
    active = freqs > 0
    k_active = int(active.sum())
    for L in (1024, 2048, 4096):
        if k_active > L:
            continue
        norm = _normalize_tans_freqs(freqs, L)
        log2_L = int(round(math.log2(L)))
        # Exact expected tANS stream bits under quantized table probabilities
        ans_bits = float(np.sum(freqs[active] * np.log2(L / norm[active])))
        # Table header: sparse (sym:1B, norm:2B) = k_active * 3B + 2B count
        tbl_bytes = 2 + k_active * 3
        for tile_w in (1024, 4096):
            n_tiles = (n + tile_w - 1) // tile_w
            # Flush 4 states (4 * log2_L bits) per tile + byte alignment per tile + 4B dir
            flush_bytes = ((4 * log2_L + 7) // 8) * n_tiles
            # Per-tile byte alignment worst avg 0.5B * n_tiles
            stream_bytes = int(math.ceil(ans_bits / 8.0)) + n_tiles
            dir_bytes = n_tiles * 4
            tot = tbl_bytes + stream_bytes + flush_bytes + dir_bytes + 16
            use_raw = raw_exp_bytes <= tot
            tans[f"L{L}_t{tile_w}"] = {
                "total_bytes": sm_bytes + (raw_exp_bytes if use_raw else tot),
                "raw_fallback": use_raw,
                "tbl_bytes": 0 if use_raw else tbl_bytes,
                "flush_bytes": 0 if use_raw else flush_bytes,
                "dir_bytes": 0 if use_raw else dir_bytes,
            }

    return {
        "huff_uncapped_ideal": {
            "total_bytes": sm_bytes + min(raw_exp_bytes, cb_bytes + (bits_unc_total + 7) // 8 + 16),
            "max_len": max_len_unc,
        },
        "huff16_ideal": {
            "total_bytes": sm_bytes + min(raw_exp_bytes, cb_bytes + stream_bytes16 + 16),
            "bits_per_exp": bits16_total / max(1, n),
        },
        "phuff32": phuff32,
        "df11_style": df11,
        "ptans4": tans,
    }


def _r4_variants_bytes(
    u16: np.ndarray,
    exp: np.ndarray,
    exp_bins: int,
    sm_bits: int,
    shape: tuple[int, ...],
) -> dict[str, dict]:
    """R4: Split-plane (2b+1b), row-mode exponent bias + ZigZag, order-1 XOR, dominant-1 mask, sign+exp."""
    exp = exp.ravel()
    n = exp.size
    sm_bytes = (n * sm_bits + 7) // 8
    raw_exp_bytes = n + 16
    ef = exp.ravel()

    # R4a: Split-plane (2-bit base + 1-bit overflow plane, per-tensor shared top-8 exponents + sparse escape)
    # Code 0..3 -> top-4 (ovf=0, base=0..3). If ovf=1, base=0..2 -> rank 4..6, base=3 -> escape!
    # Also test per-tile (T=256) split-plane!
    counts = np.bincount(ef, minlength=exp_bins)
    top7 = np.sort(counts)[-7:]
    in_top4 = int(top7[-4:].sum()) if top7.size >= 4 else int(counts.sum())
    in_top7 = int(top7.sum())
    ovf_count = n - in_top4
    esc_count = n - in_top7
    # Always store 2-bit base (ceil(2n/8)) + 1-bit ovf (ceil(n/8)) + 7B palette + sparse escape (4096 blk, 2B cnt + 3B/esc + 4B dir)
    n_blks = (n + 4095) // 4096
    r4a_global = ((2 * n + 7) // 8) + ((n + 7) // 8) + 7 + n_blks * 2 + esc_count * 3 + n_blks * 4 + 16
    # Better variant R4a_compact: 2-bit base (top-3 + esc=3) + ONLY store 1-bit overflow/subcode for escaped items?
    # No, for GPU: 2b base + 1b ovf for ALL items is branchless, wait what if 2b base (top-3 + esc=3) + compact raw 8b escape stream!
    in_top3 = int(top7[-3:].sum()) if top7.size >= 3 else int(counts.sum())
    esc3 = n - in_top3
    r4a_2b_rawesc = ((2 * n + 7) // 8) + 3 + n_blks * 4 + esc3 + 16  # 4B prefix count/offset per 4096-blk!

    # R4b: Row-mode exponent bias + ZigZag residual -> fixed k=3 (+-3) / k=4 (+-7) + escape (if 2D)
    r4b_k3_bytes = raw_exp_bytes
    r4b_k4_bytes = raw_exp_bytes
    r4b_k3_esc = 0.0
    r4b_k4_esc = 0.0
    if len(shape) == 2 and shape[0] >= 1 and shape[1] >= 16:
        rows, cols = shape
        # Per-row mode exponent (1B per row)
        e2 = exp.reshape(rows, cols)
        chunk = max(1, 4_000_000 // exp_bins)
        tot_esc3 = 0
        tot_esc4 = 0
        for r0 in range(0, rows, chunk):
            r1 = min(rows, r0 + chunk)
            sub = e2[r0:r1]
            nr = r1 - r0
            ri = np.repeat(np.arange(nr, dtype=np.int64), cols)
            rc = np.bincount(ri * exp_bins + sub.ravel().astype(np.int64), minlength=nr * exp_bins).reshape(nr, exp_bins)
            modes = np.argmax(rc, axis=1).astype(np.int16)
            diff = sub.astype(np.int16) - modes[:, None]
            # Wrap-safe signed residual for BF16/FP16? Usually exponents are contiguous integers (e.g. 118..126), no wrap needed
            tot_esc3 += int(((diff < -3) | (diff > 3)).sum())
            tot_esc4 += int(((diff < -7) | (diff > 7)).sum())
        idx_b = 1 if cols <= 256 else 2
        cnt_b = 2
        r4b_k3_esc = tot_esc3 / n
        r4b_k4_esc = tot_esc4 / n
        r4b_k3_bytes = min(raw_exp_bytes, rows + rows * ((cols * 3 + 7) // 8 + cnt_b + 4) + tot_esc3 * (idx_b + 1) + 16)
        r4b_k4_bytes = min(raw_exp_bytes, rows + rows * ((cols * 4 + 7) // 8 + cnt_b + 4) + tot_esc4 * (idx_b + 1) + 16)

    # R4c: Order-1 row XOR residual (exp_t ^ exp_{t-1}) -> canonical Huffman (max_len=16) + row start raw!
    if len(shape) == 2 and shape[0] >= 1 and shape[1] >= 4:
        rows, cols = shape
        e2 = exp.reshape(rows, cols)
        xor_res = e2[:, 1:] ^ e2[:, :-1]
        xf = np.bincount(xor_res.ravel(), minlength=exp_bins)
        xlens = _canonical_huffman_lengths(xf, max_len=16)
        xbits = int(np.sum(xf.astype(np.int64) * xlens.astype(np.int64)))
        # Charge first element of each row (1B) + 256B codebook + 4B row offset + bitstream
        r4c_bytes = min(raw_exp_bytes, rows + exp_bins + rows * 4 + (xbits + 7) // 8 + 16)
        xor_zero_frac = float(xf[0] / xor_res.size)
    else:
        r4c_bytes = raw_exp_bytes
        xor_zero_frac = 0.0

    # R4d: Dominant-1 exponent per tile (T=64) + 1-bit mask + raw 8b escapes
    t1 = 64
    n_t = n // t1
    if n_t > 0:
        mat = ef[: n_t * t1].reshape(n_t, t1)
        chunk = max(1, 4_000_000 // exp_bins)
        tot_esc1 = 0
        for g0 in range(0, n_t, chunk):
            g1 = min(n_t, g0 + chunk)
            sub = mat[g0:g1]
            ng = g1 - g0
            gi = np.repeat(np.arange(ng, dtype=np.int64), t1)
            cc = np.bincount(gi * exp_bins + sub.ravel().astype(np.int64), minlength=ng * exp_bins).reshape(ng, exp_bins)
            tot_esc1 += int((t1 - cc.max(axis=1)).sum())
        rem1 = n - n_t * t1
        # 1B dom_exp + 8B mask + tot_esc1 raw bytes + 4B prefix/dir
        r4d_bytes = min(raw_exp_bytes, n_t * (1 + 8 + 4) + tot_esc1 + rem1 + 16)
        r4d_esc_rate = tot_esc1 / (n_t * t1)
    else:
        r4d_bytes = raw_exp_bytes
        r4d_esc_rate = 0.0

    # R4e: Combined sign+exp (9 bits for BF16 = 512 syms, 6 bits for FP16 = 64 syms) canonical Huffman
    se_bins = exp_bins * 2
    se_sym = (u16 >> (7 if exp_bins == 256 else 10)).ravel()
    sef = np.bincount(se_sym, minlength=se_bins)
    selens = _canonical_huffman_lengths(sef, max_len=16)
    sebits = int(np.sum(sef.astype(np.int64) * selens.astype(np.int64)))
    mant_bytes = (n * (sm_bits - 1) + 7) // 8
    r4e_total = mant_bytes + min(
        (n * (1 + (8 if exp_bins == 256 else 5)) + 7) // 8 + 16,
        se_bins + (sebits + 7) // 8 + 16,
    )

    return {
        "r4a_split_2b1b_global": {
            "total_bytes": sm_bytes + min(raw_exp_bytes, r4a_global),
            "ovf_rate": ovf_count / max(1, n),
            "esc_rate": esc_count / max(1, n),
        },
        "r4a_2b_top3_rawesc_global": {
            "total_bytes": sm_bytes + min(raw_exp_bytes, r4a_2b_rawesc),
            "esc_rate": esc3 / max(1, n),
        },
        "r4b_rowbias_k3": {
            "total_bytes": sm_bytes + r4b_k3_bytes,
            "escape_rate": r4b_k3_esc,
        },
        "r4b_rowbias_k4": {
            "total_bytes": sm_bytes + r4b_k4_bytes,
            "escape_rate": r4b_k4_esc,
        },
        "r4c_xor_huff16": {
            "total_bytes": sm_bytes + r4c_bytes,
            "xor_zero_frac": xor_zero_frac,
        },
        "r4d_dom1_mask64": {
            "total_bytes": sm_bytes + r4d_bytes,
            "escape_rate": r4d_esc_rate,
        },
        "r4e_sign_exp_joint_huff16": {
            "total_bytes": r4e_total,
        },
    }


def _zstd_plane_bytes(u16: np.ndarray, dtype_str: str, level: int) -> tuple[int, int]:
    """Return (raw_zstd_bytes, split_plane_zstd_bytes) for storage-only comparison."""
    cctx = zstd.ZstdCompressor(level=level)
    raw_c = len(cctx.compress(np.ascontiguousarray(u16).tobytes()))
    if dtype_str == "BF16":
        exp_b = ((u16 >> 7) & 0xFF).astype(np.uint8).tobytes()
        sm_b = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).astype(np.uint8).tobytes()
        split_c = len(cctx.compress(exp_b)) + len(cctx.compress(sm_b))
    else:
        # Byte-shuffle FP16 into hi/lo byte streams
        b = np.ascontiguousarray(u16).view(np.uint8).reshape(-1, 2)
        split_c = len(cctx.compress(b[:, 1].tobytes())) + len(cctx.compress(b[:, 0].tobytes()))
    return raw_c, split_c


def analyze_tensor(u16: np.ndarray, dtype_str: str, shape: tuple[int, ...], run_zstd: bool) -> dict:
    exp, exp_bins, sm_bits = _extract_fields(u16, dtype_str)
    n = exp.size
    res: dict = {"n_elems": n, "raw_bytes": n * 2}

    # R1: PEX-2/3/4 across tile sizes 64, 128, 256, 512 (compact & 16B GPU-aligned)
    r1: dict[str, dict] = {}
    for ts in (64, 128, 256, 512):
        for k in (2, 3, 4):
            d = _r1_pex_bytes(exp, exp_bins, ts, k, sm_bits, gpu_align=False)
            r1[f"pex{k}_t{ts}"] = {
                "total_bytes": d["total_bytes"],
                "total_bytes_no_dir": d["total_bytes_no_dir"],
                "escapes": d["escapes"],
                "raw_fallback_tiles": d["raw_fallback_tiles"],
                "n_tiles": d["n_tiles"],
                "p99_esc": d["p99_esc_per_tile"],
                "max_esc": d["max_esc_tile"],
            }
        # GPU-aligned PEX-3 and PEX-4 (most practical Metal layouts)
        for k in (3, 4):
            da = _r1_pex_bytes(exp, exp_bins, ts, k, sm_bits, gpu_align=True)
            r1[f"pex{k}_t{ts}_a16"] = {
                "total_bytes": da["total_bytes"],
                "escapes": da["escapes"],
                "raw_fallback_tiles": da["raw_fallback_tiles"],
                "n_tiles": da["n_tiles"],
            }
        # Hybrid per-tile best (16B aligned)
        dh = _r1_hybrid_bytes(exp, exp_bins, ts, sm_bits, gpu_align=True)
        r1[f"hybrid_t{ts}_a16"] = dh

    # Shared per-tensor & per-row palette PEX-3/4
    for k in (2, 3, 4):
        r1[f"pex{k}_tensor"] = _r1_shared_palette_bytes(exp, exp_bins, k, sm_bits, False, 0)
    if len(shape) == 2 and shape[1] >= 64:
        for k in (3, 4):
            r1[f"pex{k}_row"] = _r1_shared_palette_bytes(exp, exp_bins, k, sm_bits, True, shape[1])
    res["r1"] = r1

    # R2: Byte-aligned multi-weight super-symbol palettes
    r2: dict[str, dict] = {}
    for label, g, cbits, lut_eb, gpu_esc in [
        ("exp3_8_compact", 3, 8, 4, False),
        ("exp3_8_gpu", 3, 8, 4, True),
        ("exp2_6_compact", 2, 6, 2, False),
        ("exp2_8_compact", 2, 8, 2, False),
        ("exp3_10_compact", 3, 10, 4, False),
        ("exp4_12_compact", 4, 12, 4, False),
    ]:
        r2[label] = _r2_supersymbol_bytes(
            exp, exp_bins, g, cbits, sm_bits, blk_weights=65536, lut_entry_bytes=lut_eb, gpu_escape=gpu_esc
        )
    # Also test EXP3-8 with per-64K-block LUT? (Wait: charge 256*4 = 1KB per 64K = 0.125 b/w!)
    res["r2"] = r2

    # R3: 32-lane canonical Huffman, DF11-style Gap, 4-way tANS
    res["r3"] = _r3_entropy_bytes(exp, exp_bins, sm_bits)

    # R4: Bit-plane / Row-bias / XOR / Dominant-1 / Joint sign+exp
    res["r4"] = _r4_variants_bytes(u16, exp, exp_bins, sm_bits, shape)

    if run_zstd:
        z = {}
        for lvl in (1, 3, 19):
            rc, sc = _zstd_plane_bytes(u16, dtype_str, lvl)
            z[f"lvl{lvl}_raw"] = rc
            z[f"lvl{lvl}_split"] = sc
        res["zstd_ref"] = z
    return res


def _agg_model(path: Path, dtype_str: str, zstd_sample_only: bool = True) -> dict:
    t0 = time.perf_counter()
    tot_elems = 0
    tot_raw = 0
    sums: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_role_elems: dict[str, int] = defaultdict(int)
    by_role_bytes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    esc_sums: dict[str, float] = defaultdict(float)
    zstd_elems = 0
    zstd_sums: dict[str, int] = defaultdict(int)
    raw_fb_tiles: dict[str, int] = defaultdict(int)
    tot_tiles: dict[str, int] = defaultdict(int)

    for name, dt, shape, arr in iter_tensors_mmap(path):
        if dt != dtype_str:
            continue
        role = classify_tensor(name, shape)
        u16 = arr
        n = u16.size
        # Run Zstd on representative tensors <= 8M elems (up to ~32M total) so lvl=19 stays fast;
        # clearly tagged with exact zstd_sampled_elems in JSON/report!
        do_z = (not zstd_sample_only) or (zstd_elems < 32_000_000 and 1024 <= n <= 8_000_000)
        tr = analyze_tensor(u16, dtype_str, shape, run_zstd=do_z)
        tot_elems += n
        tot_raw += n * 2
        by_role_elems[role] += n

        # Flatten byte totals for aggregation
        def _add(key: str, b: int, esc: float | None = None) -> None:
            sums["all"][key] += b
            by_role_bytes[role][key] += b
            if esc is not None:
                esc_sums[key] += esc * n

        for k, d in tr["r1"].items():
            _add(f"r1.{k}", d["total_bytes"], d.get("escape_rate", (d.get("escapes", 0) / max(1, n))))
            if "raw_fallback_tiles" in d:
                raw_fb_tiles[f"r1.{k}"] += d["raw_fallback_tiles"]
                tot_tiles[f"r1.{k}"] += d["n_tiles"]
        for k, d in tr["r2"].items():
            _add(f"r2.{k}", d["total_bytes"], d.get("escape_rate", 0.0))
        _add("r3.huff_uncapped_ideal", tr["r3"]["huff_uncapped_ideal"]["total_bytes"])
        _add("r3.huff16_ideal", tr["r3"]["huff16_ideal"]["total_bytes"])
        for k, d in tr["r3"]["phuff32"].items():
            _add(f"r3.phuff32.{k}", d["total_bytes"])
        for k, d in tr["r3"]["df11_style"].items():
            _add(f"r3.df11.{k}", d["total_bytes"])
        for k, d in tr["r3"]["ptans4"].items():
            _add(f"r3.ptans4.{k}", d["total_bytes"])
        for k, d in tr["r4"].items():
            _add(f"r4.{k}", d["total_bytes"], d.get("escape_rate"))

        if do_z and "zstd_ref" in tr:
            zstd_elems += n
            for zk, zb in tr["zstd_ref"].items():
                zstd_sums[zk] += zb

    bpw = {k: (v * 8.0) / tot_elems for k, v in sorted(sums["all"].items())}
    esc_rate = {k: v / tot_elems for k, v in sorted(esc_sums.items())}
    raw_fb_rate = {
        k: raw_fb_tiles[k] / max(1, tot_tiles[k]) for k in sorted(raw_fb_tiles)
    }
    role_bpw = {}
    for role, re_n in sorted(by_role_elems.items()):
        role_bpw[role] = {
            "n_elems": re_n,
            "frac": re_n / tot_elems,
            "bpw": {k: (v * 8.0) / re_n for k, v in sorted(by_role_bytes[role].items())},
        }
    zstd_bpw = {k: (v * 8.0) / max(1, zstd_elems) for k, v in sorted(zstd_sums.items())}
    return {
        "model": path.stem,
        "dtype": dtype_str,
        "n_elems": tot_elems,
        "raw_bytes": tot_raw,
        "elapsed_sec": time.perf_counter() - t0,
        "total_bytes": dict(sorted(sums["all"].items())),
        "bits_per_weight": bpw,
        "escape_rates": esc_rate,
        "raw_fallback_tile_rates": raw_fb_rate,
        "zstd_sampled_elems": zstd_elems,
        "zstd_bits_per_weight": zstd_bpw,
        "by_role": role_bpw,
    }


def _csprng_control() -> dict:
    rng = np.random.default_rng(1337)
    arr = rng.integers(0, 65536, size=8_388_608, dtype=np.uint16).reshape(4096, 2048)
    tr = analyze_tensor(arr, "BF16", arr.shape, run_zstd=True)
    n = arr.size
    bpw = {}
    for k, d in tr["r1"].items():
        bpw[f"r1.{k}"] = d["total_bytes"] * 8.0 / n
    for k, d in tr["r2"].items():
        bpw[f"r2.{k}"] = d["total_bytes"] * 8.0 / n
    bpw["r3.huff16_ideal"] = tr["r3"]["huff16_ideal"]["total_bytes"] * 8.0 / n
    for k, d in tr["r3"]["phuff32"].items():
        bpw[f"r3.phuff32.{k}"] = d["total_bytes"] * 8.0 / n
    for k, d in tr["r3"]["df11_style"].items():
        bpw[f"r3.df11.{k}"] = d["total_bytes"] * 8.0 / n
    for k, d in tr["r3"]["ptans4"].items():
        bpw[f"r3.ptans4.{k}"] = d["total_bytes"] * 8.0 / n
    for k, d in tr["r4"].items():
        bpw[f"r4.{k}"] = d["total_bytes"] * 8.0 / n
    zstd_bpw = {k: v * 8.0 / n for k, v in tr["zstd_ref"].items()}
    return {"label": "synthetic_csprng_bf16_16MiB", "n_elems": n, "bits_per_weight": bpw, "zstd_bits_per_weight": zstd_bpw}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict = {"bf16": [], "fp16": [], "csprng_control": None}

    for p in BF16_MODELS:
        res = _agg_model(p, "BF16", zstd_sample_only=True)
        results["bf16"].append(res)
        b = res["bits_per_weight"]
        print(
            f"[BF16] {res['model']:22s} ({res['elapsed_sec']:.1f}s) | "
            f"PEX3-t256={b['r1.pex3_t256']:.3f} PEX4-t256={b['r1.pex4_t256']:.3f} "
            f"PEX3-ten={b['r1.pex3_tensor']:.3f} EXP3-8={b['r2.exp3_8_compact']:.3f} "
            f"EXP3-8g={b['r2.exp3_8_gpu']:.3f} PH32-t1024={b['r3.phuff32.t1024_u32sync']:.3f} "
            f"DF11={b['r3.df11.e8_b512']:.3f} tANS={b['r3.ptans4.L2048_t1024']:.3f} "
            f"Huff16={b['r3.huff16_ideal']:.3f}",
            flush=True,
        )

    for p in FP16_MODELS:
        res = _agg_model(p, "F16", zstd_sample_only=True)
        results["fp16"].append(res)
        b = res["bits_per_weight"]
        print(
            f"[F16 ] {res['model']:22s} ({res['elapsed_sec']:.1f}s) | "
            f"PEX3-t256={b['r1.pex3_t256']:.3f} PEX4-t256={b['r1.pex4_t256']:.3f} "
            f"EXP3-8={b['r2.exp3_8_compact']:.3f} DF11={b['r3.df11.e8_b512']:.3f} "
            f"Huff16={b['r3.huff16_ideal']:.3f}",
            flush=True,
        )

    ctrl = _csprng_control()
    results["csprng_control"] = ctrl
    cb = ctrl["bits_per_weight"]
    print(
        f"[CTRL] CSPRNG 16MiB           | "
        f"PEX3-t256={cb['r1.pex3_t256']:.4f} EXP3-8={cb['r2.exp3_8_compact']:.4f} "
        f"DF11={cb['r3.df11.e8_b512']:.4f} tANS={cb['r3.ptans4.L2048_t1024']:.4f}"
    )

    out_path = OUT_DIR / "formats_report.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
