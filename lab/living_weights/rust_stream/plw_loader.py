#!/usr/bin/env python3
"""Zero-re-encoding Python loader for pre-encoded `PLW\\x01` REX-4 / REX-3 execution archives.

Reads header/footer/directory in O(1), checks CRC32C/bounds via `struct`, and loads each
64B-aligned zero-copy REX tensor directly into MLX arrays (`mx.array`) with ZERO NumPy
encoding intermediates and ZERO raw `.safetensors` mmap!
"""
from __future__ import annotations

import mmap
import os
import struct
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

METAL_DIR = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/metal")
if str(METAL_DIR) not in sys.path:
    sys.path.insert(0, str(METAL_DIR))

from rex_core import (  # noqa: E402
    MODE_RAW,
    MODE_REX3_ILV128,
    MODE_REX3_ILV512,
    MODE_REX4_ILV64,
    MODE_REX4_ILV128,
    MODE_REX4_ILV512,
    RexMatrix,
)

HEADER_SIZE = 64
FOOTER_SIZE = 48
TILE_CODEC_RAW = 0
TILE_CODEC_CONST = 1
TILE_CODEC_REX = 9
REX_HDR_SIZE = 16
PLW_CLI = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target/lw-rust/release/plw-cli")

# Castagnoli CRC32C table (pure-Python fallback when plw-cli binary is unavailable).
_CRC32C_TABLE = None


def _crc32c_py(data: bytes | memoryview) -> int:
    global _CRC32C_TABLE
    if _CRC32C_TABLE is None:
        tbl = []
        for i in range(256):
            c = i
            for _ in range(8):
                c = (c >> 1) ^ 0x82F63B78 if (c & 1) else (c >> 1)
            tbl.append(c)
        _CRC32C_TABLE = tbl
    tbl = _CRC32C_TABLE
    c = 0xFFFFFFFF
    for b in data:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def _verify_archive_crcs(plw_path: Path, mm: mmap.mmap, hdr: bytes, ftr: bytes, db: bytes, dir_crc: int, tiles: list) -> None:
    if PLW_CLI.exists():
        p = subprocess.run([str(PLW_CLI), "verify", str(plw_path)], capture_output=True, text=True)
        if p.returncode != 0:
            raise ValueError(f"PLW integrity verification failed: {p.stderr.strip()}")
        return
    if _crc32c_py(hdr[:60]) != struct.unpack_from("<I", hdr, 60)[0]:
        raise ValueError("PLW header CRC32C mismatch")
    if _crc32c_py(ftr[:40]) != struct.unpack_from("<I", ftr, 40)[0]:
        raise ValueError("PLW footer CRC32C mismatch")
    if _crc32c_py(db) != dir_crc:
        raise ValueError("PLW directory CRC32C mismatch")
    with memoryview(mm) as mv:
        for ti, (off, stored_len, _codec, _tf, _res, _rcrc, scrc) in enumerate(tiles):
            with mv[off : off + stored_len] as sl:
                if _crc32c_py(sl) != scrc:
                    raise ValueError(f"PLW tile {ti} stored CRC32C mismatch")

_MODE_PARAMS = {
    MODE_REX4_ILV64: (False, 64, 96),
    MODE_REX4_ILV128: (False, 128, 192),
    MODE_REX4_ILV512: (False, 512, 768),
    MODE_REX3_ILV128: (True, 128, 176),
    MODE_REX3_ILV512: (True, 512, 704),
}


def _parse_plw_index(f) -> tuple[dict, list[dict], list[tuple[int, int, int, int, int, int]], bytes, bytes, bytes, int]:
    f.seek(0, os.SEEK_END)
    file_len = f.tell()
    if file_len < HEADER_SIZE + FOOTER_SIZE:
        raise ValueError("PLW file too small")
    f.seek(0)
    hdr = f.read(HEADER_SIZE)
    if hdr[:4] != b"PLW\x01":
        raise ValueError("bad PLW magic")
    version, flags, align_bytes, tile_bytes, orig_len, orig_hdr_len = struct.unpack_from("<HHIIQQ", hdr, 4)
    if version != 1:
        raise ValueError(f"unsupported PLW version {version}")

    f.seek(file_len - FOOTER_SIZE)
    ftr = f.read(FOOTER_SIZE)
    if ftr[44:48] != b"PLWE":
        raise ValueError("bad PLW footer magic")
    dir_off, dir_len, dir_crc, orig_crc, f_orig_len = struct.unpack_from("<QQIIQ", ftr, 0)
    if f_orig_len != orig_len or dir_off + dir_len != file_len - FOOTER_SIZE:
        raise ValueError("PLW header/footer mismatch")

    f.seek(dir_off)
    db = f.read(dir_len)
    seg_count, tile_count, _tensor_count, _dflags, _plen, _pcrc, meta_len = struct.unpack_from("<IIIIQII", db, 0)
    p = 32 + meta_len
    segs = []
    for _ in range(seg_count):
        kind, dtype_tag, ndim, _res, order_idx, raw_off, raw_len, t_start, t_count, t_elems, name_len = struct.unpack_from(
            "<BBBBIQQIIII", db, p
        )
        p += 40
        name = db[p : p + name_len].decode("utf-8")
        p += name_len
        shape = list(struct.unpack_from(f"<{ndim}Q", db, p))
        p += ndim * 8
        ds_len = db[p]
        p += 1
        dtype_str = db[p : p + ds_len].decode("utf-8")
        p += ds_len
        segs.append(
            {
                "kind": kind,
                "dtype_tag": dtype_tag,
                "dtype_str": dtype_str,
                "name": name,
                "shape": shape,
                "order_idx": order_idx,
                "raw_off": raw_off,
                "raw_len": raw_len,
                "t_start": t_start,
                "t_count": t_count,
                "t_elems": t_elems,
            }
        )
    tiles = [struct.unpack_from("<QIBBHII", db, p + i * 24) for i in range(tile_count)]
    # Each tile tuple: (offset, stored_len, codec, flags, reserved, raw_crc, stored_crc)
    info = {"flags": flags, "align_bytes": align_bytes, "orig_len": orig_len, "orig_crc": orig_crc}
    return info, segs, tiles, hdr, ftr, db, dir_crc


def _mlx_dtype(dtype_str: str):
    if dtype_str == "BF16":
        return mx.bfloat16
    if dtype_str == "F16":
        return mx.float16
    if dtype_str == "F32":
        return mx.float32
    raise ValueError(f"unsupported dtype for PLW REX loader: {dtype_str}")


def _load_one_plw_shard(
    plw_p: Path,
    weights: dict[str, RexMatrix | mx.array],
    verify_crc: bool,
) -> tuple[int, int, int, int]:
    """Load one verified PLW\\x01 shard into `weights`, rejecting duplicate keys and closing mmap."""
    if verify_crc and PLW_CLI.exists():
        p = subprocess.run([str(PLW_CLI), "verify", str(plw_p)], capture_output=True, text=True)
        if p.returncode != 0:
            raise ValueError(f"PLW integrity verification failed ({plw_p.name}): {p.stderr.strip()}")
    rex_count = 0
    raw_count = 0
    resident_bytes = 0
    orig_tensor_bytes = 0
    with open(plw_p, "rb", buffering=0) as f:
        info, segs, tiles, hdr, ftr, db, dir_crc = _parse_plw_index(f)
        # File-backed clean mmap during load avoids macOS Malloc Large retention (~230 MB on embed_tokens);
        # explicitly unmapped before returning so zero mappings remain during inference!
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if verify_crc and not PLW_CLI.exists():
                _verify_archive_crcs(plw_p, mm, hdr, ftr, db, dir_crc, tiles)
            for seg in segs:
                if seg["kind"] == 1:  # Gap
                    continue
                name = seg["name"]
                if name in weights:
                    raise ValueError(f"duplicate tensor across PLW shards: {name}")
                shape = tuple(seg["shape"])
                orig_tensor_bytes += seg["raw_len"]
                if seg["t_count"] == 0:
                    weights[name] = mx.zeros(shape, dtype=_mlx_dtype(seg["dtype_str"]))
                    continue

                if seg["t_count"] == 1:
                    off, stored_len, codec, _tflags, _res, _rcrc, _scrc = tiles[seg["t_start"]]
                    if codec == TILE_CODEC_REX:
                        mode, base_exp, _r0, n, k, esc_count = struct.unpack_from("<BBHIII", mm, off)
                        is_rex3, chunk_w, stride_b = _MODE_PARAMS[mode]
                        chunks = k // chunk_w
                        stream_bytes = n * chunks * stride_b
                        off_bytes = (n + 1) * 4
                        esc_sz = 1 if is_rex3 else 4
                        esc_bytes = esc_count * esc_sz
                        if REX_HDR_SIZE + stream_bytes + off_bytes + esc_bytes != stored_len:
                            raise ValueError(f"REX tile length mismatch on {name}")

                        s_off = off + REX_HDR_SIZE
                        stream_mx = mx.array(np.frombuffer(mm, dtype=np.uint32, count=stream_bytes // 4, offset=s_off).reshape(n, chunks, stride_b // 4))
                        o_off = s_off + stream_bytes
                        esc_off_mx = mx.array(np.frombuffer(mm, dtype=np.uint32, count=n + 1, offset=o_off))
                        e_off = o_off + off_bytes
                        if esc_count > 0:
                            esc_mx = mx.array(np.frombuffer(mm, dtype=np.uint8 if is_rex3 else np.uint32, count=esc_count, offset=e_off))
                        else:
                            esc_mx = mx.zeros((1,), dtype=mx.uint8 if is_rex3 else mx.uint32)

                        base_mx = mx.array([base_exp], dtype=mx.uint32)
                        esc_key = "esc_exps" if is_rex3 else "esc_items"
                        mat = RexMatrix(
                            mode=mode,
                            n=n,
                            k=k,
                            base_exp=base_exp,
                            arrays={
                                "stream": stream_mx,
                                "esc_off": esc_off_mx,
                                esc_key: esc_mx,
                                "base_arr": base_mx,
                            },
                            resident_bytes=stream_bytes + off_bytes + esc_bytes + 5,
                            orig_bytes=seg["raw_len"],
                            esc_count=esc_count,
                        )
                        mx.eval(stream_mx, esc_off_mx, esc_mx, base_mx)
                        weights[name] = mat
                        rex_count += 1
                        resident_bytes += mat.resident_bytes
                        continue

                    if codec == TILE_CODEC_RAW:
                        if seg["dtype_str"] == "BF16":
                            arr = mx.array(np.frombuffer(mm, dtype=np.uint16, count=stored_len // 2, offset=off).reshape(shape)).view(mx.bfloat16)
                        elif seg["dtype_str"] == "F32":
                            arr = mx.array(np.frombuffer(mm, dtype=np.float32, count=stored_len // 4, offset=off).reshape(shape))
                        elif seg["dtype_str"] == "F16":
                            arr = mx.array(np.frombuffer(mm, dtype=np.float16, count=stored_len // 2, offset=off).reshape(shape))
                        else:
                            raise ValueError(f"unsupported raw dtype on {name}: {seg['dtype_str']}")
                        mx.eval(arr)
                        if seg["dtype_str"] == "BF16" and len(shape) == 2:
                            weights[name] = RexMatrix(
                                mode=MODE_RAW,
                                n=shape[0],
                                k=shape[1],
                                base_exp=0,
                                arrays={"raw_u16": arr.view(mx.uint16)},
                                resident_bytes=seg["raw_len"],
                                orig_bytes=seg["raw_len"],
                                esc_count=0,
                            )
                        else:
                            weights[name] = arr
                        raw_count += 1
                        resident_bytes += seg["raw_len"]
                        continue

                    if codec == TILE_CODEC_CONST:
                        bval = mm[off]
                        raw_buf = bytearray([bval]) * seg["raw_len"]
                        arr = mx.array(np.frombuffer(raw_buf, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
                        del raw_buf
                        mx.eval(arr)
                        weights[name] = arr
                        raw_count += 1
                        resident_bytes += seg["raw_len"]
                        continue

                # Multi-tile raw fallback (e.g. 1D/ineligible tensors split across tiles).
                if all(tiles[seg["t_start"] + i][2] == TILE_CODEC_RAW for i in range(seg["t_count"])):
                    buf = bytearray()
                    for i in range(seg["t_count"]):
                        off, stored_len, _c, _tf, _r, _rc, _sc = tiles[seg["t_start"] + i]
                        buf.extend(mm[off : off + stored_len])
                    arr = mx.array(np.frombuffer(buf, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
                    del buf
                    mx.eval(arr)
                    weights[name] = arr
                    raw_count += 1
                    resident_bytes += seg["raw_len"]
                    continue

                raise ValueError(f"unsupported non-REX tile encoding on {name}")
        finally:
            mm.close()
    return rex_count, raw_count, resident_bytes, orig_tensor_bytes


def load_plw_rex_shards(
    plw_paths: list[str | Path],
    verify_crc: bool = True,
) -> tuple[dict[str, RexMatrix | mx.array], dict]:
    """Load one or more pre-encoded `PLW\\x01` REX-4 / REX-3 shards sequentially into MLX arrays."""
    paths = [Path(p) for p in plw_paths]
    if not paths:
        raise ValueError("no PLW shards provided")
    weights: dict[str, RexMatrix | mx.array] = {}
    rex_total = 0
    raw_total = 0
    res_total = 0
    orig_total = 0
    file_total = 0
    for p in paths:
        file_total += p.stat().st_size
        rc, wc, rb, ob = _load_one_plw_shard(p, weights, verify_crc)
        rex_total += rc
        raw_total += wc
        res_total += rb
        orig_total += ob
    mx.clear_cache()
    stats = {
        "plw_paths": [str(p) for p in paths],
        "shard_count": len(paths),
        "file_bytes": file_total,
        "orig_tensor_bytes": orig_total,
        "resident_bytes": res_total,
        "rex_matrices": rex_total,
        "raw_tensors": raw_total,
        "mx_active_bytes": mx.get_active_memory(),
        "mx_peak_bytes": mx.get_peak_memory(),
    }
    return weights, stats


def load_plw_rex_model(
    plw_path: str | Path | list[str | Path],
    verify_crc: bool = True,
) -> tuple[dict[str, RexMatrix | mx.array], dict]:
    """Load a single `.plw` file, a directory of sorted `*.plw` shards, or an explicit shard list."""
    if isinstance(plw_path, (list, tuple)):
        return load_plw_rex_shards(list(plw_path), verify_crc=verify_crc)
    p = Path(plw_path)
    if p.is_dir():
        shards = sorted(p.glob("*.plw"))
        if not shards:
            raise ValueError(f"no .plw shards found in {p}")
        return load_plw_rex_shards(shards, verify_crc=verify_crc)
    weights, stats = load_plw_rex_shards([p], verify_crc=verify_crc)
    stats["plw_path"] = str(p)
    return weights, stats
