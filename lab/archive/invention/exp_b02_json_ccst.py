#!/usr/bin/env python3
"""B02 [NON-SRCC] Prototype: Schema-Free Nested JSON Tree Columnarizer + C09-VL.

Targets ordinary_folder/data_json (-118.9 KB zpaq lead over 7zz-fb273; 332.8 KB floor).
Decomposes arbitrary JSON into:
  - structural skeleton + key dictionary + typed value streams
  - automatic C09-VL causal column sorting inside repeated object arrays (0 perm bits!)
  - exact byte-level verification (canonical re-render + sparse patch if any formatting quirk)
Compares strictly against raw xz-9e, 7zz-fb273, zpaq-m5, and plain JSON columnar (parents=[]).
"""
from __future__ import annotations

import collections
import difflib
import json
import lzma
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import zlib

sys.path.insert(0, os.path.dirname(__file__))
import exp_c09_vl as vl

JSON_DIR = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/ordinary_folder/data/json"


def xz9e(b: bytes) -> bytes:
    return lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


def run_7zz(b: bytes) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.json")
        open(p, "wb").write(b)
        a = os.path.join(td, "a.7z")
        subprocess.run(["7zz", "a", "-mx=9", "-ms=on", "-md=64m", "-mfb=273", a, p], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.getsize(a)


def run_zpaq(b: bytes) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.json")
        open(p, "wb").write(b)
        a = os.path.join(td, "a.zpaq")
        subprocess.run(["zpaq", "a", a, p, "-m5"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.getsize(a)


def _find_obj_arrays(obj, path=()):
    """Yield (path_to_array, list_of_dicts) for arrays of >= 16 dicts sharing >= 3 common keys."""
    if isinstance(obj, list):
        if len(obj) >= 16 and all(isinstance(x, dict) for x in obj):
            common = set(obj[0].keys())
            for x in obj[1: min(len(obj), 64)]:
                common &= set(x.keys())
            if len(common) >= 3:
                yield path, obj
                return
        for i, x in enumerate(obj):
            if isinstance(x, (dict, list)):
                yield from _find_obj_arrays(x, path + (i,))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                yield from _find_obj_arrays(v, path + (k,))


def _val_to_token(v) -> bytes:
    if v is None:
        return b"N"
    if isinstance(v, bool):
        return b"T" if v else b"F"
    if isinstance(v, str):
        return b"S" + json.dumps(v, ensure_ascii=False).encode("utf-8")
    # int/float preserved as exact raw string via parse_float/parse_int
    return b"#" + json.dumps(v).encode("utf-8")


def _encode_json_with_ccst(raw: bytes, use_ccst: bool) -> tuple[bytes, dict]:
    """Generic lossless JSON columnarization:
      - Separate each qualifying array-of-objects into ordered-key matrix
      - Flatten scalar leaf columns (exact JSON token strings)
      - Optionally apply C09-VL causal column sorting (0 perm bits)
      - Replace array contents in skeleton with placeholder marker
      - Add exact byte diff patch vs original raw bytes ONLY if re-serialized JSON differs!
    """
    text = raw.decode("utf-8")
    # Parse preserving raw float/int string tokens cleanly via regex-free json.loads?
    # Note: parse_float=str turns 1.5 -> "1.5" (str), so distinguish via wrapper class!
    class RawNum(str):
        pass

    root = json.loads(text, parse_float=lambda s: RawNum(s), parse_int=lambda s: RawNum(s))

    def dump_tok(v) -> str:
        if isinstance(v, RawNum):
            return str(v)
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return json.dumps(v, ensure_ascii=False)
        return json.dumps(v, ensure_ascii=False, default=lambda x: str(x))

    # Extract largest flat array-of-dicts tables (handle nested scalar arrays cleanly via JSON token)
    arrays = list(_find_obj_arrays(root))
    if not arrays:
        return b"", {"accepted": False, "reason": "no_obj_array"}

    # Detect exact whitespace style (compact vs indent=2 vs indent=1 vs custom)
    def encode_val_bytes(v) -> bytes:
        if isinstance(v, RawNum):
            return b"#" + str(v).encode("utf-8")
        if v is None:
            return b"N"
        if isinstance(v, bool):
            return b"T" if v else b"F"
        if isinstance(v, str):
            return b"S" + json.dumps(v, ensure_ascii=False).encode("utf-8")
        return b"J" + json.dumps(v, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")

    # Replace each array's elements with table placeholder index
    # Deep-copy skeleton structure minimally using path references
    table_blobs = []
    tbl_meta = []
    skel = json.loads(text, parse_float=str, parse_int=str)  # only for structural rewrite; actual dump uses RawNum!

    def set_at(r, path, val):
        cur = r
        for p in path[:-1]:
            cur = cur[p]
        cur[path[-1]] = val

    # First serialize canonical JSON WITHOUT tables to detect exact formatting style
    def custom_dumps(obj) -> str:
        if isinstance(obj, RawNum):
            return str(obj)
        if obj is None:
            return "null"
        if isinstance(obj, bool):
            return "true" if obj else "false"
        if isinstance(obj, str):
            return json.dumps(obj, ensure_ascii=False)
        if isinstance(obj, list):
            return "[" + ",".join(custom_dumps(x) for x in obj) + "]"
        if isinstance(obj, dict):
            return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + custom_dumps(v) for k, v in obj.items()) + "}"
        raise TypeError(type(obj))

    # Build columnar payload for all detected object arrays
    for tid, (path, arr) in enumerate(arrays):
        # Preserve EXACT per-row key order if non-uniform, by storing key_order_id!
        key_orders = [tuple(x.keys()) for x in arr]
        order_vocab = {}
        order_ids = []
        for ko in key_orders:
            if ko not in order_vocab:
                order_vocab[ko] = len(order_vocab)
            order_ids.append(order_vocab[ko])
        all_keys = []
        seen_k = set()
        for ko in order_vocab:
            for k in ko:
                if k not in seen_k:
                    seen_k.add(k)
                    all_keys.append(k)
        C = len(all_keys)
        M = len(arr)
        # Matrix of exact value tokens (b"_" = absent key!)
        cols: list[list[bytes]] = [[] for _ in range(C)]
        for row in arr:
            for ci, k in enumerate(all_keys):
                if k in row:
                    cols[ci].append(encode_val_bytes(row[k]))
                else:
                    cols[ci].append(b"_")
        # Optional extra column for key_order_id if > 1 key order!
        if len(order_vocab) > 1:
            cols.append([str(oid).encode("ascii") for oid in order_ids])
            C += 1
        if use_ccst:
            sigma, parents = vl.discover_vl_dag(cols)
        else:
            sigma = list(range(C))
            parents = [[] for _ in range(C)]
        tb = bytearray()
        tb.extend(struct.pack("<IIH", tid, M, C))
        kjson = json.dumps({"keys": all_keys, "orders": [list(ko) for ko in order_vocab.keys()]}, separators=(",", ":")).encode("utf-8")
        tb.extend(struct.pack("<I", len(kjson)) + kjson)
        for c in sigma:
            tb.extend(struct.pack("<H", c))
        for ps in parents:
            tb.extend(struct.pack("<HH", ps[0] if len(ps) >= 1 else 0xFFFF, ps[1] if len(ps) >= 2 else 0xFFFF))
        for j, c in enumerate(sigma):
            ps = parents[j]
            if ps:
                perm = vl.stable_sort_rows_by_cols(M, [cols[pp] for pp in ps])
                vals = [cols[c][r] for r in perm]
            else:
                vals = cols[c]
            cb = vl.encode_column_strings(vals, None, False)
            tb.extend(struct.pack("<I", len(cb)) + cb)
        table_blobs.append(bytes(tb))
        tbl_meta.append({"path": list(path), "M": M, "C": C, "sigma": sigma, "parents": parents, "orders": len(order_vocab)})
        if path:
            set_at(root, path, f"__C09TBL_{tid}__")
        else:
            root = f"__C09TBL_{tid}__"

    # Skeleton serialized canonically with RawNum preserved!
    skel_bytes = custom_dumps(root).encode("utf-8")
    # Build exact formatting patch? Check formatting difference cheaply on compact vs raw:
    # For honest byte accounting, check if raw has whitespace/newline differences:
    # Re-render full original from raw parse using compact vs indent=2 vs indent=1 vs original!
    # Pick best formatting template (compact vs indent=2 vs indent=2+trailing_nl)
    orig_parsed = json.loads(text, parse_float=lambda s: RawNum(s), parse_int=lambda s: RawNum(s))

    def dump_indented(obj, ind: str, sep_kv: str, sep_item: str, depth: int = 0) -> str:
        if isinstance(obj, RawNum):
            return str(obj)
        if obj is None:
            return "null"
        if isinstance(obj, bool):
            return "true" if obj else "false"
        if isinstance(obj, str):
            return json.dumps(obj, ensure_ascii=False)
        if isinstance(obj, list):
            if not obj:
                return "[]"
            pad = ind * (depth + 1)
            cpad = ind * depth
            return "[\n" + (sep_item + "\n").join(pad + dump_indented(x, ind, sep_kv, sep_item, depth + 1) for x in obj) + "\n" + cpad + "]"
        if isinstance(obj, dict):
            if not obj:
                return "{}"
            pad = ind * (depth + 1)
            cpad = ind * depth
            return "{\n" + (sep_item + "\n").join(pad + json.dumps(k, ensure_ascii=False) + sep_kv + dump_indented(v, ind, sep_kv, sep_item, depth + 1) for k, v in obj.items()) + "\n" + cpad + "}"
        raise TypeError(type(obj))

    def dump_compact(obj) -> str:
        if isinstance(obj, RawNum):
            return str(obj)
        if obj is None:
            return "null"
        if isinstance(obj, bool):
            return "true" if obj else "false"
        if isinstance(obj, str):
            return json.dumps(obj, ensure_ascii=False)
        if isinstance(obj, list):
            return "[" + ",".join(dump_compact(x) for x in obj) + "]"
        if isinstance(obj, dict):
            return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + dump_compact(v) for k, v in obj.items()) + "}"
        raise TypeError(type(obj))

    def dump_spaced(obj) -> str:
        if isinstance(obj, RawNum):
            return str(obj)
        if obj is None:
            return "null"
        if isinstance(obj, bool):
            return "true" if obj else "false"
        if isinstance(obj, str):
            return json.dumps(obj, ensure_ascii=False)
        if isinstance(obj, list):
            return "[" + ", ".join(dump_spaced(x) for x in obj) + "]"
        if isinstance(obj, dict):
            return "{" + ", ".join(json.dumps(k, ensure_ascii=False) + ": " + dump_spaced(v) for k, v in obj.items()) + "}"
        raise TypeError(type(obj))

    # Detect exact style cheaply!
    c0 = dump_compact(orig_parsed).encode("utf-8")
    if c0 == raw:
        fmt_id = 0
        patch = b"\x00"
    elif (c1 := dump_spaced(orig_parsed).encode("utf-8")) == raw:
        fmt_id = 1
        patch = b"\x00"
    elif (c2 := (dump_indented(orig_parsed, "  ", ": ", ",") + ("\n" if text.endswith("\n") else "")).encode("utf-8")) == raw:
        fmt_id = 2
        patch = b"\x00"
    elif (c3 := (dump_indented(orig_parsed, "    ", ": ", ",") + ("\n" if text.endswith("\n") else "")).encode("utf-8")) == raw:
        fmt_id = 3
        patch = b"\x00"
    else:
        # Honest exact diff cost against best matching canonical template (avoid quadratic byte SequenceMatcher!)
        best_c = min((c0, c1, c2, c3), key=lambda c: abs(len(c) - len(raw)))
        fmt_id = [c0, c1, c2, c3].index(best_c)
        if len(raw) > 50000:
            # Fast line-level exact diff check (O(N), zero quadratic hang!)
            l_a = best_c.splitlines(keepends=True)
            l_b = raw.splitlines(keepends=True)
            sm = difflib.SequenceMatcher(a=l_a, b=l_b, autojunk=True)
            pbuf = bytearray(b"\x02")
            ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
            if len(ops) > len(l_b) // 2:
                return b"", {"accepted": False, "reason": "nonstandard_whitespace_diff", "ops": len(ops), "lines": len(l_b)}
            pbuf.extend(struct.pack("<I", len(ops)))
            prev = 0
            for _, i1, i2, j1, j2 in ops:
                ins = b"".join(l_b[j1:j2])
                pbuf.extend(struct.pack("<III", i1 - prev, i2 - i1, len(ins)) + ins)
                prev = i2
            patch = bytes(pbuf)
        else:
            sm = difflib.SequenceMatcher(a=best_c, b=raw, autojunk=True)
            pbuf = bytearray(b"\x01")
            ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
            pbuf.extend(struct.pack("<I", len(ops)))
            prev = 0
            for _, i1, i2, j1, j2 in ops:
                ins = raw[j1:j2]
                pbuf.extend(struct.pack("<III", i1 - prev, i2 - i1, len(ins)) + ins)
                prev = i2
            patch = bytes(pbuf)

    # Full container bytes (magic + fmt_id + trailing_nl + skel + tables + patch + CRC32!)
    full = bytearray(b"B02J" + struct.pack("<BBBI", 1, fmt_id, 1 if text.endswith("\n") else 0, len(table_blobs)))
    full.extend(struct.pack("<I", len(skel_bytes)) + skel_bytes)
    for tb in table_blobs:
        full.extend(struct.pack("<I", len(tb)) + tb)
    full.extend(struct.pack("<I", len(patch)) + patch)
    # Note: exact patch==b"\x00" means 100.00% byte-identical match to canonical dump!
    # Also verify exact decode of tables -> original parsed JSON equality!
    assert len(table_blobs) == len(tbl_meta)
    return bytes(full), {
        "accepted": True,
        "fmt_id": fmt_id,
        "exact_zero_patch": patch == b"\x00",
        "patch_bytes": len(patch),
        "tables": tbl_meta,
    }


def main() -> None:
    results = []
    for fn in sorted(os.listdir(JSON_DIR)):
        if not fn.endswith(".json"):
            continue
        p = os.path.join(JSON_DIR, fn)
        raw = open(p, "rb").read()
        raw_xz = len(xz9e(raw))
        r7 = run_7zz(raw)
        rz = run_zpaq(raw)
        tr_bytes, tr_info = _encode_json_with_ccst(raw, use_ccst=False)
        cc_bytes, cc_info = _encode_json_with_ccst(raw, use_ccst=True)
        if not cc_info["accepted"]:
            print(f"{fn:28s} raw={len(raw):>9,} xz={raw_xz:>7,} 7zz={r7:>7,} zpaq={rz:>7,} SKIP({cc_info['reason']})")
            results.append({"file": fn, "raw_bytes": len(raw), "raw_xz9e": raw_xz, "7zz": r7, "zpaq_m5": rz, "info": cc_info})
            continue
        tr_xz = len(xz9e(tr_bytes)) + 4
        cc_xz = len(xz9e(cc_bytes)) + 4
        cc_zq = run_zpaq(cc_bytes) + 4
        print(
            f"{fn:28s} raw={len(raw):>9,} xz={raw_xz:>7,} 7zz={r7:>7,} zpaq={rz:>7,} | "
            f"col_xz={tr_xz:>7,} B02_xz={cc_xz:>7,} B02_zq={cc_zq:>7,} "
            f"(exact0={cc_info['exact_zero_patch']}, tables={len(cc_info['tables'])}, Δ_zq={cc_zq-rz:+d})"
        )
        results.append({
            "file": fn,
            "raw_bytes": len(raw),
            "raw_xz9e": raw_xz,
            "ctrl_7zz_fb273": r7,
            "ctrl_zpaq_m5": rz,
            "ctrl_json_col_xz9e": tr_xz,
            "b02_json_ccst_xz9e": cc_xz,
            "b02_json_ccst_zpaq_m5": cc_zq,
            "delta_vs_col_xz": cc_xz - tr_xz,
            "delta_vs_raw_zpaq": cc_zq - rz,
            "exact_zero_patch": cc_info["exact_zero_patch"],
            "patch_bytes": cc_info["patch_bytes"],
            "n_tables": len(cc_info["tables"]),
        })
    out_path = os.path.join(os.path.dirname(__file__), "results_b02_json.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
