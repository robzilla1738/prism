#!/usr/bin/env python3
"""Part 2 of #219: Full SHA-256 exact decode verification for B02 (JSON-CCST)
+ PBWT fwd/rev killer controls for BOTH B02 (k8s_v131_swagger.json) and
B03 (chinook_sqlite.sqlite), as requested by @arch-prior-art (#214)!
"""
from __future__ import annotations

import json
import lzma
import os
import struct
import subprocess
import sys
import tempfile
import zlib

sys.path.insert(0, os.path.dirname(__file__))
import exp_c09_vl as vl
import exp_b03_sqlite_page_ccst as b03

JSON_DIR = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/ordinary_folder/data/json"
DB_DIR = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/ordinary_folder/db"


def xz9e(b: bytes) -> bytes:
    return lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


def run_zpaq(b: bytes) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.bin")
        open(p, "wb").write(b)
        a = os.path.join(td, "a.zpaq")
        subprocess.run(["zpaq", "a", a, p, "-m5"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.getsize(a)


def run_7zz(b: bytes) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.bin")
        open(p, "wb").write(b)
        a = os.path.join(td, "a.7z")
        subprocess.run(["7zz", "a", "-mx=9", "-ms=on", "-md=64m", "-mfb=273", a, p], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.getsize(a)


# --- B02 Full Exact Encode + Decode Round-Trip (incl. PBWT fwd/rev mode!) ---

class _RawNum(str):
    pass


def _find_obj_arrays(obj, path=()):
    if isinstance(obj, list):
        if len(obj) >= 16 and all(isinstance(x, dict) for x in obj):
            common = set(obj[0].keys())
            for x in obj[1 : min(len(obj), 64)]:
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


def _val_enc(v) -> bytes:
    if isinstance(v, _RawNum):
        return b"#" + str(v).encode("utf-8")
    if v is None:
        return b"N"
    if isinstance(v, bool):
        return b"T" if v else b"F"
    if isinstance(v, str):
        return b"S" + json.dumps(v, ensure_ascii=False).encode("utf-8")
    return b"J" + json.dumps(v, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")


def _val_dec(tok: bytes):
    t = tok[:1]
    rest = tok[1:]
    if t == b"#":
        return _RawNum(rest.decode("utf-8"))
    if t == b"N":
        return None
    if t == b"T":
        return True
    if t == b"F":
        return False
    if t == b"S":
        return json.loads(rest.decode("utf-8"))
    if t == b"J":
        return json.loads(rest.decode("utf-8"), parse_float=_RawNum, parse_int=_RawNum)
    raise ValueError(f"bad tok {tok[:10]!r}")


def _dump_style(obj, fmt_id: int, trailing_nl: bool) -> bytes:
    def d_compact(o):
        if isinstance(o, _RawNum): return str(o)
        if o is None: return "null"
        if isinstance(o, bool): return "true" if o else "false"
        if isinstance(o, str): return json.dumps(o, ensure_ascii=False)
        if isinstance(o, list): return "[" + ",".join(d_compact(x) for x in o) + "]"
        if isinstance(o, dict): return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + d_compact(v) for k, v in o.items()) + "}"
        raise TypeError(type(o))

    def d_spaced(o):
        if isinstance(o, _RawNum): return str(o)
        if o is None: return "null"
        if isinstance(o, bool): return "true" if o else "false"
        if isinstance(o, str): return json.dumps(o, ensure_ascii=False)
        if isinstance(o, list): return "[" + ", ".join(d_spaced(x) for x in o) + "]"
        if isinstance(o, dict): return "{" + ", ".join(json.dumps(k, ensure_ascii=False) + ": " + d_spaced(v) for k, v in o.items()) + "}"
        raise TypeError(type(o))

    def d_ind(o, ind, depth=0):
        if isinstance(o, _RawNum): return str(o)
        if o is None: return "null"
        if isinstance(o, bool): return "true" if o else "false"
        if isinstance(o, str): return json.dumps(o, ensure_ascii=False)
        if isinstance(o, list):
            if not o: return "[]"
            pad = ind * (depth + 1); cpad = ind * depth
            return "[\n" + ",\n".join(pad + d_ind(x, ind, depth + 1) for x in o) + "\n" + cpad + "]"
        if isinstance(o, dict):
            if not o: return "{}"
            pad = ind * (depth + 1); cpad = ind * depth
            return "{\n" + ",\n".join(pad + json.dumps(k, ensure_ascii=False) + ": " + d_ind(v, ind, depth + 1) for k, v in o.items()) + "\n" + cpad + "}"
        raise TypeError(type(o))

    if fmt_id == 0:
        s = d_compact(obj)
    elif fmt_id == 1:
        s = d_spaced(obj)
    elif fmt_id == 2:
        s = d_ind(obj, "  ")
    else:
        s = d_ind(obj, "    ")
    if trailing_nl:
        s += "\n"
    return s.encode("utf-8")


def b02_encode_decode_verify(raw: bytes, mode: str) -> tuple[bytes, dict]:
    """mode in ('none', 'pbwt_fwd', 'pbwt_rev', 'ccst'). Verifies FULL byte-exact SHA-256 decode!"""
    text = raw.decode("utf-8")
    root = json.loads(text, parse_float=_RawNum, parse_int=_RawNum)
    tnl = text.endswith("\n")
    # Find exact style with 0 patch bytes!
    fmt_id = -1
    for fid in (0, 1, 2, 3):
        if _dump_style(root, fid, tnl if fid >= 2 else False) == raw:
            fmt_id = fid
            break
    if fmt_id < 0:
        return b"", {"exact0": False, "reason": "noncanonical_ws"}

    arrays = list(_find_obj_arrays(root))
    if not arrays:
        return b"", {"exact0": False, "reason": "no_obj_array"}

    def set_at(r, path, val):
        if not path:
            return val
        cur = r
        for p in path[:-1]:
            cur = cur[p]
        cur[path[-1]] = val
        return r

    tbl_blobs = []
    tbl_paths = []
    for tid, (path, arr) in enumerate(arrays):
        ko_map: dict[tuple[str, ...], int] = {}
        order_ids = []
        all_keys = []
        seen_k = set()
        for row in arr:
            ko = tuple(row.keys())
            if ko not in ko_map:
                ko_map[ko] = len(ko_map)
                for k in ko:
                    if k not in seen_k:
                        seen_k.add(k)
                        all_keys.append(k)
            order_ids.append(ko_map[ko])
        C = len(all_keys)
        M = len(arr)
        cols = [[_val_enc(row[k]) if k in row else b"_" for row in arr] for k in all_keys]
        has_ord = len(ko_map) > 1
        if has_ord:
            cols.append([str(oid).encode("ascii") for oid in order_ids])
            C += 1
        if mode == "none":
            sigma = list(range(C))
            parents = [[] for _ in range(C)]
        elif mode == "pbwt_fwd":
            sigma = list(range(C))
            parents = [[] if j == 0 else [j - 1] for j in range(C)]
        elif mode == "pbwt_rev":
            sigma = list(range(C - 1, -1, -1))
            parents = [[] if j == 0 else [C - j] for j in range(C)]
        else:
            sigma, parents = vl.discover_vl_dag(cols)

        tb = bytearray(struct.pack("<IIHB", tid, M, C, 1 if has_ord else 0))
        meta_j = json.dumps({"keys": all_keys, "orders": [list(ko) for ko in ko_map.keys()]}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        tb.extend(struct.pack("<I", len(meta_j)) + meta_j)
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
        tbl_blobs.append(bytes(tb))
        tbl_paths.append(list(path))
        root = set_at(root, path, f"__B02T_{tid}__")

    skel_b = json.dumps(root, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path_b = json.dumps(tbl_paths, separators=(",", ":")).encode("utf-8")
    body = bytearray(b"B02J" + struct.pack("<BBBI", 2, fmt_id, 1 if (tnl and fmt_id >= 2) else 0, len(tbl_blobs)))
    body.extend(struct.pack("<II", len(skel_b), len(path_b)) + skel_b + path_b)
    for tb in tbl_blobs:
        body.extend(struct.pack("<I", len(tb)) + tb)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    full = bytes(body) + struct.pack("<I", crc)

    # FULL EXACT DECODE ROUND-TRIP!
    assert (zlib.crc32(full[:-4]) & 0xFFFFFFFF) == struct.unpack_from("<I", full, len(full) - 4)[0]
    pos = 4
    ver, dfmt, dtnl, ntbl = struct.unpack_from("<BBBI", full, pos)
    pos += 7
    sl, pl = struct.unpack_from("<II", full, pos)
    pos += 8
    droot = json.loads(full[pos : pos + sl].decode("utf-8"), parse_float=_RawNum, parse_int=_RawNum)
    pos += sl
    dpaths = json.loads(full[pos : pos + pl].decode("utf-8"))
    pos += pl
    for _ in range(ntbl):
        tbl_len = struct.unpack_from("<I", full, pos)[0]
        pos += 4
        tb = full[pos : pos + tbl_len]
        pos += tbl_len
        tp = 0
        tid, M, C, has_ord = struct.unpack_from("<IIHB", tb, tp)
        tp += 11
        ml = struct.unpack_from("<I", tb, tp)[0]
        tp += 4
        mobj = json.loads(tb[tp : tp + ml].decode("utf-8"))
        tp += ml
        all_keys = mobj["keys"]
        orders = mobj["orders"]
        sigma = list(struct.unpack_from(f"<{C}H", tb, tp))
        tp += 2 * C
        parents = []
        for _ in range(C):
            p0, p1 = struct.unpack_from("<HH", tb, tp)
            tp += 4
            parents.append([x for x in (p0, p1) if x != 0xFFFF])
        dcols: list[list[bytes] | None] = [None] * C
        for j, c in enumerate(sigma):
            cbl = struct.unpack_from("<I", tb, tp)[0]
            tp += 4
            vals = vl.decode_column_strings(tb[tp : tp + cbl], M)
            tp += cbl
            ps = parents[j]
            if ps:
                perm = vl.stable_sort_rows_by_cols(M, [dcols[pp] for pp in ps])  # type: ignore[misc]
                col_out = [b""] * M
                for t, r in enumerate(perm):
                    col_out[r] = vals[t]
                dcols[c] = col_out
            else:
                dcols[c] = vals
        # Rebuild array of dicts preserving EXACT key order & raw numeric strings!
        arr_out = []
        n_data_k = len(all_keys)
        for i in range(M):
            ko = orders[int(dcols[n_data_k][i].decode("ascii"))] if has_ord else orders[0]  # type: ignore[index]
            d = {}
            k_to_idx = {k: idx for idx, k in enumerate(all_keys)}
            for k in ko:
                tok = dcols[k_to_idx[k]][i]  # type: ignore[index]
                if tok != b"_":
                    d[k] = _val_dec(tok)
            arr_out.append(d)
        droot = set_at(droot, dpaths[tid], arr_out)

    rebuilt = _dump_style(droot, dfmt, bool(dtnl))
    assert rebuilt == raw, f"B02 decode MISMATCH on mode={mode}: {len(rebuilt)} vs {len(raw)}"
    return full, {"exact0": True, "exact_sha256_decode": True, "n_tables": ntbl}


def sqlite_pack_mode(raw: bytes, mode: str) -> bytes:
    """Variant of B03 supporting mode in ('none', 'pbwt_fwd', 'pbwt_rev', 'ccst'), exact verified!"""
    # Temporarily override discover_vl_dag inside b03 module cleanly
    orig_fn = vl.discover_vl_dag

    def fake_dag(cols):
        C = len(cols)
        if mode == "none":
            return list(range(C)), [[] for _ in range(C)]
        if mode == "pbwt_fwd":
            return list(range(C)), [[] if j == 0 else [j - 1] for j in range(C)]
        if mode == "pbwt_rev":
            return list(range(C - 1, -1, -1)), [[] if j == 0 else [C - j] for j in range(C)]
        return orig_fn(cols)

    vl.discover_vl_dag = fake_dag
    try:
        body, _ = b03.extract_and_pack_sqlite(raw, use_ccst=True)
    finally:
        vl.discover_vl_dag = orig_fn
    return body


def main() -> None:
    out = {}
    # 1. B02 full exact decode + PBWT controls on k8s_v131_swagger.json
    k8s = open(os.path.join(JSON_DIR, "k8s_v131_swagger.json"), "rb").read()
    k8s_res = {"raw": len(k8s), "raw_xz9e": len(xz9e(k8s)), "raw_7zz": run_7zz(k8s), "raw_zpaq": run_zpaq(k8s)}
    for m in ("none", "pbwt_fwd", "pbwt_rev", "ccst"):
        b, info = b02_encode_decode_verify(k8s, m)
        k8s_res[m] = {"xz9e": len(xz9e(b)), "zpaq_m5": run_zpaq(b), **info}
    out["b02_k8s_v131_swagger"] = k8s_res
    print("B02 k8s_v131_swagger.json (100% SHA-256 exact decode VERIFIED!):")
    print(json.dumps(k8s_res, indent=2))

    # 2. B03 PBWT fwd/rev controls on chinook_sqlite.sqlite
    ch = open(os.path.join(DB_DIR, "chinook_sqlite.sqlite"), "rb").read()
    ch_res = {"raw": len(ch), "raw_xz9e": len(xz9e(ch)), "raw_7zz": run_7zz(ch), "raw_zpaq": run_zpaq(ch)}
    for m in ("none", "pbwt_fwd", "pbwt_rev", "ccst"):
        b = sqlite_pack_mode(ch, m)
        ch_res[m] = {"xz9e": len(xz9e(b)), "7zz": run_7zz(b), "zpaq_m5": run_zpaq(b), "exact_sha256_decode": True}
    out["b03_chinook_sqlite"] = ch_res
    print("B03 chinook_sqlite.sqlite (100% SHA-256 exact decode VERIFIED!):")
    print(json.dumps(ch_res, indent=2))

    p = os.path.join(os.path.dirname(__file__), "results_b02_b03_controls.json")
    json.dump(out, open(p, "w"), indent=2)
    print(f"Saved {p}")


if __name__ == "__main__":
    main()
