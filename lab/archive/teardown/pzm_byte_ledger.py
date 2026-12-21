#!/usr/bin/env python3
"""Exact single-assignment byte-ledger analyzer for Prism Archive (.pzm v1.0-v1.2).

Every byte of the `.pzm` file in [0, file_size) is assigned to EXACTLY ONE
top-level ledger bucket, with strict assertions:
  - No byte range overlaps another range.
  - Zero uncovered / gap / trailing bytes (unless reported explicitly).
  - sum(ledger_bytes.values()) == file_size.

For unencrypted archives, this analyzer also decodes the ArchiveIndex frame
(pure Python: Identity, Rans4x8, ContextRans, FieldLz v0/v1/v2) and verifies
every cluster descriptor against sequential frame offsets, reporting:
  - Uncompressed ArchiveIndex breakdown (cluster/chunk tables, paths, fixed
    metadata, and FileFormula trees by formula tag).
  - Per-StreamClass cluster raw & compressed totals.
  - Per-codec payload bytes (including FieldLz sub-streams and Identity raw
    fallbacks) and DAG recipe header overhead.
  - Per-peel-role uncompressed & deduplicated chunk totals.
"""

from __future__ import annotations

import argparse
import collections
import json
import struct
import sys
from pathlib import Path
from typing import Any

PZM_MAGIC_HEAD = b"PZM\x01"
PZM_MAGIC_TAIL = b"MZP\x01"
PZM_PARITY_MAGIC = b"PZMPAR01"

PZM_FLAG_ENCRYPTED = 0x0000_0001
PZM_FLAG_PARITY = 0x0000_0002
PZM_FLAG_EXT_FS_METADATA = 0x0000_0004
PZM_FLAG_KDF_ARGON2ID = 0x0000_0008

STREAM_CLASSES = {
    0: "SemiStructuredText",
    1: "ProseAndCode",
    2: "ImagePixels",
    3: "TypedNumericBinary",
    4: "ExecutableCode",
    5: "ReplayResiduals",
    6: "GenericBinary",
    7: "JpegDctGrid",
}

OPCODES = {
    0x00: "Identity",
    0x01: "Rans4x8",
    0x02: "FieldLz",
    0x03: "Transpose",
    0x04: "FloatPlane",
    0x05: "Delta",
    0x06: "ZigZag",
    0x07: "XorPrev",
    0x08: "RleZero",
    0x09: "Bitpack",
    0x0A: "DictGather",
    0x0B: "SplitJoin",
    0x0C: "StitchMask",
    0x0D: "Paeth2D",
    0x0E: "YCoCgR",
    0x0F: "BcjX86",
    0x10: "BcjArm64",
    0x11: "ReplayDeflate",
    0x12: "ContextRans",
    0x13: "DctSpatial",
    0x14: "DctAdaptive",
}

FORMULA_TAGS = {
    0: "DirectChunks",
    1: "PeeledDeflate",
    2: "PeeledPng",
    3: "PeeledZip",
    4: "PeeledPdf",
    5: "PeeledJpeg",
    6: "PeeledJpegV2",
    7: "PeeledTar",
    8: "Spliced",
}

CTX_MODE_NAMES = {0: "HI4", 1: "LEX16", 2: "MAG16"}

SCALE = 4096
RANS_L = 1 << 23


def _build_ctx_tabs() -> dict[int, list[int]]:
    hi4 = [i >> 4 for i in range(256)]
    lex16 = []
    for b in range(256):
        if b in (9, 10, 13):
            lex16.append(1)
        elif b < 32:
            lex16.append(0)
        elif b == 32:
            lex16.append(2)
        elif b in (ord("<"), ord(">")):
            lex16.append(3)
        elif b in (ord("/"), ord("=")):
            lex16.append(4)
        elif b in (ord('"'), ord("'")):
            lex16.append(5)
        elif ord("0") <= b <= ord("9"):
            lex16.append(6)
        elif ord("A") <= b <= ord("Z"):
            lex16.append(7)
        elif b in (ord("a"), ord("e"), ord("i"), ord("o"), ord("u")):
            lex16.append(8)
        elif b in (ord("r"), ord("s"), ord("t"), ord("l"), ord("n"), ord("c"), ord("h"), ord("d")):
            lex16.append(9)
        elif ord("a") <= b <= ord("z"):
            lex16.append(10)
        elif b < 128:
            lex16.append(11)
        elif 0xC0 <= b <= 0xDF:
            lex16.append(12)
        elif 0xE0 <= b <= 0xEF:
            lex16.append(13)
        elif 0x80 <= b <= 0x9F:
            lex16.append(14)
        else:
            lex16.append(15)
    mag16 = []
    for i in range(256):
        mag = i if i < 128 else 256 - i
        neg = 1 if i >= 128 else 0
        if mag == 0:
            mag16.append(0)
        elif mag == 1:
            mag16.append(1 + neg)
        elif mag == 2:
            mag16.append(3 + neg)
        elif mag <= 4:
            mag16.append(5 + neg)
        elif mag <= 8:
            mag16.append(7 + neg)
        elif mag <= 16:
            mag16.append(9 + neg)
        elif mag <= 32:
            mag16.append(11 + neg)
        elif mag <= 64:
            mag16.append(13)
        else:
            mag16.append(14 + neg)
    return {0: hi4, 1: lex16, 2: mag16}


CTX_TABS = _build_ctx_tabs()


def read_varint(buf: bytes, cur: int) -> tuple[int, int]:
    val = 0
    shift = 0
    for i in range(10):
        if cur >= len(buf):
            raise ValueError(f"truncated varint at offset {cur}")
        b = buf[cur]
        cur += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            if i > 0 and b == 0:
                raise ValueError("overlong varint")
            return val, cur
        shift += 7
    raise ValueError("varint overflow")


def decode_dist_slot_header(slot: int) -> tuple[int, int]:
    if slot < 4:
        return slot, 0
    bits = slot >> 1
    mid = slot & 1
    n_extra = bits - 1
    base = (2 | mid) << n_extra
    return base, n_extra


def rans_decode_4x(inp: bytes, expected_len: int) -> bytes:
    if not inp:
        raise ValueError("empty rans input")
    mode = inp[0]
    if mode == 0x00:
        if expected_len != 0:
            raise ValueError("rans empty length mismatch")
        return b""
    if mode == 0x01:
        sym = inp[1]
        length, _ = read_varint(inp, 2)
        if length != expected_len:
            raise ValueError("rans const length mismatch")
        return bytes([sym]) * expected_len
    if mode == 0x02:
        raw = inp[1:]
        if len(raw) != expected_len:
            raise ValueError("rans raw length mismatch")
        return raw
    if mode != 0x03:
        raise ValueError(f"unknown rans mode {mode}")
    out_len, cur = read_varint(inp, 1)
    if out_len != expected_len:
        raise ValueError("rans4 length mismatch")
    bitmap = inp[cur : cur + 32]
    cur += 32
    lut = [0] * SCALE
    cum = 0
    for sym in range(256):
        if bitmap[sym >> 3] & (1 << (sym & 7)):
            raw_f, cur = read_varint(inp, cur)
            freq = raw_f + 1
            for j in range(freq):
                lut[cum + j] = (sym, freq, j)  # type: ignore[call-overload]
            cum += freq
    if cum != SCALE:
        raise ValueError(f"rans freq sum {cum} != {SCALE}")
    s0, s1, s2, s3 = struct.unpack_from("<4I", inp, cur)
    cur += 16
    ptr = cur
    out = bytearray(out_len)
    quads = out_len // 4
    pos = 0
    for _ in range(quads):
        e0 = lut[s0 & 0xFFF]
        e1 = lut[s1 & 0xFFF]
        e2 = lut[s2 & 0xFFF]
        e3 = lut[s3 & 0xFFF]
        out[pos] = e0[0]
        out[pos + 1] = e1[0]
        out[pos + 2] = e2[0]
        out[pos + 3] = e3[0]
        pos += 4
        s0 = e0[1] * (s0 >> 12) + e0[2]
        s1 = e1[1] * (s1 >> 12) + e1[2]
        s2 = e2[1] * (s2 >> 12) + e2[2]
        s3 = e3[1] * (s3 >> 12) + e3[2]
        while s0 < RANS_L:
            s0 = (s0 << 8) | inp[ptr]
            ptr += 1
        while s1 < RANS_L:
            s1 = (s1 << 8) | inp[ptr]
            ptr += 1
        while s2 < RANS_L:
            s2 = (s2 << 8) | inp[ptr]
            ptr += 1
        while s3 < RANS_L:
            s3 = (s3 << 8) | inp[ptr]
            ptr += 1
    rem = out_len - quads * 4
    states = [s0, s1, s2, s3]
    for r in range(rem):
        s = states[r]
        e = lut[s & 0xFFF]
        out[pos + r] = e[0]
        s = e[1] * (s >> 12) + e[2]
        while s < RANS_L:
            s = (s << 8) | inp[ptr]
            ptr += 1
        states[r] = s
    return bytes(out)


def context_rans_decode(inp: bytes, mode: int, expected_len: int) -> bytes:
    mask = struct.unpack_from("<H", inp, 0)[0]
    if expected_len == 0:
        return b""
    cur = 2
    buckets: dict[int, bytes] = {}
    for c in range(16):
        if mask & (1 << c):
            rlen, cur = read_varint(inp, cur)
            clen, cur = read_varint(inp, cur)
            buckets[c] = rans_decode_4x(inp[cur : cur + clen], rlen)
            cur += clen
    tab = CTX_TABS.get(mode, CTX_TABS[2])
    cursors = {c: 0 for c in buckets}
    out = bytearray(expected_len)
    prev = 0
    for i in range(expected_len):
        c = tab[prev]
        p = cursors[c]
        b = buckets[c][p]
        cursors[c] = p + 1
        out[i] = b
        prev = b
    return bytes(out)


def unpack_multi_rans16(inp: bytes) -> dict[int, bytes]:
    count, cur = read_varint(inp, 0)
    if count != 16:
        raise ValueError(f"expected 16 buckets, got {count}")
    mask = struct.unpack_from("<I", inp, cur)[0]
    cur += 4
    buckets: dict[int, bytes] = {}
    for c in range(16):
        if mask & (1 << c):
            rlen, cur = read_varint(inp, cur)
            clen, cur = read_varint(inp, cur)
            buckets[c] = rans_decode_4x(inp[cur : cur + clen], rlen)
            cur += clen
    return buckets


class _LsbBitReader:
    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0
        self.acc = 0
        self.bits = 0

    def read(self, nbits: int) -> int:
        if nbits == 0:
            return 0
        while self.bits < nbits:
            if self.pos >= len(self.buf):
                raise ValueError("bitreader EOF")
            self.acc |= self.buf[self.pos] << self.bits
            self.pos += 1
            self.bits += 8
        val = self.acc & ((1 << nbits) - 1)
        self.acc >>= nbits
        self.bits -= nbits
        return val


def _copy_match(out: bytearray, dist: int, ml: int) -> None:
    if dist >= ml:
        start = len(out) - dist
        out.extend(out[start : start + ml])
    else:
        for _ in range(ml):
            out.append(out[-dist])


def field_lz_decode_v1(lits: bytes, toks: bytes, exts: bytes, offs: bytes, expected_len: int) -> bytes:
    out = bytearray()
    lc = ec = oc = 0
    rep = [1, 4, 8, 16]
    for tok in toks:
        lit_code = (tok >> 5) & 7
        off_code = (tok >> 2) & 7
        ml_code = tok & 3
        if lit_code < 7:
            lit_len = lit_code
        else:
            ex, ec = read_varint(exts, ec)
            lit_len = 7 + ex
        if lit_len:
            out.extend(lits[lc : lc + lit_len])
            lc += lit_len
        if off_code == 7:
            break
        if ml_code < 3:
            ml = 3 + ml_code
        else:
            ex, ec = read_varint(exts, ec)
            ml = 6 + ex
        if off_code < 4:
            d = rep[off_code]
            rep.insert(0, rep.pop(off_code))
        elif off_code == 4:
            d = offs[oc] + 1
            oc += 1
            rep = [d, rep[0], rep[1], rep[2]]
        elif off_code == 5:
            d = struct.unpack_from("<H", offs, oc)[0] + 257
            oc += 2
            rep = [d, rep[0], rep[1], rep[2]]
        elif off_code == 6:
            d = (offs[oc] | (offs[oc + 1] << 8) | (offs[oc + 2] << 16)) + 65793
            oc += 3
            rep = [d, rep[0], rep[1], rep[2]]
        else:
            raise ValueError(f"bad v1 off_code {off_code}")
        _copy_match(out, d, ml)
    if len(out) != expected_len:
        raise ValueError(f"field_lz v1 len {len(out)} != {expected_len}")
    return bytes(out)


def field_lz_decode_v2(
    lits: bytes | None,
    lit_buckets: dict[int, bytes] | None,
    ctx_mode: int,
    toks: bytes,
    exts: bytes,
    dslots: bytes,
    dbits: bytes,
    expected_len: int,
) -> bytes:
    out = bytearray()
    lc = ec = sc = 0
    lit_curs = {c: 0 for c in (lit_buckets or {})}
    tab = CTX_TABS.get(ctx_mode, CTX_TABS[2])
    br = _LsbBitReader(dbits)
    rep = [1, 4, 8, 16]
    for tok in toks:
        lit_code = (tok >> 6) & 3
        off_code = (tok >> 3) & 7
        ml_code = tok & 7
        if lit_code < 3:
            lit_len = lit_code
        else:
            ex, ec = read_varint(exts, ec)
            lit_len = 3 + ex
        if lit_len:
            if lit_buckets is not None:
                prev_b = out[-1] if out else 0
                for _ in range(lit_len):
                    c = tab[prev_b]
                    p = lit_curs[c]
                    b = lit_buckets[c][p]
                    lit_curs[c] = p + 1
                    out.append(b)
                    prev_b = b
            else:
                assert lits is not None
                out.extend(lits[lc : lc + lit_len])
                lc += lit_len
        if off_code == 7:
            break
        if ml_code < 7:
            ml = 3 + ml_code
        else:
            ex, ec = read_varint(exts, ec)
            ml = 10 + ex
        if off_code < 4:
            d = rep[off_code]
            rep.insert(0, rep.pop(off_code))
        elif off_code == 4:
            slot = dslots[sc]
            sc += 1
            base, nbits = decode_dist_slot_header(slot)
            extra = br.read(nbits)
            d = base + extra + 1
            rep = [d, rep[0], rep[1], rep[2]]
        else:
            raise ValueError(f"bad v2 off_code {off_code}")
        _copy_match(out, d, ml)
    if len(out) != expected_len:
        raise ValueError(f"field_lz v2 len {len(out)} != {expected_len}")
    return bytes(out)


def decode_dag_recipe(buf: bytes, cur: int) -> tuple[list[dict[str, Any]], int]:
    start = cur
    n_nodes, cur = read_varint(buf, cur)
    nodes = []
    for _ in range(n_nodes):
        op_byte = buf[cur]
        cur += 1
        op_name = OPCODES.get(op_byte, f"Unknown_0x{op_byte:02x}")
        out_len, cur = read_varint(buf, cur)
        param_len, cur = read_varint(buf, cur)
        params = buf[cur : cur + param_len]
        cur += param_len
        n_in, cur = read_varint(buf, cur)
        inputs = []
        for _ in range(n_in):
            tag = buf[cur]
            cur += 1
            if tag == 0:
                offset, cur = read_varint(buf, cur)
                length, cur = read_varint(buf, cur)
                inputs.append({"kind": "raw", "offset": offset, "len": length})
            elif tag == 1:
                idx = buf[cur]
                cur += 1
                inputs.append({"kind": "node", "idx": idx})
            else:
                raise ValueError(f"invalid DAG input tag {tag}")
        nodes.append(
            {
                "op_byte": op_byte,
                "op": op_name,
                "out_len": out_len,
                "params": params,
                "inputs": inputs,
            }
        )
    return nodes, cur - start


def execute_index_dag(nodes: list[dict[str, Any]], payload: bytes) -> bytes:
    outs: list[bytes] = []

    def resolve(inp: dict[str, Any]) -> bytes:
        if inp["kind"] == "raw":
            o = inp["offset"]
            return payload[o : o + inp["len"]]
        return outs[inp["idx"]]

    for nd in nodes:
        op = nd["op"]
        out_len = nd["out_len"]
        params = nd["params"]
        if op == "Identity":
            res = resolve(nd["inputs"][0])
        elif op == "Rans4x8":
            res = rans_decode_4x(resolve(nd["inputs"][0]), out_len)
        elif op == "ContextRans":
            mode = params[0] if params else 0
            res = context_rans_decode(resolve(nd["inputs"][0]), mode, out_len)
        elif op == "FieldLz":
            mode = params[0] if params else 0
            if mode == 0:
                res = field_lz_decode_v1(
                    resolve(nd["inputs"][0]),
                    resolve(nd["inputs"][1]),
                    resolve(nd["inputs"][2]),
                    resolve(nd["inputs"][3]),
                    out_len,
                )
            elif mode == 1:
                res = field_lz_decode_v2(
                    resolve(nd["inputs"][0]),
                    None,
                    0,
                    resolve(nd["inputs"][1]),
                    resolve(nd["inputs"][2]),
                    resolve(nd["inputs"][3]),
                    resolve(nd["inputs"][4]),
                    out_len,
                )
            elif mode == 2:
                buckets = unpack_multi_rans16(resolve(nd["inputs"][0]))
                res = field_lz_decode_v2(
                    None,
                    buckets,
                    params[1],
                    resolve(nd["inputs"][1]),
                    resolve(nd["inputs"][2]),
                    resolve(nd["inputs"][3]),
                    resolve(nd["inputs"][4]),
                    out_len,
                )
            else:
                raise ValueError(f"unsupported FieldLz mode {mode}")
        else:
            raise ValueError(f"index DAG uses unsupported opcode {op}")
        outs.append(res)
    return outs[-1]


def parse_formula(buf: bytes, cur: int, role_counts: dict[str, int], chunk_roles: dict[int, str], default_role: str = "direct_file_data") -> tuple[dict[str, Any], int]:
    tag = buf[cur]
    cur += 1
    fname = FORMULA_TAGS.get(tag, f"Unknown_{tag}")
    role_counts[fname] = role_counts.get(fname, 0) + 1

    def mark(cid: int, role: str) -> None:
        if cid not in chunk_roles:
            chunk_roles[cid] = role

    if tag == 0:  # DirectChunks
        n, cur = read_varint(buf, cur)
        ids = []
        for _ in range(n):
            cid, cur = read_varint(buf, cur)
            mark(cid, default_role)
            ids.append(cid)
        return {"tag": fname, "chunks": ids}, cur
    if tag == 1:  # PeeledDeflate
        n, cur = read_varint(buf, cur)
        cids = []
        for _ in range(n):
            cid, cur = read_varint(buf, cur)
            mark(cid, "deflate_canonical")
            cids.append(cid)
        rc, cur = read_varint(buf, cur)
        mark(rc, "deflate_recipe")
        olen, cur = read_varint(buf, cur)
        return {"tag": fname, "chunks": cids, "recipe": rc, "original_len": olen}, cur
    if tag == 2:  # PeeledPng
        bpp = buf[cur]
        cur += 1
        stride, cur = read_varint(buf, cur)
        ycocg = buf[cur] != 0
        cur += 1
        fc, cur = read_varint(buf, cur)
        mark(fc, "png_filters")
        n, cur = read_varint(buf, cur)
        pc = []
        for _ in range(n):
            cid, cur = read_varint(buf, cur)
            mark(cid, "png_pixels")
            pc.append(cid)
        rc, cur = read_varint(buf, cur)
        mark(rc, "png_recipe")
        olen, cur = read_varint(buf, cur)
        return {"tag": fname, "bpp": bpp, "stride": stride, "ycocg": ycocg, "filter": fc, "pixels": pc, "recipe": rc, "original_len": olen}, cur
    if tag == 3:  # PeeledZip
        gc, cur = read_varint(buf, cur)
        mark(gc, "zip_gap_blob")
        n, cur = read_varint(buf, cur)
        entries = []
        for _ in range(n):
            pg, cur = read_varint(buf, cur)
            mark(pg, "zip_gap_blob")
            _po, cur = read_varint(buf, cur)
            _pl, cur = read_varint(buf, cur)
            is_def = buf[cur] != 0
            cur += 1
            inner, cur = parse_formula(buf, cur, role_counts, chunk_roles, default_role="zip_entry_inner")
            has_rc = buf[cur] != 0
            cur += 1
            drc = None
            if has_rc:
                drc, cur = read_varint(buf, cur)
                mark(drc, "zip_deflate_recipe")
            _ecl, cur = read_varint(buf, cur)
            entries.append({"is_deflated": is_def, "inner": inner, "recipe": drc})
        _so, cur = read_varint(buf, cur)
        _sl, cur = read_varint(buf, cur)
        olen, cur = read_varint(buf, cur)
        return {"tag": fname, "gap": gc, "entries": len(entries), "original_len": olen}, cur
    if tag == 4:  # PeeledPdf
        gc, cur = read_varint(buf, cur)
        mark(gc, "pdf_gap_blob")
        n, cur = read_varint(buf, cur)
        for _ in range(n):
            _po, cur = read_varint(buf, cur)
            _pl, cur = read_varint(buf, cur)
            cn, cur = read_varint(buf, cur)
            for _ in range(cn):
                cid, cur = read_varint(buf, cur)
                mark(cid, "pdf_stream_canonical")
            rc, cur = read_varint(buf, cur)
            mark(rc, "pdf_stream_recipe")
            _ecl, cur = read_varint(buf, cur)
        _so, cur = read_varint(buf, cur)
        _sl, cur = read_varint(buf, cur)
        olen, cur = read_varint(buf, cur)
        return {"tag": fname, "gap": gc, "segments": n, "original_len": olen}, cur
    if tag == 5:  # PeeledJpeg
        for _ in range(10):
            cid, cur = read_varint(buf, cur)
            mark(cid, "jpeg_v1_stream")
        rc, cur = read_varint(buf, cur)
        mark(rc, "jpeg_recipe")
        olen, cur = read_varint(buf, cur)
        return {"tag": fname, "recipe": rc, "original_len": olen}, cur
    if tag == 6:  # PeeledJpegV2
        ncomp, cur = read_varint(buf, cur)
        for _ in range(ncomp):
            cn, cur = read_varint(buf, cur)
            for _ in range(cn):
                cid, cur = read_varint(buf, cur)
                mark(cid, "jpeg_dct_grid")
        rc, cur = read_varint(buf, cur)
        mark(rc, "jpeg_recipe")
        olen, cur = read_varint(buf, cur)
        return {"tag": fname, "ncomp": ncomp, "recipe": rc, "original_len": olen}, cur
    if tag == 7:  # PeeledTar
        gc, cur = read_varint(buf, cur)
        mark(gc, "tar_gap_blob")
        n, cur = read_varint(buf, cur)
        for _ in range(n):
            _po, cur = read_varint(buf, cur)
            _pl, cur = read_varint(buf, cur)
            _inner, cur = parse_formula(buf, cur, role_counts, chunk_roles, default_role="tar_entry_inner")
            _el, cur = read_varint(buf, cur)
        _so, cur = read_varint(buf, cur)
        _sl, cur = read_varint(buf, cur)
        olen, cur = read_varint(buf, cur)
        return {"tag": fname, "gap": gc, "entries": n, "original_len": olen}, cur
    if tag == 8:  # Spliced
        base, cur = parse_formula(buf, cur, role_counts, chunk_roles, default_role=default_role)
        n, cur = read_varint(buf, cur)
        for _ in range(n):
            _at, cur = read_varint(buf, cur)
            _inner, cur = parse_formula(buf, cur, role_counts, chunk_roles, default_role="pdf_spliced_jpeg")
            _el, cur = read_varint(buf, cur)
        olen, cur = read_varint(buf, cur)
        return {"tag": fname, "base": base["tag"], "inserts": n, "original_len": olen}, cur
    raise ValueError(f"unknown FileFormula tag {tag}")


def parse_archive_index(idx_raw: bytes) -> dict[str, Any]:
    cur = 0
    t0 = cur
    n_clusters, cur = read_varint(idx_raw, cur)
    clusters = []
    for _ in range(n_clusters):
        foff, cur = read_varint(idx_raw, cur)
        clen, cur = read_varint(idx_raw, cur)
        ulen, cur = read_varint(idx_raw, cur)
        cls = idx_raw[cur]
        crc = struct.unpack_from("<I", idx_raw, cur + 1)[0]
        cur += 5
        clusters.append(
            {
                "file_offset": foff,
                "compressed_len": clen,
                "uncompressed_len": ulen,
                "stream_class": cls,
                "stream_class_name": STREAM_CLASSES.get(cls, f"Class_{cls}"),
                "crc32": crc,
            }
        )
    cluster_table_raw = cur - t0

    t1 = cur
    n_chunks, cur = read_varint(idx_raw, cur)
    chunks = []
    for _ in range(n_chunks):
        cid, cur = read_varint(idx_raw, cur)
        off, cur = read_varint(idx_raw, cur)
        length, cur = read_varint(idx_raw, cur)
        chunks.append({"cluster_id": cid, "offset_in_cluster": off, "len": length})
    chunk_table_raw = cur - t1

    t2 = cur
    n_files, cur = read_varint(idx_raw, cur)
    file_count_varint_bytes = cur - t2
    paths_raw = 0
    fixed_meta_raw = 0
    formulas_raw = 0
    formulas_raw_by_tag: dict[str, int] = collections.defaultdict(int)
    formula_counts: dict[str, int] = {}
    chunk_roles: dict[int, str] = {}
    total_original_bytes = 0
    files_info = []
    for _ in range(n_files):
        p0 = cur
        plen, cur = read_varint(idx_raw, cur)
        path_bytes = idx_raw[cur : cur + plen]
        cur += plen
        paths_raw += cur - p0
        path_str = path_bytes.decode("utf-8", errors="replace")

        m0 = cur
        orig_sz, cur = read_varint(idx_raw, cur)
        mode, cur = read_varint(idx_raw, cur)
        mtime, cur = read_varint(idx_raw, cur)
        cur += 32  # sha256
        fixed_meta_raw += cur - m0
        total_original_bytes += orig_sz

        f0 = cur
        finfo, cur = parse_formula(idx_raw, cur, formula_counts, chunk_roles)
        flen = cur - f0
        formulas_raw += flen
        formulas_raw_by_tag[finfo["tag"]] += flen
        files_info.append({"path": path_str, "original_size": orig_sz, "mode": mode, "mtime": mtime, "formula": finfo["tag"]})

    assert cur == len(idx_raw), f"ArchiveIndex trailing bytes: {cur} != {len(idx_raw)}"
    uncomp_breakdown = {
        "cluster_table_raw": cluster_table_raw,
        "chunk_table_raw": chunk_table_raw,
        "file_count_header_raw": file_count_varint_bytes,
        "file_paths_raw": paths_raw,
        "file_fixed_meta_raw": fixed_meta_raw,
        "file_formulas_raw": formulas_raw,
    }
    assert sum(uncomp_breakdown.values()) == len(idx_raw)

    return {
        "clusters": clusters,
        "chunks": chunks,
        "files": files_info,
        "total_original_bytes": total_original_bytes,
        "uncompressed_bytes": len(idx_raw),
        "uncompressed_breakdown": uncomp_breakdown,
        "formulas_raw_by_tag": dict(sorted(formulas_raw_by_tag.items())),
        "formula_counts": dict(sorted(formula_counts.items())),
        "chunk_roles": chunk_roles,
    }


def classify_dag_payload(
    nodes: list[dict[str, Any]],
    payload: bytes,
    frame_base_offset: int,
    recipe_len: int,
) -> tuple[dict[str, int], dict[str, int], str]:
    """Assign EVERY byte in `payload` to exactly one opcode/role bucket."""
    # Map each raw slice range -> consuming node info; verify no overlaps or gaps.
    spans: list[tuple[int, int, str]] = []
    root_op = nodes[-1]["op"]
    pipeline = " -> ".join(n["op"] for n in nodes)

    def node_label(nd: dict[str, Any], inp_idx: int) -> str:
        op = nd["op"]
        if op == "Identity":
            return "raw_fallback_identity"
        if op == "Rans4x8":
            return "codec_rans4x8"
        if op == "ContextRans":
            m = nd["params"][0] if nd["params"] else 0
            return f"codec_context_rans_{CTX_MODE_NAMES.get(m, str(m)).lower()}"
        if op == "FieldLz":
            mode = nd["params"][0] if nd["params"] else 0
            if mode == 0:
                names = ["lits", "toks", "exts", "offs"]
                return f"raw_field_lz_m0_{names[inp_idx]}"
            if mode == 1:
                names = ["lits", "toks", "exts", "dist_slots", "dist_bits"]
                return f"raw_field_lz_m1_{names[inp_idx]}"
            if mode == 2:
                if inp_idx == 0:
                    cm = nd["params"][1] if len(nd["params"]) > 1 else 0
                    return f"codec_field_lz_truectx_lits_{CTX_MODE_NAMES.get(cm, str(cm)).lower()}"
                names = ["lits", "toks", "exts", "dist_slots", "dist_bits"]
                return f"raw_field_lz_m2_{names[inp_idx]}"
        if op == "DctAdaptive":
            return "codec_dct_adaptive"
        if op == "DctSpatial":
            names = ["dc_packed", "eob_packed", "ac_packed", "eob_nz_packed", "extra_bits"]
            return f"codec_dct_spatial_{names[inp_idx]}"
        return f"codec_{op.lower()}_in{inp_idx}"

    for nd in nodes:
        for i, inp in enumerate(nd["inputs"]):
            if inp["kind"] == "raw":
                s = inp["offset"]
                e = s + inp["len"]
                if e > len(payload):
                    raise ValueError(f"raw slice [{s}..{e}] exceeds payload {len(payload)}")
                spans.append((s, e, node_label(nd, i)))

    spans.sort(key=lambda t: (t[0], t[1]))
    by_codec: dict[str, int] = collections.defaultdict(int)
    by_top: dict[str, int] = collections.defaultdict(int)
    cursor = 0
    for s, e, label in spans:
        if s < cursor:
            raise ValueError(f"overlapping raw slice at frame offset {frame_base_offset + recipe_len + s} (< {cursor})")
        if s > cursor:
            gap = s - cursor
            by_codec["unreferenced_payload_gap"] += gap
            by_top["unreferenced_payload_gap"] += gap
        length = e - s
        by_codec[label] += length
        if label == "raw_fallback_identity":
            by_top["raw_fallback_payloads"] += length
        elif label.startswith("raw_field_lz_"):
            by_top["uncompressed_field_lz_slices"] += length
        else:
            by_top["compressed_codec_payloads"] += length
        cursor = e
    if cursor < len(payload):
        tail = len(payload) - cursor
        by_codec["unreferenced_payload_tail"] += tail
        by_top["unreferenced_payload_tail"] += tail

    assert sum(by_codec.values()) == len(payload)
    assert sum(by_top.values()) == len(payload)
    return dict(by_codec), dict(by_top), pipeline


def analyze_pzm(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    file_size = len(data)
    if file_size < 36:
        raise ValueError(f"{path}: too small ({file_size} B)")

    if data[:4] != PZM_MAGIC_HEAD:
        raise ValueError(f"{path}: bad magic {data[:4]!r}")
    flags = struct.unpack_from("<I", data, 4)[0]
    encrypted = bool(flags & PZM_FLAG_ENCRYPTED)
    has_parity = bool(flags & PZM_FLAG_PARITY)
    ext_fs = bool(flags & PZM_FLAG_EXT_FS_METADATA)
    has_argon2 = bool(flags & PZM_FLAG_KDF_ARGON2ID)

    if not encrypted:
        header_len = 8
    elif not has_argon2:
        header_len = 24
    else:
        header_len = 36

    if data[-4:] != PZM_MAGIC_TAIL:
        raise ValueError(f"{path}: bad footer magic {data[-4:]!r}")
    idx_offset, idx_comp_len, idx_raw_len, idx_crc = struct.unpack_from("<QQII", data, file_size - 28)
    footer_start = file_size - 28

    # Top-level exact byte ledger: every byte in [0, file_size) assigned exactly once.
    ledger: dict[str, int] = collections.defaultdict(int)
    ledger["container_header"] = header_len
    ledger["container_footer"] = 28

    idx_end = idx_offset + idx_comp_len
    if idx_end != footer_start:
        ledger["gap_between_index_and_footer"] = footer_start - idx_end

    # Parse Index frame
    idx_disk_frame = data[idx_offset:idx_end]
    index_info: dict[str, Any] | None = None
    idx_codec_breakdown: dict[str, int] = {}
    if encrypted:
        ledger["aead_tags"] += 16
        ledger["index_encrypted_body"] = idx_comp_len - 16
    else:
        idx_nodes, idx_recipe_len = decode_dag_recipe(idx_disk_frame, 0)
        idx_payload = idx_disk_frame[idx_recipe_len:]
        ledger["index_dag_recipe"] = idx_recipe_len
        idx_codec_breakdown, idx_top, idx_pipeline = classify_dag_payload(
            idx_nodes, idx_payload, idx_offset, idx_recipe_len
        )
        for k, v in idx_top.items():
            ledger[f"index_{k}"] += v
        idx_raw = execute_index_dag(idx_nodes, idx_payload)
        assert len(idx_raw) == idx_raw_len, f"decoded index {len(idx_raw)} != header {idx_raw_len}"
        index_info = parse_archive_index(idx_raw)
        index_info["compressed_len"] = idx_comp_len
        index_info["dag_recipe_bytes"] = idx_recipe_len
        index_info["pipeline"] = idx_pipeline
        index_info["payload_by_codec"] = idx_codec_breakdown

    # Walk cluster frames & optional parity block using ArchiveIndex descriptors (or fail if encrypted)
    codec_totals: dict[str, int] = collections.defaultdict(int)
    class_totals: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"count": 0, "raw_bytes": 0, "disk_bytes": 0, "recipe_bytes": 0, "payload_bytes": 0})
    pipeline_totals: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"count": 0, "raw_bytes": 0, "disk_bytes": 0})
    chunk_role_raw: dict[str, int] = collections.defaultdict(int)
    chunk_role_count: dict[str, int] = collections.defaultdict(int)
    cluster_details: list[dict[str, Any]] = []
    parity_bytes = 0

    if index_info is not None:
        cursor = header_len
        for cid, cd in enumerate(index_info["clusters"]):
            foff = cd["file_offset"]
            clen = cd["compressed_len"]
            ulen = cd["uncompressed_len"]
            cls_name = cd["stream_class_name"]
            if foff > cursor:
                ledger["gap_before_cluster"] += foff - cursor
            assert foff == cursor, f"cluster {cid} offset {foff} != cursor {cursor}"
            frame = data[foff : foff + clen]
            nodes, rlen = decode_dag_recipe(frame, 0)
            payload = frame[rlen:]
            by_codec, by_top, pipeline = classify_dag_payload(nodes, payload, foff, rlen)
            ledger["cluster_dag_recipes"] += rlen
            for k, v in by_top.items():
                ledger[k] += v
            for k, v in by_codec.items():
                codec_totals[k] += v
            ct = class_totals[cls_name]
            ct["count"] += 1
            ct["raw_bytes"] += ulen
            ct["disk_bytes"] += clen
            ct["recipe_bytes"] += rlen
            ct["payload_bytes"] += len(payload)
            pt = pipeline_totals[pipeline]
            pt["count"] += 1
            pt["raw_bytes"] += ulen
            pt["disk_bytes"] += clen
            cluster_details.append(
                {
                    "id": cid,
                    "class": cls_name,
                    "raw_bytes": ulen,
                    "disk_bytes": clen,
                    "recipe_bytes": rlen,
                    "ratio_pct": round(clen * 100.0 / ulen, 2) if ulen else 0.0,
                    "nodes": len(nodes),
                    "pipeline": pipeline,
                    "payload_by_codec": by_codec,
                }
            )
            cursor = foff + clen

        if has_parity and cursor + 12 <= idx_offset and data[cursor : cursor + 8] == PZM_PARITY_MAGIC:
            plen = struct.unpack_from("<I", data, cursor + 8)[0]
            ledger["parity_header"] += 12
            ledger["parity_stripe"] += plen
            parity_bytes = 12 + plen
            cursor += 12 + plen
        if cursor < idx_offset:
            ledger["gap_before_index"] += idx_offset - cursor

        # Unique chunk raw bytes by peel role
        for ch_id, ch in enumerate(index_info["chunks"]):
            role = index_info["chunk_roles"].get(ch_id, "unreferenced_chunk")
            chunk_role_raw[role] += ch["len"]
            chunk_role_count[role] += 1
    else:
        ledger["encrypted_cluster_and_parity_bytes"] = idx_offset - header_len

    ledger_sum = sum(ledger.values())
    assert ledger_sum == file_size, f"{path}: ledger sum {ledger_sum} != file_size {file_size}"

    # Verify codec_totals + cluster_dag_recipes match cluster disk bytes
    if index_info is not None:
        cluster_disk_sum = sum(c["compressed_len"] for c in index_info["clusters"])
        assert sum(codec_totals.values()) + ledger["cluster_dag_recipes"] == cluster_disk_sum
        assert (
            header_len
            + cluster_disk_sum
            + parity_bytes
            + idx_comp_len
            + 28
            + ledger.get("gap_before_cluster", 0)
            + ledger.get("gap_before_index", 0)
            + ledger.get("gap_between_index_and_footer", 0)
            == file_size
        )

    return {
        "archive_path": str(path),
        "file_size": file_size,
        "flags": {
            "raw": flags,
            "encrypted": encrypted,
            "parity": has_parity,
            "ext_fs_metadata": ext_fs,
            "argon2id": has_argon2,
        },
        "ledger_exact_bytes": dict(sorted(ledger.items(), key=lambda kv: -kv[1])),
        "ledger_sum": ledger_sum,
        "ledger_matches_file_size": ledger_sum == file_size,
        "codec_payload_bytes": dict(sorted(codec_totals.items(), key=lambda kv: -kv[1])),
        "stream_classes": dict(sorted(class_totals.items(), key=lambda kv: -kv[1]["disk_bytes"])),
        "pipelines_top": dict(sorted(pipeline_totals.items(), key=lambda kv: -kv[1]["disk_bytes"])[:20]),
        "chunk_roles_unique_raw_bytes": dict(sorted(chunk_role_raw.items(), key=lambda kv: -kv[1])),
        "chunk_roles_unique_count": dict(sorted(chunk_role_count.items(), key=lambda kv: -kv[1])),
        "index": None
        if index_info is None
        else {
            "compressed_len": index_info["compressed_len"],
            "dag_recipe_bytes": index_info["dag_recipe_bytes"],
            "pipeline": index_info["pipeline"],
            "payload_by_codec": index_info["payload_by_codec"],
            "uncompressed_bytes": index_info["uncompressed_bytes"],
            "uncompressed_breakdown": index_info["uncompressed_breakdown"],
            "formulas_raw_by_tag": index_info["formulas_raw_by_tag"],
            "formula_counts": index_info["formula_counts"],
            "file_count": len(index_info["files"]),
            "chunk_count": len(index_info["chunks"]),
            "cluster_count": len(index_info["clusters"]),
            "total_original_bytes": index_info["total_original_bytes"],
            "unique_cluster_raw_bytes": sum(c["uncompressed_len"] for c in index_info["clusters"]),
        },
        "clusters": cluster_details,
    }


def print_summary(rep: dict[str, Any]) -> None:
    sz = rep["file_size"]
    idx = rep["index"]
    print(f"=== {rep['archive_path']} ({sz:,} B) ===")
    if idx:
        orig = idx["total_original_bytes"]
        pct = sz * 100.0 / orig if orig else 0.0
        print(
            f"  original={orig:,} B | archive={sz:,} B ({pct:.2f}%) | "
            f"files={idx['file_count']} chunks={idx['chunk_count']} clusters={idx['cluster_count']} | "
            f"unique_cluster_raw={idx['unique_cluster_raw_bytes']:,} B"
        )
    print(f"  Exact byte ledger (sum={rep['ledger_sum']:,} == {sz:,}, OK={rep['ledger_matches_file_size']}):")
    for k, v in rep["ledger_exact_bytes"].items():
        print(f"    {k:<36} {v:>12,} B  ({v * 100.0 / sz:6.2f}%)")
    if rep["codec_payload_bytes"]:
        print("  Cluster payload by codec/slice:")
        for k, v in rep["codec_payload_bytes"].items():
            print(f"    {k:<36} {v:>12,} B  ({v * 100.0 / sz:6.2f}%)")
    if rep["stream_classes"]:
        print("  By StreamClass:")
        for k, v in rep["stream_classes"].items():
            pct = v["disk_bytes"] * 100.0 / v["raw_bytes"] if v["raw_bytes"] else 0.0
            print(
                f"    {k:<22} n={v['count']:>3} raw={v['raw_bytes']:>11,} B -> disk={v['disk_bytes']:>10,} B ({pct:6.2f}%) recipe={v['recipe_bytes']:,} B"
            )
    if idx:
        print(
            f"  Index frame: {idx['compressed_len']:,} B disk (recipe={idx['dag_recipe_bytes']} B, "
            f"raw={idx['uncompressed_bytes']:,} B, pipeline={idx['pipeline']})"
        )
        print("    Raw index breakdown:", idx["uncompressed_breakdown"])
        print("    Formula counts:", idx["formula_counts"])
        print("    Formula raw bytes by tag:", idx["formulas_raw_by_tag"])
        print("  Unique chunk raw bytes by peel role:")
        for k, v in rep["chunk_roles_unique_raw_bytes"].items():
            print(f"    {k:<26} {v:>12,} B  (n={rep['chunk_roles_unique_count'][k]})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact .pzm byte-ledger analyzer")
    ap.add_argument("archives", nargs="+", type=Path, help=".pzm file(s) to analyze")
    ap.add_argument("--json", type=Path, help="Write full JSON report to this path")
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout summary")
    args = ap.parse_args()

    reports = []
    for p in args.archives:
        rep = analyze_pzm(p)
        reports.append(rep)
        if not args.quiet:
            print_summary(rep)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = reports[0] if len(reports) == 1 else {"reports": reports}
        args.json.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
