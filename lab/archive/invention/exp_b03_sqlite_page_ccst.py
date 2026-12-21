#!/usr/bin/env python3
"""B03 [NON-SRCC] Prototype: SQLite / Fixed-Page B-Tree Record Columnarizer (Page-CCST).

Targets ordinary_folder/db_sqlite (chinook_sqlite.sqlite 1.01 MB: PZS v7 loses +124.8 KB
to zpaq-m5 168,396 B and +77.3 KB to 7zz-fb273 215,993 B!).
100% EXACT bit-for-bit reversible (preserves every page header, cell pointer, slack/freelist
byte, and B-tree split verbatim!).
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

DB_DIR = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/ordinary_folder/db"


def xz9e(b: bytes) -> bytes:
    return lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


def run_7zz(b: bytes) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.db")
        open(p, "wb").write(b)
        a = os.path.join(td, "a.7z")
        subprocess.run(["7zz", "a", "-mx=9", "-ms=on", "-md=64m", "-mfb=273", a, p], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.getsize(a)


def run_zpaq(b: bytes) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.db")
        open(p, "wb").write(b)
        a = os.path.join(td, "a.zpaq")
        subprocess.run(["zpaq", "a", a, p, "-m5"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.getsize(a)


def _read_sqlite_varint(buf: bytes, pos: int) -> tuple[int, int]:
    res = 0
    for i in range(8):
        b = buf[pos]
        pos += 1
        res = (res << 7) | (b & 0x7F)
        if not (b & 0x80):
            return res, pos
    b = buf[pos]
    pos += 1
    return (res << 8) | b, pos


def _serial_len(st: int) -> int:
    if st in (0, 8, 9):
        return 0
    if st == 1:
        return 1
    if st == 2:
        return 2
    if st == 3:
        return 3
    if st == 4:
        return 4
    if st == 5:
        return 6
    if st in (6, 7):
        return 8
    if st >= 12:
        return (st - 12) // 2
    return -1  # reserved 10, 11


def extract_and_pack_sqlite(raw: bytes, use_ccst: bool) -> tuple[bytes, dict]:
    """Losslessly split SQLite database pages:
      - Separate page headers + cell pointer arrays + slack + non-leaf pages verbatim
      - For every leaf table B-tree page (type 0x0D), group cells by exact column count / signature
      - Transpose typed column values (and optionally apply C09-VL causal column sorting!)
      - Verify 100% EXACT bit-for-bit reconstruction of the ENTIRE .sqlite file!"""
    if raw[:16] != b"SQLite format 3\x00":
        return b"", {"accepted": False, "reason": "not_sqlite"}
    page_sz = struct.unpack_from(">H", raw, 16)[0]
    if page_sz == 1:
        page_sz = 65536
    if len(raw) % page_sz != 0:
        return b"", {"accepted": False, "reason": "partial_page"}
    n_pages = len(raw) // page_sz

    # Build a mutable copy masking replaced cell payload spans (replaced verbatim during decode!)
    # Record list of (page_idx, cell_idx, cell_off, total_cell_len, payload_off, payload_len, rowid_bytes, hdr_len, serial_types, col_slices)
    # Only touch non-overflow leaf-table cells (cleanly fits in page!).
    page_groups: dict[tuple[int, ...], list[tuple]] = {}
    masked = bytearray(raw)
    leaf_pages = 0
    parsed_cells = 0
    skipped_cells = 0

    for pi in range(n_pages):
        base = pi * page_sz
        bhdr = base + (100 if pi == 0 else 0)
        ptype = raw[bhdr]
        if ptype != 0x0D:
            continue
        leaf_pages += 1
        n_cells = struct.unpack_from(">H", raw, bhdr + 3)[0]
        ptrs = [struct.unpack_from(">H", raw, bhdr + 8 + 2 * k)[0] for k in range(n_cells)]
        for ci, coff in enumerate(ptrs):
            pos = base + coff
            try:
                plen, p1 = _read_sqlite_varint(raw, pos)
                rowid, p2 = _read_sqlite_varint(raw, p1)
                if p2 + plen > base + page_sz or plen > page_sz - 35:
                    skipped_cells += 1
                    continue  # overflow page cell -> keep verbatim!
                rec_hdr_len, hp = _read_sqlite_varint(raw, p2)
                hdr_end = p2 + rec_hdr_len
                if hdr_end > p2 + plen or rec_hdr_len < 1:
                    skipped_cells += 1
                    continue
                sts = []
                bad = False
                while hp < hdr_end:
                    st, hp = _read_sqlite_varint(raw, hp)
                    if st in (10, 11) or _serial_len(st) < 0:
                        bad = True
                        break
                    sts.append(st)
                if bad or hp != hdr_end or not sts:
                    skipped_cells += 1
                    continue
                dp = hdr_end
                lens = [_serial_len(st) for st in sts]
                if dp + sum(lens) != p2 + plen:
                    skipped_cells += 1
                    continue
                col_bytes = []
                for l in lens:
                    col_bytes.append(raw[dp : dp + l])
                    dp += l
                # Group by column count + coarse type mask (INT/FLOAT vs TEXT/BLOB vs NULL)
                sig = (len(sts),) + tuple(0 if st in (0, 8, 9) else (1 if st <= 7 else (2 if st % 2 == 0 else 3)) for st in sts)
                # Store cell metadata (page_off, rec_hdr_bytes, rowid_bytes, col_bytes, raw_st_bytes)
                meta = (p2, plen, raw[p2:hdr_end], raw[p1:p2], col_bytes)
                # Blank payload inside masked skeleton (zeroed -> compresses to ~0 B!)
                # Wait: preserve hdr_bytes + rowid_bytes separately inside columnar group so skeleton is clean!
                page_groups.setdefault(sig, []).append((pi, coff, plen, raw[pos:p2], raw[p2:hdr_end], col_bytes, raw[p2 : p2 + plen]))
                # Zero out the exact cell region [pos : p2 + plen] in masked skeleton!
                masked[pos : p2 + plen] = b"\x00" * (p2 + plen - pos)
                parsed_cells += 1
            except Exception:
                skipped_cells += 1

    # Only keep groups with >= 16 cells (else leave untouched in masked!)
    active_groups = []
    for sig, cells in page_groups.items():
        if len(cells) < 16:
            for pi, coff, plen, prefix_b, rhdr_b, _, orig_pay in cells:
                pos = pi * page_sz + coff
                masked[pos : pos + len(prefix_b)] = prefix_b
                masked[pos + len(prefix_b) : pos + len(prefix_b) + plen] = orig_pay
        else:
            active_groups.append((sig, cells))

    if not active_groups:
        return b"", {"accepted": False, "reason": "no_large_table_groups"}

    # Serialize skeleton + columnarized groups
    # Each group stores: n_cells, n_cols, (cell_positions delta-coded!), row_prefix (plen+rowid varints),
    # rec_hdr_bytes (columnarized!), and each data column (transposed + optional C09-VL!).
    body = bytearray(b"B03S" + struct.pack("<BIII", 1, page_sz, n_pages, len(active_groups)))
    body.extend(struct.pack("<I", len(masked)) + masked)

    for sig, cells in active_groups:
        M = len(cells)
        C = sig[0]
        # Build byte-column lists for prefix/rhdr + data columns
        col_lists: list[list[bytes]] = [[c[5][j] for c in cells] for j in range(C)]
        # Raw positions (sorted strictly by file offset for delta compactness + exact overwrite order!)
        # Actually keep row order = cell scan order (already sorted by page_idx!), store delta offsets!
        offsets = [c[0] * page_sz + c[1] for c in cells]
        pos_deltas = [offsets[0]] + [offsets[i] - offsets[i - 1] for i in range(1, M)]
        # Keep raw prefix (plen_varint + rowid_varint) and rec_hdr bytes as separate streams (or columns)
        pfx_col = [c[3] for c in cells]
        rhdr_col = [c[4] for c in cells]

        if use_ccst and C >= 2:
            # Causal DAG over data columns (0 perm bits!)
            sigma, parents = vl.discover_vl_dag(col_lists)
        else:
            sigma = list(range(C))
            parents = [[] for _ in range(C)]

        body.extend(struct.pack("<II", M, C))
        # Position deltas
        pos_b = b"".join(struct.pack("<i", d) for d in pos_deltas)
        body.extend(struct.pack("<I", len(pos_b)) + pos_b)
        # Prefix + rec_hdr (exact raw bytes with length prefix per row)
        pfxb = bytearray()
        for x in pfx_col:
            pfxb.append(len(x))
            pfxb.extend(x)
        body.extend(struct.pack("<I", len(pfxb)) + pfxb)
        rhb = bytearray()
        for x in rhdr_col:
            rhb.append(len(x))
            rhb.extend(x)
        body.extend(struct.pack("<I", len(rhb)) + rhb)
        for c in sigma:
            body.extend(struct.pack("<H", c))
        for ps in parents:
            body.extend(struct.pack("<HH", ps[0] if len(ps) >= 1 else 0xFFFF, ps[1] if len(ps) >= 2 else 0xFFFF))
        for j, c in enumerate(sigma):
            ps = parents[j]
            if ps:
                perm = vl.stable_sort_rows_by_cols(M, [col_lists[pp] for pp in ps])
                vals = [col_lists[c][r] for r in perm]
            else:
                vals = col_lists[c]
            # Length-prefixed binary column (handles arbitrary \x00 and \n bytes safely!)
            cb = bytearray()
            # Store lengths stream first, then raw concatenated bytes (much better for LZ!)
            lens_b = bytearray()
            data_b = bytearray()
            for v in vals:
                ln = len(v)
                while ln >= 0x80:
                    lens_b.append((ln & 0x7F) | 0x80)
                    ln >>= 7
                lens_b.append(ln)
                data_b.extend(v)
            cb.extend(struct.pack("<II", len(lens_b), len(data_b)) + lens_b + data_b)
            body.extend(cb)

    # EXACT ROUND-TRIP VERIFICATION!
    pos = 4
    ver, dp_sz, dn_pg, ng = struct.unpack_from("<BIII", body, pos)
    pos += 13
    mlen = struct.unpack_from("<I", body, pos)[0]
    pos += 4
    rebuilt = bytearray(body[pos : pos + mlen])
    pos += mlen
    for _ in range(ng):
        M, C = struct.unpack_from("<II", body, pos)
        pos += 8
        plen = struct.unpack_from("<I", body, pos)[0]
        pos += 4
        pds = struct.unpack_from(f"<{M}i", body, pos)
        pos += plen
        offs = []
        acc = 0
        for d in pds:
            acc += d
            offs.append(acc)
        pfx_len = struct.unpack_from("<I", body, pos)[0]
        pos += 4
        pfx_raw = body[pos : pos + pfx_len]
        pos += pfx_len
        pp = 0
        pfxs = []
        for _ in range(M):
            l = pfx_raw[pp]
            pp += 1
            pfxs.append(pfx_raw[pp : pp + l])
            pp += l
        rh_len = struct.unpack_from("<I", body, pos)[0]
        pos += 4
        rh_raw = body[pos : pos + rh_len]
        pos += rh_len
        rp = 0
        rhs = []
        for _ in range(M):
            l = rh_raw[rp]
            rp += 1
            rhs.append(rh_raw[rp : rp + l])
            rp += l
        sigma = list(struct.unpack_from(f"<{C}H", body, pos))
        pos += 2 * C
        parents = []
        for _ in range(C):
            p0, p1 = struct.unpack_from("<HH", body, pos)
            pos += 4
            parents.append([x for x in (p0, p1) if x != 0xFFFF])
        dcols: list[list[bytes] | None] = [None] * C
        for j, c in enumerate(sigma):
            ll, dl = struct.unpack_from("<II", body, pos)
            pos += 8
            lb = body[pos : pos + ll]
            pos += ll
            db = body[pos : pos + dl]
            pos += dl
            lp = 0
            dp = 0
            vals = []
            for _ in range(M):
                ln = 0
                sh = 0
                while True:
                    b = lb[lp]
                    lp += 1
                    ln |= (b & 0x7F) << sh
                    if not (b & 0x80):
                        break
                    sh += 7
                vals.append(bytes(db[dp : dp + ln]))
                dp += ln
            ps = parents[j]
            if ps:
                perm = vl.stable_sort_rows_by_cols(M, [dcols[p] for p in ps])  # type: ignore[misc]
                col_out = [b""] * M
                for t, r in enumerate(perm):
                    col_out[r] = vals[t]
                dcols[c] = col_out
            else:
                dcols[c] = vals
        for i in range(M):
            o = offs[i]
            cell_bytes = pfxs[i] + rhs[i] + b"".join(dcols[c][i] for c in range(C))  # type: ignore[index]
            rebuilt[o : o + len(cell_bytes)] = cell_bytes
    assert bytes(rebuilt) == raw, "B03 SQLite exact reconstruction FAILED!"
    return bytes(body), {
        "accepted": True,
        "page_sz": page_sz,
        "leaf_pages": leaf_pages,
        "parsed_cells": parsed_cells,
        "skipped_cells": skipped_cells,
        "active_groups": len(active_groups),
        "exact_sha256_ok": True,
    }


def main() -> None:
    results = []
    for fn in sorted(os.listdir(DB_DIR)):
        p = os.path.join(DB_DIR, fn)
        raw = open(p, "rb").read()
        raw_xz = len(xz9e(raw))
        r7 = run_7zz(raw)
        rz = run_zpaq(raw)
        tr_b, tr_i = extract_and_pack_sqlite(raw, use_ccst=False)
        cc_b, cc_i = extract_and_pack_sqlite(raw, use_ccst=True)
        tr_xz = len(xz9e(tr_b)) + 4
        cc_xz = len(xz9e(cc_b)) + 4
        cc_7z = run_7zz(cc_b) + 4
        cc_zq = run_zpaq(cc_b) + 4
        print(
            f"{fn:26s} raw={len(raw):>9,} cells={cc_i['parsed_cells']} skip={cc_i['skipped_cells']} | "
            f"xz={raw_xz:>7,} 7zz={r7:>7,} zpaq={rz:>7,} | "
            f"pg_col_xz={tr_xz:>7,} B03_xz={cc_xz:>7,} B03_7zz={cc_7z:>7,} B03_zq={cc_zq:>7,} "
            f"(Δ_7zz={cc_7z-r7:+d}, Δ_zq={cc_zq-rz:+d})"
        )
        results.append({
            "file": fn,
            "raw_bytes": len(raw),
            "raw_xz9e": raw_xz,
            "ctrl_7zz_fb273": r7,
            "ctrl_zpaq_m5": rz,
            "ctrl_page_col_xz9e": tr_xz,
            "b03_page_ccst_xz9e": cc_xz,
            "b03_page_ccst_7zz_fb273": cc_7z,
            "b03_page_ccst_zpaq_m5": cc_zq,
            "delta_vs_raw_7zz": cc_7z - r7,
            "delta_vs_raw_zpaq": cc_zq - rz,
            "meta": cc_i,
        })
    out_path = os.path.join(os.path.dirname(__file__), "results_b03_sqlite.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
