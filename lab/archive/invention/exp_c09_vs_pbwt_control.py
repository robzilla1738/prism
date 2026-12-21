#!/usr/bin/env python3
"""Mandatory Killer Control (#199, #201): C09 (CCST DAG) vs RadixZip / PBWT!

Tests whether C09's narrow surviving delta:
  (blind stride B + greedy conditional-entropy σ + sparse non-adjacent parents)
actually beats fixed-order cumulative-prefix RadixZip (VLDB 2007, US 8,010,510 B1)
/ PBWT (Durbin 2014) in BOTH forward (0..B-1) and reverse (B-1..0) directions!

Zero strawmanning: PBWT gets the exact O(M) incremental counting sort, its smaller
header (18 + tail_len B vs C09's 66+ B), AND delta / nibble variants!
All outputs verified 100% exact SHA-256 round-trip.
"""
from __future__ import annotations

import json
import lzma
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import exp_c09_breadth as c09b
import proto_c09_ccst as c09p

STARTER_BLOB = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/hard_single_file/blob.bin"


def pbwt_transform(data: bytes, B: int, reverse: bool, nibble: bool = False, in_bucket_delta: bool = False) -> tuple[bytes, int, list[int]]:
    """Exact Vo & Manku RadixZip / Durbin PBWT O(M*B) progressive counting sort.
    Returns (transformed_bytes, header_bytes, inverse_check_ok)."""
    M, tail_len = divmod(len(data), B)
    tail = data[M * B :]
    body = data[: M * B]
    if not nibble:
        alph = 256
        cols = [body[c::B] for c in range(B)]
        n_cols = B
    else:
        alph = 16
        bcols = [body[c::B] for c in range(B)]
        cols = []
        for bc in bcols:
            cols.append(bytes(v >> 4 for v in bc))
            cols.append(bytes(v & 0x0F for v in bc))
        n_cols = 2 * B

    order = list(range(n_cols - 1, -1, -1)) if reverse else list(range(n_cols))
    # Maintain incremental positional prefix array `a` (O(M) stable counting sort per step!)
    a = list(range(M))
    out_cols = []
    dmodes = []
    for step, c in enumerate(order):
        if step > 0:
            prev_c = cols[order[step - 1]]
            counts = [0] * alph
            for r in a:
                counts[prev_c[r]] += 1
            pos = [0] * alph
            s = 0
            for v in range(alph):
                pos[v] = s
                s += counts[v]
            nxt = [0] * M
            for r in a:
                b = prev_c[r]
                nxt[pos[b]] = r
                pos[b] += 1
            a = nxt
        vals = cols[c]
        if in_bucket_delta and step > 0:
            # Delta mod alph inside ties of immediate previous column (still 0 perm bits!)
            prev_c = cols[order[step - 1]]
            dr = bytearray(M)
            pk = None
            pv = 0
            mask = alph - 1
            for t, r in enumerate(a):
                k = prev_c[r]
                v = vals[r]
                if k == pk:
                    dr[t] = (v - pv) & mask
                else:
                    dr[t] = v
                    pk = k
                pv = v
            out_cols.append(bytes(dr))
            dmodes.append(1)
        else:
            out_cols.append(bytes(vals[r] for r in a))
            dmodes.append(0)

    if not nibble:
        stream = b"".join(out_cols)
    else:
        packed = bytearray()
        for k in range(0, len(out_cols), 2):
            packed.extend(bytes((x << 4) | y for x, y in zip(out_cols[k], out_cols[k + 1])))
        stream = bytes(packed)

    # Exact inverse verification!
    if not nibble:
        rec_out = [stream[j * M : (j + 1) * M] for j in range(n_cols)]
    else:
        rec_out = []
        for k in range(0, n_cols, 2):
            ch = stream[(k // 2) * M : ((k // 2) + 1) * M]
            rec_out.append(bytes(v >> 4 for v in ch))
            rec_out.append(bytes(v & 0x0F for v in ch))
    rec_cols: list[bytes | None] = [None] * n_cols
    a = list(range(M))
    for step, c in enumerate(order):
        if step > 0:
            prev_c = rec_cols[order[step - 1]]
            counts = [0] * alph
            for r in a:
                counts[prev_c[r]] += 1
            pos = [0] * alph
            s = 0
            for v in range(alph):
                pos[v] = s
                s += counts[v]
            nxt = [0] * M
            for r in a:
                b = prev_c[r]
                nxt[pos[b]] = r
                pos[b] += 1
            a = nxt
        res = rec_out[step]
        col = bytearray(M)
        if dmodes[step] == 1:
            prev_c = rec_cols[order[step - 1]]
            pk = None
            pv = 0
            mask = alph - 1
            for t, r in enumerate(a):
                k = prev_c[r]
                if k == pk:
                    v = (pv + res[t]) & mask
                else:
                    v = res[t]
                    pk = k
                col[r] = v
                pv = v
        else:
            for t, r in enumerate(a):
                col[r] = res[t]
        rec_cols[c] = bytes(col)

    rebuilt = bytearray(M * B + tail_len)
    if not nibble:
        for c in range(B):
            rebuilt[c : M * B : B] = rec_cols[c]  # type: ignore[arg-type]
    else:
        for c in range(B):
            rebuilt[c : M * B : B] = bytes((x << 4) | y for x, y in zip(rec_cols[2 * c], rec_cols[2 * c + 1]))
    if tail:
        rebuilt[M * B :] = tail
    assert bytes(rebuilt) == data, "PBWT inverse mismatch!"

    hdr = 4 + 1 + 1 + 2 + 2 + tail_len + 4 + 4 + (n_cols if in_bucket_delta else 0)
    return stream, hdr, dmodes


def xz9e(b: bytes) -> bytes:
    return lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


def eval_case(label: str, data: bytes, forced_B: int | None = None) -> dict:
    B = forced_B if forced_B is not None else c09b.discover_stride_blind(data)
    raw_xz = len(xz9e(data))
    raw_rle_o0 = len(c09p.fixed_rle_o0_encode(data))
    M, tail_len = divmod(len(data), B)
    tr_xz = len(xz9e(b"".join(data[c : M * B : B] for c in range(B)) + data[M * B :])) + 12

    pf_s, pf_h, _ = pbwt_transform(data, B, reverse=False)
    pr_s, pr_h, _ = pbwt_transform(data, B, reverse=True)
    prd_s, prd_h, _ = pbwt_transform(data, B, reverse=True, in_bucket_delta=True)
    pf_xz = len(xz9e(pf_s)) + pf_h
    pr_xz = len(xz9e(pr_s)) + pr_h
    prd_xz = len(xz9e(prd_s)) + prd_h
    pf_rle = len(c09p.fixed_rle_o0_encode(pf_s)) + pf_h
    pr_rle = len(c09p.fixed_rle_o0_encode(pr_s)) + pr_h

    pnr_xz = None
    if B <= 12 and len(data) <= 3000000:
        pnr_s, pnr_h, _ = pbwt_transform(data, B, reverse=True, nibble=True)
        pnr_xz = len(xz9e(pnr_s)) + pnr_h

    r_c09 = c09b.run_ccst_variant(data, B, nibble=False, allow_delta=False)
    r_c09d = c09b.run_ccst_variant(data, B, nibble=False, allow_delta=True)
    # Also compute C09 RLE+O0 on same transform for direct comparison!
    c09_rle_blob, c09_rle_info = c09p.encode_ccst(data, forced_B=B, backend="rle_o0")
    c09_nib_xz = None
    c09_nibd_xz = None
    if B <= 12 and len(data) <= 3000000:
        c09_nib_xz = c09b.run_ccst_variant(data, B, nibble=True, allow_delta=False)["total_bytes"]
        c09_nibd_xz = c09b.run_ccst_variant(data, B, nibble=True, allow_delta=True)["total_bytes"]

    best_pbwt_xz = min(x for x in (pf_xz, pr_xz, prd_xz, pnr_xz) if x is not None)
    best_c09_xz = min(x for x in (r_c09["total_bytes"], r_c09d["total_bytes"], c09_nib_xz, c09_nibd_xz) if x is not None)
    row = {
        "label": label,
        "raw_bytes": len(data),
        "B": B,
        "raw_xz9e": raw_xz,
        "transpose_xz9e": tr_xz,
        "pbwt_fwd_xz9e": pf_xz,
        "pbwt_rev_xz9e": pr_xz,
        "pbwt_rev_delta_xz9e": prd_xz,
        "pbwt_rev_nibble_xz9e": pnr_xz,
        "c09_dag_xz9e": r_c09["total_bytes"],
        "c09_dag_delta_xz9e": r_c09d["total_bytes"],
        "c09_dag_nibble_xz9e": c09_nib_xz,
        "c09_dag_nibble_delta_xz9e": c09_nibd_xz,
        "c09_vs_pbwt_byte_delta_xz9e": r_c09["total_bytes"] - min(pf_xz, pr_xz),
        "best_c09_vs_best_pbwt_xz9e": best_c09_xz - best_pbwt_xz,
        "rle_o0": {
            "raw": raw_rle_o0,
            "pbwt_fwd": pf_rle,
            "pbwt_rev": pr_rle,
            "c09_dag": c09_rle_info["total_bytes"],
            "c09_vs_best_pbwt": c09_rle_info["total_bytes"] - min(pf_rle, pr_rle),
        },
        "c09_sigma": r_c09["sigma"],
        "c09_parents": r_c09["parents"],
    }
    print(
        f"{label:38s} B={B:2d} raw={raw_xz:>9,} tr={tr_xz:>9,} "
        f"PBWT_f={pf_xz:>9,} PBWT_r={pr_xz:>9,} PBWT_rD={prd_xz:>9,} PBWT_rn={str(pnr_xz):>9s} "
        f"C09={r_c09['total_bytes']:>9,} C09_D={r_c09d['total_bytes']:>9,} C09_n={str(c09_nib_xz):>9s} "
        f"C09_nD={str(c09_nibd_xz):>9s} | Δ(best)={best_c09_xz - best_pbwt_xz:+d}"
    )
    return row


def main() -> None:
    blob = open(STARTER_BLOB, "rb").read()
    cases = [
        ("hard_single_file/blob.bin", blob, None),
        ("blob.bin+3B_shift", b"\x01\x02\x03" + blob, None),
        ("synth_drift_4096x9", c09p.make_synth_drift(4096), None),
        ("synth_iid_4096x9", c09p.make_synth_iid(4096), None),
    ]
    # Also test top non-trivial C09 breadth winners if results_c09_breadth.json already exists!
    bp = os.path.join(os.path.dirname(__file__), "results_c09_breadth.json")
    if os.path.exists(bp):
        ord_root = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/ordinary_folder"
        h_root = "/Users/rcourson/Documents/Vibe/Prism/pzm-review/target"
        brows = json.load(open(bp))
        wins = [r for r in brows if r["best_variant"].startswith("c09") and r["label"] != "starter/hard_single_file/blob.bin"]
        wins.sort(key=lambda r: r["delta_vs_raw_pct"])
        for w in wins[:6]:
            lbl = w["label"]
            if lbl.startswith("ord/"):
                fp = os.path.join(ord_root, lbl[4:])
            else:
                fp = os.path.join(h_root, lbl)
            if os.path.exists(fp):
                cases.append((lbl, open(fp, "rb").read(), w["B"]))

    out = [eval_case(l, d, fb) for l, d, fb in cases]
    out_path = os.path.join(os.path.dirname(__file__), "results_c09_vs_pbwt.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
