#!/usr/bin/env python3
"""C03 Full-Scale Test on ALL Embedded DEFLATE Streams of already_compressed/
+ C03 x C09 Interaction Test!

Extracts real raw DEFLATE streams from:
  - ZIP / XLSX / DOCX / EPUB / JAR (method 8)
  - .gz files (raw RFC 1951 body inside gzip header/trailer)
  - PNG IDAT streams (zlib-wrapped deflate, concatenated per PNG)
  - PDF /FlateDecode streams (zlib-wrapped deflate)

Verifies 100% bit-exact RFC 1951 parse + reserialize SHA-256 on every stream.
Tests expanded simulator library (still hard-capped max_chain <= 64 DoS guard!).
Also checks C03 x C09 interaction on:
  - C03's 3-byte fallback records (ml-3, md_lo, md_hi)
  - Decoded stream payloads P (PNG filtered scanlines / structured tables)
"""
from __future__ import annotations

import collections
import gzip
import json
import lzma
import math
import os
import re
import struct
import sys
import time
import zipfile
import zlib

sys.path.insert(0, os.path.dirname(__file__))
import proto_c03_cross_stream_deflate as c03
import exp_c09_breadth as c09

AC_ROOT = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/already_compressed"

# Expanded simulator presets covering zlib/libdeflate/.NET/SharpZipLib/miniz variants (max_chain <= 64!)
EXPANDED_THETAS = [
    (0, 64, 3, 15, 1, 3, 128, 0),  # 0: zlib-6 lazy, TOO_FAR=4096, nearest
    (0, 64, 4, 15, 1, 3, 258, 0),  # 1: zlib-9-ish lazy, no TOO_FAR, nearest
    (0, 64, 3, 15, 0, 3, 128, 0),  # 2: greedy, TOO_FAR=4096, nearest
    (0, 64, 4, 15, 0, 3, 258, 0),  # 3: greedy, no TOO_FAR, nearest (.NET/SharpZipLib-like)
    (0, 16, 3, 15, 1, 3, 64,  0),  # 4: zlib-5-like lazy, chain=16
    (0, 8,  3, 15, 1, 3, 32,  0),  # 5: zlib-4-like lazy, chain=8
    (0, 4,  4, 15, 0, 3, 16,  0),  # 6: zlib-1-like greedy, chain=4
    (0, 32, 4, 15, 1, 3, 128, 0),  # 7: lazy, chain=32, no TOO_FAR
    (0, 16, 4, 15, 0, 3, 64,  0),  # 8: greedy, chain=16, no TOO_FAR
    (0, 64, 4, 14, 0, 3, 128, 0),  # 9: greedy, wbits=14 (16K window)
    (0, 64, 4, 15, 0, 3, 258, 2),  # 10: greedy, dist-biased tie-break (libdeflate-like)
    (0, 64, 3, 15, 1, 3, 258, 2),  # 11: lazy, dist-biased tie-break
    (0, 1,  4, 15, 0, 3, 16,  0),  # 12: fast single-probe (hash-only, chain=1)
    (0, 32, 4, 15, 0, 4, 128, 0),  # 13: greedy min_len=4 (.NET/fast variant)
]


def _strip_zlib(zdata: bytes) -> bytes | None:
    if len(zdata) < 6:
        return None
    cmf, flg = zdata[0], zdata[1]
    if (cmf & 0x0F) != 8 or ((cmf << 8) + flg) % 31 != 0 or (flg & 0x20):
        return None
    return zdata[2:-4]


def _strip_gzip(gdata: bytes) -> bytes | None:
    if len(gdata) < 18 or gdata[:2] != b"\x1f\x8b" or gdata[2] != 8:
        return None
    flg = gdata[3]
    pos = 10
    if flg & 4:
        xlen = struct.unpack_from("<H", gdata, pos)[0]
        pos += 2 + xlen
    if flg & 8:
        pos = gdata.index(0, pos) + 1
    if flg & 16:
        pos = gdata.index(0, pos) + 1
    if flg & 2:
        pos += 2
    return gdata[pos:-8]


def _extract_png_idat(pdata: bytes) -> bytes | None:
    if pdata[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    idat = bytearray()
    while pos + 8 <= len(pdata):
        ln, ctype = struct.unpack_from(">I4s", pdata, pos)
        pos += 8
        if ctype == b"IDAT":
            idat.extend(pdata[pos : pos + ln])
        pos += ln + 4
        if ctype == b"IEND":
            break
    return _strip_zlib(bytes(idat)) if idat else None


def _extract_pdf_flate_streams(pdata: bytes, max_sz: int) -> list[bytes]:
    out = []
    pos = 0
    while True:
        idx = pdata.find(b"stream", pos)
        if idx < 0:
            break
        # Check dict right before stream contains /FlateDecode and NOT /DCTDecode /JPXDecode
        hdr_slice = pdata[max(0, idx - 320) : idx]
        pos = idx + 6
        if b"/FlateDecode" not in hdr_slice or b"/DCTDecode" in hdr_slice or b"/DecodeParms" in hdr_slice:
            # Skip DecodeParms? Actually Flate streams with Predictor still contain valid raw deflate!
            if b"/FlateDecode" not in hdr_slice or b"/DCTDecode" in hdr_slice:
                continue
        if pos < len(pdata) and pdata[pos : pos + 2] == b"\r\n":
            start = pos + 2
        elif pos < len(pdata) and pdata[pos : pos + 1] in (b"\n", b"\r"):
            start = pos + 1
        else:
            continue
        end = pdata.find(b"endstream", start)
        if end < 0:
            break
        blob = pdata[start:end].rstrip(b"\r\n")
        if 32 <= len(blob) <= max_sz:
            raw_d = _strip_zlib(blob)
            if raw_d is not None:
                out.append(raw_d)
        pos = end + 9
    return out


def extract_all_streams(max_raw_bytes: int = 131072) -> tuple[list[tuple[str, str, bytes]], dict]:
    """Returns list of (source_kind, label, raw_deflate_bytes)."""
    streams = []
    stats = collections.Counter()
    skipped = collections.Counter()
    for dp, _, fns in os.walk(AC_ROOT):
        for fn in sorted(fns):
            fp = os.path.join(dp, fn)
            rel = os.path.relpath(fp, AC_ROOT)
            raw_file = open(fp, "rb").read()
            cands: list[tuple[str, str, bytes]] = []
            if fn.endswith((".zip", ".xlsx", ".docx", ".epub", ".jar")):
                with zipfile.ZipFile(fp) as z:
                    for info in z.infolist():
                        if info.compress_type != 8:
                            continue
                        if info.compress_size > max_raw_bytes:
                            skipped["zip_gt_cap"] += 1
                            continue
                        if info.compress_size < 32:
                            skipped["zip_tiny"] += 1
                            continue
                        with open(fp, "rb") as f:
                            f.seek(info.header_offset)
                            lh = f.read(30)
                            if lh[:4] != b"PK\x03\x04":
                                skipped["zip_bad_lh"] += 1
                                continue
                            fnlen, exlen = struct.unpack_from("<HH", lh, 26)
                            f.seek(info.header_offset + 30 + fnlen + exlen)
                            cands.append(("zip", f"{rel}::{info.filename}", f.read(info.compress_size)))
            elif fn.endswith(".gz"):
                if len(raw_file) > max_raw_bytes:
                    skipped["gz_gt_cap"] += 1
                    continue
                rd = _strip_gzip(raw_file)
                if rd is not None:
                    cands.append(("gz", rel, rd))
            elif fn.endswith(".png"):
                if len(raw_file) > max_raw_bytes:
                    skipped["png_gt_cap"] += 1
                    continue
                rd = _extract_png_idat(raw_file)
                if rd is not None:
                    cands.append(("png", rel, rd))
            elif fn.endswith(".pdf"):
                for si, rd in enumerate(_extract_pdf_flate_streams(raw_file, max_raw_bytes)):
                    cands.append(("pdf", f"{rel}#s{si}", rd))
            for kind, lbl, raw_d in cands:
                try:
                    p = c03.parse_deflate_exact(raw_d)
                    if c03.serialize_deflate_exact(p["payload"], p["blocks"], p["tokens"], p["end_pad"]) == raw_d:
                        streams.append((kind, lbl, raw_d))
                        stats[kind] += 1
                    else:
                        skipped[f"{kind}_reserialize_mismatch"] += 1
                except Exception as e:
                    skipped[f"{kind}_{type(e).__name__}"] += 1
    return streams, {"accepted_by_kind": dict(stats), "skipped": dict(skipped)}


def encode_trace_with_fb_raw(streams_sim: list[tuple[int, list[tuple]]], persist: bool) -> tuple[bytes, bytes, bytes]:
    re_enc = c03.RangeEncoder()
    tag_model = c03.AdaptiveCtxModel(4)
    rank_model = c03.AdaptiveCtxModel(8)
    fallback = bytearray()
    quirks = bytearray()
    for c_id, sim_ops in streams_sim:
        if not persist:
            tag_model = c03.AdaptiveCtxModel(4)
            rank_model = c03.AdaptiveCtxModel(8)
        for tag, rank, s_ctx, tok, _ in sim_ops:
            full_ctx = (c_id << 9) | s_ctx if persist else s_ctx
            tag_model.encode_sym(re_enc, full_ctx, tag)
            if tag == 1:
                rank_model.encode_sym(re_enc, (c_id << 2) | (tag & 3), rank)
            elif tag == 3:
                ml, md, _ = tok
                fallback.extend(struct.pack("<BH", ml - 3, md - 1))
            if not isinstance(tok, int):
                quirks.append(tok[2])
    return re_enc.finish(), bytes(fallback), bytes(quirks)


def xz9e(b: bytes) -> bytes:
    return lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


def main() -> None:
    t0 = time.perf_counter()
    streams, ext_stats = extract_all_streams(max_raw_bytes=131072)
    print(f"Extracted {len(streams)} exact RFC 1951 streams across ALL already_compressed/ types: {ext_stats}")

    # Parse all streams once
    parsed = []
    for kind, lbl, raw_d in streams:
        p = c03.parse_deflate_exact(raw_d)
        parsed.append((kind, lbl, raw_d, p))
    K = len(parsed)
    raw_total = sum(len(rd) for _, _, rd, _ in parsed)
    raw_xz9e = len(xz9e(b"".join(struct.pack("<I", len(rd)) + rd for _, _, rd, _ in parsed))) + 8

    # Shared P & A
    p_blob = b"".join(struct.pack("<I", len(p["payload"])) + p["payload"] for _, _, _, p in parsed)
    p_xz9e = len(xz9e(p_blob))
    a_list = [{"blocks": p["blocks"], "end_pad": p["end_pad"]} for _, _, _, p in parsed]
    a_xz9e = len(xz9e(json.dumps(a_list, separators=(",", ":")).encode("ascii")))
    shared_frame = 16

    # Fast screen: evaluate all 14 presets on a stratified 60-stream subset to pick top 6 presets for full matrix!
    step = max(1, K // 60)
    sub_idx = list(range(0, K, step))[:60]
    preset_scores = []
    for ti, th in enumerate(EXPANDED_THETAS):
        m = sum(
            sum(1 for t, *_ in c03.simulate_stream_decisions(parsed[i][3]["payload"], parsed[i][3]["blocks"], parsed[i][3]["tokens"], th) if t != 0)
            for i in sub_idx
        )
        preset_scores.append((m, ti))
    preset_scores.sort()
    top_tids = [0] + [ti for _, ti in preset_scores[:5] if ti != 0]
    top_tids = list(dict.fromkeys(top_tids))
    print(f"Top screened theta IDs (from 14 presets, always incl. 0): {top_tids} (scores={preset_scores[:6]})")

    # Simulate top presets across ALL K streams!
    sim_cache: list[list[list[tuple]]] = []
    miss_counts: list[list[int]] = []
    for i, (kind, lbl, raw_d, p) in enumerate(parsed):
        sc = []
        mc = []
        for ti in top_tids:
            ops = c03.simulate_stream_decisions(p["payload"], p["blocks"], p["tokens"], EXPANDED_THETAS[ti])
            sc.append(ops)
            mc.append(sum(1 for t, *_ in ops if t != 0))
        sim_cache.append(sc)
        miss_counts.append(mc)

    total_tokens = sum(len(sim_cache[i][0]) for i in range(K))

    # Control 1: default theta[0] + solid xz-9e traces
    def_flat = b"".join(struct.pack("<I", len(tr)) + tr for tr in (c03._serialize_trace_flat_for_xz(sim_cache[i][0]) for i in range(K)))
    def_trace_xz = len(xz9e(def_flat))
    def_total = shared_frame + p_xz9e + a_xz9e + 8 + def_trace_xz

    # Control 2: best per-stream theta_i (8 B each!) + RESET RC
    best_idx = [min(range(len(top_tids)), key=lambda j: miss_counts[i][j]) for i in range(K)]
    rc_rst, fb_rst, q_rst = encode_trace_with_fb_raw([(0, sim_cache[i][best_idx[i]]) for i in range(K)], persist=False)
    fb_rst_xz = len(xz9e(struct.pack("<I", len(fb_rst)) + fb_rst + q_rst))
    indep_rst_total = shared_frame + p_xz9e + a_xz9e + 8 * K + len(rc_rst) + fb_rst_xz

    # Control 3: best per-stream theta_i (8 B each!) + solid xz-9e traces
    best_flat = b"".join(struct.pack("<I", len(tr)) + tr for tr in (c03._serialize_trace_flat_for_xz(sim_cache[i][best_idx[i]]) for i in range(K)))
    best_flat_xz = len(xz9e(best_flat))
    indep_best_xz_total = shared_frame + p_xz9e + a_xz9e + 8 * K + best_flat_xz

    # C03: pooled G <= 4 clusters + PERSISTENT cross-stream state-conditioned RC!
    best_c03 = None
    for G in (1, 2, 3, 4):
        chosen: list[int] = []
        while len(chosen) < G:
            cand_best = min(
                (j for j in range(len(top_tids)) if j not in chosen),
                key=lambda j: sum(min(miss_counts[i][t] for t in chosen + [j]) for i in range(K)),
            )
            chosen.append(cand_best)
        assign = [min(range(G), key=lambda c: miss_counts[i][chosen[c]]) for i in range(K)]
        rc_c, fb_c, q_c = encode_trace_with_fb_raw([(assign[i], sim_cache[i][chosen[assign[i]]]) for i in range(K)], persist=True)
        fb_c_blob = struct.pack("<I", len(fb_c)) + fb_c + q_c
        fb_c_xz = len(xz9e(fb_c_blob))
        cid_b = math.ceil((K * math.ceil(math.log2(max(2, G)))) / 8.0) if G > 1 else 0
        th_b = 8 * G
        tr_b = len(rc_c) + fb_c_xz
        tot = shared_frame + p_xz9e + a_xz9e + th_b + cid_b + tr_b
        if best_c03 is None or tot < best_c03["total_bytes"]:
            best_c03 = {
                "G": G,
                "chosen_theta_ids": [top_tids[j] for j in chosen],
                "cluster_counts": dict(collections.Counter(assign)),
                "theta_pool_bytes": th_b,
                "cluster_id_bytes": cid_b,
                "rc_bytes": len(rc_c),
                "fb_raw_bytes": len(fb_c),
                "fb_xz_bytes": fb_c_xz,
                "trace_bytes": tr_b,
                "total_bytes": tot,
                "misses": sum(miss_counts[i][chosen[assign[i]]] for i in range(K)),
                "_rc_raw": rc_c,
                "_fb_raw": fb_c,
                "_q_raw": q_c,
                "_assign": assign,
                "_thetas": [EXPANDED_THETAS[top_tids[j]] for j in chosen],
            }

    assert best_c03 is not None
    # Verify 100% EXACT bit-for-bit fresh decode on ALL K streams!
    fb_xz_full = xz9e(struct.pack("<I", len(best_c03["_fb_raw"])) + best_c03["_fb_raw"] + best_c03["_q_raw"])
    streams_meta = [(best_c03["_assign"][i], parsed[i][3]["payload"], parsed[i][3]["blocks"], parsed[i][3]["end_pad"]) for i in range(K)]
    rebuilt = c03._decode_trace_verify(streams_meta, best_c03["_rc_raw"], fb_xz_full, best_c03["_thetas"], persist=True)
    for i in range(K):
        assert rebuilt[i] == parsed[i][2], f"Full C03 decode mismatch at {i}: {parsed[i][1]}"

    # Test C03 x C09 interaction on:
    # (a) C03's 3-byte fallback records (ml-3, md_lo, md_hi) -> B=3!
    fb_raw = best_c03["_fb_raw"]
    fb_only_xz = len(xz9e(fb_raw))
    fb_c09 = c09.run_ccst_variant(fb_raw, B=3, nibble=False, allow_delta=False) if len(fb_raw) >= 48 else None
    fb_c09d = c09.run_ccst_variant(fb_raw, B=3, nibble=False, allow_delta=True) if len(fb_raw) >= 48 else None
    # (b) C03's decoded PNG payload stream(s) (if any)
    png_ix = []
    for kind, lbl, raw_d, p in parsed:
        if kind == "png" and len(p["payload"]) >= 2048:
            pay = p["payload"]
            B_p = c09.discover_stride_blind(pay)
            rx = len(xz9e(pay))
            cx = c09.run_ccst_variant(pay, B_p, nibble=False, allow_delta=False)["total_bytes"] if B_p > 1 else rx
            png_ix.append({"label": lbl, "payload_bytes": len(pay), "B": B_p, "xz9e": rx, "c09_xz9e": cx})

    for k in ("_rc_raw", "_fb_raw", "_q_raw", "_assign", "_thetas"):
        del best_c03[k]

    out = {
        "extraction": ext_stats,
        "stream_count": K,
        "total_tokens": total_tokens,
        "raw_streams_bytes": raw_total,
        "raw_streams_xz9e_bytes": raw_xz9e,
        "shared_payload_P_raw": len(p_blob),
        "shared_payload_P_xz9e": p_xz9e,
        "shared_block_hdr_A_xz9e": a_xz9e,
        "ctrl_indep_default_theta0": {
            "misses": sum(miss_counts[i][0] for i in range(K)),
            "miss_rate_pct": round(100 * sum(miss_counts[i][0] for i in range(K)) / max(1, total_tokens), 2),
            "trace_solid_xz9e_bytes": def_trace_xz,
            "total_bytes": def_total,
        },
        "ctrl_indep_per_stream_theta_reset": {
            "misses": sum(miss_counts[i][best_idx[i]] for i in range(K)),
            "theta_bytes": 8 * K,
            "rc_bytes": len(rc_rst),
            "fb_xz_bytes": fb_rst_xz,
            "total_bytes": indep_rst_total,
        },
        "ctrl_indep_per_stream_theta_solid_xz9e": {
            "theta_bytes": 8 * K,
            "trace_solid_xz9e_bytes": best_flat_xz,
            "total_bytes": indep_best_xz_total,
        },
        "c03_pooled_persistent": {
            **best_c03,
            "miss_rate_pct": round(100 * best_c03["misses"] / max(1, total_tokens), 2),
            "delta_vs_indep_default_solid_xz9e": best_c03["total_bytes"] - def_total,
            "delta_vs_indep_best_reset": best_c03["total_bytes"] - indep_rst_total,
            "delta_vs_indep_best_solid_xz9e": best_c03["total_bytes"] - indep_best_xz_total,
            "delta_vs_raw_xz9e": best_c03["total_bytes"] - raw_xz9e,
        },
        "interaction_c03_x_c09": {
            "fallback_B3_raw_bytes": len(fb_raw),
            "fallback_xz9e_bytes": fb_only_xz,
            "fallback_c09_B3_bytes": fb_c09["total_bytes"] if fb_c09 else None,
            "fallback_c09_delta_B3_bytes": fb_c09d["total_bytes"] if fb_c09d else None,
            "fallback_c09_gain_bytes": (fb_c09["total_bytes"] - fb_only_xz) if fb_c09 else None,
            "png_payloads": png_ix,
        },
        "exact_bit_for_bit_verified": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = os.path.join(os.path.dirname(__file__), "results_c03_full_ac.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
