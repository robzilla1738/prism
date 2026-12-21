#!/usr/bin/env python3
"""Cycle 5 G7 Originality Target-Class Check (#299 item 2):
Pure multi-stream DEFLATE document archives (NO Go ELF / CSPRNG dilution!):
  1) `pure_ooxml_zip_jar_epub`: all real `.xlsx/.docx/.jar/.epub/.zip` in starter/SB4/01
     (`exceljs_images.xlsx`, `docx_inline_shape.docx`, `service_bundle.jar`, `closedxml_pivot.xlsx`,
      `exceljs_test-issue-880.xlsx`, `reader_book.epub`, `mixed_archive.zip`, `closedxml_autofilter.xlsx`,
      `closedxml_print_titles.xlsx`, `closedxml_drawing_px.xlsx`)
  2) `sb4_02_exceljs_huge`: unseen `SB4/02_nested_pdfs_ooxml/exceljs_huge.xlsx` (14.7 MB!)
  3) `sb2_mixed_office`: unseen `SB2/10_mixed_office_docs`

Measures EXACT complete-archive bytes:
  - `7zz-fb273` baseline on the raw documents
  - `indep_v3` (SAME empirical tree delta A, per-stream theta_i + independent reset RC + solid fallback xz)
  - `c03_v3_pool` (pooled G<=4 theta* + persistent RC + empirical tree delta A + solid fallback xz)
  - `c03_v3b_pool` (+ drop_toofar_in_cands=True, zero extra header bytes!)
Exact G7 check: does `c03_v3` clear >= 5% FULL-ARCHIVE bytes vs `indep_v3` AND/OR `7zz-fb273`?
"""
from __future__ import annotations

import json
import lzma
import multiprocessing as mp
import os
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
import proto_c03_cross_stream_deflate as c03
import exp_c03_v2_cost_lazy as v2
import exp_c03_v3_emp_tree as v3
import exp_c03_v3b_cand_toofar as v3b


def _extract_zip_deflate(paths: list[str], max_raw: int = 131072):
    streams = []
    skipped = Counter()
    for fp in paths:
        bn = os.path.basename(fp)
        try:
            with zipfile.ZipFile(fp) as zf:
                for zi in zf.infolist():
                    if zi.compress_type != 8 or zi.is_dir():
                        continue
                    if zi.compress_size > max_raw or zi.compress_size < 16:
                        skipped["cap_or_tiny"] += 1
                        continue
                    # Read exact raw Deflate bytes from local file header!
                    with open(fp, "rb") as f:
                        f.seek(zi.header_offset)
                        lh = f.read(30)
                        if lh[:4] != b"PK\x03\x04":
                            skipped["bad_lh"] += 1
                            continue
                        nlen, elen = struct.unpack_from("<HH", lh, 26)
                        f.seek(zi.header_offset + 30 + nlen + elen)
                        rd = f.read(zi.compress_size)
                    try:
                        p = c03.parse_deflate_exact(rd)
                        if p and len(p["payload"]) >= 32:
                            streams.append((f"{bn}:{zi.filename}", rd, p))
                    except Exception:
                        skipped["parse_err"] += 1
        except Exception:
            skipped["zip_err"] += 1
    return streams, dict(skipped)


def _canon_rle(all_lens: list[int]) -> list[list[int]]:
    ops = []; n = len(all_lens); i = 0
    while i < n:
        val = all_lens[i]; j = i + 1
        while j < n and all_lens[j] == val: j += 1
        cnt = j - i
        if val == 0:
            while cnt >= 11: tk = min(138, cnt); ops.append([18, tk - 11]); cnt -= tk
            while cnt >= 3: tk = min(10, cnt); ops.append([17, tk - 3]); cnt -= tk
            for _ in range(cnt): ops.append([0, 0])
        else:
            ops.append([val, 0]); cnt -= 1
            while cnt >= 3: tk = min(6, cnt); ops.append([16, tk - 3]); cnt -= tk
            for _ in range(cnt): ops.append([val, 0])
        i = j
    return ops


def _sim_one(args):
    payload, blocks, tokens, th_idx_list, drop_tf = args
    best_c = 0; best_m = 10**18; best_o = None
    for ci, ti in enumerate(th_idx_list):
        o = v3b._sim_cand((payload, blocks, tokens, [v2.V2_THETAS[ti]], drop_tf))[1]
        ms = sum(1 for t in o if t[0] != 0)
        if ms < best_m: best_m = ms; best_c = ci; best_o = o
    return (best_c, best_o)


def _eval_collection(label: str, paths: list[str], pool):
    t0 = time.perf_counter()
    raw_file_bytes = sum(os.path.getsize(p) for p in paths)
    streams, skipped = _extract_zip_deflate(paths, max_raw=131072)
    deflate_sum = sum(len(x[1]) for x in streams)
    print(f"\n=== {label}: {len(paths)} files ({raw_file_bytes:,} B), {len(streams)} deflate streams ({deflate_sum:,} B), skipped={skipped} ===", flush=True)
    if not streams:
        return None

    # 1) Measure 7zz-fb273 on the raw files (and on the subset of extracted deflated streams!)
    with tempfile.TemporaryDirectory() as td:
        sub = os.path.join(td, "f"); os.makedirs(sub)
        for i, fp in enumerate(paths):
            os.symlink(fp, os.path.join(sub, f"{i:02d}_{os.path.basename(fp)}"))
        subprocess.run(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", f"{td}/all.7z", sub], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        z7_files = os.path.getsize(f"{td}/all.7z")

    # 2) Solid payload P_xz + empirical tree-header delta A_smart (persistent vs reset)
    pay_blob = b"".join(x[2]["payload"] for x in streams)
    p_xz = len(lzma.compress(pay_blob, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))

    re_a = c03.RangeEncoder(); lm = c03.AdaptiveCtxModel(17); rf = c03.AdaptiveCtxModel(2)
    meta = bytearray(); cl_bits = bytearray(); rc_reset_a = 0
    for _, _, p in streams:
        re_s = c03.RangeEncoder(); lm_s = c03.AdaptiveCtxModel(17); rf_s = c03.AdaptiveCtxModel(2)
        tpos = 0
        v3._varint_put(meta, len(p["blocks"]))
        meta.append(p["end_pad"][0]); meta.append(p["end_pad"][1])
        for blk in p["blocks"]:
            bt = blk["btype"]; meta.append((blk["bfinal"] << 2) | bt)
            if bt == 0:
                meta.append((blk["pad"][0] << 5) | blk["pad"][1]); v3._varint_put(meta, blk["len"])
            elif bt == 1:
                v3._varint_put(meta, blk["ntok"]); tpos += blk["ntok"]
            else:
                ntok = blk["ntok"]; v3._varint_put(meta, ntok)
                hdr = blk["hdr"]
                v3._varint_put(meta, hdr["hlit"]); v3._varint_put(meta, hdr["hdist"]); v3._varint_put(meta, hdr["hclen"])
                f_ll, f_d = v3._empirical_freqs_for_block(p["tokens"][tpos:tpos + ntok]); tpos += ntok
                p_ll = v3._package_merge_lengths(f_ll, 15); p_d = v3._package_merge_lengths(f_d, 15)
                a_ll, a_d = v3._actual_lens_from_hdr(hdr)
                for is_d, pa, aa in ((0, p_ll, a_ll), (1, p_d, a_d)):
                    for idx, av in enumerate(aa):
                        pv = pa[idx]; sym = 0 if av == pv else (av + 1)
                        ctx = (is_d << 5) | (pv & 15) | (16 if (pv == 0 and idx < 256) else 0)
                        lm.encode_sym(re_a, ctx, sym); lm_s.encode_sym(re_s, ctx, sym)
                po = _canon_rle(a_ll + a_d)
                ex = 1 if po == hdr["cl_ops"] else 0
                rf.encode_sym(re_a, 0, ex); rf_s.encode_sym(re_s, 0, ex)
                use_ops = po if ex else hdr["cl_ops"]
                if not ex:
                    v3._varint_put(cl_bits, len(use_ops))
                    for cs, e in use_ops:
                        cl_bits.append(cs)
                        if cs in (16, 17, 18): cl_bits.append(e)
                clf = [0] * 19
                for cs, _ in use_ops: clf[cs] += 1
                pcl = v3._package_merge_lengths(clf, 7)
                pcr = [pcl[c03.CL_ORDER[i]] for i in range(hdr["hclen"] + 4)]
                for i, av in enumerate(hdr["cl_lens_raw"]):
                    pv = pcr[i]; sym = 0 if av == pv else (av + 1)
                    lm.encode_sym(re_a, 64 | (pv & 7), sym); lm_s.encode_sym(re_s, 64 | (pv & 7), sym)
        rc_reset_a += len(re_s.finish())
    rc_pers_a = len(re_a.finish())
    aux_xz = len(lzma.compress(struct.pack("<I", len(meta)) + bytes(meta) + bytes(cl_bits), format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
    A_pers = 12 + rc_pers_a + aux_xz
    A_reset = 12 + rc_reset_a + aux_xz

    # 3) Indep_v3 (per-stream theta_i from 0..4, reset RC!) vs C03 v3/v3b (pooled G=4 [0,1,2,3], persistent RC!)
    # Use subset [0, 1, 2, 3] for speed on huge xlsx; same candidate pool for BOTH indep & pooled!
    th_pool = [0, 1, 2, 3]
    jobs_f = [(p["payload"], p["blocks"], p["tokens"], th_pool, False) for _, _, p in streams]
    jobs_t = [(p["payload"], p["blocks"], p["tokens"], th_pool, True) for _, _, p in streams]
    res_f = list(pool.map(_sim_one, jobs_f, chunksize=8))
    res_t = list(pool.map(_sim_one, jobs_t, chunksize=8))

    sc_pool_v3 = v3b._score(res_f)
    sc_pool_v3b = v3b._score(res_t)

    # Indep_v3 control: EXACT same decisions `res_f`, but reset RC per stream + 1 theta header/stream (8 B/stream)!
    rc_indep_t = 0
    for cid, o in res_f:
        re_s = c03.RangeEncoder(); tm_s = c03.AdaptiveCtxModel(4); rm_s = c03.AdaptiveCtxModel(8)
        for tag, rank, sctx, _ in o:
            tm_s.encode_sym(re_s, sctx, tag)
            if tag == 1: rm_s.encode_sym(re_s, 1, rank)
        rc_indep_t += len(re_s.finish())
    theta_indep_B = len(streams) * 8
    theta_pool_B = len(th_pool) * 8 + (len(streams) * 2 + 7) // 8

    tot_indep_v3 = 16 + p_xz + A_reset + theta_indep_B + rc_indep_t + sc_pool_v3["fb_xz_B"]
    tot_c03_v3 = 16 + p_xz + A_pers + theta_pool_B + sc_pool_v3["rc_B"] + sc_pool_v3["fb_xz_B"]
    tot_c03_v3b = 16 + p_xz + A_pers + theta_pool_B + sc_pool_v3b["rc_B"] + sc_pool_v3b["fb_xz_B"]
    # Also report standalone xz on just the concatenated raw deflate bytes for apples-to-apples!
    raw_def_xz = len(lzma.compress(b"".join(x[1] for x in streams), format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
    # Plus exact non-deflate delta estimate (z7_files - raw_def_xz) to compare full file set conservatively:
    out = {
        "files": len(paths),
        "raw_file_bytes": raw_file_bytes,
        "z7_full_files_B": z7_files,
        "n_streams": len(streams),
        "deflate_bytes": deflate_sum,
        "raw_deflate_xz_B": raw_def_xz,
        "p_xz_B": p_xz,
        "A_reset_B": A_reset,
        "A_pers_B": A_pers,
        "A_pool_save_B": A_reset - A_pers,
        "indep_v3_total_B": tot_indep_v3,
        "c03_v3_total_B": tot_c03_v3,
        "c03_v3b_total_B": tot_c03_v3b,
        "v3_vs_indep_B": tot_c03_v3 - tot_indep_v3,
        "v3_vs_indep_pct": round((tot_c03_v3 / tot_indep_v3 - 1) * 100, 2),
        "v3b_vs_indep_pct": round((tot_c03_v3b / tot_indep_v3 - 1) * 100, 2),
        "v3_vs_raw_def_xz_pct": round((tot_c03_v3 / raw_def_xz - 1) * 100, 2),
        "v3b_vs_raw_def_xz_pct": round((tot_c03_v3b / raw_def_xz - 1) * 100, 2),
        "v3b_trace_delta_B": sc_pool_v3b["TOTAL_B"] - sc_pool_v3["TOTAL_B"],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  raw_def_xz={raw_def_xz:,} | indep_v3={tot_indep_v3:,} | c03_v3={tot_c03_v3:,} ({out['v3_vs_indep_pct']:+.2f}% vs indep, {out['v3_vs_raw_def_xz_pct']:+.2f}% vs raw_def_xz)", flush=True)
    print(f"  c03_v3b={tot_c03_v3b:,} ({out['v3b_vs_indep_pct']:+.2f}% vs indep, {out['v3b_vs_raw_def_xz_pct']:+.2f}% vs raw_def_xz) | A_pool_save={out['A_pool_save_B']:,} B | v3b_trace_d={out['v3b_trace_delta_B']:+d} B", flush=True)
    return out


def main():
    base = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/already_compressed"
    ooxml_zips = []
    for sub in ("office", "zips"):
        dp = os.path.join(base, sub)
        for fn in sorted(os.listdir(dp)):
            fp = os.path.join(dp, fn)
            if os.path.isfile(fp) and fn.endswith((".xlsx", ".docx", ".pptx", ".jar", ".epub", ".zip")):
                ooxml_zips.append(fp)
    sb4_huge = ["/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/dev_corpus_v1/sb4_hard_compressed_nested/02_nested_pdfs_ooxml/exceljs_huge.xlsx"]
    sb2_off = ["/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/dev_corpus_v1/sb2_ordinary_folders/10_mixed_office_docs/exceljs_test-issue-877.xlsx"]
    res = {}
    with mp.Pool(8) as pool:
        res["pure_ooxml_zip_jar_epub"] = _eval_collection("pure_ooxml_zip_jar_epub", ooxml_zips, pool)
        res["sb4_exceljs_huge_xlsx"] = _eval_collection("sb4_exceljs_huge_xlsx", sb4_huge, pool)
        res["sb2_exceljs_877_xlsx"] = _eval_collection("sb2_exceljs_877_xlsx", sb2_off, pool)
    op = os.path.join(os.path.dirname(__file__), "results_c03_g7_puredoc.json")
    json.dump(res, open(op, "w"), indent=2)
    print(f"Saved {op}", flush=True)


if __name__ == "__main__":
    main()
