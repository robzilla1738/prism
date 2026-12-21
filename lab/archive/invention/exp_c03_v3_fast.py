#!/usr/bin/env python3
"""Fast parallelized C03 v3 (#245) driver for real_100_zip_ooxml AND real_1661_all_already_compressed.
Uses identical exact math/serialization/verification as exp_c03_v3_emp_tree.py, adds:
  - Phase timings & live progress every 200 streams
  - Parallel parse_deflate_exact + independent parallel SHA-256 reserialize verification
  - Exact ablation: persistent RC vs reset-per-stream RC on tree delta `A_smart`,
    plus C03 v3 vs indep_v2_7z and indep_v3_7z (same emp-tree A, per-stream theta_i)!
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

sys.path.insert(0, os.path.dirname(__file__))
import proto_c03_cross_stream_deflate as c03
import exp_c03_full_ac as ac
import exp_c03_v3_emp_tree as v3


def _parse_one(item):
    nm, rd = item
    return (nm, rd, c03.parse_deflate_exact(rd))


def _verify_one(args):
    nm, orig_rd, payload, rec_blocks, tokens, ep = args
    rebuilt = c03.serialize_deflate_exact(payload, rec_blocks, tokens, ep)
    if rebuilt != orig_rd:
        raise AssertionError(f"Mismatch on {nm}")
    return True


def _run_corpus(label: str, items: list[tuple[str, bytes]], r_v2: dict, pool) -> dict:
    t0 = time.perf_counter()
    parsed = list(pool.map(_parse_one, items, chunksize=16))
    t_parse = time.perf_counter() - t0
    print(f"[{label}] parsed {len(parsed)} streams in {t_parse:.2f}s", flush=True)

    # Encode tree headers with empirical-histogram delta + canonical CL-RLE flag + persistent RC!
    t1 = time.perf_counter()
    re_enc = c03.RangeEncoder()
    len_model = c03.AdaptiveCtxModel(17)
    rle_flag_model = c03.AdaptiveCtxModel(2)
    meta = bytearray()
    cl_bits = bytearray()
    n_dyn = 0
    n_canon_rle = 0
    n_exact_syms = 0
    n_total_syms = 0

    def canon_rle(all_lens: list[int]) -> list[list[int]]:
        ops: list[list[int]] = []
        n = len(all_lens)
        i = 0
        while i < n:
            val = all_lens[i]
            j = i + 1
            while j < n and all_lens[j] == val:
                j += 1
            cnt = j - i
            if val == 0:
                while cnt >= 11:
                    tk = min(138, cnt); ops.append([18, tk - 11]); cnt -= tk
                while cnt >= 3:
                    tk = min(10, cnt); ops.append([17, tk - 3]); cnt -= tk
                for _ in range(cnt): ops.append([0, 0])
            else:
                ops.append([val, 0]); cnt -= 1
                while cnt >= 3:
                    tk = min(6, cnt); ops.append([16, tk - 3]); cnt -= tk
                for _ in range(cnt): ops.append([val, 0])
            i = j
        return ops

    # Also measure reset-per-stream RC ablation on the exact same deltas!
    rc_reset_total = 0
    for si, (_, _, p) in enumerate(parsed):
        if (si + 1) % 400 == 0:
            print(f"  [{label}] enc {si+1}/{len(parsed)} ({time.perf_counter()-t1:.1f}s)", flush=True)
        re_s = c03.RangeEncoder()
        lm_s = c03.AdaptiveCtxModel(17)
        rf_s = c03.AdaptiveCtxModel(2)
        blocks = p["blocks"]
        tokens = p["tokens"]
        tpos = 0
        v3._varint_put(meta, len(blocks))
        meta.append(p["end_pad"][0])
        meta.append(p["end_pad"][1])
        for blk in blocks:
            bt = blk["btype"]
            meta.append((blk["bfinal"] << 2) | bt)
            if bt == 0:
                meta.append((blk["pad"][0] << 5) | blk["pad"][1])
                v3._varint_put(meta, blk["len"])
            elif bt == 1:
                v3._varint_put(meta, blk["ntok"])
                tpos += blk["ntok"]
            else:
                n_dyn += 1
                ntok = blk["ntok"]
                v3._varint_put(meta, ntok)
                hdr = blk["hdr"]
                v3._varint_put(meta, hdr["hlit"])
                v3._varint_put(meta, hdr["hdist"])
                v3._varint_put(meta, hdr["hclen"])
                f_ll, f_d = v3._empirical_freqs_for_block(tokens[tpos : tpos + ntok])
                tpos += ntok
                p_ll = v3._package_merge_lengths(f_ll, 15)
                p_d = v3._package_merge_lengths(f_d, 15)
                a_ll, a_d = v3._actual_lens_from_hdr(hdr)
                for is_d, p_arr, a_arr in ((0, p_ll, a_ll), (1, p_d, a_d)):
                    for idx, a_val in enumerate(a_arr):
                        pv = p_arr[idx]
                        n_total_syms += 1
                        sym = 0 if a_val == pv else (a_val + 1)
                        if sym == 0:
                            n_exact_syms += 1
                        ctx = (is_d << 5) | (pv & 15) | (16 if (pv == 0 and idx < 256) else 0)
                        len_model.encode_sym(re_enc, ctx, sym)
                        lm_s.encode_sym(re_s, ctx, sym)
                all_lens = a_ll + a_d
                pred_ops = canon_rle(all_lens)
                exact_rle = 1 if pred_ops == hdr["cl_ops"] else 0
                rle_flag_model.encode_sym(re_enc, 0, exact_rle)
                rf_s.encode_sym(re_s, 0, exact_rle)
                if exact_rle:
                    n_canon_rle += 1
                    use_ops = pred_ops
                else:
                    use_ops = hdr["cl_ops"]
                    v3._varint_put(cl_bits, len(use_ops))
                    for cs, ex in use_ops:
                        cl_bits.append(cs)
                        if cs in (16, 17, 18):
                            cl_bits.append(ex)
                cl_f = [0] * 19
                for cs, _ in use_ops:
                    cl_f[cs] += 1
                p_cl = v3._package_merge_lengths(cl_f, 7)
                p_cl_raw = [p_cl[c03.CL_ORDER[i]] for i in range(hdr["hclen"] + 4)]
                for i, av in enumerate(hdr["cl_lens_raw"]):
                    pv = p_cl_raw[i]
                    sym = 0 if av == pv else (av + 1)
                    len_model.encode_sym(re_enc, 64 | (pv & 7), sym)
                    lm_s.encode_sym(re_s, 64 | (pv & 7), sym)
        rc_reset_total += len(re_s.finish())

    rc_bytes = re_enc.finish()
    t_enc = time.perf_counter() - t1
    print(f"[{label}] enc tree deltas in {t_enc:.2f}s (rc_pers={len(rc_bytes):,} B vs rc_reset={rc_reset_total:,} B)", flush=True)

    aux_raw = struct.pack("<I", len(meta)) + bytes(meta) + bytes(cl_bits)
    aux_xz = lzma.compress(aux_raw, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "a.bin")
        open(fp, "wb").write(aux_raw)
        ap = os.path.join(td, "a.7z")
        subprocess.run(["7zz", "a", "-mx=9", "-ms=on", "-md=64m", "-mfb=273", ap, fp], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        aux_7z = os.path.getsize(ap)

    # Fresh decoder reconstruction of EVERY stream's block headers + parallel SHA-256 reserialize check!
    t2 = time.perf_counter()
    mlen = struct.unpack_from("<I", aux_raw, 0)[0]
    m_dec = aux_raw[4 : 4 + mlen]
    c_dec = aux_raw[4 + mlen :]
    mp_pos = 0
    cp_pos = 0
    re_dec = c03.RangeDecoder(rc_bytes)
    lm_d = c03.AdaptiveCtxModel(17)
    rf_d = c03.AdaptiveCtxModel(2)
    verify_jobs = []
    for si, (nm, orig_rd, p) in enumerate(parsed):
        nblk, mp_pos = v3._varint_get(m_dec, mp_pos)
        ep0 = m_dec[mp_pos]; ep1 = m_dec[mp_pos + 1]; mp_pos += 2
        assert nblk == len(p["blocks"]) and [ep0, ep1] == p["end_pad"]
        tokens = p["tokens"]
        tpos = 0
        rec_blocks = []
        for _ in range(nblk):
            fb = m_dec[mp_pos]; mp_pos += 1
            bfinal = fb >> 2; bt = fb & 3
            if bt == 0:
                pb = m_dec[mp_pos]; mp_pos += 1
                ln, mp_pos = v3._varint_get(m_dec, mp_pos)
                rec_blocks.append({"bfinal": bfinal, "btype": 0, "pad": [pb >> 5, pb & 31], "len": ln})
            elif bt == 1:
                ntok, mp_pos = v3._varint_get(m_dec, mp_pos)
                tpos += ntok
                rec_blocks.append({"bfinal": bfinal, "btype": 1, "ntok": ntok, "hdr": None})
            else:
                ntok, mp_pos = v3._varint_get(m_dec, mp_pos)
                hlit, mp_pos = v3._varint_get(m_dec, mp_pos)
                hdist, mp_pos = v3._varint_get(m_dec, mp_pos)
                hclen, mp_pos = v3._varint_get(m_dec, mp_pos)
                f_ll, f_d = v3._empirical_freqs_for_block(tokens[tpos : tpos + ntok])
                tpos += ntok
                p_ll = v3._package_merge_lengths(f_ll, 15)
                p_d = v3._package_merge_lengths(f_d, 15)
                a_ll = []
                for idx in range(hlit + 257):
                    pv = p_ll[idx]
                    ctx = (0 << 5) | (pv & 15) | (16 if (pv == 0 and idx < 256) else 0)
                    sym = lm_d.decode_sym(re_dec, ctx)
                    a_ll.append(pv if sym == 0 else sym - 1)
                a_d = []
                for idx in range(hdist + 1):
                    pv = p_d[idx]
                    ctx = (1 << 5) | (pv & 15) | (16 if (pv == 0 and idx < 256) else 0)
                    sym = lm_d.decode_sym(re_dec, ctx)
                    a_d.append(pv if sym == 0 else sym - 1)
                exact_rle = rf_d.decode_sym(re_dec, 0)
                if exact_rle:
                    cl_ops = canon_rle(a_ll + a_d)
                else:
                    n_ops, cp_pos = v3._varint_get(c_dec, cp_pos)
                    cl_ops = []
                    for _ in range(n_ops):
                        cs = c_dec[cp_pos]; cp_pos += 1
                        ex = 0
                        if cs in (16, 17, 18):
                            ex = c_dec[cp_pos]; cp_pos += 1
                        cl_ops.append([cs, ex])
                cl_f = [0] * 19
                for cs, _ in cl_ops:
                    cl_f[cs] += 1
                p_cl = v3._package_merge_lengths(cl_f, 7)
                p_cl_raw = [p_cl[c03.CL_ORDER[i]] for i in range(hclen + 4)]
                cl_lens_raw = []
                for i in range(hclen + 4):
                    pv = p_cl_raw[i]
                    sym = lm_d.decode_sym(re_dec, 64 | (pv & 7))
                    cl_lens_raw.append(pv if sym == 0 else sym - 1)
                rec_blocks.append({"bfinal": bfinal, "btype": 2, "ntok": ntok, "hdr": {"hlit": hlit, "hdist": hdist, "hclen": hclen, "cl_lens_raw": cl_lens_raw, "cl_ops": cl_ops}})
        verify_jobs.append((nm, orig_rd, p["payload"], rec_blocks, tokens, [ep0, ep1]))
    assert mp_pos == len(m_dec) and cp_pos == len(c_dec)
    list(pool.map(_verify_one, verify_jobs, chunksize=16))
    t_ver = time.perf_counter() - t2
    print(f"[{label}] VERIFIED {len(parsed)}/{len(parsed)} streams bit-exact in {t_ver:.2f}s!", flush=True)

    tot_A_xz = 12 + len(rc_bytes) + len(aux_xz)
    tot_A_7z = 12 + len(rc_bytes) + aux_7z
    tot_v3_xz = 16 + r_v2["p_xz"] + tot_A_xz + r_v2["c03_v2"]["theta_plus_cid_B"] + r_v2["c03_v2"]["trace_xz_B"]
    tot_v3_7z = 16 + r_v2["p_7z"] + tot_A_7z + r_v2["c03_v2"]["theta_plus_cid_B"] + r_v2["c03_v2"]["trace_7z_B"]
    indep_v2_7z = r_v2["indep_best_solid_7z"]["total_B"]
    # Fair ablation: give indep_v2 the EXACT same empirical-tree header A_smart!
    indep_v3_7z = indep_v2_7z - r_v2["a_7z"] + tot_A_7z
    res = {
        "n_streams": len(parsed),
        "n_dyn_blocks": n_dyn,
        "exact_sym_match_pct": round(100 * n_exact_syms / max(1, n_total_syms), 2),
        "canon_rle_hit_pct": round(100 * n_canon_rle / max(1, n_dyn), 2),
        "old_a_xz": r_v2["a_xz"],
        "old_a_7z": r_v2["a_7z"],
        "rc_persistent_B": len(rc_bytes),
        "rc_reset_per_stream_B": rc_reset_total,
        "rc_pool_saving_B": rc_reset_total - len(rc_bytes),
        "aux_raw_B": len(aux_raw),
        "aux_xz_B": len(aux_xz),
        "aux_7z_B": aux_7z,
        "total_A_smart_xz_B": tot_A_xz,
        "total_A_smart_7z_B": tot_A_7z,
        "c03_v2_total_7z_B": r_v2["c03_v2"]["total_7z_B"],
        "c03_v3_total_xz_B": tot_v3_xz,
        "c03_v3_total_7z_B": tot_v3_7z,
        "indep_v2_7z_B": indep_v2_7z,
        "indep_v3_7z_B": indep_v3_7z,
        "c03_pool_gain_vs_indep_v3_7z_B": indep_v3_7z - tot_v3_7z,
        "delta_vs_v2_7z_B": tot_v3_7z - r_v2["c03_v2"]["total_7z_B"],
        "exact_sha256_verified": True,
    }
    if label == "real_100_zip_ooxml":
        res["delta_vs_precomp_7zz_54241_B"] = tot_v3_7z - 54241
    print(f"RESULT {label}: A {r_v2['a_7z']:,}->{tot_A_7z:,} B | rc_pers={len(rc_bytes):,} vs reset={rc_reset_total:,} | v3_7z={tot_v3_7z:,} vs indep_v3={indep_v3_7z:,} ({tot_v3_7z-indep_v3_7z:+d} B) EXACT=PASS!", flush=True)
    return res


def main() -> None:
    v2_res = {r["label"]: r for r in json.load(open(os.path.join(os.path.dirname(__file__), "results_c03_v2.json")))}
    out = {}
    with mp.Pool(8) as pool:
        s100, _ = c03.extract_real_deflate_streams(max_streams=100, max_raw_bytes=30000)
        out["real_100_zip_ooxml"] = _run_corpus("real_100_zip_ooxml", s100, v2_res["real_100_zip_ooxml"], pool)
        s_all, _ = ac.extract_all_streams(max_raw_bytes=131072)
        items_all = [(lbl, rd) for _, lbl, rd in s_all]
        out["real_1661_all_already_compressed"] = _run_corpus("real_1661_all_already_compressed", items_all, v2_res["real_1661_all_already_compressed"], pool)
    op = os.path.join(os.path.dirname(__file__), "results_c03_v3.json")
    json.dump(out, open(op, "w"), indent=2)
    print(f"Saved {op}", flush=True)


if __name__ == "__main__":
    main()
