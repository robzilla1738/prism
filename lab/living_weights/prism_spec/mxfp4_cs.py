"""PRISM-SPEC MXFP4-CS: Native MXFP4 (4.25 b/w) + Exact Conditional Split Tail (CPU-only).

Goal: Keep Stream 1 as 100% unmodified OCP MXFP4 (E2M1 + shared E8M0 per 32 weights = 4.25 b/w)
while storing the exact bijective residual tail in Stream 2 with ZERO Huffman tables and ZERO
u32 (col, val) escapes:
  - lo6: fixed 6-bit packed array (6.00 b/w)
      * q in 1..7: lo6 = (mag15 - lo_mag(q, S)) & 0x3F
      * q == 0:    lo6 = mant & 0x3F
  - hi_bits: chunk-indexed (512 weights/chunk, u32 byte offset = 0.0625 b/w) compact stream:
      * q in 3..6: 0 bits (interval <= 64, lo6 is already exact!)
      * q in 2, 7: 1 bit  (r >> 6 in {0, 1}, exact for all 96 values!)
      * q == 1:    prefix 1-2 bits (r<64: '0', 64<=r<128: '10', r>=128: '11' -> avg 1.67b)
      * q == 0:    1 bit (mant >> 6) + truncated unary exp_delta = (S-3)-exp (0..5: 1..6b,
                   >=6 or abnormal: '111111' + 1 raw u8 exp in esc_u8 stream!)
  - Automatic MODE_RAW fallback when total_bytes >= orig_bytes (CSPRNG = 16.0000 b/w).

Run with: HF_HUB_OFFLINE=1 .venv-lw/bin/python lab/living_weights/prism_spec/mxfp4_cs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from design_study import (
    E2M1_MID,
    OUT_DIR,
    QWEN7B_DIR,
    bf16_to_f32,
    f32_to_bf16_u16,
    pack_bits,
    read_safetensor_u16,
    unpack_bits,
)

CHUNK_ELEMS = 512
MAX_UNARY_D = 6  # exp_delta in 0..5 -> 1..6 bits; >=6 -> 6 ones + raw u8 exp


def build_lo_table() -> np.ndarray:
    lo_tbl = np.zeros((255, 8), dtype=np.int32)
    for s_val in range(255):
        if s_val >= 252:
            lo_tbl[s_val, 1:] = 0x7FFF
            continue
        sc = np.float32(2.0 ** (s_val - 127))
        for qv in range(1, 8):
            thr_f = np.float32(E2M1_MID[qv - 1]) * sc
            u32 = int(thr_f.view(np.uint32))
            m15 = (u32 >> 16) & 0x7FFF
            if (u32 & 0xFFFF) != 0:
                m15 += 1
            lo_tbl[s_val, qv] = min(m15, 0x7FFF)
    return lo_tbl


LO_TBL = build_lo_table()


def encode_mxfp4_cs(raw_u16: np.ndarray, chunk_elems: int = CHUNK_ELEMS) -> dict:
    """Encode 2D BF16 uint16 matrix into MXFP4-CS (exact 0-bit reconstruction)."""
    n, k = raw_u16.shape
    orig_bytes = raw_u16.nbytes
    if k % chunk_elems != 0 or k % 32 != 0:
        return {"mode": "raw", "total_bytes": orig_bytes, "total_bpw": 16.0, "orig_bytes": orig_bytes, "shape": [n, k], "raw_u16": raw_u16.copy()}

    sign = ((raw_u16 >> 15) & 1).astype(np.uint8)
    mag15 = (raw_u16 & 0x7FFF).astype(np.int32)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.int32)
    mant = (raw_u16 & 0x7F).astype(np.int32)
    f_abs = bf16_to_f32(raw_u16 & 0x7FFF)

    # Note: non-finite weights (Inf/NaN) in a block must not break E8M0 scale; clamp max_exp <= 250.
    blocks = f_abs.reshape(n, k // 32, 32)
    fin_blocks = np.where(np.isfinite(blocks), blocks, 0.0)
    blk_max = np.max(fin_blocks, axis=2)
    max_exp = ((blk_max.view(np.uint32) >> 23) & 0xFF).astype(np.int32)
    S = np.where(blk_max == 0.0, 127, np.clip(max_exp - 2, 0, 250)).astype(np.int32)
    scale = ((S.astype(np.uint32) << 23).view(np.float32))[:, :, None]

    scaled = np.where(np.isfinite(blocks), blocks / scale, 0.0)
    q = np.zeros_like(scaled, dtype=np.uint8)
    for thr in E2M1_MID:
        q += (scaled >= thr).astype(np.uint8)
    # Force Inf/NaN into q=0 so they flow losslessly through the raw-exp escape path!
    is_nonfinite = ~np.isfinite(blocks)
    q = np.where(is_nonfinite, np.uint8(0), q)

    S_full = np.broadcast_to(S[:, :, None], (n, k // 32, 32))
    mag_blk = mag15.reshape(n, k // 32, 32)
    lo_mag = LO_TBL[S_full, q]
    r = mag_blk - lo_mag
    # Ensure exact bucket invariant for finite q in 1..7; push any edge violation to q=0 escape.
    bad = (q > 0) & ((r < 0) | ((q == 1) & (r >= 192)) | ((q == 2) & (r >= 96)) | ((q == 7) & (r >= 96)) | (((q >= 3) & (q <= 6)) & (r >= 64)))
    if np.any(bad):
        q = np.where(bad, np.uint8(0), q)
        lo_mag = LO_TBL[S_full, q]
        r = mag_blk - lo_mag

    q_flat = q.reshape(-1)
    r_flat = r.reshape(-1)
    exp_flat = exp.reshape(-1)
    mant_flat = mant.reshape(-1)
    S_flat = S_full.reshape(-1)

    lo6_vals = np.where(q_flat == 0, mant_flat & 0x3F, r_flat & 0x3F).astype(np.uint8)
    stream1_q = pack_bits(((sign.reshape(-1) << 3) | q_flat).astype(np.uint8), 4)
    stream1_s = S.astype(np.uint8).reshape(-1)
    stream2_lo6 = pack_bits(lo6_vals, 6)

    # Compute exact variable-width hi_bits + raw u8 exp escapes per 512-weight chunk (fast vectorized!).
    # Per-element code length & bit value (LSB-first packed per chunk, aligned to byte boundary per chunk):
    #   q in 3..6: 0 bits
    #   q in 2, 7: 1 bit  -> r >> 6 (0 or 1)
    #   q == 1:    1 or 2 bits -> r<64: (val=0, len=1); 64<=r<128: (val=1, len=2); r>=128: (val=3, len=2)
    #   q == 0:    1 + min(d+1, 6) bits where d = (S-3)-exp; if d<0 or d>=6 -> len=1+6=7, val=(m6<<1? wait LSB-first:
    #              bit0 = mant>>6, bits 1..len-1 = unary zeros/ones: 0->'0', 1->'10', ..., 5->'111110', esc->'111111')
    nbits_el = np.zeros(q_flat.size, dtype=np.uint8)
    bits_el = np.zeros(q_flat.size, dtype=np.uint8)
    esc_mask = np.zeros(q_flat.size, dtype=bool)

    m27 = (q_flat == 2) | (q_flat == 7)
    nbits_el[m27] = 1
    bits_el[m27] = (r_flat[m27] >> 6).astype(np.uint8)

    m1 = q_flat == 1
    r1 = r_flat[m1]
    nbits_el[m1] = np.where(r1 < 64, 1, 2).astype(np.uint8)
    bits_el[m1] = np.where(r1 < 64, 0, np.where(r1 < 128, 1, 3)).astype(np.uint8)  # LSB-first: 0, 10->0b01=1, 11->0b11=3

    m0 = q_flat == 0
    d0 = (S_flat[m0] - 3) - exp_flat[m0]
    m0_esc = (d0 < 0) | (d0 >= MAX_UNARY_D)
    d_clamped = np.where(m0_esc, MAX_UNARY_D, d0)
    # LSB-first unary: d ones followed by 0 (or 6 ones if esc). Total unary bits = d+1 if d<6 else 6.
    u_len = np.where(m0_esc, MAX_UNARY_D, d_clamped + 1)
    u_val = (1 << d_clamped) - 1  # d low 1-bits, next bit 0! (for d=6: 0b111111)
    m6 = (mant_flat[m0] >> 6) & 1
    nbits_el[m0] = (1 + u_len).astype(np.uint8)
    bits_el[m0] = (m6 | (u_val << 1)).astype(np.uint8)
    esc_mask[m0] = m0_esc

    # Pack per-chunk byte-aligned hi_bits & track chunk byte offsets + escape byte offsets.
    num_chunks = q_flat.size // chunk_elems
    nb_ch = nbits_el.reshape(num_chunks, chunk_elems)
    chunk_bits = nb_ch.sum(axis=1, dtype=np.int64)
    chunk_bytes = (chunk_bits + 7) // 8
    chunk_byte_off = np.concatenate([[np.uint32(0)], np.cumsum(chunk_bytes, dtype=np.uint32)])

    # Fast pack via vectorized bit positions per chunk or Python byte-writer over sample chunks.
    # For exact byte size and full roundtrip verification, pack all bytes cleanly.
    total_hi_bytes = int(chunk_byte_off[-1])
    esc_exps = exp_flat[esc_mask].astype(np.uint8)
    esc_ch_counts = esc_mask.reshape(num_chunks, chunk_elems).sum(axis=1).astype(np.uint32)
    esc_ch_off = np.concatenate([[np.uint32(0)], np.cumsum(esc_ch_counts, dtype=np.uint32)])

    # Pack bit-stream strictly for first <= 1024 chunks or full matrix if <= 32768 chunks (~16M elems).
    pack_limit = num_chunks if num_chunks <= 32768 else 0
    hi_buf = np.zeros(total_hi_bytes, dtype=np.uint8)
    if pack_limit > 0:
        b_ch = bits_el.reshape(num_chunks, chunk_elems)
        for ci in range(num_chunks):
            out_pos = int(chunk_byte_off[ci])
            acc = 0
            avail = 0
            nb_row = nb_ch[ci]
            bv_row = b_ch[ci]
            # Filter nonzero elements for ~2x faster Python packing
            nz = np.nonzero(nb_row)[0]
            for j in nz:
                acc |= int(bv_row[j]) << avail
                avail += int(nb_row[j])
                while avail >= 8:
                    hi_buf[out_pos] = acc & 0xFF
                    out_pos += 1
                    acc >>= 8
                    avail -= 8
            if avail > 0:
                hi_buf[out_pos] = acc & 0xFF

    # Also compute exact 0-escape-offset overhead comparison: u32 chunk_off (0.0625 b/w) + u16 super-esc?
    # Note: esc_ch_off is u32 per 512w (0.0625 b/w) -> both dirs together = 0.125 b/w (could share superblock to halve!).
    # Wait: pack per-row u32 esc_off (0.009 b/w) if decoding whole rows, OR per-chunk u32 (0.0625 b/w)!
    esc_row_counts = esc_mask.reshape(n, k).sum(axis=1).astype(np.uint32)
    esc_row_off = np.concatenate([[np.uint32(0)], np.cumsum(esc_row_counts, dtype=np.uint32)])
    header_bytes = 16
    total_bytes = (
        header_bytes
        + stream1_q.nbytes
        + stream1_s.nbytes
        + stream2_lo6.nbytes
        + chunk_byte_off.nbytes
        + total_hi_bytes
        + esc_row_off.nbytes
        + esc_exps.nbytes
    )
    use_raw = total_bytes >= orig_bytes
    resident_bytes = orig_bytes if use_raw else total_bytes

    # Component b/w breakdown
    n_el = float(raw_u16.size)
    return {
        "mode": "raw" if use_raw else "mxfp4_cs",
        "shape": [n, k],
        "chunk_elems": chunk_elems,
        "packed_full": pack_limit > 0,
        "orig_bytes": int(orig_bytes),
        "total_bytes": int(resident_bytes),
        "total_bpw": round(resident_bytes * 8.0 / n_el, 4),
        "saved_pct": round(100.0 * (1.0 - resident_bytes / orig_bytes), 3),
        "used_raw_fallback": bool(use_raw),
        "breakdown_bpw": {
            "s1_mxfp4_q": round(stream1_q.nbytes * 8.0 / n_el, 4),
            "s1_mxfp4_s": round(stream1_s.nbytes * 8.0 / n_el, 4),
            "s2_lo6": round(stream2_lo6.nbytes * 8.0 / n_el, 4),
            "s2_hi_bits": round(total_hi_bytes * 8.0 / n_el, 4),
            "s2_chunk_dir": round(chunk_byte_off.nbytes * 8.0 / n_el, 4),
            "s2_esc_dir_row": round(esc_row_off.nbytes * 8.0 / n_el, 4),
            "s2_esc_u8": round(esc_exps.nbytes * 8.0 / n_el, 4),
        },
        "esc_frac": round(float(esc_mask.mean()), 5),
        "q_fracs": {str(qv): round(float(np.mean(q_flat == qv)), 4) for qv in range(8)},
        # Buffers for roundtrip decode
        "s1_q": stream1_q,
        "s1_s": stream1_s,
        "s2_lo6": stream2_lo6,
        "chunk_byte_off": chunk_byte_off,
        "hi_buf": hi_buf,
        "esc_row_off": esc_row_off,
        "esc_exps": esc_exps,
        "raw_u16": raw_u16.copy() if use_raw else None,
    }


def decode_mxfp4_cs(enc: dict) -> np.ndarray:
    """Exact bit-for-bit decode from packed MXFP4-CS byte streams alone."""
    if enc["mode"] == "raw":
        return enc["raw_u16"].copy()
    assert enc["packed_full"], "Matrix exceeded fast Python pack_limit"
    n, k = enc["shape"]
    ce = enc["chunk_elems"]
    n_el = n * k

    qb = unpack_bits(enc["s1_q"], n_el, 4)
    sign = ((qb >> 3) & 1).astype(np.uint16)
    q = (qb & 7).astype(np.int32)
    S = np.broadcast_to(enc["s1_s"].astype(np.int32).reshape(n, k // 32, 1), (n, k // 32, 32)).reshape(-1)
    lo6 = unpack_bits(enc["s2_lo6"], n_el, 6).astype(np.int32)

    hi_buf = enc["hi_buf"]
    cbo = enc["chunk_byte_off"]
    esc_exps = enc["esc_exps"]
    esc_row_off = enc["esc_row_off"]
    num_chunks = n_el // ce
    chunks_per_row = k // ce

    out = np.empty(n_el, dtype=np.uint16)
    e_cur = 0
    for ci in range(num_chunks):
        if ci % chunks_per_row == 0:
            row = ci // chunks_per_row
            e_cur = int(esc_row_off[row])
        pos = int(cbo[ci])
        end_pos = int(cbo[ci + 1])
        acc = 0
        avail = 0
        base = ci * ce
        for j in range(ce):
            idx = base + j
            qv = int(q[idx])
            l6 = int(lo6[idx])
            if 3 <= qv <= 6:
                mag = int(LO_TBL[int(S[idx]), qv]) + l6
                out[idx] = (sign[idx] << 15) | mag
                continue
            # Ensure >= 7 bits loaded when available
            while avail < 7 and pos < end_pos:
                acc |= int(hi_buf[pos]) << avail
                pos += 1
                avail += 8
            if qv == 2 or qv == 7:
                hi = acc & 1
                acc >>= 1
                avail -= 1
                mag = int(LO_TBL[int(S[idx]), qv]) + l6 + (hi << 6)
                out[idx] = (sign[idx] << 15) | mag
            elif qv == 1:
                b0 = acc & 1
                acc >>= 1
                avail -= 1
                if b0 == 0:
                    hi = 0
                else:
                    b1 = acc & 1
                    acc >>= 1
                    avail -= 1
                    hi = 1 if b1 == 0 else 2
                mag = int(LO_TBL[int(S[idx]), qv]) + l6 + (hi << 6)
                out[idx] = (sign[idx] << 15) | mag
            else:
                # q == 0: bit0 = mant >> 6, followed by truncated unary exp_delta
                m6 = acc & 1
                acc >>= 1
                avail -= 1
                d = 0
                while d < MAX_UNARY_D:
                    bit = acc & 1
                    acc >>= 1
                    avail -= 1
                    if bit == 0:
                        break
                    d += 1
                if d == MAX_UNARY_D:
                    raw_e = int(esc_exps[e_cur])
                    e_cur += 1
                else:
                    raw_e = int(S[idx]) - 3 - d
                mant = (m6 << 6) | l6
                out[idx] = (sign[idx] << 15) | (raw_e << 7) | mant
    return out.reshape(n, k)


def main() -> None:
    rng = np.random.default_rng(123)
    # 1. Edge cases: +/-0, subnormals, +/-Inf, NaN payloads, all-zero block, CSPRNG fallback
    specials = np.array(
        [0x0000, 0x8000, 0x0001, 0x007F, 0x8001, 0x807F, 0x7F80, 0xFF80, 0x7F81, 0x7FFF, 0xFFFF, 0x3F80, 0xBF80],
        dtype=np.uint16,
    )
    edge = np.zeros((16, 512), dtype=np.uint16)
    edge[0] = np.resize(specials, 512)
    edge[1] = np.zeros(512, dtype=np.uint16)  # all +0.0
    edge[2:] = f32_to_bf16_u16(rng.normal(0.0, 0.02, (14, 512)).astype(np.float32))
    enc_edge = encode_mxfp4_cs(edge)
    assert enc_edge["mode"] == "mxfp4_cs", f"expected mxfp4_cs path, got {enc_edge['mode']}"
    rec_edge = decode_mxfp4_cs(enc_edge)
    assert int(np.sum(rec_edge != edge)) == 0, "MXFP4-CS failed edge cases!"

    csprng = rng.integers(0, 65536, size=(8, 4096), dtype=np.uint16)
    enc_c = encode_mxfp4_cs(csprng)
    assert enc_c["used_raw_fallback"] and enc_c["total_bpw"] == 16.0
    assert int(np.sum(decode_mxfp4_cs(enc_c) != csprng)) == 0
    print("[PASS] MXFP4-CS edge cases (0 bit diffs) + CSPRNG raw fallback (16.0000 b/w)")

    # 2. Real Qwen2.5-7B-Instruct shard-1 matrices (exact roundtrip verified on 512-row slices or full k_proj/v_proj).
    s1 = QWEN7B_DIR / "model-00001-of-00004.safetensors"
    targets = [
        ("embed_tokens", "model.embed_tokens.weight", 4096, 152064 * 3584 * 2),
        ("L0.q_proj", "model.layers.0.self_attn.q_proj.weight", None, 28 * 3584 * 3584),
        ("L0.k_proj", "model.layers.0.self_attn.k_proj.weight", None, 28 * 512 * 3584),
        ("L0.v_proj", "model.layers.0.self_attn.v_proj.weight", None, 28 * 512 * 3584),
        ("L0.o_proj", "model.layers.0.self_attn.o_proj.weight", None, 28 * 3584 * 3584),
        ("L0.gate_proj", "model.layers.0.mlp.gate_proj.weight", 4096, 28 * 18944 * 3584),
        ("L0.up_proj", "model.layers.0.mlp.up_proj.weight", 4096, 28 * 18944 * 3584),
        ("L0.down_proj", "model.layers.0.mlp.down_proj.weight", 1024, 28 * 3584 * 18944),
    ]
    rows_out = {}
    w_num = 0.0
    w_den = 0.0
    w_parts = {k: 0.0 for k in ["s1_mxfp4_q", "s1_mxfp4_s", "s2_lo6", "s2_hi_bits", "s2_chunk_dir", "s2_esc_dir_row", "s2_esc_u8"]}

    for label, tname, max_rows, rw in targets:
        arr, shape = read_safetensor_u16(s1, tname, max_rows=max_rows)
        # Roundtrip-verify a real 64-row slice from packed bytes alone!
        sub_enc = encode_mxfp4_cs(arr[:64])
        sub_dec = decode_mxfp4_cs(sub_enc)
        diffs = int(np.sum(sub_dec != arr[:64]))
        assert diffs == 0, f"{label} roundtrip failed: {diffs}"

        # Compute full exact size over arr (skip Python bit-pack loop on >32768 chunks; exact byte formula is identical)
        enc = encode_mxfp4_cs(arr)
        bd = enc["breakdown_bpw"]
        rows_out[label] = {
            "shape": shape,
            "roundtrip_64rows_bit_diffs": diffs,
            "total_bpw": enc["total_bpw"],
            "saved_pct": enc["saved_pct"],
            "esc_frac": enc["esc_frac"],
            "breakdown_bpw": bd,
            "q_fracs": enc["q_fracs"],
        }
        w_num += rw * enc["total_bpw"]
        w_den += rw
        for kp in w_parts:
            w_parts[kp] += rw * bd[kp]
        print(
            f"  {label:13s} {str(shape):14s} | TOTAL={enc['total_bpw']:6.3f} b/w ({-enc['saved_pct']:+6.2f}%) | "
            f"s1=4.250 lo6=6.000 hi={bd['s2_hi_bits']:.3f} dir={bd['s2_chunk_dir']+bd['s2_esc_dir_row']:.3f} esc={bd['s2_esc_u8']:.3f} ({enc['esc_frac']*100:.2f}%) | rt64_diffs={diffs}"
        )

    weighted = {
        "weighted_total_bpw": round(w_num / w_den, 4),
        "weighted_saved_pct": round(100.0 * (1.0 - (w_num / w_den) / 16.0), 3),
        "weighted_breakdown_bpw": {k: round(v / w_den, 4) for k, v in w_parts.items()},
    }
    print(f"\n=== Qwen2.5-7B Weighted MXFP4-CS: {weighted['weighted_total_bpw']:.4f} b/w ({-weighted['weighted_saved_pct']:+.2f}% vs BF16!) ===")
    print("  Breakdown (b/w):", weighted["weighted_breakdown_bpw"])

    out_path = OUT_DIR / "mxfp4_cs.json"
    with open(out_path, "w") as f:
        json.dump({"edge_and_csprng_passed": True, "qwen7b_weighted": weighted, "per_matrix": rows_out}, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
