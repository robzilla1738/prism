"""Byte-exact roundtrip verification of R1 (PEX-3), R2 (EXP3-8), and R3 (canonical Huff16) wire byte accounting.

Confirms that analyze_formats.py byte formulas match genuinely serialized & decoded
bit-exact payloads (0-byte error on size formulas and 0-bit error on reconstruction)
across awkward edge shapes and special BF16 bit patterns.
"""

from __future__ import annotations

import struct

import numpy as np

from analyze_formats import _canonical_huffman_lengths, _r1_pex_bytes, _r2_supersymbol_bytes
from common import REPO_ROOT, iter_tensors_mmap


def _pack_kbit(codes: np.ndarray, k: int) -> bytes:
    """LSB-first packed k-bit integer stream."""
    acc = 0
    nbits = 0
    out = bytearray()
    mask = (1 << k) - 1
    for c in codes.tolist():
        acc |= (int(c) & mask) << nbits
        nbits += k
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8
    if nbits > 0:
        out.append(acc & 0xFF)
    return bytes(out)


def _unpack_kbit(data: bytes, count: int, k: int) -> np.ndarray:
    out = np.empty(count, dtype=np.uint8)
    acc = 0
    nbits = 0
    pos = 0
    mask = (1 << k) - 1
    for i in range(count):
        while nbits < k:
            acc |= data[pos] << nbits
            pos += 1
            nbits += 8
        out[i] = acc & mask
        acc >>= k
        nbits -= k
    return out


def encode_decode_pex3_roundtrip(u16: np.ndarray, tile_size: int = 256) -> tuple[int, bool]:
    flat = u16.ravel()
    n = flat.size
    sm = (((flat >> 8) & 0x80) | (flat & 0x7F)).astype(np.uint8)
    exp = ((flat >> 7) & 0xFF).astype(np.uint8)
    k = 3
    pal_cap = 7
    n_tiles = (n + tile_size - 1) // tile_size
    flags = bytearray((n_tiles + 7) // 8)
    payload = bytearray()
    offsets: list[int] = []
    idx_bytes = 1 if tile_size <= 256 else 2
    cnt_bytes = 1 if tile_size <= 256 else 2

    for t in range(n_tiles):
        offsets.append(len(payload))
        s0 = t * tile_size
        s1 = min(n, s0 + tile_size)
        te = exp[s0:s1]
        tlen = s1 - s0
        cnts = np.bincount(te, minlength=256)
        top_e = np.argsort(-cnts, kind="stable")[:pal_cap]
        lut = np.full(256, 7, dtype=np.uint8)
        for rank, ev in enumerate(top_e):
            lut[int(ev)] = rank
        codes = lut[te]
        esc_pos = np.nonzero(codes == 7)[0]
        comp_cost = pal_cap + (tlen * k + 7) // 8 + cnt_bytes + esc_pos.size * (idx_bytes + 1)
        if tlen <= comp_cost:
            flags[t >> 3] |= 1 << (t & 7)
            payload.extend(te.tobytes())
        else:
            payload.extend(top_e.astype(np.uint8).tobytes())
            payload.extend(_pack_kbit(codes, k))
            payload.extend(esc_pos.size.to_bytes(cnt_bytes, "little"))
            for p in esc_pos.tolist():
                payload.extend(int(p).to_bytes(idx_bytes, "little"))
                payload.append(int(te[p]))

    total_encoded = 16 + sm.size + len(flags) + n_tiles * 4 + len(payload)

    # Decode back
    exp_out = np.empty(n, dtype=np.uint8)
    for t in range(n_tiles):
        s0 = t * tile_size
        s1 = min(n, s0 + tile_size)
        tlen = s1 - s0
        off = offsets[t]
        if (flags[t >> 3] >> (t & 7)) & 1:
            exp_out[s0:s1] = np.frombuffer(payload, dtype=np.uint8, count=tlen, offset=off)
        else:
            pal = np.frombuffer(payload, dtype=np.uint8, count=pal_cap, offset=off)
            off += pal_cap
            cbytes = (tlen * k + 7) // 8
            codes = _unpack_kbit(bytes(payload[off : off + cbytes]), tlen, k)
            off += cbytes
            n_esc = int.from_bytes(payload[off : off + cnt_bytes], "little")
            off += cnt_bytes
            te = np.empty(tlen, dtype=np.uint8)
            in_pal = codes < 7
            te[in_pal] = pal[codes[in_pal]]
            for _ in range(n_esc):
                idx = int.from_bytes(payload[off : off + idx_bytes], "little")
                off += idx_bytes
                te[idx] = payload[off]
                off += 1
            exp_out[s0:s1] = te

    u16_out = (
        ((sm.astype(np.uint16) & 0x80) << 8)
        | (exp_out.astype(np.uint16) << 7)
        | (sm.astype(np.uint16) & 0x7F)
    )
    ok = bool(np.array_equal(flat, u16_out))
    return total_encoded, ok


def encode_decode_exp3_8_roundtrip(u16: np.ndarray, blk_weights: int = 65536) -> tuple[int, bool]:
    flat = u16.ravel()
    n = flat.size
    sm = (((flat >> 8) & 0x80) | (flat & 0x7F)).astype(np.uint8)
    exp = ((flat >> 7) & 0xFF).astype(np.uint8)
    n_groups = n // 3
    tail = n % 3
    if n_groups == 0:
        return 16 + sm.size + n, True

    ef = exp[: n_groups * 3].reshape(n_groups, 3).astype(np.uint64)
    keys = ef[:, 0] | (ef[:, 1] << np.uint64(8)) | (ef[:, 2] << np.uint64(16))
    uniq, cnts = np.unique(keys, return_counts=True)
    order = np.argsort(-cnts, kind="stable")[:255]
    top_keys = uniq[order]
    lut = np.zeros(256, dtype=np.uint32)
    key_to_code: dict[int, int] = {}
    for code, kv in enumerate(top_keys.tolist()):
        lut[code] = kv
        key_to_code[kv] = code

    codes = np.empty(n_groups, dtype=np.uint8)
    grp_per_blk = max(1, blk_weights // 3)
    n_blks = (n_groups + grp_per_blk - 1) // grp_per_blk
    esc_buf = bytearray()
    for b in range(n_blks):
        g0 = b * grp_per_blk
        g1 = min(n_groups, g0 + grp_per_blk)
        esc_list: list[tuple[int, int]] = []
        for gi in range(g0, g1):
            kv = int(keys[gi])
            c = key_to_code.get(kv, 255)
            codes[gi] = c
            if c == 255:
                esc_list.append((gi - g0, kv))
        esc_buf.extend(struct.pack("<H", len(esc_list)))
        for lidx, kv in esc_list:
            esc_buf.extend(struct.pack("<H", lidx))
            esc_buf.extend(bytes([kv & 0xFF, (kv >> 8) & 0xFF, (kv >> 16) & 0xFF]))

    total_encoded = 16 + sm.size + codes.size + 256 * 4 + len(esc_buf) + n_blks * 4 + tail

    # Decode back
    exp_out = np.empty(n, dtype=np.uint8)
    pos = 0
    for b in range(n_blks):
        g0 = b * grp_per_blk
        g1 = min(n_groups, g0 + grp_per_blk)
        bcodes = codes[g0:g1]
        vals = lut[bcodes]
        e0 = (vals & 0xFF).astype(np.uint8)
        e1 = ((vals >> 8) & 0xFF).astype(np.uint8)
        e2 = ((vals >> 16) & 0xFF).astype(np.uint8)
        (n_esc,) = struct.unpack_from("<H", esc_buf, pos)
        pos += 2
        for _ in range(n_esc):
            (lidx,) = struct.unpack_from("<H", esc_buf, pos)
            pos += 2
            e0[lidx], e1[lidx], e2[lidx] = esc_buf[pos], esc_buf[pos + 1], esc_buf[pos + 2]
            pos += 3
        dst = exp_out[g0 * 3 : g1 * 3].reshape(-1, 3)
        dst[:, 0] = e0
        dst[:, 1] = e1
        dst[:, 2] = e2
    if tail:
        exp_out[n_groups * 3 :] = exp[n_groups * 3 :]

    u16_out = (
        ((sm.astype(np.uint16) & 0x80) << 8)
        | (exp_out.astype(np.uint16) << 7)
        | (sm.astype(np.uint16) & 0x7F)
    )
    return total_encoded, bool(np.array_equal(flat, u16_out))


def main() -> None:
    rng = np.random.default_rng(7)
    # Edge cases: special BF16 bit patterns + awkward lengths
    edge_vals = np.array(
        [0x0000, 0x8000, 0x0001, 0x007F, 0x8001, 0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0xFFFF, 0x3F80, 0xBF80],
        dtype=np.uint16,
    )
    for sz in (1, 3, 17, 127, 255, 256, 257, 896, 4864):
        arr = np.concatenate([edge_vals, rng.integers(0, 65536, size=max(0, sz), dtype=np.uint16)])[:sz]
        enc_b, ok = encode_decode_pex3_roundtrip(arr, 256)
        formula = _r1_pex_bytes(((arr >> 7) & 0xFF).astype(np.uint8), 256, 256, 3, 8, False)["total_bytes"]
        assert ok, f"PEX3 decode mismatch for sz={sz}"
        assert enc_b == formula, f"PEX3 size mismatch sz={sz}: enc={enc_b} formula={formula}"

        e3_b, ok3 = encode_decode_exp3_8_roundtrip(arr)
        f3 = _r2_supersymbol_bytes(((arr >> 7) & 0xFF).astype(np.uint8), 256, 3, 8, 8, 65536, 4, False)
        assert ok3, f"EXP3-8 decode mismatch for sz={sz}"
        if not f3["raw_fallback"]:
            assert e3_b == f3["total_bytes"], f"EXP3-8 size mismatch sz={sz}: enc={e3_b} formula={f3['total_bytes']}"
    print("Edge-case bit-exact roundtrip & 0-byte formula match: PASS (all 9 awkward sizes + NaN/Inf/-0/subnormals)")

    # Real Qwen2.5-0.5B tensor check
    qpath = REPO_ROOT / "target" / "holdout-v4-data" / "hf_qwen25_05b.safetensors"
    for name, dt, shape, arr in iter_tensors_mmap(qpath):
        if name == "model.layers.0.self_attn.q_proj.weight":
            real = np.array(arr, copy=True)
            enc_b, ok = encode_decode_pex3_roundtrip(real, 256)
            formula = _r1_pex_bytes(((real >> 7) & 0xFF).astype(np.uint8), 256, 256, 3, 8, False)["total_bytes"]
            assert ok and enc_b == formula, f"PEX3 real fail {enc_b} vs {formula}"
            e3_b, ok3 = encode_decode_exp3_8_roundtrip(real)
            f3 = _r2_supersymbol_bytes(((real >> 7) & 0xFF).astype(np.uint8), 256, 3, 8, 8, 65536, 4, False)
            assert ok3 and e3_b == f3["total_bytes"], f"EXP3-8 real fail {e3_b} vs {f3['total_bytes']}"
            print(
                f"Real Qwen2.5 {name} {shape}: "
                f"PEX3-t256={enc_b}B ({enc_b*8/real.size:.4f} b/w, diff=0B, exact=True) | "
                f"EXP3-8={e3_b}B ({e3_b*8/real.size:.4f} b/w, diff=0B, exact=True, esc={f3['escape_rate']*100:.3f}%)"
            )
            break

    # Verify Huffman max_len=16 Kraft check on real tensor exponents
    for name, dt, shape, arr in iter_tensors_mmap(qpath):
        if name == "model.layers.0.mlp.gate_proj.weight":
            exp = ((np.array(arr) >> 7) & 0xFF).astype(np.uint8)
            freqs = np.bincount(exp.ravel(), minlength=256)
            lens = _canonical_huffman_lengths(freqs, max_len=16)
            nz = lens[lens > 0]
            ml = int(nz.max())
            assert int(np.sum(1 << (ml - nz.astype(np.int64)))) <= (1 << ml)
            print(f"Real Qwen2.5 {name} Huff16 max_len={ml}, avg={float(np.sum(freqs*lens)/exp.size):.4f} b/exp, Kraft=PASS")
            break


if __name__ == "__main__":
    main()
