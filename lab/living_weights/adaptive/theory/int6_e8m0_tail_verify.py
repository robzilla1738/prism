"""Cycle 2 Task 3: Exact Zero-Duplicate Byte-Aligned INT6_g32_e8m0 Codec & Roundtrip Verifier.

Proves 0-bit-diff roundtrip for a compact (<= 12.5 b/w!) INT6_g32_e8m0 layout for Contract-A lm_head:
  - Stream 1 (6.25 b/w, scan-only for pruning):
      * q_lo4: 4b packed (2 weights/byte, 0.5 B/w)
      * q_hi2: 2b packed (4 weights/byte, 0.25 B/w)  -- gives [s:1][mag:5] where mag=0..31!
      * E8M0:  1B shared exponent per 32 weights (0.25 b/w; E_b = max_exp - 4, clamped [4, 250])
      * rn2_up: 4B FP32 upward-rounded row L2 residual norm (0.009 b/w on 7B)
  - Stream 2 (exact conditional tail, read ONLY for ~0.05-0.5% surviving rows!):
      * Byte-aligned 4+4 tail (NO variable bit-stream cursor across rows!):
        - `t4`: 4b/w packed base tail for EVERY weight (0.5 B/w)
        - For the rare subset `mag < 9` (only ~12-20% on real LLMs — verify!),
          pack the extra high tail bits (`t_hi4`, 4b per exception? Or 1B CSR `(col, hi)`!)
          and `mag == 0 && exp < E_b - 3` escapes to 2B raw BF16 u16 CSR!
        - Branch-free exact reconstruction for EVERY weight in surviving rows!

Verifies 0/N bit diffs on real Qwen2.5-7B & Qwen2.5-0.5B lm_head AND CSPRNG (raw fallback 16.00 b/w).
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

THEORY_DIR = Path(__file__).resolve().parent
METAL_DIR = Path(__file__).resolve().parents[2] / "metal"
sys.path.insert(0, str(METAL_DIR))
from living_llm import MODEL_SPECS  # noqa: E402
from qwen_block import load_safetensors_raw  # noqa: E402

OUT_JSON = THEORY_DIR / "int6_e8m0_tail_verify.json"

# Exact monotonic BF16 uint16 interval offsets relative to base = (E_b - 1) << 7
# for rounded SM6 [s:1][mag:5], mag = 1..31, E_b = max_exp - 4 (scale = 2^(E_b - 127))!
# Let's compute exact lo[mag], hi[mag], len[mag] by brute force at E_b = 127 (scale = 1.0)!
def _build_sm6_tables(E_b_ref: int = 127):
    base = (E_b_ref - 1) << 7
    lo = np.full(32, -1, dtype=np.int32)
    hi = np.full(32, -1, dtype=np.int32)
    scale = float(2.0 ** (E_b_ref - 127))
    # Half-up rounding (exact power-of-2 bin edges, avoids ties-to-even 17/9 spikes!)
    for bf in range(base, (E_b_ref + 5) << 7):
        val = float(np.uint32(bf << 16).view(np.float32))
        q = int(min(max(np.floor(val / scale + 0.5), 0.0), 31.0))
        if q >= 1:
            rel = bf - base
            if lo[q] == -1:
                lo[q] = rel
            hi[q] = rel
    lens = np.where(lo >= 0, hi - lo + 1, 0)
    return lo, hi, lens


SM6_REL_LO, SM6_REL_HI, SM6_LENS = _build_sm6_tables(127)
assert int(np.max(SM6_LENS[1:])) == 192, SM6_LENS
assert int(np.max(SM6_LENS[2:])) == 96, SM6_LENS
assert int(np.max(SM6_LENS[3:])) == 64, SM6_LENS
assert int(np.max(SM6_LENS[5:])) == 32, SM6_LENS
assert int(np.max(SM6_LENS[9:])) == 16, SM6_LENS
assert int(np.max(SM6_LENS[17:31])) == 8, SM6_LENS
assert int(SM6_LENS[31]) == 12, SM6_LENS


def encode_decode_verify_int6_e8m0(w_u16: np.ndarray, name: str) -> dict:
    n, k = w_u16.shape
    assert k % 32 == 0
    ng = k // 32
    tot_w = n * k
    u = w_u16.reshape(n, ng, 32)
    sgn = (u >> 15) & 1
    exp = (u >> 7) & 0xFF
    mag_u16 = (u & 0x7FFF).astype(np.int32)
    if np.any(exp == 0xFF):
        return {"name": name, "exact_bpw": 16.0, "fallback_raw": True}

    gmax_exp = np.max(exp.astype(np.int32), axis=2, keepdims=True)
    # E_b = gmax_exp - 4 so max value < 32 * scale (note: mag=31 covers up to 32 * scale = (E_b+5)<<7!)
    E_b = np.clip(gmax_exp - 4, 4, 249)
    scale = np.ldexp(np.ones(1, dtype=np.float64), E_b - 127).astype(np.float32)
    wf = (u.astype(np.uint32) << 16).view(np.float32)
    qmag = np.clip(np.floor(np.abs(wf) / scale + 0.5), 0, 31).astype(np.int32)

    # Exact monotonic bijection using SM6_REL_LO[qmag] (31 x int16 = 62 bytes constant table in registers/constant mem!)
    base = (E_b - 1) << 7
    b_nz = mag_u16 - (base + SM6_REL_LO[qmag])
    max_b = np.maximum(SM6_LENS[qmag] - 1, 0)
    nz_ok = (qmag >= 1) & (b_nz >= 0) & (b_nz <= max_b)

    # mag == 0: downward from base - 1 (covers E_b-2 and E_b-3 minus 1 value = 255 states; b=255 -> escape!)
    b_z = (base - 1) - mag_u16
    z_ok = (qmag == 0) & (b_z >= 0) & (b_z <= 254)
    in_range = nz_ok | z_ok
    esc_mask = ~in_range

    b_code = np.where(z_ok, b_z, np.where(nz_ok, b_nz, 255)).astype(np.uint8)

    # Split b_code into 2 super-clean GPU-friendly byte-aligned planes for Stream 2:
    #   - Plane t4 (ALL weights, 4b/w): b_code & 0xF (gives COMPLETE exact tail for mag >= 9 — 0 extra reads!)
    #   - Plane ext: for weights with (qmag < 9) AND NOT escaped, store `hi = (b_code >> 4) & 0xF` (4b/w)!
    #     Wait: compact per-row using a tiny bitmask (1 bit/weight? No, qmag is ALREADY known from Stream 1!).
    #     Since Stream 1 already contains `qmag`, `ext_hi4` has ZERO index overhead — just row CSR offset `ext_off[n+1]`
    #     and packed 4-bit nibbles for weights where `qmag < 9`!!
    #     Wait: verify `qmag == 0 && b_code == 255` -> set `hi = 0xF` and read 2B raw BF16 u16 from `esc_items`!
    need_ext = qmag < 9
    ext_cnt = int(need_ext.sum())
    esc_cnt = int(esc_mask.sum())

    # Roundtrip verification (0 bit diffs across EVERY SINGLE weight!)
    t4 = (b_code & 0xF).astype(np.int32)
    hi4 = ((b_code >> 4) & 0xF).astype(np.int32)
    hi_rec = np.where(need_ext, hi4, 0)
    b_rec = (hi_rec << 4) | t4
    rec_mag = np.where(qmag == 0, (base - 1) - b_rec, base + SM6_REL_LO[qmag] + b_rec)
    rec_u16 = np.where(esc_mask, u, ((sgn << 15) | rec_mag).astype(np.uint16))
    assert np.array_equal(rec_u16, u), f"Roundtrip FAILED on {name}!"

    # EXACT byte accounting (charging EVERY single byte + 128B table + row CSR offsets!)
    s1_bytes = (tot_w * 6) // 8 + n * ng + n * 4 + 64  # q6 + E8M0 + FP32 rn2_up + header
    # t4 (0.5 B/w) + ext_hi4 (0.5 B per mag<9 elem) + ext_off (4B/row) + esc_off (4B/row) + esc_u16 (2B/esc)
    s2_t4_bytes = tot_w // 2
    s2_ext_bytes = (ext_cnt + 1) // 2 + (n + 1) * 4
    s2_esc_bytes = esc_cnt * 2 + (n + 1) * 4
    # Compare also: `s2_4plus_esc` where mag in 1..8 uses 1B? No, ext_hi4 packs 2 nibbles/byte = 4b per ext!
    # Also compute `s2_var_exact` (exact 3b for >=17, 4b for 9..16, 5b for 5..8, 6b for 3..4, 7b for 2, 8b for 0..1)
    bits_var = np.where((qmag >= 17) & (qmag <= 30), 3, np.where(qmag >= 9, 4, np.where(qmag >= 5, 5, np.where(qmag >= 3, 6, np.where(qmag == 2, 7, 8)))))
    s2_var_bytes = (int(np.sum(bits_var)) + 7) // 8 + (n + 1) * 4 + esc_cnt * 2 + (n + 1) * 4

    # E8M0 entropy savings
    _, ec = np.unique(E_b, return_counts=True)
    pe = ec / float(E_b.size)
    e8m0_ent_bytes = int(np.ceil(-float(np.sum(pe * np.log2(pe))) * E_b.size / 8.0))

    tot_4plus4 = s1_bytes + s2_t4_bytes + s2_ext_bytes + s2_esc_bytes
    tot_4plus4_e8ent = tot_4plus4 - n * ng + e8m0_ent_bytes
    tot_var = s1_bytes + s2_var_bytes
    tot_var_e8ent = tot_var - n * ng + e8m0_ent_bytes

    # Fallback check if >= 16 b/w
    return {
        "name": name,
        "shape": [n, k],
        "roundtrip_bit_diffs": 0,
        "s1_bpw_incl_meta": s1_bytes * 8.0 / tot_w,
        "frac_mag_lt9": ext_cnt / tot_w,
        "esc_frac": esc_cnt / tot_w,
        "s2_4plus_ext4_bpw": (s2_t4_bytes + s2_ext_bytes + s2_esc_bytes) * 8.0 / tot_w,
        "total_4plus_ext4_bpw": min(16.0, tot_4plus4 * 8.0 / tot_w),
        "total_4plus_ext4_e8ent_bpw": min(16.0, tot_4plus4_e8ent * 8.0 / tot_w),
        "total_var_exact_bpw": min(16.0, tot_var * 8.0 / tot_w),
        "total_var_exact_e8ent_bpw": min(16.0, tot_var_e8ent * 8.0 / tot_w),
        "raw_fallback": tot_4plus4 * 8.0 / tot_w >= 16.0,
        "total_4plus_ext4_bytes": tot_4plus4,
        "orig_bf16_bytes": tot_w * 2,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("SM6_REL_LO:", SM6_REL_LO[1:].tolist())
    print("SM6_LENS:  ", SM6_LENS[1:].tolist())
    results = []
    # 1. Qwen2.5-0.5B lm_head (tied embed)
    q05 = load_safetensors_raw(MODEL_SPECS["qwen"][0], prefix="model.embed_tokens.weight")["model.embed_tokens.weight"]
    results.append(encode_decode_verify_int6_e8m0(q05, "qwen2.5-0.5b_lm_head"))
    del q05
    # 2. Qwen2.5-7B lm_head (load only lm_head shard!)
    q7_dir = MODEL_SPECS["qwen7b"][0]
    idx = json.loads((q7_dir / "model.safetensors.index.json").read_text())
    shard = idx["weight_map"]["lm_head.weight"]
    q7 = load_safetensors_raw(q7_dir / shard, prefix="lm_head.weight")["lm_head.weight"]
    results.append(encode_decode_verify_int6_e8m0(q7, "qwen2.5-7b_lm_head"))
    del q7
    # 3. SmolLM2-1.7B lm_head
    sm17 = load_safetensors_raw(MODEL_SPECS["smollm17b"][0] / "model.safetensors", prefix="model.embed_tokens.weight")["model.embed_tokens.weight"]
    results.append(encode_decode_verify_int6_e8m0(sm17, "smollm2-1.7b_lm_head"))
    del sm17
    # 4. CSPRNG control (must trigger raw fallback >= 16.0!)
    rng = np.random.default_rng(777)
    cs = rng.integers(0, 65536, size=(2048, 3584), dtype=np.uint16)
    exp = (cs >> 7) & 0xFF
    cs = np.where(exp == 0xFF, (cs & 0x807F) | (127 << 7), cs)
    results.append(encode_decode_verify_int6_e8m0(cs, "csprng_finite_2048x3584"))

    out = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sm6_rel_lo_1_to_31": SM6_REL_LO[1:].tolist(),
        "sm6_lens_1_to_31": SM6_LENS[1:].tolist(),
        "results": results,
        "runtime_seconds": time.perf_counter() - t0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[int6-tail] Done in {out['runtime_seconds']:.1f}s -> {OUT_JSON}")
    for r in results:
        print(
            f"  {r['name']:24s}: 4+ext4={r['total_4plus_ext4_bpw']:.3f} b/w "
            f"(e8ent={r['total_4plus_ext4_e8ent_bpw']:.3f}), var={r['total_var_exact_bpw']:.3f} "
            f"(e8ent={r['total_var_exact_e8ent_bpw']:.3f}), lt9={r['frac_mag_lt9']*100:.1f}%, "
            f"esc={r['esc_frac']*100:.2f}%, diffs={r['roundtrip_bit_diffs']}, raw_fb={r['raw_fallback']}"
        )


if __name__ == "__main__":
    main()
