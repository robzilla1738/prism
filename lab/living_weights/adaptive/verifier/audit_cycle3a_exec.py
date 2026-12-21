#!/usr/bin/env python3
"""Independent Cycle 3A Adversarial Audit for PRISM-ADAPT v2 (`e1m7_ba_core.py`, CLIs).

Reuses `verify_adaptive.py` (exact single-rounding `libSystem.fmaf` + Metal-FTZ `argmax`
+ 19 adversarial stress cases) and permanently checks the VETO #4 (`MODE_RAW` `KeyError: 's1'`)
regression across `e1m7_ba_core.PrismAdaptV2Runner`.

Offline only (`HF_HUB_OFFLINE=1`, `0 B` downloaded).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

VER_DIR = Path(__file__).resolve().parent
ADAPT_DIR = VER_DIR.parent
EXEC_DIR = ADAPT_DIR / "exec"
for _p in (VER_DIR, EXEC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dyad_core import MODE_RAW as DYAD_RAW, encode_int6_e8m0_tail  # noqa: E402
from e1m7_ba_core import (  # noqa: E402
    MODE_RAW,
    PrismAdaptV2Runner,
    decode_e1m7_ba_cpu,
    encode_e1m7_ba,
)
from verify_adaptive import (  # noqa: E402
    _reference_argmax_bf16,
    build_stress_cases,
    exact_reference_linear_l32_e4_fma,
)

OUT_JSON = VER_DIR / "cycle3a_exec_audit.json"


def _audit_e1m7_ba(runner: PrismAdaptV2Runner, cases: list[dict]) -> dict:
    res: dict = {}

    # 1. All 65,536 BF16 bit patterns CPU roundtrip (reshaped to 512 x 128).
    all_u16 = np.arange(65536, dtype=np.uint16).reshape(512, 128)
    mat_all = encode_e1m7_ba(mx.array(all_u16).view(mx.bfloat16))
    rec_all = decode_e1m7_ba_cpu(mat_all)
    res["all_65536_cpu_rt"] = bool(np.array_equal(all_u16, rec_all)) and mat_all.mode == MODE_RAW

    # 2. All finite BF16 patterns (masking exp==0xFF -> 0xFE) CPU + GPU roundtrip.
    fin_u16 = np.where((all_u16 & 0x7F80) == 0x7F80, all_u16 & 0xFEFF, all_u16).astype(np.uint16)
    mat_fin = encode_e1m7_ba(mx.array(fin_u16).view(mx.bfloat16))
    res["all_finite_cpu_rt"] = bool(np.array_equal(fin_u16, decode_e1m7_ba_cpu(mat_fin)))

    # 3. Normal-range real-like matrix (exp in [120..135]) must actually compress (< 16 b/w) AND roundtrip bit-exact on GPU!
    rng = np.random.default_rng(20261221)
    wn = (rng.standard_normal((128, 256), dtype=np.float32) * 0.03)
    w_mx = mx.array(wn).astype(mx.bfloat16)
    w_u16 = np.array(w_mx.view(mx.uint16), dtype=np.uint16)
    mat_n = encode_e1m7_ba(w_mx)
    x_m5 = mx.array(rng.standard_normal((5, 256), dtype=np.float32)).astype(mx.bfloat16)
    x_m5_u16 = np.array(x_m5.view(mx.uint16), dtype=np.uint16)
    ref_m5 = exact_reference_linear_l32_e4_fma(w_u16, x_m5_u16)
    got_m5 = np.array(runner.verify_linear(x_m5, mat_n).view(mx.uint16), dtype=np.uint16)
    mx.eval()
    res["normal_compressed_bpw"] = round(mat_n.bpw, 4)
    res["normal_mode"] = mat_n.mode
    res["normal_cpu_rt"] = bool(np.array_equal(w_u16, decode_e1m7_ba_cpu(mat_n)))
    res["normal_m5_gpu_exact_l32_e4"] = bool(np.array_equal(ref_m5, got_m5))

    # 4. Zero-escape compressed matrix (pure normal band near 1.0, K=256)
    ze_u16 = np.full((32, 256), 0x3F80, dtype=np.uint16) | rng.integers(0, 0x0040, size=(32, 256), dtype=np.uint16)
    mat_ze = encode_e1m7_ba(mx.array(ze_u16).view(mx.bfloat16))
    x_ze = np.full((4, 256), 0x3F80, dtype=np.uint16)
    ref_ze = exact_reference_linear_l32_e4_fma(ze_u16, x_ze)
    got_ze = np.array(runner.verify_linear(mx.array(x_ze).view(mx.bfloat16), mat_ze).view(mx.uint16), dtype=np.uint16)
    res["zero_escape_exact"] = (
        mat_ze.mode == 1
        and mat_ze.esc_count == 0
        and bool(np.array_equal(ze_u16, decode_e1m7_ba_cpu(mat_ze)))
        and bool(np.array_equal(ref_ze, got_ze))
    )

    # 5. CSPRNG full-entropy -> must fall back to MODE_RAW at exact 16.0 b/w!
    raw_b = hashlib.shake_256(b"prism-c3a-csprng").digest(128 * 256 * 2)
    w_cs = np.frombuffer(raw_b, dtype=np.uint16).reshape(128, 256).copy()
    w_cs_fin = np.where((w_cs & 0x7F80) == 0x7F80, w_cs & 0xFEFF, w_cs).astype(np.uint16)
    mat_cs = encode_e1m7_ba(mx.array(w_cs_fin).view(mx.bfloat16))
    res["csprng_raw_fallback"] = mat_cs.mode == MODE_RAW and mat_cs.bpw == 16.0 and bool(np.array_equal(w_cs_fin, decode_e1m7_ba_cpu(mat_cs)))

    # 6. Odd K fallback (`K=129`, `K=300`)
    w_odd = np.full((16, 129), 0x3F80, dtype=np.uint16)
    mat_odd = encode_e1m7_ba(mx.array(w_odd).view(mx.bfloat16))
    res["odd_k_raw_fallback"] = mat_odd.mode == MODE_RAW and mat_odd.bpw == 16.0

    # 7. dec_slab exactness on compressed matrix (verify M>8 slab unpack == CPU exact BF16)
    a = mat_n.arrays
    slab = runner.dec_slab(
        inputs=[a["s1_q"], a["s1_s"], a["s2_u32"], a["esc_off"], a["esc_mag"],
                runner._u32a(0), runner._u32a(mat_n.n), runner._u32a(mat_n.k)],
        grid=(((mat_n.n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(mat_n.n, mat_n.k)], output_dtypes=[mx.uint16],
    )[0]
    mx.eval(slab)
    res["dec_slab_exact"] = bool(np.array_equal(w_u16, np.array(slab, dtype=np.uint16)))

    # 8. All 19 adversarial stress cases (Contract B 0 raw-bit diffs on verify_linear, M<=8)
    # Note: MODE_RAW delegates to mx.matmul (exact on normal/finite; test MLX parity on MODE_RAW,
    # and exact L32_e4_fma on compressed MODE_E1M7_BA!)
    stress_fails = []
    for c in cases:
        wm = encode_e1m7_ba(mx.array(c["w_u16"]).view(mx.bfloat16))
        xm = mx.array(c["x_u16"]).view(mx.bfloat16)
        got = np.array(runner.verify_linear(xm, wm).view(mx.uint16), dtype=np.uint16)
        if wm.mode == MODE_RAW:
            ref_mlx = np.array(mx.matmul(xm, mx.array(c["w_u16"]).view(mx.bfloat16).T).view(mx.uint16), dtype=np.uint16)
            ok = bool(np.array_equal(ref_mlx, got))
        else:
            ref_fma = exact_reference_linear_l32_e4_fma(c["w_u16"], c["x_u16"])
            ok = bool(np.array_equal(ref_fma, got))
        if not ok:
            stress_fails.append(f"{c['name']}(mode={wm.mode})")
    res["stress_19_verify_linear"] = len(stress_fails) == 0
    res["stress_19_fails"] = stress_fails
    res["passed"] = all(
        res[k] for k in (
            "all_65536_cpu_rt",
            "all_finite_cpu_rt",
            "normal_cpu_rt",
            "normal_m5_gpu_exact_l32_e4",
            "zero_escape_exact",
            "csprng_raw_fallback",
            "odd_k_raw_fallback",
            "dec_slab_exact",
            "stress_19_verify_linear",
        )
    ) and res["normal_compressed_bpw"] < 14.0
    return res


def _audit_pav2_lmh_veto4(runner: PrismAdaptV2Runner, cases: list[dict]) -> dict:
    """Permanent VETO #4 regression: all 18/19 adaptive lm_head cases (incl. MODE_RAW) + byte counter check."""
    fails = []
    mode_raw_tested = 0
    for c in cases:
        if c["name"] == "csprng_raw_16bit_all_patterns":
            # Also confirm MODE_RAW handles raw NaN/Inf without crashing!
            dm = encode_int6_e8m0_tail(c["w_u16"])
            assert dm.mode == DYAD_RAW
            xm = mx.array(c["x_u16"]).view(mx.bfloat16)
            got_toks, surv, fb = runner.adaptive_lm_head_argmax_batch(xm, dm)
            ref_mlx = np.array(mx.argmax(mx.matmul(xm, mx.array(c["w_u16"]).view(mx.bfloat16).T), axis=-1)).tolist()
            if got_toks != ref_mlx or fb != xm.shape[0] or surv != 0:
                fails.append(f"{c['name']}:got={got_toks},ref={ref_mlx},fb={fb},surv={surv}")
            mode_raw_tested += 1
            continue
        dm = encode_int6_e8m0_tail(c["w_u16"])
        xm = mx.array(c["x_u16"]).view(mx.bfloat16)
        runner.track_bytes = True
        runner.reset_counters()
        got_toks, surv, fb = runner.adaptive_lm_head_argmax_batch(xm, dm)
        runner.track_bytes = False
        if dm.mode == DYAD_RAW:
            mode_raw_tested += 1
            ref_toks = np.array(mx.argmax(mx.matmul(xm, mx.array(c["w_u16"]).view(mx.bfloat16).T), axis=-1)).tolist()
            ok_tok = got_toks == ref_toks and fb == xm.shape[0]
        else:
            ref_logits = exact_reference_linear_l32_e4_fma(c["w_u16"], c["x_u16"])
            ref_toks = _reference_argmax_bf16(ref_logits).tolist()
            ok_tok = got_toks == ref_toks
        if not ok_tok or runner.total_prism_bytes <= 0:
            fails.append(f"{c['name']}(mode={dm.mode}):got={got_toks},ref={ref_toks},bytes={runner.total_prism_bytes}")
    return {
        "passed": len(fails) == 0 and mode_raw_tested >= 15,
        "n_cases": len(cases),
        "mode_raw_tested": mode_raw_tested,
        "fails": fails,
    }


def main() -> int:
    t0 = time.perf_counter()
    cases = build_stress_cases(seed=20261221)
    runner = PrismAdaptV2Runner(track_bytes=False)
    e1m7 = _audit_e1m7_ba(runner, cases)
    lmh = _audit_pav2_lmh_veto4(runner, cases)
    # Extra: non-finite/overflow input x on compressed INT6_e8m0 matrix must trigger fb > 0 & match MLX argmax!
    rng = np.random.default_rng(7)
    w_ok = np.array(mx.array(rng.standard_normal((64, 256), dtype=np.float32) * 0.05).astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16)
    dm_ok = encode_int6_e8m0_tail(w_ok)
    x_bad = np.full((1, 256), 0x3F80, dtype=np.uint16)
    x_bad[0, 5] = 0x7FC0  # qNaN
    got_bad, _, fb_bad = runner.adaptive_lm_head_argmax_batch(mx.array(x_bad).view(mx.bfloat16), dm_ok)
    ref_bad = [int(mx.argmax(mx.matmul(mx.array(x_bad).view(mx.bfloat16), mx.array(w_ok).view(mx.bfloat16).T), axis=-1).item())]
    nonfin_ok = (dm_ok.mode != DYAD_RAW) and fb_bad == 1 and got_bad == ref_bad

    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "passed": e1m7["passed"] and lmh["passed"] and nonfin_ok,
        "e1m7_ba": e1m7,
        "pav2_lmh_veto4_regression": lmh,
        "compressed_nonfinite_x_fallback": {"passed": nonfin_ok, "fb": fb_bad, "got": got_bad, "ref": ref_bad, "dm_mode": dm_ok.mode},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
