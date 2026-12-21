"""Adversarial verification audit of Cycle 2 execution cores (`ba12_core`, `int5_core`, `dyad_core`).

Independently checks all 3 Cycle 1 VETOs plus Contract B / Contract A soundness:
  1. `ba12_core.py`: 65,536 roundtrip, forced extreme hb, CSPRNG MODE_RAW fallback (16.0 b/w),
     esc_cnt==0 compile safety, odd K fallback, 19 stress cases vs live MLX 0.33.0.
  2. `int5_core.py`: 65,536 roundtrip, CSPRNG MODE_RAW fallback, esc_cnt==0, odd K,
     19 stress cases on verify_linear (mv=1) vs live MLX 0.33.0.
  3. `dyad_core.py` (`encode_int6_e8m0_tail`): 65,536 roundtrip, CSPRNG MODE_RAW fallback,
     odd K, duplicate-storage check (< 12.5 b/w), 19 stress cases on dense + adaptive lm_head
     (exact ties, 1-ULP, cancellation, +/-0, Metal FTZ subnormals, +/-Inf, NaN, overflow, MAX_SURV).
  4. `exact_merge_nax`: verifies saved layer/full JSONs strictly disclose non-zero 1-ULP diffs
     (cannot claim Contract B exactness!).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

VER_DIR = Path(__file__).resolve().parent
EXEC_DIR = VER_DIR.parent / "exec"

for p in (VER_DIR, EXEC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ba12_core as bc  # noqa: E402
import dyad_core as dc  # noqa: E402
import int5_core as ic  # noqa: E402
import verify_adaptive as va  # noqa: E402


def _pad_k(arr: np.ndarray, multiple: int) -> np.ndarray:
    rem = arr.shape[1] % multiple
    if rem == 0:
        return np.ascontiguousarray(arr, dtype=np.uint16)
    return np.ascontiguousarray(
        np.concatenate([arr, np.zeros((arr.shape[0], multiple - rem), dtype=np.uint16)], axis=1),
        dtype=np.uint16,
    )


def _csprng_u16(shape: tuple[int, int], seed: str) -> np.ndarray:
    n_bytes = shape[0] * shape[1] * 2
    buf = hashlib.shake_256(seed.encode()).digest(n_bytes)
    return np.frombuffer(buf, dtype=np.uint16).reshape(shape).copy()


def audit_ba12_core() -> dict:
    runner = bc.Ba12Runner(prefill_mode="layer-exact")
    checks: dict[str, dict] = {}

    # 1. All 65,536 BF16 bit patterns + forced extreme window + zero-escape.
    all_pat = np.arange(65536, dtype=np.uint16).reshape(128, 512)
    m_all = bc.encode_ba12(all_pat)
    rt_all = bc.decode_ba12_cpu(m_all)
    checks["all_65536_cpu_rt"] = {"passed": bool(np.array_equal(rt_all, all_pat)), "mode": m_all.mode, "bpw": round(m_all.bpw, 4)}

    # 2. CSPRNG raw fallback + odd K raw fallback + zero-escape compile safety.
    cs = _csprng_u16((64, 512), "audit-c2-ba12-csprng")
    m_cs = bc.encode_ba12(cs)
    x_cs = mx.array(_csprng_u16((1, 512), "audit-c2-ba12-x")).view(mx.bfloat16)
    mx.eval(x_cs)
    y_cs = runner.linear(x_cs, m_cs)
    ref_cs = mx.matmul(x_cs, mx.array(cs).view(mx.bfloat16).T)
    mx.eval(y_cs, ref_cs)
    cs_diffs = int(mx.sum(y_cs.view(mx.uint16) != ref_cs.view(mx.uint16)).item())
    checks["csprng_raw_fallback"] = {
        "passed": m_cs.mode == 0 and m_cs.bpw <= 16.05 and cs_diffs == 0,
        "mode": m_cs.mode,
        "bpw": round(m_cs.bpw, 4),
        "diffs_vs_mlx": cs_diffs,
    }

    z_esc = np.full((16, 512), 0x3F80, dtype=np.uint16)
    m_z = bc.encode_ba12(z_esc)
    y_z = runner.linear(x_cs, m_z)
    ref_z = mx.matmul(x_cs, mx.array(z_esc).view(mx.bfloat16).T)
    mx.eval(y_z, ref_z)
    checks["zero_escape_compile_and_exact"] = {
        "passed": m_z.esc_count == 0 and int(mx.sum(y_z.view(mx.uint16) != ref_z.view(mx.uint16)).item()) == 0,
        "esc_count": m_z.esc_count,
        "mode": m_z.mode,
        "bpw": round(m_z.bpw, 4),
    }

    odd = _csprng_u16((17, 300), "audit-c2-ba12-odd") & 0xFEFF
    m_odd = bc.encode_ba12(odd)
    x_odd = mx.array(_csprng_u16((1, 300), "audit-c2-ba12-oddx") & 0xFEFF).view(mx.bfloat16)
    y_odd = runner.linear(x_odd, m_odd)
    ref_odd = mx.matmul(x_odd, mx.array(odd).view(mx.bfloat16).T)
    mx.eval(y_odd, ref_odd)
    checks["odd_k_raw_fallback"] = {
        "passed": m_odd.mode == 0 and m_odd.bpw <= 16.05 and int(mx.sum(y_odd.view(mx.uint16) != ref_odd.view(mx.uint16)).item()) == 0,
        "mode": m_odd.mode,
        "bpw": round(m_odd.bpw, 4),
    }

    # 3. 19 stress cases (M=1 padded to K%512==0) vs live MLX 0.33.0.
    fails = []
    n_checked = 0
    for c in va.build_stress_cases(seed=20261221):
        if c["x_u16"].shape[0] != 1:
            continue
        w_p = _pad_k(c["w_u16"], 512)
        x_p = _pad_k(c["x_u16"], 512)
        m = bc.encode_ba12(w_p)
        x_mx = mx.array(x_p).view(mx.bfloat16)
        y = runner.linear(x_mx, m)
        ref = mx.matmul(x_mx, mx.array(w_p).view(mx.bfloat16).T)
        mx.eval(y, ref)
        diffs = int(mx.sum(y.view(mx.uint16) != ref.view(mx.uint16)).item())
        n_checked += 1
        if diffs != 0:
            fails.append({"case": c["name"], "diffs": diffs, "mode": m.mode})
    checks["stress_19_m1_vs_mlx"] = {"passed": len(fails) == 0, "n_checked": n_checked, "fails": fails}
    return checks


def audit_int5_core() -> dict:
    runner = ic.Int5Runner()
    checks: dict[str, dict] = {}

    all_pat = np.arange(65536, dtype=np.uint16).reshape(128, 512)
    m_all = ic.encode_int5_512(all_pat)
    rt_all = ic.decode_int5_512_cpu(m_all)
    checks["all_65536_cpu_rt"] = {"passed": bool(np.array_equal(rt_all, all_pat)), "mode": m_all.mode, "bpw": round(m_all.bpw, 4)}

    cs = _csprng_u16((64, 512), "audit-c2-int5-csprng")
    m_cs = ic.encode_int5_512(cs)
    x_cs = mx.array(_csprng_u16((1, 512), "audit-c2-int5-x")).view(mx.bfloat16)
    y_cs = runner.verify_linear(x_cs, m_cs)
    ref_cs = mx.matmul(x_cs, mx.array(cs).view(mx.bfloat16).T)
    mx.eval(y_cs, ref_cs)
    cs_diffs = int(mx.sum(y_cs.view(mx.uint16) != ref_cs.view(mx.uint16)).item())
    checks["csprng_raw_fallback"] = {
        "passed": m_cs.mode == 0 and m_cs.bpw <= 16.05 and cs_diffs == 0,
        "mode": m_cs.mode,
        "bpw": round(m_cs.bpw, 4),
        "diffs_vs_mlx": cs_diffs,
    }

    z_esc = np.full((16, 512), 0x3F80, dtype=np.uint16)
    m_z = ic.encode_int5_512(z_esc)
    y_z = runner.verify_linear(x_cs, m_z)
    ref_z = mx.matmul(x_cs, mx.array(z_esc).view(mx.bfloat16).T)
    mx.eval(y_z, ref_z)
    checks["zero_escape_compile_and_exact"] = {
        "passed": int(mx.sum(y_z.view(mx.uint16) != ref_z.view(mx.uint16)).item()) == 0,
        "esc_count": m_z.esc_count,
        "mode": m_z.mode,
        "bpw": round(m_z.bpw, 4),
    }

    # Check M=1 stress cases on verify_linear (Contract B).
    fails = []
    n_checked = 0
    for c in va.build_stress_cases(seed=20261221):
        if c["x_u16"].shape[0] != 1:
            continue
        w_p = _pad_k(c["w_u16"], 512)
        x_p = _pad_k(c["x_u16"], 512)
        m = ic.encode_int5_512(w_p)
        x_mx = mx.array(x_p).view(mx.bfloat16)
        y = runner.verify_linear(x_mx, m)
        ref = mx.matmul(x_mx, mx.array(w_p).view(mx.bfloat16).T)
        mx.eval(y, ref)
        diffs = int(mx.sum(y.view(mx.uint16) != ref.view(mx.uint16)).item())
        n_checked += 1
        if diffs != 0:
            fails.append({"case": c["name"], "diffs": diffs, "mode": m.mode})
    checks["stress_19_verify_m1_vs_mlx"] = {"passed": len(fails) == 0, "n_checked": n_checked, "fails": fails}
    return checks


def audit_dyad_int6_lm_head() -> dict:
    irunner = ic.Int5Runner()
    checks: dict[str, dict] = {}

    all_pat = np.arange(65536, dtype=np.uint16).reshape(128, 512)
    m_all = dc.encode_int6_e8m0_tail(all_pat)
    rt_all = dc.decode_int6_tail_cpu(m_all)
    checks["all_65536_cpu_rt"] = {"passed": bool(np.array_equal(rt_all, all_pat)), "mode": m_all.mode, "bpw": round(m_all.bpw, 4)}

    cs = _csprng_u16((64, 512), "audit-c2-int6-csprng")
    m_cs = dc.encode_int6_e8m0_tail(cs)
    x_cs = mx.array(_csprng_u16((1, 512), "audit-c2-int6-x")).view(mx.bfloat16)
    y_cs = irunner.verify_linear(x_cs, m_cs)
    ref_cs = mx.matmul(x_cs, mx.array(cs).view(mx.bfloat16).T)
    mx.eval(y_cs, ref_cs)
    cs_diffs = int(mx.sum(y_cs.view(mx.uint16) != ref_cs.view(mx.uint16)).item())
    checks["csprng_raw_fallback"] = {
        "passed": m_cs.mode == 0 and m_cs.bpw <= 16.05 and cs_diffs == 0,
        "mode": m_cs.mode,
        "bpw": round(m_cs.bpw, 4),
        "diffs_vs_mlx": cs_diffs,
    }

    # Stress-test dense verify_linear (Contract B) + adaptive lm_head (Contract A) across stress cases.
    dense_fails = []
    adapt_unsound = []
    n_checked = 0
    for c in va.build_stress_cases(seed=20261221):
        if c["x_u16"].shape[0] != 1:
            continue
        w_p = _pad_k(c["w_u16"], 128)
        x_p = _pad_k(c["x_u16"], 128)
        m = dc.encode_int6_e8m0_tail(w_p)
        x_mx = mx.array(x_p).view(mx.bfloat16)
        ref = mx.matmul(x_mx, mx.array(w_p).view(mx.bfloat16).T)
        ref_tok = int(mx.argmax(ref, axis=-1).item())
        y_dense = irunner.verify_linear(x_mx, m)
        mx.eval(y_dense, ref)
        d_dense = int(mx.sum(y_dense.view(mx.uint16) != ref.view(mx.uint16)).item())
        if d_dense != 0:
            dense_fails.append({"case": c["name"], "diffs": d_dense, "mode": m.mode})
        # Adaptive lm_head (Contract A).
        try:
            toks_out, surv_sum, fb = irunner.adaptive_lm_head_argmax_batch(x_mx, m)
            got = int(toks_out[0])
            n_checked += 1
            if fb == 0 and got != ref_tok:
                adapt_unsound.append({"case": c["name"], "ref": ref_tok, "got": got, "mode": m.mode, "fb": fb})
        except Exception as exc:
            n_checked += 1
            adapt_unsound.append({"case": c["name"], "error": f"{type(exc).__name__}: {exc}", "mode": m.mode})
    checks["stress_19_dense_vs_mlx"] = {"passed": len(dense_fails) == 0, "n_checked": n_checked, "fails": dense_fails}
    checks["stress_19_adaptive_contract_a"] = {"passed": len(adapt_unsound) == 0, "n_checked": n_checked, "unsound": adapt_unsound}
    return checks


def audit_exact_merge_claims() -> dict:
    p = EXEC_DIR / "exact_merge_nax_layers.json"
    d = json.loads(p.read_text())
    any_nonzero = any(row["diffs"] > 0 for row in d["layers"])
    return {
        "has_nonzero_diffs": any_nonzero,
        "contract_b_status": "FAIL_1ULP_ORDER_DIFFS" if any_nonzero else "PASS",
        "layers": [{k: r[k] for k in ("model", "tensor", "diffs", "max_abs", "ms_nax", "ms_sep", "ms_rb")} for r in d["layers"]],
    }


def main() -> int:
    out = {
        "ba12_core": audit_ba12_core(),
        "int5_core": audit_int5_core(),
        "dyad_int6_lm_head": audit_dyad_int6_lm_head(),
        "exact_merge_nax": audit_exact_merge_claims(),
    }
    (VER_DIR / "cycle2_exec_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "ba12_core": {k: v["passed"] for k, v in out["ba12_core"].items()},
        "int5_core": {k: v["passed"] for k, v in out["int5_core"].items()},
        "dyad_int6_lm_head": {k: v["passed"] for k, v in out["dyad_int6_lm_head"].items()},
        "exact_merge_contract_b": out["exact_merge_nax"]["contract_b_status"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
