#!/usr/bin/env python3
"""Cross-language Rust PLW\\x01 <-> Metal rex_core.py exactness & OS phys_footprint verification."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import mlx.core as mx
import numpy as np

REPO = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
PLW_CLI = REPO / "target/lw-rust/release/plw-cli"
sys.path.insert(0, str(REPO / "lab/living_weights/rust_stream"))
sys.path.insert(0, str(REPO / "lab/living_weights/metal"))

from plw_loader import load_plw_rex_model  # noqa: E402
from rex_core import RexKernelRunner, decode_rex_cpu, encode_rex3, encode_rex4  # noqa: E402

QWEN = REPO / "target/holdout-v4-data/hf_qwen25_05b.safetensors"
SMOLLM = REPO / "target/holdout-v3-data/hf_smollm2_135m.safetensors"
OUT_JSON = REPO / "lab/living_weights/rust_stream/plw_rex_interop.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_json(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"failed: {cmd}\n{p.stderr}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def sample_footprint_mb(pid: int) -> float:
    p = subprocess.run(["footprint", "-j", "/dev/stdout", str(pid)], capture_output=True, text=True)
    if p.returncode != 0 or not p.stdout.strip():
        return -1.0
    try:
        j = json.loads(p.stdout)
        return j["processes"][0]["footprint"] / (1024 * 1024)
    except Exception:
        return -1.0


def check_loader_footprint_subprocess(plw_path: Path) -> dict:
    code = f"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "{REPO}/lab/living_weights/rust_stream")
import mlx.core as mx
from plw_loader import load_plw_rex_model
w, st = load_plw_rex_model("{plw_path}")
mx.synchronize()
with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
    jp = Path(tf.name)
try:
    subprocess.run(["footprint", "-p", str(os.getpid()), "-j", str(jp)], check=True, capture_output=True, text=True)
    proc = json.loads(jp.read_text())["processes"][0]
finally:
    jp.unlink(missing_ok=True)
cats = proc.get("categories", {{}})
malloc_d = sum(int(v.get("dirty", 0)) for k, v in cats.items() if "Malloc" in k)
gfx_d = sum(int(v.get("dirty", 0)) for k, v in cats.items() if "IOAccelerator" in k or "(graphics)" in k)
print(json.dumps({{
    "phys_footprint_mb_dec": round(int(proc.get("footprint", 0)) / 1e6, 2),
    "malloc_dirty_mb_dec": round(malloc_d / 1e6, 2),
    "graphics_dirty_mb_dec": round(gfx_d / 1e6, 2),
    "mx_active_mb_dec": round(mx.get_active_memory() / 1e6, 2),
    "mx_peak_mb_dec": round(mx.get_peak_memory() / 1e6, 2),
    "file_mb_dec": round(st["file_bytes"] / 1e6, 2),
    "rex_matrices": st["rex_matrices"],
    "raw_tensors": st["raw_tensors"],
}}))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"loader subprocess failed:\n{p.stderr}\n{p.stdout}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    report = {"models": {}, "byte_exact_interop": {}, "metal_exec_check": {}}
    with tempfile.TemporaryDirectory(prefix="plw_rex_") as td:
        d = Path(td)
        for label, src in [("smollm2_135m", SMOLLM), ("qwen25_05b", QWEN)]:
            orig_sha = sha256_file(src)
            report["models"][label] = {"orig_bytes": src.stat().st_size, "orig_sha256": orig_sha, "profiles": {}}
            for prof in ("rex4", "rex4-128", "rex3"):
                plw = d / f"{label}_{prof}.plw"
                enc = run_json([str(PLW_CLI), "encode", str(src), str(plw), prof])
                rest = d / f"{label}_{prof}.safetensors"
                dec = run_json([str(PLW_CLI), "restore", str(plw), str(rest)])
                assert sha256_file(rest) == orig_sha, f"SHA-256 mismatch {label}/{prof}"
                dec["sha256_exact"] = True
                rest.unlink()

                fp = check_loader_footprint_subprocess(plw)
                enc["restore"] = dec
                enc["fresh_loader_footprint"] = fp
                report["models"][label]["profiles"][prof] = enc
                print(
                    f"{label:12s} {prof:8s}: {enc['archive_bytes']/1e6:6.2f} MB ({enc['bpw_bf16_equiv']:.3f} b/w)  "
                    f"enc_rss={enc['peak_rss_mib']:.2f} MiB  enc={enc['mb_s']:.0f} MB/s  "
                    f"OS_fp={fp['phys_footprint_mb_dec']:.1f} MB (malloc={fp['malloc_dirty_mb_dec']:.1f}, gfx={fp['graphics_dirty_mb_dec']:.1f})  "
                    f"mx_active={fp['mx_active_mb_dec']:.1f} MB"
                )

                # Byte-for-byte cross-language comparison vs Python `rex_core.py` on Qwen2.5-0.5B!
                if label == "qwen25_05b" and prof in ("rex4", "rex3"):
                    weights_plw, _ = load_plw_rex_model(plw)
                    probe_names = [
                        "model.layers.0.self_attn.q_proj.weight",
                        "model.layers.12.self_attn.q_proj.weight",
                        "model.layers.12.mlp.gate_proj.weight",
                        "model.layers.23.mlp.down_proj.weight",
                        "model.embed_tokens.weight",
                    ]
                    runner = RexKernelRunner() if prof == "rex4" else None
                    raw_all = mx.load(str(src))
                    checks = {}
                    keep_py = []
                    for tn in probe_names:
                        raw_u16 = np.array(raw_all[tn].view(mx.uint16), dtype=np.uint16)
                        py_mat = encode_rex3(raw_u16) if prof == "rex3" else encode_rex4(raw_u16, prefer_512=True)
                        keep_py.append(py_mat)
                        rs_mat = weights_plw[tn]
                        assert rs_mat.mode == py_mat.mode, f"mode mismatch {tn}: {rs_mat.mode} vs {py_mat.mode}"
                        assert rs_mat.base_exp == py_mat.base_exp, f"base_exp mismatch {tn}"
                        assert rs_mat.esc_count == py_mat.esc_count, f"esc_count mismatch {tn}"
                        assert np.array_equal(np.array(rs_mat.arrays["stream"]), np.array(py_mat.arrays["stream"])), f"stream byte mismatch {tn}"
                        assert np.array_equal(np.array(rs_mat.arrays["esc_off"]), np.array(py_mat.arrays["esc_off"])), f"esc_off mismatch {tn}"
                        ek = "esc_exps" if prof == "rex3" else "esc_items"
                        if rs_mat.esc_count > 0:
                            assert np.array_equal(np.array(rs_mat.arrays[ek]), np.array(py_mat.arrays[ek])), f"{ek} mismatch {tn}"
                        # CPU decode check on Rust-encoded bytes!
                        assert np.array_equal(decode_rex_cpu(rs_mat), raw_u16), f"decode mismatch {tn}"
                        checks[tn] = {"mode": rs_mat.mode_name, "base_exp": rs_mat.base_exp, "esc_count": rs_mat.esc_count, "byte_identical_to_python": True}

                        # Live Metal kernel execution on Rust-emitted bytes!
                        if runner is not None and tn != "model.embed_tokens.weight":
                            x = mx.random.normal((1, rs_mat.k), key=mx.random.key(42)).astype(mx.bfloat16)
                            y_rs = runner.linear(x, rs_mat)
                            y_py = runner.linear(x, py_mat)
                            mx.eval(y_rs, y_py)
                            assert np.array_equal(np.array(y_rs.view(mx.uint16)), np.array(y_py.view(mx.uint16))), f"Metal output mismatch on {tn}!"
                            checks[tn]["metal_exec_bit_identical"] = True
                    report["byte_exact_interop"][prof] = checks
                    del weights_plw, raw_all
                    mx.clear_cache()

                plw.unlink()

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"ALL INTEROP CHECKS PASSED! Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
